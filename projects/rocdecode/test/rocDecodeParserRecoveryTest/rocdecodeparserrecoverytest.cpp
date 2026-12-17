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

// Regression test: a parser whose sequence callback rejected a stream must still parse the next
// stream. An app that reuses one parser across streams (a playlist, or a retry after an unsupported
// stream) returns 0 from the sequence callback when it cannot create a decoder for a format; after
// that, the same parser has to call the callback again for the next sequence and deliver its
// pictures.
//
// For each codec, the first kMaxPackets packets of the installed test stream are parsed:
//   - on a fresh parser, to count the pictures it displays;
//   - on a second parser, first with the sequence callback rejecting every sequence (stage A), then
//     again with the callback accepting the stream's format (stage B), with and without an end of
//     stream packet between the two.
// Stage A rejects by returning 0 and, except on Windows, again by throwing, as RocVideoDecoder does
// when rocDecCreateDecoder fails. Stage A must neither submit nor display any picture, and stage B
// must parse every packet and display as many pictures as the fresh parser. For AV1, the stream is
// also parsed with the callback accepting it, followed by the stage A stream, and every picture of
// the accepted stream must still be displayed. For AV1, stage A uses a copy of the stream with a
// smaller max_frame_width_minus_1 in its sequence headers, so that a parser that notifies stage B
// with the stage A sequence header is rejected by the format check.
//
// Only the parser is used: the callbacks don't create a decoder, so no GPU is needed.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
#include "rocdecode/rocparser.h"
#include "rocdecode/roc_bitstream_reader.h"

struct Packet {
    std::vector<uint8_t> data;
    int64_t pts;
};

struct ParseCounts {
    int seq_callbacks = 0;
    int seq_accepted = 0;
    int decodes = 0;
    int decodes_without_decoder = 0;
    int displays = 0;
    int parse_errors = 0;
    uint32_t first_rejected_width = 0;
};

struct CallbackState {
    bool reject_all = false;             // stage A: reject every sequence
    bool reject_by_throwing = false;     // reject by throwing instead of returning 0
    uint32_t accepted_width = 0;         // stage B: accept only this coded width (0 = any)
    bool have_decoder = false;           // whether the last sequence callback accepted
    uint32_t first_accepted_width = 0;
    ParseCounts counts;
};

static int ROCDECAPI SequenceCallback(void *user_data, RocdecVideoFormat *format) {
    CallbackState *state = static_cast<CallbackState *>(user_data);
    state->counts.seq_callbacks++;
    if (state->reject_all || (state->accepted_width && format->coded_width != state->accepted_width)) {
        if (!state->counts.first_rejected_width) {
            state->counts.first_rejected_width = format->coded_width;
        }
        state->have_decoder = false;
        if (state->reject_by_throwing) {
            throw std::runtime_error("sequence rejected by the test callback (expected)");
        }
        return 0;
    }
    if (!state->first_accepted_width) {
        state->first_accepted_width = format->coded_width;
    }
    state->have_decoder = true;
    state->counts.seq_accepted++;
    return format->min_num_decode_surfaces;
}

static int ROCDECAPI DecodeCallback(void *user_data, RocdecPicParams *) {
    CallbackState *state = static_cast<CallbackState *>(user_data);
    state->counts.decodes++;
    if (!state->have_decoder) {
        state->counts.decodes_without_decoder++;
        return 0;
    }
    return 1;
}

static int ROCDECAPI DisplayCallback(void *user_data, RocdecParserDispInfo *) {
    static_cast<CallbackState *>(user_data)->counts.displays++;
    return 1;
}

// Enough packets that the rejected HEVC pictures would run out the decode buffer pool (7 here)
// without the fix, while keeping the Critical log of each callback exception short.
static const size_t kMaxPackets = 32;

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

class BitReader {
public:
    BitReader(const uint8_t *data, size_t size) : data_(data), size_bits_(size * 8) {}
    bool Read(int n, uint32_t *value) {
        if (pos_ + n > size_bits_) {
            return false;
        }
        uint32_t v = 0;
        for (int i = 0; i < n; i++, pos_++) {
            v = (v << 1) | ((data_[pos_ >> 3] >> (7 - (pos_ & 7))) & 1);
        }
        *value = v;
        return true;
    }
    size_t Pos() const { return pos_; }
private:
    const uint8_t *data_;
    size_t size_bits_;
    size_t pos_ = 0;
};

static void WriteBits(uint8_t *data, size_t pos, int n, uint32_t value) {
    for (int i = 0; i < n; i++, pos++) {
        uint8_t mask = static_cast<uint8_t>(1 << (7 - (pos & 7)));
        if ((value >> (n - 1 - i)) & 1) {
            data[pos >> 3] |= mask;
        } else {
            data[pos >> 3] &= ~mask;
        }
    }
}

// Lowers max_frame_width_minus_1 by one in an AV1 sequence header OBU payload. Handles the
// sequence headers without timing info that the installed test stream has. One pixel keeps
// MiCols, so the frame headers that follow still parse the same.
static bool LowerAv1MaxFrameWidth(uint8_t *payload, size_t size) {
    BitReader br(payload, size);
    uint32_t seq_profile, still_picture, reduced_still_picture_header, v;
    if (!br.Read(3, &seq_profile) || !br.Read(1, &still_picture) || !br.Read(1, &reduced_still_picture_header)) {
        return false;
    }
    if (reduced_still_picture_header) {
        if (!br.Read(5, &v)) {
            return false;
        }
    } else {
        uint32_t timing_info_present_flag, initial_display_delay_present_flag, operating_points_cnt_minus_1;
        if (!br.Read(1, &timing_info_present_flag) || timing_info_present_flag) {
            return false;
        }
        if (!br.Read(1, &initial_display_delay_present_flag) || !br.Read(5, &operating_points_cnt_minus_1)) {
            return false;
        }
        for (uint32_t i = 0; i <= operating_points_cnt_minus_1; i++) {
            uint32_t seq_level_idx;
            if (!br.Read(12, &v) || !br.Read(5, &seq_level_idx)) {
                return false;
            }
            if (seq_level_idx > 7 && !br.Read(1, &v)) {
                return false;
            }
            if (initial_display_delay_present_flag) {
                uint32_t present_for_this_op;
                if (!br.Read(1, &present_for_this_op) || (present_for_this_op && !br.Read(4, &v))) {
                    return false;
                }
            }
        }
    }
    uint32_t frame_width_bits_minus_1, frame_height_bits_minus_1, max_frame_width_minus_1;
    if (!br.Read(4, &frame_width_bits_minus_1) || !br.Read(4, &frame_height_bits_minus_1)) {
        return false;
    }
    size_t width_pos = br.Pos();
    int width_bits = frame_width_bits_minus_1 + 1;
    if (!br.Read(width_bits, &max_frame_width_minus_1) || max_frame_width_minus_1 == 0) {
        return false;
    }
    WriteBits(payload, width_pos, width_bits, max_frame_width_minus_1 - 1);
    return true;
}

static bool ReadLeb128(const uint8_t *data, size_t size, size_t *pos, uint64_t *value) {
    *value = 0;
    for (int i = 0; i < 8; i++) {
        if (*pos >= size) {
            return false;
        }
        uint8_t byte = data[(*pos)++];
        *value |= static_cast<uint64_t>(byte & 0x7f) << (i * 7);
        if (!(byte & 0x80)) {
            return true;
        }
    }
    return false;
}

// Applies LowerAv1MaxFrameWidth to every sequence header OBU. Returns the number patched, or -1 if
// a packet cannot be walked or a sequence header has a layout the patch doesn't handle.
static int PatchAv1SequenceHeaders(std::vector<Packet> *packets) {
    const uint32_t kObuSequenceHeader = 1;
    int patched = 0;
    for (Packet &packet : *packets) {
        uint8_t *data = packet.data.data();
        size_t size = packet.data.size();
        size_t pos = 0;
        while (pos < size) {
            uint8_t header = data[pos++];
            uint32_t obu_type = (header >> 3) & 0xf;
            bool extension_flag = (header >> 2) & 1;
            bool has_size_field = (header >> 1) & 1;
            if (extension_flag) {
                pos++;
            }
            uint64_t obu_size = size - pos;
            if (has_size_field && !ReadLeb128(data, size, &pos, &obu_size)) {
                return -1;
            }
            if (pos > size || obu_size > size - pos) {
                return -1;
            }
            if (obu_type == kObuSequenceHeader) {
                if (!LowerAv1MaxFrameWidth(data + pos, obu_size)) {
                    return -1;
                }
                patched++;
            }
            pos += obu_size;
        }
    }
    return patched;
}

static void ParsePackets(RocdecVideoParser parser, CallbackState *state, const std::vector<Packet> &packets, bool end_of_stream) {
    for (const Packet &packet : packets) {
        RocdecSourceDataPacket pkt;
        memset(&pkt, 0, sizeof(pkt));
        pkt.payload = packet.data.data();
        pkt.payload_size = packet.data.size();
        pkt.pts = packet.pts;
        pkt.flags = ROCDEC_PKT_TIMESTAMP;
        if (rocDecParseVideoData(parser, &pkt) != ROCDEC_SUCCESS) {
            state->counts.parse_errors++;
        }
    }
    if (end_of_stream) {
        RocdecSourceDataPacket pkt;
        memset(&pkt, 0, sizeof(pkt));
        pkt.flags = ROCDEC_PKT_ENDOFSTREAM;
        if (rocDecParseVideoData(parser, &pkt) != ROCDEC_SUCCESS) {
            state->counts.parse_errors++;
        }
    }
}

static RocdecVideoParser CreateParser(rocDecVideoCodec codec, CallbackState *state) {
    RocdecParserParams params;
    memset(&params, 0, sizeof(params));
    params.codec_type = codec;
    params.max_num_decode_surfaces = 1;
    params.max_display_delay = 0;
    params.user_data = state;
    params.pfn_sequence_callback = SequenceCallback;
    params.pfn_decode_picture = DecodeCallback;
    params.pfn_display_picture = DisplayCallback;
    RocdecVideoParser parser = nullptr;
    if (rocDecCreateVideoParser(&parser, &params) != ROCDEC_SUCCESS) {
        return nullptr;
    }
    return parser;
}

static void PrintCounts(const char *label, const ParseCounts &c) {
    printf("  %-28s seq_callbacks=%d accepted=%d decodes=%d decodes_without_decoder=%d displays=%d parse_errors=%d\n",
           label, c.seq_callbacks, c.seq_accepted, c.decodes, c.decodes_without_decoder, c.displays, c.parse_errors);
}

static bool Check(bool condition, const char *codec, const char *what) {
    if (!condition) {
        printf("  FAIL %s: %s\n", codec, what);
    }
    return condition;
}

// The sequence callback can reject a sequence by returning 0 or by throwing; rocDecParseVideoData
// turns the exception into ROCDEC_RUNTIME_ERROR. On Windows the test is built with MinGW and
// rocdecode.dll with MSVC, so an exception cannot unwind through the library there.
#ifdef _WIN32
static const int kNumRejectModes = 1;
#else
static const int kNumRejectModes = 2;
#endif

static bool RunCodec(const char *name, const std::string &path) {
    printf("%s: %s\n", name, path.c_str());
    rocDecVideoCodec codec;
    std::vector<Packet> packets;
    if (!ReadPackets(path, &codec, &packets)) {
        return false;
    }

    // Reference run on a fresh parser.
    CallbackState control;
    RocdecVideoParser parser = CreateParser(codec, &control);
    if (!parser) {
        printf("  FAIL %s: rocDecCreateVideoParser failed\n", name);
        return false;
    }
    ParsePackets(parser, &control, packets, true);
    rocDecDestroyVideoParser(parser);
    PrintCounts("fresh parser:", control.counts);
    bool ok = Check(control.counts.parse_errors == 0, name, "the fresh parser returned an error");
    ok &= Check(control.counts.seq_accepted >= 1 && control.counts.displays > 0, name, "the fresh parser displayed no pictures");
    if (!ok) {
        return false;
    }

    std::vector<Packet> rejected_packets = packets;
    if (codec == rocDecVideoCodec_AV1 && PatchAv1SequenceHeaders(&rejected_packets) <= 0) {
        printf("  FAIL %s: cannot change max_frame_width_minus_1 in the sequence headers\n", name);
        return false;
    }

    for (int throwing = 0; throwing < kNumRejectModes; throwing++) {
        const char *reject_mode = throwing ? "rejecting by throwing" : "rejecting by returning 0";
        for (int end_of_stream = 0; end_of_stream <= 1; end_of_stream++) {
            CallbackState state;
            parser = CreateParser(codec, &state);
            if (!parser) {
                printf("  FAIL %s: rocDecCreateVideoParser failed\n", name);
                return false;
            }
            state.reject_all = true;
            state.reject_by_throwing = throwing;
            ParsePackets(parser, &state, rejected_packets, end_of_stream);
            ParseCounts rejected = state.counts;

            state.counts = ParseCounts();
            state.reject_all = false;
            state.accepted_width = control.first_accepted_width;
            ParsePackets(parser, &state, packets, true);
            ParseCounts accepted = state.counts;
            rocDecDestroyVideoParser(parser);

            printf(" %s, %s\n", reject_mode, end_of_stream ? "with end of stream between the streams:" : "without end of stream between the streams:");
            PrintCounts("rejected stream:", rejected);
            PrintCounts("accepted stream:", accepted);
            ok &= Check(rejected.seq_callbacks >= 1, name, "the sequence callback was not called for the rejected stream");
            if (codec == rocDecVideoCodec_AV1) {
                ok &= Check(rejected.first_rejected_width != control.first_accepted_width, name, "the patched sequence header did not change the coded width");
            }
            ok &= Check(rejected.decodes_without_decoder == 0, name, "a picture of the rejected stream was submitted for decode");
            ok &= Check(rejected.displays == 0, name, "a picture of the rejected stream was displayed");
            ok &= Check(accepted.parse_errors == 0, name, "parsing the next stream returned an error");
            ok &= Check(accepted.seq_accepted >= 1, name, "the sequence callback was not called again for the next stream");
            ok &= Check(accepted.decodes_without_decoder == 0, name, "a picture of the next stream was submitted for decode without an accepted sequence");
            ok &= Check(accepted.displays == control.counts.displays, name, "the next stream did not display as many pictures as on a fresh parser");
        }

        // The other order: rejecting the next stream must not drop the pictures of the accepted one.
        // Only the AV1 copy has a different sequence; for the other codecs the parser would see the
        // same sequence continue and never call the sequence callback.
        if (codec == rocDecVideoCodec_AV1) {
            CallbackState state;
            parser = CreateParser(codec, &state);
            if (!parser) {
                printf("  FAIL %s: rocDecCreateVideoParser failed\n", name);
                return false;
            }
            state.accepted_width = control.first_accepted_width;
            ParsePackets(parser, &state, packets, false);
            state.reject_all = true;
            state.reject_by_throwing = throwing;
            ParsePackets(parser, &state, rejected_packets, true);
            rocDecDestroyVideoParser(parser);
            printf(" %s, accepted stream, then rejected stream:\n", reject_mode);
            PrintCounts("both streams:", state.counts);
            ok &= Check(state.counts.seq_callbacks > state.counts.seq_accepted, name, "the sequence callback was not called for the rejected stream");
            ok &= Check(state.counts.decodes_without_decoder == 0, name, "a picture of the rejected stream was submitted for decode");
            ok &= Check(state.counts.displays == control.counts.displays, name, "rejecting the next stream changed the pictures displayed for the accepted one");
        }
    }
    printf("  %s %s\n", ok ? "PASS" : "FAIL", name);
    return ok;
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
    for (auto &stream : streams) {
        ok &= RunCodec(stream[0], dir + "/" + stream[1]);
    }
    printf("rocDecode parser recovery test %s\n", ok ? "passed" : "failed");
    return ok ? 0 : 1;
}
