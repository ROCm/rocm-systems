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

// Checks RocdecVideoFormat::video_signal_description as the VP9 and AV1 parsers
// pass it to the sequence callback. The frames are written field by field. Only
// the parser runs, so the test needs no video decode hardware.

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <vector>

#include "rocdecode/rocparser.h"

namespace {

class BitWriter {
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
  // Byte aligns and appends zero bytes for the data the parser hands to the
  // decoder without reading.
  std::vector<uint8_t> Finish() {
    data_.insert(data_.end(), 8, 0);
    bit_ = 0;
    return data_;
  }
  std::vector<uint8_t> Bytes() {
    bit_ = 0;
    return data_;
  }

private:
  std::vector<uint8_t> data_;
  int bit_ = 0;
};

// VP9 uncompressed header of a key frame (VP9 bitstream specification, 6.2).
std::vector<uint8_t> Vp9KeyFrame(uint32_t color_space, uint32_t color_range) {
  const bool rgb = color_space == 7;
  const uint32_t profile = rgb ? 1 : 0; // RGB requires profile 1 or 3
  BitWriter bits;
  bits.Put(2, 2);         // frame_marker
  bits.Put(profile, 1);   // profile_low_bit
  bits.Put(0, 1);         // profile_high_bit
  bits.Put(0, 1);         // show_existing_frame
  bits.Put(0, 1);         // frame_type: KEY_FRAME
  bits.Put(1, 1);         // show_frame
  bits.Put(0, 1);         // error_resilient_mode
  bits.Put(0x498342, 24); // frame_sync_code
  bits.Put(color_space, 3);
  if (rgb) {
    bits.Put(0, 1); // reserved_zero
  } else {
    bits.Put(color_range, 1);
  }
  bits.Put(63, 16); // frame_width_minus_1
  bits.Put(63, 16); // frame_height_minus_1
  bits.Put(0, 1);   // render_and_frame_size_different
  bits.Put(1, 1);   // refresh_frame_context
  bits.Put(0, 1);   // frame_parallel_decoding_mode
  bits.Put(0, 2);   // frame_context_idx
  bits.Put(0, 6);   // loop_filter_level
  bits.Put(0, 3);   // loop_filter_sharpness
  bits.Put(0, 1);   // loop_filter_delta_enabled
  bits.Put(1, 8);   // base_q_idx
  bits.Put(0, 3);   // delta_coded: y_dc, uv_dc, uv_ac
  bits.Put(0, 1);   // segmentation_enabled
  bits.Put(0, 1);   // tile_rows_log2
  bits.Put(1, 16);  // header_size_in_bytes
  return bits.Finish();
}

// VP9 intra-only frame of profile 0, which codes no color config (6.2:
// color_space is CS_BT_601, 4:2:0, 8 bit).
std::vector<uint8_t> Vp9IntraOnlyFrame() {
  BitWriter bits;
  bits.Put(2, 2);         // frame_marker
  bits.Put(0, 2);         // profile
  bits.Put(0, 1);         // show_existing_frame
  bits.Put(1, 1);         // frame_type: NON_KEY_FRAME
  bits.Put(0, 1);         // show_frame
  bits.Put(0, 1);         // error_resilient_mode
  bits.Put(1, 1);         // intra_only
  bits.Put(0, 2);         // reset_frame_context
  bits.Put(0x498342, 24); // frame_sync_code
  bits.Put(0xFF, 8);      // refresh_frame_flags
  bits.Put(31, 16); // frame_width_minus_1: a new size, so the sequence callback
                    // is called again
  bits.Put(31, 16); // frame_height_minus_1
  bits.Put(0, 1);   // render_and_frame_size_different
  bits.Put(1, 1);   // refresh_frame_context
  bits.Put(0, 1);   // frame_parallel_decoding_mode
  bits.Put(0, 2);   // frame_context_idx
  bits.Put(0, 6);   // loop_filter_level
  bits.Put(0, 3);   // loop_filter_sharpness
  bits.Put(0, 1);   // loop_filter_delta_enabled
  bits.Put(1, 8);   // base_q_idx
  bits.Put(0, 3);   // delta_coded: y_dc, uv_dc, uv_ac
  bits.Put(0, 1);   // segmentation_enabled
  bits.Put(0, 1);   // tile_rows_log2
  bits.Put(1, 16);  // header_size_in_bytes
  return bits.Finish();
}

struct Av1Color {
  bool description_present;
  uint32_t primaries, transfer, matrix, range;
};

// Appends one OBU with obu_has_size_field set and a size below 128.
void AppendObu(std::vector<uint8_t> &stream, uint32_t type,
               const std::vector<uint8_t> &payload) {
  stream.push_back(static_cast<uint8_t>((type << 3) | 2));
  stream.push_back(static_cast<uint8_t>(payload.size()));
  stream.insert(stream.end(), payload.begin(), payload.end());
}

// Temporal delimiter, reduced still picture sequence header and one key frame
// (AV1 specification, 5).
std::vector<uint8_t> Av1KeyFrame(const Av1Color &color) {
  BitWriter seq;
  seq.Put(0, 3);  // seq_profile
  seq.Put(1, 1);  // still_picture
  seq.Put(1, 1);  // reduced_still_picture_header
  seq.Put(0, 5);  // seq_level_idx[0]
  seq.Put(5, 4);  // frame_width_bits_minus_1
  seq.Put(5, 4);  // frame_height_bits_minus_1
  seq.Put(63, 6); // max_frame_width_minus_1
  seq.Put(63, 6); // max_frame_height_minus_1
  seq.Put(0, 3);  // use_128x128_superblock, enable_filter_intra,
                  // enable_intra_edge_filter
  seq.Put(0, 3);  // enable_superres, enable_cdef, enable_restoration
  seq.Put(0, 1);  // high_bitdepth
  seq.Put(0, 1);  // mono_chrome
  seq.Put(color.description_present, 1);
  if (color.description_present) {
    seq.Put(color.primaries, 8);
    seq.Put(color.transfer, 8);
    seq.Put(color.matrix, 8);
  }
  seq.Put(color.range, 1); // color_range
  seq.Put(0, 2);           // chroma_sample_position
  seq.Put(0, 1);           // separate_uv_delta_q
  seq.Put(0, 1);           // film_grain_params_present
  seq.Put(1, 1);           // trailing bit

  BitWriter frame;
  frame.Put(0, 1); // disable_cdf_update
  frame.Put(0, 1); // allow_screen_content_tools
  frame.Put(0, 1); // render_and_frame_size_different
  frame.Put(1, 1); // uniform_tile_spacing_flag
  frame.Put(1, 8); // base_q_idx
  frame.Put(0, 3); // delta_coded: y_dc, u_dc, u_ac
  frame.Put(0, 1); // using_qmatrix
  frame.Put(0, 1); // segmentation_enabled
  frame.Put(0, 1); // delta_q_present
  frame.Put(0, 6); // loop_filter_level[0]
  frame.Put(0, 6); // loop_filter_level[1]
  frame.Put(0, 3); // loop_filter_sharpness
  frame.Put(0, 1); // loop_filter_delta_enabled
  frame.Put(0, 1); // tx_mode_select
  frame.Put(0, 1); // reduced_tx_set

  std::vector<uint8_t> stream;
  AppendObu(stream, 2, {});             // OBU_TEMPORAL_DELIMITER
  AppendObu(stream, 1, seq.Bytes());    // OBU_SEQUENCE_HEADER
  AppendObu(stream, 6, frame.Finish()); // OBU_FRAME
  return stream;
}

struct Captured {
  bool called = false;
  RocdecVideoFormat format = {};
};

int HandleSequence(void *user_data, RocdecVideoFormat *format) {
  Captured *captured = static_cast<Captured *>(user_data);
  captured->called = true;
  captured->format = *format;
  return format->min_num_decode_surfaces;
}

int HandleDecode(void *, RocdecPicParams *) { return 1; }

int HandleDisplay(void *, RocdecParserDispInfo *) { return 1; }

struct Expected {
  uint32_t full_range, primaries, transfer, matrix;
};

// Parses the frames in order and checks what the last sequence callback
// received.
bool Check(const char *name, rocDecVideoCodec codec,
           std::vector<std::vector<uint8_t>> frames, const Expected &expected) {
  Captured captured;
  RocdecParserParams params = {};
  params.codec_type = codec;
  params.max_num_decode_surfaces = 1;
  params.user_data = &captured;
  params.pfn_sequence_callback = HandleSequence;
  params.pfn_decode_picture = HandleDecode;
  params.pfn_display_picture = HandleDisplay;

  RocdecVideoParser parser = nullptr;
  if (rocDecCreateVideoParser(&parser, &params) != ROCDEC_SUCCESS) {
    std::cout << "FAIL " << name << ": rocDecCreateVideoParser failed"
              << std::endl;
    return false;
  }
  rocDecStatus status = ROCDEC_SUCCESS;
  bool called_for_every_frame = true;
  for (std::vector<uint8_t> &frame : frames) {
    RocdecSourceDataPacket packet = {};
    packet.payload = frame.data();
    packet.payload_size = frame.size();
    packet.flags = ROCDEC_PKT_ENDOFPICTURE;
    captured.called = false;
    status = rocDecParseVideoData(parser, &packet);
    called_for_every_frame &= captured.called;
    if (status != ROCDEC_SUCCESS) {
      break;
    }
  }
  rocDecDestroyVideoParser(parser);

  if (status != ROCDEC_SUCCESS || !called_for_every_frame) {
    std::cout << "FAIL " << name << ": status " << status
              << ", sequence callback "
              << (called_for_every_frame ? "called" : "not called")
              << std::endl;
    return false;
  }
  const auto &signal = captured.format.video_signal_description;
  const bool ok = signal.video_format == 5 &&
                  signal.video_full_range_flag == expected.full_range &&
                  signal.color_primaries == expected.primaries &&
                  signal.transfer_characteristics == expected.transfer &&
                  signal.matrix_coefficients == expected.matrix;
  std::cout << (ok ? "PASS " : "FAIL ") << name << ": video_format "
            << +signal.video_format << ", full_range "
            << +signal.video_full_range_flag << ", primaries "
            << +signal.color_primaries << ", transfer "
            << +signal.transfer_characteristics << ", matrix "
            << +signal.matrix_coefficients << std::endl;
  return ok;
}

} // namespace

int main() {
  int failures = 0;

  // VP9 carries color_space and color_range but no primaries or transfer
  // characteristics.
  struct Vp9Case {
    const char *name;
    uint32_t color_space, color_range;
    Expected expected;
  };
  const Vp9Case vp9_cases[] = {
      {"VP9 CS_UNKNOWN", 0, 0, {0, 2, 2, 2}},
      {"VP9 CS_BT_601 full range", 1, 1, {1, 2, 2, 5}},
      {"VP9 CS_BT_709", 2, 0, {0, 2, 2, 1}},
      {"VP9 CS_SMPTE_170", 3, 0, {0, 2, 2, 6}},
      {"VP9 CS_SMPTE_240", 4, 1, {1, 2, 2, 7}},
      {"VP9 CS_BT_2020", 5, 0, {0, 2, 2, 9}},
      {"VP9 CS_RESERVED", 6, 0, {0, 2, 2, 2}},
      {"VP9 CS_RGB", 7, 1, {1, 2, 2, 0}},
  };
  for (const Vp9Case &c : vp9_cases) {
    failures += !Check(c.name, rocDecVideoCodec_VP9,
                       {Vp9KeyFrame(c.color_space, c.color_range)}, c.expected);
  }

  // The intra-only frame must not keep the full range of the key frame before
  // it.
  failures +=
      !Check("VP9 intra-only after full range key frame", rocDecVideoCodec_VP9,
             {Vp9KeyFrame(2, 1), Vp9IntraOnlyFrame()}, {0, 2, 2, 5});

  failures += !Check("AV1 BT.2020 PQ full range", rocDecVideoCodec_AV1,
                     {Av1KeyFrame({true, 9, 16, 9, 1})}, {1, 9, 16, 9});
  failures += !Check("AV1 BT.709 limited range", rocDecVideoCodec_AV1,
                     {Av1KeyFrame({true, 1, 1, 1, 0})}, {0, 1, 1, 1});
  failures += !Check("AV1 no color description", rocDecVideoCodec_AV1,
                     {Av1KeyFrame({false, 0, 0, 0, 1})}, {1, 2, 2, 2});

  if (failures) {
    std::cout << "Test Failed! " << failures << " case(s)" << std::endl;
    return EXIT_FAILURE;
  }
  std::cout << "Test Passed!" << std::endl;
  return EXIT_SUCCESS;
}
