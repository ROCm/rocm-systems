/*
Copyright (c) 2024 - 2026 Advanced Micro Devices, Inc. All rights reserved.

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
#include "rocjpeg_parser.h"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <cstdint>
#include <limits>

RocJpegStreamParser::RocJpegStreamParser() : stream_{nullptr}, stream_start_{nullptr}, stream_end_{nullptr}, stream_length_{0},
    jpeg_stream_parameters_{} {
}

RocJpegStreamParser::~RocJpegStreamParser() {
    stream_ = nullptr;
    stream_end_ = nullptr;
    stream_length_ = 0;
}

/**
 * @brief Parses a JPEG stream.
 *
 * This function parses a JPEG stream and extracts various markers and parameters from it.
 *
 * @param jpeg_stream A pointer to the JPEG stream.
 * @param jpeg_stream_size The size of the JPEG stream in bytes.
 * @return True if the JPEG stream was successfully parsed, false otherwise.
 */
bool RocJpegStreamParser::ParseJpegStream(const uint8_t *jpeg_stream, uint32_t jpeg_stream_size) {
    FunctionEntryLogWithArgs(g_rocjpeg_logger, RocJpegFmtPtr(jpeg_stream) + ", " + ROCJPEG_TOSTR(jpeg_stream_size));
    std::lock_guard<std::mutex> lock(mutex_);
    // Every return below except the last one is a failure, so mark the stream invalid until it is fully parsed.
    parse_result_ = ParseResult::kInvalid;
    multi_scan_frame_ = false;
    coded_components_ = 0;
    if (jpeg_stream == nullptr) {
        CriticalLog(g_rocjpeg_logger, "Invalid argument!");
        FunctionExitLog(g_rocjpeg_logger);
        return false;
    }

    stream_ = jpeg_stream;
    stream_start_ = jpeg_stream;
    stream_length_ = jpeg_stream_size;
    stream_end_ = stream_ + stream_length_;

    jpeg_stream_parameters_ = {};
    bool soi_marker_found = false;
    bool sos_marker_found = false;
    bool sof_marker_found = false;
    bool dht_marker_found = false;
    bool dqt_marker_found = false;
    uint8_t marker;
    const uint8_t *next_chunck;
    int32_t chuck_len;

    // A JPEG needs at least the SOI and EOI markers to be well formed.
    if (stream_length_ < 4) {
        ErrorLog(g_rocjpeg_logger, "Invalid JPEG: stream is too small (" +
            ROCJPEG_TOSTR(stream_length_) + " bytes)!");
        FunctionExitLog(g_rocjpeg_logger);
        return false;
    }

    // The first two bytes of a JPEG must be 0XFFD8
    if (*stream_ != 0xFF || *(stream_ + 1) != SOI) {
        ErrorLog(g_rocjpeg_logger, "Invalid JPEG!");
        FunctionExitLog(g_rocjpeg_logger);
        return false;
    }

    soi_marker_found = ParseSOI();
    if (!soi_marker_found) {
        ErrorLog(g_rocjpeg_logger, "Failed to find the SOI marker!");
    }

    while (!sos_marker_found && stream_ < stream_end_) {
        // ISO/IEC 10918-1 B.1.1.3: every marker is a 0xFF byte followed by a code
        // that is neither 0x00 nor 0xFF, and a marker may be preceded by any
        // number of additional 0xFF fill bytes. Skip the fill without running off
        // the end of the buffer.
        const uint8_t *marker_prefix = stream_;
        while (stream_ < stream_end_ && *stream_ == 0xFF) {
            stream_++;
        }
        if (stream_ == marker_prefix) {
            ErrorLog(g_rocjpeg_logger, "Invalid JPEG: marker at offset " +
                ROCJPEG_TOSTR(static_cast<uint32_t>(stream_ - stream_start_)) +
                " is not preceded by the 0xFF prefix byte!");
            FunctionExitLog(g_rocjpeg_logger);
            return false;
        }
        if (stream_ >= stream_end_) {
            ErrorLog(g_rocjpeg_logger, "Truncated JPEG: no marker found before the end of the stream!");
            FunctionExitLog(g_rocjpeg_logger);
            return false;
        }
        marker = *stream_++;

        // A 0x00 following the prefix is a stuffed byte belonging to entropy-coded
        // data, not a marker, so it has no place in the header sequence.
        if (marker == 0x00) {
            ErrorLog(g_rocjpeg_logger, "Invalid JPEG: byte stuffing (0xFF00) found outside of entropy-coded data!");
            FunctionExitLog(g_rocjpeg_logger);
            return false;
        }

        // EOI ends the image, so reaching it before the scan means the stream
        // carries no entropy-coded data at all.
        if (marker == EOI) {
            ErrorLog(g_rocjpeg_logger, "Invalid JPEG: EOI encountered before the SOS marker!");
            FunctionExitLog(g_rocjpeg_logger);
            return false;
        }

        // The remaining standalone markers (TEM, RST0-RST7, SOI) carry neither a
        // length field nor a payload, so there is nothing to skip past.
        if (marker == 0x01 || (marker >= 0xD0 && marker <= SOI)) {
            continue;
        }

        // Every other marker is followed by a 16-bit big-endian segment length
        // that includes the two length bytes themselves. Compare the remaining
        // distance rather than forming stream_ + 2, which would be undefined
        // when fewer than two bytes are left.
        if (stream_end_ - stream_ < 2) {
            ErrorLog(g_rocjpeg_logger, "Truncated JPEG: marker segment length runs past the end of the stream!");
            FunctionExitLog(g_rocjpeg_logger);
            return false;
        }
        chuck_len = swap_bytes(stream_);
        if (chuck_len < 2 || chuck_len > stream_end_ - stream_) {
            ErrorLog(g_rocjpeg_logger, "Invalid JPEG: marker segment length (" +
                ROCJPEG_TOSTR(chuck_len) + ") is out of bounds!");
            FunctionExitLog(g_rocjpeg_logger);
            return false;
        }
        next_chunck = stream_ + chuck_len;

        // Frame headers are handled ahead of the switch because they are a range
        // of marker codes rather than a single one. Matching only SOF0 and SOF2
        // would leave the other twelve to fall through as unknown segments, and
        // an unknown segment is skipped: a stream could then pair a valid SOF0
        // with an SOF1 and carry two frame headers past both checks below.
        if (IsFrameMarker(marker)) {
            // Of the frame headers only SOF0 names a coding process this library
            // decodes. The rest are rejected on the marker alone, whether or not
            // a frame has already been seen, since none of them describes a
            // stream the decoder could go on to handle.
            if (marker != SOF) {
                if (marker == SOF2) {
                    ErrorLog(g_rocjpeg_logger, "Progressive JPEG is not supported!");
                } else {
                    std::ostringstream oss;
                    oss << "Unsupported JPEG: frame header 0xFF" << std::uppercase << std::hex
                        << static_cast<int>(marker)
                        << " names a coding process other than baseline sequential DCT!";
                    ErrorLog(g_rocjpeg_logger, oss.str());
                }
                FunctionExitLog(g_rocjpeg_logger);
                return false;
            }
            // ISO/IEC 10918-1 B.2: a baseline image has exactly one frame.
            // A second frame header is not just redundant - ParseSOF writes
            // only the components it declares, so a shorter frame behind a
            // longer one leaves the earlier frame's sampling factors in the
            // unused slots. GetChromaSubsampling reads components 1 and 2
            // unconditionally and matches 4:0:0 on their factors being
            // zero, so a one-component frame behind a three-component one
            // is classified as a colour subsampling: num_components says 1
            // while chroma_subsampling says 4:2:0, and the decoder then
            // allocates and copies out a chroma plane nothing ever wrote.
            if (sof_marker_found) {
                ErrorLog(g_rocjpeg_logger, "Invalid JPEG: the stream has more than one frame header!");
                FunctionExitLog(g_rocjpeg_logger);
                return false;
            }
            if (!ParseSOF()) {
                FunctionExitLog(g_rocjpeg_logger);
                return false;
            }
            sof_marker_found = true;
            stream_ = next_chunck;
            continue;
        }

        switch (marker) {
            case DHT:
                if (!ParseDHT()) {
                    FunctionExitLog(g_rocjpeg_logger);
                    return false;
                }
                dht_marker_found = true;
                break;
            case DQT:
                if (!ParseDQT()) {
                    FunctionExitLog(g_rocjpeg_logger);
                    return false;
                }
                dqt_marker_found = true;
                break;
            case DRI:
                if (!ParseDRI()) {
                    FunctionExitLog(g_rocjpeg_logger);
                    return false;
                }
                break;
            case SOS:
                if (!ParseSOS()) {
                    FunctionExitLog(g_rocjpeg_logger);
                    return false;
                }
                sos_marker_found = true;
                break;
            default:
                break;
        }
        stream_ = next_chunck;
    }

    // The loop also exits when the buffer runs out, so an absent scan has to be
    // rejected explicitly - otherwise the stream would be reported as parsed
    // with an empty slice and no entropy-coded data to decode.
    if (!sos_marker_found) {
        ErrorLog(g_rocjpeg_logger, "Didn't find the SOS marker!");
        FunctionExitLog(g_rocjpeg_logger);
        return false;
    }
    if (!dht_marker_found) {
        ErrorLog(g_rocjpeg_logger, "Didn't find any Huffman table!");
        FunctionExitLog(g_rocjpeg_logger);
        return false;
    }
    if (!dqt_marker_found) {
        ErrorLog(g_rocjpeg_logger, "Didn't find any quantization table!");
        FunctionExitLog(g_rocjpeg_logger);
        return false;
    }

    if (!ParseEOI()) {
        FunctionExitLog(g_rocjpeg_logger);
        return false;
    }

    if (multi_scan_frame_) {
        if (!ParseRemainingScans()) {
            FunctionExitLog(g_rocjpeg_logger);
            return false;
        }
        ErrorLog(g_rocjpeg_logger, "Unsupported JPEG: the first scan codes only some of the " +
            ROCJPEG_TOSTR(static_cast<int>(jpeg_stream_parameters_.picture_parameter_buffer.num_components)) +
            " frame components, so the image is coded in more than one scan, which is not supported!");
        parse_result_ = ParseResult::kNotSupported;
        FunctionExitLog(g_rocjpeg_logger);
        return false;
    }

    parse_result_ = ParseResult::kParsed;
    FunctionExitLog(g_rocjpeg_logger);
    return true;
}

/**
 * @brief Parses the Start of Image (SOI) marker in the JPEG stream.
 *
 * This function searches for the SOI marker (0xFFD8) in the JPEG stream and updates the stream pointer accordingly.
 *
 * @return true if the SOI marker is found and the stream pointer is updated, false otherwise.
 */
bool RocJpegStreamParser::ParseSOI() {
    if (stream_ == nullptr) {
        return false;
    }
    // stream_ + 1 must stay addressable, so stop one byte before the end.
    while (stream_end_ - stream_ > 1 && !(*stream_ == 0xFF && *(stream_ + 1) == SOI)) {
        stream_++;
    }
    if (stream_end_ - stream_ <= 1) {
        return false;
    }
    stream_ += 2;

    return true;
}

/**
 * @brief Parses the Start of Frame (SOF) marker in the JPEG stream.
 *
 * This function reads and processes the SOF marker in the JPEG stream. It extracts
 * information such as picture height, picture width, number of components, component
 * IDs, sampling factors, and quantization table selectors. It also calculates the
 * number of MCU (Minimum Coded Unit) blocks in the image and determines the chroma
 * subsampling scheme.
 *
 * @return true if the SOF marker is successfully parsed, false otherwise.
 */
bool RocJpegStreamParser::ParseSOF() {
    uint32_t component_id, sampling_factor;
    uint8_t quantiser_table_selector;

    if (stream_ == nullptr) {
        return false;
    }

    const uint8_t *sof_header = stream_;

    // The caller has verified that [stream_, stream_ + frame_length) is inside the
    // buffer; check that the segment is large enough for the fixed SOF header.
    uint16_t frame_length = swap_bytes(stream_);
    if (frame_length < 8) {
        ErrorLog(g_rocjpeg_logger, "Truncated JPEG: SOF segment too small (" +
            ROCJPEG_TOSTR(frame_length) + " bytes)!");
        return false;
    }

    jpeg_stream_parameters_.picture_parameter_buffer.picture_height = swap_bytes(stream_ + 3);
    jpeg_stream_parameters_.picture_parameter_buffer.picture_width = swap_bytes(stream_ + 5);
    jpeg_stream_parameters_.picture_parameter_buffer.num_components = stream_[7];

    // Clamp SOF dimensions to the safe JPEG maximum (ISO 10918-1 allows up to
    // 65535, but values that large cause downstream arithmetic to overflow).
    static constexpr uint16_t kMaxSafeDimension = MAX_SAFE_DIMENSION;
    if (jpeg_stream_parameters_.picture_parameter_buffer.picture_width > kMaxSafeDimension ||
        jpeg_stream_parameters_.picture_parameter_buffer.picture_height > kMaxSafeDimension) {
        ErrorLog(g_rocjpeg_logger, "JPEG dimensions exceed safe maximum (" +
            ROCJPEG_TOSTR(kMaxSafeDimension) + "): " +
            ROCJPEG_TOSTR(jpeg_stream_parameters_.picture_parameter_buffer.picture_width) + "x" +
            ROCJPEG_TOSTR(jpeg_stream_parameters_.picture_parameter_buffer.picture_height));
        return false;
    }
    if (jpeg_stream_parameters_.picture_parameter_buffer.picture_width == 0 ||
        jpeg_stream_parameters_.picture_parameter_buffer.picture_height == 0) {
        ErrorLog(g_rocjpeg_logger, "JPEG has zero dimension!");
        return false;
    }

    // A frame with no components has nothing to decode, and leaves every
    // sampling factor at zero for the divisions further down.
    if (jpeg_stream_parameters_.picture_parameter_buffer.num_components == 0) {
        ErrorLog(g_rocjpeg_logger, "Invalid JPEG: the frame header declares no components!");
        return false;
    }

    if (jpeg_stream_parameters_.picture_parameter_buffer.num_components > NUM_COMPONENTS - 1) {
        ErrorLog(g_rocjpeg_logger, "Unsupported JPEG: " +
            ROCJPEG_TOSTR(static_cast<int>(jpeg_stream_parameters_.picture_parameter_buffer.num_components)) +
            " components found (CMYK/YCCK not supported, only YCbCr/grayscale with up to 3 components)!");
        return false;
    }

    // Each component contributes a 3-byte descriptor after the 8-byte header.
    if (frame_length < 8 + 3 * jpeg_stream_parameters_.picture_parameter_buffer.num_components) {
        ErrorLog(g_rocjpeg_logger, "Truncated JPEG: SOF segment too small for " +
            ROCJPEG_TOSTR(static_cast<int>(jpeg_stream_parameters_.picture_parameter_buffer.num_components)) +
            " component descriptors!");
        return false;
    }

    stream_ += 8;

    for (int32_t i = 0; i < jpeg_stream_parameters_.picture_parameter_buffer.num_components; i++) {
        component_id = *stream_++;
        sampling_factor = *stream_++;
        quantiser_table_selector = *stream_++;

        jpeg_stream_parameters_.picture_parameter_buffer.components[i].component_id = component_id;
        if (quantiser_table_selector >= NUM_COMPONENTS) {
            ErrorLog(g_rocjpeg_logger,"invalid number of the quantization table!");
            return false;
        }
        jpeg_stream_parameters_.picture_parameter_buffer.components[i].v_sampling_factor = sampling_factor & 0xF;
        jpeg_stream_parameters_.picture_parameter_buffer.components[i].h_sampling_factor = sampling_factor >> 4;
        jpeg_stream_parameters_.picture_parameter_buffer.components[i].quantiser_table_selector = quantiser_table_selector;

        // ISO/IEC 10918-1 B.2.2: H and V are in the range 1 to 4 for every
        // component of the frame, not just the first one. Checking only
        // component 0 would let the chroma factors be zero, which
        // GetChromaSubsampling reads as 4:0:0 and so turns a multi-component
        // frame header into what looks like a valid grayscale image.
        const uint8_t h_factor = jpeg_stream_parameters_.picture_parameter_buffer.components[i].h_sampling_factor;
        const uint8_t v_factor = jpeg_stream_parameters_.picture_parameter_buffer.components[i].v_sampling_factor;
        if (h_factor < 1 || h_factor > 4 || v_factor < 1 || v_factor > 4) {
            ErrorLog(g_rocjpeg_logger, "Invalid SOF sampling factor for component " + ROCJPEG_TOSTR(i) +
                " (H=" + ROCJPEG_TOSTR(static_cast<int>(h_factor)) +
                ", V=" + ROCJPEG_TOSTR(static_cast<int>(v_factor)) + "); both must be between 1 and 4!");
            return false;
        }
    }

    // ISO/IEC 10918-1 A.2.2: an interleaved MCU holds sum(H_i * V_i) blocks and
    // that total shall not exceed 10. The per-component range check above is not
    // enough on its own, because every factor can sit inside 1 to 4 while the
    // products still add up past the limit: three 4x4 components describe a
    // 48-block MCU, which GetChromaSubsampling happily classifies as 4:4:4. The
    // components of a baseline frame are all carried in one interleaved scan, so
    // the frame is where the limit can be applied.
    //
    // Only when the frame has more than one component, though. A.2.2 is the
    // interleaved case; a single-component scan is non-interleaved and A.2.1
    // gives it an MCU of exactly one data unit whatever H and V say. Summing the
    // products there would reject 4x4 grayscale, which is one of the two
    // layouts GetChromaSubsampling maps to 4:0:0.
    uint32_t blocks_per_mcu = 0;
    for (int32_t i = 0; i < jpeg_stream_parameters_.picture_parameter_buffer.num_components; i++) {
        blocks_per_mcu += jpeg_stream_parameters_.picture_parameter_buffer.components[i].h_sampling_factor *
                          jpeg_stream_parameters_.picture_parameter_buffer.components[i].v_sampling_factor;
    }
    if (jpeg_stream_parameters_.picture_parameter_buffer.num_components > 1 &&
        blocks_per_mcu > MAX_BLOCKS_PER_MCU) {
        ErrorLog(g_rocjpeg_logger, "Invalid JPEG: the frame header describes an MCU of " +
            ROCJPEG_TOSTR(static_cast<int>(blocks_per_mcu)) + " blocks; at most " +
            ROCJPEG_TOSTR(static_cast<int>(MAX_BLOCKS_PER_MCU)) + " are allowed!");
        return false;
    }

    uint8_t max_h_factor = jpeg_stream_parameters_.picture_parameter_buffer.components[0].h_sampling_factor;
    uint8_t max_v_factor = jpeg_stream_parameters_.picture_parameter_buffer.components[0].v_sampling_factor;

    // Compute pixel-count product in 64-bit to detect overflow before it
    // propagates to allocations. Reject images whose raw pixel footprint
    // (width * height * num_components) would exceed SIZE_MAX/4.
    {
        uint64_t w = jpeg_stream_parameters_.picture_parameter_buffer.picture_width;
        uint64_t h = jpeg_stream_parameters_.picture_parameter_buffer.picture_height;
        uint64_t nf = jpeg_stream_parameters_.picture_parameter_buffer.num_components;
        uint64_t pixel_count = w * h * nf;
        constexpr uint64_t kMaxPixelCount = static_cast<uint64_t>(SIZE_MAX) / 4;
        if (pixel_count > kMaxPixelCount) {
            ErrorLog(g_rocjpeg_logger, "JPEG pixel count (" + ROCJPEG_TOSTR(pixel_count) +
                ") exceeds safe allocation limit!");
            return false;
        }
    }

    {
        uint64_t mcus_h = (static_cast<uint64_t>(jpeg_stream_parameters_.picture_parameter_buffer.picture_width)  + max_h_factor * 8u - 1u) / (max_h_factor * 8u);
        uint64_t mcus_v = (static_cast<uint64_t>(jpeg_stream_parameters_.picture_parameter_buffer.picture_height) + max_v_factor * 8u - 1u) / (max_v_factor * 8u);
        uint64_t total_mcus = mcus_h * mcus_v;
        if (total_mcus > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
            ErrorLog(g_rocjpeg_logger, "JPEG MCU count overflows uint32_t!");
            return false;
        }
        jpeg_stream_parameters_.slice_parameter_buffer.num_mcus = static_cast<uint32_t>(total_mcus);
    }

    jpeg_stream_parameters_.chroma_subsampling = GetChromaSubsampling(jpeg_stream_parameters_.picture_parameter_buffer.components[0].h_sampling_factor,
                                                                      jpeg_stream_parameters_.picture_parameter_buffer.components[1].h_sampling_factor,
                                                                      jpeg_stream_parameters_.picture_parameter_buffer.components[2].h_sampling_factor,
                                                                      jpeg_stream_parameters_.picture_parameter_buffer.components[0].v_sampling_factor,
                                                                      jpeg_stream_parameters_.picture_parameter_buffer.components[1].v_sampling_factor,
                                                                      jpeg_stream_parameters_.picture_parameter_buffer.components[2].v_sampling_factor);

    if (jpeg_stream_parameters_.chroma_subsampling == CSS_411) {
        ErrorLog(g_rocjpeg_logger, "Unsupported chroma subsampling: 4:1:1 is not supported!");
        return false;
    }
    if (jpeg_stream_parameters_.chroma_subsampling == CSS_UNKNOWN) {
        uint8_t num_comp = jpeg_stream_parameters_.picture_parameter_buffer.num_components;
        std::string msg = "Unsupported chroma subsampling: unrecognized sampling factors "
            "(Y=" + ROCJPEG_TOSTR(static_cast<int>(jpeg_stream_parameters_.picture_parameter_buffer.components[0].h_sampling_factor)) +
            "x"  + ROCJPEG_TOSTR(static_cast<int>(jpeg_stream_parameters_.picture_parameter_buffer.components[0].v_sampling_factor));
        if (num_comp > 1) {
            msg += ", Cb=" + ROCJPEG_TOSTR(static_cast<int>(jpeg_stream_parameters_.picture_parameter_buffer.components[1].h_sampling_factor)) +
                   "x"     + ROCJPEG_TOSTR(static_cast<int>(jpeg_stream_parameters_.picture_parameter_buffer.components[1].v_sampling_factor)) +
                   ", Cr=" + ROCJPEG_TOSTR(static_cast<int>(jpeg_stream_parameters_.picture_parameter_buffer.components[2].h_sampling_factor)) +
                   "x"     + ROCJPEG_TOSTR(static_cast<int>(jpeg_stream_parameters_.picture_parameter_buffer.components[2].v_sampling_factor));
        }
        msg += ")!";
        ErrorLog(g_rocjpeg_logger, msg);
        return false;
    }

    if (g_rocjpeg_logger.GetLogLevel() >= kRocJpegLogDebug) {
        // CSS_411 and CSS_UNKNOWN already returned false above, so only indices 0-3,5 are reachable.
        static const char* css_names[] = { "4:4:4", "4:4:0", "4:2:2", "4:2:0", "4:1:1", "4:0:0" };
        int css_idx = static_cast<int>(jpeg_stream_parameters_.chroma_subsampling);
        uint32_t sof_offset = static_cast<uint32_t>(sof_header - stream_start_) - 2;
        uint8_t precision = sof_header[2];
        uint16_t width = jpeg_stream_parameters_.picture_parameter_buffer.picture_width;
        uint16_t height = jpeg_stream_parameters_.picture_parameter_buffer.picture_height;
        uint8_t num_comp = jpeg_stream_parameters_.picture_parameter_buffer.num_components;
        std::ostringstream oss;
        oss << std::uppercase << std::hex << std::setfill('0');
        oss << "\n*** Marker: SOF0 (Baseline DCT) (xFFC0) ***"
            << "\n  OFFSET: 0x" << std::setw(8) << sof_offset
            << "\n  Frame header length = " << std::dec << frame_length
            << "\n  Precision = " << static_cast<int>(precision)
            << "\n  Number of Lines = " << height
            << "\n  Samples per Line = " << width
            << "\n  Image Size = " << width << " x " << height
            << "\n  Chroma subsampling: " << css_names[css_idx]
            << "\n  Raw Image Orientation = " << (width >= height ? "Landscape" : "Portrait")
            << "\n  Number of Img components = " << static_cast<int>(num_comp);
        static const char* comp_labels[] = { "Lum: Y", "Chrom: Cb", "Chrom: Cr" };
        uint8_t max_h = jpeg_stream_parameters_.picture_parameter_buffer.components[0].h_sampling_factor;
        uint8_t max_v = jpeg_stream_parameters_.picture_parameter_buffer.components[0].v_sampling_factor;
        for (int i = 0; i < num_comp; i++) {
            auto& c = jpeg_stream_parameters_.picture_parameter_buffer.components[i];
            uint8_t samp_fac_byte = (c.h_sampling_factor << 4) | c.v_sampling_factor;
            uint8_t subsamp_h = (c.h_sampling_factor > 0) ? max_h / c.h_sampling_factor : 0;
            uint8_t subsamp_v = (c.v_sampling_factor > 0) ? max_v / c.v_sampling_factor : 0;
            const char* comp_label = (i < 3) ? comp_labels[i] : "Unknown";
            oss << "\n    Component[" << std::dec << (i + 1) << "]: "
                << "ID=0x" << std::hex << std::setw(2) << std::setfill('0') << static_cast<int>(c.component_id)
                << ", Samp Fac=0x" << std::setw(2) << static_cast<int>(samp_fac_byte)
                << " (Subsamp " << std::dec << static_cast<int>(subsamp_h)
                << " x " << static_cast<int>(subsamp_v) << ")"
                << ", Quant Tbl Sel=0x" << std::hex << std::setw(2) << static_cast<int>(c.quantiser_table_selector)
                << " (" << comp_label << ")";
        }
        DebugLog(g_rocjpeg_logger, oss.str());
    }

    return true;
}

/**
 * @brief Parses the DQT (Define Quantization Table) segment of a JPEG stream.
 *
 * This function reads the quantization tables from the JPEG stream and stores them in the
 * `jpeg_stream_parameters_.quantization_matrix_buffer` data structure.
 *
 * @return `true` if the DQT segment is successfully parsed, `false` otherwise.
 */
bool RocJpegStreamParser::ParseDQT() {
    int32_t quantization_table_index = 0;
    const uint8_t *dqt_block_end;

    if (stream_ == nullptr) {
        return false;
    }

    uint16_t table_length = swap_bytes(stream_);
    if (table_length < 2 || table_length > stream_end_ - stream_) {
        ErrorLog(g_rocjpeg_logger, "Invalid DQT marker length!");
        return false;
    }
    dqt_block_end = stream_ + table_length;
    uint32_t dqt_offset = static_cast<uint32_t>(stream_ - stream_start_) - 2;
    stream_ += 2;

    while (stream_ < dqt_block_end) {
        if (dqt_block_end - stream_ < 1 + 64) {
            ErrorLog(g_rocjpeg_logger, "Truncated JPEG: DQT segment too small to contain a complete quantization table!");
            return false;
        }
        quantization_table_index = *stream_++;
        if (quantization_table_index >> 4) {
            ErrorLog(g_rocjpeg_logger,"16 bits quantization table is not supported!");
            return false;
        }
        if (quantization_table_index >= 4) {
            ErrorLog(g_rocjpeg_logger,"invalid number of quantization table!");
            return false;
        }

        std::memcpy(jpeg_stream_parameters_.quantization_matrix_buffer.quantiser_table[quantization_table_index & 0x0F], stream_, 64);
        jpeg_stream_parameters_.quantization_matrix_buffer.load_quantiser_table[quantization_table_index & 0x0F] = 1;

        if (g_rocjpeg_logger.GetLogLevel() >= kRocJpegLogDebug) {
            int tbl_id = quantization_table_index & 0x0F;
            const uint8_t *tbl = jpeg_stream_parameters_.quantization_matrix_buffer.quantiser_table[tbl_id];
            // Standard IJG reference quantization tables (quality=50 baseline).
            // scaling = mean(100 * actual[i] / ref[i])
            static const uint8_t k_std_luma[64] = {
                16, 11, 10, 16, 24, 40, 51, 61,
                12, 12, 14, 19, 26, 58, 60, 55,
                14, 13, 16, 24, 40, 57, 69, 56,
                14, 17, 22, 29, 51, 87, 80, 62,
                18, 22, 37, 56, 68,109,103, 77,
                24, 35, 55, 64, 81,104,113, 92,
                49, 64, 78, 87,103,121,120,101,
                72, 92, 95, 98,112,100,103, 99
            };
            static const uint8_t k_std_chroma[64] = {
                17, 18, 24, 47, 99, 99, 99, 99,
                18, 21, 26, 66, 99, 99, 99, 99,
                24, 26, 56, 99, 99, 99, 99, 99,
                47, 66, 99, 99, 99, 99, 99, 99,
                99, 99, 99, 99, 99, 99, 99, 99,
                99, 99, 99, 99, 99, 99, 99, 99,
                99, 99, 99, 99, 99, 99, 99, 99,
                99, 99, 99, 99, 99, 99, 99, 99
            };
            const uint8_t *ref = (tbl_id == 0) ? k_std_luma : k_std_chroma;
            double sum = 0.0;
            for (int k = 0; k < 64; k++) sum += 100.0 * tbl[k] / ref[k];
            double scaling = sum / 64.0;
            double var_sum = 0.0;
            for (int k = 0; k < 64; k++) {
                double d = 100.0 * tbl[k] / ref[k] - scaling;
                var_sum += d * d;
            }
            double variance = var_sum / 64.0;
            // Quality: all-1s table is the minimum possible (Q=100); otherwise use IJG inverse formula.
            bool all_min = true;
            for (int k = 0; k < 64; k++) { if (tbl[k] != 1) { all_min = false; break; } }
            double quality;
            if (all_min) quality = 100.0;
            else if (scaling < 100.0) quality = std::max(0.0, (200.0 - scaling) / 2.0);
            else quality = std::max(0.0, 5000.0 / scaling);

            std::string dest_label = (tbl_id == 0) ? "Luminance" : "Chrominance";
            std::ostringstream oss;
            oss << std::uppercase << std::hex << std::setfill('0');
            oss << "\n*** Marker: DQT (xFFDB) ***"
                << "\n  Define a Quantization Table."
                << "\n  OFFSET: 0x" << std::setw(8) << dqt_offset
                << "\n  Table length = " << std::dec << table_length
                << "\n  ----"
                << "\n  Precision=8 bits"
                << "\n  Destination ID=" << tbl_id << " (" << dest_label << ")";
            for (int row = 0; row < 8; row++) {
                oss << "\n    DQT, Row #" << row << ":";
                for (int col = 0; col < 8; col++) {
                    oss << " " << std::setw(3) << std::setfill(' ') << static_cast<int>(tbl[row * 8 + col]);
                }
            }
            oss << std::fixed << std::setprecision(2)
                << "\n    Approx quality factor = " << quality
                << " (scaling=" << scaling << " variance=" << variance << ")";
            DebugLog(g_rocjpeg_logger, oss.str());
        }

        stream_ += 64;
    }

    return true;
}

/**
 * @brief Parses the Define Huffman Table (DHT) segment in the JPEG stream.
 *
 * This function reads and processes the DHT segment in the JPEG stream. It extracts the Huffman table
 * information and stores it in the `jpeg_stream_parameters_.huffman_table_buffer` data structure.
 *
 * @return `true` if the DHT segment is successfully parsed, `false` otherwise.
 */
bool RocJpegStreamParser::ParseDHT() {
    uint32_t count, i;
    int32_t length, index;
    uint8_t ac_huffman_table, huffman_table_id;

    if (stream_ == nullptr) {
        return false;
    }

    const uint8_t *dht_header = stream_;
    uint16_t segment_length = swap_bytes(stream_);
    if (segment_length < 2 || segment_length > stream_end_ - stream_) {
        ErrorLog(g_rocjpeg_logger, "Invalid DHT marker length!");
        return false;
    }
    length = static_cast<int32_t>(segment_length) - 2;
    stream_ += 2;

    const uint8_t *dht_block_end = dht_header + segment_length;

    while (length > 0) {
        // Each table needs at least the 1-byte class/id plus the 16 code counts.
        if (length < 17) {
            ErrorLog(g_rocjpeg_logger, "Truncated JPEG: DHT segment too small to contain a Huffman table header!");
            return false;
        }
        index = *stream_++;

        ac_huffman_table = index & 0xF0;
        huffman_table_id = index & 0x0F;

        if (huffman_table_id >= HUFFMAN_TABLES) {
            ErrorLog(g_rocjpeg_logger,"invalid number of Huffman table!");
            return false;
        }

        if (ac_huffman_table) {
            std::memcpy(jpeg_stream_parameters_.huffman_table_buffer.huffman_table[huffman_table_id].num_ac_codes, stream_, 16);
        } else {
            std::memcpy(jpeg_stream_parameters_.huffman_table_buffer.huffman_table[huffman_table_id].num_dc_codes, stream_, 16);
        }

        count = 0;
        for (i = 0; i < 16; i++) {
            count += *stream_++;
        }

        // The value bytes must fit inside the remaining DHT segment.
        if (count > static_cast<uint32_t>(length - 17) ||
            count > static_cast<uint32_t>(dht_block_end - stream_)) {
            ErrorLog(g_rocjpeg_logger, "Truncated JPEG: DHT code values run past the end of the segment!");
            return false;
        }

        if (ac_huffman_table) {
            if (count > AC_HUFFMAN_TABLE_VALUES_SIZE) {
                ErrorLog(g_rocjpeg_logger,"invalid AC Huffman table!");
                return false;
            }
            std::memcpy(jpeg_stream_parameters_.huffman_table_buffer.huffman_table[huffman_table_id].ac_values, stream_, count);
            jpeg_stream_parameters_.huffman_table_buffer.load_huffman_table[huffman_table_id] = 1;
        } else {
            if (count > DC_HUFFMAN_TABLE_VALUES_SIZE) {
                ErrorLog(g_rocjpeg_logger, "Invalid DC Huffman table!");
                return false;
            }
            std::memcpy(jpeg_stream_parameters_.huffman_table_buffer.huffman_table[huffman_table_id].dc_values, stream_, count);
            jpeg_stream_parameters_.huffman_table_buffer.load_huffman_table[huffman_table_id] = 1;
        }

        if (g_rocjpeg_logger.GetLogLevel() >= kRocJpegLogDebug) {
            uint32_t dht_offset = static_cast<uint32_t>(dht_header - stream_start_) - 2;
            uint16_t dht_length = swap_bytes(dht_header);
            // num_codes is the 16-byte array we copied just before the values
            const uint8_t *num_codes = ac_huffman_table
                ? jpeg_stream_parameters_.huffman_table_buffer.huffman_table[huffman_table_id].num_ac_codes
                : jpeg_stream_parameters_.huffman_table_buffer.huffman_table[huffman_table_id].num_dc_codes;
            const uint8_t *values = stream_;  // stream_ already advanced past 16 num_codes bytes, now at value bytes

            std::ostringstream oss;
            oss << std::uppercase << std::hex << std::setfill('0');
            oss << "\n*** Marker: DHT (Define Huffman Table) (xFFC4) ***"
                << "\n  OFFSET: 0x" << std::setw(8) << dht_offset
                << "\n  Huffman table length = " << std::dec << dht_length
                << "\n  ----"
                << "\n  Destination ID = " << static_cast<int>(huffman_table_id)
                << "\n  Class = " << (ac_huffman_table ? "1 (AC Table)" : "0 (DC / Lossless Table)");

            uint32_t val_idx = 0;
            uint32_t total_codes = 0;
            for (int bit = 1; bit <= 16; bit++) {
                uint8_t n = num_codes[bit - 1];
                total_codes += n;
                oss << "\n    Codes of length " << std::setw(2) << std::setfill('0') << bit
                    << " bits (" << std::setw(3) << std::setfill('0') << std::dec << static_cast<int>(n) << " total): ";
                // Print up to 16 values per row, wrap with indentation
                for (uint8_t v = 0; v < n; v++) {
                    if (v > 0 && v % 16 == 0) oss << "\n                                         ";
                    oss << std::uppercase << std::hex << std::setw(2) << std::setfill('0')
                        << static_cast<int>(values[val_idx]) << " ";
                    val_idx++;
                }
            }
            oss << "\n    Total number of codes: " << std::setw(3) << std::setfill('0') << std::dec << total_codes;
            DebugLog(g_rocjpeg_logger, oss.str());
        }

        length -= 1;
        length -= 16;
        length -= count;
        stream_ += count;
    }

    return true;
}

/**
 * @brief Parses the Start of Scan (SOS) marker in the JPEG stream.
 *
 * This function reads and processes the SOS marker in the JPEG stream.
 * It extracts the component IDs and Huffman table selectors for each component,
 * and performs various checks for validity.
 *
 * @return true if the SOS marker is successfully parsed, false otherwise.
 */
bool RocJpegStreamParser::ParseSOS() {
    uint32_t component_id, table;

    if (stream_ == nullptr) {
        return false;
    }

    const uint8_t *sos_header = stream_;
    uint16_t sos_length = swap_bytes(stream_);
    // Scan header: 2 length + 1 component count + 2 per component + 3 trailing
    // (Ss, Se, Ah/Al) bytes.
    if (sos_length < 6 || sos_length > stream_end_ - stream_) {
        ErrorLog(g_rocjpeg_logger, "Invalid SOS marker length!");
        return false;
    }
    uint32_t num_components = stream_[2];

    if (sos_length < 6 + 2 * num_components) {
        ErrorLog(g_rocjpeg_logger, "Truncated JPEG: SOS segment too small for " +
            ROCJPEG_TOSTR(num_components) + " component descriptors!");
        return false;
    }

    // ISO/IEC 10918-1 requires a scan to cover at least one component. A zero
    // count would otherwise be accepted and leave the slice parameters empty.
    if (num_components == 0) {
        ErrorLog(g_rocjpeg_logger, "Invalid JPEG: SOS declares zero scan components!");
        return false;
    }

    if (num_components > NUM_COMPONENTS - 1) {
        ErrorLog(g_rocjpeg_logger, "SOS has " + ROCJPEG_TOSTR(num_components) +
            " components, exceeds maximum supported (" + ROCJPEG_TOSTR(NUM_COMPONENTS - 1) + ")!");
        return false;
    }
    const uint32_t frame_components = jpeg_stream_parameters_.picture_parameter_buffer.num_components;
    if (num_components > frame_components) {
        ErrorLog(g_rocjpeg_logger, "Invalid JPEG: SOS component count (" + ROCJPEG_TOSTR(num_components) +
            ") exceeds SOF component count (" + ROCJPEG_TOSTR(frame_components) + ")!");
        return false;
    }
    // ISO/IEC 10918-1 A.2 and B.2.3: a sequential frame may be coded in several
    // scans, each holding some of the frame's components in frame order, for
    // example one scan per component (non-interleaved). Such a stream is valid,
    // but the decoder handles only a frame coded in a single scan that holds
    // every component, so it is reported as unsupported rather than invalid.
    // ParseJpegStream reports the stream as unsupported only after the checks
    // that follow the scan header and every later scan pass, so that a corrupt
    // stream stays invalid.
    if (num_components < frame_components) {
        if (!CheckMultiScanHeader(stream_)) {
            return false;
        }
        multi_scan_frame_ = true;
        return true;
    }
    jpeg_stream_parameters_.slice_parameter_buffer.num_components = num_components;

    stream_ += 3;
    for (uint32_t i = 0; i < num_components; i++) {
        component_id = *stream_++;
        table = *stream_++;
        jpeg_stream_parameters_.slice_parameter_buffer.components[i].component_selector = component_id;
        jpeg_stream_parameters_.slice_parameter_buffer.components[i].dc_table_selector = ((table >> 4) & 0x0F);
        jpeg_stream_parameters_.slice_parameter_buffer.components[i].ac_table_selector = (table & 0x0F);

        // ISO/IEC 10918-1 Table B.3: a baseline scan selects its DC and AC
        // Huffman tables from destinations 0 and 1 only, the same two that
        // ParseDHT accepts. Selectors 2 and 3 belong to the other coding
        // processes, so here they name a table that cannot have been defined.
        if ((table & 0xF) >= HUFFMAN_TABLES) {
            ErrorLog(g_rocjpeg_logger, "Invalid JPEG: SOS component " + ROCJPEG_TOSTR(i) +
                " selects AC Huffman table " + ROCJPEG_TOSTR(table & 0xF) +
                ", but baseline JPEG allows only tables 0 and 1!");
            return false;
        }
        if ((table >> 4) >= HUFFMAN_TABLES) {
            ErrorLog(g_rocjpeg_logger, "Invalid JPEG: SOS component " + ROCJPEG_TOSTR(i) +
                " selects DC Huffman table " + ROCJPEG_TOSTR(table >> 4) +
                ", but baseline JPEG allows only tables 0 and 1!");
            return false;
        }
        if (component_id != jpeg_stream_parameters_.picture_parameter_buffer.components[i].component_id) {
            ErrorLog(g_rocjpeg_logger,"component id mismatch between SOS and SOF marker!");
            return false;
        }
    }

    if (g_rocjpeg_logger.GetLogLevel() >= kRocJpegLogDebug) {
        uint32_t sos_offset = static_cast<uint32_t>(sos_header - stream_start_) - 2;
        // stream_ now points at Ss, Se, Ah/Al bytes
        uint8_t spectral_start = stream_[0];
        uint8_t spectral_end   = stream_[1];
        uint8_t succ_approx    = stream_[2];
        std::ostringstream oss;
        oss << std::uppercase << std::hex << std::setfill('0');
        oss << "\n*** Marker: SOS (Start of Scan) (xFFDA) ***"
            << "\n  OFFSET: 0x" << std::setw(8) << sos_offset
            << "\n  Scan header length = " << std::dec << sos_length
            << "\n  Number of img components = " << num_components;
        for (uint32_t i = 0; i < num_components; i++) {
            auto& c = jpeg_stream_parameters_.slice_parameter_buffer.components[i];
            oss << "\n    Component[" << std::dec << (i + 1) << "]: "
                << "selector=0x" << std::hex << std::setw(2) << static_cast<int>(c.component_selector)
                << ", table=" << std::dec << static_cast<int>(c.dc_table_selector) << "(DC)"
                << "," << static_cast<int>(c.ac_table_selector) << "(AC)";
        }
        oss << "\n  Spectral selection = " << std::dec << static_cast<int>(spectral_start)
            << " .. " << static_cast<int>(spectral_end)
            << "\n  Successive approximation = 0x" << std::hex << std::setw(2) << std::setfill('0')
            << static_cast<int>(succ_approx);
        DebugLog(g_rocjpeg_logger, oss.str());
    }

    // ISO/IEC 10918-1 B.2.2: component identifiers are labels whose only role
    // is to tie each scan component to its frame component, and the loop above
    // has already checked that the scan lists the frame's components in frame
    // order. The hardware decoder gave wrong pixels with SUCCESS for some
    // labels other than 1, 2, 3 (82,71,66 and 200,100,7, for example; on a
    // Radeon RX 7900 XT, every set with two labels equal in their two low
    // bits). Relabel the components 1 to n by position, which keeps the image
    // the same and gives the decoder the labels it decodes correctly.
    for (uint32_t i = 0; i < num_components; i++) {
        jpeg_stream_parameters_.picture_parameter_buffer.components[i].component_id = static_cast<uint8_t>(i + 1);
        jpeg_stream_parameters_.slice_parameter_buffer.components[i].component_selector = static_cast<uint8_t>(i + 1);
    }

    stream_ += 3;

    return true;
}


/**
 * @brief Checks one scan header of a frame coded in more than one scan.
 *
 * ISO/IEC 10918-1 B.2.3: each scan lists frame components in frame order and
 * selects baseline Huffman tables 0 or 1, and A.2 codes each component in
 * exactly one scan of a sequential frame. The components the scan codes are
 * added to coded_components_.
 *
 * @param scan_header A pointer to the scan header's length field. The caller has
 *        checked that the header fits in the stream and holds its components.
 * @return true if the scan header is valid, false otherwise.
 */
bool RocJpegStreamParser::CheckMultiScanHeader(const uint8_t *scan_header) {
    const uint32_t num_components = scan_header[2];
    const uint32_t frame_components = jpeg_stream_parameters_.picture_parameter_buffer.num_components;
    if (num_components == 0 || num_components > frame_components) {
        ErrorLog(g_rocjpeg_logger, "Invalid JPEG: a scan header has " + ROCJPEG_TOSTR(num_components) +
            " components, but the frame has " + ROCJPEG_TOSTR(frame_components) + "!");
        return false;
    }
    uint32_t frame_index = 0;
    for (uint32_t i = 0; i < num_components; i++) {
        const uint8_t scan_component_id = scan_header[3 + 2 * i];
        const uint8_t scan_table = scan_header[4 + 2 * i];
        if ((scan_table & 0xF) >= HUFFMAN_TABLES || (scan_table >> 4) >= HUFFMAN_TABLES) {
            ErrorLog(g_rocjpeg_logger, "Invalid JPEG: SOS component " + ROCJPEG_TOSTR(i) +
                " selects Huffman table byte " + ROCJPEG_TOSTR(static_cast<int>(scan_table)) +
                ", but baseline JPEG allows only tables 0 and 1!");
            return false;
        }
        while (frame_index < frame_components &&
               jpeg_stream_parameters_.picture_parameter_buffer.components[frame_index].component_id != scan_component_id) {
            frame_index++;
        }
        if (frame_index == frame_components) {
            ErrorLog(g_rocjpeg_logger, "Invalid JPEG: SOS component " + ROCJPEG_TOSTR(i) + " (id " +
                ROCJPEG_TOSTR(static_cast<int>(scan_component_id)) +
                ") is not a frame component or is out of frame order!");
            return false;
        }
        if (coded_components_ & (1u << frame_index)) {
            ErrorLog(g_rocjpeg_logger, "Invalid JPEG: frame component " + ROCJPEG_TOSTR(frame_index) + " (id " +
                ROCJPEG_TOSTR(static_cast<int>(scan_component_id)) + ") is coded in more than one scan!");
            return false;
        }
        coded_components_ |= 1u << frame_index;
        frame_index++;
    }
    return true;
}

/**
 * @brief Checks the scans that follow the first scan of a frame coded in more
 *        than one scan.
 *
 * Walks the stream from the first scan's entropy-coded data to the EOI marker,
 * or to the end of the stream. Between scans only marker segments may appear,
 * each with a length that fits in the stream, and a second frame header or SOI
 * is invalid. DHT, DQT and DRI segments get the same checks as before the first
 * scan. Every scan header is checked with CheckMultiScanHeader, every scan
 * must carry entropy-coded data, and every frame component must be coded by one
 * of the scans.
 *
 * @return true if the later scans are valid and code every frame component, false otherwise.
 */
bool RocJpegStreamParser::ParseRemainingScans() {
    const uint8_t *p = jpeg_stream_parameters_.slice_data_buffer;
    bool in_scan = true;
    // ParseEOI has already found entropy-coded data in the first scan. As there,
    // fill bytes and restart markers do not count as coded data.
    bool scan_has_data = true;
    while (p != nullptr && p < stream_end_) {
        if (*p != 0xFF) {
            if (!in_scan) {
                ErrorLog(g_rocjpeg_logger, "Invalid JPEG: data at offset " +
                    ROCJPEG_TOSTR(static_cast<uint32_t>(p - stream_start_)) + " is outside of any scan!");
                return false;
            }
            scan_has_data = true;
            p++;
            continue;
        }
        // Any number of 0xFF fill bytes may precede a marker (B.1.1.2).
        while (p < stream_end_ && *p == 0xFF) {
            p++;
        }
        if (p >= stream_end_) {
            // A trailing 0xFF run is fill or a truncated marker, as in ParseEOI.
            break;
        }
        const uint8_t marker = *p++;
        if (marker == 0x00 || (marker >= RST0 && marker <= RST7)) {
            // Byte stuffing and restart markers belong to entropy-coded data.
            if (!in_scan) {
                ErrorLog(g_rocjpeg_logger, "Invalid JPEG: entropy-coded data outside of any scan!");
                return false;
            }
            if (marker == 0x00) {
                scan_has_data = true;
            }
            continue;
        }
        if (marker == 0x01) {
            continue;
        }
        // Any other marker ends the current scan, which must have coded data.
        if (in_scan && !scan_has_data) {
            break;
        }
        if (marker == EOI) {
            break;
        }
        if (marker == SOI || IsFrameMarker(marker)) {
            ErrorLog(g_rocjpeg_logger, "Invalid JPEG: SOI or a frame header follows the first scan!");
            return false;
        }
        if (stream_end_ - p < 2) {
            ErrorLog(g_rocjpeg_logger, "Truncated JPEG: marker segment length runs past the end of the stream!");
            return false;
        }
        const uint16_t length = swap_bytes(p);
        if (length < 2 || length > stream_end_ - p) {
            ErrorLog(g_rocjpeg_logger, "Invalid JPEG: marker segment length (" + ROCJPEG_TOSTR(length) +
                ") after the first scan is out of bounds!");
            return false;
        }
        if (marker == SOS) {
            if (length < 6 || length < 6 + 2 * static_cast<uint32_t>(p[2])) {
                ErrorLog(g_rocjpeg_logger, "Truncated JPEG: a later SOS segment is too small for its components!");
                return false;
            }
            if (!CheckMultiScanHeader(p)) {
                return false;
            }
            in_scan = true;
            scan_has_data = false;
        } else {
            if (marker == DHT || marker == DQT || marker == DRI) {
                // The parsers start at the segment length, like in ParseJpegStream.
                // Tables they store don't matter, since this stream fails to parse.
                stream_ = p;
                const bool segment_valid = marker == DHT ? ParseDHT() : (marker == DQT ? ParseDQT() : ParseDRI());
                if (!segment_valid) {
                    return false;
                }
            }
            in_scan = false;
        }
        p += length;
    }
    if (in_scan && !scan_has_data) {
        ErrorLog(g_rocjpeg_logger, "Invalid JPEG: a scan after the first one contains no entropy-coded data!");
        return false;
    }
    const uint32_t frame_components = jpeg_stream_parameters_.picture_parameter_buffer.num_components;
    if (coded_components_ != (1u << frame_components) - 1) {
        ErrorLog(g_rocjpeg_logger, "Invalid JPEG: the scans do not code every frame component!");
        return false;
    }
    return true;
}

/**
 * @brief Parses the Define Restart Interval (DRI) marker in the JPEG stream.
 *
 * This function reads the length field of the DRI marker and checks if it is valid.
 * If the length is valid, it updates the restart interval value in the slice parameter buffer.
 *
 * @return true if the DRI marker is successfully parsed, false otherwise.
 */
bool RocJpegStreamParser::ParseDRI() {
    uint32_t length;

    if (stream_ == nullptr) {
        return false;
    }

    length = swap_bytes(stream_);
    if (length != 4) {
        ErrorLog(g_rocjpeg_logger,"invalid size for DRI marker");
        return false;
    }
    if (stream_end_ - stream_ < 4) {
        ErrorLog(g_rocjpeg_logger, "Truncated JPEG: DRI marker runs past the end of the stream!");
        return false;
    }

    jpeg_stream_parameters_.slice_parameter_buffer.restart_interval = swap_bytes(stream_ + 2);

    return true;
}

/**
 * @brief Parses the End of Image (EOI) marker in the JPEG stream.
 *
 * This function searches for the EOI marker in the JPEG stream and updates the slice data buffer
 * and slice data size in the jpeg_stream_parameters_ structure.
 *
 * @return true if the EOI marker is found and the slice data buffer is updated successfully, false otherwise.
 */
bool RocJpegStreamParser::ParseEOI() {

    if (stream_ == nullptr) {
        return false;
    }

    // stream_temp + 1 must stay addressable, so stop one byte before the end. If
    // no EOI is present the entropy-coded data simply runs to the end of the buffer.
    const uint8_t *stream_temp = stream_;
    while (stream_end_ - stream_temp > 1 && !(*stream_temp == 0xFF && *(stream_temp + 1) == EOI)) {
        stream_temp++;
    }
    if (stream_end_ - stream_temp <= 1) {
        stream_temp = stream_end_;
    }

    jpeg_stream_parameters_.slice_parameter_buffer.slice_data_size = stream_temp - stream_;
    jpeg_stream_parameters_.slice_data_buffer = stream_;

    // A scan header with no entropy-coded data behind it describes nothing to
    // decode. This happens when the buffer ends right after the SOS segment,
    // when an EOI immediately follows it, and when the only thing between them
    // is fill or restart markers, and all of those were reported as a
    // successful parse.
    //
    // Deciding that from the byte count alone is not enough, because not every
    // byte of the scan is coded data. Walk the scan as ISO/IEC 10918-1 B.1.1.2
    // and B.1.1.3 define it instead: a 0xFF starts either a run of fill bytes
    // before a marker, a stuffed 0x00 that stands for a real 0xFF of coded
    // data, or a restart marker that carries no bits of its own. Anything else
    // is coded data. Counting bytes rather than tokens let a scan of "FF FF D9"
    // measure one byte, an all-0xFF tail measure its whole length, and a scan
    // of nothing but RST0 measure two, none of which contain a coded bit.
    bool has_entropy_data = false;
    const uint8_t *scan = stream_;
    while (scan < stream_temp) {
        if (*scan != 0xFF) {
            has_entropy_data = true;
            break;
        }
        // Any number of 0xFF fill bytes may precede a marker, so the code is
        // the first byte after the run.
        while (scan < stream_temp && *scan == 0xFF) {
            scan++;
        }
        if (scan >= stream_temp) {
            // A trailing 0xFF run is fill or a truncated marker, never data.
            break;
        }
        const uint8_t marker_code = *scan;
        if (marker_code == 0x00) {
            // Byte stuffing: this pair stands for one 0xFF of coded data.
            has_entropy_data = true;
            break;
        }
        if (marker_code < RST0 || marker_code > RST7) {
            // Any other marker terminates the scan, so nothing beyond it counts.
            break;
        }
        scan++;
    }
    if (!has_entropy_data) {
        ErrorLog(g_rocjpeg_logger, "Invalid JPEG: the scan contains no entropy-coded data!");
        return false;
    }

    if (g_rocjpeg_logger.GetLogLevel() >= kRocJpegLogDebug) {
        uint32_t eoi_offset = static_cast<uint32_t>(stream_temp - stream_start_);
        std::ostringstream oss;
        oss << "\n*** Marker: EOI (End of Image) (xFFD9) ***"
            << "\n  OFFSET: 0x" << std::uppercase << std::hex << std::setw(8) << std::setfill('0') << eoi_offset;
        DebugLog(g_rocjpeg_logger, oss.str());
    }

    return true;
}

/**
 * @brief Determines the chroma subsampling format based on the given sampling factors.
 *
 * This function takes the horizontal and vertical sampling factors for each color component and determines
 * the chroma subsampling format. It returns the corresponding `ChromaSubsampling` enum value.
 *
 * @param c1_h_sampling_factor The horizontal sampling factor for color component 1.
 * @param c2_h_sampling_factor The horizontal sampling factor for color component 2.
 * @param c3_h_sampling_factor The horizontal sampling factor for color component 3.
 * @param c1_v_sampling_factor The vertical sampling factor for color component 1.
 * @param c2_v_sampling_factor The vertical sampling factor for color component 2.
 * @param c3_v_sampling_factor The vertical sampling factor for color component 3.
 * @return The chroma subsampling format determined based on the given sampling factors.
 */
ChromaSubsampling RocJpegStreamParser::GetChromaSubsampling(uint8_t c1_h_sampling_factor, uint8_t c2_h_sampling_factor, uint8_t c3_h_sampling_factor,
                                                   uint8_t c1_v_sampling_factor, uint8_t c2_v_sampling_factor, uint8_t c3_v_sampling_factor) {

    ChromaSubsampling subsampling;

    if ((c1_h_sampling_factor == 1 && c2_h_sampling_factor == 1 && c3_h_sampling_factor == 1 &&
         c1_v_sampling_factor == 1 && c2_v_sampling_factor == 1 && c3_v_sampling_factor == 1) ||
        (c1_h_sampling_factor == 2 && c2_h_sampling_factor == 2 && c3_h_sampling_factor == 2 &&
         c1_v_sampling_factor == 2 && c2_v_sampling_factor == 2 && c3_v_sampling_factor == 2) ||
        (c1_h_sampling_factor == 4 && c2_h_sampling_factor == 4 && c3_h_sampling_factor == 4 &&
         c1_v_sampling_factor == 4 && c2_v_sampling_factor == 4 && c3_v_sampling_factor == 4)) {
            subsampling = CSS_444;
    } else if ((c1_h_sampling_factor == 1 && c2_h_sampling_factor == 1 && c3_h_sampling_factor == 1 &&
                c1_v_sampling_factor == 2 && c2_v_sampling_factor == 1 && c3_v_sampling_factor == 1) ||
               (c1_h_sampling_factor == 2 && c2_h_sampling_factor == 2 && c3_h_sampling_factor == 2 &&
                c1_v_sampling_factor == 2 && c2_v_sampling_factor == 1 && c3_v_sampling_factor == 1)) {
                    subsampling = CSS_440;
    } else if ((c1_h_sampling_factor == 2 && c2_h_sampling_factor == 1 && c3_h_sampling_factor == 1 &&
                c1_v_sampling_factor == 1 && c2_v_sampling_factor == 1 && c3_v_sampling_factor == 1) ||
               (c1_h_sampling_factor == 2 && c2_h_sampling_factor == 1 && c3_h_sampling_factor == 1 &&
                c1_v_sampling_factor == 2 && c2_v_sampling_factor == 2 && c3_v_sampling_factor == 2)) {
                    subsampling = CSS_422;
    } else if (c1_h_sampling_factor == 2 && c2_h_sampling_factor == 1 && c3_h_sampling_factor == 1 &&
               c1_v_sampling_factor == 2 && c2_v_sampling_factor == 1 && c3_v_sampling_factor == 1) {
                    subsampling = CSS_420;
    } else if (c1_h_sampling_factor == 4 && c2_h_sampling_factor == 1 && c3_h_sampling_factor == 1 &&
               c1_v_sampling_factor == 1 && c2_v_sampling_factor == 1 && c3_v_sampling_factor == 1) {
                    subsampling = CSS_411;
    } else if ((c1_h_sampling_factor == 1 && c2_h_sampling_factor == 0 && c3_h_sampling_factor == 0 &&
                c1_v_sampling_factor == 1 && c2_v_sampling_factor == 0 && c3_v_sampling_factor == 0) ||
               (c1_h_sampling_factor == 4 && c2_h_sampling_factor == 0 && c3_h_sampling_factor == 0 &&
                c1_v_sampling_factor == 4 && c2_v_sampling_factor == 0 && c3_v_sampling_factor == 0)) {
                    subsampling = CSS_400;
    } else {
        subsampling = CSS_UNKNOWN;
    }

    return subsampling;
}
