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

// Regression test: a NAL unit cut off by the end of the file must not change the pictures the
// bitstream reader returns.
//
// For AVC and HEVC the reader decides, as it copies each NAL unit, whether it is a slice and
// whether it is the first slice of a picture. It reads the NAL header and the first slice header
// bytes for that. In a stream that ends inside its last NAL unit some of those bytes are missing.
// The reader used to use a byte that was never read (HEVC skipped the second header byte, and
// the AVC slice bytes were left unwritten), so the partial NAL unit could be taken for a slice
// and appended to the last picture: an HEVC stream ending one byte after its last start code
// returned the last picture 4 bytes too long.
//
// For each codec, the installed test stream is cut inside its last NAL unit, keeping a number of
// bytes from the start of that NAL unit's start code. The reader must return the same pictures as
// for the stream cut at the start code (the reference), apart from bytes that do not form a start
// code, which it appends to the previous NAL unit. Each table row gives the number of bytes kept
// and how many bytes larger than the reference the last picture may be.
//
// Only the bitstream reader is used, so no GPU is needed.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>
#include "rocdecode/roc_bitstream_reader.h"

namespace {

struct Row {
    const char *description;
    int keep;                    // bytes kept from the start of the last NAL unit's start code
    int last_picture_grows_by;   // bytes the last picture may be larger than the reference's
};

// AVC: a slice NAL unit is 1 header byte followed by the slice header, of which the reader reads
// 4 bytes.
const Row kAvcRows[] = {
    {"start code removed (reference)", 0, 0},
    {"one byte of the start code", 1, 1},
    {"two bytes of the start code", 2, 2},
    {"start code only, no NAL header", 3, 0},
    {"NAL header only, no slice header bytes", 4, 0},
    {"one of the four slice header bytes", 5, 0},
    {"two of the four slice header bytes", 6, 0},
    {"three of the four slice header bytes", 7, 0},
};

// HEVC: a slice NAL unit is 2 header bytes followed by the slice header, of which the reader
// reads 1 byte.
const Row kHevcRows[] = {
    {"start code removed (reference)", 0, 0},
    {"one byte of the start code", 1, 1},
    {"two bytes of the start code", 2, 2},
    {"start code only, no NAL header", 3, 0},
    {"first NAL header byte only", 4, 0},
    {"NAL header only, no slice header byte", 5, 0},
};

struct Pictures {
    int count = 0;
    int last_size = 0;   // bytes of the last picture; 0 if there is none
};

class TempDir {
public:
    TempDir() {
        path_ = std::filesystem::temp_directory_path() / "rocdecode_truncated_stream_test";
        std::error_code ec;
        std::filesystem::remove_all(path_, ec);
        std::filesystem::create_directories(path_, ec);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path_, ec);
    }
    std::string File(const char *name) const { return (path_ / name).string(); }
private:
    std::filesystem::path path_;
};

bool ReadFile(const std::string &path, std::vector<uint8_t> *data) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        fprintf(stderr, "Cannot open %s\n", path.c_str());
        return false;
    }
    data->assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    if (data->size() < 8) {
        fprintf(stderr, "%s is too short to be an elementary stream\n", path.c_str());
        return false;
    }
    return true;
}

// Offset of the last start code (00 00 01) in the stream.
size_t LastStartCode(const std::vector<uint8_t> &data) {
    for (size_t i = data.size() - 3; i-- > 0;) {
        if (data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1) {
            return i;
        }
    }
    return std::string::npos;
}

bool WriteFile(const std::string &path, const uint8_t *data, size_t size) {
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char *>(data), static_cast<std::streamsize>(size));
    if (!out) {
        fprintf(stderr, "Cannot write %s\n", path.c_str());
        return false;
    }
    return true;
}

// Reads a stream with the bitstream reader and returns the number of pictures and the size of the
// last one. The reader reports the end of the stream as success with a size of 0.
bool ReadPictures(const std::string &path, Pictures *pictures) {
    RocdecBitstreamReader reader = nullptr;
    if (rocDecCreateBitstreamReader(&reader, path.c_str()) != ROCDEC_SUCCESS) {
        printf("  FAIL %s: rocDecCreateBitstreamReader failed\n", path.c_str());
        return false;
    }
    bool ok = true;
    *pictures = Pictures();
    for (;;) {
        uint8_t *data = nullptr;
        int size = 0;
        int64_t pts = 0;
        rocDecStatus status = rocDecGetBitstreamPicData(reader, &data, &size, &pts);
        if (status != ROCDEC_SUCCESS) {
            printf("  FAIL %s: rocDecGetBitstreamPicData returned %d after %d pictures\n", path.c_str(),
                   static_cast<int>(status), pictures->count);
            ok = false;
            break;
        }
        if (size <= 0) {
            break;
        }
        pictures->count++;
        pictures->last_size = size;
    }
    rocDecDestroyBitstreamReader(reader);
    return ok;
}

bool Check(bool condition, const char *codec, const char *what) {
    if (!condition) {
        printf("  FAIL %s: %s\n", codec, what);
    }
    return condition;
}

bool RunCodec(const char *name, const std::string &path, const Row *rows, size_t num_rows) {
    printf("%s: %s\n", name, path.c_str());
    std::vector<uint8_t> stream;
    if (!ReadFile(path, &stream)) {
        return false;
    }
    size_t start_code = LastStartCode(stream);
    if (start_code == std::string::npos) {
        printf("  FAIL %s: no start code in the stream\n", name);
        return false;
    }

    TempDir temp_dir;
    bool ok = true;

    // The uncut stream must be readable, and must have at least the pictures of the reference.
    Pictures full;
    ok &= ReadPictures(path, &full);
    ok &= Check(full.count > 0, name, "the uncut stream yielded no pictures");

    // The reference: the stream cut at the start code of its last NAL unit.
    std::vector<uint8_t> cut(stream.begin(), stream.begin() + start_code);
    std::string reference_path = temp_dir.File("reference.bin");
    ok &= WriteFile(reference_path, cut.data(), cut.size());
    Pictures reference;
    ok &= ReadPictures(reference_path, &reference);
    printf("  %d pictures in the uncut stream, %d in the reference cut at the last start code (last picture %d bytes)\n",
           full.count, reference.count, reference.last_size);
    ok &= Check(reference.count > 0, name, "the reference cut yielded no pictures");
    ok &= Check(reference.count <= full.count, name, "the reference cut yielded more pictures than the uncut stream");
    if (!ok) {
        return false;
    }

    for (size_t i = 0; i < num_rows; i++) {
        const Row &row = rows[i];
        if (start_code + row.keep > stream.size()) {
            printf("  FAIL %s: the stream is too short to keep %d bytes of the last NAL unit\n", name, row.keep);
            ok = false;
            continue;
        }
        std::vector<uint8_t> truncated(stream.begin(), stream.begin() + start_code + row.keep);
        std::string truncated_path = temp_dir.File(("keep_" + std::to_string(row.keep) + ".bin").c_str());
        ok &= WriteFile(truncated_path, truncated.data(), truncated.size());

        Pictures pictures;
        ok &= ReadPictures(truncated_path, &pictures);
        printf("  keep %d byte%s, %-44s: %d pictures, last picture %d bytes\n", row.keep, row.keep == 1 ? "" : "s",
               row.description, pictures.count, pictures.last_size);
        ok &= Check(pictures.count == reference.count, name, row.description);
        if (pictures.count == reference.count) {
            ok &= Check(pictures.last_size == reference.last_size + row.last_picture_grows_by, name, row.description);
        }
    }

    printf("  %s %s\n", ok ? "PASS" : "FAIL", name);
    return ok;
}

void ShowHelp(const char *program) {
    printf("Usage: %s -d <directory with the AMD_driving_virtual_20 test streams>\n", program);
}

}  // namespace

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
    bool ok = true;
    ok &= RunCodec("HEVC", dir + "/AMD_driving_virtual_20-H265.265", kHevcRows,
                   sizeof(kHevcRows) / sizeof(kHevcRows[0]));
    ok &= RunCodec("AVC", dir + "/AMD_driving_virtual_20-H264.264", kAvcRows, sizeof(kAvcRows) / sizeof(kAvcRows[0]));
    printf("rocDecode truncated stream test %s\n", ok ? "passed" : "failed");
    return ok ? 0 : 1;
}
