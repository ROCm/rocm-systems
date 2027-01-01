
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

#include "rocjpeg_api_negative_tests.h"

#include <hip/hip_runtime_api.h>

#include <signal.h>
#include <spawn.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <memory>
#include <sstream>
#include <thread>
#include <utility>

extern char **environ;

namespace {

/**
 * @brief A 64x64 4:2:0 baseline JPEG whose chroma changes from row to row,
 *        decoded by TestPlanarChromaPitches.
 *
 * Red grows and blue falls down the image and green grows to the right, so
 * the U and V samples change from row to row as well as along each row.
 */
const std::vector<uint8_t> &RowGradient420Jpeg() {
    static const std::vector<uint8_t> kJpeg = {
        0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 0x4A, 0x46, 0x49, 0x46, 0x00, 0x01,
        0x01, 0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00, 0xFF, 0xDB, 0x00, 0x43,
        0x00, 0x08, 0x06, 0x06, 0x07, 0x06, 0x05, 0x08, 0x07, 0x07, 0x07, 0x09,
        0x09, 0x08, 0x0A, 0x0C, 0x14, 0x0D, 0x0C, 0x0B, 0x0B, 0x0C, 0x19, 0x12,
        0x13, 0x0F, 0x14, 0x1D, 0x1A, 0x1F, 0x1E, 0x1D, 0x1A, 0x1C, 0x1C, 0x20,
        0x24, 0x2E, 0x27, 0x20, 0x22, 0x2C, 0x23, 0x1C, 0x1C, 0x28, 0x37, 0x29,
        0x2C, 0x30, 0x31, 0x34, 0x34, 0x34, 0x1F, 0x27, 0x39, 0x3D, 0x38, 0x32,
        0x3C, 0x2E, 0x33, 0x34, 0x32, 0xFF, 0xDB, 0x00, 0x43, 0x01, 0x09, 0x09,
        0x09, 0x0C, 0x0B, 0x0C, 0x18, 0x0D, 0x0D, 0x18, 0x32, 0x21, 0x1C, 0x21,
        0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32,
        0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32,
        0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32,
        0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32,
        0x32, 0x32, 0xFF, 0xC0, 0x00, 0x11, 0x08, 0x00, 0x40, 0x00, 0x40, 0x03,
        0x01, 0x22, 0x00, 0x02, 0x11, 0x01, 0x03, 0x11, 0x01, 0xFF, 0xC4, 0x00,
        0x16, 0x00, 0x01, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x05, 0x04, 0x07, 0xFF, 0xC4, 0x00,
        0x17, 0x10, 0x00, 0x03, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x03, 0x31, 0xFF, 0xC4,
        0x00, 0x16, 0x01, 0x01, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x05, 0x07, 0x04, 0xFF, 0xC4,
        0x00, 0x16, 0x11, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x03, 0x04, 0xFF, 0xDA,
        0x00, 0x0C, 0x03, 0x01, 0x00, 0x02, 0x11, 0x03, 0x11, 0x00, 0x3F, 0x00,
        0xC9, 0xE0, 0xB8, 0x27, 0x05, 0xC2, 0x28, 0x2E, 0x09, 0xC1, 0x70, 0xAB,
        0xB6, 0xB3, 0x0B, 0xE6, 0x2C, 0x82, 0xE0, 0x9C, 0x17, 0x08, 0xA0, 0xB8,
        0x27, 0x05, 0xC0, 0xC6, 0xD6, 0x0E, 0xF9, 0x8B, 0x60, 0xB8, 0x27, 0x05,
        0xC2, 0x28, 0x2E, 0x09, 0xC1, 0x70, 0x31, 0xB5, 0x83, 0xBE, 0x62, 0xD8,
        0x2E, 0x09, 0x41, 0x70, 0x8E, 0x0B, 0x82, 0x50, 0x5C, 0x0C, 0x6D, 0x60,
        0xEF, 0x98, 0xC0, 0xA0, 0xB8, 0x25, 0x05, 0xC2, 0x38, 0x2E, 0x09, 0x41,
        0x70, 0x4D, 0xB5, 0x96, 0x97, 0xCC, 0x5B, 0x05, 0xC1, 0x38, 0x2E, 0x11,
        0x41, 0x70, 0x4E, 0x0B, 0x81, 0x8D, 0xAC, 0x1D, 0xF3, 0x16, 0xC1, 0x70,
        0x4E, 0x0B, 0x84, 0x50, 0x5C, 0x13, 0x82, 0xE0, 0x63, 0x6B, 0x07, 0x7C,
        0xC5, 0x90, 0x5C, 0x13, 0x82, 0xE1, 0x14, 0x17, 0x04, 0xE0, 0xB8, 0x18,
        0xDA, 0xC2, 0x1F, 0x31, 0x81, 0x41, 0x70, 0x4A, 0x0B, 0x84, 0x50, 0x5C,
        0x13, 0x82, 0xE0, 0x9B, 0x6B, 0x2D, 0x0F, 0x98, 0xB6, 0x0B, 0x82, 0x70,
        0x5C, 0x22, 0x82, 0xE0, 0x9C, 0x17, 0x03, 0x1B, 0x58, 0x3B, 0xE6, 0x2D,
        0x82, 0xE0, 0x94, 0x17, 0x08, 0xE0, 0xB8, 0x25, 0x05, 0xC0, 0xC6, 0xD6,
        0x0E, 0xF9, 0x8B, 0x60, 0xB8, 0x27, 0x05, 0xC2, 0x28, 0x2E, 0x09, 0xC1,
        0x70, 0x31, 0xB5, 0x84, 0x3E, 0x63, 0x01, 0x82, 0xE0, 0x9C, 0x17, 0x08,
        0xA0, 0xB8, 0x27, 0x05, 0xC1, 0x36, 0xD6, 0x5A, 0x1F, 0x31, 0x6C, 0x17,
        0x04, 0xE0, 0xB8, 0x45, 0x05, 0xC1, 0x38, 0x2E, 0x06, 0x36, 0xB0, 0x77,
        0xCC, 0x5B, 0x05, 0xC1, 0x28, 0x2E, 0x11, 0x41, 0x70, 0x4E, 0x0B, 0x81,
        0x8D, 0xAC, 0x21, 0xF3, 0x16, 0xC1, 0x70, 0x4E, 0x0B, 0x84, 0x50, 0x5C,
        0x13, 0x82, 0xE0, 0x63, 0x6B, 0x07, 0x7C, 0xC7, 0xFF, 0xD9
    };
    return kJpeg;
}

/**
 * @brief The image of RowGradient420Jpeg as a 64x64 4:2:2 baseline JPEG,
 *        decoded by TestPlanarChromaPitches.
 */
const std::vector<uint8_t> &RowGradient422Jpeg() {
    static const std::vector<uint8_t> kJpeg = {
        0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 0x4A, 0x46, 0x49, 0x46, 0x00, 0x01,
        0x01, 0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00, 0xFF, 0xDB, 0x00, 0x43,
        0x00, 0x08, 0x06, 0x06, 0x07, 0x06, 0x05, 0x08, 0x07, 0x07, 0x07, 0x09,
        0x09, 0x08, 0x0A, 0x0C, 0x14, 0x0D, 0x0C, 0x0B, 0x0B, 0x0C, 0x19, 0x12,
        0x13, 0x0F, 0x14, 0x1D, 0x1A, 0x1F, 0x1E, 0x1D, 0x1A, 0x1C, 0x1C, 0x20,
        0x24, 0x2E, 0x27, 0x20, 0x22, 0x2C, 0x23, 0x1C, 0x1C, 0x28, 0x37, 0x29,
        0x2C, 0x30, 0x31, 0x34, 0x34, 0x34, 0x1F, 0x27, 0x39, 0x3D, 0x38, 0x32,
        0x3C, 0x2E, 0x33, 0x34, 0x32, 0xFF, 0xDB, 0x00, 0x43, 0x01, 0x09, 0x09,
        0x09, 0x0C, 0x0B, 0x0C, 0x18, 0x0D, 0x0D, 0x18, 0x32, 0x21, 0x1C, 0x21,
        0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32,
        0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32,
        0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32,
        0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32,
        0x32, 0x32, 0xFF, 0xC0, 0x00, 0x11, 0x08, 0x00, 0x40, 0x00, 0x40, 0x03,
        0x01, 0x21, 0x00, 0x02, 0x11, 0x01, 0x03, 0x11, 0x01, 0xFF, 0xC4, 0x00,
        0x15, 0x00, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x05, 0x07, 0xFF, 0xC4, 0x00, 0x17,
        0x10, 0x00, 0x03, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x03, 0x31, 0xFF, 0xC4, 0x00,
        0x16, 0x01, 0x01, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x05, 0x07, 0x06, 0xFF, 0xC4, 0x00,
        0x15, 0x11, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x03, 0x00, 0xFF, 0xDA, 0x00, 0x0C,
        0x03, 0x01, 0x00, 0x02, 0x11, 0x03, 0x11, 0x00, 0x3F, 0x00, 0x93, 0xC1,
        0x70, 0x4E, 0x0B, 0x85, 0x81, 0x56, 0x25, 0xCA, 0x4A, 0x0B, 0x82, 0x70,
        0x5C, 0x0C, 0x55, 0x87, 0x72, 0x93, 0x82, 0xE0, 0x9C, 0x17, 0x03, 0x15,
        0x61, 0xDC, 0xA4, 0xE0, 0xB8, 0x25, 0x05, 0xC0, 0xD5, 0x58, 0x77, 0x2A,
        0x05, 0x05, 0xC1, 0x38, 0x2E, 0x1A, 0x55, 0x5A, 0xB0, 0xE5, 0x25, 0x05,
        0xC1, 0x38, 0x2E, 0x06, 0x2A, 0xC3, 0xB9, 0x49, 0xC1, 0x70, 0x4E, 0x0B,
        0x81, 0x8A, 0xB1, 0x0E, 0x52, 0x70, 0x5C, 0x12, 0x82, 0xE0, 0x6A, 0xAC,
        0x3B, 0x95, 0x02, 0x82, 0xE0, 0x94, 0x17, 0x0D, 0x2A, 0xAD, 0x58, 0x72,
        0x93, 0x82, 0xE0, 0x9C, 0x17, 0x03, 0x15, 0x61, 0xDC, 0xA4, 0xE0, 0xB8,
        0x27, 0x05, 0xC0, 0xC5, 0x58, 0x77, 0x29, 0x28, 0x2E, 0x09, 0xC1, 0x70,
        0x35, 0x56, 0x1D, 0xCA, 0x81, 0x41, 0x70, 0x4A, 0x0B, 0x86, 0x95, 0x56,
        0xAC, 0x39, 0x49, 0xC1, 0x70, 0x4E, 0x0B, 0x81, 0x8A, 0xB0, 0xEE, 0x52,
        0x70, 0x5C, 0x13, 0x82, 0xE0, 0x62, 0xAC, 0x43, 0x94, 0x94, 0x17, 0x04,
        0xE0, 0xB8, 0x1A, 0xAB, 0x0E, 0xE5, 0x40, 0xA0, 0xB8, 0x25, 0x05, 0xC3,
        0x4A, 0xAB, 0x56, 0x1C, 0xA4, 0xE0, 0xB8, 0x27, 0x05, 0xC0, 0xC5, 0x58,
        0x77, 0x29, 0x38, 0x2E, 0x09, 0x41, 0x70, 0x31, 0x56, 0x1D, 0xCA, 0x4E,
        0x0B, 0x82, 0x70, 0x5C, 0x0D, 0x55, 0x87, 0x72, 0xA0, 0x30, 0x5C, 0x13,
        0x82, 0xE1, 0xA5, 0x55, 0xAB, 0x0E, 0x52, 0x70, 0x5C, 0x13, 0x82, 0xE0,
        0x62, 0xAC, 0x3B, 0x94, 0x9C, 0x17, 0x04, 0xA0, 0xB8, 0x18, 0xAB, 0x10,
        0xE5, 0x27, 0x05, 0xC1, 0x38, 0x2E, 0x06, 0xAA, 0xC3, 0xB9, 0x50, 0x18,
        0x2E, 0x09, 0xC1, 0x70, 0xD2, 0xAA, 0xD5, 0x87, 0x29, 0x38, 0x2E, 0x09,
        0xC1, 0x70, 0x31, 0x56, 0x1D, 0xCA, 0x4E, 0x0B, 0x82, 0x50, 0x5C, 0x0C,
        0x55, 0x87, 0x72, 0x93, 0x82, 0xE0, 0x9C, 0x17, 0x03, 0x55, 0x61, 0xDC,
        0xA8, 0x0C, 0x17, 0x04, 0xE0, 0xB8, 0x69, 0x55, 0x6A, 0xC3, 0x94, 0x9C,
        0x17, 0x04, 0xE0, 0xB8, 0x18, 0xAB, 0x10, 0xE5, 0x25, 0x05, 0xC1, 0x38,
        0x2E, 0x06, 0x2A, 0xC3, 0xB9, 0x49, 0xC1, 0x70, 0x4E, 0x0B, 0x81, 0x8A,
        0xB0, 0xEE, 0x57, 0xFF, 0xD9
    };
    return kJpeg;
}

/**
 * @brief A minimal 16x16 4:2:0 baseline JPEG used as a fuzzing seed.
 *
 * Mutating a well formed stream reaches far more of the parser than random
 * bytes do, because most of the marker structure survives each mutation.
 */
const std::vector<uint8_t> &ColorSeedJpeg() {
    static const std::vector<uint8_t> kSeed = {
        0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 0x4A, 0x46, 0x49, 0x46, 0x00, 0x01,
        0x01, 0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00, 0xFF, 0xDB, 0x00, 0x43,
        0x00, 0x28, 0x1C, 0x1E, 0x23, 0x1E, 0x19, 0x28, 0x23, 0x21, 0x23, 0x2D,
        0x2B, 0x28, 0x30, 0x3C, 0x64, 0x41, 0x3C, 0x37, 0x37, 0x3C, 0x7B, 0x58,
        0x5D, 0x49, 0x64, 0x91, 0x80, 0x99, 0x96, 0x8F, 0x80, 0x8C, 0x8A, 0xA0,
        0xB4, 0xE6, 0xC3, 0xA0, 0xAA, 0xDA, 0xAD, 0x8A, 0x8C, 0xC8, 0xFF, 0xCB,
        0xDA, 0xEE, 0xF5, 0xFF, 0xFF, 0xFF, 0x9B, 0xC1, 0xFF, 0xFF, 0xFF, 0xFA,
        0xFF, 0xE6, 0xFD, 0xFF, 0xF8, 0xFF, 0xDB, 0x00, 0x43, 0x01, 0x2B, 0x2D,
        0x2D, 0x3C, 0x35, 0x3C, 0x76, 0x41, 0x41, 0x76, 0xF8, 0xA5, 0x8C, 0xA5,
        0xF8, 0xF8, 0xF8, 0xF8, 0xF8, 0xF8, 0xF8, 0xF8, 0xF8, 0xF8, 0xF8, 0xF8,
        0xF8, 0xF8, 0xF8, 0xF8, 0xF8, 0xF8, 0xF8, 0xF8, 0xF8, 0xF8, 0xF8, 0xF8,
        0xF8, 0xF8, 0xF8, 0xF8, 0xF8, 0xF8, 0xF8, 0xF8, 0xF8, 0xF8, 0xF8, 0xF8,
        0xF8, 0xF8, 0xF8, 0xF8, 0xF8, 0xF8, 0xF8, 0xF8, 0xF8, 0xF8, 0xF8, 0xF8,
        0xF8, 0xF8, 0xFF, 0xC0, 0x00, 0x11, 0x08, 0x00, 0x10, 0x00, 0x10, 0x03,
        0x01, 0x22, 0x00, 0x02, 0x11, 0x01, 0x03, 0x11, 0x01, 0xFF, 0xC4, 0x00,
        0x15, 0x00, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0xFF, 0xC4, 0x00, 0x14,
        0x10, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xFF, 0xC4, 0x00, 0x14, 0x01, 0x01,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x03, 0xFF, 0xC4, 0x00, 0x14, 0x11, 0x01, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0xFF, 0xDA, 0x00, 0x0C, 0x03, 0x01, 0x00, 0x02, 0x11, 0x03,
        0x11, 0x00, 0x3F, 0x00, 0x94, 0x01, 0x1D, 0xFF, 0xD9
    };
    return kSeed;
}

/**
 * @brief A minimal 8x8 grayscale (4:0:0) baseline JPEG used as a fuzzing seed.
 *
 * The single-component path takes different branches than the color path in
 * both the SOF component loop and the chroma subsampling classifier.
 */
const std::vector<uint8_t> &GraySeedJpeg() {
    static const std::vector<uint8_t> kSeed = {
        0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 0x4A, 0x46, 0x49, 0x46, 0x00, 0x01,
        0x01, 0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00, 0xFF, 0xDB, 0x00, 0x43,
        0x00, 0x28, 0x1C, 0x1E, 0x23, 0x1E, 0x19, 0x28, 0x23, 0x21, 0x23, 0x2D,
        0x2B, 0x28, 0x30, 0x3C, 0x64, 0x41, 0x3C, 0x37, 0x37, 0x3C, 0x7B, 0x58,
        0x5D, 0x49, 0x64, 0x91, 0x80, 0x99, 0x96, 0x8F, 0x80, 0x8C, 0x8A, 0xA0,
        0xB4, 0xE6, 0xC3, 0xA0, 0xAA, 0xDA, 0xAD, 0x8A, 0x8C, 0xC8, 0xFF, 0xCB,
        0xDA, 0xEE, 0xF5, 0xFF, 0xFF, 0xFF, 0x9B, 0xC1, 0xFF, 0xFF, 0xFF, 0xFA,
        0xFF, 0xE6, 0xFD, 0xFF, 0xF8, 0xFF, 0xC0, 0x00, 0x0B, 0x08, 0x00, 0x08,
        0x00, 0x08, 0x01, 0x01, 0x11, 0x00, 0xFF, 0xC4, 0x00, 0x14, 0x00, 0x01,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x03, 0xFF, 0xC4, 0x00, 0x14, 0x10, 0x01, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0xFF, 0xDA, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x3F, 0x00,
        0x17, 0xFF, 0xD9
    };
    return kSeed;
}

/**
 * @brief A 64x64 4:2:0 baseline JPEG with a color gradient, decoded by
 *        TestCrossDeviceDecode and TestCropMatchesFullDecode.
 *
 * 64x64 is the smallest image rocJPEG decodes, and the gradient keeps a correct
 * decode from matching an output buffer that was never written. Red rises to
 * the right, green rises downwards and blue falls along both, so U and V differ
 * and change from one chroma sample to the next in both directions.
 */
const std::vector<uint8_t> &CrossDeviceJpeg() {
    static const std::vector<uint8_t> kJpeg = {
        0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 0x4A, 0x46, 0x49, 0x46, 0x00, 0x01,
        0x01, 0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00, 0xFF, 0xDB, 0x00, 0x43,
        0x00, 0x08, 0x06, 0x06, 0x07, 0x06, 0x05, 0x08, 0x07, 0x07, 0x07, 0x09,
        0x09, 0x08, 0x0A, 0x0C, 0x14, 0x0D, 0x0C, 0x0B, 0x0B, 0x0C, 0x19, 0x12,
        0x13, 0x0F, 0x14, 0x1D, 0x1A, 0x1F, 0x1E, 0x1D, 0x1A, 0x1C, 0x1C, 0x20,
        0x24, 0x2E, 0x27, 0x20, 0x22, 0x2C, 0x23, 0x1C, 0x1C, 0x28, 0x37, 0x29,
        0x2C, 0x30, 0x31, 0x34, 0x34, 0x34, 0x1F, 0x27, 0x39, 0x3D, 0x38, 0x32,
        0x3C, 0x2E, 0x33, 0x34, 0x32, 0xFF, 0xDB, 0x00, 0x43, 0x01, 0x09, 0x09,
        0x09, 0x0C, 0x0B, 0x0C, 0x18, 0x0D, 0x0D, 0x18, 0x32, 0x21, 0x1C, 0x21,
        0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32,
        0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32,
        0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32,
        0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32,
        0x32, 0x32, 0xFF, 0xC0, 0x00, 0x11, 0x08, 0x00, 0x40, 0x00, 0x40, 0x03,
        0x01, 0x22, 0x00, 0x02, 0x11, 0x01, 0x03, 0x11, 0x01, 0xFF, 0xC4, 0x00,
        0x17, 0x00, 0x01, 0x01, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x03, 0x06, 0x07, 0xFF, 0xC4,
        0x00, 0x17, 0x10, 0x00, 0x03, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x03, 0x61, 0xFF,
        0xC4, 0x00, 0x17, 0x01, 0x01, 0x01, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x05, 0x07, 0x06, 0x04,
        0xFF, 0xC4, 0x00, 0x16, 0x11, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x03, 0x04,
        0xFF, 0xDA, 0x00, 0x0C, 0x03, 0x01, 0x00, 0x02, 0x11, 0x03, 0x11, 0x00,
        0x3F, 0x00, 0xE4, 0xE9, 0x0C, 0x10, 0x91, 0xC1, 0x29, 0x0C, 0x10, 0x91,
        0xC2, 0xAE, 0xFA, 0x4E, 0x19, 0x9C, 0x15, 0x23, 0x82, 0x12, 0x18, 0x25,
        0x23, 0x82, 0x12, 0x00, 0xEF, 0xA4, 0x7E, 0x67, 0x06, 0x48, 0x60, 0x84,
        0x8E, 0x09, 0x48, 0x60, 0x84, 0x8E, 0x03, 0xBE, 0x91, 0xE9, 0x9C, 0x15,
        0x23, 0x82, 0x12, 0x02, 0x52, 0x38, 0x21, 0x20, 0x0E, 0xFA, 0x47, 0xE6,
        0x71, 0x9A, 0x48, 0x60, 0x84, 0x8E, 0x09, 0x48, 0xE0, 0x84, 0x8E, 0x1A,
        0x77, 0xD2, 0x43, 0x66, 0x70, 0x54, 0x8E, 0x08, 0x48, 0x09, 0x48, 0xE0,
        0x84, 0x80, 0x3B, 0xE9, 0x1F, 0x99, 0xC1, 0x92, 0x18, 0x21, 0x23, 0x82,
        0x52, 0x38, 0x5D, 0x23, 0x80, 0xEF, 0xA4, 0x7E, 0x67, 0x06, 0x48, 0xE0,
        0x84, 0x80, 0x94, 0x86, 0x08, 0x48, 0x03, 0xBE, 0x91, 0xF9, 0x9C, 0x66,
        0x92, 0x38, 0x5D, 0x23, 0x82, 0x92, 0x38, 0x5D, 0x23, 0x86, 0x99, 0xF4,
        0x90, 0xD9, 0x9C, 0x19, 0x21, 0x82, 0x12, 0x02, 0x52, 0x18, 0x21, 0x20,
        0x10, 0xFA, 0x47, 0xE6, 0x70, 0x64, 0x8E, 0x17, 0x48, 0xE0, 0xA4, 0x8E,
        0x17, 0x48, 0xE0, 0x3B, 0xE9, 0x1E, 0x99, 0xC1, 0x92, 0x18, 0x21, 0x20,
        0x25, 0x21, 0x82, 0x12, 0x18, 0x0E, 0xFA, 0x47, 0xE6, 0x71, 0x9A, 0x48,
        0xE1, 0x74, 0x8E, 0x0A, 0x48, 0xE1, 0x74, 0x8E, 0x1A, 0x67, 0xD2, 0x43,
        0x66, 0x70, 0x64, 0x86, 0x08, 0x48, 0x60, 0x94, 0x80, 0x84, 0x86, 0x04,
        0x3E, 0x91, 0xF9, 0x9C, 0x19, 0x23, 0x85, 0xD2, 0x38, 0x29, 0x23, 0x85,
        0xD2, 0x38, 0x0E, 0xFA, 0x47, 0xE6, 0x70, 0x64, 0x80, 0x84, 0x86, 0x09,
        0x48, 0x08, 0x48, 0x60, 0x3B, 0xE9, 0x1F, 0x99, 0xC7, 0xFF, 0xD9
    };
    return kJpeg;
}

/**
 * @brief The image of CrossDeviceJpeg coded in three scans, one per component
 *        (non-interleaved), as a 64x64 4:2:0 baseline JPEG.
 *
 * libjpeg-turbo 2.1.5 rewrote the DCT coefficients of CrossDeviceJpeg without
 * changing them (jpeg_read_coefficients and jpeg_write_coefficients, with
 * optimized Huffman tables, each scan's tables defined just before it), so it
 * decodes with libjpeg-turbo to the same pixels as CrossDeviceJpeg.
 */
const std::vector<uint8_t> &MultiScanJpeg() {
    static const std::vector<uint8_t> kJpeg = {
        0xFF, 0xD8, 0xFF, 0xDB, 0x00, 0x43, 0x00, 0x08, 0x06, 0x06, 0x07, 0x06,
        0x05, 0x08, 0x07, 0x07, 0x07, 0x09, 0x09, 0x08, 0x0A, 0x0C, 0x14, 0x0D,
        0x0C, 0x0B, 0x0B, 0x0C, 0x19, 0x12, 0x13, 0x0F, 0x14, 0x1D, 0x1A, 0x1F,
        0x1E, 0x1D, 0x1A, 0x1C, 0x1C, 0x20, 0x24, 0x2E, 0x27, 0x20, 0x22, 0x2C,
        0x23, 0x1C, 0x1C, 0x28, 0x37, 0x29, 0x2C, 0x30, 0x31, 0x34, 0x34, 0x34,
        0x1F, 0x27, 0x39, 0x3D, 0x38, 0x32, 0x3C, 0x2E, 0x33, 0x34, 0x32, 0xFF,
        0xDB, 0x00, 0x43, 0x01, 0x09, 0x09, 0x09, 0x0C, 0x0B, 0x0C, 0x18, 0x0D,
        0x0D, 0x18, 0x32, 0x21, 0x1C, 0x21, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32,
        0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32,
        0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32,
        0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32,
        0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0xFF, 0xC0, 0x00, 0x11,
        0x08, 0x00, 0x40, 0x00, 0x40, 0x03, 0x01, 0x22, 0x00, 0x02, 0x11, 0x01,
        0x03, 0x11, 0x01, 0xFF, 0xC4, 0x00, 0x17, 0x00, 0x01, 0x01, 0x01, 0x01,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x04, 0x03, 0x06, 0x07, 0xFF, 0xC4, 0x00, 0x17, 0x10, 0x00, 0x03, 0x01,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x02, 0x03, 0x61, 0xFF, 0xDA, 0x00, 0x08, 0x01, 0x01, 0x00,
        0x00, 0x3F, 0x00, 0xE4, 0xE9, 0x0C, 0x10, 0x91, 0xC2, 0xE9, 0x1C, 0x10,
        0x90, 0xC1, 0x09, 0x0C, 0x10, 0x91, 0xC2, 0xE9, 0x1C, 0x10, 0x90, 0x33,
        0x49, 0x0C, 0x10, 0x91, 0xC2, 0xE9, 0x1C, 0x10, 0x90, 0x10, 0x90, 0xC1,
        0x09, 0x1C, 0x2E, 0x91, 0xC1, 0x09, 0x03, 0x34, 0x90, 0xC1, 0x09, 0x1C,
        0x2E, 0x91, 0xC1, 0x09, 0x01, 0x09, 0x0C, 0x10, 0x91, 0xC2, 0xE9, 0x1C,
        0x10, 0x90, 0x33, 0x49, 0x1C, 0x10, 0x91, 0xC2, 0xE9, 0x1C, 0x10, 0x90,
        0x10, 0x91, 0xC2, 0xE9, 0x1C, 0x10, 0x90, 0xC1, 0x09, 0x03, 0x34, 0x91,
        0xC2, 0xE9, 0x1C, 0x10, 0x90, 0xC1, 0x09, 0x01, 0x09, 0x1C, 0x2E, 0x91,
        0xC1, 0x09, 0x0C, 0x10, 0x90, 0x33, 0x49, 0x1C, 0x2E, 0x91, 0xC1, 0x09,
        0x0C, 0x10, 0x90, 0x10, 0x91, 0xC2, 0xE9, 0x1C, 0x10, 0x90, 0xC1, 0x09,
        0x0C, 0x33, 0x49, 0x1C, 0x2E, 0x91, 0xC1, 0x09, 0x0C, 0x10, 0x90, 0xC1,
        0x09, 0x1C, 0x2E, 0x91, 0xC1, 0x09, 0x01, 0x09, 0x0C, 0x33, 0x49, 0x1C,
        0x2E, 0x91, 0xC1, 0x09, 0x01, 0x09, 0x0C, 0x10, 0x91, 0xC2, 0xE9, 0x1C,
        0x10, 0x90, 0x10, 0x90, 0xC3, 0xFF, 0xC4, 0x00, 0x16, 0x01, 0x01, 0x01,
        0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x05, 0x06, 0x07, 0xFF, 0xC4, 0x00, 0x16, 0x11, 0x00, 0x03,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x03, 0x04, 0xFF, 0xDA, 0x00, 0x08, 0x01, 0x02, 0x11,
        0x00, 0x3F, 0x00, 0xD5, 0xDF, 0x48, 0x3B, 0xE9, 0x07, 0x7D, 0x20, 0xEF,
        0xA4, 0xA7, 0x7D, 0x20, 0xEF, 0xA4, 0x1D, 0xF4, 0x83, 0xBE, 0x92, 0x99,
        0xF4, 0x84, 0x3E, 0x90, 0x77, 0xD2, 0x0E, 0xFA, 0x4A, 0x67, 0xD2, 0x10,
        0xFA, 0x41, 0xDF, 0x48, 0x3B, 0xE9, 0x3F, 0xFF, 0xC4, 0x00, 0x16, 0x01,
        0x01, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x05, 0x07, 0x04, 0xFF, 0xC4, 0x00, 0x16, 0x11,
        0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x03, 0x04, 0xFF, 0xDA, 0x00, 0x08, 0x01,
        0x03, 0x11, 0x00, 0x3F, 0x00, 0xC3, 0x33, 0x87, 0xE6, 0x70, 0xF4, 0xCE,
        0x1F, 0x99, 0xC4, 0x36, 0x67, 0x0F, 0xCC, 0xE1, 0xF9, 0x9C, 0x3F, 0x33,
        0x88, 0x6C, 0xCE, 0x1F, 0x99, 0xC3, 0xD3, 0x38, 0x7E, 0x67, 0x10, 0xD9,
        0x9C, 0x3F, 0x33, 0x87, 0xE6, 0x70, 0xFC, 0xCE, 0x3F, 0xFF, 0xD9
    };
    return kJpeg;
}

/**
 * @brief The image of CrossDeviceJpeg coded in two scans, Y and then Cb with Cr
 *        interleaved, made the same way as MultiScanJpeg.
 */
const std::vector<uint8_t> &TwoScanJpeg() {
    static const std::vector<uint8_t> kJpeg = {
        0xFF, 0xD8, 0xFF, 0xDB, 0x00, 0x43, 0x00, 0x08, 0x06, 0x06, 0x07, 0x06,
        0x05, 0x08, 0x07, 0x07, 0x07, 0x09, 0x09, 0x08, 0x0A, 0x0C, 0x14, 0x0D,
        0x0C, 0x0B, 0x0B, 0x0C, 0x19, 0x12, 0x13, 0x0F, 0x14, 0x1D, 0x1A, 0x1F,
        0x1E, 0x1D, 0x1A, 0x1C, 0x1C, 0x20, 0x24, 0x2E, 0x27, 0x20, 0x22, 0x2C,
        0x23, 0x1C, 0x1C, 0x28, 0x37, 0x29, 0x2C, 0x30, 0x31, 0x34, 0x34, 0x34,
        0x1F, 0x27, 0x39, 0x3D, 0x38, 0x32, 0x3C, 0x2E, 0x33, 0x34, 0x32, 0xFF,
        0xDB, 0x00, 0x43, 0x01, 0x09, 0x09, 0x09, 0x0C, 0x0B, 0x0C, 0x18, 0x0D,
        0x0D, 0x18, 0x32, 0x21, 0x1C, 0x21, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32,
        0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32,
        0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32,
        0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32,
        0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0xFF, 0xC0, 0x00, 0x11,
        0x08, 0x00, 0x40, 0x00, 0x40, 0x03, 0x01, 0x22, 0x00, 0x02, 0x11, 0x01,
        0x03, 0x11, 0x01, 0xFF, 0xC4, 0x00, 0x17, 0x00, 0x01, 0x01, 0x01, 0x01,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x04, 0x03, 0x06, 0x07, 0xFF, 0xC4, 0x00, 0x17, 0x10, 0x00, 0x03, 0x01,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x02, 0x03, 0x61, 0xFF, 0xDA, 0x00, 0x08, 0x01, 0x01, 0x00,
        0x00, 0x3F, 0x00, 0xE4, 0xE9, 0x0C, 0x10, 0x91, 0xC2, 0xE9, 0x1C, 0x10,
        0x90, 0xC1, 0x09, 0x0C, 0x10, 0x91, 0xC2, 0xE9, 0x1C, 0x10, 0x90, 0x33,
        0x49, 0x0C, 0x10, 0x91, 0xC2, 0xE9, 0x1C, 0x10, 0x90, 0x10, 0x90, 0xC1,
        0x09, 0x1C, 0x2E, 0x91, 0xC1, 0x09, 0x03, 0x34, 0x90, 0xC1, 0x09, 0x1C,
        0x2E, 0x91, 0xC1, 0x09, 0x01, 0x09, 0x0C, 0x10, 0x91, 0xC2, 0xE9, 0x1C,
        0x10, 0x90, 0x33, 0x49, 0x1C, 0x10, 0x91, 0xC2, 0xE9, 0x1C, 0x10, 0x90,
        0x10, 0x91, 0xC2, 0xE9, 0x1C, 0x10, 0x90, 0xC1, 0x09, 0x03, 0x34, 0x91,
        0xC2, 0xE9, 0x1C, 0x10, 0x90, 0xC1, 0x09, 0x01, 0x09, 0x1C, 0x2E, 0x91,
        0xC1, 0x09, 0x0C, 0x10, 0x90, 0x33, 0x49, 0x1C, 0x2E, 0x91, 0xC1, 0x09,
        0x0C, 0x10, 0x90, 0x10, 0x91, 0xC2, 0xE9, 0x1C, 0x10, 0x90, 0xC1, 0x09,
        0x0C, 0x33, 0x49, 0x1C, 0x2E, 0x91, 0xC1, 0x09, 0x0C, 0x10, 0x90, 0xC1,
        0x09, 0x1C, 0x2E, 0x91, 0xC1, 0x09, 0x01, 0x09, 0x0C, 0x33, 0x49, 0x1C,
        0x2E, 0x91, 0xC1, 0x09, 0x01, 0x09, 0x0C, 0x10, 0x91, 0xC2, 0xE9, 0x1C,
        0x10, 0x90, 0x10, 0x90, 0xC3, 0xFF, 0xC4, 0x00, 0x17, 0x01, 0x01, 0x01,
        0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x05, 0x07, 0x06, 0x04, 0xFF, 0xC4, 0x00, 0x16, 0x11, 0x00,
        0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x03, 0x04, 0xFF, 0xDA, 0x00, 0x0A, 0x02, 0x02,
        0x11, 0x03, 0x11, 0x00, 0x3F, 0x00, 0xAB, 0xBE, 0x93, 0x86, 0x67, 0x03,
        0xBE, 0x91, 0xF9, 0x9C, 0x0E, 0xFA, 0x47, 0xA6, 0x70, 0x3B, 0xE9, 0x1F,
        0x99, 0xC6, 0x9D, 0xF4, 0x90, 0xD9, 0x9C, 0x0E, 0xFA, 0x47, 0xE6, 0x70,
        0x3B, 0xE9, 0x1F, 0x99, 0xC0, 0xEF, 0xA4, 0x7E, 0x67, 0x1A, 0x67, 0xD2,
        0x43, 0x66, 0x70, 0x43, 0xE9, 0x1F, 0x99, 0xC0, 0xEF, 0xA4, 0x7A, 0x67,
        0x03, 0xBE, 0x91, 0xF9, 0x9C, 0x69, 0x9F, 0x49, 0x0D, 0x99, 0xC1, 0x0F,
        0xA4, 0x7E, 0x67, 0x03, 0xBE, 0x91, 0xF9, 0x9C, 0x0E, 0xFA, 0x47, 0xE6,
        0x71, 0xFF, 0xD9
    };
    return kJpeg;
}

/**
 * @brief The image of CrossDeviceJpeg coded in three scans in the order Cr, Cb,
 *        Y, made the same way as MultiScanJpeg.
 */
const std::vector<uint8_t> &ChromaFirstScanJpeg() {
    static const std::vector<uint8_t> kJpeg = {
        0xFF, 0xD8, 0xFF, 0xDB, 0x00, 0x43, 0x00, 0x08, 0x06, 0x06, 0x07, 0x06,
        0x05, 0x08, 0x07, 0x07, 0x07, 0x09, 0x09, 0x08, 0x0A, 0x0C, 0x14, 0x0D,
        0x0C, 0x0B, 0x0B, 0x0C, 0x19, 0x12, 0x13, 0x0F, 0x14, 0x1D, 0x1A, 0x1F,
        0x1E, 0x1D, 0x1A, 0x1C, 0x1C, 0x20, 0x24, 0x2E, 0x27, 0x20, 0x22, 0x2C,
        0x23, 0x1C, 0x1C, 0x28, 0x37, 0x29, 0x2C, 0x30, 0x31, 0x34, 0x34, 0x34,
        0x1F, 0x27, 0x39, 0x3D, 0x38, 0x32, 0x3C, 0x2E, 0x33, 0x34, 0x32, 0xFF,
        0xDB, 0x00, 0x43, 0x01, 0x09, 0x09, 0x09, 0x0C, 0x0B, 0x0C, 0x18, 0x0D,
        0x0D, 0x18, 0x32, 0x21, 0x1C, 0x21, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32,
        0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32,
        0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32,
        0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32,
        0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0xFF, 0xC0, 0x00, 0x11,
        0x08, 0x00, 0x40, 0x00, 0x40, 0x03, 0x01, 0x22, 0x00, 0x02, 0x11, 0x01,
        0x03, 0x11, 0x01, 0xFF, 0xC4, 0x00, 0x16, 0x01, 0x01, 0x01, 0x01, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x05, 0x07, 0x04, 0xFF, 0xC4, 0x00, 0x16, 0x11, 0x00, 0x03, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x03, 0x04, 0xFF, 0xDA, 0x00, 0x08, 0x01, 0x03, 0x11, 0x00, 0x3F,
        0x00, 0xC3, 0x33, 0x87, 0xE6, 0x70, 0xF4, 0xCE, 0x1F, 0x99, 0xC4, 0x36,
        0x67, 0x0F, 0xCC, 0xE1, 0xF9, 0x9C, 0x3F, 0x33, 0x88, 0x6C, 0xCE, 0x1F,
        0x99, 0xC3, 0xD3, 0x38, 0x7E, 0x67, 0x10, 0xD9, 0x9C, 0x3F, 0x33, 0x87,
        0xE6, 0x70, 0xFC, 0xCE, 0x3F, 0xFF, 0xC4, 0x00, 0x16, 0x01, 0x01, 0x01,
        0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x05, 0x06, 0x07, 0xFF, 0xC4, 0x00, 0x16, 0x11, 0x00, 0x03,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x03, 0x04, 0xFF, 0xDA, 0x00, 0x08, 0x01, 0x02, 0x11,
        0x00, 0x3F, 0x00, 0xD5, 0xDF, 0x48, 0x3B, 0xE9, 0x07, 0x7D, 0x20, 0xEF,
        0xA4, 0xA7, 0x7D, 0x20, 0xEF, 0xA4, 0x1D, 0xF4, 0x83, 0xBE, 0x92, 0x99,
        0xF4, 0x84, 0x3E, 0x90, 0x77, 0xD2, 0x0E, 0xFA, 0x4A, 0x67, 0xD2, 0x10,
        0xFA, 0x41, 0xDF, 0x48, 0x3B, 0xE9, 0x3F, 0xFF, 0xC4, 0x00, 0x17, 0x00,
        0x01, 0x01, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x04, 0x03, 0x06, 0x07, 0xFF, 0xC4, 0x00, 0x17,
        0x10, 0x00, 0x03, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x03, 0x61, 0xFF, 0xDA, 0x00,
        0x08, 0x01, 0x01, 0x00, 0x00, 0x3F, 0x00, 0xE4, 0xE9, 0x0C, 0x10, 0x91,
        0xC2, 0xE9, 0x1C, 0x10, 0x90, 0xC1, 0x09, 0x0C, 0x10, 0x91, 0xC2, 0xE9,
        0x1C, 0x10, 0x90, 0x33, 0x49, 0x0C, 0x10, 0x91, 0xC2, 0xE9, 0x1C, 0x10,
        0x90, 0x10, 0x90, 0xC1, 0x09, 0x1C, 0x2E, 0x91, 0xC1, 0x09, 0x03, 0x34,
        0x90, 0xC1, 0x09, 0x1C, 0x2E, 0x91, 0xC1, 0x09, 0x01, 0x09, 0x0C, 0x10,
        0x91, 0xC2, 0xE9, 0x1C, 0x10, 0x90, 0x33, 0x49, 0x1C, 0x10, 0x91, 0xC2,
        0xE9, 0x1C, 0x10, 0x90, 0x10, 0x91, 0xC2, 0xE9, 0x1C, 0x10, 0x90, 0xC1,
        0x09, 0x03, 0x34, 0x91, 0xC2, 0xE9, 0x1C, 0x10, 0x90, 0xC1, 0x09, 0x01,
        0x09, 0x1C, 0x2E, 0x91, 0xC1, 0x09, 0x0C, 0x10, 0x90, 0x33, 0x49, 0x1C,
        0x2E, 0x91, 0xC1, 0x09, 0x0C, 0x10, 0x90, 0x10, 0x91, 0xC2, 0xE9, 0x1C,
        0x10, 0x90, 0xC1, 0x09, 0x0C, 0x33, 0x49, 0x1C, 0x2E, 0x91, 0xC1, 0x09,
        0x0C, 0x10, 0x90, 0xC1, 0x09, 0x1C, 0x2E, 0x91, 0xC1, 0x09, 0x01, 0x09,
        0x0C, 0x33, 0x49, 0x1C, 0x2E, 0x91, 0xC1, 0x09, 0x01, 0x09, 0x0C, 0x10,
        0x91, 0xC2, 0xE9, 0x1C, 0x10, 0x90, 0x10, 0x90, 0xC3, 0xFF, 0xD9
    };
    return kJpeg;
}

/**
 * @brief The gradient of CrossDeviceJpeg as a 64x64 4:2:2 baseline JPEG, decoded
 *        by TestCropMatchesFullDecode.
 */
const std::vector<uint8_t> &Gradient422Jpeg() {
    static const std::vector<uint8_t> kJpeg = {
        0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 0x4A, 0x46, 0x49, 0x46, 0x00, 0x01,
        0x01, 0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00, 0xFF, 0xDB, 0x00, 0x43,
        0x00, 0x08, 0x06, 0x06, 0x07, 0x06, 0x05, 0x08, 0x07, 0x07, 0x07, 0x09,
        0x09, 0x08, 0x0A, 0x0C, 0x14, 0x0D, 0x0C, 0x0B, 0x0B, 0x0C, 0x19, 0x12,
        0x13, 0x0F, 0x14, 0x1D, 0x1A, 0x1F, 0x1E, 0x1D, 0x1A, 0x1C, 0x1C, 0x20,
        0x24, 0x2E, 0x27, 0x20, 0x22, 0x2C, 0x23, 0x1C, 0x1C, 0x28, 0x37, 0x29,
        0x2C, 0x30, 0x31, 0x34, 0x34, 0x34, 0x1F, 0x27, 0x39, 0x3D, 0x38, 0x32,
        0x3C, 0x2E, 0x33, 0x34, 0x32, 0xFF, 0xDB, 0x00, 0x43, 0x01, 0x09, 0x09,
        0x09, 0x0C, 0x0B, 0x0C, 0x18, 0x0D, 0x0D, 0x18, 0x32, 0x21, 0x1C, 0x21,
        0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32,
        0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32,
        0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32,
        0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32,
        0x32, 0x32, 0xFF, 0xC0, 0x00, 0x11, 0x08, 0x00, 0x40, 0x00, 0x40, 0x03,
        0x01, 0x21, 0x00, 0x02, 0x11, 0x01, 0x03, 0x11, 0x01, 0xFF, 0xC4, 0x00,
        0x17, 0x00, 0x01, 0x01, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x03, 0x06, 0x07, 0xFF, 0xC4,
        0x00, 0x17, 0x10, 0x00, 0x03, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x03, 0x61, 0xFF,
        0xC4, 0x00, 0x17, 0x01, 0x01, 0x01, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x05, 0x07, 0x06, 0x04,
        0xFF, 0xC4, 0x00, 0x17, 0x11, 0x00, 0x03, 0x01, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x03,
        0x04, 0xFF, 0xDA, 0x00, 0x0C, 0x03, 0x01, 0x00, 0x02, 0x11, 0x03, 0x11,
        0x00, 0x3F, 0x00, 0xE4, 0xE9, 0x0C, 0x10, 0x91, 0xC2, 0xBF, 0x7A, 0x9C,
        0xD9, 0x9C, 0xBA, 0x47, 0x04, 0x24, 0x30, 0x1E, 0xF5, 0x1F, 0xCC, 0xE2,
        0x12, 0x18, 0x21, 0x23, 0x80, 0xF7, 0xA8, 0xFE, 0x67, 0x2E, 0x91, 0xC1,
        0x09, 0x00, 0x7B, 0xD4, 0x7F, 0x33, 0x99, 0xA4, 0x86, 0x08, 0x48, 0xE1,
        0xB7, 0xBD, 0x48, 0xC6, 0x67, 0x2E, 0x91, 0xC1, 0x09, 0x00, 0x8B, 0xD4,
        0x7B, 0x33, 0x88, 0x48, 0x60, 0x84, 0x8E, 0x03, 0xDE, 0xA3, 0xF9, 0x9C,
        0xBA, 0x47, 0x04, 0x24, 0x01, 0xEF, 0x51, 0xFC, 0xCE, 0x66, 0x92, 0x18,
        0x21, 0x23, 0x86, 0xDE, 0xF5, 0x23, 0x19, 0x9C, 0xBA, 0x47, 0x04, 0x24,
        0x01, 0xEF, 0x51, 0xFC, 0xCE, 0x21, 0x21, 0x82, 0x12, 0x38, 0x0F, 0x7A,
        0x8F, 0x66, 0x72, 0xE9, 0x1C, 0x10, 0x90, 0x07, 0xBD, 0x47, 0xF3, 0x39,
        0x9A, 0x48, 0xE0, 0x84, 0x8E, 0x1B, 0x7B, 0xD4, 0x8C, 0x66, 0x72, 0xE9,
        0x1C, 0x10, 0x90, 0x08, 0xBD, 0x47, 0xF3, 0x38, 0x84, 0x8E, 0x17, 0x48,
        0xE0, 0x3D, 0xEA, 0x3F, 0x99, 0xC4, 0x24, 0x30, 0x42, 0x40, 0x1E, 0xF5,
        0x1E, 0xCC, 0xE6, 0x69, 0x23, 0x85, 0xD2, 0x38, 0x6D, 0xEF, 0x52, 0x31,
        0x99, 0xC4, 0x24, 0x30, 0x42, 0x40, 0x1E, 0xF5, 0x1F, 0xCC, 0xE2, 0x12,
        0x38, 0x5D, 0x23, 0x80, 0xF7, 0xA8, 0xFE, 0x67, 0x10, 0x90, 0xC1, 0x09,
        0x00, 0x7B, 0xD4, 0x7F, 0x33, 0x99, 0xA4, 0x8E, 0x17, 0x48, 0xE1, 0xB7,
        0xBD, 0x48, 0xC6, 0x67, 0x10, 0x90, 0xC1, 0x09, 0x00, 0x7B, 0xD4, 0x7B,
        0x33, 0x88, 0x48, 0xE1, 0x74, 0x8E, 0x04, 0x5E, 0xA3, 0xF9, 0x9C, 0x42,
        0x43, 0x04, 0x24, 0x30, 0x1E, 0xF5, 0x1F, 0xCC, 0xE6, 0x69, 0x23, 0x85,
        0xD2, 0x38, 0x6D, 0xEF, 0x52, 0x31, 0x99, 0xC4, 0x24, 0x30, 0x42, 0x43,
        0x01, 0xEF, 0x51, 0xFC, 0xCE, 0x21, 0x23, 0x85, 0xD2, 0x38, 0x0F, 0x7A,
        0x8F, 0x66, 0x71, 0x09, 0x01, 0x09, 0x0C, 0x07, 0xBD, 0x47, 0xF3, 0x39,
        0x9A, 0x48, 0xE1, 0x74, 0x8E, 0x1B, 0x7B, 0xD4, 0x8C, 0x66, 0x71, 0x09,
        0x01, 0x09, 0x0C, 0x07, 0xBD, 0x47, 0xF3, 0x38, 0x84, 0x8E, 0x17, 0x48,
        0xE0, 0x45, 0xEA, 0x3F, 0x99, 0xC4, 0x24, 0x04, 0x24, 0x30, 0x1E, 0xF5,
        0x1E, 0xCC, 0xE7, 0xFF, 0xD9
    };
    return kJpeg;
}

/**
 * @brief The gradient of CrossDeviceJpeg as a 64x64 4:4:0 baseline JPEG, decoded
 *        by TestCropMatchesFullDecode.
 */
const std::vector<uint8_t> &Gradient440Jpeg() {
    static const std::vector<uint8_t> kJpeg = {
        0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 0x4A, 0x46, 0x49, 0x46, 0x00, 0x01,
        0x01, 0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00, 0xFF, 0xDB, 0x00, 0x43,
        0x00, 0x08, 0x06, 0x06, 0x07, 0x06, 0x05, 0x08, 0x07, 0x07, 0x07, 0x09,
        0x09, 0x08, 0x0A, 0x0C, 0x14, 0x0D, 0x0C, 0x0B, 0x0B, 0x0C, 0x19, 0x12,
        0x13, 0x0F, 0x14, 0x1D, 0x1A, 0x1F, 0x1E, 0x1D, 0x1A, 0x1C, 0x1C, 0x20,
        0x24, 0x2E, 0x27, 0x20, 0x22, 0x2C, 0x23, 0x1C, 0x1C, 0x28, 0x37, 0x29,
        0x2C, 0x30, 0x31, 0x34, 0x34, 0x34, 0x1F, 0x27, 0x39, 0x3D, 0x38, 0x32,
        0x3C, 0x2E, 0x33, 0x34, 0x32, 0xFF, 0xDB, 0x00, 0x43, 0x01, 0x09, 0x09,
        0x09, 0x0C, 0x0B, 0x0C, 0x18, 0x0D, 0x0D, 0x18, 0x32, 0x21, 0x1C, 0x21,
        0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32,
        0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32,
        0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32,
        0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32,
        0x32, 0x32, 0xFF, 0xC0, 0x00, 0x11, 0x08, 0x00, 0x40, 0x00, 0x40, 0x03,
        0x01, 0x12, 0x00, 0x02, 0x11, 0x01, 0x03, 0x11, 0x01, 0xFF, 0xC4, 0x00,
        0x17, 0x00, 0x01, 0x01, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x05, 0x04, 0x06, 0x07, 0xFF, 0xC4,
        0x00, 0x17, 0x10, 0x00, 0x03, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x03, 0x61, 0xFF,
        0xC4, 0x00, 0x18, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x05, 0x06, 0x08,
        0x07, 0xFF, 0xC4, 0x00, 0x17, 0x11, 0x00, 0x03, 0x01, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02,
        0x03, 0x04, 0xFF, 0xDA, 0x00, 0x0C, 0x03, 0x01, 0x00, 0x02, 0x11, 0x03,
        0x11, 0x00, 0x3F, 0x00, 0xE4, 0xE9, 0x0C, 0x11, 0x48, 0x61, 0xEB, 0xAF,
        0xA4, 0x93, 0x3B, 0x13, 0x24, 0x70, 0x45, 0x23, 0x80, 0xDF, 0x49, 0x42,
        0x76, 0x25, 0x48, 0xE0, 0x8A, 0x47, 0x01, 0xBE, 0x91, 0xF3, 0xB1, 0x32,
        0x43, 0x04, 0x52, 0x00, 0xDF, 0x49, 0x42, 0x76, 0x26, 0x48, 0x60, 0x8A,
        0x43, 0x01, 0xBE, 0x91, 0xF3, 0xB1, 0x32, 0x47, 0x04, 0x52, 0x38, 0x0D,
        0xF4, 0x8F, 0x9D, 0x89, 0x52, 0x38, 0x22, 0x91, 0xC0, 0x6F, 0xA4, 0xA1,
        0x3B, 0x13, 0x24, 0x04, 0x52, 0x00, 0xDF, 0x48, 0xF9, 0xD8, 0xCD, 0x24,
        0x30, 0x45, 0x23, 0x86, 0xCD, 0xF4, 0x9C, 0xFD, 0x3B, 0x13, 0x24, 0x70,
        0x45, 0x23, 0x80, 0xDF, 0x48, 0xF9, 0xD8, 0x95, 0x23, 0x82, 0x29, 0x1C,
        0x06, 0xFA, 0x4A, 0x13, 0xB1, 0x32, 0x40, 0x45, 0x20, 0x0D, 0xF4, 0x8F,
        0x9D, 0x89, 0x92, 0x18, 0x22, 0x91, 0xC0, 0x6F, 0xA4, 0xA1, 0x3B, 0x13,
        0x24, 0x70, 0x41, 0x23, 0x80, 0xDF, 0x48, 0xF9, 0xD8, 0x99, 0x23, 0x82,
        0x29, 0x0C, 0x06, 0xFA, 0x47, 0xCE, 0xC4, 0xC9, 0x01, 0x14, 0x80, 0x37,
        0xD2, 0x50, 0x9D, 0x8C, 0xD2, 0x47, 0x04, 0x52, 0x38, 0x6C, 0xDF, 0x49,
        0xCF, 0xB3, 0xB1, 0x2A, 0x47, 0x04, 0x52, 0x38, 0x0D, 0xF4, 0x94, 0x27,
        0x62, 0x64, 0x86, 0x08, 0xA4, 0x30, 0x1B, 0xE9, 0x1F, 0x3B, 0x13, 0x24,
        0x04, 0x52, 0x00, 0xDF, 0x48, 0xF9, 0xD8, 0x99, 0x23, 0x82, 0x29, 0x1C,
        0x06, 0xFA, 0x4A, 0x13, 0xB1, 0x2A, 0x47, 0x04, 0x52, 0x38, 0x0D, 0xF4,
        0x8F, 0x9D, 0x89, 0x92, 0x18, 0x22, 0x90, 0xC0, 0x6F, 0xA4, 0xA1, 0x3B,
        0x13, 0x24, 0x04, 0x52, 0x18, 0x0D, 0xF4, 0x8F, 0x9D, 0x8C, 0xD2, 0x47,
        0x04, 0x52, 0x38, 0x6C, 0xDF, 0x49, 0xCF, 0xD3, 0xB1, 0x2A, 0x47, 0x04,
        0x52, 0x38, 0x0D, 0xF4, 0x8F, 0x9D, 0x89, 0x92, 0x18, 0x22, 0x90, 0x06,
        0xFA, 0x4A, 0x13, 0xB1, 0x32, 0x43, 0x04, 0x52, 0x18, 0x0D, 0xF4, 0x8F,
        0x9D, 0x89, 0x92, 0x38, 0x22, 0x91, 0xC0, 0x6F, 0xA4, 0x7C, 0xEC, 0x4A,
        0x91, 0xC1, 0x14, 0x8E, 0x03, 0x7D, 0x25, 0x09, 0xD8, 0x99, 0x20, 0x22,
        0x90, 0x06, 0xFA, 0x47, 0xCE, 0xC4, 0xC9, 0x0C, 0x11, 0x48, 0x60, 0x37,
        0xD2, 0x50, 0x9D, 0x8F, 0xFF, 0xD9
    };
    return kJpeg;
}

/**
 * @brief A color of the TestOddDimensionChroma images, as RGB and as the Cb and Cr samples JPEG encodes it as
 *        (ITU-T T.871).
 */
struct OddDimensionColor {
    uint8_t rgb[3];
    uint8_t cb;
    uint8_t cr;
};

/** @brief The color of the TestOddDimensionChroma images, except for their last row or column. */
constexpr OddDimensionColor kBodyColor = {{200, 30, 30}, 99, 213};
/** @brief The color of the last row (odd height) or the last column (odd width) of the TestOddDimensionChroma images. */
constexpr OddDimensionColor kEdgeColor = {{30, 30, 200}, 213, 114};

/**
 * @brief A 64x65 4:2:0 baseline JPEG, decoded by TestOddDimensionChroma.
 *
 * The TestOddDimensionChroma images are kBodyColor except for their last row (odd height) or last column (odd width),
 * which is kEdgeColor. The last chroma row or column of such an image covers only that image row or column, so it
 * has the chroma of kEdgeColor, and the one before it the chroma of kBodyColor. The images were encoded with
 * libjpeg-turbo at quality 95 with optimized Huffman tables.
 */
const std::vector<uint8_t> &OddHeight420Jpeg() {
    static const std::vector<uint8_t> kJpeg = {
        0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 0x4A, 0x46, 0x49, 0x46, 0x00, 0x01,
        0x01, 0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00, 0xFF, 0xDB, 0x00, 0x43,
        0x00, 0x02, 0x01, 0x01, 0x01, 0x01, 0x01, 0x02, 0x01, 0x01, 0x01, 0x02,
        0x02, 0x02, 0x02, 0x02, 0x04, 0x03, 0x02, 0x02, 0x02, 0x02, 0x05, 0x04,
        0x04, 0x03, 0x04, 0x06, 0x05, 0x06, 0x06, 0x06, 0x05, 0x06, 0x06, 0x06,
        0x07, 0x09, 0x08, 0x06, 0x07, 0x09, 0x07, 0x06, 0x06, 0x08, 0x0B, 0x08,
        0x09, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x06, 0x08, 0x0B, 0x0C, 0x0B, 0x0A,
        0x0C, 0x09, 0x0A, 0x0A, 0x0A, 0xFF, 0xDB, 0x00, 0x43, 0x01, 0x02, 0x02,
        0x02, 0x02, 0x02, 0x02, 0x05, 0x03, 0x03, 0x05, 0x0A, 0x07, 0x06, 0x07,
        0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A,
        0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A,
        0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A,
        0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A,
        0x0A, 0x0A, 0xFF, 0xC0, 0x00, 0x11, 0x08, 0x00, 0x41, 0x00, 0x40, 0x03,
        0x01, 0x22, 0x00, 0x02, 0x11, 0x01, 0x03, 0x11, 0x01, 0xFF, 0xC4, 0x00,
        0x15, 0x00, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x08, 0xFF, 0xC4, 0x00, 0x14,
        0x10, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xFF, 0xC4, 0x00, 0x16, 0x01, 0x01,
        0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x09, 0x07, 0xFF, 0xC4, 0x00, 0x14, 0x11, 0x01,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0xFF, 0xDA, 0x00, 0x0C, 0x03, 0x01, 0x00, 0x02,
        0x11, 0x03, 0x11, 0x00, 0x3F, 0x00, 0x90, 0xC0, 0x61, 0x6A, 0xA8, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x09, 0xFC, 0x05,
        0xC8, 0x47, 0x30, 0x00, 0x00, 0x00, 0x00, 0x7F, 0xFF, 0xD9
    };
    return kJpeg;
}

/** @brief A 64x65 4:4:0 baseline JPEG (luma sampled 1x2), decoded by TestOddDimensionChroma. */
const std::vector<uint8_t> &OddHeight440Jpeg() {
    static const std::vector<uint8_t> kJpeg = {
        0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 0x4A, 0x46, 0x49, 0x46, 0x00, 0x01,
        0x01, 0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00, 0xFF, 0xDB, 0x00, 0x43,
        0x00, 0x02, 0x01, 0x01, 0x01, 0x01, 0x01, 0x02, 0x01, 0x01, 0x01, 0x02,
        0x02, 0x02, 0x02, 0x02, 0x04, 0x03, 0x02, 0x02, 0x02, 0x02, 0x05, 0x04,
        0x04, 0x03, 0x04, 0x06, 0x05, 0x06, 0x06, 0x06, 0x05, 0x06, 0x06, 0x06,
        0x07, 0x09, 0x08, 0x06, 0x07, 0x09, 0x07, 0x06, 0x06, 0x08, 0x0B, 0x08,
        0x09, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x06, 0x08, 0x0B, 0x0C, 0x0B, 0x0A,
        0x0C, 0x09, 0x0A, 0x0A, 0x0A, 0xFF, 0xDB, 0x00, 0x43, 0x01, 0x02, 0x02,
        0x02, 0x02, 0x02, 0x02, 0x05, 0x03, 0x03, 0x05, 0x0A, 0x07, 0x06, 0x07,
        0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A,
        0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A,
        0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A,
        0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A,
        0x0A, 0x0A, 0xFF, 0xC0, 0x00, 0x11, 0x08, 0x00, 0x41, 0x00, 0x40, 0x03,
        0x01, 0x12, 0x00, 0x02, 0x11, 0x01, 0x03, 0x11, 0x01, 0xFF, 0xC4, 0x00,
        0x15, 0x00, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x08, 0xFF, 0xC4, 0x00, 0x14,
        0x10, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xFF, 0xC4, 0x00, 0x16, 0x01, 0x01,
        0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x09, 0x07, 0xFF, 0xC4, 0x00, 0x14, 0x11, 0x01,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0xFF, 0xDA, 0x00, 0x0C, 0x03, 0x01, 0x00, 0x02,
        0x11, 0x03, 0x11, 0x00, 0x3F, 0x00, 0x90, 0xC6, 0x16, 0xAA, 0x80, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x09, 0xFC, 0x5C, 0x84, 0x73, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x7F, 0xFF, 0xD9
    };
    return kJpeg;
}

/** @brief A 65x64 4:2:0 baseline JPEG, decoded by TestOddDimensionChroma. */
const std::vector<uint8_t> &OddWidth420Jpeg() {
    static const std::vector<uint8_t> kJpeg = {
        0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 0x4A, 0x46, 0x49, 0x46, 0x00, 0x01,
        0x01, 0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00, 0xFF, 0xDB, 0x00, 0x43,
        0x00, 0x02, 0x01, 0x01, 0x01, 0x01, 0x01, 0x02, 0x01, 0x01, 0x01, 0x02,
        0x02, 0x02, 0x02, 0x02, 0x04, 0x03, 0x02, 0x02, 0x02, 0x02, 0x05, 0x04,
        0x04, 0x03, 0x04, 0x06, 0x05, 0x06, 0x06, 0x06, 0x05, 0x06, 0x06, 0x06,
        0x07, 0x09, 0x08, 0x06, 0x07, 0x09, 0x07, 0x06, 0x06, 0x08, 0x0B, 0x08,
        0x09, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x06, 0x08, 0x0B, 0x0C, 0x0B, 0x0A,
        0x0C, 0x09, 0x0A, 0x0A, 0x0A, 0xFF, 0xDB, 0x00, 0x43, 0x01, 0x02, 0x02,
        0x02, 0x02, 0x02, 0x02, 0x05, 0x03, 0x03, 0x05, 0x0A, 0x07, 0x06, 0x07,
        0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A,
        0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A,
        0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A,
        0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A,
        0x0A, 0x0A, 0xFF, 0xC0, 0x00, 0x11, 0x08, 0x00, 0x40, 0x00, 0x41, 0x03,
        0x01, 0x22, 0x00, 0x02, 0x11, 0x01, 0x03, 0x11, 0x01, 0xFF, 0xC4, 0x00,
        0x15, 0x00, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x08, 0xFF, 0xC4, 0x00, 0x14,
        0x10, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xFF, 0xC4, 0x00, 0x16, 0x01, 0x01,
        0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x09, 0x07, 0xFF, 0xC4, 0x00, 0x14, 0x11, 0x01,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0xFF, 0xDA, 0x00, 0x0C, 0x03, 0x01, 0x00, 0x02,
        0x11, 0x03, 0x11, 0x00, 0x3F, 0x00, 0x90, 0xC0, 0x61, 0x6A, 0xA8, 0x00,
        0x00, 0x00, 0x00, 0x09, 0xFC, 0x05, 0xC8, 0x47, 0x35, 0x00, 0x02, 0x1B,
        0xAC, 0x60, 0x00, 0x00, 0x00, 0x00, 0x27, 0xF0, 0x17, 0x21, 0x1C, 0xD4,
        0x00, 0x08, 0x6E, 0xB1, 0x80, 0x00, 0x00, 0x00, 0x00, 0x9F, 0xC0, 0x5C,
        0x84, 0x73, 0x50, 0x00, 0x21, 0xBA, 0xC6, 0x00, 0x00, 0x00, 0x00, 0x02,
        0x7F, 0x01, 0x72, 0x11, 0xCD, 0xFF, 0xD9
    };
    return kJpeg;
}

/** @brief A 65x64 4:2:2 baseline JPEG, decoded by TestOddDimensionChroma. */
const std::vector<uint8_t> &OddWidth422Jpeg() {
    static const std::vector<uint8_t> kJpeg = {
        0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 0x4A, 0x46, 0x49, 0x46, 0x00, 0x01,
        0x01, 0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00, 0xFF, 0xDB, 0x00, 0x43,
        0x00, 0x02, 0x01, 0x01, 0x01, 0x01, 0x01, 0x02, 0x01, 0x01, 0x01, 0x02,
        0x02, 0x02, 0x02, 0x02, 0x04, 0x03, 0x02, 0x02, 0x02, 0x02, 0x05, 0x04,
        0x04, 0x03, 0x04, 0x06, 0x05, 0x06, 0x06, 0x06, 0x05, 0x06, 0x06, 0x06,
        0x07, 0x09, 0x08, 0x06, 0x07, 0x09, 0x07, 0x06, 0x06, 0x08, 0x0B, 0x08,
        0x09, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x06, 0x08, 0x0B, 0x0C, 0x0B, 0x0A,
        0x0C, 0x09, 0x0A, 0x0A, 0x0A, 0xFF, 0xDB, 0x00, 0x43, 0x01, 0x02, 0x02,
        0x02, 0x02, 0x02, 0x02, 0x05, 0x03, 0x03, 0x05, 0x0A, 0x07, 0x06, 0x07,
        0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A,
        0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A,
        0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A,
        0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A,
        0x0A, 0x0A, 0xFF, 0xC0, 0x00, 0x11, 0x08, 0x00, 0x40, 0x00, 0x41, 0x03,
        0x01, 0x21, 0x00, 0x02, 0x11, 0x01, 0x03, 0x11, 0x01, 0xFF, 0xC4, 0x00,
        0x15, 0x00, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x08, 0xFF, 0xC4, 0x00, 0x14,
        0x10, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xFF, 0xC4, 0x00, 0x16, 0x01, 0x01,
        0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x09, 0x07, 0xFF, 0xC4, 0x00, 0x14, 0x11, 0x01,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0xFF, 0xDA, 0x00, 0x0C, 0x03, 0x01, 0x00, 0x02,
        0x11, 0x03, 0x11, 0x00, 0x3F, 0x00, 0x90, 0xC6, 0x16, 0xAA, 0x80, 0x00,
        0x00, 0x09, 0xFC, 0x5C, 0x84, 0x73, 0x50, 0x02, 0x1B, 0xAC, 0x60, 0x00,
        0x00, 0x02, 0x7F, 0x17, 0x21, 0x1C, 0xD4, 0x00, 0x86, 0xEB, 0x18, 0x00,
        0x00, 0x00, 0x9F, 0xC5, 0xC8, 0x47, 0x35, 0x00, 0x21, 0xBA, 0xC6, 0x00,
        0x00, 0x00, 0x27, 0xF1, 0x72, 0x11, 0xCD, 0x40, 0x08, 0x6E, 0xB1, 0x80,
        0x00, 0x00, 0x09, 0xFC, 0x5C, 0x84, 0x73, 0x50, 0x02, 0x1B, 0xAC, 0x60,
        0x00, 0x00, 0x02, 0x7F, 0x17, 0x21, 0x1C, 0xD4, 0x00, 0x86, 0xEB, 0x18,
        0x00, 0x00, 0x00, 0x9F, 0xC5, 0xC8, 0x47, 0x35, 0x00, 0x21, 0xBA, 0xC6,
        0x00, 0x00, 0x00, 0x27, 0xF1, 0x72, 0x11, 0xCD, 0xFF, 0xD9
    };
    return kJpeg;
}

/** @brief Frees a HIP device buffer owned by a std::unique_ptr. */
struct HipBufferDeleter {
    void operator()(void *buffer) const { (void)hipFree(buffer); }
};

/** @brief Destroys a rocJPEG decoder handle owned by a std::unique_ptr. */
struct RocJpegHandleDeleter {
    void operator()(void *handle) const { (void)rocJpegDestroy(handle); }
};

/**
 * @brief A reproducible pseudo random number generator (xorshift32).
 *
 * A fuzz failure is only actionable if it can be replayed, so the generator is
 * seeded deterministically and the seed is printed with every run.
 */
class FuzzRandom {
    public:
        explicit FuzzRandom(uint32_t seed) : state_(seed == 0 ? 1u : seed) {}
        uint32_t Next() {
            state_ ^= state_ << 13;
            state_ ^= state_ >> 17;
            state_ ^= state_ << 5;
            return state_;
        }
        /** @brief Returns a value in [0, bound), or 0 when bound is 0. */
        uint32_t Below(uint32_t bound) { return bound == 0 ? 0 : Next() % bound; }
    private:
        uint32_t state_;
};

/**
 * @brief Renders one byte as two uppercase hex digits, for naming a case after
 *        the marker code it is built around.
 */
std::string ToHex(uint8_t value) {
    std::ostringstream oss;
    oss << std::uppercase << std::hex << std::setfill('0') << std::setw(2) << static_cast<int>(value);
    return oss.str();
}

/**
 * @brief Renders a stream as hex so a failing fuzz case can be pasted back in.
 *
 * Long streams are elided in the middle; the head holds the marker structure
 * and the tail holds the truncation point, which is what a triage usually needs.
 */
std::string HexDump(const std::vector<uint8_t> &data) {
    static constexpr size_t kHead = 48;
    static constexpr size_t kTail = 16;
    std::ostringstream oss;
    oss << std::uppercase << std::hex << std::setfill('0');
    oss << "size=" << std::dec << data.size() << " bytes:";
    const bool elide = data.size() > kHead + kTail;
    const size_t head_count = elide ? kHead : data.size();
    for (size_t i = 0; i < head_count; i++) {
        oss << (i % 16 == 0 ? "\n  " : " ") << std::hex << std::setw(2) << static_cast<int>(data[i]);
    }
    if (elide) {
        oss << "\n  ... " << std::dec << (data.size() - kHead - kTail) << " bytes omitted ...";
        for (size_t i = data.size() - kTail; i < data.size(); i++) {
            oss << " " << std::hex << std::setw(2) << static_cast<int>(data[i]);
        }
    }
    return oss.str();
}

/**
 * @brief Reports whether a status is one of the documented RocJpegStatus values.
 *
 * A status outside the enum means the parser returned uninitialized or
 * corrupted state rather than a decision about the stream.
 */
bool IsKnownStatus(RocJpegStatus status) {
    return status <= ROCJPEG_STATUS_SUCCESS && status > ROCJPEG_STATUS_MAX_VALUE;
}

/**
 * @brief Finds the offset of the first occurrence of a marker in a stream.
 *
 * @param data The stream to search.
 * @param marker The marker code that follows the 0xFF prefix.
 * @return The offset of the 0xFF byte, or data.size() when the marker is absent.
 */
size_t FindMarker(const std::vector<uint8_t> &data, uint8_t marker) {
    for (size_t i = 0; i + 1 < data.size(); i++) {
        if (data[i] == 0xFF && data[i + 1] == marker) {
            return i;
        }
    }
    return data.size();
}

/**
 * @brief Finds a marker by walking the segment structure of a stream.
 *
 * Unlike FindMarker this does not match byte pairs inside segment payloads. It
 * starts at SOI and steps from one marker to the next, skipping each
 * length-bearing payload by its declared size, so a 0xFF marker_code planted in
 * an APPn or DQT payload is never mistaken for a real marker. The walk gives up
 * as soon as the structure stops making sense, which keeps callers from drawing
 * conclusions from a stream whose layout could not be followed.
 *
 * @param data The stream to search.
 * @param marker The marker code that follows the 0xFF prefix.
 * @return The offset of the 0xFF byte, or data.size() when the marker was not
 *         reached, including when the walk could not be completed.
 */
size_t FindStructuralMarker(const std::vector<uint8_t> &data, uint8_t marker) {
    if (data.size() < 2 || data[0] != 0xFF || data[1] != 0xD8) {
        return data.size();
    }
    size_t offset = 2;
    while (offset + 1 < data.size()) {
        if (data[offset] != 0xFF) {
            return data.size();
        }
        // ISO/IEC 10918-1 B.1.1.2: any number of 0xFF fill bytes may precede a
        // marker, so the code is the first byte after the run of 0xFF.
        while (offset < data.size() && data[offset] == 0xFF) {
            offset++;
        }
        if (offset >= data.size()) {
            return data.size();
        }
        const uint8_t marker_code = data[offset++];
        if (marker_code == marker) {
            return offset - 2;
        }
        if (marker_code == 0x00 || marker_code == 0x01 || (marker_code >= 0xD0 && marker_code <= 0xD9)) {
            // TEM, the restart markers and SOI/EOI carry no payload. A 0x00 here
            // would be byte stuffing outside entropy-coded data, which is not a
            // structure this walk can follow.
            if (marker_code == 0x00 || marker_code == 0xD9) {
                return data.size();
            }
            continue;
        }
        if (offset + 1 >= data.size()) {
            return data.size();
        }
        const size_t segment_length = (static_cast<size_t>(data[offset]) << 8) | data[offset + 1];
        if (segment_length < 2 || segment_length > data.size() - offset) {
            return data.size();
        }
        offset += segment_length;
    }
    return data.size();
}

/**
 * @brief Reports whether a scan body carries at least one byte of coded data.
 *
 * Not every byte between the scan header and the EOI is entropy-coded data, so
 * a byte count cannot answer this. ISO/IEC 10918-1 B.1.1.2 and B.1.1.3 define
 * what a 0xFF introduces inside a scan: a run of fill bytes before a marker, a
 * stuffed 0x00 standing for one real 0xFF of coded data, or a restart marker
 * that carries no bits of its own. Everything else is coded data. Walking those
 * tokens is what separates a scan of "FF D0 FF D9", which holds nothing but a
 * restart, from one that actually encodes a block.
 *
 * @param data The stream the scan belongs to.
 * @param scan_start The offset of the first byte after the scan header.
 * @param scan_end The offset one past the last byte of the scan.
 * @return true when the scan contains at least one byte of coded data.
 */
bool ScanHasEntropyData(const std::vector<uint8_t> &data, size_t scan_start, size_t scan_end) {
    size_t offset = scan_start;
    while (offset < scan_end) {
        if (data[offset] != 0xFF) {
            return true;
        }
        // Any number of 0xFF fill bytes may precede a marker, so the code is
        // the first byte after the run.
        while (offset < scan_end && data[offset] == 0xFF) {
            offset++;
        }
        if (offset >= scan_end) {
            // A trailing 0xFF run is fill or a truncated marker, never data.
            return false;
        }
        const uint8_t marker_code = data[offset];
        if (marker_code == 0x00) {
            // Byte stuffing: this pair stands for one 0xFF of coded data.
            return true;
        }
        if (marker_code < 0xD0 || marker_code > 0xD7) {
            // Any other marker terminates the scan, so nothing beyond it counts.
            return false;
        }
        offset++;
    }
    return false;
}

/**
 * @brief Reads an unsigned environment variable, falling back to a default.
 *
 * The whole string has to be a positive number that fits in a uint32_t. A
 * value that is out of range, negative or only partly numeric is rejected
 * rather than narrowed, because narrowing would quietly change how much
 * fuzzing runs: 4294967296 would wrap to zero and skip the fuzz loops
 * altogether, and "100junk" would be read as 100. A rejected value is
 * reported so that a typo in the override does not look like a clean run.
 */
uint32_t EnvOrDefault(const char *name, uint32_t fallback) {
    const char *value = std::getenv(name);
    if (value == nullptr || *value == '\0') {
        return fallback;
    }
    // strtoull negates a leading minus into the unsigned range, so "-18446744073709551615"
    // would come back as 1. Reject the sign before parsing instead. That means
    // skipping exactly the leading whitespace strtoull skips: looking at a
    // narrower set would leave the sign behind a character the loop stops on but
    // strtoull steps over, and "\n-18446744073709551615" would parse as 1 again.
    const char *digits = value;
    while (std::isspace(static_cast<unsigned char>(*digits))) {
        digits++;
    }
    char *end = nullptr;
    const unsigned long long parsed = std::strtoull(digits, &end, 0);
    if (*digits != '-' && end != digits && *end == '\0' && parsed > 0 && parsed <= UINT32_MAX) {
        return static_cast<uint32_t>(parsed);
    }
    std::cerr << "warning: ignoring " << name << "=" << value
              << ", expected a number between 1 and " << UINT32_MAX
              << "; using " << fallback << std::endl;
    return fallback;
}

/**
 * @brief A crop rectangle that the decode APIs must reject for the 16x16 ColorSeedJpeg.
 */
struct InvalidCropCase {
    const char *name;
    int16_t left;
    int16_t top;
    int16_t right;
    int16_t bottom;
};

/**
 * @brief Crop rectangles that do not lie within a 16x16 image.
 *
 * The offset case mirrors a crop sized to fit the image but positioned so that
 * it runs past the right and bottom edges, which was previously accepted.
 */
const std::vector<InvalidCropCase> &InvalidCropCases() {
    static const std::vector<InvalidCropCase> kCases = {
        {"right past the image width", 0, 0, 32, 16},
        {"bottom past the image height", 0, 0, 16, 32},
        {"image-sized crop at an offset", 8, 8, 24, 24},
        {"negative left", -2, 0, 8, 8},
        {"negative top", 0, -2, 8, 8},
        {"right before left", 8, 0, 4, 8},
        {"bottom before top", 0, 8, 8, 4},
        {"zero width", 4, 4, 4, 8},
    };
    return kCases;
}

/**
 * @brief Builds decode parameters with the crop rectangle of the given case.
 */
RocJpegDecodeParams CropDecodeParams(const InvalidCropCase &crop_case) {
    RocJpegDecodeParams decode_params = {};
    decode_params.output_format = ROCJPEG_OUTPUT_NATIVE;
    decode_params.crop_rectangle.left = crop_case.left;
    decode_params.crop_rectangle.top = crop_case.top;
    decode_params.crop_rectangle.right = crop_case.right;
    decode_params.crop_rectangle.bottom = crop_case.bottom;
    return decode_params;
}

/**
 * @brief Builds a JPEG of the given size and sampling factors from the color seed, by default a flat 4:2:0 image.
 *
 * The 16x16 seed is below the minimum size the hardware decoder accepts, so tests that need a decode to be
 * submitted build a larger image from it the same way as the restart marker fixture of TestStreamParseFuzz: the
 * frame is widened to width x height, a DRI segment of one MCU is inserted ahead of the scan header, and the
 * scan repeats an all-zero MCU once per 16x16 block with a restart marker between MCUs.
 *
 * Any sampling factors with 2x2 luma keep the MCU at 16x16. The MCU is coded for them with the seed's Huffman
 * tables, in which an all-zero luma block is 1 bit of DC plus 1 bit of EOB, and a chroma block, whose only DC symbol
 * is category 3, is 1 bit of code plus 3 additional bits plus 1 bit of EOB. That is 18 bits for 4:2:0 and 28 for
 * 4:4:0 with Cb and Cr at 2x1, padded to a byte boundary with 1 bits. Category 3 codes differences of 4 to 7, so
 * where a chroma component has two blocks per MCU their DC values differ and the chroma is not flat.
 *
 * @param width The image width; a multiple of 16.
 * @param height The image height; a multiple of 16.
 * @param sampling_factors The Y, Cb, and Cr sampling factor bytes of the frame header (horizontal factor in the high
 *        nibble); the Y factors must be 2x2.
 * @return The stream, or an empty vector if the Y sampling factors are not 2x2 or the seed no longer carries parsable
 *         SOF and SOS segments.
 */
std::vector<uint8_t> FlatColorJpeg(uint16_t width, uint16_t height,
                                   const std::array<uint8_t, 3> &sampling_factors = {0x22, 0x11, 0x11}) {
    const std::vector<uint8_t> &seed = ColorSeedJpeg();
    const size_t sof_offset = FindMarker(seed, 0xC0);
    const size_t sos_offset = FindMarker(seed, 0xDA);
    if (sampling_factors[0] != 0x22 || sof_offset + 18 > seed.size() || sos_offset + 4 > seed.size()) {
        return {};
    }
    const size_t scan_start = sos_offset + 2 + ((static_cast<size_t>(seed[sos_offset + 2]) << 8) | seed[sos_offset + 3]);
    if (scan_start > seed.size()) {
        return {};
    }
    std::vector<uint8_t> jpeg(seed.begin(), seed.begin() + scan_start);
    jpeg[sof_offset + 5] = static_cast<uint8_t>(height >> 8);
    jpeg[sof_offset + 6] = static_cast<uint8_t>(height & 0xFF);
    jpeg[sof_offset + 7] = static_cast<uint8_t>(width >> 8);
    jpeg[sof_offset + 8] = static_cast<uint8_t>(width & 0xFF);
    // The component descriptors follow the 8-byte segment header as (identifier, sampling factors, quantisation table)
    // triplets.
    uint32_t mcu_bits = 0;
    for (size_t i = 0; i < sampling_factors.size(); i++) {
        jpeg[sof_offset + 11 + 3 * i] = sampling_factors[i];
        mcu_bits += (sampling_factors[i] >> 4) * (sampling_factors[i] & 0x0F) * (i == 0 ? 2u : 5u);
    }
    const std::vector<uint8_t> dri_segment = {0xFF, 0xDD, 0x00, 0x04, 0x00, 0x01};
    jpeg.insert(jpeg.begin() + sos_offset, dri_segment.begin(), dri_segment.end());
    std::vector<uint8_t> complete_mcu((mcu_bits + 7) / 8, 0x00);
    if (mcu_bits % 8 != 0) {
        complete_mcu.back() = static_cast<uint8_t>(0xFF >> (mcu_bits % 8));
    }
    const uint32_t num_mcus = (width / 16u) * (height / 16u);
    for (uint32_t i = 0; i < num_mcus; i++) {
        if (i > 0) {
            jpeg.push_back(0xFF);
            jpeg.push_back(static_cast<uint8_t>(0xD0 + (i - 1) % 8));
        }
        jpeg.insert(jpeg.end(), complete_mcu.begin(), complete_mcu.end());
    }
    jpeg.push_back(0xFF);
    jpeg.push_back(0xD9);
    return jpeg;
}

/**
 * @brief How the samples of one output plane cover the image, for comparing a crop with the full decode.
 *
 * A sample takes bytes_per_sample bytes and covers x_subsampling x y_subsampling pixels. Sample (row, column) of a
 * crop whose top left corner is (left, top) must equal sample (top / y_subsampling + row, left / x_subsampling + column)
 * of the full decode: the chroma of the crop starts with the chroma sample covering its left column and top row. The
 * samples of a packed YUYV plane are macropixels of two pixels, whose chroma follows that rule but whose two luma
 * bytes come from the crop's own pixels.
 */
struct PlaneLayout {
    uint32_t x_subsampling;
    uint32_t y_subsampling;
    uint32_t bytes_per_sample;
    bool packed_yuyv;
};

/**
 * @brief Describes the planes of an output format for the chroma subsamplings of TestCropMatchesFullDecode: 4:2:0,
 *        4:2:2 and 4:4:0.
 */
std::vector<PlaneLayout> OutputPlaneLayouts(RocJpegOutputFormat output_format, RocJpegChromaSubsampling subsampling) {
    const PlaneLayout pixel = {1, 1, 1, false};
    const PlaneLayout chroma = {subsampling == ROCJPEG_CSS_440 ? 1u : 2u, subsampling == ROCJPEG_CSS_422 ? 1u : 2u, 1, false};
    switch (output_format) {
        case ROCJPEG_OUTPUT_NATIVE:
            if (subsampling == ROCJPEG_CSS_420) {
                // Luma, then interleaved U,V pairs.
                return {pixel, {2, 2, 2, false}};
            } else if (subsampling == ROCJPEG_CSS_422) {
                // Y0, U, Y1, V macropixels.
                return {{2, 1, 4, true}};
            }
            return {pixel, chroma, chroma};
        case ROCJPEG_OUTPUT_YUV_PLANAR:
            return {pixel, chroma, chroma};
        case ROCJPEG_OUTPUT_Y:
            return {pixel};
        case ROCJPEG_OUTPUT_RGB:
            return {{1, 1, 3, false}};
        default:
            return {pixel, pixel, pixel};
    }
}

/**
 * @brief Counts the bytes of one plane of a crop that differ from the full decode, as described by PlaneLayout.
 *
 * Only width / x_subsampling columns and height / y_subsampling rows of samples are compared, which every output holds
 * whatever the parity of the crop size. Packed YUYV rows are compared over all width * 2 bytes instead: with an odd
 * width they end with the Y and U of the last pixel, half a macropixel that whole-macropixel columns would leave out.
 *
 * @param layout The layout of the plane.
 * @param crop The plane of the crop.
 * @param full The same plane of the full decode.
 * @param pitch The pitch of both planes.
 * @param crop_params The decode parameters of the crop.
 * @param first_mismatch Receives the position and the values of the first differing byte.
 * @return The number of differing bytes.
 */
uint32_t CountCropMismatches(const PlaneLayout &layout, const std::vector<uint8_t> &crop, const std::vector<uint8_t> &full,
                             uint32_t pitch, const RocJpegDecodeParams &crop_params, std::string &first_mismatch) {
    const uint32_t left = crop_params.crop_rectangle.left;
    const uint32_t top = crop_params.crop_rectangle.top;
    const uint32_t num_rows = (crop_params.crop_rectangle.bottom - top) / layout.y_subsampling;
    const uint32_t num_columns = (crop_params.crop_rectangle.right - left) / layout.x_subsampling;
    const uint32_t num_row_bytes = layout.packed_yuyv ? (crop_params.crop_rectangle.right - left) * 2
                                                      : num_columns * layout.bytes_per_sample;
    uint32_t num_mismatches = 0;
    for (uint32_t row = 0; row < num_rows; row++) {
        const size_t crop_row = static_cast<size_t>(row) * pitch;
        const size_t full_row = static_cast<size_t>(top / layout.y_subsampling + row) * pitch;
        for (uint32_t byte = 0; byte < num_row_bytes; byte++) {
            const uint32_t column = byte / layout.bytes_per_sample;
            const uint32_t byte_in_sample = byte % layout.bytes_per_sample;
            uint32_t full_byte = (left / layout.x_subsampling + column) * layout.bytes_per_sample + byte_in_sample;
            if (layout.packed_yuyv && byte_in_sample % 2 == 0) {
                // Y0 and Y1 of macropixel `column` are the luma of crop pixels 2 * column and 2 * column + 1.
                full_byte = (left + 2 * column + byte_in_sample / 2) * 2;
            }
            if (crop[crop_row + byte] != full[full_row + full_byte]) {
                if (num_mismatches == 0) {
                    first_mismatch = "row " + std::to_string(row) + ", byte " + std::to_string(byte) + ": expected " +
                                     std::to_string(full[full_row + full_byte]) + " but got " + std::to_string(crop[crop_row + byte]);
                }
                num_mismatches++;
            }
        }
    }
    return num_mismatches;
}

/**
 * @brief An image decoded by TestOddDimensionChroma, with the chroma subsampling and the component sizes
 *        rocJpegGetImageInfo must report for it.
 */
struct OddDimensionImage {
    const char *name;
    const std::vector<uint8_t> &(*jpeg)();
    RocJpegChromaSubsampling subsampling;
    uint32_t width;
    uint32_t height;
    uint32_t chroma_width;  // Rounded up, as ITU-T T.81 defines the dimensions of a subsampled component.
    uint32_t chroma_height; // Rounded up.
};

/** @brief The images decoded by TestOddDimensionChroma. */
const std::vector<OddDimensionImage> &OddDimensionImages() {
    static const std::vector<OddDimensionImage> kImages = {
        {"64x65 4:2:0", OddHeight420Jpeg, ROCJPEG_CSS_420, 64, 65, 32, 33},
        {"64x65 4:4:0", OddHeight440Jpeg, ROCJPEG_CSS_440, 64, 65, 64, 33},
        {"65x64 4:2:0", OddWidth420Jpeg, ROCJPEG_CSS_420, 65, 64, 33, 32},
        {"65x64 4:2:2", OddWidth422Jpeg, ROCJPEG_CSS_422, 65, 64, 33, 64},
    };
    return kImages;
}

/** @brief The pitch and the number of rows of an output plane. */
struct PlaneSize {
    uint32_t pitch;
    uint32_t rows;
};

/** @brief The number of bytes after each output plane of TestOddDimensionChroma that a decode must not change. */
constexpr size_t kCanarySize = 64;
/** @brief The fill of the TestOddDimensionChroma output buffers, which is far from every sample of its images. */
constexpr uint8_t kOutputFill = 0xA5;
/** @brief How far a decoded sample may be from the value of its color, for the JPEG compression and the RGB conversion. */
constexpr int kSampleTolerance = 16;

/**
 * @brief Decodes into planes of exactly the given sizes, each followed by a canary, and reads the planes back.
 *
 * The planes share one allocation, each followed by kCanarySize bytes, so a decode that writes past the end of a
 * plane changes the canary after it rather than memory the test cannot see. The whole allocation starts out filled
 * with kOutputFill.
 *
 * @param handle The decoder handle.
 * @param stream_handle The parsed stream to decode.
 * @param decode_params The output format and crop rectangle of the decode.
 * @param sizes The pitch and rows of each plane, in channel order.
 * @param label Describes the decode in error messages.
 * @param planes Receives the planes, pitch * rows bytes each.
 * @return EXIT_SUCCESS if the decode succeeds and leaves every canary unchanged, EXIT_FAILURE otherwise.
 */
int DecodeIntoPlanes(RocJpegHandle handle, RocJpegStreamHandle stream_handle, const RocJpegDecodeParams &decode_params,
                     const std::vector<PlaneSize> &sizes, const std::string &label, std::vector<std::vector<uint8_t>> &planes) {
    planes.clear();
    std::vector<size_t> offsets;
    size_t total_size = 0;
    for (const PlaneSize &size : sizes) {
        offsets.push_back(total_size);
        total_size += static_cast<size_t>(size.pitch) * size.rows + kCanarySize;
    }
    void *buffer = nullptr;
    if (hipMalloc(&buffer, total_size) != hipSuccess) {
        std::cerr << label << ": hipMalloc failed for the output" << std::endl;
        return EXIT_FAILURE;
    }
    std::unique_ptr<void, HipBufferDeleter> buffer_owner(buffer);
    if (hipMemset(buffer, kOutputFill, total_size) != hipSuccess) {
        std::cerr << label << ": hipMemset failed for the output" << std::endl;
        return EXIT_FAILURE;
    }
    RocJpegImage destination = {};
    for (size_t c = 0; c < sizes.size(); c++) {
        destination.channel[c] = static_cast<uint8_t *>(buffer) + offsets[c];
        destination.pitch[c] = sizes[c].pitch;
    }
    RocJpegStatus rocjpeg_status = rocJpegDecode(handle, stream_handle, &decode_params, &destination);
    if (rocjpeg_status != ROCJPEG_STATUS_SUCCESS) {
        std::cerr << label << ": Expected ROCJPEG_STATUS_SUCCESS but got " << rocJpegGetErrorName(rocjpeg_status) << std::endl;
        return EXIT_FAILURE;
    }
    std::vector<uint8_t> output(total_size);
    if (hipMemcpy(output.data(), buffer, total_size, hipMemcpyDeviceToHost) != hipSuccess) {
        std::cerr << label << ": Failed to copy the output to the host" << std::endl;
        return EXIT_FAILURE;
    }
    int result = EXIT_SUCCESS;
    for (size_t c = 0; c < sizes.size(); c++) {
        const size_t plane_end = offsets[c] + static_cast<size_t>(sizes[c].pitch) * sizes[c].rows;
        planes.emplace_back(output.begin() + offsets[c], output.begin() + plane_end);
        if (std::any_of(output.begin() + plane_end, output.begin() + plane_end + kCanarySize,
                        [](uint8_t value) { return value != kOutputFill; })) {
            std::cerr << label << ": Expected nothing written past channel " << c << " (pitch " << sizes[c].pitch << ", "
                      << sizes[c].rows << " rows) but the canary after it was overwritten" << std::endl;
            result = EXIT_FAILURE;
        }
    }
    return result;
}

/**
 * @brief Checks that the last row or column of a decoded plane has the edge color of the TestOddDimensionChroma
 *        images, and the row or column before it the body color.
 *
 * @param plane A plane read back by DecodeIntoPlanes.
 * @param pitch The pitch of the plane.
 * @param width The width of the plane in pixels.
 * @param height The height of the plane in rows.
 * @param bytes_per_pixel 1 for a Y, U, or V plane, 3 for interleaved RGB.
 * @param last_rows True to check the last two rows, false to check the last two columns.
 * @param edge The bytes_per_pixel expected bytes of every pixel of the last row or column.
 * @param body The bytes_per_pixel expected bytes of every pixel of the row or column before it.
 * @param label Describes the plane in error messages.
 * @return EXIT_SUCCESS if every byte is within kSampleTolerance of its expected value, EXIT_FAILURE otherwise.
 */
int CheckLastTwoLines(const std::vector<uint8_t> &plane, uint32_t pitch, uint32_t width, uint32_t height, uint32_t bytes_per_pixel,
                      bool last_rows, const uint8_t *edge, const uint8_t *body, const std::string &label) {
    const uint32_t num_lines = last_rows ? height : width;
    const uint32_t line_length = last_rows ? width : height;
    for (uint32_t line = num_lines - 2; line < num_lines; line++) {
        const uint8_t *expected = (line == num_lines - 1) ? edge : body;
        for (uint32_t i = 0; i < line_length; i++) {
            const size_t offset = last_rows ? static_cast<size_t>(line) * pitch + i * bytes_per_pixel
                                            : static_cast<size_t>(i) * pitch + line * bytes_per_pixel;
            for (uint32_t k = 0; k < bytes_per_pixel; k++) {
                if (std::abs(static_cast<int>(plane[offset + k]) - static_cast<int>(expected[k])) > kSampleTolerance) {
                    std::cerr << label << ": Expected " << static_cast<int>(expected[k]) << " but got " << static_cast<int>(plane[offset + k])
                              << " in " << (last_rows ? "row " : "column ") << line << " (pixel " << i << ", byte " << k << ")" << std::endl;
                    return EXIT_FAILURE;
                }
            }
        }
    }
    return EXIT_SUCCESS;
}

/**
 * @brief Builds a flat JPEG of the smallest size the decoder accepts and parses it into a stream handle.
 *
 * @param handle The decoder handle whose minimum image size is used.
 * @param stream_handle The stream handle to parse the JPEG into.
 * @param jpeg Receives the stream, which must stay alive while stream_handle is decoded.
 * @param width Receives the image width.
 * @param height Receives the image height.
 * @return EXIT_SUCCESS if the stream was built and parsed, EXIT_FAILURE otherwise.
 */
int ParseMinimumSizeFlatJpeg(RocJpegHandle handle, RocJpegStreamHandle stream_handle, std::vector<uint8_t> &jpeg,
                             uint16_t &width, uint16_t &height) {
    RocJpegDecodeCaps decode_caps = {};
    RocJpegStatus rocjpeg_status = rocJpegGetDecoderCaps(handle, &decode_caps);
    if (rocjpeg_status != ROCJPEG_STATUS_SUCCESS) {
        std::cerr << "rocJpegGetDecoderCaps: Expected ROCJPEG_STATUS_SUCCESS but got " << rocJpegGetErrorName(rocjpeg_status) << std::endl;
        return EXIT_FAILURE;
    }
    // Round the minimum size the decoder accepts up to whole 16x16 MCUs.
    width = static_cast<uint16_t>((std::max(decode_caps.min_width, 16u) + 15u) & ~15u);
    height = static_cast<uint16_t>((std::max(decode_caps.min_height, 16u) + 15u) & ~15u);
    jpeg = FlatColorJpeg(width, height);
    if (jpeg.empty()) {
        std::cerr << "The color seed no longer carries parsable SOF and SOS segments." << std::endl;
        return EXIT_FAILURE;
    }
    rocjpeg_status = rocJpegStreamParse(jpeg.data(), jpeg.size(), stream_handle);
    if (rocjpeg_status != ROCJPEG_STATUS_SUCCESS) {
        std::cerr << "Expected ROCJPEG_STATUS_SUCCESS when parsing the " << width << "x" << height << " flat JPEG but got "
                  << rocJpegGetErrorName(rocjpeg_status) << std::endl;
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}

/**
 * @brief Raw output format values that the decode APIs must reject.
 *
 * ROCJPEG_OUTPUT_FORMAT_MAX is the number of output formats, not an output format. The other values lie outside the
 * enum, as a C caller or a language binding can pass them.
 */
const std::vector<int32_t> &InvalidOutputFormats() {
    static const std::vector<int32_t> kValues = {ROCJPEG_OUTPUT_FORMAT_MAX, 99, -1};
    return kValues;
}

/**
 * @brief Builds decode parameters with the given raw output format value and no cropping.
 *
 * The value is copied into output_format as a C caller would store it, because converting a value outside the range
 * of RocJpegOutputFormat to the enum is undefined in C++.
 */
RocJpegDecodeParams OutputFormatDecodeParams(int32_t output_format) {
    RocJpegDecodeParams decode_params = {};
    static_assert(sizeof(decode_params.output_format) == sizeof(output_format), "RocJpegOutputFormat is not 32 bits wide");
    std::memcpy(&decode_params.output_format, &output_format, sizeof(output_format));
    return decode_params;
}

/** @brief How long a child process of TestInaccessibleDestinationDecode may run before it counts as hung. */
constexpr int kChildTimeoutSeconds = 60;

/**
 * @brief The size of each allocation that RunInaccessibleDestinationChild makes for output buffers.
 *
 * The runtime gives an allocation of more than 2 MiB a memory block of its own, while smaller allocations can share
 * one. When the devices are peers, the first copy into memory of another device makes HIP map that memory for the
 * devices that can access it, and the runtime maps its whole block, so a copy into one buffer could make another
 * accessible if they shared a block.
 */
constexpr size_t kOwnBlockBytes = 4 << 20;

/**
 * @brief Gives SIGCHLD its default action while it exists, and then restores the previous one.
 *
 * The test can inherit SIGCHLD ignored from the process that started it. The system then reaps a child itself, and
 * waitpid cannot wait for it.
 */
class DefaultSigchldAction {
  public:
    DefaultSigchldAction() {
        struct sigaction action = {};
        action.sa_handler = SIG_DFL;
        sigemptyset(&action.sa_mask);
        restore_ = sigaction(SIGCHLD, &action, &previous_) == 0;
    }
    ~DefaultSigchldAction() {
        if (restore_) {
            (void)sigaction(SIGCHLD, &previous_, nullptr);
        }
    }
    DefaultSigchldAction(const DefaultSigchldAction &) = delete;
    DefaultSigchldAction &operator=(const DefaultSigchldAction &) = delete;

  private:
    struct sigaction previous_ = {};
    bool restore_ = false;
};

/**
 * @brief Runs RocJpegApiNegativeTests::RunInaccessibleDestinationChild for one direction in a new process of this
 *        executable, and waits for it, killing it if it has not finished within kChildTimeoutSeconds.
 *
 * @param handle_device The device the decoder handle is created on.
 * @param destination_device The device the output buffers are allocated on.
 * @return The exit code of the child process, or -1 if it could not be started, was killed by a signal or timed out.
 */
int RunInaccessibleDestinationChildProcess(int handle_device, int destination_device) {
    const std::string label = "with a handle on device " + std::to_string(handle_device) + " into memory of device " +
                              std::to_string(destination_device);
    const std::string args[] = {"/proc/self/exe", RocJpegApiNegativeTests::kInaccessibleDestinationChildArg,
                                std::to_string(handle_device), std::to_string(destination_device),
                                std::to_string(static_cast<long>(getpid()))};
    char *const argv[] = {const_cast<char *>(args[0].c_str()), const_cast<char *>(args[1].c_str()),
                          const_cast<char *>(args[2].c_str()), const_cast<char *>(args[3].c_str()),
                          const_cast<char *>(args[4].c_str()), nullptr};
    // Flush, so that what this process printed so far comes before the output of the child.
    std::cout << std::flush;
    std::cerr << std::flush;
    const DefaultSigchldAction sigchld_action;
    pid_t pid = 0;
    const int spawn_error = posix_spawn(&pid, args[0].c_str(), nullptr, nullptr, argv, environ);
    if (spawn_error != 0) {
        std::cerr << "Failed to start the child process for decoding " << label << ": posix_spawn returned " << spawn_error << std::endl;
        return -1;
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(kChildTimeoutSeconds);
    int wait_status = 0;
    for (;;) {
        const pid_t waited = waitpid(pid, &wait_status, WNOHANG);
        if (waited == pid) {
            break;
        }
        if (waited < 0 && errno != EINTR) {
            const int wait_errno = errno;
            std::cerr << "Failed to wait for the child process decoding " << label << ": waitpid failed with errno " << wait_errno << std::endl;
            // ECHILD means that the child is gone, and its process ID may belong to another process by now.
            if (wait_errno != ECHILD) {
                (void)kill(pid, SIGKILL);
                (void)waitpid(pid, &wait_status, 0);
            }
            return -1;
        }
        if (std::chrono::steady_clock::now() >= deadline) {
            (void)kill(pid, SIGKILL);
            (void)waitpid(pid, &wait_status, 0);
            std::cerr << "Decoding " << label << " did not finish within " << kChildTimeoutSeconds << " seconds" << std::endl;
            return -1;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    if (WIFSIGNALED(wait_status)) {
        std::cerr << "The child process decoding " << label << " was killed by signal " << WTERMSIG(wait_status) << std::endl;
        return -1;
    }
    return WIFEXITED(wait_status) ? WEXITSTATUS(wait_status) : -1;
}

}  // namespace

RocJpegApiNegativeTests:: RocJpegApiNegativeTests() {};

RocJpegApiNegativeTests::~RocJpegApiNegativeTests() {
    // Either handle can still be null here, because a test that fails before
    // creating one returns straight away. Destroying a null handle is the
    // documented invalid-parameter case rather than an error worth reporting,
    // so skip it instead of printing a failure the run did not actually have.
    if (rocjpeg_handle_ != nullptr) {
        RocJpegStatus rocjpeg_status = rocJpegDestroy(rocjpeg_handle_);
        rocjpeg_handle_ = nullptr;
        if (rocjpeg_status != ROCJPEG_STATUS_SUCCESS) {
            std::cerr << "Failed to destroy rocjpeg handle: " << rocJpegGetErrorName(rocjpeg_status) << std::endl;
        }
    }
    if (rocjpeg_stream_handle_ != nullptr) {
        RocJpegStatus rocjpeg_status = rocJpegStreamDestroy(rocjpeg_stream_handle_);
        rocjpeg_stream_handle_ = nullptr;
        if (rocjpeg_status != ROCJPEG_STATUS_SUCCESS) {
            std::cerr << "Failed to destroy rocjpeg stream handle " << rocJpegGetErrorName(rocjpeg_status) << std::endl;
        }
    }
}

int RocJpegApiNegativeTests::TestInvalidStreamCreate() {
    std::cout << "info: Executing negative test cases for the rocJpegStreamCreate API" << std::endl;
    //Scenario 1: Pass nullptr for jpeg_stream_handle
    RocJpegStatus rocjpeg_status = rocJpegStreamCreate(nullptr);
    if (rocjpeg_status != ROCJPEG_STATUS_INVALID_PARAMETER) {
        std::cerr << "Expected ROCJPEG_STATUS_INVALID_PARAMETER but got " << rocJpegGetErrorName(rocjpeg_status) << std::endl;
        return EXIT_FAILURE;
    }
    // Create a valid rocJPEG stream handle - This step ensures a valid rocjpeg_stream_handle_ is available for subsequent negative testing of other rocJPEG parser APIs.
    rocjpeg_status = rocJpegStreamCreate(&rocjpeg_stream_handle_);
    if (rocjpeg_status != ROCJPEG_STATUS_SUCCESS) {
        std::cerr << "Expected ROCJPEG_STATUS_SUCCESS but got " << rocJpegGetErrorName(rocjpeg_status) << std::endl;
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}

int RocJpegApiNegativeTests::TestInvalidStreamParse() {
    std::cout << "info: Executing negative test cases for the rocJpegStreamParse API" << std::endl;

    // Scenario 1: Pass nullptr for data and jpeg_stream_handle
    RocJpegStatus rocjpeg_status = rocJpegStreamParse(nullptr, 0, nullptr);
    if (rocjpeg_status != ROCJPEG_STATUS_INVALID_PARAMETER) {
        std::cerr << "Expected ROCJPEG_STATUS_INVALID_PARAMETER but got " << rocJpegGetErrorName(rocjpeg_status) << std::endl;
        return EXIT_FAILURE;
    }

    // Scenario 2: Pass a valid jpeg_stream_handle but nullptr for data
    rocjpeg_status = rocJpegStreamParse(nullptr, 0, rocjpeg_stream_handle_);
    if (rocjpeg_status != ROCJPEG_STATUS_INVALID_PARAMETER) {
        std::cerr << "Expected ROCJPEG_STATUS_INVALID_PARAMETER but got " << rocJpegGetErrorName(rocjpeg_status) << std::endl;
        return EXIT_FAILURE;
    }

    // Scenario 3: Invalid SOI marker
    std::vector<uint8_t> invalid_soi_data = {0xFF, 0x00}; // Invalid SOI marker
    rocjpeg_status = rocJpegStreamParse(invalid_soi_data.data(), invalid_soi_data.size(), rocjpeg_stream_handle_);
    if (rocjpeg_status != ROCJPEG_STATUS_BAD_JPEG) {
        std::cerr << "Expected ROCJPEG_STATUS_BAD_JPEG but got " << rocJpegGetErrorName(rocjpeg_status) << std::endl;
        return EXIT_FAILURE;
    }

    // Scenario 4: Invalid DRI marker
    std::vector<uint8_t> invalid_dri_data = {0xFF, 0xD8, 0xFF, 0xDD, 0x00, 0x03}; // Invalid DRI marker length
    rocjpeg_status = rocJpegStreamParse(invalid_dri_data.data(), invalid_dri_data.size(), rocjpeg_stream_handle_);
    if (rocjpeg_status != ROCJPEG_STATUS_BAD_JPEG) {
        std::cerr << "Expected ROCJPEG_STATUS_BAD_JPEG but got " << rocJpegGetErrorName(rocjpeg_status) << std::endl;
        return EXIT_FAILURE;
    }

    // Scenario 5: Invalid SOS marker - provide an invalid number of components (e.g., the number of components cannot exceed 3, but 4 is provided)
    std::vector<uint8_t> invalid_sos_data = {0xFF, 0xD8, 0xFF, 0xDA, 0x00, 0x01, 0x04}; // Invalid number of component
    rocjpeg_status = rocJpegStreamParse(invalid_sos_data.data(), invalid_sos_data.size(), rocjpeg_stream_handle_);
    if (rocjpeg_status != ROCJPEG_STATUS_BAD_JPEG) {
        std::cerr << "Expected ROCJPEG_STATUS_BAD_JPEG but got " << rocJpegGetErrorName(rocjpeg_status) << std::endl;
        return EXIT_FAILURE;
    }

    // Scenario 6: Invalid number of quantization tables in the DQT marker
    std::vector<uint8_t> invalid_quantization_data = {0xFF, 0xD8, 0xFF, 0xDB, 0x00, 0x03, 0x1F}; // Invalid quantization table
    rocjpeg_status = rocJpegStreamParse(invalid_quantization_data.data(), invalid_quantization_data.size(), rocjpeg_stream_handle_);
    if (rocjpeg_status != ROCJPEG_STATUS_BAD_JPEG) {
        std::cerr << "Expected ROCJPEG_STATUS_BAD_JPEG but got " << rocJpegGetErrorName(rocjpeg_status) << std::endl;
        return EXIT_FAILURE;
    }

    // Scenario 7: Invalid number of Huffman tables in the DHT marker
    std::vector<uint8_t> invalid_huffman_table_data = {0xFF, 0xD8, 0xFF, 0xC4, 0x00, 0x03, 0x02}; // Too many Huffman tables
    rocjpeg_status = rocJpegStreamParse(invalid_huffman_table_data.data(), invalid_huffman_table_data.size(), rocjpeg_stream_handle_);
    if (rocjpeg_status != ROCJPEG_STATUS_BAD_JPEG) {
        std::cerr << "Expected ROCJPEG_STATUS_BAD_JPEG for invalid number of Huffman tables but got " << rocJpegGetErrorName(rocjpeg_status) << std::endl;
        return EXIT_FAILURE;
    }

    // Scenario 8: Invalid AC Huffman table in the DHT marker
    std::vector<uint8_t> invalid_ac_huffman_table_data = {
        0xFF, 0xD8, //SOI
        0xFF, 0xC4, 0x00, 0x03, 0x10, // DHT with AC Hufman table
        0X00, 0X00, 0X00, 0X00, 0X00, 0X00, 0X00, 0X00, 0X00, 0X00, 0X00, 0X00, 0X00, 0X00, 0X00, 0xA3 // Array of the invalid number of AC codes - the count of values cannot exceed 0xA2, but 0xA3 is provided 
    };
    rocjpeg_status = rocJpegStreamParse(invalid_ac_huffman_table_data.data(), invalid_ac_huffman_table_data.size(), rocjpeg_stream_handle_);
    if (rocjpeg_status != ROCJPEG_STATUS_BAD_JPEG) {
        std::cerr << "Expected ROCJPEG_STATUS_BAD_JPEG but got " << rocJpegGetErrorName(rocjpeg_status) << std::endl;
        return EXIT_FAILURE;
    }

    // Scenario 9: Invalid DC Huffman table in the DHT marker
    std::vector<uint8_t> invalid_dc_huffman_table_data = {
        0xFF, 0xD8, // SOI
        0xFF, 0xC4, 0x00, 0x03, 0x01, // DHT with DC Hufman table
        0X00, 0X00, 0X00, 0X00, 0X00, 0X00, 0X00, 0X00, 0X00, 0X00, 0X00, 0X00, 0X00, 0X00, 0X00, 0x0D // Array of the invalid number of DC codes - the count of values cannot exceed 0x0C, but 0x0D is provided 
    }; // Invalid DC Huffman table
    rocjpeg_status = rocJpegStreamParse(invalid_dc_huffman_table_data.data(), invalid_dc_huffman_table_data.size(), rocjpeg_stream_handle_);
    if (rocjpeg_status != ROCJPEG_STATUS_BAD_JPEG) {
        std::cerr << "Expected ROCJPEG_STATUS_BAD_JPEG but got " << rocJpegGetErrorName(rocjpeg_status) << std::endl;
        return EXIT_FAILURE;
    }

    // Scenario 10: invalid number of JPEG component in the SOF marker
    std::vector<uint8_t> invalid_num_component_data = {
        0xFF, 0xD8, // SOI
        0xFF, 0xC0, 0x00, 0x08, // Invalid SOF with the number of component is set to 4
        0x08, 0x00, 0x10, 0x00, 0x10, 0x04
    };
    rocjpeg_status = rocJpegStreamParse(invalid_num_component_data.data(), invalid_num_component_data.size(), rocjpeg_stream_handle_);
    if (rocjpeg_status != ROCJPEG_STATUS_BAD_JPEG) {
        std::cerr << "Expected ROCJPEG_STATUS_BAD_JPEG but got " << rocJpegGetErrorName(rocjpeg_status) << std::endl;
        return EXIT_FAILURE;
    }

    // Scenario 11: Invalid quantization table selector specified in the SOF marker
    std::vector<uint8_t> Invalid_quantization_table_selector_data = {
        0xFF, 0xD8, // SOI
        0xFF, 0xC0, 0x00, 0x0B, // SOF with 3 components with invalid quantization table selector is set to 4
        0x08, 0x00, 0x10, 0x00, 0x10, 0x03, 0x00, 0x00, 0x04
    };
    rocjpeg_status = rocJpegStreamParse(Invalid_quantization_table_selector_data.data(), Invalid_quantization_table_selector_data.size(), rocjpeg_stream_handle_);
    if (rocjpeg_status != ROCJPEG_STATUS_BAD_JPEG) {
        std::cerr << "Expected ROCJPEG_STATUS_BAD_JPEG but got " << rocJpegGetErrorName(rocjpeg_status) << std::endl;
        return EXIT_FAILURE;
    }

    // Scenario 11: Mismatch in the number of components between the SOS and SOF markers
    std::vector<uint8_t> component_mismatch_data = {
        0xFF, 0xD8, // SOI
        0xFF, 0xC0, 0x00, 0x11, // SOF with 3 components
        0x08, 0x00, 0x10, 0x00, 0x10, 0x03, 0x01, 0xFF, 0x00, 0x02, 0xFF, 0x01, 0x03, 0xFF, 0x02,
        0xFF, 0xDA, 0x00, 0x07, // SOS with 2 components (mismatch)
        0x01, 0x00, 0x02, 0x11, 0x00
    };
    rocjpeg_status = rocJpegStreamParse(component_mismatch_data.data(), component_mismatch_data.size(), rocjpeg_stream_handle_);
    if (rocjpeg_status != ROCJPEG_STATUS_BAD_JPEG) {
        std::cerr << "Expected ROCJPEG_STATUS_BAD_JPEG but got " << rocJpegGetErrorName(rocjpeg_status) << std::endl;
        return EXIT_FAILURE;
    }

    // Scenario 12: Invalid Huffman table selectors in the SOS marker. A baseline
    // scan may only select DC and AC tables 0 and 1. Each invalid selector is
    // patched into the color seed, which is otherwise valid, because a hand-built
    // SOS segment without a frame header and tables in front of it is rejected
    // for other reasons before its selectors are checked.
    const std::vector<uint8_t> &selector_seed = ColorSeedJpeg();
    const size_t selector_sos_offset = FindStructuralMarker(selector_seed, 0xDA);
    // The scan header holds the marker, a 2-byte length and the scan component
    // count (offset 4), then a component identifier and a table byte for each
    // component, so the table byte of component c is at offset 6 + 2c.
    if (selector_sos_offset + 5 > selector_seed.size() ||
        selector_sos_offset + 5 + 2 * static_cast<size_t>(selector_seed[selector_sos_offset + 4]) > selector_seed.size()) {
        std::cerr << "The color seed no longer carries a parsable SOS segment." << std::endl;
        return EXIT_FAILURE;
    }
    rocjpeg_status = rocJpegStreamParse(selector_seed.data(), selector_seed.size(), rocjpeg_stream_handle_);
    if (rocjpeg_status != ROCJPEG_STATUS_SUCCESS) {
        std::cerr << "Expected ROCJPEG_STATUS_SUCCESS for the unmodified color seed but got " << rocJpegGetErrorName(rocjpeg_status) << std::endl;
        return EXIT_FAILURE;
    }
    // A table byte holds the DC selector in its high nibble and the AC selector
    // in its low nibble. Tables 2 and 3 exist only in coding processes other
    // than baseline, and tables 4 and up in none.
    static const uint8_t kInvalidTableBytes[] = {0x02, 0x03, 0x20, 0x30, 0x22, 0x33, 0x04, 0x40, 0xFF};
    const uint8_t selector_scan_components = selector_seed[selector_sos_offset + 4];
    for (uint8_t component = 0; component < selector_scan_components; component++) {
        const size_t table_byte_offset = selector_sos_offset + 6 + 2 * static_cast<size_t>(component);
        for (const uint8_t table_byte : kInvalidTableBytes) {
            std::vector<uint8_t> invalid_selector_data = selector_seed;
            invalid_selector_data[table_byte_offset] = table_byte;
            rocjpeg_status = rocJpegStreamParse(invalid_selector_data.data(), invalid_selector_data.size(), rocjpeg_stream_handle_);
            if (rocjpeg_status != ROCJPEG_STATUS_BAD_JPEG) {
                std::cerr << "Expected ROCJPEG_STATUS_BAD_JPEG for Huffman table selector byte 0x" << ToHex(table_byte)
                          << " in SOS component " << static_cast<int>(component) << " but got "
                          << rocJpegGetErrorName(rocjpeg_status) << std::endl;
                return EXIT_FAILURE;
            }
        }
    }

    // Scenario 13: Pass a length greater than UINT32_MAX with a valid JPEG. The length must be rejected without reading
    // the buffer, so no 4 GiB buffer is needed. Previously only the low 32 bits of the length reached the parser, so
    // 2^32 was parsed as an empty stream and reported as a bad JPEG, and 2^32 + size and SIZE_MAX parsed the JPEG and
    // succeeded. The JPEG is parsed with its true size first, so that the rejections can only come from the length.
    const std::vector<uint8_t> &seed = ColorSeedJpeg();
    rocjpeg_status = rocJpegStreamParse(seed.data(), seed.size(), rocjpeg_stream_handle_);
    if (rocjpeg_status != ROCJPEG_STATUS_SUCCESS) {
        std::cerr << "Expected ROCJPEG_STATUS_SUCCESS when parsing the 16x16 seed JPEG but got " << rocJpegGetErrorName(rocjpeg_status) << std::endl;
        return EXIT_FAILURE;
    }
    const size_t oversized_lengths[] = {size_t{1} << 32, (size_t{1} << 32) + seed.size(), SIZE_MAX};
    for (size_t oversized_length : oversized_lengths) {
        rocjpeg_status = rocJpegStreamParse(seed.data(), oversized_length, rocjpeg_stream_handle_);
        if (rocjpeg_status != ROCJPEG_STATUS_INVALID_PARAMETER) {
            std::cerr << "rocJpegStreamParse with length " << oversized_length << ": Expected ROCJPEG_STATUS_INVALID_PARAMETER but got "
                      << rocJpegGetErrorName(rocjpeg_status) << std::endl;
            return EXIT_FAILURE;
        }
    }

    // Scenario 14: A baseline JPEG coded in more than one scan. ISO/IEC 10918-1 (A.2, B.2.3) lets a sequential frame
    // be coded in several scans that each hold some of its components in frame order, but rocJPEG decodes only a frame
    // coded in one scan that holds every component. Such a stream is valid, so it must give
    // ROCJPEG_STATUS_JPEG_NOT_SUPPORTED, not ROCJPEG_STATUS_BAD_JPEG, which says the stream is corrupt. Previously every
    // one of them gave ROCJPEG_STATUS_BAD_JPEG. Three complete multi-scan images of CrossDeviceJpeg, each transcoded
    // without loss, must be unsupported. Then the first scan header of the one-scan-per-component image (frame
    // components 1, 2, 3) is replaced by headers that make the stream invalid. The replacements keep the original
    // coded data and later scans, which code components 2 and 3, so a first scan that codes either of them codes it
    // twice and leaves component 1 uncoded.
    struct MultiScanImage {
        const char *name;
        const std::vector<uint8_t> &(*jpeg)();
    };
    const MultiScanImage multi_scan_images[] = {
        {"one scan per component", MultiScanJpeg},
        {"a Y scan and an interleaved Cb and Cr scan", TwoScanJpeg},
        {"one scan per component in the order Cr, Cb, Y", ChromaFirstScanJpeg},
    };
    for (const MultiScanImage &image : multi_scan_images) {
        rocjpeg_status = rocJpegStreamParse(image.jpeg().data(), image.jpeg().size(), rocjpeg_stream_handle_);
        if (rocjpeg_status != ROCJPEG_STATUS_JPEG_NOT_SUPPORTED) {
            std::cerr << "Multi-scan image with " << image.name << ": Expected ROCJPEG_STATUS_JPEG_NOT_SUPPORTED but got "
                      << rocJpegGetErrorName(rocjpeg_status) << " (" << static_cast<int>(rocjpeg_status) << ")" << std::endl;
            return EXIT_FAILURE;
        }
    }
    struct ScanHeaderCase {
        const char *name;
        std::vector<uint8_t> components;  // a component identifier and a table byte for each scan component
        RocJpegStatus expected;
    };
    const ScanHeaderCase scan_header_cases[] = {
        {"component 2, which a later scan codes again", {2, 0x11}, ROCJPEG_STATUS_BAD_JPEG},
        {"components 1 and 2, 2 coded again later", {1, 0x00, 2, 0x11}, ROCJPEG_STATUS_BAD_JPEG},
        {"components 1 and 3, 3 coded again later", {1, 0x00, 3, 0x11}, ROCJPEG_STATUS_BAD_JPEG},
        {"components 2 and 3, both coded again later", {2, 0x11, 3, 0x11}, ROCJPEG_STATUS_BAD_JPEG},
        {"component 4, which the frame does not have", {4, 0x00}, ROCJPEG_STATUS_BAD_JPEG},
        {"components 3 and 2, out of frame order", {3, 0x11, 2, 0x11}, ROCJPEG_STATUS_BAD_JPEG},
        {"component 2 twice", {2, 0x11, 2, 0x11}, ROCJPEG_STATUS_BAD_JPEG},
        {"component 1 with AC Huffman table 2", {1, 0x02}, ROCJPEG_STATUS_BAD_JPEG},
        {"component 1 with DC Huffman table 2", {1, 0x20}, ROCJPEG_STATUS_BAD_JPEG},
    };
    const std::vector<uint8_t> &multi_scan = MultiScanJpeg();
    const size_t multi_scan_sos_offset = FindStructuralMarker(multi_scan, 0xDA);
    // The scan header holds the marker, a 2-byte length (8 for one component), the component count, the component
    // identifier and table byte, and the Ss, Se, and Ah/Al bytes.
    if (multi_scan_sos_offset + 10 > multi_scan.size() || multi_scan[multi_scan_sos_offset + 3] != 8 ||
        multi_scan[multi_scan_sos_offset + 4] != 1) {
        std::cerr << "The multi-scan image no longer starts with a one-component scan header." << std::endl;
        return EXIT_FAILURE;
    }
    for (const ScanHeaderCase &scan_header_case : scan_header_cases) {
        const uint8_t num_scan_components = static_cast<uint8_t>(scan_header_case.components.size() / 2);
        std::vector<uint8_t> data(multi_scan.begin(), multi_scan.begin() + multi_scan_sos_offset);
        data.insert(data.end(), {0xFF, 0xDA, 0x00, static_cast<uint8_t>(6 + 2 * num_scan_components), num_scan_components});
        data.insert(data.end(), scan_header_case.components.begin(), scan_header_case.components.end());
        data.insert(data.end(), multi_scan.begin() + multi_scan_sos_offset + 7, multi_scan.end());
        rocjpeg_status = rocJpegStreamParse(data.data(), data.size(), rocjpeg_stream_handle_);
        if (rocjpeg_status != scan_header_case.expected) {
            std::cerr << "First scan of a three-component frame with " << scan_header_case.name << ": Expected "
                      << rocJpegGetErrorName(scan_header_case.expected) << " but got " << rocJpegGetErrorName(rocjpeg_status)
                      << " (" << static_cast<int>(rocjpeg_status) << ")" << std::endl;
            return EXIT_FAILURE;
        }
    }
    // A scan with more components than its frame is invalid. The one-component gray seed gets a two-component scan.
    const std::vector<uint8_t> &gray_seed = GraySeedJpeg();
    const size_t gray_sos_offset = FindStructuralMarker(gray_seed, 0xDA);
    if (gray_sos_offset + 10 > gray_seed.size() || gray_seed[gray_sos_offset + 3] != 8 || gray_seed[gray_sos_offset + 4] != 1) {
        std::cerr << "The gray seed no longer has a one-component scan header." << std::endl;
        return EXIT_FAILURE;
    }
    std::vector<uint8_t> gray_two_components(gray_seed.begin(), gray_seed.begin() + gray_sos_offset);
    gray_two_components.insert(gray_two_components.end(), {0xFF, 0xDA, 0x00, 0x0A, 0x02, gray_seed[gray_sos_offset + 5], 0x00, 0x02, 0x00});
    gray_two_components.insert(gray_two_components.end(), gray_seed.begin() + gray_sos_offset + 7, gray_seed.end());
    rocjpeg_status = rocJpegStreamParse(gray_two_components.data(), gray_two_components.size(), rocjpeg_stream_handle_);
    if (rocjpeg_status != ROCJPEG_STATUS_BAD_JPEG) {
        std::cerr << "Two-component scan of a one-component frame: Expected ROCJPEG_STATUS_BAD_JPEG but got "
                  << rocJpegGetErrorName(rocjpeg_status) << " (" << static_cast<int>(rocjpeg_status) << ")" << std::endl;
        return EXIT_FAILURE;
    }
    // A multi-scan stream that is corrupt stays invalid: cut right after its first scan header, so the scan has no coded
    // data, without quantization tables, with its later scans cut off so that components are never coded, with a
    // later scan header cut short, with no coded data after its last scan header, or with a malformed table or
    // restart-interval segment between scans.
    struct CorruptMultiScanCase {
        std::string name;
        std::vector<uint8_t> data;
    };
    std::vector<CorruptMultiScanCase> corrupt_multi_scan_cases;
    corrupt_multi_scan_cases.push_back({"cut after the first scan header",
                                        std::vector<uint8_t>(multi_scan.begin(), multi_scan.begin() + multi_scan_sos_offset + 10)});
    std::vector<uint8_t> without_dqt = multi_scan;
    for (size_t dqt = FindStructuralMarker(without_dqt, 0xDB); dqt + 4 <= without_dqt.size();
         dqt = FindStructuralMarker(without_dqt, 0xDB)) {
        const size_t segment_size = 2 + (static_cast<size_t>(without_dqt[dqt + 2]) << 8 | without_dqt[dqt + 3]);
        without_dqt.erase(without_dqt.begin() + dqt, without_dqt.begin() + std::min(dqt + segment_size, without_dqt.size()));
    }
    if (without_dqt.size() == multi_scan.size()) {
        std::cerr << "The multi-scan image no longer has a quantization table segment." << std::endl;
        return EXIT_FAILURE;
    }
    corrupt_multi_scan_cases.push_back({"without quantization tables", without_dqt});
    // Inside entropy-coded data a 0xFF is followed only by a stuffed 0x00 or a restart marker, so the first 0xFF 0xDA
    // after a scan header starts the next scan header, and the 0xFF 0xC4 just before it the tables of that scan.
    auto find_marker_after = [&multi_scan](size_t offset, uint8_t marker) {
        const uint8_t pattern[] = {0xFF, marker};
        return static_cast<size_t>(std::search(multi_scan.begin() + offset, multi_scan.end(), pattern, pattern + 2) - multi_scan.begin());
    };
    const size_t second_sos_offset = find_marker_after(multi_scan_sos_offset + 10, 0xDA);
    const size_t second_dht_offset = find_marker_after(multi_scan_sos_offset + 10, 0xC4);
    const size_t third_sos_offset = find_marker_after(second_sos_offset + 10, 0xDA);
    const size_t third_dht_offset = find_marker_after(second_sos_offset + 10, 0xC4);
    if (third_sos_offset + 10 > multi_scan.size() || second_dht_offset > second_sos_offset || third_dht_offset > third_sos_offset) {
        std::cerr << "The multi-scan image no longer has three scans, each after its own Huffman tables." << std::endl;
        return EXIT_FAILURE;
    }
    std::vector<uint8_t> first_scan_only(multi_scan.begin(), multi_scan.begin() + second_dht_offset);
    first_scan_only.insert(first_scan_only.end(), {0xFF, 0xD9});
    corrupt_multi_scan_cases.push_back({"with only its first scan and EOI", first_scan_only});
    std::vector<uint8_t> two_scans_only(multi_scan.begin(), multi_scan.begin() + third_dht_offset);
    two_scans_only.insert(two_scans_only.end(), {0xFF, 0xD9});
    corrupt_multi_scan_cases.push_back({"with only its first two scans and EOI", two_scans_only});
    corrupt_multi_scan_cases.push_back({"cut inside its second scan header",
                                        std::vector<uint8_t>(multi_scan.begin(), multi_scan.begin() + second_sos_offset + 6)});
    std::vector<uint8_t> empty_last_scan(multi_scan.begin(), multi_scan.begin() + third_sos_offset + 10);
    corrupt_multi_scan_cases.push_back({"cut after its third scan header", empty_last_scan});
    empty_last_scan.insert(empty_last_scan.end(), {0xFF, 0xD9});
    corrupt_multi_scan_cases.push_back({"with EOI right after its third scan header", empty_last_scan});
    // Table and restart-interval segments between scans get the same checks as before the first scan.
    const struct {
        const char *name;
        std::vector<uint8_t> segment;
    } malformed_later_segments[] = {
        {"a DHT segment without its code counts", {0xFF, 0xC4, 0x00, 0x03, 0x00}},
        {"a DQT segment without its table", {0xFF, 0xDB, 0x00, 0x03, 0x00}},
        {"a DRI segment of length 5", {0xFF, 0xDD, 0x00, 0x05, 0x00, 0x01, 0x00}},
    };
    for (const auto &malformed : malformed_later_segments) {
        std::vector<uint8_t> data(multi_scan.begin(), multi_scan.begin() + second_dht_offset);
        data.insert(data.end(), malformed.segment.begin(), malformed.segment.end());
        data.insert(data.end(), multi_scan.begin() + second_dht_offset, multi_scan.end());
        corrupt_multi_scan_cases.push_back({std::string("with ") + malformed.name + " before its second scan", data});
    }
    for (const CorruptMultiScanCase &corrupt_case : corrupt_multi_scan_cases) {
        rocjpeg_status = rocJpegStreamParse(corrupt_case.data.data(), corrupt_case.data.size(), rocjpeg_stream_handle_);
        if (rocjpeg_status != ROCJPEG_STATUS_BAD_JPEG) {
            std::cerr << "Multi-scan image " << corrupt_case.name << ": Expected ROCJPEG_STATUS_BAD_JPEG but got "
                      << rocJpegGetErrorName(rocjpeg_status) << " (" << static_cast<int>(rocjpeg_status) << ")" << std::endl;
            return EXIT_FAILURE;
        }
    }
    // The same image coded in one scan still parses right after the unsupported multi-scan image on the same handle.
    rocjpeg_status = rocJpegStreamParse(multi_scan.data(), multi_scan.size(), rocjpeg_stream_handle_);
    if (rocjpeg_status != ROCJPEG_STATUS_JPEG_NOT_SUPPORTED) {
        std::cerr << "Multi-scan image: Expected ROCJPEG_STATUS_JPEG_NOT_SUPPORTED but got " << rocJpegGetErrorName(rocjpeg_status)
                  << " (" << static_cast<int>(rocjpeg_status) << ")" << std::endl;
        return EXIT_FAILURE;
    }
    rocjpeg_status = rocJpegStreamParse(CrossDeviceJpeg().data(), CrossDeviceJpeg().size(), rocjpeg_stream_handle_);
    if (rocjpeg_status != ROCJPEG_STATUS_SUCCESS) {
        std::cerr << "The single-scan image after the multi-scan one: Expected ROCJPEG_STATUS_SUCCESS but got "
                  << rocJpegGetErrorName(rocjpeg_status) << " (" << static_cast<int>(rocjpeg_status) << ")" << std::endl;
        return EXIT_FAILURE;
    }

    return EXIT_SUCCESS;
}

int RocJpegApiNegativeTests::TestInvalidStreamDestroy() {
    std::cout << "info: Executing negative test cases for the rocJpegStreamDestroy API" << std::endl;
    //Scenario 1: Pass nullptr for jpeg_stream_handle
    RocJpegStatus rocjpeg_status = rocJpegStreamDestroy(nullptr);
    if (rocjpeg_status != ROCJPEG_STATUS_INVALID_PARAMETER) {
        std::cerr << "Expected ROCJPEG_STATUS_INVALID_PARAMETER but got " << rocJpegGetErrorName(rocjpeg_status) << std::endl;
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}

int RocJpegApiNegativeTests::DestroyHandle() {
    RocJpegStatus rocjpeg_status = rocJpegDestroy(rocjpeg_handle_);
    // Cleared whatever the status was: a failed destroy is reported below, but
    // the handle must not be left behind for the destructor either way.
    rocjpeg_handle_ = nullptr;
    if (rocjpeg_status != ROCJPEG_STATUS_SUCCESS) {
        std::cerr << "Expected ROCJPEG_STATUS_SUCCESS but got " << rocJpegGetErrorName(rocjpeg_status) << std::endl;
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}

int RocJpegApiNegativeTests::TestInvalidCreate() {
    std::cout << "info: Executing negative test cases for the rocJpegCreate API" << std::endl;
    // Scenario 1: Pass nullptr for decoder_handle and decoder_create_info
    RocJpegStatus rocjpeg_status = rocJpegCreate(ROCJPEG_BACKEND_HARDWARE, 0, nullptr);
    if (rocjpeg_status != ROCJPEG_STATUS_INVALID_PARAMETER) {
        std::cerr << "Expected ROCJPEG_STATUS_INVALID_PARAMETER but got " << rocJpegGetErrorName(rocjpeg_status) << std::endl;
        return EXIT_FAILURE;
    }

    // Scenario 2: Pass valid pointer for handle but invalid negative device_id
    int device_id = -1; // Invalid device ID
    rocjpeg_status = rocJpegCreate(ROCJPEG_BACKEND_HARDWARE, device_id, &rocjpeg_handle_);
    if (rocjpeg_status != ROCJPEG_STATUS_EXECUTION_FAILED) {
        std::cerr << "Expected ROCJPEG_STATUS_EXECUTION_FAILED but got " << rocJpegGetErrorName(rocjpeg_status) << std::endl;
        return EXIT_FAILURE;
    }
    if (DestroyHandle()) {
        return EXIT_FAILURE;
    }

    // Scenario 3: Pass valid pointer for handle but invalid device_id
    device_id = 255; // Invalid device ID
    rocjpeg_status = rocJpegCreate(ROCJPEG_BACKEND_HARDWARE, device_id, &rocjpeg_handle_);
    if (rocjpeg_status != ROCJPEG_STATUS_INVALID_PARAMETER) {
        std::cerr << "Expected ROCJPEG_STATUS_INVALID_PARAMETER but got " << rocJpegGetErrorName(rocjpeg_status) << std::endl;
        return EXIT_FAILURE;
    }
    if (DestroyHandle()) {
        return EXIT_FAILURE;
    }

    // Scenario 4: Pass valid pointer for handle but unsupported backend
    device_id = 0;
    rocjpeg_status = rocJpegCreate(ROCJPEG_BACKEND_HYBRID, device_id, &rocjpeg_handle_);
    if (rocjpeg_status != ROCJPEG_STATUS_NOT_IMPLEMENTED) {
        std::cerr << "Expected ROCJPEG_STATUS_NOT_IMPLEMENTED but got " << rocJpegGetErrorName(rocjpeg_status) << std::endl;
        return EXIT_FAILURE;
    }
    if (DestroyHandle()) {
        return EXIT_FAILURE;
    }

    // Scenario 5: Use an unsupported backend
    RocJpegBackend backend = static_cast<RocJpegBackend>(-1);
    rocjpeg_status = rocJpegCreate(backend, device_id, &rocjpeg_handle_);
    if (rocjpeg_status != ROCJPEG_STATUS_INVALID_PARAMETER) {
        std::cerr << "Expected ROCJPEG_STATUS_INVALID_PARAMETER but got " << rocJpegGetErrorName(rocjpeg_status) << std::endl;
        return EXIT_FAILURE;
    }
    if (DestroyHandle()) {
        return EXIT_FAILURE;
    }

    // Create a valid rocJPEG handle - This step ensures a valid rocjpeg_handle_ is available for subsequent negative testing of other rocJPEG APIs.
    rocjpeg_status = rocJpegCreate(ROCJPEG_BACKEND_HARDWARE, device_id, &rocjpeg_handle_);
    if (rocjpeg_status != ROCJPEG_STATUS_SUCCESS) {
        std::cerr << "Expected ROCJPEG_STATUS_SUCCESS but got " << rocJpegGetErrorName(rocjpeg_status) << std::endl;
        return EXIT_FAILURE;
    }

    return EXIT_SUCCESS;
}

int RocJpegApiNegativeTests::TestInvalidDestroy() {
    std::cout << "info: Executing negative test cases for the rocJpegDestroy API" << std::endl;
    //Scenario 1: Pass nullptr for decoder_handle
    RocJpegStatus rocjpeg_status = rocJpegDestroy(nullptr);
    if (rocjpeg_status != ROCJPEG_STATUS_INVALID_PARAMETER) {
        std::cerr << "Expected ROCJPEG_STATUS_INVALID_PARAMETER but got " << rocJpegGetErrorName(rocjpeg_status) << std::endl;
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}

int RocJpegApiNegativeTests::TestInvalidGetImageInfo() {
    std::cout << "info: Executing negative test cases for the rocJpegGetImageInfo API" << std::endl;
    // Scenario 1: Pass nullptr for all parameters
    RocJpegStatus rocjpeg_status = rocJpegGetImageInfo(rocjpeg_handle_, nullptr, nullptr, nullptr, nullptr, nullptr);
    if (rocjpeg_status != ROCJPEG_STATUS_INVALID_PARAMETER) {
        std::cerr << "Expected ROCJPEG_STATUS_INVALID_PARAMETER but got " << rocJpegGetErrorName(rocjpeg_status) << std::endl;
        return EXIT_FAILURE;
    }

    // Scenario 2: Parse the 16x16 color seed with the sampling factors of its frame header replaced by both layouts
    // of 4:4:0 and of 4:2:2. Y 2x2 with Cb and Cr 2x1 gives the chroma full width and half height, so it is 4:4:0
    // like Y 1x2 with Cb and Cr 1x1, not 4:2:2. The scan still codes the seed's 4:2:0 MCU, so these streams are
    // only parsed, never decoded.
    const std::vector<uint8_t> &seed = ColorSeedJpeg();
    const size_t sof_offset = FindMarker(seed, 0xC0);
    if (sof_offset + 18 > seed.size()) {
        std::cerr << "The color seed no longer carries a parsable SOF segment." << std::endl;
        return EXIT_FAILURE;
    }
    const struct {
        const char *name;
        std::array<uint8_t, 3> sampling_factors;
        RocJpegChromaSubsampling subsampling;
    } sampling_cases[] = {
        {"Y 2x2, Cb and Cr 2x1", {0x22, 0x21, 0x21}, ROCJPEG_CSS_440},
        {"Y 1x2, Cb and Cr 1x1", {0x12, 0x11, 0x11}, ROCJPEG_CSS_440},
        {"Y 2x2, Cb and Cr 1x2", {0x22, 0x12, 0x12}, ROCJPEG_CSS_422},
        {"Y 2x1, Cb and Cr 1x1", {0x21, 0x11, 0x11}, ROCJPEG_CSS_422},
    };
    for (const auto &sampling_case : sampling_cases) {
        std::vector<uint8_t> jpeg = seed;
        // The component descriptors follow the 8-byte segment header as (identifier, sampling factors, quantisation
        // table) triplets.
        jpeg[sof_offset + 11] = sampling_case.sampling_factors[0];
        jpeg[sof_offset + 14] = sampling_case.sampling_factors[1];
        jpeg[sof_offset + 17] = sampling_case.sampling_factors[2];
        rocjpeg_status = rocJpegStreamParse(jpeg.data(), jpeg.size(), rocjpeg_stream_handle_);
        if (rocjpeg_status != ROCJPEG_STATUS_SUCCESS) {
            std::cerr << "rocJpegStreamParse with " << sampling_case.name << ": Expected ROCJPEG_STATUS_SUCCESS but got "
                      << rocJpegGetErrorName(rocjpeg_status) << std::endl;
            return EXIT_FAILURE;
        }
        uint8_t num_components = 0;
        RocJpegChromaSubsampling subsampling = ROCJPEG_CSS_UNKNOWN;
        uint32_t widths[ROCJPEG_MAX_COMPONENT] = {};
        uint32_t heights[ROCJPEG_MAX_COMPONENT] = {};
        rocjpeg_status = rocJpegGetImageInfo(rocjpeg_handle_, rocjpeg_stream_handle_, &num_components, &subsampling, widths, heights);
        if (rocjpeg_status != ROCJPEG_STATUS_SUCCESS) {
            std::cerr << "rocJpegGetImageInfo with " << sampling_case.name << ": Expected ROCJPEG_STATUS_SUCCESS but got "
                      << rocJpegGetErrorName(rocjpeg_status) << std::endl;
            return EXIT_FAILURE;
        }
        // 4:4:0 halves the chroma height of the 16x16 image, and 4:2:2 its chroma width.
        const bool is_440 = sampling_case.subsampling == ROCJPEG_CSS_440;
        const uint32_t chroma_width = is_440 ? 16 : 8;
        const uint32_t chroma_height = is_440 ? 8 : 16;
        if (subsampling != sampling_case.subsampling || num_components != 3 || widths[0] != 16 || heights[0] != 16 ||
            widths[1] != chroma_width || heights[1] != chroma_height || widths[2] != chroma_width || heights[2] != chroma_height) {
            std::cerr << "rocJpegGetImageInfo with " << sampling_case.name << ": Expected subsampling " << static_cast<int>(sampling_case.subsampling)
                      << " with 3 components, 16x16 luma, and " << chroma_width << "x" << chroma_height << " chroma but got subsampling "
                      << static_cast<int>(subsampling) << " with " << static_cast<int>(num_components) << " components, " << widths[0] << "x" << heights[0]
                      << " luma, and " << widths[1] << "x" << heights[1] << " and " << widths[2] << "x" << heights[2] << " chroma" << std::endl;
            return EXIT_FAILURE;
        }
    }

    return EXIT_SUCCESS;
}

int RocJpegApiNegativeTests::TestInvalidDecode() {
    std::cout << "info: Executing negative test cases for the rocJpegDecode API" << std::endl;
   // Scenario 1: Pass nullptr for all parameters
   RocJpegStatus rocjpeg_status = rocJpegDecode(nullptr, nullptr, nullptr, nullptr);
   if (rocjpeg_status != ROCJPEG_STATUS_INVALID_PARAMETER) {
       std::cerr << "Expected ROCJPEG_STATUS_INVALID_PARAMETER but got " << rocJpegGetErrorName(rocjpeg_status) << std::endl;
       return EXIT_FAILURE;
   }

   // Scenario 2: Pass valid handle but nullptr for other parameters
   rocjpeg_status = rocJpegDecode(rocjpeg_handle_, nullptr, nullptr, nullptr);
   if (rocjpeg_status != ROCJPEG_STATUS_INVALID_PARAMETER) {
       std::cerr << "Expected ROCJPEG_STATUS_INVALID_PARAMETER but got " << rocJpegGetErrorName(rocjpeg_status) << std::endl;
       return EXIT_FAILURE;
   }

   // Scenario 3: Pass valid handle and stream but nullptr for decode_params and destination
   rocjpeg_status = rocJpegDecode(rocjpeg_handle_, rocjpeg_stream_handle_, nullptr, nullptr);
   if (rocjpeg_status != ROCJPEG_STATUS_INVALID_PARAMETER) {
       std::cerr << "Expected ROCJPEG_STATUS_INVALID_PARAMETER but got " << rocJpegGetErrorName(rocjpeg_status) << std::endl;
       return EXIT_FAILURE;
   }

   // Scenario 4: Pass valid handle, stream, and decode_params but nullptr for destination
   RocJpegDecodeParams decode_params = {}; // Assume this is initialized with valid data
   rocjpeg_status = rocJpegDecode(rocjpeg_handle_, rocjpeg_stream_handle_, &decode_params, nullptr);
   if (rocjpeg_status != ROCJPEG_STATUS_INVALID_PARAMETER) {
       std::cerr << "Expected ROCJPEG_STATUS_INVALID_PARAMETER but got " << rocJpegGetErrorName(rocjpeg_status) << std::endl;
       return EXIT_FAILURE;
   }

   // Scenario 5: Pass a crop rectangle that does not lie within the image, to rocJpegDecode and rocJpegDecodeAsync
   const std::vector<uint8_t> &seed = ColorSeedJpeg();
   rocjpeg_status = rocJpegStreamParse(seed.data(), seed.size(), rocjpeg_stream_handle_);
   if (rocjpeg_status != ROCJPEG_STATUS_SUCCESS) {
       std::cerr << "Expected ROCJPEG_STATUS_SUCCESS when parsing the 16x16 seed JPEG but got " << rocJpegGetErrorName(rocjpeg_status) << std::endl;
       return EXIT_FAILURE;
   }
   RocJpegImage destination = {};
   for (const auto &crop_case : InvalidCropCases()) {
       decode_params = CropDecodeParams(crop_case);
       rocjpeg_status = rocJpegDecode(rocjpeg_handle_, rocjpeg_stream_handle_, &decode_params, &destination);
       if (rocjpeg_status != ROCJPEG_STATUS_INVALID_PARAMETER) {
           std::cerr << "rocJpegDecode with crop rectangle (" << crop_case.name << "): Expected ROCJPEG_STATUS_INVALID_PARAMETER but got "
                     << rocJpegGetErrorName(rocjpeg_status) << std::endl;
           return EXIT_FAILURE;
       }
       rocjpeg_status = rocJpegDecodeAsync(rocjpeg_handle_, rocjpeg_stream_handle_, &decode_params, &destination);
       if (rocjpeg_status != ROCJPEG_STATUS_INVALID_PARAMETER) {
           std::cerr << "rocJpegDecodeAsync with crop rectangle (" << crop_case.name << "): Expected ROCJPEG_STATUS_INVALID_PARAMETER but got "
                     << rocJpegGetErrorName(rocjpeg_status) << std::endl;
           return EXIT_FAILURE;
       }
       // A rejected submit must not leave a decode pending for the destination.
       rocjpeg_status = rocJpegDecodeSync(rocjpeg_handle_, &destination);
       if (rocjpeg_status != ROCJPEG_STATUS_INVALID_PARAMETER) {
           std::cerr << "rocJpegDecodeSync after a rejected crop rectangle (" << crop_case.name << "): Expected ROCJPEG_STATUS_INVALID_PARAMETER but got "
                     << rocJpegGetErrorName(rocjpeg_status) << std::endl;
           return EXIT_FAILURE;
       }
   }

   // Scenario 6: Pass an output format that is not a RocJpegOutputFormat value below ROCJPEG_OUTPUT_FORMAT_MAX, to
   // rocJpegDecode and rocJpegDecodeAsync. The image is large enough to decode, so the call must be rejected for its
   // output format before it is submitted, instead of decoding and returning success without writing the output.
   std::vector<uint8_t> flat_jpeg;
   uint16_t width = 0;
   uint16_t height = 0;
   if (ParseMinimumSizeFlatJpeg(rocjpeg_handle_, rocjpeg_stream_handle_, flat_jpeg, width, height) != EXIT_SUCCESS) {
       return EXIT_FAILURE;
   }
   for (int32_t output_format : InvalidOutputFormats()) {
       decode_params = OutputFormatDecodeParams(output_format);
       rocjpeg_status = rocJpegDecode(rocjpeg_handle_, rocjpeg_stream_handle_, &decode_params, &destination);
       if (rocjpeg_status != ROCJPEG_STATUS_INVALID_PARAMETER) {
           std::cerr << "rocJpegDecode with output format " << output_format << ": Expected ROCJPEG_STATUS_INVALID_PARAMETER but got "
                     << rocJpegGetErrorName(rocjpeg_status) << std::endl;
           return EXIT_FAILURE;
       }
       rocjpeg_status = rocJpegDecodeAsync(rocjpeg_handle_, rocjpeg_stream_handle_, &decode_params, &destination);
       if (rocjpeg_status != ROCJPEG_STATUS_INVALID_PARAMETER) {
           std::cerr << "rocJpegDecodeAsync with output format " << output_format << ": Expected ROCJPEG_STATUS_INVALID_PARAMETER but got "
                     << rocJpegGetErrorName(rocjpeg_status) << std::endl;
           return EXIT_FAILURE;
       }
       // A rejected submit must not leave a decode pending for the destination.
       rocjpeg_status = rocJpegDecodeSync(rocjpeg_handle_, &destination);
       if (rocjpeg_status != ROCJPEG_STATUS_INVALID_PARAMETER) {
           std::cerr << "rocJpegDecodeSync after a rejected output format " << output_format << ": Expected ROCJPEG_STATUS_INVALID_PARAMETER but got "
                     << rocJpegGetErrorName(rocjpeg_status) << std::endl;
           return EXIT_FAILURE;
       }
   }

   return EXIT_SUCCESS;
}

int RocJpegApiNegativeTests::TestInvalidDecodeBatched() {
    std::cout << "info: Executing negative test cases for the rocJpegDecodeBatched API" << std::endl;
    // Scenario 1: Pass a batch whose second image has a crop rectangle that does not lie within the image, to
    // rocJpegDecodeBatched and rocJpegDecodeBatchedAsync. The first image requests no cropping, and the whole batch
    // must be rejected before it is submitted.
    const std::vector<uint8_t> &seed = ColorSeedJpeg();
    RocJpegStatus rocjpeg_status = rocJpegStreamParse(seed.data(), seed.size(), rocjpeg_stream_handle_);
    if (rocjpeg_status != ROCJPEG_STATUS_SUCCESS) {
        std::cerr << "Expected ROCJPEG_STATUS_SUCCESS when parsing the 16x16 seed JPEG but got " << rocJpegGetErrorName(rocjpeg_status) << std::endl;
        return EXIT_FAILURE;
    }
    RocJpegStreamHandle stream_handles[2] = {rocjpeg_stream_handle_, rocjpeg_stream_handle_};
    RocJpegImage destinations[2] = {};
    RocJpegDecodeParams decode_params[2] = {};
    for (const auto &crop_case : InvalidCropCases()) {
        decode_params[1] = CropDecodeParams(crop_case);
        rocjpeg_status = rocJpegDecodeBatched(rocjpeg_handle_, stream_handles, 2, decode_params, destinations);
        if (rocjpeg_status != ROCJPEG_STATUS_INVALID_PARAMETER) {
            std::cerr << "rocJpegDecodeBatched with crop rectangle (" << crop_case.name << "): Expected ROCJPEG_STATUS_INVALID_PARAMETER but got "
                      << rocJpegGetErrorName(rocjpeg_status) << std::endl;
            return EXIT_FAILURE;
        }
        rocjpeg_status = rocJpegDecodeBatchedAsync(rocjpeg_handle_, stream_handles, 2, decode_params, destinations);
        if (rocjpeg_status != ROCJPEG_STATUS_INVALID_PARAMETER) {
            std::cerr << "rocJpegDecodeBatchedAsync with crop rectangle (" << crop_case.name << "): Expected ROCJPEG_STATUS_INVALID_PARAMETER but got "
                      << rocJpegGetErrorName(rocjpeg_status) << std::endl;
            return EXIT_FAILURE;
        }
        // A rejected submit must not leave decodes pending for any destination in the batch. Check each destination
        // on its own first: rocJpegDecodeBatchedSync stops at the first destination with nothing pending, so on its
        // own it would also pass if only some destinations of the batch were left pending.
        for (int k = 0; k < 2; k++) {
            rocjpeg_status = rocJpegDecodeSync(rocjpeg_handle_, &destinations[k]);
            if (rocjpeg_status != ROCJPEG_STATUS_INVALID_PARAMETER) {
                std::cerr << "rocJpegDecodeSync for destination " << k << " after a rejected crop rectangle (" << crop_case.name
                          << "): Expected ROCJPEG_STATUS_INVALID_PARAMETER but got " << rocJpegGetErrorName(rocjpeg_status) << std::endl;
                return EXIT_FAILURE;
            }
        }
        rocjpeg_status = rocJpegDecodeBatchedSync(rocjpeg_handle_, destinations, 2);
        if (rocjpeg_status != ROCJPEG_STATUS_INVALID_PARAMETER) {
            std::cerr << "rocJpegDecodeBatchedSync after a rejected crop rectangle (" << crop_case.name << "): Expected ROCJPEG_STATUS_INVALID_PARAMETER but got "
                      << rocJpegGetErrorName(rocjpeg_status) << std::endl;
            return EXIT_FAILURE;
        }
    }

    // Scenario 2: Pass a batch whose second, and then whose first, stream handle is null to rocJpegDecodeBatched and
    // rocJpegDecodeBatchedAsync. The whole batch must be rejected before it is submitted. The crop rectangle Scenario 1
    // left in decode_params[1] is cleared first, so the null stream handle is the only invalid input.
    decode_params[1] = {};
    for (int null_index : {1, 0}) {
        RocJpegStreamHandle stream_handles_with_null[2] = {rocjpeg_stream_handle_, rocjpeg_stream_handle_};
        stream_handles_with_null[null_index] = nullptr;
        rocjpeg_status = rocJpegDecodeBatched(rocjpeg_handle_, stream_handles_with_null, 2, decode_params, destinations);
        if (rocjpeg_status != ROCJPEG_STATUS_INVALID_PARAMETER) {
            std::cerr << "rocJpegDecodeBatched with a null stream handle at index " << null_index << ": Expected ROCJPEG_STATUS_INVALID_PARAMETER but got "
                      << rocJpegGetErrorName(rocjpeg_status) << std::endl;
            return EXIT_FAILURE;
        }
        rocjpeg_status = rocJpegDecodeBatchedAsync(rocjpeg_handle_, stream_handles_with_null, 2, decode_params, destinations);
        if (rocjpeg_status != ROCJPEG_STATUS_INVALID_PARAMETER) {
            std::cerr << "rocJpegDecodeBatchedAsync with a null stream handle at index " << null_index << ": Expected ROCJPEG_STATUS_INVALID_PARAMETER but got "
                      << rocJpegGetErrorName(rocjpeg_status) << std::endl;
            return EXIT_FAILURE;
        }
        // A rejected submit must not leave a decode pending for any destination in the batch.
        for (int k = 0; k < 2; k++) {
            rocjpeg_status = rocJpegDecodeSync(rocjpeg_handle_, &destinations[k]);
            if (rocjpeg_status != ROCJPEG_STATUS_INVALID_PARAMETER) {
                std::cerr << "rocJpegDecodeSync for destination " << k << " after a rejected null stream handle at index " << null_index
                          << ": Expected ROCJPEG_STATUS_INVALID_PARAMETER but got " << rocJpegGetErrorName(rocjpeg_status) << std::endl;
                return EXIT_FAILURE;
            }
        }
    }

    // Scenario 3: Pass a batch size of 0 or -1 with a valid handle and destinations to rocJpegDecodeBatchedSync
    for (int batch_size : {0, -1}) {
        rocjpeg_status = rocJpegDecodeBatchedSync(rocjpeg_handle_, destinations, batch_size);
        if (rocjpeg_status != ROCJPEG_STATUS_INVALID_PARAMETER) {
            std::cerr << "rocJpegDecodeBatchedSync with batch_size " << batch_size << ": Expected ROCJPEG_STATUS_INVALID_PARAMETER but got "
                      << rocJpegGetErrorName(rocjpeg_status) << std::endl;
            return EXIT_FAILURE;
        }
    }

    // Scenario 4: Submit two images with rocJpegDecodeBatchedAsync, then pass rocJpegDecodeBatchedSync a third
    // destination that has nothing pending. The call must fail without taking the two pending decodes, so syncing
    // the original two afterwards must still succeed.
    std::vector<uint8_t> flat_jpeg;
    uint16_t width = 0;
    uint16_t height = 0;
    if (ParseMinimumSizeFlatJpeg(rocjpeg_handle_, rocjpeg_stream_handle_, flat_jpeg, width, height) != EXIT_SUCCESS) {
        return EXIT_FAILURE;
    }
    constexpr int kNumSubmitted = 2;
    RocJpegImage sync_destinations[kNumSubmitted + 1] = {};
    RocJpegDecodeParams rgb_decode_params[kNumSubmitted] = {};
    int result = EXIT_SUCCESS;
    for (int k = 0; k < kNumSubmitted; k++) {
        rgb_decode_params[k].output_format = ROCJPEG_OUTPUT_RGB;
        sync_destinations[k].pitch[0] = width * 3u;
        if (hipMalloc(reinterpret_cast<void **>(&sync_destinations[k].channel[0]), width * 3u * height) != hipSuccess) {
            std::cerr << "hipMalloc failed for the output of destination " << k << std::endl;
            result = EXIT_FAILURE;
        }
    }
    if (result == EXIT_SUCCESS) {
        rocjpeg_status = rocJpegDecodeBatchedAsync(rocjpeg_handle_, stream_handles, kNumSubmitted, rgb_decode_params, sync_destinations);
        if (rocjpeg_status != ROCJPEG_STATUS_SUCCESS) {
            std::cerr << "rocJpegDecodeBatchedAsync of the " << width << "x" << height << " flat JPEG: Expected ROCJPEG_STATUS_SUCCESS but got "
                      << rocJpegGetErrorName(rocjpeg_status) << std::endl;
            result = EXIT_FAILURE;
        }
    }
    if (result == EXIT_SUCCESS) {
        rocjpeg_status = rocJpegDecodeBatchedSync(rocjpeg_handle_, sync_destinations, kNumSubmitted + 1);
        if (rocjpeg_status != ROCJPEG_STATUS_INVALID_PARAMETER) {
            std::cerr << "rocJpegDecodeBatchedSync with a destination that has nothing pending: Expected ROCJPEG_STATUS_INVALID_PARAMETER but got "
                      << rocJpegGetErrorName(rocjpeg_status) << std::endl;
            result = EXIT_FAILURE;
        }
        // Sync the submitted batch even after a failure above, so its decodes do not stay pending.
        rocjpeg_status = rocJpegDecodeBatchedSync(rocjpeg_handle_, sync_destinations, kNumSubmitted);
        if (rocjpeg_status != ROCJPEG_STATUS_SUCCESS) {
            std::cerr << "rocJpegDecodeBatchedSync of the submitted batch after a rejected sync: Expected ROCJPEG_STATUS_SUCCESS but got "
                      << rocJpegGetErrorName(rocjpeg_status) << std::endl;
            result = EXIT_FAILURE;
        }
    }
    for (int k = 0; k < kNumSubmitted; k++) {
        if (sync_destinations[k].channel[0] != nullptr) {
            (void)hipFree(sync_destinations[k].channel[0]);
        }
    }
    if (result != EXIT_SUCCESS) {
        return result;
    }

    // Scenario 4: Pass a batch whose first image requests native output and whose second image has an output format
    // that is not a RocJpegOutputFormat value below ROCJPEG_OUTPUT_FORMAT_MAX, to rocJpegDecodeBatched and
    // rocJpegDecodeBatchedAsync. The whole batch must be rejected before it is submitted, so the output of the first
    // image must not be written and no decode may be left pending. A valid batch must still decode afterwards.
    // Native output is copied image by image, so a decoder that rejected the second image only after decoding the
    // batch would still write the first output whatever the number of JPEG cores, whereas an RGB conversion can be
    // queued for several images and dropped with them. The destinations have a single channel, sized for the RGB
    // output of the valid batch, so native output writes only the luma plane of the 4:2:0 image.
    constexpr uint8_t kFill = 0xA5;
    const size_t rgb_size = static_cast<size_t>(width) * 3u * height;
    std::unique_ptr<void, HipBufferDeleter> rgb_buffers[2];
    RocJpegImage rgb_destinations[2] = {};
    for (int k = 0; k < 2; k++) {
        void *buffer = nullptr;
        if (hipMalloc(&buffer, rgb_size) != hipSuccess) {
            std::cerr << "hipMalloc failed for the output of destination " << k << std::endl;
            return EXIT_FAILURE;
        }
        rgb_buffers[k].reset(buffer);
        rgb_destinations[k].channel[0] = static_cast<uint8_t *>(buffer);
        rgb_destinations[k].pitch[0] = width * 3u;
    }
    if (hipMemset(rgb_destinations[0].channel[0], kFill, rgb_size) != hipSuccess) {
        std::cerr << "hipMemset failed for the output of destination 0" << std::endl;
        return EXIT_FAILURE;
    }
    // Returns the number of bytes of the first output that differ from the fill, or -1 if it cannot be read back.
    auto num_bytes_written = [&]() -> int64_t {
        std::vector<uint8_t> output(rgb_size);
        if (hipMemcpy(output.data(), rgb_destinations[0].channel[0], rgb_size, hipMemcpyDeviceToHost) != hipSuccess) {
            std::cerr << "Failed to copy the output of destination 0 to the host" << std::endl;
            return -1;
        }
        return std::count_if(output.begin(), output.end(), [](uint8_t value) { return value != kFill; });
    };
    RocJpegDecodeParams mixed_decode_params[2] = {};
    mixed_decode_params[0].output_format = ROCJPEG_OUTPUT_NATIVE;
    for (int32_t output_format : InvalidOutputFormats()) {
        mixed_decode_params[1] = OutputFormatDecodeParams(output_format);
        rocjpeg_status = rocJpegDecodeBatched(rocjpeg_handle_, stream_handles, 2, mixed_decode_params, rgb_destinations);
        if (rocjpeg_status != ROCJPEG_STATUS_INVALID_PARAMETER) {
            std::cerr << "rocJpegDecodeBatched with output format " << output_format << " for the second image: Expected "
                      << "ROCJPEG_STATUS_INVALID_PARAMETER but got " << rocJpegGetErrorName(rocjpeg_status) << std::endl;
            return EXIT_FAILURE;
        }
        if (num_bytes_written() != 0) {
            std::cerr << "rocJpegDecodeBatched with output format " << output_format << " for the second image: Expected the "
                      << "output of the first image to be left unwritten" << std::endl;
            return EXIT_FAILURE;
        }
        rocjpeg_status = rocJpegDecodeBatchedAsync(rocjpeg_handle_, stream_handles, 2, mixed_decode_params, rgb_destinations);
        if (rocjpeg_status != ROCJPEG_STATUS_INVALID_PARAMETER) {
            std::cerr << "rocJpegDecodeBatchedAsync with output format " << output_format << " for the second image: Expected "
                      << "ROCJPEG_STATUS_INVALID_PARAMETER but got " << rocJpegGetErrorName(rocjpeg_status) << std::endl;
            return EXIT_FAILURE;
        }
        // A rejected submit must not leave decodes pending for any destination in the batch.
        for (int k = 0; k < 2; k++) {
            rocjpeg_status = rocJpegDecodeSync(rocjpeg_handle_, &rgb_destinations[k]);
            if (rocjpeg_status != ROCJPEG_STATUS_INVALID_PARAMETER) {
                std::cerr << "rocJpegDecodeSync for destination " << k << " after a rejected output format " << output_format
                          << ": Expected ROCJPEG_STATUS_INVALID_PARAMETER but got " << rocJpegGetErrorName(rocjpeg_status) << std::endl;
                return EXIT_FAILURE;
            }
        }
    }
    rocjpeg_status = rocJpegDecodeBatched(rocjpeg_handle_, stream_handles, 2, rgb_decode_params, rgb_destinations);
    if (rocjpeg_status != ROCJPEG_STATUS_SUCCESS) {
        std::cerr << "rocJpegDecodeBatched of a valid batch after the rejected output formats: Expected ROCJPEG_STATUS_SUCCESS but got "
                  << rocJpegGetErrorName(rocjpeg_status) << std::endl;
        return EXIT_FAILURE;
    }
    if (num_bytes_written() <= 0) {
        std::cerr << "rocJpegDecodeBatched of a valid batch after the rejected output formats: Expected the output of the first "
                  << "image to be written" << std::endl;
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}

int RocJpegApiNegativeTests::TestUnsupportedSamplingDecode() {
    std::cout << "info: Executing negative test cases for decoding a 4:4:0 JPEG with 2x2 luma sampling" << std::endl;
    // Scenario 1: Decode a valid 4:4:0 JPEG whose luma is sampled 2x2 and whose chroma is sampled 2x1 with every
    // decode function. rocJpegGetImageInfo reports it as 4:4:0, but this sampling layout is not supported, so each
    // decode function has to return ROCJPEG_STATUS_JPEG_NOT_SUPPORTED instead of returning success with an image that
    // was never decoded. The batches put a 4:2:0 image ahead of it, which a decoder with a single JPEG core has
    // already submitted when the 4:4:0 image is rejected. A 4:2:0 decode on the same handle afterwards has to succeed.
    RocJpegDecodeCaps decode_caps = {};
    RocJpegStatus rocjpeg_status = rocJpegGetDecoderCaps(rocjpeg_handle_, &decode_caps);
    if (rocjpeg_status != ROCJPEG_STATUS_SUCCESS) {
        std::cerr << "rocJpegGetDecoderCaps: Expected ROCJPEG_STATUS_SUCCESS but got " << rocJpegGetErrorName(rocjpeg_status) << std::endl;
        return EXIT_FAILURE;
    }
    // Round the minimum size the decoder accepts up to whole 16x16 MCUs, so that the 4:4:0 image is rejected for its
    // sampling layout rather than for its size.
    const uint16_t width = static_cast<uint16_t>((std::max(decode_caps.min_width, 16u) + 15u) & ~15u);
    const uint16_t height = static_cast<uint16_t>((std::max(decode_caps.min_height, 16u) + 15u) & ~15u);
    const std::vector<uint8_t> jpeg_420 = FlatColorJpeg(width, height);
    const std::vector<uint8_t> jpeg_440 = FlatColorJpeg(width, height, {0x22, 0x21, 0x21});
    if (jpeg_420.empty() || jpeg_440.empty()) {
        std::cerr << "The color seed no longer carries parsable SOF and SOS segments." << std::endl;
        return EXIT_FAILURE;
    }
    rocjpeg_status = rocJpegStreamParse(jpeg_420.data(), jpeg_420.size(), rocjpeg_stream_handle_);
    if (rocjpeg_status != ROCJPEG_STATUS_SUCCESS) {
        std::cerr << "Expected ROCJPEG_STATUS_SUCCESS when parsing the " << width << "x" << height << " 4:2:0 JPEG but got "
                  << rocJpegGetErrorName(rocjpeg_status) << std::endl;
        return EXIT_FAILURE;
    }
    RocJpegStreamHandle stream_handle_440 = nullptr;
    rocjpeg_status = rocJpegStreamCreate(&stream_handle_440);
    if (rocjpeg_status != ROCJPEG_STATUS_SUCCESS) {
        std::cerr << "rocJpegStreamCreate: Expected ROCJPEG_STATUS_SUCCESS but got " << rocJpegGetErrorName(rocjpeg_status) << std::endl;
        return EXIT_FAILURE;
    }
    std::unique_ptr<void, decltype(&rocJpegStreamDestroy)> stream_owner(stream_handle_440, rocJpegStreamDestroy);
    rocjpeg_status = rocJpegStreamParse(jpeg_440.data(), jpeg_440.size(), stream_handle_440);
    if (rocjpeg_status != ROCJPEG_STATUS_SUCCESS) {
        std::cerr << "Expected ROCJPEG_STATUS_SUCCESS when parsing the " << width << "x" << height << " 4:4:0 JPEG but got "
                  << rocJpegGetErrorName(rocjpeg_status) << std::endl;
        return EXIT_FAILURE;
    }

    // Every destination holds a whole RGB image, so a decode that is wrongly accepted writes only to memory it owns.
    // Index 0 is the 4:2:0 image and index 1 the 4:4:0 image.
    RocJpegStreamHandle stream_handles[2] = {rocjpeg_stream_handle_, stream_handle_440};
    RocJpegDecodeParams decode_params[2] = {};
    RocJpegImage destinations[2] = {};
    std::unique_ptr<void, HipBufferDeleter> buffers[2];
    for (int k = 0; k < 2; k++) {
        decode_params[k].output_format = ROCJPEG_OUTPUT_RGB;
        void *buffer = nullptr;
        if (hipMalloc(&buffer, width * 3u * height) != hipSuccess) {
            std::cerr << "hipMalloc failed for the output of destination " << k << std::endl;
            return EXIT_FAILURE;
        }
        buffers[k].reset(buffer);
        destinations[k].channel[0] = static_cast<uint8_t *>(buffer);
        destinations[k].pitch[0] = width * 3u;
    }

    rocjpeg_status = rocJpegDecode(rocjpeg_handle_, stream_handle_440, &decode_params[1], &destinations[1]);
    if (rocjpeg_status != ROCJPEG_STATUS_JPEG_NOT_SUPPORTED) {
        std::cerr << "rocJpegDecode of the 4:4:0 JPEG with 2x2 luma: Expected ROCJPEG_STATUS_JPEG_NOT_SUPPORTED but got "
                  << rocJpegGetErrorName(rocjpeg_status) << std::endl;
        return EXIT_FAILURE;
    }
    rocjpeg_status = rocJpegDecodeAsync(rocjpeg_handle_, stream_handle_440, &decode_params[1], &destinations[1]);
    if (rocjpeg_status != ROCJPEG_STATUS_JPEG_NOT_SUPPORTED) {
        std::cerr << "rocJpegDecodeAsync of the 4:4:0 JPEG with 2x2 luma: Expected ROCJPEG_STATUS_JPEG_NOT_SUPPORTED but got "
                  << rocJpegGetErrorName(rocjpeg_status) << std::endl;
        return EXIT_FAILURE;
    }
    // A rejected submit must not leave a decode pending for the destination.
    rocjpeg_status = rocJpegDecodeSync(rocjpeg_handle_, &destinations[1]);
    if (rocjpeg_status != ROCJPEG_STATUS_INVALID_PARAMETER) {
        std::cerr << "rocJpegDecodeSync after a rejected 4:4:0 JPEG with 2x2 luma: Expected ROCJPEG_STATUS_INVALID_PARAMETER but got "
                  << rocJpegGetErrorName(rocjpeg_status) << std::endl;
        return EXIT_FAILURE;
    }
    rocjpeg_status = rocJpegDecodeBatched(rocjpeg_handle_, stream_handles, 2, decode_params, destinations);
    if (rocjpeg_status != ROCJPEG_STATUS_JPEG_NOT_SUPPORTED) {
        std::cerr << "rocJpegDecodeBatched of a 4:2:0 JPEG and a 4:4:0 JPEG with 2x2 luma: Expected ROCJPEG_STATUS_JPEG_NOT_SUPPORTED but got "
                  << rocJpegGetErrorName(rocjpeg_status) << std::endl;
        return EXIT_FAILURE;
    }
    rocjpeg_status = rocJpegDecodeBatchedAsync(rocjpeg_handle_, stream_handles, 2, decode_params, destinations);
    if (rocjpeg_status != ROCJPEG_STATUS_JPEG_NOT_SUPPORTED) {
        std::cerr << "rocJpegDecodeBatchedAsync of a 4:2:0 JPEG and a 4:4:0 JPEG with 2x2 luma: Expected ROCJPEG_STATUS_JPEG_NOT_SUPPORTED but got "
                  << rocJpegGetErrorName(rocjpeg_status) << std::endl;
        return EXIT_FAILURE;
    }
    // A rejected submit must not leave decodes pending for any destination in the batch.
    for (int k = 0; k < 2; k++) {
        rocjpeg_status = rocJpegDecodeSync(rocjpeg_handle_, &destinations[k]);
        if (rocjpeg_status != ROCJPEG_STATUS_INVALID_PARAMETER) {
            std::cerr << "rocJpegDecodeSync for destination " << k << " after a rejected batch: Expected ROCJPEG_STATUS_INVALID_PARAMETER but got "
                      << rocJpegGetErrorName(rocjpeg_status) << std::endl;
            return EXIT_FAILURE;
        }
    }

    rocjpeg_status = rocJpegDecode(rocjpeg_handle_, rocjpeg_stream_handle_, &decode_params[0], &destinations[0]);
    if (rocjpeg_status != ROCJPEG_STATUS_SUCCESS) {
        std::cerr << "rocJpegDecode of the 4:2:0 JPEG after the rejected decodes: Expected ROCJPEG_STATUS_SUCCESS but got "
                  << rocJpegGetErrorName(rocjpeg_status) << std::endl;
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}

int RocJpegApiNegativeTests::TestInvalidGetDecoderCaps() {
    std::cout << "info: Executing negative test cases for the rocJpegGetDecoderCaps API" << std::endl;
    RocJpegDecodeCaps decode_caps = {};
    // Scenario 1: Pass nullptr for all parameters
    RocJpegStatus rocjpeg_status = rocJpegGetDecoderCaps(nullptr, nullptr);
    if (rocjpeg_status != ROCJPEG_STATUS_INVALID_PARAMETER) {
        std::cerr << "Expected ROCJPEG_STATUS_INVALID_PARAMETER but got " << rocJpegGetErrorName(rocjpeg_status) << std::endl;
        return EXIT_FAILURE;
    }

    // Scenario 2: Pass nullptr for handle
    rocjpeg_status = rocJpegGetDecoderCaps(nullptr, &decode_caps);
    if (rocjpeg_status != ROCJPEG_STATUS_INVALID_PARAMETER) {
        std::cerr << "Expected ROCJPEG_STATUS_INVALID_PARAMETER but got " << rocJpegGetErrorName(rocjpeg_status) << std::endl;
        return EXIT_FAILURE;
    }

    // Scenario 3: Pass valid handle but nullptr for decode_caps
    rocjpeg_status = rocJpegGetDecoderCaps(rocjpeg_handle_, nullptr);
    if (rocjpeg_status != ROCJPEG_STATUS_INVALID_PARAMETER) {
        std::cerr << "Expected ROCJPEG_STATUS_INVALID_PARAMETER but got " << rocJpegGetErrorName(rocjpeg_status) << std::endl;
        return EXIT_FAILURE;
    }

    // Scenario 4: Query handles whose rocJpegCreate failed (unsupported backend, invalid device_id);
    // decode_caps must be fully zeroed.
    const struct {
        RocJpegBackend backend;
        int device_id;
    } failed_creates[] = {{ROCJPEG_BACKEND_HYBRID, 0}, {ROCJPEG_BACKEND_HARDWARE, 255}};
    for (const auto &failed_create : failed_creates) {
        RocJpegHandle handle = nullptr;
        rocjpeg_status = rocJpegCreate(failed_create.backend, failed_create.device_id, &handle);
        if (rocjpeg_status == ROCJPEG_STATUS_SUCCESS || handle == nullptr) {
            std::cerr << "Expected rocJpegCreate to fail with a non-null handle for backend " << failed_create.backend
                      << " and device_id " << failed_create.device_id << std::endl;
            if (handle != nullptr) {
                rocJpegDestroy(handle);
            }
            return EXIT_FAILURE;
        }
        memset(&decode_caps, 0xFF, sizeof(decode_caps));
        rocjpeg_status = rocJpegGetDecoderCaps(handle, &decode_caps);
        rocJpegDestroy(handle);
        if (rocjpeg_status != ROCJPEG_STATUS_NOT_INITIALIZED) {
            std::cerr << "Expected ROCJPEG_STATUS_NOT_INITIALIZED but got " << rocJpegGetErrorName(rocjpeg_status) << std::endl;
            return EXIT_FAILURE;
        }
        const uint8_t *bytes = reinterpret_cast<const uint8_t *>(&decode_caps);
        for (size_t i = 0; i < sizeof(decode_caps); i++) {
            if (bytes[i] != 0) {
                std::cerr << "Expected a zeroed RocJpegDecodeCaps for a failed rocJpegCreate" << std::endl;
                return EXIT_FAILURE;
            }
        }
    }

    // Scenario 5: Pass a valid handle; the reported capabilities must be self-consistent.
    memset(&decode_caps, 0xFF, sizeof(decode_caps));
    rocjpeg_status = rocJpegGetDecoderCaps(rocjpeg_handle_, &decode_caps);
    if (rocjpeg_status != ROCJPEG_STATUS_SUCCESS) {
        std::cerr << "Expected ROCJPEG_STATUS_SUCCESS but got " << rocJpegGetErrorName(rocjpeg_status) << std::endl;
        return EXIT_FAILURE;
    }
    const uint32_t rgb_output_formats = (1u << ROCJPEG_OUTPUT_RGB) | (1u << ROCJPEG_OUTPUT_RGB_PLANAR);
    bool reserved_zero = true;
    for (uint32_t value : decode_caps.reserved) {
        reserved_zero = reserved_zero && (value == 0);
    }
    // These fields do not depend on which formats the VA-API driver advertises, so they are always reported.
    if (decode_caps.is_supported > 1 || decode_caps.roi_decode > 1 || decode_caps.hw_roi_decode > 1 ||
        decode_caps.max_components != 3 || decode_caps.num_jpeg_cores < 1 ||
        decode_caps.min_width == 0 || decode_caps.min_width > decode_caps.max_width ||
        decode_caps.min_height == 0 || decode_caps.min_height > decode_caps.max_height ||
        !reserved_zero) {
        std::cerr << "Inconsistent RocJpegDecodeCaps reported for a valid rocJPEG handle" << std::endl;
        return EXIT_FAILURE;
    }
    if (decode_caps.is_supported) {
        if (decode_caps.subsampling_mask == 0 || (decode_caps.subsampling_mask & (1u << ROCJPEG_CSS_411)) != 0 ||
            decode_caps.output_format_mask != (1u << ROCJPEG_OUTPUT_FORMAT_MAX) - 1 ||
            decode_caps.coding_process_mask != (1u << ROCJPEG_CODING_PROCESS_BASELINE) ||
            (decode_caps.hw_rgb_subsampling_mask & ~decode_caps.subsampling_mask) != 0 ||
            (decode_caps.hw_rgb_output_format_mask & ~rgb_output_formats) != 0 ||
            (decode_caps.hw_rgb_subsampling_mask == 0) != (decode_caps.hw_rgb_output_format_mask == 0)) {
            std::cerr << "Inconsistent RocJpegDecodeCaps reported for a supported rocJPEG handle" << std::endl;
            return EXIT_FAILURE;
        }
    } else {
        // rocJpegGetDecoderCaps returns success with is_supported == 0 when the VA-API driver advertises none of
        // the surface formats the VCN JPEG decoder writes. Every format-dependent field must then be zero.
        std::cout << "info: the decoder reports no supported chroma subsampling; checking the zeroed fields" << std::endl;
        if (decode_caps.subsampling_mask != 0 || decode_caps.output_format_mask != 0 ||
            decode_caps.coding_process_mask != 0 || decode_caps.hw_rgb_subsampling_mask != 0 ||
            decode_caps.hw_rgb_output_format_mask != 0) {
            std::cerr << "Expected zeroed format fields for an unsupported rocJPEG handle" << std::endl;
            return EXIT_FAILURE;
        }
    }
    // A subsampling is supported exactly when it reports its native surface format.
    const uint32_t expected_native_formats[ROCJPEG_NUM_CHROMA_SUBSAMPLINGS] = {
        ROCJPEG_SURFACE_FORMAT_YUV444P, ROCJPEG_SURFACE_FORMAT_YUV440P, ROCJPEG_SURFACE_FORMAT_YUYV,
        ROCJPEG_SURFACE_FORMAT_NV12, ROCJPEG_SURFACE_FORMAT_NONE, ROCJPEG_SURFACE_FORMAT_Y8};
    for (int css = 0; css < ROCJPEG_NUM_CHROMA_SUBSAMPLINGS; css++) {
        bool css_supported = (decode_caps.subsampling_mask & (1u << css)) != 0;
        uint32_t expected = css_supported ? expected_native_formats[css] : ROCJPEG_SURFACE_FORMAT_NONE;
        if (decode_caps.native_surface_format[css] != expected) {
            std::cerr << "Unexpected native_surface_format " << decode_caps.native_surface_format[css]
                      << " for chroma subsampling " << css << std::endl;
            return EXIT_FAILURE;
        }
    }

    return EXIT_SUCCESS;
}

int RocJpegApiNegativeTests::TestInvalidGetErrorName() {
    std::cout << "info: Executing negative test cases for the rocJpegGetErrorName API" << std::endl;
    // Scenario 1: Pass an invalid error code
    RocJpegStatus invalid_status = static_cast<RocJpegStatus>(-999); // Invalid error code
    const char *error_name = rocJpegGetErrorName(invalid_status);
    if (error_name == nullptr) {
        std::cerr << "Expected a valid error but got nullptr" << std::endl;
        return EXIT_FAILURE;
    }

    // Scenario 2: Pass a valid error code and ensure it returns a non-null name
    for (int i = 0; i >= ROCJPEG_STATUS_MAX_VALUE; i--) {
        RocJpegStatus valid_status = static_cast<RocJpegStatus>(i);;
        error_name = rocJpegGetErrorName(valid_status);
        if (error_name == nullptr) {
            std::cerr << "Expected a valid error but got nullptr" << std::endl;
            return EXIT_FAILURE;
        }
    }

    // Scenario 3: Pass a boundary value (e.g., maximum enum value + 1)
    RocJpegStatus boundary_status = static_cast<RocJpegStatus>(ROCJPEG_STATUS_SUCCESS + 1);
    error_name = rocJpegGetErrorName(boundary_status);
    if (error_name == nullptr) {
        std::cerr << "Expected a valid error but got nullptr" << std::endl;
        return EXIT_FAILURE;
    }

    return EXIT_SUCCESS;
}

int RocJpegApiNegativeTests::TestPlanarChromaPitches() {
    std::cout << "info: Executing YUV planar tests with different U and V pitches" << std::endl;
    RocJpegDecodeCaps decode_caps = {};
    RocJpegStatus rocjpeg_status = rocJpegGetDecoderCaps(rocjpeg_handle_, &decode_caps);
    if (rocjpeg_status != ROCJPEG_STATUS_SUCCESS) {
        std::cerr << "rocJpegGetDecoderCaps: Expected ROCJPEG_STATUS_SUCCESS but got " << rocJpegGetErrorName(rocjpeg_status) << std::endl;
        return EXIT_FAILURE;
    }
    // Decodes the parsed stream into planes of exactly the given pitches and numbers of rows, and reads them back. The
    // planes share one allocation, filled with 0xA5, in which each plane is followed by a guard region as large as the
    // largest plane, so a plane written with the pitch of another plane changes the guard after it rather than memory
    // the test cannot see. Returns false if the decode fails or changes a guard.
    auto decode = [&](const RocJpegDecodeParams &decode_params, const uint32_t (&pitches)[3], const uint32_t (&rows)[3],
                      const std::string &label, std::vector<uint8_t> (&planes)[3]) {
        constexpr uint8_t kFill = 0xA5;
        size_t plane_sizes[3] = {};
        size_t guard_size = 0;
        for (int c = 0; c < 3; c++) {
            plane_sizes[c] = static_cast<size_t>(pitches[c]) * rows[c];
            guard_size = std::max(guard_size, plane_sizes[c]);
        }
        size_t offsets[3] = {};
        size_t total_size = 0;
        for (int c = 0; c < 3; c++) {
            offsets[c] = total_size;
            total_size += plane_sizes[c] + guard_size;
        }
        void *buffer = nullptr;
        if (hipMalloc(&buffer, total_size) != hipSuccess) {
            std::cerr << label << ": hipMalloc failed for the output" << std::endl;
            return false;
        }
        std::unique_ptr<void, HipBufferDeleter> buffer_owner(buffer);
        if (hipMemset(buffer, kFill, total_size) != hipSuccess) {
            std::cerr << label << ": hipMemset failed for the output" << std::endl;
            return false;
        }
        RocJpegImage destination = {};
        for (int c = 0; c < 3; c++) {
            destination.channel[c] = static_cast<uint8_t *>(buffer) + offsets[c];
            destination.pitch[c] = pitches[c];
        }
        RocJpegStatus status = rocJpegDecode(rocjpeg_handle_, rocjpeg_stream_handle_, &decode_params, &destination);
        if (status != ROCJPEG_STATUS_SUCCESS) {
            std::cerr << label << ": Expected ROCJPEG_STATUS_SUCCESS but got " << rocJpegGetErrorName(status) << std::endl;
            return false;
        }
        std::vector<uint8_t> output(total_size);
        if (hipMemcpy(output.data(), buffer, total_size, hipMemcpyDeviceToHost) != hipSuccess) {
            std::cerr << label << ": Failed to copy the output to the host" << std::endl;
            return false;
        }
        bool ok = true;
        for (int c = 0; c < 3; c++) {
            const auto plane_begin = output.begin() + offsets[c];
            const auto plane_end = plane_begin + plane_sizes[c];
            planes[c].assign(plane_begin, plane_end);
            if (std::any_of(plane_end, plane_end + guard_size, [](uint8_t value) { return value != kFill; })) {
                std::cerr << label << ": Expected nothing written past channel " << c << " (pitch " << pitches[c] << ", " << rows[c]
                          << " rows) but the guard after it was overwritten" << std::endl;
                ok = false;
            }
        }
        return ok;
    };

    struct PitchTestImage {
        const char *name;
        const std::vector<uint8_t> &(*jpeg)();
        RocJpegChromaSubsampling subsampling;
    };
    const PitchTestImage images[] = {{"64x64 4:2:0", RowGradient420Jpeg, ROCJPEG_CSS_420}, {"64x64 4:2:2", RowGradient422Jpeg, ROCJPEG_CSS_422}};
    int result = EXIT_SUCCESS;
    for (const PitchTestImage &image : images) {
        if ((decode_caps.subsampling_mask & (1u << image.subsampling)) == 0 || decode_caps.min_width > 64 || decode_caps.min_height > 64) {
            std::cout << "info: Skipping the " << image.name << " image, which the decoder does not support" << std::endl;
            continue;
        }
        const std::vector<uint8_t> &jpeg = image.jpeg();
        rocjpeg_status = rocJpegStreamParse(jpeg.data(), jpeg.size(), rocjpeg_stream_handle_);
        if (rocjpeg_status != ROCJPEG_STATUS_SUCCESS) {
            std::cerr << "Expected ROCJPEG_STATUS_SUCCESS when parsing the " << image.name << " JPEG but got "
                      << rocJpegGetErrorName(rocjpeg_status) << std::endl;
            return EXIT_FAILURE;
        }
        uint8_t num_components = 0;
        RocJpegChromaSubsampling subsampling = ROCJPEG_CSS_UNKNOWN;
        uint32_t widths[ROCJPEG_MAX_COMPONENT] = {};
        uint32_t heights[ROCJPEG_MAX_COMPONENT] = {};
        rocjpeg_status = rocJpegGetImageInfo(rocjpeg_handle_, rocjpeg_stream_handle_, &num_components, &subsampling, widths, heights);
        if (rocjpeg_status != ROCJPEG_STATUS_SUCCESS || subsampling != image.subsampling) {
            std::cerr << "rocJpegGetImageInfo of the " << image.name << " image: Expected ROCJPEG_STATUS_SUCCESS and chroma subsampling "
                      << image.subsampling << " but got " << rocJpegGetErrorName(rocjpeg_status) << " and " << subsampling << std::endl;
            return EXIT_FAILURE;
        }
        // The first decode has pitches equal to the plane widths. The next two give channel 1, then channel 2, a pitch
        // 64 bytes wider than the other chroma plane. Each plane must then hold the rows of the first decode at its own
        // pitch.
        RocJpegDecodeParams decode_params = {};
        decode_params.output_format = ROCJPEG_OUTPUT_YUV_PLANAR;
        const uint32_t rows[3] = {heights[0], heights[1], heights[2]};
        std::vector<uint8_t> reference[3];
        for (uint32_t wider_channel = 0; wider_channel < 3; wider_channel++) {
            const uint32_t pitches[3] = {widths[0], widths[1] + (wider_channel == 1 ? 64 : 0), widths[2] + (wider_channel == 2 ? 64 : 0)};
            const std::string label = "ROCJPEG_OUTPUT_YUV_PLANAR of the " + std::string(image.name) + " image with chroma pitches of " +
                                      std::to_string(pitches[1]) + " and " + std::to_string(pitches[2]);
            std::vector<uint8_t> planes[3];
            if (!decode(decode_params, pitches, rows, label, planes)) {
                result = EXIT_FAILURE;
                if (wider_channel == 0) {
                    break;
                }
                continue;
            }
            for (uint32_t c = 0; c < 3; c++) {
                if (wider_channel == 0) {
                    reference[c] = planes[c];
                    continue;
                }
                for (uint32_t row = 0; row < rows[c]; row++) {
                    if (!std::equal(reference[c].begin() + row * widths[c], reference[c].begin() + (row + 1) * widths[c],
                                    planes[c].begin() + row * pitches[c])) {
                        std::cerr << label << ": Expected row " << row << " of channel " << c
                                  << " to match the decode with pitches equal to the widths, but it differs" << std::endl;
                        result = EXIT_FAILURE;
                        break;
                    }
                }
            }
        }
    }
    return result;
}

RocJpegStatus RocJpegApiNegativeTests::ParseExactBuffer(const std::vector<uint8_t> &data) {
    // std::vector may over-allocate, which would hide a one-byte overread behind
    // its own spare capacity. An exactly sized allocation puts the sanitizer
    // redzone directly after the last byte of the stream.
    //
    // Including when the stream is empty, which both the prefix and the noise
    // loop below produce. Rounding that up to one byte would leave a readable
    // byte at data[0] and let a parser that dereferences before checking the
    // length go unnoticed; a zero-length new[] still returns a distinct
    // non-null pointer, so the redzone starts at the pointer itself.
    std::unique_ptr<uint8_t[]> buffer(new uint8_t[data.size()]);
    if (!data.empty()) {
        std::memcpy(buffer.get(), data.data(), data.size());
    }
    return rocJpegStreamParse(buffer.get(), data.size(), rocjpeg_stream_handle_);
}

int RocJpegApiNegativeTests::CheckParseInvariants(const std::vector<uint8_t> &data, const std::string &case_name) {
    RocJpegStatus rocjpeg_status = ParseExactBuffer(data);

    if (!IsKnownStatus(rocjpeg_status)) {
        std::cerr << "[" << case_name << "] rocJpegStreamParse returned an undocumented status ("
                  << static_cast<int>(rocjpeg_status) << ")\n  " << HexDump(data) << std::endl;
        return EXIT_FAILURE;
    }
    if (rocjpeg_status != ROCJPEG_STATUS_SUCCESS) {
        // Rejecting a malformed stream is always an acceptable outcome.
        return EXIT_SUCCESS;
    }

    // A baseline JPEG the parser reports as decodable must carry both a frame
    // header and a scan, so the corresponding marker bytes have to be somewhere
    // in the stream. The converse does not hold - a marker byte pair can occur
    // inside payload data - so this only ever fails on a stream that truly has
    // no such marker, which is what makes it safe to apply to every fuzz case.
    // rocJpegGetImageInfo cannot report an empty scan, so without this check an
    // accepted stream with no entropy-coded data would look perfectly healthy.
    const size_t sos_offset = FindMarker(data, 0xDA);
    if (sos_offset >= data.size()) {
        std::cerr << "[" << case_name << "] a stream with no SOS marker was accepted as decodable\n  "
                  << HexDump(data) << std::endl;
        return EXIT_FAILURE;
    }

    // The presence of an SOS marker says nothing about the scan behind it. A
    // stream that stops right after the scan header, or puts EOI directly after
    // it, carries no entropy-coded data and so describes nothing to decode,
    // while still satisfying every marker and image-description check. Inspect
    // the scan instead: the segment length follows the marker, and the scan
    // starts after it and runs to EOI or to the end of the buffer.
    //
    // This needs the structural SOS, not the first matching byte pair. The
    // mutation strategies rewrite the byte after any 0xFF, so an accepted stream
    // can carry an "FF DA" inside an APPn or DQT payload ahead of its real scan
    // header; reading the two bytes behind that as a segment length would put
    // scan_start anywhere and condemn a stream the parser handled correctly. The
    // walk returns data.size() when the layout could not be followed, and then
    // there is no offset to measure from and the check is skipped.
    const size_t structural_sos_offset = FindStructuralMarker(data, 0xDA);
    if (structural_sos_offset + 4 <= data.size()) {
        const size_t segment_length =
            (static_cast<size_t>(data[structural_sos_offset + 2]) << 8) | data[structural_sos_offset + 3];
        const size_t scan_start = structural_sos_offset + 2 + segment_length;
        if (scan_start <= data.size()) {
            size_t scan_end = scan_start;
            while (scan_end + 1 < data.size() && !(data[scan_end] == 0xFF && data[scan_end + 1] == 0xD9)) {
                scan_end++;
            }
            if (scan_end + 1 >= data.size()) {
                scan_end = data.size();
            }
            if (!ScanHasEntropyData(data, scan_start, scan_end)) {
                std::cerr << "[" << case_name << "] a stream whose scan carries no entropy-coded data was "
                             "accepted as decodable\n  " << HexDump(data) << std::endl;
                return EXIT_FAILURE;
            }
        }
    }
    if (FindMarker(data, 0xC0) >= data.size()) {
        std::cerr << "[" << case_name << "] a stream with no SOF marker was accepted as decodable\n  "
                  << HexDump(data) << std::endl;
        return EXIT_FAILURE;
    }

    if (!check_image_info_) {
        // Without a decoder handle the parsed description cannot be read back,
        // so the status is all there is to check.
        return EXIT_SUCCESS;
    }

    // The stream was accepted, so the parsed description has to be one the
    // decoder could actually act on. This is the check that catches
    // over-acceptance: a stream with no scan, no frame header or nonsense
    // dimensions reaches this point looking successful, and only the extracted
    // image info shows that nothing decodable was found.
    uint8_t num_components = 0;
    RocJpegChromaSubsampling subsampling = ROCJPEG_CSS_UNKNOWN;
    uint32_t widths[ROCJPEG_MAX_COMPONENT] = {};
    uint32_t heights[ROCJPEG_MAX_COMPONENT] = {};
    rocjpeg_status = rocJpegGetImageInfo(rocjpeg_handle_, rocjpeg_stream_handle_, &num_components,
                                         &subsampling, widths, heights);
    if (rocjpeg_status != ROCJPEG_STATUS_SUCCESS) {
        std::cerr << "[" << case_name << "] the stream parsed successfully but rocJpegGetImageInfo failed with "
                  << rocJpegGetErrorName(rocjpeg_status) << "\n  " << HexDump(data) << std::endl;
        return EXIT_FAILURE;
    }
    if (num_components < 1 || num_components > 3) {
        std::cerr << "[" << case_name << "] an accepted stream reports " << static_cast<int>(num_components)
                  << " components; only 1 to 3 are supported\n  " << HexDump(data) << std::endl;
        return EXIT_FAILURE;
    }
    if (widths[0] == 0 || heights[0] == 0) {
        std::cerr << "[" << case_name << "] an accepted stream reports zero-sized dimensions ("
                  << widths[0] << "x" << heights[0] << ")\n  " << HexDump(data) << std::endl;
        return EXIT_FAILURE;
    }
    if (subsampling == ROCJPEG_CSS_UNKNOWN || subsampling == ROCJPEG_CSS_411) {
        std::cerr << "[" << case_name << "] an accepted stream reports an unsupported chroma subsampling ("
                  << static_cast<int>(subsampling) << ")\n  " << HexDump(data) << std::endl;
        return EXIT_FAILURE;
    }
    // 4:0:0 means there is no chroma at all, so it describes a single-component
    // image and nothing else. Checking only one direction of that equivalence
    // leaves the more interesting failure uncovered: a multi-component frame
    // header whose chroma sampling factors are zero is classified as 4:0:0, and
    // a one-way check would accept it because the component count looks fine on
    // its own and the subsampling looks fine on its own.
    if ((num_components == 1) != (subsampling == ROCJPEG_CSS_400)) {
        std::cerr << "[" << case_name << "] an accepted stream reports " << static_cast<int>(num_components)
                  << " components with subsampling " << static_cast<int>(subsampling)
                  << "; 4:0:0 (" << static_cast<int>(ROCJPEG_CSS_400)
                  << ") and a single component have to imply each other\n  " << HexDump(data) << std::endl;
        return EXIT_FAILURE;
    }

    return EXIT_SUCCESS;
}

int RocJpegApiNegativeTests::TestStreamParseFuzz() {
    std::cout << "info: Executing fuzz test cases for the rocJpegStreamParse API" << std::endl;

    const uint32_t seed = EnvOrDefault("ROCJPEG_FUZZ_SEED", 0x5EEDBEEF);
    const uint32_t iterations = EnvOrDefault("ROCJPEG_FUZZ_ITERATIONS", 20000);
    std::cout << "info: fuzz seed = 0x" << std::hex << seed << std::dec
              << ", iterations = " << iterations
              << " (override with ROCJPEG_FUZZ_SEED / ROCJPEG_FUZZ_ITERATIONS)" << std::endl;

    const std::vector<uint8_t> &color_seed = ColorSeedJpeg();
    const std::vector<uint8_t> &gray_seed = GraySeedJpeg();

    // The seeds have to be accepted, otherwise every mutation derived from them
    // would be rejected for the wrong reason and the fuzzing would prove nothing.
    if (ParseExactBuffer(color_seed) != ROCJPEG_STATUS_SUCCESS ||
        ParseExactBuffer(gray_seed) != ROCJPEG_STATUS_SUCCESS) {
        std::cerr << "The embedded fuzzing seeds are no longer accepted by the parser; "
                     "the fuzz corpus needs to be regenerated." << std::endl;
        return EXIT_FAILURE;
    }

    // Reading back a parsed image description needs a decoder handle, which the
    // preceding tests have already created. Probe it on a seed that is known to
    // parse: if the probe works, every accepted stream from here on is held to
    // the full set of postconditions.
    {
        uint8_t num_components = 0;
        RocJpegChromaSubsampling subsampling = ROCJPEG_CSS_UNKNOWN;
        uint32_t widths[ROCJPEG_MAX_COMPONENT] = {};
        uint32_t heights[ROCJPEG_MAX_COMPONENT] = {};
        check_image_info_ = rocJpegGetImageInfo(rocjpeg_handle_, rocjpeg_stream_handle_, &num_components,
                                                &subsampling, widths, heights) == ROCJPEG_STATUS_SUCCESS;
        if (!check_image_info_) {
            std::cout << "info: no usable decoder handle, checking reported statuses only "
                         "(parsed image descriptions will not be verified)" << std::endl;
        }
    }

    if (CheckParseInvariants(color_seed, "seed/color") || CheckParseInvariants(gray_seed, "seed/gray")) {
        return EXIT_FAILURE;
    }

    // ScanHasEntropyData decides every empty-scan verdict below, so exercise its
    // token walk directly rather than only through whole streams. Driving these
    // cases through the parser would need a stream for each, and the short ones
    // could only be built by truncating a scan - which is exactly the shape that
    // should not appear among the streams required to parse successfully.
    {
        struct ScanTokenCase {
            const char *name;
            std::vector<uint8_t> body;
            bool has_data;
        };
        const std::vector<ScanTokenCase> scan_token_cases = {
            {"empty body", {}, false},
            {"a single coded byte", {0x42}, true},
            {"a zero byte", {0x00}, true},
            {"one fill byte", {0xFF}, false},
            {"an all-0xFF run", {0xFF, 0xFF, 0xFF}, false},
            {"fill before EOI", {0xFF, 0xFF, 0xD9}, false},
            {"a stuffed 0xFF", {0xFF, 0x00}, true},
            {"a stuffed 0xFF behind fill bytes", {0xFF, 0xFF, 0x00}, true},
            {"one restart marker", {0xFF, 0xD0}, false},
            {"the last restart marker", {0xFF, 0xD7}, false},
            {"every restart marker",
             {0xFF, 0xD0, 0xFF, 0xD1, 0xFF, 0xD2, 0xFF, 0xD3, 0xFF, 0xD4, 0xFF, 0xD5, 0xFF, 0xD6, 0xFF, 0xD7},
             false},
            {"restart markers behind fill bytes", {0xFF, 0xFF, 0xD0, 0xFF, 0xFF, 0xFF, 0xD1}, false},
            {"a coded byte after a restart marker", {0xFF, 0xD0, 0x42}, true},
            {"a stuffed 0xFF after a restart marker", {0xFF, 0xD0, 0xFF, 0x00}, true},
            {"EOI before the coded data", {0xFF, 0xD9, 0x42}, false},
            {"a scan header before the coded data", {0xFF, 0xDA, 0x42}, false},
            {"a truncated marker after a restart", {0xFF, 0xD0, 0xFF}, false},
        };
        for (const ScanTokenCase &scan_token_case : scan_token_cases) {
            if (ScanHasEntropyData(scan_token_case.body, 0, scan_token_case.body.size()) !=
                scan_token_case.has_data) {
                std::cerr << "[scan tokens/" << scan_token_case.name << "] expected a scan body of "
                          << (scan_token_case.has_data ? "coded data" : "markers only")
                          << " to be read as such\n  " << HexDump(scan_token_case.body) << std::endl;
                return EXIT_FAILURE;
            }
        }
    }

    // Part 1: hand-written streams that reproduce previously fixed defects. Each
    // one is expected to be rejected; an acceptance here is a regression.
    struct RegressionCase {
        // Owned rather than a pointer: some of the cases below name themselves
        // after the marker code they are built around.
        std::string name;
        std::vector<uint8_t> data;
    };
    // Streams that have to stay accepted. Every check that rejects something has
    // a matching case here, so that a check which over-rejects is caught by the
    // same run rather than by a later corpus regression.
    std::vector<RegressionCase> accepted_cases;
    std::vector<RegressionCase> regressions = {
        // The stream ends immediately after a marker code, so the two-byte
        // segment length field is not present at all.
        {"marker at end of stream", {0xFF, 0xD8, 0xFF, 0xC0}},
        // Only one of the two segment length bytes is present.
        {"one length byte remaining", {0xFF, 0xD8, 0xFF, 0xC0, 0x00}},
        // A segment length below 2 cannot even cover the length field itself and
        // used to leave the marker loop without making progress.
        {"zero segment length", {0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x00, 0x08, 0x00}},
        {"segment length of one", {0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x01, 0x08, 0x00}},
        // A segment length that reaches past the buffer.
        {"segment length past end", {0xFF, 0xD8, 0xFF, 0xC0, 0xFF, 0xFF, 0x08, 0x00}},
        // A SOF segment whose declared length is too small for the fixed
        // 8-byte frame header the parser reads from it.
        {"SOF length 4 at end of stream", {0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x04}},
        // A SOF segment large enough for the header but not for the component
        // descriptors it declares.
        {"SOF too small for its components",
            {0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x08, 0x08, 0x00, 0x10, 0x00, 0x10, 0x03}},
        // A scan that covers no component at all.
        {"SOS with zero components",
            {0xFF, 0xD8, 0xFF, 0xDA, 0x00, 0x06, 0x00, 0x00, 0x3F, 0x00}},
        // A SOS segment that declares more components than it carries.
        {"SOS too small for its components",
            {0xFF, 0xD8, 0xFF, 0xDA, 0x00, 0x06, 0x03, 0x00, 0x3F, 0x00}},
        // An unbroken run of 0xFF fill bytes with no marker code after it.
        {"unterminated fill byte run", {0xFF, 0xD8, 0xFF, 0xFF, 0xFF, 0xFF}},
        // A marker code that is not preceded by the mandatory 0xFF prefix, so
        // the byte is payload data being read as if it started a segment.
        {"marker without its 0xFF prefix",
            {0xFF, 0xD8, 0xC0, 0x00, 0x0B, 0x08, 0x00, 0x08, 0x00, 0x08, 0x01, 0x01, 0x11, 0x00}},
        // The 0xFF00 byte-stuffing sequence has no meaning outside of
        // entropy-coded data and must not be read as a marker.
        {"byte stuffing in the header sequence", {0xFF, 0xD8, 0xFF, 0x00, 0x00, 0x0B}},
        // A DRI segment that declares four bytes but carries two.
        {"truncated DRI segment", {0xFF, 0xD8, 0xFF, 0xDD, 0x00, 0x04}},
        // Streams too short to hold even the SOI and EOI markers.
        {"two byte stream", {0xFF, 0xD8}},
        {"single byte stream", {0xFF}},
        {"empty stream", {}},
    };
    // A scan header with nothing behind it. Both spellings are built from a seed
    // that parses, so the only thing wrong with them is the empty scan: the
    // stream either stops at the end of the SOS segment or puts EOI right after
    // it. Every marker is present and the frame header is intact, which is what
    // makes these reachable by truncation and invisible to a marker-only check.
    {
        const size_t sos_offset = FindMarker(color_seed, 0xDA);
        if (sos_offset + 4 > color_seed.size()) {
            std::cerr << "The color fuzzing seed no longer carries a parsable SOS segment." << std::endl;
            return EXIT_FAILURE;
        }
        const size_t segment_length =
            (static_cast<size_t>(color_seed[sos_offset + 2]) << 8) | color_seed[sos_offset + 3];
        const size_t scan_start = sos_offset + 2 + segment_length;
        if (scan_start > color_seed.size()) {
            std::cerr << "The color fuzzing seed no longer carries a parsable SOS segment." << std::endl;
            return EXIT_FAILURE;
        }
        std::vector<uint8_t> empty_scan(color_seed.begin(), color_seed.begin() + scan_start);
        std::vector<uint8_t> empty_scan_eoi = empty_scan;
        empty_scan_eoi.push_back(0xFF);
        empty_scan_eoi.push_back(0xD9);
        regressions.push_back({"scan header with no entropy-coded data", empty_scan});
        regressions.push_back({"scan header immediately followed by EOI", empty_scan_eoi});

        // The same empty scan padded with bodies made of nothing but fill bytes
        // and restart markers, all of which are markers rather than coded bits.
        // These are still empty scans, but a naive byte count sees one or more
        // bytes between the scan header and the EOI and accepts them.
        const std::vector<std::pair<const char *, std::vector<uint8_t>>> empty_bodies = {
            {"empty scan with a fill byte before EOI", {0xFF, 0xFF, 0xD9}},
            {"empty scan with several fill bytes before EOI", {0xFF, 0xFF, 0xFF, 0xD9}},
            {"empty scan ending in a truncated marker", {0xFF}},
            {"empty scan with an all-0xFF tail", {0xFF, 0xFF, 0xFF}},
            {"scan containing only a restart marker", {0xFF, 0xD0, 0xFF, 0xD9}},
            {"scan containing only a truncated restart marker", {0xFF, 0xD0}},
            {"scan containing only two restart markers", {0xFF, 0xD0, 0xFF, 0xD1, 0xFF, 0xD9}},
            {"scan containing only the eight restart markers",
             {0xFF, 0xD0, 0xFF, 0xD1, 0xFF, 0xD2, 0xFF, 0xD3, 0xFF, 0xD4, 0xFF, 0xD5, 0xFF, 0xD6, 0xFF, 0xD7,
              0xFF, 0xD9}},
            {"scan of restart markers padded with fill bytes",
             {0xFF, 0xFF, 0xD0, 0xFF, 0xFF, 0xFF, 0xD1, 0xFF, 0xFF, 0xD9}},
        };
        for (const auto &empty_body : empty_bodies) {
            std::vector<uint8_t> padded = empty_scan;
            padded.insert(padded.end(), empty_body.second.begin(), empty_body.second.end());
            regressions.push_back({empty_body.first, padded});
        }

        // The mirror image of the cases above: the smallest scan that does carry
        // data, so the token walk is not simply rejecting every short scan.
        //
        // This has to be a complete MCU rather than just a byte or two, or the
        // fixture would contradict the very postcondition it is here to protect.
        // The seed is 16x16 4:2:0, which is one interleaved MCU of six blocks,
        // and with its embedded Huffman tables an all-zero MCU still costs 18
        // bits: four luma blocks at 1 bit of DC plus 1 bit of EOB, and two
        // chroma blocks whose only DC symbol is category 3, so 1 bit of code
        // plus 3 additional bits plus 1 bit of EOB. That is the body below,
        // padded to a byte boundary with 1 bits as F.1.2.3 requires. A stream
        // carrying fewer bits is truncated, and a parser that grew to validate
        // entropy completeness would be right to reject it.
        // Both spellings below were checked against an independent decoder,
        // which renders them as a 16x16 image rather than reporting a truncated
        // file.
        const std::vector<uint8_t> complete_mcu = {0x00, 0x00, 0x3F};
        std::vector<uint8_t> minimal_scan = empty_scan;
        minimal_scan.insert(minimal_scan.end(), complete_mcu.begin(), complete_mcu.end());
        minimal_scan.push_back(0xFF);
        minimal_scan.push_back(0xD9);

        // The same MCU with a restart marker, so that the tokens a scan may
        // legitimately contain are covered rather than just plain coded bytes.
        //
        // A restart marker is only meaningful at the boundary between restart
        // intervals, and those intervals only exist once a DRI segment declares
        // one, so the marker cannot simply be prepended to the single-MCU scan
        // above: that stream has no DRI and only one MCU, which makes the marker
        // corrupt data rather than a token, and requiring it to parse would lock
        // in acceptance of malformed syntax. The fixture is built instead by
        // widening the seed's frame to 32x16 so it covers two 16x16 4:2:0 MCUs,
        // inserting a DRI of one MCU ahead of the scan header, and putting RST0
        // between the two intervals. An independent decoder reads the result as
        // a 32x16 image with no warnings, and reports corruption as soon as the
        // DRI segment is taken back out.
        const size_t restart_sof_offset = FindMarker(color_seed, 0xC0);
        if (restart_sof_offset + 9 > color_seed.size()) {
            std::cerr << "The color fuzzing seed no longer carries a parsable SOF segment." << std::endl;
            return EXIT_FAILURE;
        }
        std::vector<uint8_t> restart_between_mcus(color_seed.begin(), color_seed.begin() + scan_start);
        restart_between_mcus[restart_sof_offset + 7] = 0x00;
        restart_between_mcus[restart_sof_offset + 8] = 0x20;
        const std::vector<uint8_t> dri_segment = {0xFF, 0xDD, 0x00, 0x04, 0x00, 0x01};
        restart_between_mcus.insert(restart_between_mcus.begin() + sos_offset, dri_segment.begin(),
                                    dri_segment.end());
        restart_between_mcus.insert(restart_between_mcus.end(), complete_mcu.begin(), complete_mcu.end());
        restart_between_mcus.push_back(0xFF);
        restart_between_mcus.push_back(0xD0);
        restart_between_mcus.insert(restart_between_mcus.end(), complete_mcu.begin(), complete_mcu.end());
        restart_between_mcus.push_back(0xFF);
        restart_between_mcus.push_back(0xD9);

        accepted_cases.push_back({"scan of one complete MCU", minimal_scan});
        accepted_cases.push_back({"scan of two complete MCUs with a restart marker between them",
                                  restart_between_mcus});
    }

    // A three-component frame header whose chroma sampling factors are zero.
    // Sampling factors of zero are outside the range the format allows, and
    // leaving them unchecked made the frame classify as 4:0:0, so a colour
    // image was described as if it were grayscale.
    {
        const size_t sof_offset = FindMarker(color_seed, 0xC0);
        if (sof_offset + 18 > color_seed.size()) {
            std::cerr << "The color fuzzing seed no longer carries a parsable SOF segment." << std::endl;
            return EXIT_FAILURE;
        }
        std::vector<uint8_t> zero_chroma = color_seed;
        // The component descriptors follow the 8-byte segment header as
        // (identifier, sampling factors, quantisation table) triplets.
        zero_chroma[sof_offset + 11] = 0x11;
        zero_chroma[sof_offset + 14] = 0x00;
        zero_chroma[sof_offset + 17] = 0x00;
        regressions.push_back({"SOF with zero chroma sampling factors", zero_chroma});

        // Sampling factors that are each inside the 1 to 4 range the format
        // allows, but whose products add up past the 10 blocks an interleaved
        // MCU may hold. A per-component range check passes all of these, and
        // the equal factors classify as 4:4:4, so the frame parameters reach
        // the decoder describing an MCU it cannot hold. The pairs bracket the
        // boundary from both sides.
        const std::vector<std::pair<const char *, std::array<uint8_t, 3>>> mcu_cases = {
            {"SOF whose MCU holds 48 blocks", {0x44, 0x44, 0x44}},
            {"SOF whose MCU holds 12 blocks", {0x22, 0x22, 0x22}},
            {"SOF whose MCU holds 11 blocks", {0x33, 0x11, 0x11}},
        };
        for (const auto &mcu_case : mcu_cases) {
            std::vector<uint8_t> oversized_mcu = color_seed;
            oversized_mcu[sof_offset + 11] = mcu_case.second[0];
            oversized_mcu[sof_offset + 14] = mcu_case.second[1];
            oversized_mcu[sof_offset + 17] = mcu_case.second[2];
            regressions.push_back({mcu_case.first, oversized_mcu});
        }

        // The other side of the boundary. The limit is ten blocks, but the
        // largest MCU that actually reaches the decoder is smaller than that,
        // because a frame also has to classify as a subsampling
        // GetChromaSubsampling recognises. Across every three-component layout
        // it accepts, the largest sum that is not already over the limit is
        // eight, from 2x2 luma with 1x2 (4:2:2) or 2x1 (4:4:0) chroma; 4:4:4 at
        // 2x2 or 4x4 would sum to 12 and 48 and is rejected by the cases above.
        //
        // The eight-block layouts are the ones that matter here: a limit
        // lowered to six, or applied to the largest product rather than the
        // sum, would still pass a 4:2:0 fixture while rejecting supported
        // 4:2:2 streams. Keep the 4:2:0 fixture here; the other layouts require
        // separately encoded entropy payloads and are covered by the negative
        // cases above rather than being asserted as accepted.
        const std::vector<std::pair<const char *, std::array<uint8_t, 3>>> supported_mcu_cases = {
            {"SOF whose MCU holds six blocks as 4:2:0", {0x22, 0x11, 0x11}},
        };
        for (const auto &supported_mcu_case : supported_mcu_cases) {
            std::vector<uint8_t> largest_mcu = color_seed;
            largest_mcu[sof_offset + 11] = supported_mcu_case.second[0];
            largest_mcu[sof_offset + 14] = supported_mcu_case.second[1];
            largest_mcu[sof_offset + 17] = supported_mcu_case.second[2];

            accepted_cases.push_back({supported_mcu_case.first, largest_mcu});
        }
    }

    // A single-component frame is not interleaved, so A.2.2 does not apply to it
    // and its MCU is one data unit whatever the sampling factors say. 4x4 is one
    // of the two layouts GetChromaSubsampling maps to 4:0:0, and summing the
    // products there would read it as a 16-block MCU and reject a grayscale
    // image the decoder supports.
    {
        const size_t gray_sof_offset = FindMarker(gray_seed, 0xC0);
        if (gray_sof_offset + 12 > gray_seed.size()) {
            std::cerr << "[seed/gray] the grayscale seed has no usable SOF0 segment" << std::endl;
            return EXIT_FAILURE;
        }
        for (uint8_t factors : {static_cast<uint8_t>(0x11), static_cast<uint8_t>(0x44)}) {
            std::vector<uint8_t> gray_frame = gray_seed;
            gray_frame[gray_sof_offset + 11] = factors;
            accepted_cases.push_back({factors == 0x11 ? "grayscale SOF sampling 1x1" : "grayscale SOF sampling 4x4",
                                      gray_frame});
        }

        // The case above reads components 1 and 2 to decide 4:0:0, so it holds
        // only while nothing can leave stale factors in them. A frame header is
        // the one thing that writes those slots, and it writes only as many as
        // it declares, so a one-component frame behind a three-component one
        // inherits the earlier chroma factors and classifies as 4:2:0 while
        // reporting a single component - the same stream shape the
        // component-count invariant further down is meant to exclude.
        const std::vector<uint8_t> three_component_sof = {0xFF, 0xC0, 0x00, 0x11, 0x08, 0x00, 0x10, 0x00, 0x10, 0x03,
                                                          0x01, 0x22, 0x00, 0x02, 0x11, 0x01, 0x03, 0x11, 0x01};
        std::vector<uint8_t> two_frames;
        two_frames.insert(two_frames.end(), gray_seed.begin(), gray_seed.begin() + gray_sof_offset);
        two_frames.insert(two_frames.end(), three_component_sof.begin(), three_component_sof.end());
        two_frames.insert(two_frames.end(), gray_seed.begin() + gray_sof_offset, gray_seed.end());
        regressions.push_back({"a second frame header behind the first", two_frames});
    }

    // The same duplicate frame, spelled with each of the other frame markers.
    //
    // A frame header is a range of marker codes, not one code: B.1.1.3 gives the
    // whole of 0xC0 to 0xCF to frame headers except for DHT, JPG and DAC. Only
    // SOF0 is baseline sequential DCT, but the rest still have to be recognised
    // as frames, because a marker the parser does not know is skipped as an
    // unknown segment - so a stream pairing a valid SOF0 with an SOF1 would
    // carry two frame headers past both the duplicate check and the
    // unsupported-process check, which is the state the case above exists to
    // exclude.
    {
        const size_t sof_offset = FindMarker(color_seed, 0xC0);
        if (sof_offset + 4 > color_seed.size()) {
            std::cerr << "The color fuzzing seed no longer carries a parsable SOF segment." << std::endl;
            return EXIT_FAILURE;
        }
        const size_t sof_end =
            sof_offset + 2 + ((static_cast<size_t>(color_seed[sof_offset + 2]) << 8) | color_seed[sof_offset + 3]);
        if (sof_end > color_seed.size()) {
            std::cerr << "The color fuzzing seed no longer carries a parsable SOF segment." << std::endl;
            return EXIT_FAILURE;
        }
        // A one-component frame, which is the payload that makes the duplicate
        // harmful: it leaves the colour frame's chroma factors in the slots it
        // does not write.
        std::vector<uint8_t> second_frame = {0xFF, 0xC0, 0x00, 0x0B, 0x08, 0x00, 0x10, 0x00, 0x10, 0x01,
                                             0x01, 0x11, 0x00};
        for (uint8_t frame_marker = 0xC0; frame_marker <= 0xCF; frame_marker++) {
            // The three codes the standard reserves for other uses are not frame
            // headers and are covered by their own cases elsewhere.
            if (frame_marker == 0xC4 || frame_marker == 0xC8 || frame_marker == 0xCC) {
                continue;
            }
            second_frame[1] = frame_marker;
            const std::string name = "a second frame header spelled 0xFF" + ToHex(frame_marker);

            std::vector<uint8_t> duplicate_frame(color_seed.begin(), color_seed.begin() + sof_end);
            duplicate_frame.insert(duplicate_frame.end(), second_frame.begin(), second_frame.end());
            duplicate_frame.insert(duplicate_frame.end(), color_seed.begin() + sof_end, color_seed.end());
            regressions.push_back({name, duplicate_frame});

            // The same marker as the stream's only frame header. Every code but
            // SOF0 names a coding process this library does not decode, so these
            // have to be rejected on the marker alone rather than only when a
            // frame has already been seen.
            if (frame_marker != 0xC0) {
                std::vector<uint8_t> lone_frame = color_seed;
                lone_frame[sof_offset + 1] = frame_marker;
                regressions.push_back({"a lone frame header spelled 0xFF" + ToHex(frame_marker), lone_frame});
            }
        }
    }

    for (const RegressionCase &regression : regressions) {
        RocJpegStatus rocjpeg_status = ParseExactBuffer(regression.data);
        if (rocjpeg_status == ROCJPEG_STATUS_SUCCESS) {
            std::cerr << "[" << regression.name << "] Expected the malformed stream to be rejected but it was accepted\n  "
                      << HexDump(regression.data) << std::endl;
            return EXIT_FAILURE;
        }
        if (!IsKnownStatus(rocjpeg_status)) {
            std::cerr << "[" << regression.name << "] rocJpegStreamParse returned an undocumented status ("
                      << static_cast<int>(rocjpeg_status) << ")\n  " << HexDump(regression.data) << std::endl;
            return EXIT_FAILURE;
        }
    }

    for (const RegressionCase &accepted_case : accepted_cases) {
        RocJpegStatus rocjpeg_status = ParseExactBuffer(accepted_case.data);
        if (rocjpeg_status != ROCJPEG_STATUS_SUCCESS) {
            std::cerr << "[" << accepted_case.name << "] Expected a well-formed stream to be accepted but it was "
                         "rejected with " << rocJpegGetErrorName(rocjpeg_status) << "\n  "
                      << HexDump(accepted_case.data) << std::endl;
            return EXIT_FAILURE;
        }
        if (CheckParseInvariants(accepted_case.data, accepted_case.name)) {
            return EXIT_FAILURE;
        }
    }

    // Part 2: streams that carry tables and an end-of-image marker but never
    // start a scan. They have to be rejected rather than reported as parsed with
    // no entropy-coded data behind them.
    {
        const size_t sos_offset = FindMarker(color_seed, 0xDA);
        if (sos_offset >= color_seed.size()) {
            std::cerr << "The embedded color seed no longer contains an SOS marker." << std::endl;
            return EXIT_FAILURE;
        }
        std::vector<uint8_t> headers_only(color_seed.begin(), color_seed.begin() + sos_offset);

        std::vector<uint8_t> eoi_before_sos = headers_only;
        eoi_before_sos.push_back(0xFF);
        eoi_before_sos.push_back(0xD9);

        const std::vector<RegressionCase> scanless = {
            {"headers followed by EOI, no scan", eoi_before_sos},
            {"headers with no scan and no EOI", headers_only},
        };
        for (const RegressionCase &scanless_case : scanless) {
            if (ParseExactBuffer(scanless_case.data) == ROCJPEG_STATUS_SUCCESS) {
                std::cerr << "[" << scanless_case.name << "] Expected a stream without a scan to be rejected but it was accepted\n  "
                          << HexDump(scanless_case.data) << std::endl;
                return EXIT_FAILURE;
            }
        }
    }

    // Part 3: a complete stream whose trailing EOI marker was cut off. The
    // entropy-coded data simply runs to the end of the buffer, so this one is
    // expected to be accepted - it exercises the end-of-image search on a stream
    // that never matches.
    {
        std::vector<uint8_t> no_eoi(color_seed.begin(), color_seed.end() - 2);
        if (ParseExactBuffer(no_eoi) != ROCJPEG_STATUS_SUCCESS) {
            std::cerr << "[scan without a trailing EOI] Expected the stream to be accepted but it was rejected\n  "
                      << HexDump(no_eoi) << std::endl;
            return EXIT_FAILURE;
        }
        if (CheckParseInvariants(no_eoi, "scan without a trailing EOI")) {
            return EXIT_FAILURE;
        }
    }

    // Part 4: every prefix of both seeds. This walks the truncation boundary
    // through each marker segment in turn, which is where fixed-offset reads
    // past the end of the buffer show up.
    for (const std::vector<uint8_t> *stream_seed : {&color_seed, &gray_seed}) {
        for (size_t length = 0; length <= stream_seed->size(); length++) {
            std::vector<uint8_t> truncated(stream_seed->begin(), stream_seed->begin() + length);
            if (CheckParseInvariants(truncated, "truncation at " + std::to_string(length) + " bytes")) {
                return EXIT_FAILURE;
            }
        }
    }

    // Part 5: randomized mutation of the seeds. The mutations deliberately
    // favour the fields the parser trusts - segment lengths, component counts
    // and marker codes - rather than spreading uniformly over the payload bytes.
    FuzzRandom random(seed);
    uint32_t accepted = 0;
    for (uint32_t iteration = 0; iteration < iterations; iteration++) {
        const std::vector<uint8_t> &base = (random.Next() & 1u) ? color_seed : gray_seed;
        std::vector<uint8_t> mutated = base;

        switch (random.Below(7)) {
            case 0: {
                // Flip a handful of individual bytes anywhere in the stream.
                const uint32_t flips = 1 + random.Below(4);
                for (uint32_t i = 0; i < flips; i++) {
                    mutated[random.Below(static_cast<uint32_t>(mutated.size()))] =
                        static_cast<uint8_t>(random.Below(256));
                }
                break;
            }
            case 1: {
                // Truncate at a random point.
                mutated.resize(random.Below(static_cast<uint32_t>(mutated.size()) + 1));
                break;
            }
            case 2: {
                // Rewrite the length field of a random marker segment to an
                // extreme value, which is what drives the parser off the end.
                static const uint16_t kLengths[] = {0x0000, 0x0001, 0x0002, 0x0003, 0x0004,
                                                    0x0007, 0x00FF, 0x7FFF, 0xFFFE, 0xFFFF};
                std::vector<size_t> segment_offsets;
                for (size_t i = 0; i + 3 < mutated.size(); i++) {
                    // Length-bearing markers are 0xFF followed by a code that is
                    // neither a standalone marker nor a stuffed zero byte.
                    const uint8_t code = mutated[i + 1];
                    if (mutated[i] == 0xFF && code != 0x00 && code != 0xFF &&
                        code != 0x01 && !(code >= 0xD0 && code <= 0xD9)) {
                        segment_offsets.push_back(i);
                    }
                }
                if (!segment_offsets.empty()) {
                    const size_t offset = segment_offsets[random.Below(static_cast<uint32_t>(segment_offsets.size()))];
                    const uint16_t length = kLengths[random.Below(sizeof(kLengths) / sizeof(kLengths[0]))];
                    mutated[offset + 2] = static_cast<uint8_t>(length >> 8);
                    mutated[offset + 3] = static_cast<uint8_t>(length & 0xFF);
                }
                break;
            }
            case 3: {
                // Replace a marker code with another one, so segments are parsed
                // by a handler that expects a different layout.
                static const uint8_t kMarkers[] = {0xC0, 0xC2, 0xC4, 0xD8, 0xD9, 0xDA, 0xDB, 0xDD,
                                                   0xD0, 0xD7, 0x01, 0xE0, 0xFE, 0x00};
                std::vector<size_t> marker_offsets;
                for (size_t i = 0; i + 1 < mutated.size(); i++) {
                    if (mutated[i] == 0xFF) {
                        marker_offsets.push_back(i + 1);
                    }
                }
                if (!marker_offsets.empty()) {
                    mutated[marker_offsets[random.Below(static_cast<uint32_t>(marker_offsets.size()))]] =
                        kMarkers[random.Below(sizeof(kMarkers) / sizeof(kMarkers[0]))];
                }
                break;
            }
            case 4: {
                // Replace the scan body with a short sequence of markers and
                // stuffing. The other strategies edit bytes in place or cut the
                // stream down, so none of them can produce a stream that keeps
                // every header intact while emptying the scan of coded data -
                // which is exactly the shape the empty-scan postcondition is
                // about. Building it directly keeps that case reachable.
                static const uint8_t kScanTokens[] = {0xFF, 0xD0, 0xD7, 0x00, 0xD9, 0x42};
                const size_t scan_sos = FindStructuralMarker(mutated, 0xDA);
                if (scan_sos + 4 <= mutated.size()) {
                    const size_t scan_segment_length =
                        (static_cast<size_t>(mutated[scan_sos + 2]) << 8) | mutated[scan_sos + 3];
                    const size_t scan_body = scan_sos + 2 + scan_segment_length;
                    if (scan_body <= mutated.size()) {
                        mutated.resize(scan_body);
                        const uint32_t tokens = random.Below(9);
                        for (uint32_t i = 0; i < tokens; i++) {
                            mutated.push_back(kScanTokens[random.Below(sizeof(kScanTokens) / sizeof(kScanTokens[0]))]);
                        }
                        if (random.Below(4) != 0) {
                            mutated.push_back(0xFF);
                            mutated.push_back(0xD9);
                        }
                    }
                }
                break;
            }
            case 5: {
                // Splice a run of 0xFF fill bytes in, optionally leaving the
                // stream ending inside that run.
                const size_t offset = random.Below(static_cast<uint32_t>(mutated.size()) + 1);
                const uint32_t run = 1 + random.Below(8);
                mutated.insert(mutated.begin() + offset, run, 0xFF);
                if (random.Below(4) == 0) {
                    mutated.resize(offset + run);
                }
                break;
            }
            default: {
                // Erase a random span, shifting every later field out of place.
                if (mutated.size() > 4) {
                    const size_t offset = random.Below(static_cast<uint32_t>(mutated.size()) - 1);
                    const size_t count = 1 + random.Below(static_cast<uint32_t>(mutated.size() - offset));
                    mutated.erase(mutated.begin() + offset, mutated.begin() + offset + count);
                }
                break;
            }
        }

        if (CheckParseInvariants(mutated, "mutation " + std::to_string(iteration))) {
            std::cerr << "info: replay with ROCJPEG_FUZZ_SEED=0x" << std::hex << seed << std::dec
                      << " ROCJPEG_FUZZ_ITERATIONS=" << iterations << std::endl;
            return EXIT_FAILURE;
        }
        if (ParseExactBuffer(mutated) == ROCJPEG_STATUS_SUCCESS) {
            accepted++;
        }
    }

    // Part 6: buffers of pure noise, half of them carrying a valid SOI so the
    // parser gets past the initial signature check.
    for (uint32_t iteration = 0; iteration < iterations; iteration++) {
        std::vector<uint8_t> noise(random.Below(64));
        for (uint8_t &byte : noise) {
            byte = static_cast<uint8_t>(random.Below(256));
        }
        if (noise.size() >= 2 && (random.Next() & 1u)) {
            noise[0] = 0xFF;
            noise[1] = 0xD8;
        }
        if (CheckParseInvariants(noise, "random buffer " + std::to_string(iteration))) {
            std::cerr << "info: replay with ROCJPEG_FUZZ_SEED=0x" << std::hex << seed << std::dec
                      << " ROCJPEG_FUZZ_ITERATIONS=" << iterations << std::endl;
            return EXIT_FAILURE;
        }
    }

    std::cout << "info: fuzzing completed, " << accepted << " of " << iterations
              << " mutated streams were accepted and satisfied every postcondition" << std::endl;

    return EXIT_SUCCESS;
}

int RocJpegApiNegativeTests::TestCropMatchesFullDecode() {
    std::cout << "info: Executing crop tests that compare cropped decodes with the full decode" << std::endl;
    RocJpegDecodeCaps decode_caps = {};
    RocJpegStatus rocjpeg_status = rocJpegGetDecoderCaps(rocjpeg_handle_, &decode_caps);
    if (rocjpeg_status != ROCJPEG_STATUS_SUCCESS) {
        std::cerr << "rocJpegGetDecoderCaps: Expected ROCJPEG_STATUS_SUCCESS but got " << rocJpegGetErrorName(rocjpeg_status) << std::endl;
        return EXIT_FAILURE;
    }
    if (decode_caps.hw_roi_decode) {
        std::cout << "info: Skipping, the decoder crops while decoding (hw_roi_decode is 1) and these tests cover cropping after decoding" << std::endl;
        return EXIT_SUCCESS;
    }

    // Every plane of every output is large enough for any output format of a 64x64 image. outputs[0] receives the full
    // decode and outputs[1 + k] crop k.
    constexpr uint32_t kPitch = 64 * 3;
    constexpr size_t kPlaneSize = static_cast<size_t>(kPitch) * 64;
    constexpr int kNumPlanes = 3;
    constexpr int kNumCrops = 10;
    constexpr int kNumOutputs = 1 + kNumCrops;
    std::unique_ptr<void, HipBufferDeleter> buffers[kNumOutputs][kNumPlanes];
    RocJpegImage outputs[kNumOutputs] = {};
    for (int k = 0; k < kNumOutputs; k++) {
        for (int plane = 0; plane < kNumPlanes; plane++) {
            void *buffer = nullptr;
            if (hipMalloc(&buffer, kPlaneSize) != hipSuccess) {
                std::cerr << "hipMalloc failed for plane " << plane << " of output " << k << std::endl;
                return EXIT_FAILURE;
            }
            buffers[k][plane].reset(buffer);
            outputs[k].channel[plane] = static_cast<uint8_t *>(buffer);
            outputs[k].pitch[plane] = kPitch;
        }
    }
    // Fills every plane of an output with 0xA5, so that bytes a decode leaves unwritten never hold the result of an
    // earlier decode and an unwritten plane is blank.
    auto fill_output = [&](const RocJpegImage &output) {
        for (int plane = 0; plane < kNumPlanes; plane++) {
            if (hipMemset(output.channel[plane], 0xA5, kPlaneSize) != hipSuccess) {
                std::cerr << "Failed to fill an output buffer" << std::endl;
                return false;
            }
        }
        return true;
    };
    auto read_output = [&](const RocJpegImage &output, std::vector<uint8_t> (&planes)[kNumPlanes]) {
        for (int plane = 0; plane < kNumPlanes; plane++) {
            planes[plane].resize(kPlaneSize);
            if (hipMemcpy(planes[plane].data(), output.channel[plane], kPlaneSize, hipMemcpyDeviceToHost) != hipSuccess) {
                std::cerr << "Failed to copy an output buffer to the host" << std::endl;
                return false;
            }
        }
        return true;
    };
    // Decodes the parsed stream with rocJpegDecode into a filled output and reads the output back to the host. `name`
    // completes "rocJpegDecode" in the error messages.
    auto decode = [&](const RocJpegDecodeParams &decode_params, RocJpegImage &output, std::vector<uint8_t> (&planes)[kNumPlanes],
                      const std::string &name) {
        if (!fill_output(output)) {
            return false;
        }
        RocJpegStatus status = rocJpegDecode(rocjpeg_handle_, rocjpeg_stream_handle_, &decode_params, &output);
        if (status != ROCJPEG_STATUS_SUCCESS) {
            std::cerr << "rocJpegDecode" << name << ": Expected ROCJPEG_STATUS_SUCCESS but got " << rocJpegGetErrorName(status) << std::endl;
            return false;
        }
        return read_output(output, planes);
    };

    struct TestImage {
        const char *name;
        const std::vector<uint8_t> &jpeg;
        RocJpegChromaSubsampling subsampling;
    };
    const TestImage images[] = {{"4:2:0", CrossDeviceJpeg(), ROCJPEG_CSS_420},
                                {"4:2:2", Gradient422Jpeg(), ROCJPEG_CSS_422},
                                {"4:4:0", Gradient440Jpeg(), ROCJPEG_CSS_440}};
    std::vector<uint8_t> full[kNumPlanes];

    // rocJPEG cannot convert colors on a GPU it has no kernels for, such as an integrated GPU, and leaves the output
    // unwritten there. The gradient never decodes to a single value, so a blank full decode means the comparisons
    // below would test nothing.
    rocjpeg_status = rocJpegStreamParse(images[0].jpeg.data(), images[0].jpeg.size(), rocjpeg_stream_handle_);
    if (rocjpeg_status != ROCJPEG_STATUS_SUCCESS) {
        std::cerr << "Expected ROCJPEG_STATUS_SUCCESS when parsing the 64x64 4:2:0 JPEG but got " << rocJpegGetErrorName(rocjpeg_status) << std::endl;
        return EXIT_FAILURE;
    }
    RocJpegDecodeParams rgb_decode_params = {};
    rgb_decode_params.output_format = ROCJPEG_OUTPUT_RGB;
    if (!decode(rgb_decode_params, outputs[0], full, " of the 4:2:0 image to ROCJPEG_OUTPUT_RGB")) {
        return EXIT_FAILURE;
    }
    if (full[0] == std::vector<uint8_t>(kPlaneSize, full[0][0])) {
        std::cout << "info: Skipping, the full RGB decode on device 0 produced a blank image" << std::endl;
        return EXIT_SUCCESS;
    }

    const struct {
        RocJpegOutputFormat format;
        const char *name;
    } output_formats[] = {{ROCJPEG_OUTPUT_NATIVE, "ROCJPEG_OUTPUT_NATIVE"}, {ROCJPEG_OUTPUT_YUV_PLANAR, "ROCJPEG_OUTPUT_YUV_PLANAR"},
                          {ROCJPEG_OUTPUT_Y, "ROCJPEG_OUTPUT_Y"}, {ROCJPEG_OUTPUT_RGB, "ROCJPEG_OUTPUT_RGB"},
                          {ROCJPEG_OUTPUT_RGB_PLANAR, "ROCJPEG_OUTPUT_RGB_PLANAR"}};
    // (left, top, right, bottom). An odd left or top edge falls inside a chroma sample of the subsampled planes. The
    // output kernels work on blocks of 8 pixels, and the narrow crops end 2, 4, 5 or 6 pixels into their last block.
    // The last crop reaches the right and bottom edges of the image with an odd width and height.
    const int16_t crop_rectangles[kNumCrops][4] = {{2, 2, 34, 34}, {1, 0, 33, 32}, {0, 1, 32, 33},
                                                   {1, 1, 33, 33}, {3, 5, 35, 37}, {1, 0, 5, 2},
                                                   {0, 1, 5, 4}, {1, 1, 7, 4}, {3, 5, 13, 9},
                                                   {1, 1, 64, 64}};
    std::vector<uint8_t> crops[kNumCrops][kNumPlanes];
    std::vector<uint8_t> batched[kNumPlanes];
    int result = EXIT_SUCCESS;
    int num_compared = 0;
    for (const TestImage &image : images) {
        if ((decode_caps.subsampling_mask & (1u << image.subsampling)) == 0) {
            std::cout << "info: Skipping the " << image.name << " image, whose chroma subsampling the decoder does not support" << std::endl;
            continue;
        }
        rocjpeg_status = rocJpegStreamParse(image.jpeg.data(), image.jpeg.size(), rocjpeg_stream_handle_);
        if (rocjpeg_status != ROCJPEG_STATUS_SUCCESS) {
            std::cerr << "Expected ROCJPEG_STATUS_SUCCESS when parsing the 64x64 " << image.name << " JPEG but got "
                      << rocJpegGetErrorName(rocjpeg_status) << std::endl;
            return EXIT_FAILURE;
        }
        for (const auto &output_format : output_formats) {
            // decode_params[0] decodes the full image and decode_params[1 + k] crop k; names[k] describes the decode.
            RocJpegDecodeParams decode_params[kNumOutputs] = {};
            std::string names[kNumOutputs];
            for (int k = 0; k < kNumOutputs; k++) {
                decode_params[k].output_format = output_format.format;
                names[k] = std::string(" of the ") + image.name + " image to " + output_format.name;
                if (k > 0) {
                    const int16_t *rectangle = crop_rectangles[k - 1];
                    decode_params[k].crop_rectangle.left = rectangle[0];
                    decode_params[k].crop_rectangle.top = rectangle[1];
                    decode_params[k].crop_rectangle.right = rectangle[2];
                    decode_params[k].crop_rectangle.bottom = rectangle[3];
                    names[k] += " with crop rectangle (" + std::to_string(rectangle[0]) + ", " + std::to_string(rectangle[1]) + ", " +
                                std::to_string(rectangle[2]) + ", " + std::to_string(rectangle[3]) + ")";
                }
            }
            // Decode the full image and every crop on its own, and compare each crop with the full decode.
            if (!decode(decode_params[0], outputs[0], full, names[0])) {
                return EXIT_FAILURE;
            }
            const std::vector<PlaneLayout> layouts = OutputPlaneLayouts(output_format.format, image.subsampling);
            for (int k = 0; k < kNumCrops; k++) {
                if (!decode(decode_params[1 + k], outputs[1 + k], crops[k], names[1 + k])) {
                    return EXIT_FAILURE;
                }
                for (size_t plane = 0; plane < layouts.size(); plane++) {
                    std::string first_mismatch;
                    uint32_t num_mismatches = CountCropMismatches(layouts[plane], crops[k][plane], full[plane], kPitch,
                                                                  decode_params[1 + k], first_mismatch);
                    if (num_mismatches > 0) {
                        std::cerr << "rocJpegDecode" << names[1 + k] << ": plane " << plane << " differs from the full decode in "
                                  << num_mismatches << " bytes, first at " << first_mismatch << std::endl;
                        result = EXIT_FAILURE;
                    }
                }
                num_compared++;
            }
            // Decode all crops again with one rocJpegDecodeBatched call, which converts the images decoded together in
            // one batch, mixing crops with odd and even edges. Each output must match the decode of its crop on its own.
            for (int k = 1; k < kNumOutputs; k++) {
                if (!fill_output(outputs[k])) {
                    return EXIT_FAILURE;
                }
            }
            std::vector<RocJpegStreamHandle> stream_handles(kNumCrops, rocjpeg_stream_handle_);
            rocjpeg_status = rocJpegDecodeBatched(rocjpeg_handle_, stream_handles.data(), kNumCrops, &decode_params[1], &outputs[1]);
            if (rocjpeg_status != ROCJPEG_STATUS_SUCCESS) {
                std::cerr << "rocJpegDecodeBatched" << names[0] << " with every crop rectangle: Expected ROCJPEG_STATUS_SUCCESS but got "
                          << rocJpegGetErrorName(rocjpeg_status) << std::endl;
                return EXIT_FAILURE;
            }
            for (int k = 0; k < kNumCrops; k++) {
                if (!read_output(outputs[1 + k], batched)) {
                    return EXIT_FAILURE;
                }
                for (int plane = 0; plane < kNumPlanes; plane++) {
                    if (batched[plane] != crops[k][plane]) {
                        std::cerr << "rocJpegDecodeBatched" << names[1 + k] << ": plane " << plane << " differs from the output of rocJpegDecode" << std::endl;
                        result = EXIT_FAILURE;
                    }
                }
            }
        }
    }
    std::cout << "info: Compared " << num_compared << " cropped decodes with the full decode" << std::endl;
    return result;
}

int RocJpegApiNegativeTests::TestCreateKeepsCurrentDevice() {
    std::cout << "info: Executing current-device tests for the rocJpegCreate API" << std::endl;
    int num_devices = 0;
    if (hipGetDeviceCount(&num_devices) != hipSuccess || num_devices < 2) {
        std::cout << "info: Skipping the current-device tests, which need at least two GPUs" << std::endl;
        return EXIT_SUCCESS;
    }
    const int last_device = num_devices - 1;
    // rocJpegCreate must leave the calling thread's current device unchanged whatever it returns: it succeeds with
    // ROCJPEG_BACKEND_HARDWARE on a device that can decode, and fails with ROCJPEG_BACKEND_HYBRID, which is not
    // implemented, or an invalid backend only after the handle's device has been set up. Each backend is tried with the
    // handle on the last device from device 0, and with the handle on device 0 from the last device.
    const struct {
        RocJpegBackend backend;
        const char *name;
    } backends[] = {{ROCJPEG_BACKEND_HARDWARE, "ROCJPEG_BACKEND_HARDWARE"},
                    {ROCJPEG_BACKEND_HYBRID, "ROCJPEG_BACKEND_HYBRID"},
                    {static_cast<RocJpegBackend>(-1), "an invalid backend"}};
    const struct {
        int handle_device;
        int caller_device;
    } directions[] = {{last_device, 0}, {0, last_device}};
    for (const auto &[handle_device, caller_device] : directions) {
        for (const auto &[backend, backend_name] : backends) {
            if (hipSetDevice(caller_device) != hipSuccess) {
                std::cerr << "Failed to make device " << caller_device << " current" << std::endl;
                return EXIT_FAILURE;
            }
            RocJpegHandle handle = nullptr;
            RocJpegStatus rocjpeg_status = rocJpegCreate(backend, handle_device, &handle);
            // rocJpegCreate returns the handle even if initializing it fails, so it is destroyed whatever the status.
            std::unique_ptr<void, RocJpegHandleDeleter> handle_owner(handle);
            int device_after = -1;
            if (hipGetDevice(&device_after) != hipSuccess || device_after != caller_device) {
                std::cerr << "rocJpegCreate with " << backend_name << " on device " << handle_device << " returned "
                          << rocJpegGetErrorName(rocjpeg_status) << ": Expected the calling thread to stay on device "
                          << caller_device << " but got device " << device_after << std::endl;
                return EXIT_FAILURE;
            }
        }
    }
    // A new thread starts on device 0 without calling hipSetDevice, like an application thread that never selects a
    // device, and must still be on device 0 after creating a handle on the last device.
    RocJpegStatus thread_status = ROCJPEG_STATUS_EXECUTION_FAILED;
    int thread_device_after = -1;
    std::thread caller([&]() {
        RocJpegHandle handle = nullptr;
        thread_status = rocJpegCreate(ROCJPEG_BACKEND_HARDWARE, last_device, &handle);
        std::unique_ptr<void, RocJpegHandleDeleter> handle_owner(handle);
        if (hipGetDevice(&thread_device_after) != hipSuccess) {
            thread_device_after = -1;
        }
    });
    caller.join();
    if (thread_device_after != 0) {
        std::cerr << "rocJpegCreate on device " << last_device << " from a new thread returned "
                  << rocJpegGetErrorName(thread_status) << ": Expected the thread to stay on device 0 but got device "
                  << thread_device_after << std::endl;
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}

int RocJpegApiNegativeTests::CheckCrossDeviceDecode(int handle_device, int caller_device) {
    std::cout << "info: Decoding with a handle on device " << handle_device << " from threads on device " << caller_device << std::endl;
    // Everything up to and including the reference decode, except creating the handles under test, is done with
    // handle_device current and only checks that rocJPEG can decode on handle_device at all. A failure there skips this
    // direction instead of failing the test, because on a GPU that rocJPEG cannot use, such as an integrated GPU it has
    // no kernels for, the comparisons below would test nothing. Every rocJpegCreate, the reference handle's included,
    // must still leave the calling thread's current device unchanged, whatever it returns, or the test fails.
    if (hipSetDevice(caller_device) != hipSuccess || hipSetDevice(handle_device) != hipSuccess) {
        std::cout << "info: Skipping, devices " << caller_device << " and " << handle_device << " cannot both be made current" << std::endl;
        return EXIT_SUCCESS;
    }
    RocJpegStreamHandle stream_handle = nullptr;
    RocJpegStatus rocjpeg_status = rocJpegStreamCreate(&stream_handle);
    if (rocjpeg_status != ROCJPEG_STATUS_SUCCESS) {
        std::cerr << "rocJpegStreamCreate: Expected ROCJPEG_STATUS_SUCCESS but got " << rocJpegGetErrorName(rocjpeg_status) << std::endl;
        return EXIT_FAILURE;
    }
    std::unique_ptr<void, decltype(&rocJpegStreamDestroy)> stream_owner(stream_handle, rocJpegStreamDestroy);
    const std::vector<uint8_t> &jpeg = CrossDeviceJpeg();
    rocjpeg_status = rocJpegStreamParse(jpeg.data(), jpeg.size(), stream_handle);
    if (rocjpeg_status != ROCJPEG_STATUS_SUCCESS) {
        std::cerr << "Expected ROCJPEG_STATUS_SUCCESS when parsing the 64x64 JPEG but got " << rocJpegGetErrorName(rocjpeg_status) << std::endl;
        return EXIT_FAILURE;
    }

    // A handle imports each decode surface into HIP and allocates its kernel parameter buffers on the current device
    // of the thread that finishes its first decode, and reuses them for later decodes. Every output therefore gets a
    // handle of its own, so that the reference decode cannot set these up on handle_device for the decodes under test.
    // RGB output is used because its conversion kernel also has to run on the handle's device. outputs[0] receives the
    // reference, and every buffer starts out with a fill that no correct decode produces.
    RocJpegDecodeParams decode_params = {};
    decode_params.output_format = ROCJPEG_OUTPUT_RGB;
    const uint32_t pitch = 64 * 3;
    const size_t output_size = static_cast<size_t>(pitch) * 64;
    constexpr int kNumOutputs = 5;
    const char *const output_names[kNumOutputs] = {"The reference rocJpegDecode", "rocJpegDecode", "rocJpegDecodeBatched",
                                                   "rocJpegDecodeAsync followed by rocJpegDecodeSync",
                                                   "rocJpegDecodeBatchedAsync followed by rocJpegDecodeBatchedSync"};
    std::unique_ptr<void, RocJpegHandleDeleter> handles[kNumOutputs];
    std::unique_ptr<void, HipBufferDeleter> buffers[kNumOutputs];
    RocJpegImage outputs[kNumOutputs] = {};
    for (int k = 0; k < kNumOutputs; k++) {
        // The reference handle is created with handle_device current, and the handles under test with caller_device
        // current, which rocJpegCreate must leave current whatever it returns. Their decodes then match the reference
        // only if rocJpegCreate set them up on handle_device all the same.
        const int create_device = (k == 0) ? handle_device : caller_device;
        if (hipSetDevice(create_device) != hipSuccess) {
            std::cerr << "Failed to make device " << create_device << " current" << std::endl;
            return EXIT_FAILURE;
        }
        RocJpegHandle handle = nullptr;
        rocjpeg_status = rocJpegCreate(ROCJPEG_BACKEND_HARDWARE, handle_device, &handle);
        // rocJpegCreate returns the handle even if initializing it fails, so it is owned before the status is checked.
        handles[k].reset(handle);
        int device_after = -1;
        if (hipGetDevice(&device_after) != hipSuccess || device_after != create_device) {
            std::cerr << "rocJpegCreate on device " << handle_device << " returned " << rocJpegGetErrorName(rocjpeg_status)
                      << ": Expected the calling thread to stay on device " << create_device << " but got device "
                      << device_after << std::endl;
            return EXIT_FAILURE;
        }
        if (rocjpeg_status != ROCJPEG_STATUS_SUCCESS) {
            if (k == 0) {
                std::cout << "info: Skipping, rocJpegCreate on device " << handle_device << " returned " << rocJpegGetErrorName(rocjpeg_status) << std::endl;
                return EXIT_SUCCESS;
            }
            // The reference handle was created on handle_device, so failing to create one there with caller_device
            // current is a regression, not a device rocJPEG cannot use.
            std::cerr << "rocJpegCreate on device " << handle_device << " with device " << caller_device
                      << " current: Expected ROCJPEG_STATUS_SUCCESS but got " << rocJpegGetErrorName(rocjpeg_status) << std::endl;
            return EXIT_FAILURE;
        }
        // The output buffers are allocated on handle_device.
        if (hipSetDevice(handle_device) != hipSuccess) {
            std::cerr << "Failed to make device " << handle_device << " current" << std::endl;
            return EXIT_FAILURE;
        }
        void *buffer = nullptr;
        if (hipMalloc(&buffer, output_size) != hipSuccess) {
            std::cout << "info: Skipping, an output buffer cannot be allocated on device " << handle_device << std::endl;
            return EXIT_SUCCESS;
        }
        buffers[k].reset(buffer);
        if (hipMemset(buffer, 0xA5, output_size) != hipSuccess) {
            std::cout << "info: Skipping, an output buffer cannot be filled on device " << handle_device << std::endl;
            return EXIT_SUCCESS;
        }
        outputs[k].channel[0] = static_cast<uint8_t *>(buffer);
        outputs[k].pitch[0] = pitch;
    }
    std::vector<uint8_t> reference(output_size);
    rocjpeg_status = rocJpegDecode(handles[0].get(), stream_handle, &decode_params, &outputs[0]);
    if (rocjpeg_status != ROCJPEG_STATUS_SUCCESS ||
        hipMemcpy(reference.data(), outputs[0].channel[0], output_size, hipMemcpyDeviceToHost) != hipSuccess) {
        std::cout << "info: Skipping, the reference decode on device " << handle_device << " failed" << std::endl;
        return EXIT_SUCCESS;
    }
    // The gradient never decodes to a single value, so a blank reference means handle_device did not decode the image.
    if (reference == std::vector<uint8_t>(output_size, reference[0])) {
        std::cout << "info: Skipping, the reference decode on device " << handle_device << " produced a blank image" << std::endl;
        return EXIT_SUCCESS;
    }

    // Runs work on a new thread whose current device is caller_device, and records whether it ran, its status and the
    // thread's current device once it returns. A new thread starts on device 0, so with caller_device 0 the thread
    // never calls hipSetDevice, like an application thread that never selects a device.
    struct CallerResult {
        bool ran = false;
        RocJpegStatus status = ROCJPEG_STATUS_EXECUTION_FAILED;
        int device_after = -1;
    };
    auto run_on_caller_thread = [caller_device](auto work) {
        CallerResult result;
        std::thread caller([&]() {
            if (caller_device != 0 && hipSetDevice(caller_device) != hipSuccess) {
                return;
            }
            result.ran = true;
            result.status = work();
            if (hipGetDevice(&result.device_after) != hipSuccess) {
                result.device_after = -1;
            }
        });
        caller.join();
        return result;
    };
    CallerResult results[kNumOutputs];
    results[1] = run_on_caller_thread([&]() { return rocJpegDecode(handles[1].get(), stream_handle, &decode_params, &outputs[1]); });
    results[2] = run_on_caller_thread([&]() { return rocJpegDecodeBatched(handles[2].get(), &stream_handle, 1, &decode_params, &outputs[2]); });
    // The async decodes are submitted from this thread and synchronized from another, as in a pipeline with a separate
    // sync thread.
    rocjpeg_status = rocJpegDecodeAsync(handles[3].get(), stream_handle, &decode_params, &outputs[3]);
    if (rocjpeg_status != ROCJPEG_STATUS_SUCCESS) {
        std::cerr << "rocJpegDecodeAsync with device " << handle_device << " current: Expected ROCJPEG_STATUS_SUCCESS but got "
                  << rocJpegGetErrorName(rocjpeg_status) << std::endl;
        return EXIT_FAILURE;
    }
    rocjpeg_status = rocJpegDecodeBatchedAsync(handles[4].get(), &stream_handle, 1, &decode_params, &outputs[4]);
    if (rocjpeg_status != ROCJPEG_STATUS_SUCCESS) {
        std::cerr << "rocJpegDecodeBatchedAsync with device " << handle_device << " current: Expected ROCJPEG_STATUS_SUCCESS but got "
                  << rocJpegGetErrorName(rocjpeg_status) << std::endl;
        return EXIT_FAILURE;
    }
    results[3] = run_on_caller_thread([&]() { return rocJpegDecodeSync(handles[3].get(), &outputs[3]); });
    results[4] = run_on_caller_thread([&]() { return rocJpegDecodeBatchedSync(handles[4].get(), &outputs[4], 1); });

    std::vector<uint8_t> output(output_size);
    for (int k = 1; k < kNumOutputs; k++) {
        if (!results[k].ran) {
            std::cerr << "Failed to make device " << caller_device << " current on a new thread for " << output_names[k] << std::endl;
            return EXIT_FAILURE;
        }
        if (results[k].status != ROCJPEG_STATUS_SUCCESS) {
            std::cerr << output_names[k] << " from a thread on device " << caller_device << ": Expected ROCJPEG_STATUS_SUCCESS but got "
                      << rocJpegGetErrorName(results[k].status) << std::endl;
            return EXIT_FAILURE;
        }
        if (results[k].device_after != caller_device) {
            std::cerr << output_names[k] << " left the calling thread on device " << results[k].device_after << " instead of device "
                      << caller_device << std::endl;
            return EXIT_FAILURE;
        }
        if (hipMemcpy(output.data(), outputs[k].channel[0], output_size, hipMemcpyDeviceToHost) != hipSuccess) {
            std::cerr << "Failed to copy the output of " << output_names[k] << " to the host" << std::endl;
            return EXIT_FAILURE;
        }
        if (output != reference) {
            std::cerr << output_names[k] << " from a thread on device " << caller_device << " does not match the reference decoded with device "
                      << handle_device << " current" << std::endl;
            return EXIT_FAILURE;
        }
    }
    return EXIT_SUCCESS;
}

#if defined(__linux__)
#include <dirent.h>
#include <dlfcn.h>

// TestCreateSkipsUnparsableDriEntries makes /dev/dri list one more entry, which it cannot create as a real device
// node without root. Functions defined in the executable take precedence over libc's for every library, librocjpeg
// included, so these wrappers pass each call on to libc and only append g_extra_dri_entry to a listing of /dev/dri
// while it is set.
namespace {
const char *g_extra_dri_entry = nullptr;  // The name of the extra /dev/dri entry, or nullptr for none.
DIR *g_dri_dir = nullptr;                 // The open listing of /dev/dri, if any.
bool g_extra_dri_entry_listed = false;    // The extra entry was already returned for g_dri_dir.
int g_extra_dri_entry_reads = 0;          // The number of /dev/dri listings that returned the extra entry.

template <typename Fn>
Fn NextSymbol(const char *name) {
    return reinterpret_cast<Fn>(dlsym(RTLD_NEXT, name));
}

// Returns the extra entry once at the end of a /dev/dri listing, and next otherwise.
template <typename Dirent>
Dirent *ExtraDriEntry(DIR *dir, Dirent *next) {
    if (next != nullptr || dir != g_dri_dir || g_extra_dri_entry == nullptr || g_extra_dri_entry_listed) {
        return next;
    }
    static Dirent entry;
    memset(&entry, 0, sizeof(entry));
    entry.d_ino = 1;
    entry.d_reclen = sizeof(entry);
    entry.d_type = DT_CHR;
    strncpy(entry.d_name, g_extra_dri_entry, sizeof(entry.d_name) - 1);
    g_extra_dri_entry_listed = true;
    g_extra_dri_entry_reads++;
    return &entry;
}
}  // namespace

extern "C" {
DIR *opendir(const char *name) {
    static auto real_opendir = NextSymbol<DIR *(*)(const char *)>("opendir");
    DIR *dir = real_opendir(name);
    if (dir != nullptr && strcmp(name, "/dev/dri") == 0) {
        g_dri_dir = dir;
        g_extra_dri_entry_listed = false;
    }
    return dir;
}

int closedir(DIR *dir) {
    static auto real_closedir = NextSymbol<int (*)(DIR *)>("closedir");
    if (dir == g_dri_dir) {
        g_dri_dir = nullptr;
    }
    return real_closedir(dir);
}

struct dirent *readdir(DIR *dir) {
    static auto real_readdir = NextSymbol<struct dirent *(*)(DIR *)>("readdir");
    return ExtraDriEntry(dir, real_readdir(dir));
}

struct dirent64 *readdir64(DIR *dir) {
    static auto real_readdir64 = NextSymbol<struct dirent64 *(*)(DIR *)>("readdir64");
    return ExtraDriEntry(dir, real_readdir64(dir));
}
}
#endif

int RocJpegApiNegativeTests::TestCreateSkipsUnparsableDriEntries() {
#if !defined(__linux__)
    std::cout << "info: Skipping the rocJpegCreate tests with extra /dev/dri entries, which need Linux" << std::endl;
    return EXIT_SUCCESS;
#else
    std::cout << "info: Executing rocJpegCreate tests with /dev/dri entries that are not render nodes" << std::endl;
    // Names that start with "renderD" but are not render nodes: no number, letters, a negative number, a number too
    // large for an int, and a number followed by letters. rocJpegCreate must skip each one and still succeed.
    const char *entry_names[] = {"renderD", "renderDabc", "renderD-1", "renderD99999999999", "renderD128x"};
    for (const char *entry_name : entry_names) {
        g_extra_dri_entry = entry_name;
        g_extra_dri_entry_reads = 0;
        RocJpegHandle handle = nullptr;
        RocJpegStatus rocjpeg_status = rocJpegCreate(ROCJPEG_BACKEND_HARDWARE, 0, &handle);
        g_extra_dri_entry = nullptr;
        // rocJpegCreate returns the handle even if initializing it fails, so it is destroyed whatever the status.
        std::unique_ptr<void, RocJpegHandleDeleter> handle_owner(handle);
        if (g_extra_dri_entry_reads == 0) {
            std::cerr << "rocJpegCreate never listed the extra /dev/dri entry " << entry_name
                      << ", so this test checked nothing" << std::endl;
            return EXIT_FAILURE;
        }
        if (rocjpeg_status != ROCJPEG_STATUS_SUCCESS) {
            std::cerr << "rocJpegCreate on device 0 with an extra /dev/dri entry named " << entry_name
                      << ": Expected ROCJPEG_STATUS_SUCCESS but got " << rocJpegGetErrorName(rocjpeg_status) << " ("
                      << rocjpeg_status << ")" << std::endl;
            return EXIT_FAILURE;
        }
    }
    return EXIT_SUCCESS;
#endif
}

int RocJpegApiNegativeTests::TestCrossDeviceDecode() {
    std::cout << "info: Executing cross-device decode tests" << std::endl;
    int num_devices = 0;
    if (hipGetDeviceCount(&num_devices) != hipSuccess || num_devices < 2) {
        std::cout << "info: Skipping the cross-device decode tests, which need at least two GPUs" << std::endl;
        return EXIT_SUCCESS;
    }
    const int last_device = num_devices - 1;
    if (CheckCrossDeviceDecode(last_device, 0) || CheckCrossDeviceDecode(0, last_device)) {
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}

int RocJpegApiNegativeTests::TestComponentIdentifiers() {
    std::cout << "info: Executing decode tests for images whose component identifiers are not 1, 2, and 3" << std::endl;
    RocJpegDecodeCaps decode_caps = {};
    RocJpegStatus rocjpeg_status = rocJpegGetDecoderCaps(rocjpeg_handle_, &decode_caps);
    if (rocjpeg_status != ROCJPEG_STATUS_SUCCESS) {
        std::cerr << "rocJpegGetDecoderCaps: Expected ROCJPEG_STATUS_SUCCESS but got " << rocJpegGetErrorName(rocjpeg_status) << std::endl;
        return EXIT_FAILURE;
    }
    struct Image {
        const char *name;
        const std::vector<uint8_t> &(*jpeg)();
        RocJpegChromaSubsampling subsampling;
        PlaneSize chroma_size;
    };
    const Image kImages[] = {
        {"64x64 4:2:0", CrossDeviceJpeg, ROCJPEG_CSS_420, {32, 32}},
        {"64x64 4:2:2", Gradient422Jpeg, ROCJPEG_CSS_422, {32, 64}},
    };
    // Component identifiers only label the components (ISO/IEC 10918-1 B.2.2), so every set must decode to the pixels
    // of 1, 2, 3. The sets include the 'R', 'G', 'B' labels some encoders write, sets with two labels equal in their two
    // low bits (1, 2, 6, and 1, 1, 1, which rocJPEG accepts although B.2.2 asks for unique labels), and sets without
    // (0, 1, 2 and 255, 254, 253).
    const std::array<uint8_t, 3> kIdentifierSets[] = {
        {0, 1, 2}, {255, 254, 253}, {82, 71, 66}, {200, 100, 7}, {1, 2, 6}, {1, 1, 1},
    };
    const RocJpegOutputFormat kOutputFormats[] = {ROCJPEG_OUTPUT_YUV_PLANAR, ROCJPEG_OUTPUT_RGB};
    int result = EXIT_SUCCESS;
    for (const Image &image : kImages) {
        if ((decode_caps.subsampling_mask & (1u << image.subsampling)) == 0 || decode_caps.min_width > 64 || decode_caps.min_height > 64) {
            std::cout << "info: Skipping the " << image.name << " image, which the decoder does not support" << std::endl;
            continue;
        }
        const std::vector<uint8_t> &jpeg = image.jpeg();
        const size_t sof_offset = FindStructuralMarker(jpeg, 0xC0);
        const size_t sos_offset = FindStructuralMarker(jpeg, 0xDA);
        if (sof_offset + 19 > jpeg.size() || sos_offset + 11 > jpeg.size() || jpeg[sof_offset + 9] != 3 || jpeg[sos_offset + 4] != 3) {
            std::cerr << "The " << image.name << " image no longer carries a three-component SOF0 and scan header" << std::endl;
            return EXIT_FAILURE;
        }
        for (RocJpegOutputFormat output_format : kOutputFormats) {
            const std::vector<PlaneSize> sizes = output_format == ROCJPEG_OUTPUT_RGB
                ? std::vector<PlaneSize>{{64 * 3, 64}}
                : std::vector<PlaneSize>{{64, 64}, image.chroma_size, image.chroma_size};
            const std::string format_name = output_format == ROCJPEG_OUTPUT_RGB ? "ROCJPEG_OUTPUT_RGB" : "ROCJPEG_OUTPUT_YUV_PLANAR";
            const std::string of_image = format_name + " of the " + image.name + " image";
            rocjpeg_status = rocJpegStreamParse(jpeg.data(), jpeg.size(), rocjpeg_stream_handle_);
            if (rocjpeg_status != ROCJPEG_STATUS_SUCCESS) {
                std::cerr << "Expected ROCJPEG_STATUS_SUCCESS when parsing the " << image.name << " JPEG but got "
                          << rocJpegGetErrorName(rocjpeg_status) << std::endl;
                return EXIT_FAILURE;
            }
            RocJpegDecodeParams decode_params = {};
            decode_params.output_format = output_format;
            std::vector<std::vector<uint8_t>> reference;
            if (DecodeIntoPlanes(rocjpeg_handle_, rocjpeg_stream_handle_, decode_params, sizes, of_image + " with identifiers 1, 2, 3", reference)) {
                result = EXIT_FAILURE;
                continue;
            }
            for (const std::array<uint8_t, 3> &ids : kIdentifierSets) {
                // The scan lists the components in frame order, so the same identifiers are written to both headers.
                std::vector<uint8_t> relabelled = jpeg;
                for (size_t k = 0; k < ids.size(); k++) {
                    relabelled[sof_offset + 10 + 3 * k] = ids[k];
                    relabelled[sos_offset + 5 + 2 * k] = ids[k];
                }
                const std::string label = of_image + " with identifiers " + std::to_string(ids[0]) + ", " + std::to_string(ids[1]) +
                                          ", " + std::to_string(ids[2]);
                // Each set is decoded on a new handle. On a handle that had just decoded the image with other
                // identifiers, a wrong decode sometimes came out right.
                RocJpegHandle handle = nullptr;
                rocjpeg_status = rocJpegCreate(ROCJPEG_BACKEND_HARDWARE, 0, &handle);
                std::unique_ptr<void, RocJpegHandleDeleter> handle_owner(handle);
                if (rocjpeg_status != ROCJPEG_STATUS_SUCCESS) {
                    std::cerr << label << ": rocJpegCreate: Expected ROCJPEG_STATUS_SUCCESS but got " << rocJpegGetErrorName(rocjpeg_status) << std::endl;
                    return EXIT_FAILURE;
                }
                rocjpeg_status = rocJpegStreamParse(relabelled.data(), relabelled.size(), rocjpeg_stream_handle_);
                if (rocjpeg_status != ROCJPEG_STATUS_SUCCESS) {
                    std::cerr << label << ": rocJpegStreamParse: Expected ROCJPEG_STATUS_SUCCESS but got " << rocJpegGetErrorName(rocjpeg_status) << std::endl;
                    result = EXIT_FAILURE;
                    continue;
                }
                std::vector<std::vector<uint8_t>> planes;
                if (DecodeIntoPlanes(handle, rocjpeg_stream_handle_, decode_params, sizes, label, planes)) {
                    result = EXIT_FAILURE;
                    continue;
                }
                for (size_t c = 0; c < planes.size(); c++) {
                    size_t num_mismatches = 0;
                    size_t first_mismatch = 0;
                    for (size_t i = 0; i < planes[c].size(); i++) {
                        if (planes[c][i] != reference[c][i] && num_mismatches++ == 0) {
                            first_mismatch = i;
                        }
                    }
                    if (num_mismatches != 0) {
                        std::cerr << label << ": Expected the pixels of identifiers 1, 2, 3 but " << num_mismatches << " of "
                                  << planes[c].size() << " bytes of channel " << c << " differ (first at byte " << first_mismatch
                                  << ": expected " << static_cast<int>(reference[c][first_mismatch]) << " but got "
                                  << static_cast<int>(planes[c][first_mismatch]) << ")" << std::endl;
                        result = EXIT_FAILURE;
                    }
                }
            }
        }
    }
    return result;
}

int RocJpegApiNegativeTests::TestOddDimensionChroma() {
    std::cout << "info: Executing chroma tests for images with an odd width or height" << std::endl;
    RocJpegDecodeCaps decode_caps = {};
    RocJpegStatus rocjpeg_status = rocJpegGetDecoderCaps(rocjpeg_handle_, &decode_caps);
    if (rocjpeg_status != ROCJPEG_STATUS_SUCCESS) {
        std::cerr << "rocJpegGetDecoderCaps: Expected ROCJPEG_STATUS_SUCCESS but got " << rocJpegGetErrorName(rocjpeg_status) << std::endl;
        return EXIT_FAILURE;
    }
    // The crops below check how rocJPEG crops a decoded image. A decoder that crops in hardware decodes only the crop
    // rectangle instead, so they are skipped there.
    if (decode_caps.hw_roi_decode != 0) {
        std::cout << "info: Skipping the crops, which this decoder does in hardware" << std::endl;
    }
    int result = EXIT_SUCCESS;
    std::vector<std::vector<uint8_t>> planes;
    for (const OddDimensionImage &image : OddDimensionImages()) {
        if ((decode_caps.subsampling_mask & (1u << image.subsampling)) == 0 ||
            image.width < decode_caps.min_width || image.height < decode_caps.min_height) {
            std::cout << "info: Skipping the " << image.name << " image, which the decoder does not support" << std::endl;
            continue;
        }
        const std::vector<uint8_t> &jpeg = image.jpeg();
        rocjpeg_status = rocJpegStreamParse(jpeg.data(), jpeg.size(), rocjpeg_stream_handle_);
        if (rocjpeg_status != ROCJPEG_STATUS_SUCCESS) {
            std::cerr << "Expected ROCJPEG_STATUS_SUCCESS when parsing the " << image.name << " JPEG but got "
                      << rocJpegGetErrorName(rocjpeg_status) << std::endl;
            return EXIT_FAILURE;
        }
        const std::string of_image = std::string(" of the ") + image.name + " image";
        // The edge color is in the last row of an odd-height image and in the last column of an odd-width one.
        const bool odd_height = (image.height % 2) != 0;

        // Scenario 1: rocJpegGetImageInfo reports the chroma widths and heights rounded up.
        uint8_t num_components = 0;
        RocJpegChromaSubsampling subsampling = ROCJPEG_CSS_UNKNOWN;
        uint32_t widths[ROCJPEG_MAX_COMPONENT] = {};
        uint32_t heights[ROCJPEG_MAX_COMPONENT] = {};
        rocjpeg_status = rocJpegGetImageInfo(rocjpeg_handle_, rocjpeg_stream_handle_, &num_components, &subsampling, widths, heights);
        if (rocjpeg_status != ROCJPEG_STATUS_SUCCESS) {
            std::cerr << "rocJpegGetImageInfo" << of_image << ": Expected ROCJPEG_STATUS_SUCCESS but got " << rocJpegGetErrorName(rocjpeg_status) << std::endl;
            return EXIT_FAILURE;
        }
        if (subsampling != image.subsampling || widths[0] != image.width || heights[0] != image.height ||
            widths[1] != image.chroma_width || heights[1] != image.chroma_height ||
            widths[2] != image.chroma_width || heights[2] != image.chroma_height) {
            std::cerr << "rocJpegGetImageInfo" << of_image << ": Expected chroma subsampling " << image.subsampling << " and component sizes "
                      << image.width << "x" << image.height << ", " << image.chroma_width << "x" << image.chroma_height << ", "
                      << image.chroma_width << "x" << image.chroma_height << " but got " << subsampling << " and " << widths[0] << "x"
                      << heights[0] << ", " << widths[1] << "x" << heights[1] << ", " << widths[2] << "x" << heights[2] << std::endl;
            result = EXIT_FAILURE;
        }

        // Scenario 2: ROCJPEG_OUTPUT_YUV_PLANAR fills planes of exactly these sizes without writing past them, so the last
        // chroma row or column has the chroma of the last image row or column.
        RocJpegDecodeParams decode_params = {};
        decode_params.output_format = ROCJPEG_OUTPUT_YUV_PLANAR;
        std::string label = "ROCJPEG_OUTPUT_YUV_PLANAR" + of_image;
        const PlaneSize luma_size = {image.width, image.height};
        const PlaneSize chroma_size = {image.chroma_width, image.chroma_height};
        if (DecodeIntoPlanes(rocjpeg_handle_, rocjpeg_stream_handle_, decode_params, {luma_size, chroma_size, chroma_size}, label, planes) ||
            CheckLastTwoLines(planes[1], chroma_size.pitch, image.chroma_width, image.chroma_height, 1, odd_height,
                              &kEdgeColor.cb, &kBodyColor.cb, label + ", channel 1") ||
            CheckLastTwoLines(planes[2], chroma_size.pitch, image.chroma_width, image.chroma_height, 1, odd_height,
                              &kEdgeColor.cr, &kBodyColor.cr, label + ", channel 2")) {
            result = EXIT_FAILURE;
        }

        // Scenario 3: with an odd width, ROCJPEG_OUTPUT_YUV_PLANAR into chroma planes only (width >> 1) wide, the chroma
        // width rounded down, leaves out the last chroma column instead of writing past the planes.
        if (!odd_height) {
            const PlaneSize narrow_chroma_size = {image.width >> 1, image.chroma_height};
            if (DecodeIntoPlanes(rocjpeg_handle_, rocjpeg_stream_handle_, decode_params, {luma_size, narrow_chroma_size, narrow_chroma_size},
                                 label + " with a chroma pitch of " + std::to_string(narrow_chroma_size.pitch), planes)) {
                result = EXIT_FAILURE;
            }
        }

        // Scenario 4: ROCJPEG_OUTPUT_YUV_PLANAR of a crop that leaves out the first two rows of an odd-height image, or the
        // first two columns of an odd-width one, so that its height or width is odd too. Its chroma planes are the crop
        // size, halved and rounded up where the chroma is subsampled, and their last row or column has the chroma of the
        // last image row or column.
        if (decode_caps.hw_roi_decode == 0) {
            RocJpegDecodeParams crop_params = decode_params;
            crop_params.crop_rectangle.left = odd_height ? 0 : 2;
            crop_params.crop_rectangle.top = odd_height ? 2 : 0;
            crop_params.crop_rectangle.right = static_cast<int16_t>(image.width);
            crop_params.crop_rectangle.bottom = static_cast<int16_t>(image.height);
            const uint32_t crop_width = image.width - crop_params.crop_rectangle.left;
            const uint32_t crop_height = image.height - crop_params.crop_rectangle.top;
            const PlaneSize crop_chroma_size = {image.chroma_width == image.width ? crop_width : (crop_width + 1) / 2,
                                                image.chroma_height == image.height ? crop_height : (crop_height + 1) / 2};
            const std::string crop_label = "ROCJPEG_OUTPUT_YUV_PLANAR of the crop (" + std::to_string(crop_params.crop_rectangle.left) + ", " +
                                           std::to_string(crop_params.crop_rectangle.top) + ", " + std::to_string(image.width) + ", " +
                                           std::to_string(image.height) + ")" + of_image;
            if (DecodeIntoPlanes(rocjpeg_handle_, rocjpeg_stream_handle_, crop_params, {{crop_width, crop_height}, crop_chroma_size, crop_chroma_size},
                                 crop_label, planes) ||
                CheckLastTwoLines(planes[1], crop_chroma_size.pitch, crop_chroma_size.pitch, crop_chroma_size.rows, 1, odd_height,
                                  &kEdgeColor.cb, &kBodyColor.cb, crop_label + ", channel 1") ||
                CheckLastTwoLines(planes[2], crop_chroma_size.pitch, crop_chroma_size.pitch, crop_chroma_size.rows, 1, odd_height,
                                  &kEdgeColor.cr, &kBodyColor.cr, crop_label + ", channel 2")) {
                result = EXIT_FAILURE;
            }
        }

        // Scenario 5: ROCJPEG_OUTPUT_NATIVE writes nothing past the documented sizes, which round the chroma height down:
        // packed YUYV for 4:2:2, Y and interleaved UV for 4:2:0, and Y, U, and V for 4:4:0.
        std::vector<PlaneSize> native_sizes;
        if (image.subsampling == ROCJPEG_CSS_422) {
            native_sizes = {{image.width * 2, image.height}};
        } else if (image.subsampling == ROCJPEG_CSS_420) {
            native_sizes = {luma_size, {image.width, image.height >> 1}};
        } else {
            native_sizes = {luma_size, {image.width, image.height / 2}, {image.width, image.height / 2}};
        }
        decode_params.output_format = ROCJPEG_OUTPUT_NATIVE;
        if (DecodeIntoPlanes(rocjpeg_handle_, rocjpeg_stream_handle_, decode_params, native_sizes, "ROCJPEG_OUTPUT_NATIVE" + of_image, planes)) {
            result = EXIT_FAILURE;
        }

        // Scenario 6: ROCJPEG_OUTPUT_RGB gives the last row or column the edge color and the one before it the body color.
        // The expected colors assume that each chroma sample is repeated for the pixels it covers, as in the color
        // conversion after decoding. A decoder that converts to RGB in hardware may interpolate the chroma instead, so
        // the check is skipped there.
        if ((decode_caps.hw_rgb_output_format_mask & (1u << ROCJPEG_OUTPUT_RGB)) != 0 &&
            (decode_caps.hw_rgb_subsampling_mask & (1u << image.subsampling)) != 0) {
            std::cout << "info: Skipping the ROCJPEG_OUTPUT_RGB check" << of_image << ", which this decoder converts in hardware" << std::endl;
        } else {
            decode_params.output_format = ROCJPEG_OUTPUT_RGB;
            label = "ROCJPEG_OUTPUT_RGB" + of_image;
            if (DecodeIntoPlanes(rocjpeg_handle_, rocjpeg_stream_handle_, decode_params, {{image.width * 3, image.height}}, label, planes) ||
                CheckLastTwoLines(planes[0], image.width * 3, image.width, image.height, 3, odd_height, kEdgeColor.rgb, kBodyColor.rgb, label)) {
                result = EXIT_FAILURE;
            }
        }

        // Scenario 7: ROCJPEG_OUTPUT_YUV_PLANAR writes each chroma plane with its own pitch, so chroma planes whose pitches
        // differ get the chroma of Scenario 2. Channel 1 is first given one byte more pitch than channel 2, which leaves
        // both with room for the last chroma column. With an odd width, each chroma plane in turn is then given a pitch of
        // width >> 1, which has no room for that column, and the column is left out of both planes instead of written
        // past the narrow one.
        decode_params.output_format = ROCJPEG_OUTPUT_YUV_PLANAR;
        label = "ROCJPEG_OUTPUT_YUV_PLANAR" + of_image;
        const PlaneSize wider_chroma_size = {chroma_size.pitch + 1, chroma_size.rows};
        std::string pitch_label = label + " with chroma pitches of " + std::to_string(wider_chroma_size.pitch) + " and " +
                                  std::to_string(chroma_size.pitch);
        if (DecodeIntoPlanes(rocjpeg_handle_, rocjpeg_stream_handle_, decode_params, {luma_size, wider_chroma_size, chroma_size}, pitch_label, planes) ||
            CheckLastTwoLines(planes[1], wider_chroma_size.pitch, image.chroma_width, image.chroma_height, 1, odd_height,
                              &kEdgeColor.cb, &kBodyColor.cb, pitch_label + ", channel 1") ||
            CheckLastTwoLines(planes[2], chroma_size.pitch, image.chroma_width, image.chroma_height, 1, odd_height,
                              &kEdgeColor.cr, &kBodyColor.cr, pitch_label + ", channel 2")) {
            result = EXIT_FAILURE;
        }
        if (!odd_height) {
            const PlaneSize narrow_chroma_size = {image.width >> 1, image.chroma_height};
            for (uint32_t wide_channel = 1; wide_channel <= 2; wide_channel++) {
                const PlaneSize &u_size = wide_channel == 1 ? chroma_size : narrow_chroma_size;
                const PlaneSize &v_size = wide_channel == 1 ? narrow_chroma_size : chroma_size;
                pitch_label = label + " with chroma pitches of " + std::to_string(u_size.pitch) + " and " + std::to_string(v_size.pitch);
                if (DecodeIntoPlanes(rocjpeg_handle_, rocjpeg_stream_handle_, decode_params, {luma_size, u_size, v_size}, pitch_label, planes)) {
                    result = EXIT_FAILURE;
                    continue;
                }
                for (uint32_t row = 0; row < chroma_size.rows; row++) {
                    if (planes[wide_channel][static_cast<size_t>(row) * chroma_size.pitch + chroma_size.pitch - 1] != kOutputFill) {
                        std::cerr << pitch_label << ": Expected the last chroma column to be left out of channel " << wide_channel
                                  << " but row " << row << " has it" << std::endl;
                        result = EXIT_FAILURE;
                        break;
                    }
                }
            }
        }
    }
    return result;
}

int RocJpegApiNegativeTests::TestInaccessibleDestinationDecode() {
    std::cout << "info: Executing decode tests into memory of another GPU" << std::endl;
    int num_devices = 0;
    if (hipGetDeviceCount(&num_devices) != hipSuccess || num_devices < 2) {
        std::cout << "info: Skipping the decode tests into memory of another GPU, which need at least two GPUs" << std::endl;
        return EXIT_SUCCESS;
    }
    const int last_device = num_devices - 1;
    const struct {
        int handle_device;
        int destination_device;
    } directions[] = {{last_device, 0}, {0, last_device}};
    for (const auto &[handle_device, destination_device] : directions) {
        // A fresh process also starts without the mappings that earlier tests may have made between the devices.
        const int exit_code = RunInaccessibleDestinationChildProcess(handle_device, destination_device);
        if (exit_code != EXIT_SUCCESS && exit_code != kChildSkipped) {
            std::cerr << "Decoding with a handle on device " << handle_device << " into memory of device " << destination_device
                      << " failed in the child process, which returned " << exit_code << std::endl;
            return EXIT_FAILURE;
        }
    }
    return EXIT_SUCCESS;
}

int RocJpegApiNegativeTests::RunInaccessibleDestinationChild(int handle_device, int destination_device, long parent_pid) {
    // Exit with the test: CTest kills a test that runs too long, and a child that hung or faulted a GPU would otherwise
    // outlive it. Checking the parent covers a test that was killed before this call.
    (void)prctl(PR_SET_PDEATHSIG, SIGKILL);
    if (static_cast<long>(getppid()) != parent_pid) {
        std::cerr << "The test process " << parent_pid << " that started this child process is gone" << std::endl;
        return EXIT_FAILURE;
    }
    const std::string direction = "with a handle on device " + std::to_string(handle_device) + " into memory of device " +
                                  std::to_string(destination_device);
    std::cout << "info: Decoding " << direction << std::endl;
    // The outputs. rocJPEG writes the first six with a kernel: RGB and RGB planar from a YUV image, the chroma planes of
    // YUV planar from a 4:2:0 image and, where 4:2:2 images decode to packed YUYV, Y, YUV planar and, on GPUs that do
    // not crop in hardware, a native output cropped from an odd column. Some GPUs write some of them with a copy
    // instead. Every GPU writes the last two, Y and native from a 4:2:0 image, with copies only, which HIP makes
    // whether or not handle_device can access the memory, directly between peers and through host memory otherwise, so
    // they must succeed. Each plane is given as its pitch and number of rows.
    struct Output {
        std::string name;
        const std::vector<uint8_t> *jpeg;
        RocJpegOutputFormat output_format;
        int16_t crop_left;
        std::vector<std::pair<uint32_t, uint32_t>> planes;
        bool copy_only;
    };
    constexpr size_t kRgb = 0;
    constexpr size_t kYuvPlanar420 = 2;
    constexpr size_t kY420 = 6;
    const std::vector<Output> outputs = {
        {"the 4:2:0 image to ROCJPEG_OUTPUT_RGB", &CrossDeviceJpeg(), ROCJPEG_OUTPUT_RGB, 0, {{64 * 3, 64}}, false},
        {"the 4:2:0 image to ROCJPEG_OUTPUT_RGB_PLANAR", &CrossDeviceJpeg(), ROCJPEG_OUTPUT_RGB_PLANAR, 0, {{64, 64}, {64, 64}, {64, 64}}, false},
        {"the 4:2:0 image to ROCJPEG_OUTPUT_YUV_PLANAR", &CrossDeviceJpeg(), ROCJPEG_OUTPUT_YUV_PLANAR, 0, {{64, 64}, {32, 32}, {32, 32}}, false},
        {"the 4:2:2 image to ROCJPEG_OUTPUT_Y", &Gradient422Jpeg(), ROCJPEG_OUTPUT_Y, 0, {{64, 64}}, false},
        {"the 4:2:2 image to ROCJPEG_OUTPUT_YUV_PLANAR", &Gradient422Jpeg(), ROCJPEG_OUTPUT_YUV_PLANAR, 0, {{64, 64}, {32, 64}, {32, 64}}, false},
        {"the 4:2:2 image cropped from column 1 to ROCJPEG_OUTPUT_NATIVE", &Gradient422Jpeg(), ROCJPEG_OUTPUT_NATIVE, 1, {{128, 64}}, false},
        {"the 4:2:0 image to ROCJPEG_OUTPUT_Y", &CrossDeviceJpeg(), ROCJPEG_OUTPUT_Y, 0, {{64, 64}}, true},
        {"the 4:2:0 image to ROCJPEG_OUTPUT_NATIVE", &CrossDeviceJpeg(), ROCJPEG_OUTPUT_NATIVE, 0, {{64, 64}, {64, 32}}, true},
    };
    auto decode_params_of = [](const Output &output) {
        RocJpegDecodeParams decode_params = {};
        decode_params.output_format = output.output_format;
        if (output.crop_left != 0) {
            decode_params.crop_rectangle.left = output.crop_left;
            decode_params.crop_rectangle.right = 64;
            decode_params.crop_rectangle.bottom = 64;
        }
        return decode_params;
    };
    // Describes a failed HIP call with its status.
    auto hip_failure = [](const std::string &call, hipError_t status) {
        return call + " returned " + hipGetErrorName(status) + " (" + std::to_string(static_cast<int>(status)) + ")";
    };
    // allocate, fill and read return an empty string on success, or the HIP call that failed.
    // allocate puts the planes of an output on a device, each in an allocation of kOwnBlockBytes, or all in one.
    auto allocate = [&](int device, const Output &output, bool one_allocation,
                        std::vector<std::unique_ptr<void, HipBufferDeleter>> &owners, RocJpegImage &image) {
        image = {};
        hipError_t status = hipSetDevice(device);
        if (status != hipSuccess) {
            return hip_failure("hipSetDevice(" + std::to_string(device) + ")", status);
        }
        uint8_t *allocation = nullptr;
        size_t offset = 0;
        for (size_t p = 0; p < output.planes.size(); p++) {
            if (allocation == nullptr || !one_allocation) {
                void *buffer = nullptr;
                status = hipMalloc(&buffer, kOwnBlockBytes);
                if (status != hipSuccess) {
                    return hip_failure("hipMalloc on device " + std::to_string(device), status);
                }
                owners.emplace_back(buffer);
                allocation = static_cast<uint8_t *>(buffer);
                offset = 0;
            }
            image.channel[p] = allocation + offset;
            image.pitch[p] = output.planes[p].first;
            offset += static_cast<size_t>(output.planes[p].first) * output.planes[p].second;
        }
        return std::string();
    };
    // The buffers are filled and read with the device that owns them current: a copy run by another device could make
    // them accessible from that device.
    auto fill = [&](int device, const Output &output, const RocJpegImage &image) {
        hipError_t status = hipSetDevice(device);
        if (status != hipSuccess) {
            return hip_failure("hipSetDevice(" + std::to_string(device) + ")", status);
        }
        for (size_t p = 0; p < output.planes.size(); p++) {
            const std::vector<uint8_t> fill_value(static_cast<size_t>(output.planes[p].first) * output.planes[p].second, 0xA5);
            status = hipMemcpy(image.channel[p], fill_value.data(), fill_value.size(), hipMemcpyHostToDevice);
            if (status != hipSuccess) {
                return hip_failure("hipMemcpy into plane " + std::to_string(p) + " on device " + std::to_string(device), status);
            }
        }
        status = hipDeviceSynchronize();
        return status == hipSuccess ? std::string() : hip_failure("hipDeviceSynchronize on device " + std::to_string(device), status);
    };
    auto read = [&](int device, const Output &output, const RocJpegImage &image, std::vector<std::vector<uint8_t>> &planes) {
        planes.clear();
        hipError_t status = hipSetDevice(device);
        if (status != hipSuccess) {
            return hip_failure("hipSetDevice(" + std::to_string(device) + ")", status);
        }
        for (size_t p = 0; p < output.planes.size(); p++) {
            planes.emplace_back(static_cast<size_t>(output.planes[p].first) * output.planes[p].second);
            status = hipMemcpy(planes.back().data(), image.channel[p], planes.back().size(), hipMemcpyDeviceToHost);
            if (status != hipSuccess) {
                return hip_failure("hipMemcpy from plane " + std::to_string(p) + " on device " + std::to_string(device), status);
            }
        }
        return std::string();
    };

    hipError_t hip_status = hipSetDevice(handle_device);
    if (hip_status != hipSuccess) {
        std::cout << "info: Skipping, " << hip_failure("hipSetDevice(" + std::to_string(handle_device) + ")", hip_status) << std::endl;
        return kChildSkipped;
    }
    RocJpegHandle handle = nullptr;
    RocJpegStatus rocjpeg_status = rocJpegCreate(ROCJPEG_BACKEND_HARDWARE, handle_device, &handle);
    // rocJpegCreate returns the handle even if initializing it fails, so it is owned before the status is checked.
    std::unique_ptr<void, RocJpegHandleDeleter> handle_owner(handle);
    if (rocjpeg_status != ROCJPEG_STATUS_SUCCESS) {
        std::cout << "info: Skipping, rocJpegCreate on device " << handle_device << " returned " << rocJpegGetErrorName(rocjpeg_status)
                  << " (" << rocjpeg_status << ")" << std::endl;
        return kChildSkipped;
    }
    // Creates a stream handle, owned by owner.
    auto create_stream = [&](std::unique_ptr<void, decltype(&rocJpegStreamDestroy)> &owner) {
        RocJpegStreamHandle stream = nullptr;
        const RocJpegStatus status = rocJpegStreamCreate(&stream);
        if (status != ROCJPEG_STATUS_SUCCESS) {
            std::cerr << "rocJpegStreamCreate " << direction << ": Expected ROCJPEG_STATUS_SUCCESS but got " << rocJpegGetErrorName(status)
                      << " (" << status << ")" << std::endl;
            return false;
        }
        owner.reset(stream);
        return true;
    };
    std::unique_ptr<void, decltype(&rocJpegStreamDestroy)> stream_owner(nullptr, rocJpegStreamDestroy);
    if (!create_stream(stream_owner)) {
        return EXIT_FAILURE;
    }
    RocJpegStreamHandle stream_handle = stream_owner.get();
    auto parse = [&](const Output &output, RocJpegStreamHandle stream) {
        const RocJpegStatus parse_status = rocJpegStreamParse(output.jpeg->data(), output.jpeg->size(), stream);
        if (parse_status != ROCJPEG_STATUS_SUCCESS) {
            std::cerr << "Parsing the JPEG for " << output.name << " " << direction << ": Expected ROCJPEG_STATUS_SUCCESS but got "
                      << rocJpegGetErrorName(parse_status) << " (" << parse_status << ")" << std::endl;
            return false;
        }
        return true;
    };

    // The references, decoded into memory of handle_device. A plane holding a single value means that handle_device
    // did not decode the image, as on a GPU that rocJPEG has no kernels for.
    std::vector<std::vector<std::vector<uint8_t>>> references(outputs.size());
    std::vector<std::unique_ptr<void, HipBufferDeleter>> handle_device_buffers;
    std::vector<RocJpegImage> handle_device_images(outputs.size());
    for (size_t i = 0; i < outputs.size(); i++) {
        const Output &output = outputs[i];
        const RocJpegDecodeParams decode_params = decode_params_of(output);
        if (!parse(output, stream_handle)) {
            return EXIT_FAILURE;
        }
        std::string hip_error = allocate(handle_device, output, false, handle_device_buffers, handle_device_images[i]);
        if (hip_error.empty()) {
            hip_error = fill(handle_device, output, handle_device_images[i]);
        }
        if (!hip_error.empty()) {
            std::cout << "info: Skipping, the output buffers cannot be set up on device " << handle_device << ": " << hip_error << std::endl;
            return kChildSkipped;
        }
        rocjpeg_status = rocJpegDecode(handle, stream_handle, &decode_params, &handle_device_images[i]);
        std::vector<std::vector<uint8_t>> planes;
        std::string skip_reason;
        if (rocjpeg_status != ROCJPEG_STATUS_SUCCESS) {
            skip_reason = std::string("returned ") + rocJpegGetErrorName(rocjpeg_status) + " (" + std::to_string(static_cast<int>(rocjpeg_status)) + ")";
        } else if (!(hip_error = read(handle_device, output, handle_device_images[i], planes)).empty()) {
            skip_reason = "cannot be read back: " + hip_error;
        } else if (std::any_of(planes.begin(), planes.end(), [](const std::vector<uint8_t> &plane) {
                       return std::all_of(plane.begin(), plane.end(), [&](uint8_t value) { return value == plane[0]; });
                   })) {
            skip_reason = "produced a blank plane";
        }
        if (!skip_reason.empty()) {
            if (i == kRgb) {
                std::cout << "info: Skipping, the reference decode of " << output.name << " on device " << handle_device << " " << skip_reason << std::endl;
                return kChildSkipped;
            }
            std::cout << "info: Skipping " << output.name << ", whose reference decode on device " << handle_device << " " << skip_reason << std::endl;
            continue;
        }
        references[i] = std::move(planes);
    }
    std::vector<std::unique_ptr<void, HipBufferDeleter>> destination_buffers;
    std::vector<RocJpegImage> destination_images(outputs.size());
    for (size_t i = 0; i < outputs.size(); i++) {
        if (references[i].empty()) {
            continue;
        }
        const std::string hip_error = allocate(destination_device, outputs[i], false, destination_buffers, destination_images[i]);
        if (!hip_error.empty()) {
            std::cout << "info: Skipping, the output buffers cannot be allocated on device " << destination_device << ": " << hip_error << std::endl;
            return kChildSkipped;
        }
    }

    const char *const api_names[] = {"rocJpegDecode", "rocJpegDecodeBatched", "rocJpegDecodeAsync and rocJpegDecodeSync",
                                     "rocJpegDecodeBatchedAsync and rocJpegDecodeBatchedSync"};
    constexpr int kNumApis = static_cast<int>(sizeof(api_names) / sizeof(api_names[0]));
    auto decode_with = [&](int api, const RocJpegDecodeParams &decode_params, RocJpegImage &image) {
        RocJpegStatus status = ROCJPEG_STATUS_SUCCESS;
        switch (api) {
            case 0:
                return rocJpegDecode(handle, stream_handle, &decode_params, &image);
            case 1:
                return rocJpegDecodeBatched(handle, &stream_handle, 1, &decode_params, &image);
            case 2:
                status = rocJpegDecodeAsync(handle, stream_handle, &decode_params, &image);
                return status != ROCJPEG_STATUS_SUCCESS ? status : rocJpegDecodeSync(handle, &image);
            default:
                status = rocJpegDecodeBatchedAsync(handle, &stream_handle, 1, &decode_params, &image);
                return status != ROCJPEG_STATUS_SUCCESS ? status : rocJpegDecodeBatchedSync(handle, &image, 1);
        }
    };
    // Checks that a decode that returned status left no HIP error for the application to find. The caller clears any
    // error before the decode.
    auto check_no_pending_hip_error = [&](const std::string &label, RocJpegStatus status) {
        const hipError_t pending = hipGetLastError();
        if (pending == hipSuccess) {
            return true;
        }
        std::cerr << label << ": The decode returned " << rocJpegGetErrorName(status) << " (" << status << ") but left a HIP error: "
                  << hip_failure("hipGetLastError", pending) << std::endl;
        return false;
    };
    // Fills the buffers of an image of destination_device, decodes an output into them with a decode API and checks
    // the result: the decode must succeed and match the reference, or, if may_reject is set, it may instead fail with
    // ROCJPEG_STATUS_INVALID_PARAMETER, which sets rejected. Either way, it must leave no HIP error for the application
    // to find.
    auto decode_and_check = [&](const std::string &label, int api, const Output &output, RocJpegImage &image,
                                const std::vector<std::vector<uint8_t>> &reference, bool may_reject, bool &rejected) {
        rejected = false;
        if (!parse(output, stream_handle)) {
            return false;
        }
        std::string hip_error = fill(destination_device, output, image);
        if (!hip_error.empty()) {
            std::cerr << label << ": Failed to fill the output buffers: " << hip_error << std::endl;
            return false;
        }
        // Clear any error of an earlier call, such as the hipErrorPeerAccessAlreadyEnabled that enabling peer access
        // can return, so that only the decode's own errors are seen below.
        (void)hipGetLastError();
        const RocJpegDecodeParams decode_params = decode_params_of(output);
        const RocJpegStatus status = decode_with(api, decode_params, image);
        if ((status == ROCJPEG_STATUS_SUCCESS || status == ROCJPEG_STATUS_INVALID_PARAMETER) && !check_no_pending_hip_error(label, status)) {
            return false;
        }
        if (status == ROCJPEG_STATUS_INVALID_PARAMETER && may_reject) {
            rejected = true;
            return true;
        }
        if (status != ROCJPEG_STATUS_SUCCESS) {
            std::cerr << label << ": Expected " << (may_reject ? "ROCJPEG_STATUS_INVALID_PARAMETER or " : "")
                      << "ROCJPEG_STATUS_SUCCESS but got " << rocJpegGetErrorName(status) << " (" << status << ")" << std::endl;
            return false;
        }
        std::vector<std::vector<uint8_t>> planes;
        hip_error = read(destination_device, output, image, planes);
        if (!hip_error.empty()) {
            std::cerr << label << ": Failed to read the output back: " << hip_error << std::endl;
            return false;
        }
        if (planes != reference) {
            std::cerr << label << ": The output does not match the reference decoded into memory of device " << handle_device << std::endl;
            return false;
        }
        return true;
    };
    // Decodes every output with every decode API into memory of destination_device, or only RGB if kernel_outputs_only
    // is set. Without peer access, a decode to an output written with a kernel must fail with
    // ROCJPEG_STATUS_INVALID_PARAMETER or match the reference; every other decode must match it.
    bool kernel_outputs_only = false;
    auto check_decodes = [&](bool peer_access, int &num_rejected, int &num_decoded) {
        num_rejected = 0;
        num_decoded = 0;
        for (size_t i = 0; i < outputs.size(); i++) {
            if (references[i].empty() || (kernel_outputs_only && i != kRgb)) {
                continue;
            }
            for (int api = 0; api < kNumApis; api++) {
                const std::string label = "Decoding " + outputs[i].name + " " + direction + (peer_access ? " with" : " without") +
                                          " peer access, with " + api_names[api];
                bool rejected = false;
                if (!decode_and_check(label, api, outputs[i], destination_images[i], references[i], !peer_access && !outputs[i].copy_only,
                                      rejected)) {
                    return false;
                }
                if (rejected) {
                    num_rejected++;
                } else {
                    num_decoded++;
                }
            }
        }
        return true;
    };

    // HIP copies into memory of destination_device on a stream of handle_device directly when handle_device can access
    // that memory, and through a staging buffer in host memory otherwise. HIP creates that buffer only when no two
    // visible devices are peers, so when handle_device cannot access memory of destination_device while two devices are
    // peers, such a copy fails in HIP, before rocJPEG can check anything. Only RGB, which rocJPEG always writes with a
    // kernel, is then decoded into memory of destination_device.
    int can_access_peer = 0;
    const hipError_t peer_status = hipDeviceCanAccessPeer(&can_access_peer, handle_device, destination_device);
    if (peer_status == hipSuccess && can_access_peer == 0) {
        int num_devices = 0;
        if (hipGetDeviceCount(&num_devices) == hipSuccess) {
            for (int a = 0; a < num_devices && !kernel_outputs_only; a++) {
                for (int b = 0; b < num_devices && !kernel_outputs_only; b++) {
                    int peers = 0;
                    kernel_outputs_only = a != b && hipDeviceCanAccessPeer(&peers, a, b) == hipSuccess && peers != 0;
                }
            }
        }
        if (kernel_outputs_only) {
            std::cout << "info: Decoding only " << outputs[kRgb].name << " " << direction << " without peer access: device " << handle_device
                      << " cannot access memory of device " << destination_device
                      << ", and while other devices are peers, HIP has no staging buffer to copy into that memory" << std::endl;
        }
    }
    int num_rejected = 0;
    int num_decoded = 0;
    if (!check_decodes(false, num_rejected, num_decoded)) {
        return EXIT_FAILURE;
    }
    std::cout << "info: Without peer access, " << num_rejected << " decodes " << direction
              << " failed with ROCJPEG_STATUS_INVALID_PARAMETER and " << num_decoded << " succeeded" << std::endl;
    // The handle must still decode, and neither device may be left with an error.
    const std::string after = " after decoding " + direction;
    const std::string after_label = "Decoding " + outputs[kRgb].name + " into memory of device " + std::to_string(handle_device) + after;
    if (!parse(outputs[kRgb], stream_handle)) {
        return EXIT_FAILURE;
    }
    std::string hip_error = fill(handle_device, outputs[kRgb], handle_device_images[kRgb]);
    if (!hip_error.empty()) {
        std::cerr << after_label << ": Failed to fill the output buffers: " << hip_error << std::endl;
        return EXIT_FAILURE;
    }
    const RocJpegDecodeParams rgb_params = decode_params_of(outputs[kRgb]);
    (void)hipGetLastError();
    rocjpeg_status = rocJpegDecode(handle, stream_handle, &rgb_params, &handle_device_images[kRgb]);
    if (rocjpeg_status != ROCJPEG_STATUS_SUCCESS) {
        std::cerr << after_label << ": Expected ROCJPEG_STATUS_SUCCESS but got " << rocJpegGetErrorName(rocjpeg_status) << " (" << rocjpeg_status
                  << ")" << std::endl;
        return EXIT_FAILURE;
    }
    if (!check_no_pending_hip_error(after_label, rocjpeg_status)) {
        return EXIT_FAILURE;
    }
    std::vector<std::vector<uint8_t>> planes;
    hip_error = read(handle_device, outputs[kRgb], handle_device_images[kRgb], planes);
    if (!hip_error.empty()) {
        std::cerr << after_label << ": Failed to read the output back: " << hip_error << std::endl;
        return EXIT_FAILURE;
    }
    if (planes != references[kRgb]) {
        std::cerr << after_label << ": The output does not match the reference" << std::endl;
        return EXIT_FAILURE;
    }
    for (int device : {handle_device, destination_device}) {
        hip_status = hipSetDevice(device);
        if (hip_status != hipSuccess) {
            std::cerr << hip_failure("hipSetDevice(" + std::to_string(device) + ")", hip_status) << after << std::endl;
            return EXIT_FAILURE;
        }
        hip_status = hipDeviceSynchronize();
        if (hip_status != hipSuccess) {
            std::cerr << hip_failure("hipDeviceSynchronize on device " + std::to_string(device), hip_status) << after
                      << ", expected hipSuccess" << std::endl;
            return EXIT_FAILURE;
        }
    }

    // The rest assumes that devices that hipDeviceCanAccessPeer reports as peers can map each other's memory, so that
    // a kernel on handle_device can write memory of destination_device once that memory is mapped for it.
    if (peer_status != hipSuccess || can_access_peer == 0) {
        std::cout << "info: Skipping the decodes " << direction << " into memory that a copy wrote first and the decodes with access, as "
                  << hip_failure("hipDeviceCanAccessPeer(" + std::to_string(handle_device) + ", " + std::to_string(destination_device) + ")", peer_status)
                  << " and reported " << can_access_peer << std::endl;
        return EXIT_SUCCESS;
    }
    // Even without peer access, the first copy into memory of destination_device then maps that memory for
    // handle_device. Decodes that rely on this must succeed, each into new memory: a 4:2:0 decode to
    // ROCJPEG_OUTPUT_YUV_PLANAR into one allocation, whose luma plane rocJPEG copies before a kernel writes the chroma
    // planes, and a 4:2:0 decode to ROCJPEG_OUTPUT_RGB into memory that a decode to ROCJPEG_OUTPUT_Y, which copies the
    // luma plane, wrote first.
    if (references[kYuvPlanar420].empty() || references[kY420].empty()) {
        std::cout << "info: Skipping the decodes " << direction << " into memory that a copy wrote first, which use the references of "
                  << outputs[kYuvPlanar420].name << " and " << outputs[kY420].name << std::endl;
    } else {
        for (int api = 0; api < kNumApis; api++) {
            RocJpegImage yuv_image = {};
            RocJpegImage rgb_image = {};
            hip_error = allocate(destination_device, outputs[kYuvPlanar420], true, destination_buffers, yuv_image);
            if (hip_error.empty()) {
                hip_error = allocate(destination_device, outputs[kRgb], true, destination_buffers, rgb_image);
            }
            if (!hip_error.empty()) {
                std::cout << "info: Skipping, the output buffers cannot be allocated on device " << destination_device << ": " << hip_error << std::endl;
                return kChildSkipped;
            }
            RocJpegImage y_image = {};
            y_image.channel[0] = rgb_image.channel[0];
            y_image.pitch[0] = outputs[kY420].planes[0].first;
            const std::string suffix = ", without peer access, with " + std::string(api_names[api]);
            bool rejected = false;
            if (!decode_and_check("Decoding " + outputs[kYuvPlanar420].name + " " + direction + ", all planes in one new allocation" + suffix, api,
                                  outputs[kYuvPlanar420], yuv_image, references[kYuvPlanar420], false, rejected) ||
                !decode_and_check("Decoding " + outputs[kY420].name + " " + direction + ", into new memory" + suffix, api, outputs[kY420], y_image,
                                  references[kY420], false, rejected) ||
                !decode_and_check("Decoding " + outputs[kRgb].name + " " + direction + ", into the memory that the decode to ROCJPEG_OUTPUT_Y wrote" + suffix,
                                  api, outputs[kRgb], rgb_image, references[kRgb], false, rejected)) {
                return EXIT_FAILURE;
            }
        }
        std::cout << "info: Without peer access, " << 2 * kNumApis << " decodes " << direction
                  << " succeeded in which a kernel writes new memory that a copy wrote first" << std::endl;
    }
    // The batched decode functions check the destinations of a group of images only once every copy of the group is
    // issued, so the copy for one image can map memory that the kernel for another image of the group writes. Decode the
    // 4:2:0 image twice in one batch of the two batched decode functions, to ROCJPEG_OUTPUT_RGB and to
    // ROCJPEG_OUTPUT_Y, into one new allocation. The two images form one group if the handle has at least two JPEG
    // cores.
    RocJpegDecodeCaps decode_caps = {};
    rocjpeg_status = rocJpegGetDecoderCaps(handle, &decode_caps);
    if (references[kY420].empty() || rocjpeg_status != ROCJPEG_STATUS_SUCCESS || decode_caps.num_jpeg_cores < 2) {
        std::cout << "info: Skipping the batched decodes of two images " << direction << ", in which the copy for one image maps the memory "
                  << "that the kernel for the other writes. They need the reference of " << outputs[kY420].name
                  << " and at least two JPEG cores: rocJpegGetDecoderCaps returned " << rocJpegGetErrorName(rocjpeg_status) << " ("
                  << rocjpeg_status << ") and reported " << decode_caps.num_jpeg_cores << std::endl;
    } else {
        std::unique_ptr<void, decltype(&rocJpegStreamDestroy)> second_stream_owner(nullptr, rocJpegStreamDestroy);
        if (!create_stream(second_stream_owner)) {
            return EXIT_FAILURE;
        }
        constexpr size_t kSecondImageOffset = 16384;
        const size_t batch_outputs[2] = {kRgb, kY420};
        const RocJpegDecodeParams batch_params[2] = {decode_params_of(outputs[kRgb]), decode_params_of(outputs[kY420])};
        RocJpegStreamHandle batch_streams[2] = {stream_handle, second_stream_owner.get()};
        for (int api : {1, 3}) {
            const std::string label = "Decoding " + outputs[kRgb].name + " and " + outputs[kY420].name + " in one batch " + direction +
                                      ", both into one new allocation, without peer access, with " + api_names[api];
            void *buffer = nullptr;
            const char *buffer_call = "hipSetDevice";
            hip_status = hipSetDevice(destination_device);
            if (hip_status == hipSuccess) {
                buffer_call = "hipMalloc";
                hip_status = hipMalloc(&buffer, kOwnBlockBytes);
            }
            if (hip_status != hipSuccess) {
                std::cout << "info: Skipping, the output buffers cannot be allocated on device " << destination_device << ": "
                          << hip_failure(buffer_call, hip_status) << std::endl;
                return kChildSkipped;
            }
            destination_buffers.emplace_back(buffer);
            RocJpegImage batch_images[2] = {};
            batch_images[0].channel[0] = static_cast<uint8_t *>(buffer);
            batch_images[0].pitch[0] = outputs[kRgb].planes[0].first;
            batch_images[1].channel[0] = static_cast<uint8_t *>(buffer) + kSecondImageOffset;
            batch_images[1].pitch[0] = outputs[kY420].planes[0].first;
            for (int b = 0; b < 2; b++) {
                if (!parse(outputs[batch_outputs[b]], batch_streams[b])) {
                    return EXIT_FAILURE;
                }
                hip_error = fill(destination_device, outputs[batch_outputs[b]], batch_images[b]);
                if (!hip_error.empty()) {
                    std::cerr << label << ": Failed to fill the output buffers: " << hip_error << std::endl;
                    return EXIT_FAILURE;
                }
            }
            (void)hipGetLastError();
            if (api == 1) {
                rocjpeg_status = rocJpegDecodeBatched(handle, batch_streams, 2, batch_params, batch_images);
            } else {
                rocjpeg_status = rocJpegDecodeBatchedAsync(handle, batch_streams, 2, batch_params, batch_images);
                if (rocjpeg_status == ROCJPEG_STATUS_SUCCESS) {
                    rocjpeg_status = rocJpegDecodeBatchedSync(handle, batch_images, 2);
                }
            }
            if (rocjpeg_status != ROCJPEG_STATUS_SUCCESS) {
                std::cerr << label << ": Expected ROCJPEG_STATUS_SUCCESS but got " << rocJpegGetErrorName(rocjpeg_status) << " (" << rocjpeg_status
                          << ")" << std::endl;
                return EXIT_FAILURE;
            }
            if (!check_no_pending_hip_error(label, rocjpeg_status)) {
                return EXIT_FAILURE;
            }
            for (int b = 0; b < 2; b++) {
                hip_error = read(destination_device, outputs[batch_outputs[b]], batch_images[b], planes);
                if (!hip_error.empty()) {
                    std::cerr << label << ": Failed to read the output of " << outputs[batch_outputs[b]].name << " back: " << hip_error << std::endl;
                    return EXIT_FAILURE;
                }
                if (planes != references[batch_outputs[b]]) {
                    std::cerr << label << ": The output of " << outputs[batch_outputs[b]].name
                              << " does not match the reference decoded into memory of device " << handle_device << std::endl;
                    return EXIT_FAILURE;
                }
            }
        }
        std::cout << "info: Without peer access, 2 batched decodes of two images " << direction
                  << " succeeded in which the copy for one image maps the memory that the kernel for the other writes" << std::endl;
    }

    const char *peer_call = "hipSetDevice";
    hip_status = hipSetDevice(handle_device);
    if (hip_status == hipSuccess) {
        peer_call = "hipDeviceEnablePeerAccess";
        hip_status = hipDeviceEnablePeerAccess(destination_device, 0);
    }
    if (hip_status != hipSuccess && hip_status != hipErrorPeerAccessAlreadyEnabled) {
        std::cout << "info: Skipping the decodes with peer access, as enabling access from device " << handle_device << " to device "
                  << destination_device << " failed: " << hip_failure(peer_call, hip_status) << std::endl;
        return EXIT_SUCCESS;
    }
    if (!check_decodes(true, num_rejected, num_decoded)) {
        return EXIT_FAILURE;
    }
    std::cout << "info: With peer access, " << num_decoded << " decodes " << direction << " succeeded" << std::endl;

    // Enabling peer access does not give handle_device access to memory that the runtime maps afterwards with its
    // virtual memory functions: memory from a new memory pool, by default, and memory mapped with hipMemMap. A decode
    // into such memory must fail with ROCJPEG_STATUS_INVALID_PARAMETER or match the reference, and once handle_device is
    // given read-write access, it must match. check_access_grant runs these decodes into the memory at buffer, and gives
    // handle_device read-write access with grant_access, which makes the HIP call named grant_call.
    auto check_access_grant = [&](const std::string &memory, void *buffer, const char *grant_call, const auto &grant_access) {
        RocJpegImage image = {};
        image.channel[0] = static_cast<uint8_t *>(buffer);
        image.pitch[0] = outputs[kRgb].planes[0].first;
        const std::string label = "Decoding " + outputs[kRgb].name + " " + direction + " " + memory + ", with peer access, ";
        const std::string access = std::string(grant_call) + " gives device " + std::to_string(handle_device) + " read-write access";
        int num_access_rejected = 0;
        for (int api = 0; api < kNumApis; api++) {
            bool rejected = false;
            if (!decode_and_check(label + "before " + access + ", with " + api_names[api], api, outputs[kRgb], image, references[kRgb], true,
                                  rejected)) {
                return false;
            }
            num_access_rejected += rejected ? 1 : 0;
        }
        const hipError_t grant_status = grant_access();
        if (grant_status != hipSuccess) {
            std::cerr << label << "giving device " << handle_device << " access: " << hip_failure(grant_call, grant_status) << std::endl;
            return false;
        }
        for (int api = 0; api < kNumApis; api++) {
            bool rejected = false;
            if (!decode_and_check(label + "after " + access + ", with " + api_names[api], api, outputs[kRgb], image, references[kRgb], false,
                                  rejected)) {
                return false;
            }
        }
        std::cout << "info: With peer access, " << num_access_rejected << " of " << kNumApis << " decodes " << direction << " " << memory
                  << " failed with ROCJPEG_STATUS_INVALID_PARAMETER before " << access << ", and " << kNumApis << " succeeded after" << std::endl;
        return true;
    };
    hipMemAccessDesc handle_device_access = {};
    handle_device_access.location.type = hipMemLocationTypeDevice;
    handle_device_access.location.id = handle_device;
    handle_device_access.flags = hipMemAccessFlagsProtReadWrite;

    int pools_supported = 0;
    hip_status = hipDeviceGetAttribute(&pools_supported, hipDeviceAttributeMemoryPoolsSupported, destination_device);
    if (hip_status != hipSuccess || pools_supported == 0) {
        std::cout << "info: Skipping the decodes " << direction << " from a new memory pool, as "
                  << hip_failure("hipDeviceGetAttribute(hipDeviceAttributeMemoryPoolsSupported)", hip_status) << " and reported "
                  << pools_supported << std::endl;
    } else {
        hipMemPoolProps pool_props = {};
        pool_props.allocType = hipMemAllocationTypePinned;
        pool_props.location.type = hipMemLocationTypeDevice;
        pool_props.location.id = destination_device;
        hipMemPool_t pool = nullptr;
        hipStream_t pool_stream = nullptr;
        void *pool_buffer = nullptr;
        const char *pool_call = "hipSetDevice";
        hip_status = hipSetDevice(destination_device);
        if (hip_status == hipSuccess) {
            pool_call = "hipMemPoolCreate";
            hip_status = hipMemPoolCreate(&pool, &pool_props);
        }
        if (hip_status == hipSuccess) {
            pool_call = "hipStreamCreate";
            hip_status = hipStreamCreate(&pool_stream);
        }
        if (hip_status == hipSuccess) {
            pool_call = "hipMallocFromPoolAsync";
            hip_status = hipMallocFromPoolAsync(&pool_buffer, kOwnBlockBytes, pool, pool_stream);
        }
        if (hip_status == hipSuccess) {
            pool_call = "hipStreamSynchronize";
            hip_status = hipStreamSynchronize(pool_stream);
        }
        if (hip_status != hipSuccess) {
            std::cout << "info: Skipping the decodes " << direction << " from a new memory pool, as setting it up failed: "
                      << hip_failure(pool_call, hip_status) << std::endl;
        } else if (!check_access_grant("from a new memory pool", pool_buffer, "hipMemPoolSetAccess",
                                       [&]() { return hipMemPoolSetAccess(pool, &handle_device_access, 1); })) {
            return EXIT_FAILURE;
        }
        (void)hipSetDevice(destination_device);
        if (pool_buffer != nullptr) {
            (void)hipFreeAsync(pool_buffer, pool_stream);
            (void)hipStreamSynchronize(pool_stream);
        }
        if (pool_stream != nullptr) {
            (void)hipStreamDestroy(pool_stream);
        }
        if (pool != nullptr) {
            (void)hipMemPoolDestroy(pool);
        }
    }

    int vmm_supported = 0;
    hip_status = hipDeviceGetAttribute(&vmm_supported, hipDeviceAttributeVirtualMemoryManagementSupported, destination_device);
    if (hip_status != hipSuccess || vmm_supported == 0) {
        std::cout << "info: Skipping the decodes " << direction << " mapped with hipMemMap, as "
                  << hip_failure("hipDeviceGetAttribute(hipDeviceAttributeVirtualMemoryManagementSupported)", hip_status) << " and reported "
                  << vmm_supported << std::endl;
    } else {
        hipMemAllocationProp vmm_props = {};
        vmm_props.type = hipMemAllocationTypePinned;
        vmm_props.location.type = hipMemLocationTypeDevice;
        vmm_props.location.id = destination_device;
        hipMemAccessDesc destination_device_access = {};
        destination_device_access.location = vmm_props.location;
        destination_device_access.flags = hipMemAccessFlagsProtReadWrite;
        size_t granularity = 0;
        size_t vmm_size = 0;
        hipMemGenericAllocationHandle_t vmm_handle = nullptr;
        void *vmm_address = nullptr;
        bool vmm_mapped = false;
        const char *vmm_call = "hipSetDevice";
        hip_status = hipSetDevice(destination_device);
        if (hip_status == hipSuccess) {
            vmm_call = "hipMemGetAllocationGranularity";
            hip_status = hipMemGetAllocationGranularity(&granularity, &vmm_props, hipMemAllocationGranularityMinimum);
            if (hip_status == hipSuccess && granularity == 0) {
                vmm_call = "hipMemGetAllocationGranularity, with a granularity of 0,";
                hip_status = hipErrorInvalidValue;
            }
        }
        if (hip_status == hipSuccess) {
            vmm_size = (kOwnBlockBytes + granularity - 1) / granularity * granularity;
            vmm_call = "hipMemCreate";
            hip_status = hipMemCreate(&vmm_handle, vmm_size, &vmm_props, 0);
        }
        if (hip_status == hipSuccess) {
            vmm_call = "hipMemAddressReserve";
            hip_status = hipMemAddressReserve(&vmm_address, vmm_size, 0, nullptr, 0);
        }
        if (hip_status == hipSuccess) {
            vmm_call = "hipMemMap";
            hip_status = hipMemMap(vmm_address, vmm_size, 0, vmm_handle, 0);
            vmm_mapped = hip_status == hipSuccess;
        }
        // No device has access to the mapping yet, not even destination_device, so its buffers cannot be filled or read
        // back. A decode into it must fail with ROCJPEG_STATUS_INVALID_PARAMETER, as no kernel can write it.
        if (hip_status == hipSuccess) {
            RocJpegImage unmapped_image = {};
            unmapped_image.channel[0] = static_cast<uint8_t *>(vmm_address);
            unmapped_image.pitch[0] = outputs[kRgb].planes[0].first;
            const RocJpegDecodeParams decode_params = decode_params_of(outputs[kRgb]);
            for (int api = 0; api < kNumApis; api++) {
                const std::string label = "Decoding " + outputs[kRgb].name + " " + direction +
                                          " mapped with hipMemMap, before any device has access, with " + api_names[api];
                if (!parse(outputs[kRgb], stream_handle)) {
                    return EXIT_FAILURE;
                }
                (void)hipGetLastError();
                const RocJpegStatus status = decode_with(api, decode_params, unmapped_image);
                if (status != ROCJPEG_STATUS_INVALID_PARAMETER) {
                    std::cerr << label << ": Expected ROCJPEG_STATUS_INVALID_PARAMETER but got " << rocJpegGetErrorName(status) << " ("
                              << status << ")" << std::endl;
                    return EXIT_FAILURE;
                }
                if (!check_no_pending_hip_error(label, status)) {
                    return EXIT_FAILURE;
                }
            }
            std::cout << "info: With peer access, " << kNumApis << " decodes " << direction
                      << " mapped with hipMemMap, before any device had access, failed with ROCJPEG_STATUS_INVALID_PARAMETER" << std::endl;
        }
        if (hip_status == hipSuccess) {
            vmm_call = "hipMemSetAccess";
            hip_status = hipMemSetAccess(vmm_address, vmm_size, &destination_device_access, 1);
        }
        // Read-only access for handle_device is not enough either.
        hipMemAccessDesc handle_device_read_access = handle_device_access;
        handle_device_read_access.flags = hipMemAccessFlagsProtRead;
        if (hip_status == hipSuccess) {
            vmm_call = "hipMemSetAccess, for read-only access of the handle's device,";
            hip_status = hipMemSetAccess(vmm_address, vmm_size, &handle_device_read_access, 1);
        }
        if (hip_status != hipSuccess) {
            std::cout << "info: Skipping the decodes " << direction << " mapped with hipMemMap, as setting it up failed: "
                      << hip_failure(vmm_call, hip_status) << std::endl;
        } else if (!check_access_grant("mapped with hipMemMap, read-only for device " + std::to_string(handle_device), vmm_address,
                                       "hipMemSetAccess",
                                       [&]() { return hipMemSetAccess(vmm_address, vmm_size, &handle_device_access, 1); })) {
            return EXIT_FAILURE;
        }
        if (vmm_mapped) {
            (void)hipMemUnmap(vmm_address, vmm_size);
        }
        if (vmm_address != nullptr) {
            (void)hipMemAddressFree(vmm_address, vmm_size);
        }
        if (vmm_handle != nullptr) {
            (void)hipMemRelease(vmm_handle);
        }
    }
    return EXIT_SUCCESS;
}

int RocJpegApiNegativeTests::RunTests() {
    if (TestInvalidStreamCreate() || TestInvalidStreamParse () || TestInvalidStreamDestroy() || TestInvalidCreate() ||
        TestCreateSkipsUnparsableDriEntries() || TestInvalidDestroy() ||
        TestInvalidGetImageInfo() || TestInvalidDecode() || TestInvalidDecodeBatched() || TestUnsupportedSamplingDecode() ||
        TestComponentIdentifiers() ||
        TestInvalidGetErrorName() || TestPlanarChromaPitches() || TestInvalidGetDecoderCaps() || TestStreamParseFuzz() ||
        TestCropMatchesFullDecode() || TestOddDimensionChroma() || TestCreateKeepsCurrentDevice() || TestCrossDeviceDecode() ||
        TestInaccessibleDestinationDecode()) {
        std::cerr << "One or more negative tests failed." << std::endl;
        return EXIT_FAILURE;
    } else {
        return EXIT_SUCCESS;
    }
}
