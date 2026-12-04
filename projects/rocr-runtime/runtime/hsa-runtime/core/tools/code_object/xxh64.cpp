////////////////////////////////////////////////////////////////////////////////
//
// The University of Illinois/NCSA
// Open Source License (NCSA)
//
// Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// Developed by:
//
//                 AMD Research and AMD HSA Software Development
//
//                 Advanced Micro Devices, Inc.
//
//                 www.amd.com
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to
// deal in the Software without restriction, including without limitation
// the rights to use, copy, modify, merge, publish, distribute, sublicense,
// and/or sell copies of the Software, and to permit persons to whom the
// Software is furnished to do so, subject to the following conditions:
//
//  - Redistributions of source code must retain the above copyright notice,
//    this list of conditions and the following disclaimers.
//  - Redistributions in binary form must reproduce the above copyright
//    notice, this list of conditions and the following disclaimers in the
//    documentation and/or other materials provided with the distribution.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
// THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.
//
////////////////////////////////////////////////////////////////////////////////

#include "core/tools/code_object/xxh64.hpp"

#include <stdexcept>

namespace rocr {
namespace core {
namespace tools {
namespace {

constexpr uint64_t prime1 = 11400714785074694791ull;
constexpr uint64_t prime2 = 14029467366897019727ull;
constexpr uint64_t prime3 = 1609587929392839161ull;
constexpr uint64_t prime4 = 9650029242287828579ull;
constexpr uint64_t prime5 = 2870177450012600261ull;

uint64_t RotateLeft(uint64_t value, unsigned shift) {
  return (value << shift) | (value >> (64 - shift));
}

uint32_t Read32(const uint8_t* p) {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
      (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

uint64_t Read64(const uint8_t* p) {
  return static_cast<uint64_t>(Read32(p)) | (static_cast<uint64_t>(Read32(p + 4)) << 32);
}

uint64_t Round(uint64_t accumulator, uint64_t input) {
  accumulator += input * prime2;
  accumulator = RotateLeft(accumulator, 31);
  return accumulator * prime1;
}

uint64_t MergeRound(uint64_t accumulator, uint64_t value) {
  accumulator ^= Round(0, value);
  return accumulator * prime1 + prime4;
}

}  // namespace

uint64_t Xxh64(const void* data, size_t size, uint64_t seed) {
  static const uint8_t empty = 0;
  if (data == nullptr) {
    if (size != 0) throw std::invalid_argument("Xxh64 data is null with nonzero size");
    data = &empty;
  }
  const auto* p = static_cast<const uint8_t*>(data);
  const auto* end = p + size;
  uint64_t hash = 0;

  if (size >= 32) {
    uint64_t v1 = seed + prime1 + prime2;
    uint64_t v2 = seed + prime2;
    uint64_t v3 = seed;
    uint64_t v4 = seed - prime1;
    do {
      v1 = Round(v1, Read64(p));
      v2 = Round(v2, Read64(p + 8));
      v3 = Round(v3, Read64(p + 16));
      v4 = Round(v4, Read64(p + 24));
      p += 32;
    } while (static_cast<size_t>(end - p) >= 32);
    hash = RotateLeft(v1, 1) + RotateLeft(v2, 7) + RotateLeft(v3, 12) + RotateLeft(v4, 18);
    hash = MergeRound(hash, v1);
    hash = MergeRound(hash, v2);
    hash = MergeRound(hash, v3);
    hash = MergeRound(hash, v4);
  } else {
    hash = seed + prime5;
  }

  hash += static_cast<uint64_t>(size);
  while (static_cast<size_t>(end - p) >= 8) {
    hash ^= Round(0, Read64(p));
    hash = RotateLeft(hash, 27) * prime1 + prime4;
    p += 8;
  }
  if (static_cast<size_t>(end - p) >= 4) {
    hash ^= static_cast<uint64_t>(Read32(p)) * prime1;
    hash = RotateLeft(hash, 23) * prime2 + prime3;
    p += 4;
  }
  while (p != end) {
    hash ^= static_cast<uint64_t>(*p) * prime5;
    hash = RotateLeft(hash, 11) * prime1;
    ++p;
  }

  hash ^= hash >> 33;
  hash *= prime2;
  hash ^= hash >> 29;
  hash *= prime3;
  hash ^= hash >> 32;
  return hash;
}

}  // namespace tools
}  // namespace core
}  // namespace rocr
