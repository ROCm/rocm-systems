// MIT License
//
// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

#include "internal.hpp"

#include <algorithm>
#include <cstring>

namespace rocprofiler::codeobj::memfd
{
namespace
{
constexpr uint64_t prime1 = 11400714785074694791ull;
constexpr uint64_t prime2 = 14029467366897019727ull;
constexpr uint64_t prime3 = 1609587929392839161ull;
constexpr uint64_t prime4 = 9650029242287828579ull;
constexpr uint64_t prime5 = 2870177450012600261ull;

uint64_t
rotate(uint64_t value, unsigned bits)
{
    return (value << bits) | (value >> (64 - bits));
}

uint64_t
read64(const uint8_t* data)
{
    uint64_t value = 0;
    std::memcpy(&value, data, sizeof(value));
    return value;
}

uint64_t
round(uint64_t accumulator, uint64_t input)
{
    accumulator += input * prime2;
    accumulator = rotate(accumulator, 31);
    return accumulator * prime1;
}

uint64_t
merge(uint64_t accumulator, uint64_t value)
{
    accumulator ^= round(0, value);
    return accumulator * prime1 + prime4;
}
}  // namespace

uint64_t
xxh64(const void* data, size_t size, uint64_t seed)
{
    const auto*   bytes = static_cast<const uint8_t*>(data);
    const uint8_t empty = 0;
    if(bytes == nullptr)
    {
        if(size != 0) return 0;
        bytes = &empty;
    }
    const auto* end  = bytes + size;
    uint64_t    hash = 0;
    if(size >= 32)
    {
        uint64_t    v1    = seed + prime1 + prime2;
        uint64_t    v2    = seed + prime2;
        uint64_t    v3    = seed;
        uint64_t    v4    = seed - prime1;
        const auto* limit = end - 32;
        while(bytes <= limit)
        {
            v1 = round(v1, read64(bytes));
            v2 = round(v2, read64(bytes + 8));
            v3 = round(v3, read64(bytes + 16));
            v4 = round(v4, read64(bytes + 24));
            bytes += 32;
        }
        hash = rotate(v1, 1) + rotate(v2, 7) + rotate(v3, 12) + rotate(v4, 18);
        hash = merge(hash, v1);
        hash = merge(hash, v2);
        hash = merge(hash, v3);
        hash = merge(hash, v4);
    }
    else
        hash = seed + prime5;
    hash += size;

    while(static_cast<size_t>(end - bytes) >= 8)
    {
        hash ^= round(0, read64(bytes));
        hash = rotate(hash, 27) * prime1 + prime4;
        bytes += 8;
    }
    if(static_cast<size_t>(end - bytes) >= 4)
    {
        uint32_t value = 0;
        std::memcpy(&value, bytes, sizeof(value));
        hash ^= static_cast<uint64_t>(value) * prime1;
        hash = rotate(hash, 23) * prime2 + prime3;
        bytes += 4;
    }
    while(bytes < end)
    {
        hash ^= static_cast<uint64_t>(*bytes++) * prime5;
        hash = rotate(hash, 11) * prime1;
    }
    hash ^= hash >> 33;
    hash *= prime2;
    hash ^= hash >> 29;
    hash *= prime3;
    return hash ^ (hash >> 32);
}
}  // namespace rocprofiler::codeobj::memfd
