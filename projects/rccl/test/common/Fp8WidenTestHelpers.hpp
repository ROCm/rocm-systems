/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Host helpers for the GPU tests of the fp8 widened ReduceScatter (AICOMRCCL-4020): fp8 encoding for host
// references, and a check, through RCCL's own COLL log, that a call took the widened path.

#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <unistd.h>
#include <unordered_map>

#include "nccl_device/rccl_arch.h"

namespace RcclUnitTesting
{
namespace Fp8WidenTest
{

// The device's own fp8 encoding: OCP on the arches below, FNUZ everywhere else. Host mirror of rcclFp8DeviceIsFnuz
// (archinfo.h), as in common/VerifiableFp8.cpp, since librccl does not export IsArchMatch.
inline bool deviceIsFnuz(const char* gcnArchName)
{
    for(const char* ocpArch : {"gfx950", "gfx1170", "gfx1171", "gfx1200", "gfx1201", RCCL_GFX125X_ARCH_NAMES})
    {
        if(std::strncmp(gcnArchName, ocpArch, std::strlen(ocpArch)) == 0)
            return false;
    }
    return true;
}

// Whether the device's fp8 types are HIP's (rccl_float8.h includes hip_fp8.h for exactly these arches), so the widened
// ReduceScatter narrows without saturation and an overflow comes back as NaN (or infinity for OCP e5m2). Elsewhere
// RCCL's software fp8 types clip to the largest finite value.
inline bool deviceNarrowsWithoutSaturation(const char* gcnArchName)
{
    for(const char* arch : {"gfx942", "gfx950", "gfx1170", "gfx1171", "gfx1200", "gfx1201", RCCL_GFX125X_ARCH_NAMES})
    {
        if(std::strncmp(gcnArchName, arch, std::strlen(arch)) == 0)
            return true;
    }
    return false;
}

// Nearest fp8 value to v >= 0 (round to nearest, ties to even) as a byte, for e4m3 (3 mantissa bits) or e5m2 (2), in
// the OCP or the FNUZ encoding, subnormals included. v must not exceed maxFinite().
inline uint8_t encode(double v, bool e5m2, bool fnuz)
{
    const int mbits  = e5m2 ? 2 : 3;
    const int bias   = (e5m2 ? 15 : 7) + (fnuz ? 1 : 0);
    const int minExp = 1 - bias; // exponent of the smallest normal value
    if(v == 0.0)
        return 0;
    int e;
    std::frexp(v, &e);
    e -= 1; // v = 1.f * 2^e
    if(e < minExp)
    {
        // Subnormal: a multiple of 2^(minExp - mbits). A carry into 1 << mbits is the smallest normal, which the same
        // bit pattern encodes.
        return static_cast<uint8_t>(std::lround(std::nearbyint(std::ldexp(v, mbits - minExp))));
    }
    long mant = std::lround(std::nearbyint((std::ldexp(v, -e) - 1.0) * (1 << mbits)));
    int  exp  = e + bias;
    if(mant == (1 << mbits)) // rounded up into the next binade
    {
        mant = 0;
        ++exp;
    }
    return static_cast<uint8_t>((exp << mbits) | mant);
}

inline double decode(uint8_t b, bool e5m2, bool fnuz)
{
    const int mbits = e5m2 ? 2 : 3;
    const int bias  = (e5m2 ? 15 : 7) + (fnuz ? 1 : 0);
    const int mant  = b & ((1 << mbits) - 1);
    const int exp   = (b >> mbits) & (e5m2 ? 31 : 15);
    if(exp == 0)
        return std::ldexp(double(mant), 1 - bias - mbits);
    return (1.0 + double(mant) / (1 << mbits)) * std::ldexp(1.0, exp - bias);
}

// Largest finite value, and half of the smallest subnormal: the value x/nRanks must stay above for fp8 avg's prescale.
inline double maxFinite(bool e5m2, bool fnuz)
{
    return e5m2 ? 57344.0 : (fnuz ? 240.0 : 448.0);
}
inline double halfMinSubnormal(bool e5m2, bool fnuz)
{
    const int mbits = e5m2 ? 2 : 3;
    const int bias  = (e5m2 ? 15 : 7) + (fnuz ? 1 : 0);
    return std::ldexp(1.0, 1 - bias - mbits - 1);
}

// The overflow result of a non-saturating conversion: NaN, or infinity for OCP e5m2.
inline bool isOverflow(uint8_t b, bool e5m2, bool fnuz)
{
    if(fnuz)
        return b == 0x80;
    return e5m2 ? (b & 0x7f) >= 0x7c : (b & 0x7f) == 0x7f;
}

// Environment for an isolated child whose widened calls are checked with countWidenedCalls(): RCCL's COLL log goes to
// a per-process file, DDA is off so it cannot take the call, and widening starts at 3 ranks so a single node widens.
inline std::unordered_map<std::string, std::string> logEnv()
{
    return {{"NCCL_DEBUG", "INFO"},
            {"NCCL_DEBUG_SUBSYS", "COLL"},
            {"NCCL_DEBUG_FILE", "/tmp/rccl_fp8widen.%p.log"},
            {"RCCL_DDA_ENABLE", "0"},
            {"RCCL_FP8_RS_WIDEN_MIN_RANKS", "3"}};
}

// Number of "fp8 widened to float" lines this process logged under logEnv(), or -1 without a log. Removes the log.
inline int countWidenedCalls()
{
    const std::string logPath = "/tmp/rccl_fp8widen." + std::to_string(getpid()) + ".log";
    std::ifstream     log(logPath);
    if(!log.good())
        return -1;
    int         widened = 0;
    std::string line;
    while(std::getline(log, line))
        widened += line.find("fp8 widened to float") != std::string::npos;
    log.close();
    std::remove(logPath.c_str());
    return widened;
}

} // namespace Fp8WidenTest
} // namespace RcclUnitTesting
