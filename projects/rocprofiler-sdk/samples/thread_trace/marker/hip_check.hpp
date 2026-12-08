// SPDX-License-Identifier: MIT
#pragma once
#include <hip/hip_runtime.h>

#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>

inline int
positive_argument(const char* text)
{
    char* end        = nullptr;
    errno            = 0;
    const long value = std::strtol(text, &end, 10);
    if(errno || end == text || *end || value < 1 || value > INT_MAX)
    {
        std::fprintf(stderr, "invalid positive integer: %s\n", text);
        std::exit(2);
    }
    return static_cast<int>(value);
}

#define CHECK(expr)                                                                                \
    do                                                                                             \
    {                                                                                              \
        hipError_t status_ = (expr);                                                               \
        if(status_ != hipSuccess)                                                                  \
        {                                                                                          \
            std::fprintf(stderr, "%s failed: %s\n", #expr, hipGetErrorString(status_));            \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while(0)
