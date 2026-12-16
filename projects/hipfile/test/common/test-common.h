/* Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "hipfile.h"
#include "hipfile-span.h"
#include "magic-word.h"

#include <bit>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <format>
#include <iostream>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>

constexpr hipFileError_t
HipFileOpError(hipFileOpError_t err)
{
    return {err, hipSuccess};
}

constexpr hipFileError_t
HipFileDriverError(hipError_t err)
{
    return {hipFileHipDriverError, err};
}

inline bool
operator==(const hipFileError_t &lhs, const hipFileError_t &rhs)
{
    return lhs.err == rhs.err && lhs.hip_drv_err == rhs.hip_drv_err;
}

inline std::ostream &
operator<<(std::ostream &os, const hipFileError_t &hfe)
{
    return os << "hipFileError_t{ err: " << hfe.err << ", hip_drv_err: " << hfe.hip_drv_err << " }";
}

// Convenience "success" value
inline constexpr hipFileError_t HIPFILE_SUCCESS{hipFileSuccess, hipSuccess};

inline void
rfill(void *buffer, uint64_t len, uint32_t seed = 97)
{
    std::mt19937                            gen(seed);
    std::uniform_int_distribution<uint16_t> dist(0, 255);

    for (uint8_t &byte : hipFile::spanFromPointer(static_cast<uint8_t *>(buffer), len)) {
        byte = static_cast<uint8_t>(dist(gen));
    }
}

/// @brief A temporary file that is closed (and deleted) when the object is
///        destroyed. It can be moved but not copied, since only one object
///        can own the file descriptor.
struct Tmpfile {
    int         fd{-1};
    std::string path;

    Tmpfile() : Tmpfile{"."}
    {
    }

    /*!
     * \warning The constructor is NOT thread-safe and can result in
     *          interleaved calls to `umask()`
     */
    explicit Tmpfile(std::string directory) : path{std::move(directory)}
    {
        // Security analyzers will be sad if you don't set umask 0077
        // before creating temporary files
        mode_t old_umask = umask(S_IRWXG | S_IRWXO);

        path += "/hipFile.XXXXXX";
        fd = mkstemp(path.data());
        if (fd == -1) {
            int mkstemp_err{errno};
            umask(old_umask);
            throw std::runtime_error(
                std::format("Could not create temporary file {}: {}", path, std::strerror(mkstemp_err)));
        }

        umask(old_umask);

#ifdef __HIP_PLATFORM_AMD__
        if (unlink(path.c_str()) == -1) {
            close(fd);
            throw std::runtime_error("Could not unlink temporary file");
        }
#endif
    }

    Tmpfile(const Tmpfile &)            = delete;
    Tmpfile &operator=(const Tmpfile &) = delete;

    Tmpfile(Tmpfile &&other) noexcept : fd{std::exchange(other.fd, -1)}, path{std::move(other.path)}
    {
    }

    Tmpfile &operator=(Tmpfile &&other) noexcept
    {
        if (this != &other) {
            reset();
            fd   = std::exchange(other.fd, -1);
            path = std::move(other.path);
        }
        return *this;
    }

    ~Tmpfile()
    {
        reset();
    }

private:
    /// Closes the file, if this object owns one
    void reset() noexcept
    {
        if (fd == -1) {
            return;
        }
#ifdef __HIP_PLATFORM_NVIDIA__
        unlink(path.c_str());
#endif
        close(fd);
        fd = -1;
    }
};

/// @brief Round value to the next multiple of align. Align _must_ be a power of 2.
/// @param value The value to round up.
/// @param align Value will be rounded up to a multiple of align.
/// @return Value rounded up to a multiple of align.
static inline size_t
align_up(size_t value, size_t align)
{
    if (std::popcount(align) != 1) {
        throw std::invalid_argument("align must be a power of 2");
    }
    return (value + align - 1) & ~(align - 1);
}
