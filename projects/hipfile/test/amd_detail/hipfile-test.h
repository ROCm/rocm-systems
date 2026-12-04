/* Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 */

#pragma once

// Common hipFile test functionality

#include "hipfile.h"
#include "magic-word.h"
#include "mhip.h"
#include "mmountinfo.h"
#include "msys.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <hip/hip_runtime_api.h>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

// ***********************************************************************
//  ERRORS AND ERROR HANDLING
// ***********************************************************************

// Set a particular hipFile error
constexpr hipFileError_t
HipFileHipError(hipError_t err)
{
    return {hipFileHipDriverError, err};
}

// Set a particular HIP error
constexpr hipFileError_t
HipFileOpError(hipFileOpError_t err)
{
    return {err, hipSuccess};
}

// == overload for hipFileError_t values
inline bool
operator==(const hipFileError_t &lhs, const hipFileError_t &rhs)
{
    return lhs.err == rhs.err && lhs.hip_drv_err == rhs.hip_drv_err;
}

// != overload for hipFileError_t values
inline bool
operator!=(const hipFileError_t &lhs, const hipFileError_t &rhs)
{
    return lhs.err != rhs.err || lhs.hip_drv_err != rhs.hip_drv_err;
}

// << overload for hipFileError_t values
//
// Unused in the test code, but kept here for iostream debugging
#include <ostream>
inline std::ostream &
operator<<(std::ostream &os, const hipFileError_t &rfe)
{
    return os << "hipFileError_t{ err: " << rfe.err << ", hip_drv_err: " << rfe.hip_drv_err << " }";
}

// Convenience "success" value
inline constexpr hipFileError_t HIPFILE_SUCCESS{hipFileSuccess, hipSuccess};

// Convenience "invalid argument" value
inline constexpr hipFileError_t HIPFILE_INVALID_VALUE{hipFileInvalidValue, hipSuccess};

// ***********************************************************************
//  BASE ERROR CLASSES
// ***********************************************************************

// Base class for tests that open the driver
struct HipFileOpened : public ::testing::Test {

    HipFileOpened()
    {
        assert(hipFileUseCount() == 0);
        assert(hipFileDriverOpen() == HIPFILE_SUCCESS);
    }

    virtual ~HipFileOpened() override
    {
        while (hipFileUseCount()) {
            assert(hipFileDriverClose() == HIPFILE_SUCCESS);
        }
        assert(hipFileUseCount() == 0);
    }
};

// Base class for tests that do NOT open the driver
struct HipFileUnopened : public ::testing::Test {

    HipFileUnopened()
    {
        assert(hipFileUseCount() == 0);
    }

    virtual ~HipFileUnopened() override
    {
        while (hipFileUseCount()) {
            assert(hipFileDriverClose() == HIPFILE_SUCCESS);
        }
        assert(hipFileUseCount() == 0);
    }
};

// ***********************************************************************
//  BUFFER FUNCTIONALITY
// ***********************************************************************

/// @brief Set up mocks for buffer registration
void expect_buffer_registration(hipFile::MHip &mhip, hipMemoryType memory_type);

namespace hipFile {
struct MConfiguration;
}
/// @brief Set up mocks for buffer registration
void expect_buffer_registration(hipFile::MHip &mhip, hipFile::MConfiguration &mcfg,
                                hipMemoryType memory_type);

// ***********************************************************************
//  FILE FUNCTIONALITY
// ***********************************************************************

/// @brief Setup mocks for file registration
///
/// Mock methods will return default values
void expect_file_registration(hipFile::MSys &msys, hipFile::MLibMountHelper &mlibmounthelper);

/// @brief Setup mocks for file registration
///
/// Mock methods will return the specified values
void expect_file_registration(hipFile::MSys &msys, hipFile::MLibMountHelper &mlibmounthelper,
                              struct statx stxbuf, int fcntl_flags, hipFile::MountInfo mountinfo);

// ***********************************************************************
//  I/O DATA CHECKS
// ***********************************************************************

// Checks that count bytes in buffer starting at buffer_offset match count
// bytes in expected starting at expected_offset, and that all other bytes in
// buffer are zero. Throws std::invalid_argument if either range doesn't fit
// in its vector.
inline bool
contains_expected_data(const std::vector<uint8_t> &buffer, hoff_t buffer_offset,
                       const std::vector<uint8_t> &expected, hoff_t expected_offset, size_t count)
{
    if (buffer_offset < 0 || count > buffer.size() ||
        static_cast<size_t>(buffer_offset) > buffer.size() - count) {
        throw std::invalid_argument("out of bounds: buffer");
    }
    if (expected_offset < 0 || count > expected.size() ||
        static_cast<size_t>(expected_offset) > expected.size() - count) {
        throw std::invalid_argument("out of bounds: expected");
    }

    const std::span<const uint8_t> all{buffer};
    const auto                     is_zero{[](uint8_t byte) { return byte == 0; }};

    return std::ranges::all_of(all.first(static_cast<size_t>(buffer_offset)), is_zero) &&
           std::ranges::equal(all.subspan(static_cast<size_t>(buffer_offset), count),
                              std::span{expected}.subspan(static_cast<size_t>(expected_offset), count)) &&
           std::ranges::all_of(all.subspan(static_cast<size_t>(buffer_offset) + count), is_zero);
}

// ***********************************************************************
//  ENUM VALUE HELPERS
// ***********************************************************************

namespace {

// Allow either array or vector as input argument
template <typename T, typename U>
    requires(std::is_same_v<typename T::value_type, typename U::value_type>)
auto
set_difference(T lhs, U rhs) -> std::vector<typename T::value_type>
{
    std::sort(lhs.begin(), lhs.end());
    std::sort(rhs.begin(), rhs.end());

    std::vector<typename T::value_type> result;
    result.reserve(std::size(lhs));
    std::set_difference(lhs.begin(), lhs.end(), rhs.begin(), rhs.end(), std::back_inserter(result));
    return result;
}

template <typename T, size_t N, size_t M>
std::vector<T>
set_union(std::array<T, N> lhs, std::array<T, M> rhs)
{
    std::sort(lhs.begin(), lhs.end());
    std::sort(rhs.begin(), rhs.end());

    std::vector<T> result;
    result.reserve(std::size(lhs));
    std::set_union(lhs.begin(), lhs.end(), rhs.begin(), rhs.end(), std::back_inserter(result));
    return result;
}

}

constexpr std::array KnownHipMemoryTypes = {
    hipMemoryTypeDevice,  hipMemoryTypeHost,    hipMemoryTypeArray,
    hipMemoryTypeManaged, hipMemoryTypeUnified, hipMemoryTypeUnregistered,
};

constexpr std::array SupportedFastpathMemoryTypes{hipMemoryTypeDevice};

constexpr std::array SupportedHostMemoryTypes{hipMemoryTypeHost};
