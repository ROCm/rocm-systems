/* Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <cstddef>
#include <stdexcept>

/* Rocr wraps the ROCr (HSA runtime) APIs used by the hipFile library, so that unit tests can mock them.
 *
 * As with Hip, the wrapper methods throw a RuntimeError if the wrapped function fails instead of
 * returning a status. They rely on the HIP runtime having initialized ROCr, which it has by the time
 * hipFile holds a device buffer.
 */

namespace hipFile {

struct Rocr {
    virtual ~Rocr() = default;

    /// @brief Copy between host and device memory, or within device memory, and wait for the copy
    ///
    /// The copy runs on ROCr's own queues, not on a HIP stream, so it doesn't wait for work queued on
    /// any HIP stream.
    /// @param dst Start of the destination region
    /// @param src Start of the source region
    /// @param size Number of bytes to copy
    /// @throws RuntimeError if the copy fails
    virtual void hsa_memory_copy(void *dst, const void *src, size_t size) const;

    struct RuntimeError : public std::runtime_error {
        /// The hsa_status_t the failing call returned
        int status;

        explicit RuntimeError(int _status) : std::runtime_error("ROCr Runtime Error"), status(_status)
        {
        }
    };
};

}
