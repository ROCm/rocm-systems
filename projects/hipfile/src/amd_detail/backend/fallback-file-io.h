/* Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include "hipfile.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <sys/types.h>

namespace hipFile {
class IFile;
struct Sys;
enum class IoType;

/// @internal Positional I/O on one fallback transfer's host staging buffers.
class FallbackFileIo {
public:
    FallbackFileIo(const Sys &sys, const IFile &file);
    ssize_t transfer(IoType type, void *data, size_t count, hoff_t offset);

private:
    const Sys         &sys;
    int                buffered_fd;
    std::optional<int> direct_fd;
    uint32_t           memory_alignment;
    uint32_t           offset_alignment;
};

}
