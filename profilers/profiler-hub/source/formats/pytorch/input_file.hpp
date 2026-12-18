// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <memory>
#include <string>

namespace profiler_hub::pytorch
{
/** @brief One open input file, read front to back. */
class input_file
{
public:
    input_file()          = default;
    virtual ~input_file() = default;

    input_file(const input_file&)            = delete;
    input_file& operator=(const input_file&) = delete;
    input_file(input_file&&)                 = delete;
    input_file& operator=(input_file&&)      = delete;

    /** @brief Reads up to @p size bytes as fread does: fewer only at end of data or on
     *         a read error. */
    virtual std::size_t read(void* out, std::size_t size) = 0;

    /** @brief Seeks to the start; false on failure. */
    virtual bool rewind() = 0;

    /** @brief True once a read has failed, as ferror reports it. */
    [[nodiscard]] virtual bool read_error() const { return false; }
};

/** @brief Opens input files. */
class file_system
{
public:
    file_system()          = default;
    virtual ~file_system() = default;

    file_system(const file_system&)            = delete;
    file_system& operator=(const file_system&) = delete;
    file_system(file_system&&)                 = delete;
    file_system& operator=(file_system&&)      = delete;

    /** @brief The file opened for reading; null when it cannot be opened. */
    [[nodiscard]] virtual std::unique_ptr<input_file> open_read(
        const std::string& path) const = 0;
};
}  // namespace profiler_hub::pytorch
