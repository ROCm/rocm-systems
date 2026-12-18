// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

// A fake input_file and file_system for the Kineto tests. Plain C++: no zlib, no Kineto
// code, so it builds with Kineto on and off.
//
// What a caller scripts (one fake_file_script_t per path):
//   - the bytes: bytes_of(text), real_file_bytes(path), or generated(size, fn), which
//     makes the bytes on demand and never holds them;
//   - end_after(k): the data ends after k bytes (a truncated file; read_error() stays
//     false);
//   - fail_at(k): a read that reaches byte k fails (read_error() turns true);
//   - failing_rewind(): rewind() returns false;
//   - opens_once(): the first open succeeds and every later open of the path fails.
// A path with no script opens to null.
//
// The counters live in fake_file_stats_t, owned by a shared_ptr, so they can be read
// after the file and the file system are gone (open_read is const and hands out a
// unique_ptr, so the object that counted is destroyed before the test looks).
//
// Semantics are those of fread / fseek(…, 0) / ferror: read returns fewer bytes than
// asked only at the end of the data or when the scripted failure is reached; rewind
// restores every consumed byte; the error indicator stays set across a rewind, as it does
// across fseek.

#include "formats/pytorch/input_file.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace profiler_hub::test
{

struct fake_file_stats_t
{
    std::vector<std::string> opened_paths;  // every open_read call, in order, null or not
    std::map<std::string, std::size_t> opens_by_path;
    std::size_t                        open_calls = 0;
    std::size_t   opens_ok        = 0;  // open_read calls that returned a file
    std::size_t   closes          = 0;  // files destroyed
    std::size_t   read_calls      = 0;
    std::uint64_t bytes_delivered = 0;
    std::size_t   largest_request = 0;  // the largest size any read asked for
    std::size_t   rewind_calls    = 0;
    std::size_t   rewind_failures = 0;
};

struct fake_file_script_t
{
    std::shared_ptr<const std::string>
                  bytes;  // scripted or real bytes, when not generated
    std::uint64_t size = 0;
    std::function<unsigned char(std::uint64_t)> generator;  // the byte at an offset

    std::optional<std::uint64_t> end_at;   // the data ends after this many bytes
    std::optional<std::uint64_t> fail_at;  // a read that reaches this byte fails
    bool                         rewind_fails = false;
    std::optional<std::size_t>   max_opens;  // opens that succeed; later ones return null

    fake_file_script_t& end_after(std::uint64_t k)
    {
        end_at = k;
        return *this;
    }
    fake_file_script_t& fails_at(std::uint64_t k)
    {
        fail_at = k;
        return *this;
    }
    fake_file_script_t& failing_rewind()
    {
        rewind_fails = true;
        return *this;
    }
    fake_file_script_t& opens_once()
    {
        max_opens = 1;
        return *this;
    }
};

/** A file that holds exactly @p text. */
[[nodiscard]] inline fake_file_script_t
bytes_of(std::string text)
{
    fake_file_script_t script;
    script.size  = text.size();
    script.bytes = std::make_shared<const std::string>(std::move(text));
    return script;
}

/** A file that holds the bytes of the real file at @p path, read once here. */
[[nodiscard]] inline fake_file_script_t
real_file_bytes(const std::string& path)
{
    std::ifstream input{ path, std::ios::binary };
    return bytes_of(std::string{ std::istreambuf_iterator<char>{ input },
                                 std::istreambuf_iterator<char>{} });
}

/** A file of @p size bytes whose byte at offset i is @p byte_at(i); never held whole. */
[[nodiscard]] inline fake_file_script_t
generated(std::uint64_t size, std::function<unsigned char(std::uint64_t)> byte_at)
{
    fake_file_script_t script;
    script.size      = size;
    script.generator = std::move(byte_at);
    return script;
}

class fake_input_file final : public pytorch::input_file
{
public:
    fake_input_file(std::shared_ptr<fake_file_stats_t> stats, fake_file_script_t script)
    : m_stats{ std::move(stats) }
    , m_script{ std::move(script) }
    {
        m_limit = m_script.size;
        if(m_script.end_at) m_limit = std::min(m_limit, *m_script.end_at);
        if(m_script.fail_at && *m_script.fail_at <= m_limit)
        {
            m_limit   = *m_script.fail_at;
            m_failing = true;
        }
    }

    ~fake_input_file() override { ++m_stats->closes; }

    std::size_t read(void* out, std::size_t size) override
    {
        ++m_stats->read_calls;
        m_stats->largest_request      = std::max(m_stats->largest_request, size);
        const std::uint64_t available = m_limit - m_pos;
        const std::size_t   count =
            static_cast<std::size_t>(std::min<std::uint64_t>(size, available));
        auto* dest = static_cast<unsigned char*>(out);
        for(std::size_t i = 0; i < count; ++i)
        {
            dest[i] = byte_at(m_pos + i);
        }
        m_pos += count;
        m_stats->bytes_delivered += count;
        if(count < size && m_failing) m_error = true;
        return count;
    }

    bool rewind() override
    {
        ++m_stats->rewind_calls;
        if(m_script.rewind_fails)
        {
            ++m_stats->rewind_failures;
            return false;
        }
        m_pos = 0;
        return true;
    }

    [[nodiscard]] bool read_error() const override { return m_error; }

private:
    [[nodiscard]] unsigned char byte_at(std::uint64_t offset) const
    {
        if(m_script.generator) return m_script.generator(offset);
        return static_cast<unsigned char>(
            (*m_script.bytes)[static_cast<std::size_t>(offset)]);
    }

    std::shared_ptr<fake_file_stats_t> m_stats;
    fake_file_script_t                 m_script;
    std::uint64_t                      m_limit   = 0;
    std::uint64_t                      m_pos     = 0;
    bool                               m_failing = false;
    bool                               m_error   = false;
};

class fake_file_system final : public pytorch::file_system
{
public:
    fake_file_system()
    : m_stats{ std::make_shared<fake_file_stats_t>() }
    {}

    /** Makes @p path openable with @p script (replaces an earlier script). */
    fake_file_system& add(const std::string& path, fake_file_script_t script)
    {
        m_scripts.insert_or_assign(path, std::move(script));
        return *this;
    }

    [[nodiscard]] const std::shared_ptr<fake_file_stats_t>& stats() const
    {
        return m_stats;
    }

    [[nodiscard]] std::unique_ptr<pytorch::input_file> open_read(
        const std::string& path) const override
    {
        ++m_stats->open_calls;
        m_stats->opened_paths.push_back(path);
        const std::size_t earlier = m_stats->opens_by_path[path]++;
        const auto        it      = m_scripts.find(path);
        if(it == m_scripts.end()) return nullptr;
        if(it->second.max_opens && earlier >= *it->second.max_opens) return nullptr;
        ++m_stats->opens_ok;
        return std::make_unique<fake_input_file>(m_stats, it->second);
    }

private:
    std::map<std::string, fake_file_script_t> m_scripts;
    std::shared_ptr<fake_file_stats_t>        m_stats;
};

}  // namespace profiler_hub::test
