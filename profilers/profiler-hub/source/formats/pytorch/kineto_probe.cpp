// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "kineto_probe.hpp"
#include "kineto_format.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace profiler_hub::pytorch
{
namespace
{
constexpr std::size_t k_text_probe_bytes = std::size_t{ 64 } * 1024;

// How far past the window a schemaVersion value is read on when the window ends inside
// it.
constexpr std::size_t k_version_read_on_bytes = 256;

constexpr std::string_view k_version_key = "\"schemaVersion\"";

// The text of one file, plain or gzip, read front to back. The members of a gzip file are
// one text, as the loader reads them.
class text_source_t
{
public:
    [[nodiscard]] static std::unique_ptr<text_source_t> open(const std::string& path,
                                                             const file_system& fs,
                                                             const gzip_codec&  codec)
    {
        auto file = fs.open_read(path);
        if(!file) return nullptr;

        unsigned char head[2] = {};
        const auto    n       = file->read(head, sizeof(head));
        if(file->read_error() || !file->rewind()) return nullptr;
        const bool gzip = n == sizeof(head) && head[0] == 0x1f && head[1] == 0x8b;
        return std::unique_ptr<text_source_t>{ new text_source_t{
            std::move(file), codec, gzip } };
    }

    // Appends up to @p max_bytes of text; fewer only at the end of the file. False when
    // the file cannot be read or is not valid gzip.
    bool read(std::string& text, std::size_t max_bytes)
    {
        const std::size_t start = text.size();
        text.resize(start + max_bytes);
        std::size_t produced = 0;
        const bool  ok = m_gzip ? read_gzip(text.data() + start, max_bytes, produced)
                                : read_plain(text.data() + start, max_bytes, produced);
        text.resize(start + produced);
        return ok;
    }

private:
    text_source_t(std::unique_ptr<input_file> file, const gzip_codec& codec, bool gzip)
    : m_file{ std::move(file) }
    , m_codec{ codec }
    , m_gzip{ gzip }
    , m_in(gzip ? std::size_t{ 16 } * 1024 : 0)
    {}

    bool read_plain(char* out, std::size_t size, std::size_t& produced)
    {
        produced = m_file->read(out, size);
        return !m_file->read_error();
    }

    bool read_gzip(char* out, std::size_t size, std::size_t& produced)
    {
        if(!m_stream)
        {
            m_stream = m_codec.open_stream();
            if(!m_stream) return false;
        }

        while(produced < size)
        {
            if(m_buffers.avail_in == 0)
            {
                m_buffers.avail_in = m_file->read(m_in.data(), m_in.size());
                m_buffers.next_in  = m_in.data();
                if(m_file->read_error()) return false;
                if(m_buffers.avail_in == 0) return true;
            }
            if(m_member_ended)
            {
                while(m_buffers.avail_in != 0 && *m_buffers.next_in == 0)
                {
                    ++m_buffers.next_in;
                    --m_buffers.avail_in;
                }
                if(m_buffers.avail_in == 0) continue;
                if(!m_stream->reset()) return false;
                m_member_ended = false;
            }
            m_buffers.next_out  = reinterpret_cast<unsigned char*>(out) + produced;
            m_buffers.avail_out = size - produced;
            const auto r        = m_stream->inflate(m_buffers);
            produced            = size - m_buffers.avail_out;
            if(r == gzip_status_t::stream_end)
            {
                m_member_ended = true;
            }
            else if(r != gzip_status_t::ok)
            {
                return false;
            }
        }
        return true;
    }

    std::unique_ptr<input_file>  m_file;
    const gzip_codec&            m_codec;
    bool                         m_gzip;
    std::unique_ptr<gzip_stream> m_stream;
    std::vector<unsigned char>   m_in;
    gzip_buffers_t               m_buffers{};
    bool                         m_member_ended = false;
};

// The first 64 KiB of text; false when the file cannot be read or holds no text.
bool
read_window(text_source_t& source, std::string& text)
{
    return source.read(text, k_text_probe_bytes) && !text.empty();
}

// True when the last whole "schemaVersion" key in @p window is followed by nothing but
// the rest of its value: spaces, a colon, digits up to the end of the window.
bool
version_may_continue(std::string_view window)
{
    const auto at = window.rfind(k_version_key);
    if(at == std::string_view::npos) return false;
    auto rest = window.substr(at + k_version_key.size());
    rest.remove_prefix(std::min(rest.find_first_not_of(" \t\r\n"), rest.size()));
    if(rest.empty()) return true;
    if(rest.front() != ':') return false;
    rest.remove_prefix(1);
    rest.remove_prefix(std::min(rest.find_first_not_of(" \t\r\n"), rest.size()));
    return rest.find_first_not_of("0123456789") == std::string_view::npos;
}
}  // namespace

bool
kineto_prefix_matches(const std::string& path,
                      const file_system& fs,
                      const gzip_codec&  codec)
{
    try
    {
        const auto  source = text_source_t::open(path, fs, codec);
        std::string text;
        return source && read_window(*source, text) && looks_like_kineto(text);
    } catch(...)
    {
        return false;
    }
}

reader_types::file_probe_result_t
probe_kineto(const std::string& path, const file_system& fs, const gzip_codec& codec)
{
    reader_types::file_probe_result_t result;
    result.status       = PH_RESULT_INVALID_FILE;
    result.trace_schema = reader_types::trace_schema_t::pytorch_kineto;
    try
    {
        const auto  source = text_source_t::open(path, fs, codec);
        std::string text;
        if(!source || !read_window(*source, text)) return result;

        std::uint32_t version = schema_version_in_prefix(text);
        if(version == 0 && text.size() == k_text_probe_bytes &&
           version_may_continue(text))
        {
            // The window ends inside the value of a key it holds: read the rest of it. A
            // key that starts past the window is not one the window holds.
            const std::size_t window_size = text.size();
            if(!source->read(text, k_version_read_on_bytes)) return result;
            text.resize(std::min(text.size(), text.find(k_version_key, window_size)));
            version = schema_version_in_prefix(text);
        }
        result.schema_version.major = version;
        result.status               = PH_RESULT_SUCCESS;
    } catch(...)
    {
        result.schema_version.major = 0;
    }
    return result;
}
}  // namespace profiler_hub::pytorch
