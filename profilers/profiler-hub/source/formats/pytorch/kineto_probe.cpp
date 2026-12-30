// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "kineto_probe.hpp"
#include "kineto_format.hpp"

#include <memory>
#include <vector>

namespace profiler_hub::pytorch
{
namespace
{
constexpr std::size_t k_text_probe_bytes = std::size_t{ 64 } * 1024;

bool
read_plain_prefix(input_file& file, std::string& text)
{
    text.resize(k_text_probe_bytes);
    text.resize(file.read(text.data(), text.size()));
    return !file.read_error() && !text.empty();
}

bool
read_gzip_prefix(input_file& file, const gzip_codec& codec, std::string& text)
{
    const auto stream = codec.open_stream();
    if(!stream) return false;

    std::vector<unsigned char> in(std::size_t{ 16 } * 1024);
    text.resize(k_text_probe_bytes);
    gzip_buffers_t buffers{};
    std::size_t    produced = 0;
    bool           ok       = true;

    while(produced < text.size())
    {
        if(buffers.avail_in == 0)
        {
            buffers.avail_in = file.read(in.data(), in.size());
            buffers.next_in  = in.data();
            if(file.read_error())
            {
                ok = false;
                break;
            }
            if(buffers.avail_in == 0) break;
        }
        buffers.next_out  = reinterpret_cast<unsigned char*>(text.data()) + produced;
        buffers.avail_out = text.size() - produced;
        const auto r      = stream->inflate(buffers);
        produced          = text.size() - buffers.avail_out;
        if(r == gzip_status_t::stream_end) break;
        if(r != gzip_status_t::ok)
        {
            ok = false;
            break;
        }
    }

    text.resize(produced);
    return ok && produced > 0;
}

bool
read_prefix(const std::string& path,
            const file_system& fs,
            const gzip_codec&  codec,
            std::string&       text)
{
    const auto file = fs.open_read(path);
    if(!file) return false;

    unsigned char head[2] = {};
    const auto    n       = file->read(head, sizeof(head));
    if(file->read_error() || !file->rewind()) return false;
    const bool gzip = n == sizeof(head) && head[0] == 0x1f && head[1] == 0x8b;
    return gzip ? read_gzip_prefix(*file, codec, text) : read_plain_prefix(*file, text);
}
}  // namespace

bool
kineto_prefix_matches(const std::string& path,
                      const file_system& fs,
                      const gzip_codec&  codec)
{
    try
    {
        std::string text;
        return read_prefix(path, fs, codec, text) && looks_like_kineto(text);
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
        std::string text;
        if(read_prefix(path, fs, codec, text))
        {
            result.schema_version.major = schema_version_in_prefix(text);
            result.status               = PH_RESULT_SUCCESS;
        }
    } catch(...)
    {
        result.schema_version.major = 0;
    }
    return result;
}
}  // namespace profiler_hub::pytorch
