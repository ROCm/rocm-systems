// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "kineto_production.hpp"
#include "utility.hpp"

#include <zlib.h>

#include <cstdio>
#include <memory>
#include <utility>

namespace profiler_hub::pytorch
{
namespace
{
class stdio_file final : public input_file
{
public:
    explicit stdio_file(std::FILE* fp)
    : m_fp{ fp }
    {}

    std::size_t read(void* out, std::size_t size) override
    {
        return std::fread(out, 1, size, m_fp.get());
    }

    bool rewind() override { return std::fseek(m_fp.get(), 0, SEEK_SET) == 0; }

    [[nodiscard]] bool read_error() const override
    {
        return std::ferror(m_fp.get()) != 0;
    }

private:
    std::unique_ptr<std::FILE, common::file_closer> m_fp;
};

class stdio_file_system final : public file_system
{
public:
    [[nodiscard]] std::unique_ptr<input_file> open_read(
        const std::string& path) const override
    {
        std::FILE* fp = std::fopen(path.c_str(), "rb");
        if(fp == nullptr) return nullptr;
        return std::make_unique<stdio_file>(fp);
    }
};

class zlib_stream final : public gzip_stream
{
public:
    zlib_stream()                              = default;
    zlib_stream(const zlib_stream&)            = delete;
    zlib_stream& operator=(const zlib_stream&) = delete;
    zlib_stream(zlib_stream&&)                 = delete;
    zlib_stream& operator=(zlib_stream&&)      = delete;

    ~zlib_stream() override
    {
        if(m_ready) inflateEnd(&m_zs);
    }

    bool init()
    {
        m_ready = inflateInit2(&m_zs, 15 + 16) == Z_OK;
        return m_ready;
    }

    gzip_status_t inflate(gzip_buffers_t& buffers) override
    {
        m_zs.next_in      = buffers.next_in;
        m_zs.avail_in     = static_cast<uInt>(buffers.avail_in);
        m_zs.next_out     = buffers.next_out;
        m_zs.avail_out    = static_cast<uInt>(buffers.avail_out);
        const int r       = ::inflate(&m_zs, Z_NO_FLUSH);
        buffers.next_in   = m_zs.next_in;
        buffers.avail_in  = m_zs.avail_in;
        buffers.next_out  = m_zs.next_out;
        buffers.avail_out = m_zs.avail_out;
        switch(r)
        {
            case Z_OK: return gzip_status_t::ok;
            case Z_STREAM_END: return gzip_status_t::stream_end;
            case Z_BUF_ERROR: return gzip_status_t::buf_error;
            default: return gzip_status_t::error;
        }
    }

    bool reset() override { return inflateReset(&m_zs) == Z_OK; }

    [[nodiscard]] const char* message() const override { return m_zs.msg; }

private:
    z_stream m_zs{};
    bool     m_ready = false;
};

class zlib_gzip_codec final : public gzip_codec
{
public:
    [[nodiscard]] std::unique_ptr<gzip_stream> open_stream() const override
    {
        auto stream = std::make_unique<zlib_stream>();
        if(!stream->init()) return nullptr;
        return stream;
    }
};
}  // namespace

const file_system&
production_file_system()
{
    static const stdio_file_system instance;
    return instance;
}

const gzip_codec&
production_gzip_codec()
{
    static const zlib_gzip_codec instance;
    return instance;
}
}  // namespace profiler_hub::pytorch
