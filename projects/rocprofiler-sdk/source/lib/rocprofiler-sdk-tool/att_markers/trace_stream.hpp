// SPDX-License-Identifier: MIT
#pragma once

#include "stream_writer.hpp"

#include <rocprofiler-sdk/experimental/thread-trace/core.h>
#include <nlohmann/json.hpp>

#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>

namespace rocprofiler::tool::att_markers
{
namespace fs = std::filesystem;
using json   = nlohmann::json;

inline std::ofstream
output(const fs::path& path)
{
    std::ofstream out;
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.open(path, std::ios::binary);
    return out;
}

// A worker owns its input only until the callback returns. Write the common, in-order case
// straight from that input. Never wait for another SDK callback to release a staging buffer.
class TraceStream
{
public:
    explicit TraceStream(fs::path path)
    : path_(std::move(path))
    {}

    void receive(const rocprofiler_thread_trace_shader_data_t& chunk, size_t memory_limit)
    {
        if(chunk.read_offset > chunk.data_size || (chunk.data_size && !chunk.data))
            throw std::runtime_error("invalid trace chunk");
        const std::string_view bytes{chunk.data_size ? static_cast<const char*>(chunk.data) : "",
                                     chunk.data_size};
        std::lock_guard lock(mutex_);
        if(!file_) file_ = std::make_unique<StreamWriter>(path_);
        for(auto ts : {chunk.start_timestamp, chunk.end_timestamp})
            if(ts.gpu_clock && ts.system_clock) clocks_.emplace_back(ts.gpu_clock, ts.system_clock);

        // read_offset is for decoding an isolated chunk. In a continuous trace those prefix
        // bytes complete the preceding token, even when that token straddles two chunks.
        if(chunk.chunk_index != next_)
        {
            auto [it, inserted] = pending_.try_emplace(chunk.chunk_index);
            if(!inserted || chunk.chunk_index < next_)
                throw std::runtime_error("duplicate trace chunk");
            auto& saved = it->second;
            saved.flags = chunk.flags;
            if(bytes.size() <= memory_limit - pending_bytes_)
            {
                saved.bytes.assign(bytes);
                pending_bytes_ += bytes.size();
            }
            else
            {
                saved.spill = path_.string() + ".chunk-" + std::to_string(chunk.chunk_index);
                auto out    = output(saved.spill);
                out.write(bytes.data(), bytes.size());
                out.close();
            }
            return;
        }
        append(bytes, chunk.flags);
        for(auto it = pending_.begin(); it != pending_.end() && it->first == next_;)
        {
            const auto& saved = it->second;
            if(!saved.spill.empty())
            {
                // A displaced chunk is at most one SDK buffer. Replay in fixed-size blocks so
                // that even a long scheduling delay cannot exhaust the application's memory.
                std::ifstream in(saved.spill, std::ios::binary);
                if(!in) throw std::runtime_error("cannot reopen " + saved.spill.string());
                char block[64 * 1024];
                begin_segment();
                do
                {
                    in.read(block, sizeof(block));
                    write({block, static_cast<size_t>(in.gcount())});
                } while(in);
                if(in.bad() || !in.eof())
                    throw std::runtime_error("cannot read " + saved.spill.string());
                end_chunk(saved.flags);
                fs::remove(saved.spill);
            }
            else
            {
                append(saved.bytes, saved.flags);
                pending_bytes_ -= saved.bytes.size();
            }
            it = pending_.erase(it);
        }
    }

    json finish(uint64_t agent, size_t se)
    {
        if(!pending_.empty())
            throw std::runtime_error("missing chunk " + std::to_string(next_) + " in " +
                                     path_.string());
        if(!file_) return nullptr;  // The application never used this device.
        file_->close();
        if(!ended_) throw std::runtime_error("missing final END chunk in " + path_.string());
        std::sort(clocks_.begin(), clocks_.end());
        clocks_.erase(std::unique(clocks_.begin(), clocks_.end()), clocks_.end());
        return {{"agent", agent},
                {"shader_engine", se},
                {"file", path_.filename().string()},
                {"chunks", next_},
                {"bytes", bytes_},
                {"segments", std::move(segments_)},
                {"clock", std::move(clocks_)}};
    }

private:
    void begin_segment()
    {
        if(ended_)
        {
            segments_.push_back({{"offset", bytes_},
                                 {"first_chunk", next_},
                                 {"data_lost", false},
                                 {"gap_before", false}});
            ended_ = false;
        }
    }

    void write(std::string_view bytes)
    {
        file_->append(bytes);
        bytes_ += bytes.size();
    }

    void end_chunk(rocprofiler_thread_trace_shader_data_flags_t flags)
    {
        if(flags & (ROCPROFILER_THREAD_TRACE_SHADER_DATA_FLAGS_CPU_BUFFER_FULL |
                    ROCPROFILER_THREAD_TRACE_SHADER_DATA_FLAGS_GPU_BUFFER_FULL))
            segments_.back()["data_lost"] = true;
        ended_ = (flags & ROCPROFILER_THREAD_TRACE_SHADER_DATA_FLAGS_END) != 0;
        ++next_;
    }

    void append(std::string_view bytes, rocprofiler_thread_trace_shader_data_flags_t flags)
    {
        begin_segment();
        write(bytes);
        end_chunk(flags);
    }

    struct Pending
    {
        rocprofiler_thread_trace_shader_data_flags_t flags{};
        std::string                                  bytes;
        fs::path                                     spill;
    };

    fs::path                                   path_;
    std::mutex                                 mutex_;
    std::unique_ptr<StreamWriter>              file_;
    size_t                                     pending_bytes_ = 0;
    std::map<uint64_t, Pending>                pending_;
    uint64_t                                   next_     = 0;
    uint64_t                                   bytes_    = 0;
    bool                                       ended_    = true;
    json                                       segments_ = json::array();
    std::vector<std::pair<uint64_t, uint64_t>> clocks_;
};
}  // namespace rocprofiler::tool::att_markers
