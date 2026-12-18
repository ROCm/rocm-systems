// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

// A fake gzip_codec and gzip_stream for the Kineto tests. Plain C++: no zlib, no Kineto
// code, so it builds with Kineto on and off.
//
// What a caller scripts (one fake_gzip_script_t per codec):
//   - open_fails: open_stream returns null;
//   - steps: one fake_gzip_step_t per inflate call, each {status, the bytes it writes,
//     the input it consumes}. Output larger than the room the caller gave is written over
//     several calls (status ok until the last), as zlib does. When the steps run out the
//     stream keeps answering buf_error with no progress and stats->steps_exhausted turns
//     true;
//   - repeat_last_step: the last step repeats for ever (a stream that never progresses),
//     cut off at call_limit calls: the call then returns error, message
//     "fake_gzip: call limit reached", and stats->call_limit_hit is true, so a test can
//     assert the loop was bounded by the fake and not by luck (0 = no limit);
//   - reset_ok: false makes reset() return false;
//   - message: the text message() returns; absent means message() returns null;
//   - passthrough: a real codec to forward to. The stream then forwards inflate, reset
//     and message to a stream of that codec unchanged, and only counts. The fake header
//     does not name zlib: the test hands in production_gzip_codec().
//
// Counters live in fake_gzip_stats_t, owned by a shared_ptr, so they can be read after
// the streams are destroyed.

#include "formats/pytorch/gzip_codec.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace profiler_hub::test
{

struct fake_gzip_stats_t
{
    std::size_t                         open_calls        = 0;
    std::size_t                         streams_created   = 0;
    std::size_t                         streams_destroyed = 0;
    std::size_t                         inflate_calls     = 0;
    std::size_t                         reset_calls       = 0;
    std::size_t                         message_calls     = 0;
    std::uint64_t                       bytes_consumed    = 0;
    std::uint64_t                       bytes_produced    = 0;
    bool                                steps_exhausted   = false;
    bool                                call_limit_hit    = false;
    std::vector<pytorch::gzip_status_t> statuses;  // each inflate call's result, in order
};

struct fake_gzip_step_t
{
    static constexpr std::size_t all = static_cast<std::size_t>(-1);

    pytorch::gzip_status_t status = pytorch::gzip_status_t::ok;
    std::string            output;       // the bytes this step writes
    std::size_t            consume = 0;  // input bytes consumed; all = everything offered
};

[[nodiscard]] inline fake_gzip_step_t
step_ok(std::string output, std::size_t consume = fake_gzip_step_t::all)
{
    return { pytorch::gzip_status_t::ok, std::move(output), consume };
}

[[nodiscard]] inline fake_gzip_step_t
step_end(std::string output, std::size_t consume = fake_gzip_step_t::all)
{
    return { pytorch::gzip_status_t::stream_end, std::move(output), consume };
}

/** buf_error with no progress. */
[[nodiscard]] inline fake_gzip_step_t
step_buf_error()
{
    return { pytorch::gzip_status_t::buf_error, {}, 0 };
}

[[nodiscard]] inline fake_gzip_step_t
step_error()
{
    return { pytorch::gzip_status_t::error, {}, 0 };
}

struct fake_gzip_script_t
{
    bool                          open_fails = false;
    std::vector<fake_gzip_step_t> steps;
    bool                          repeat_last_step = false;
    std::size_t                   call_limit       = 1000;
    bool                          reset_ok         = true;
    std::optional<std::string>    message;
    const pytorch::gzip_codec*    passthrough = nullptr;
};

class fake_gzip_stream final : public pytorch::gzip_stream
{
public:
    fake_gzip_stream(std::shared_ptr<fake_gzip_stats_t>    stats,
                     fake_gzip_script_t                    script,
                     std::unique_ptr<pytorch::gzip_stream> real)
    : m_stats{ std::move(stats) }
    , m_script{ std::move(script) }
    , m_real{ std::move(real) }
    {
        ++m_stats->streams_created;
    }

    ~fake_gzip_stream() override { ++m_stats->streams_destroyed; }

    pytorch::gzip_status_t inflate(pytorch::gzip_buffers_t& buffers) override
    {
        ++m_stats->inflate_calls;
        const std::size_t in_before  = buffers.avail_in;
        const std::size_t out_before = buffers.avail_out;
        const auto        status = m_real ? m_real->inflate(buffers) : scripted(buffers);
        m_stats->bytes_consumed += in_before - buffers.avail_in;
        m_stats->bytes_produced += out_before - buffers.avail_out;
        m_stats->statuses.push_back(status);
        return status;
    }

    bool reset() override
    {
        ++m_stats->reset_calls;
        if(m_real) return m_real->reset();
        return m_script.reset_ok;
    }

    [[nodiscard]] const char* message() const override
    {
        ++m_stats->message_calls;
        if(m_real) return m_real->message();
        if(m_limit_message) return "fake_gzip: call limit reached";
        return m_script.message ? m_script.message->c_str() : nullptr;
    }

private:
    pytorch::gzip_status_t scripted(pytorch::gzip_buffers_t& buffers)
    {
        if(m_script.call_limit != 0 && m_stats->inflate_calls > m_script.call_limit)
        {
            m_stats->call_limit_hit = true;
            m_limit_message         = true;
            return pytorch::gzip_status_t::error;
        }
        if(m_step >= m_script.steps.size())
        {
            m_stats->steps_exhausted = true;
            return pytorch::gzip_status_t::buf_error;
        }
        const auto& step = m_script.steps[m_step];
        if(m_written == 0)
        {
            const std::size_t take = std::min(step.consume, buffers.avail_in);
            buffers.next_in += take;
            buffers.avail_in -= take;
        }
        const std::size_t room =
            std::min(buffers.avail_out, step.output.size() - m_written);
        if(room != 0)
        {
            std::memcpy(buffers.next_out, step.output.data() + m_written, room);
            buffers.next_out += room;
            buffers.avail_out -= room;
            m_written += room;
        }
        if(m_written < step.output.size()) return pytorch::gzip_status_t::ok;
        m_written = 0;
        if(!(m_script.repeat_last_step && m_step + 1 == m_script.steps.size())) ++m_step;
        return step.status;
    }

    std::shared_ptr<fake_gzip_stats_t>    m_stats;
    fake_gzip_script_t                    m_script;
    std::unique_ptr<pytorch::gzip_stream> m_real;
    std::size_t                           m_step          = 0;
    std::size_t                           m_written       = 0;
    bool                                  m_limit_message = false;
};

class fake_gzip_codec final : public pytorch::gzip_codec
{
public:
    fake_gzip_codec()
    : m_stats{ std::make_shared<fake_gzip_stats_t>() }
    {}

    explicit fake_gzip_codec(fake_gzip_script_t script)
    : m_script{ std::move(script) }
    , m_stats{ std::make_shared<fake_gzip_stats_t>() }
    {}

    [[nodiscard]] const std::shared_ptr<fake_gzip_stats_t>& stats() const
    {
        return m_stats;
    }

    [[nodiscard]] std::unique_ptr<pytorch::gzip_stream> open_stream() const override
    {
        ++m_stats->open_calls;
        if(m_script.open_fails) return nullptr;
        std::unique_ptr<pytorch::gzip_stream> real;
        if(m_script.passthrough != nullptr)
        {
            real = m_script.passthrough->open_stream();
            if(!real) return nullptr;
        }
        return std::make_unique<fake_gzip_stream>(m_stats, m_script, std::move(real));
    }

private:
    fake_gzip_script_t                 m_script;
    std::shared_ptr<fake_gzip_stats_t> m_stats;
};

/** A codec that forwards to @p real; the fake only counts. */
[[nodiscard]] inline fake_gzip_script_t
passthrough_to(const pytorch::gzip_codec& real)
{
    fake_gzip_script_t script;
    script.passthrough = &real;
    return script;
}

}  // namespace profiler_hub::test
