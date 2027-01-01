// SPDX-License-Identifier: MIT
#include "capture.hpp"

#include <memory>

namespace
{
using namespace marker_trace;

void
require(bool condition, const char* message)
{
    if(!condition) throw std::runtime_error(message);
}

void
test_writer(const fs::path& dir)
{
    const size_t page = ::getpagesize();
    const size_t size = (2u << 20) + 4 * page;

    std::unique_ptr<char, decltype(&std::free)> data(
        static_cast<char*>(std::aligned_alloc(page, size)), &std::free);
    if(!data) throw std::bad_alloc();
    for(size_t i = 0; i < size; ++i)
        data.get()[i] = static_cast<char>((i / page + i % 251) % 251);

    const auto   file = dir / "mixed-writes";
    StreamWriter writer(file);
    std::string  expected;
    auto         append = [&](size_t start, size_t count) {
        const std::string_view bytes(data.get() + start, count);
        writer.append(bytes);
        expected.append(bytes);
        require(fs::file_size(file) == expected.size(), "incorrect file length after append");
    };
    append(0, page + 17);        // Aligned bulk, then a regular tail.
    append(17, 3 * page + 12);   // Both offsets reach the next page boundary together.
    append(0, 2 * page - 29);    // Aligned source, unaligned file offset.
    append(1, size - page + 5);  // Unaligned source spanning multiple staging blocks.
    writer.close();

    std::ifstream     in(file, std::ios::binary);
    const std::string actual{std::istreambuf_iterator<char>{in}, {}};
    require(actual == expected, "mixed writes changed trace bytes or file length");
}

void
test(const fs::path& dir, size_t budget)
{
    const auto        file = dir / ("trace-" + std::to_string(budget));
    TraceStream       stream(file);
    const std::string body(1100000, 'b');
    auto send = [&](uint64_t index, const std::string& bytes, unsigned flags, size_t offset = 0) {
        rocprofiler_thread_trace_shader_data_t data{};
        data.data            = bytes.empty() ? nullptr : const_cast<char*>(bytes.data());
        data.chunk_index     = index;
        data.data_size       = bytes.size();
        data.read_offset     = offset;
        data.flags           = static_cast<rocprofiler_thread_trace_shader_data_flags_t>(flags);
        data.start_timestamp = {index + 1, index + 10};
        stream.receive(data, budget);
    };
    constexpr auto end = ROCPROFILER_THREAD_TRACE_SHADER_DATA_FLAGS_END;
    send(2, "", end | ROCPROFILER_THREAD_TRACE_SHADER_DATA_FLAGS_GPU_BUFFER_FULL);
    send(1, body, 0, 3);
    send(3, "next", end);
    send(0, "header", 0);
    const auto  meta     = stream.finish(5, 1);
    const auto& segments = meta.at("segments");
    require(segments.size() == 2 && segments[0].at("data_lost") && !segments[1].at("data_lost"),
            "lost restart boundary");
    require(segments[1].at("offset") == 6 + body.size() && segments[1].at("first_chunk") == 3,
            "invalid restart offset");
    require(meta.at("chunks") == 4 && meta.at("clock").size() == 4, "missing chunk metadata");
    std::ifstream     in(file, std::ios::binary);
    const std::string actual{std::istreambuf_iterator<char>{in}, {}};
    require(actual == "header" + body + "next", "corrupt reassembled stream");
}

void
run(const fs::path& dir)
{
    test_writer(dir);
    test(dir, 0);        // Exercise out-of-order spill and replay.
    test(dir, 2 << 20);  // Exercise in-memory reordering.
    TraceStream                            missing(dir / "missing");
    rocprofiler_thread_trace_shader_data_t d{};
    d.chunk_index = 1;
    missing.receive(d, 0);
    try
    {
        missing.finish(5, 0);
    } catch(const std::runtime_error&)
    {
        return;
    }
    throw std::runtime_error("accepted a missing chunk");
}
}  // namespace
int
main()
{
    char pattern[] = "marker-stream-XXXXXX";
    if(!mkdtemp(pattern)) return 1;
    int status = 0;
    try
    {
        run(pattern);
    } catch(const std::exception& e)
    {
        std::fprintf(stderr, "%s\n", e.what());
        status = 1;
    }
    std::filesystem::remove_all(pattern);
    return status;
}
