// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Writes the same samples with API v1 (schema 3.0.4) and API v2 (schema 3.1.1), one file
// for each version.
//
// The version is a choice of the program: the header gives the writer and the storage
// gives the schema. `writer_t<V>::region_data_t` is the struct of the version V, so the
// samples below have one struct for each version.

#include <profiler-hub/cpp/writer/writer_v1.hpp>
#include <profiler-hub/cpp/writer/writer_v2.hpp>

#include <filesystem>
#include <iostream>
#include <memory>
#include <string>
#include <type_traits>

namespace
{

using namespace profiler_hub;

// A region with an event and a name.
template <api_version V>
const typename writer_t<V>::region_data_t sample = [] {
    typename writer_t<V>::region_data_t region;
    region.name            = "hipMalloc";
    region.start_timestamp = 1000;
    region.end_timestamp   = 2000;
    region.event.emplace();
    return region;
}();

// A region with the values that are required only.
template <api_version V>
const typename writer_t<V>::region_data_t minimal_sample = [] {
    typename writer_t<V>::region_data_t region;
    region.name            = "hipFree";
    region.start_timestamp = 3000;
    region.end_timestamp   = 4000;
    return region;
}();

// The context records are the same structs in every version.
template <typename Writer>
typename Writer::trace_environment_t
register_context(Writer& writer)
{
    api::common::node_info_t node;
    node.node_id    = 1;
    node.hash       = 1111;
    node.machine_id = "machine";
    writer.register_node_info(node);

    api::common::process_info_t process;
    process.pid     = 100;
    process.node_id = 1;
    writer.register_process_info(process);

    api::common::thread_info_t thread;
    thread.thread_id  = 200;
    thread.node_id    = 1;
    thread.process_id = 100;
    writer.register_thread_info(thread);

    api::common::track_info_t track;
    track.name       = "track";
    track.node_id    = 1;
    track.process_id = 100;
    track.thread_id  = 200;
    writer.register_track_info(track);

    typename Writer::trace_environment_t env;
    env.node_id    = 1;
    env.process_id = 100;
    env.thread_id  = 200;
    env.track_name = "track";
    return env;
}

// Calls `function` with a constant that holds each API version.
template <typename Function>
void
for_each_version(Function&& function)
{
    function(std::integral_constant<api_version, api_version::v1>{});
    function(std::integral_constant<api_version, api_version::v2>{});
}

}  // namespace

int
main()
{
    const auto dir = std::filesystem::temp_directory_path() / "profiler_hub_writer_demo";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);

    for_each_version([&](auto tag) {
        constexpr api_version version = decltype(tag)::value;

        const auto path =
            (dir / ("v" + std::to_string(static_cast<int>(version)) + ".db")).string();
        writer_t<version> writer{ std::make_unique<storage_t>(path, "demo", version) };
        const auto env = register_context(writer);

        writer.insert_region_data(sample<version>, env);
        writer.insert_region_data(minimal_sample<version>, env);
        writer.flush_in_memory_data_to_disk();

        std::cout << "schema " << schema_version_of(version).to_string() << ": " << path
                  << "\n";
    });
}
