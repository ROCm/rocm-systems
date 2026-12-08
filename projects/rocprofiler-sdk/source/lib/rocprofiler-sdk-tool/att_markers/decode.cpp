// SPDX-License-Identifier: MIT
#include "decode.hpp"

#include "lib/common/demangle.hpp"

#include <rocprof_trace_decoder/rocprof_trace_decoder.h>
#include <nlohmann/json.hpp>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <cstdio>
#include <exception>
#include <fstream>
#include <iterator>
#include <map>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace rocprofiler::tool::att_markers
{
namespace
{
using json = nlohmann::json;

void
check(rocprofiler_thread_trace_decoder_status_t status, const std::string& what)
{
    if(status != ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS)
        throw std::runtime_error(what + ": " + rocprof_trace_decoder_get_status_string(status));
}

/// Piecewise-linear map through sorted sample points, extrapolating with the
/// nearest segment's slope. Needs at least two distinct points.
class ClockMap
{
public:
    void add(double x, double y) { points.emplace_back(x, y); }

    void finish()
    {
        std::sort(points.begin(), points.end());
        points.erase(
            std::unique(
                points.begin(), points.end(), [](auto& a, auto& b) { return a.first == b.first; }),
            points.end());
    }

    bool valid() const { return points.size() >= 2; }
    void clear() { points.clear(); }

    double operator()(double x) const
    {
        auto it =
            std::lower_bound(points.begin(), points.end(), x, [](const auto& point, double value) {
                return point.first < value;
            });
        if(it == points.begin()) ++it;
        if(it == points.end()) --it;
        const auto& [x1, y1] = *it;
        const auto& [x0, y0] = *(it - 1);
        return y0 + (x - x0) * (y1 - y0) / (x1 - x0);
    }

private:
    std::vector<std::pair<double, double>> points;
};

/// Open scopes of one hardware wave slot, for the counters.
struct CounterSlot
{
    std::vector<uint32_t> scopes;  ///< Counter IDs.
    uint64_t              last_ns = 0;
};

/// A change in the number of waves inside scopes of one name.
struct CounterDelta
{
    uint64_t ns;
    uint32_t counter;
    int64_t  delta;
};

struct Sink
{
    Sink(ExportSink& out, uint64_t agent_id)
    : output(out)
    , agent(agent_id)
    {}
    ExportSink&                                  output;
    uint64_t                                     agent;
    uint64_t                                     shader_engine = 0;
    size_t                                       segment       = 0;
    ClockMap                                     shader_to_ref, ref_to_cpu;
    std::exception_ptr                           callback_error;
    std::unordered_map<uint32_t, CounterSlot>    slots;
    std::map<std::string, uint32_t, std::less<>> ids;
    std::vector<std::string>                     names;
    std::vector<CounterDelta>                    deltas;

    uint32_t counter_id(std::string_view name)
    {
        auto it = ids.lower_bound(name);
        if(it != ids.end() && it->first == name) return it->second;
        const uint32_t id = names.size();
        ids.emplace_hint(it, name, id);
        names.push_back(name.substr(0, 2) == "_Z" ? common::cxx_demangle(name) : std::string{name});
        return id;
    }

    void pop(CounterSlot& slot, uint64_t ns)
    {
        const auto id = slot.scopes.back();
        slot.scopes.pop_back();
        if(std::find(slot.scopes.begin(), slot.scopes.end(), id) == slot.scopes.end())
            deltas.push_back({ns, id, -1});
    }

    void marker(const rocprofiler_thread_trace_decoder_marker_t& record)
    {
        const auto&   sd   = record.shaderdata;
        const auto    time = shader_to_ref.valid() && ref_to_cpu.valid()
                                 ? ref_to_cpu(shader_to_ref(static_cast<double>(sd.time)))
                                 : -1.0;
        const int64_t ns   = time < 0 ? -1 : static_cast<int64_t>(time + 0.5);
        output.marker(agent, shader_engine, segment, ns, record);
        if(ns < 0) return;

        const auto key   = (uint32_t{sd.cu} << 16) | (uint32_t{sd.simd} << 8) | sd.wave_id;
        auto&      slot  = slots[key];
        const auto flags = record.marker_flags;
        if(flags & ROCPROFILER_THREAD_TRACE_DECODER_MARKER_FLAGS_NEW_WAVE)
            while(!slot.scopes.empty())
                pop(slot, slot.last_ns);
        slot.last_ns = ns;
        if(flags & ROCPROFILER_THREAD_TRACE_DECODER_MARKER_FLAGS_INVALID)
            while(!slot.scopes.empty())
                pop(slot, ns);
        if((flags & ROCPROFILER_THREAD_TRACE_DECODER_MARKER_FLAGS_EXIT_PREVIOUS) &&
           !slot.scopes.empty())
            pop(slot, ns);
        if(flags & ROCPROFILER_THREAD_TRACE_DECODER_MARKER_FLAGS_ENTER)
        {
            const auto id = record.name ? counter_id(record.name)
                                        : counter_id("marker#" + std::to_string(record.marker_id));
            // Count a wave once even when scopes of the same name nest.
            if(std::find(slot.scopes.begin(), slot.scopes.end(), id) == slot.scopes.end())
                deltas.push_back({static_cast<uint64_t>(ns), id, 1});
            slot.scopes.push_back(id);
        }
    }
};

void
write_counters(Sink& sink)
{
    std::vector<int64_t> values(sink.names.size());
    // Decode order is per shader engine. Coalesce simultaneous changes across engines.
    auto& deltas = sink.deltas;
    std::sort(deltas.begin(), deltas.end(), [](const auto& a, const auto& b) {
        return std::tie(a.ns, a.counter) < std::tie(b.ns, b.counter);
    });
    for(size_t i = 0; i < deltas.size();)
    {
        auto sample = deltas[i++];
        while(i < deltas.size() && deltas[i].ns == sample.ns && deltas[i].counter == sample.counter)
            sample.delta += deltas[i++].delta;
        auto& waves = values[sample.counter];
        waves += sample.delta;
        sink.output.counter(sink.agent, sink.names[sample.counter], sample.ns, waves);
    }
}

rocprofiler_thread_trace_decoder_status_t
on_records(rocprofiler_thread_trace_decoder_record_type_t type,
           void*                                          data,
           uint64_t                                       count,
           void*                                          userdata)
try
{
    auto& sink = *static_cast<Sink*>(userdata);
    if(sink.callback_error) return ROCPROFILER_THREAD_TRACE_DECODER_STATUS_ERROR;
    if(type == ROCPROFILER_THREAD_TRACE_DECODER_RECORD_REALTIME)
    {
        auto* records = static_cast<const rocprofiler_thread_trace_decoder_realtime_t*>(data);
        for(uint64_t i = 0; i < count; ++i)
            sink.shader_to_ref.add(static_cast<double>(records[i].shader_clock),
                                   static_cast<double>(records[i].realtime_clock));
        return ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS;
    }
    if(type == ROCPROFILER_THREAD_TRACE_DECODER_RECORD_INFO)
    {
        auto* infos = static_cast<const rocprofiler_thread_trace_decoder_info_t*>(data);
        for(uint64_t i = 0; i < count; ++i)
            std::fprintf(stderr,
                         "agent %lu SE %lu: %s\n",
                         static_cast<unsigned long>(sink.agent),
                         static_cast<unsigned long>(sink.shader_engine),
                         rocprof_trace_decoder_get_info_string(infos[i]));
        return ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS;
    }
    if(type != ROCPROFILER_THREAD_TRACE_DECODER_RECORD_MARKER)
        return ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS;

    auto* cursor = static_cast<const uint8_t*>(data);
    for(uint64_t i = 0; i < count; ++i)
    {
        const auto& marker =
            *reinterpret_cast<const rocprofiler_thread_trace_decoder_marker_t*>(cursor);
        cursor += marker.size;
        sink.marker(marker);
    }
    return ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS;
} catch(...)
{
    static_cast<Sink*>(userdata)->callback_error = std::current_exception();
    return ROCPROFILER_THREAD_TRACE_DECODER_STATUS_ERROR;
}

class MappedFile
{
public:
    explicit MappedFile(const std::string& path)
    {
        const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if(fd < 0) throw std::runtime_error("cannot open " + path);
        struct stat info
        {};
        const bool ok = fstat(fd, &info) == 0 && S_ISREG(info.st_mode) && info.st_size >= 0;
        if(ok)
        {
            size = static_cast<size_t>(info.st_size);
            if(size) data = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        }
        close(fd);  // The mapping holds its own reference.
        if(!ok || data == MAP_FAILED) throw std::runtime_error("cannot map " + path);
        if(size) madvise(data, size, MADV_SEQUENTIAL);
    }
    ~MappedFile()
    {
        if(size) munmap(data, size);
    }
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;

    const uint8_t* bytes() const { return static_cast<const uint8_t*>(data); }
    size_t         length() const { return size; }

private:
    void*  data = nullptr;
    size_t size = 0;
};

struct Decoder
{
    rocprof_trace_decoder_handle_t handle{};
    Decoder() { check(rocprof_trace_decoder_create_handle(&handle), "create handle"); }
    ~Decoder() { rocprof_trace_decoder_destroy_handle(handle); }
    Decoder(const Decoder&) = delete;
    Decoder& operator=(const Decoder&) = delete;
};

/// Enables exactly `types`.
void
set_filter(rocprof_trace_decoder_handle_t                                        handle,
           std::initializer_list<rocprofiler_thread_trace_decoder_record_type_t> types)
{
    for(int type = 0; type < ROCPROFILER_THREAD_TRACE_DECODER_RECORD_LAST; ++type)
    {
        const auto record  = static_cast<rocprofiler_thread_trace_decoder_record_type_t>(type);
        const bool enabled = std::find(types.begin(), types.end(), record) != types.end();
        check(rocprof_trace_decoder_set_record_enabled(handle, record, enabled),
              "set record enabled");
    }
}

void
decode_stream(const std::string&             directory,
              const json&                    stream,
              rocprof_trace_decoder_handle_t handle,
              Sink&                          sink)
{
    sink.shader_engine = stream.at("shader_engine").get<uint64_t>();
    const MappedFile file(directory + "/" + stream.at("file").get<std::string>());
    const auto&      segments = stream.at("segments");
    if(stream.at("bytes") != file.length() ||
       (file.length() && (segments.empty() || segments.at(0).at("offset") != 0)))
        throw std::runtime_error("incomplete trace stream " + stream.at("file").get<std::string>());
    for(size_t i = 0; i < segments.size(); ++i)
    {
        sink.segment          = i;
        const uint64_t offset = segments[i].at("offset").get<uint64_t>();
        const uint64_t end =
            i + 1 < segments.size() ? segments[i + 1].at("offset").get<uint64_t>() : file.length();
        if(end < offset || end > file.length()) throw std::runtime_error("invalid segment offsets");
        if(end == offset) continue;
        if(segments[i].at("data_lost").get<bool>() || segments[i].at("gap_before").get<bool>())
            std::fprintf(stderr,
                         "agent %lu SE %lu: segment %zu follows lost trace data\n",
                         static_cast<unsigned long>(sink.agent),
                         static_cast<unsigned long>(sink.shader_engine),
                         i);
        const uint8_t* bytes = file.bytes() + offset;
        // Pass 1: shader clock to reference clock for this segment.
        sink.shader_to_ref.clear();
        set_filter(handle, {ROCPROFILER_THREAD_TRACE_DECODER_RECORD_REALTIME});
        auto parse_segment = [&] {
            const auto status =
                rocprof_trace_decoder_parse(handle, bytes, end - offset, on_records, &sink);
            if(sink.callback_error) std::rethrow_exception(sink.callback_error);
            check(status, "parse");
        };
        parse_segment();
        sink.shader_to_ref.finish();
        set_filter(handle,
                   {ROCPROFILER_THREAD_TRACE_DECODER_RECORD_MARKER,
                    ROCPROFILER_THREAD_TRACE_DECODER_RECORD_INFO});
        parse_segment();
        for(auto& [key, slot] : sink.slots)
            while(!slot.scopes.empty())
                sink.pop(slot, slot.last_ns);
        sink.slots.clear();
    }
}
}  // namespace

void
decode(const std::string& directory, ExportSink& output)
{
    std::ifstream file(directory + "/manifest.json");
    if(!file) throw std::runtime_error("cannot open " + directory + "/manifest.json");
    const auto manifest = json::parse(file);
    if(manifest.at("version") != 1) throw std::runtime_error("unsupported capture format");

    // GPU virtual address spaces may overlap. Each decoder sees only its agent's objects.
    std::map<uint64_t, std::vector<const json*>> streams;
    for(const auto& stream : manifest.at("streams"))
        streams[stream.at("agent").get<uint64_t>()].push_back(&stream);

    for(const auto& [agent, engines] : streams)
    {
        Decoder decoder;
        for(const auto& object : manifest.at("code_objects"))
        {
            if(object.at("agent") != agent) continue;
            const auto       path = directory + "/" + object.at("file").get<std::string>();
            const MappedFile elf(path);
            const auto       size = object.at("load_size").get<uint64_t>();
            check(rocprof_trace_decoder_codeobj_load(decoder.handle,
                                                     object.at("id").get<uint64_t>(),
                                                     object.at("load_base").get<uint64_t>(),
                                                     size ? size : elf.length(),
                                                     elf.bytes(),
                                                     elf.length()),
                  "load code object " + path);
        }

        // Shader clocks are per segment, but all the agent's engines share a reference clock.
        Sink sink(output, agent);
        for(const auto* stream : engines)
            for(const auto& pair : stream->at("clock"))
                sink.ref_to_cpu.add(pair.at(0).get<double>(), pair.at(1).get<double>());
        sink.ref_to_cpu.finish();
        for(const auto* stream : engines)
            decode_stream(directory, *stream, decoder.handle, sink);
        write_counters(sink);
    }
}
}  // namespace rocprofiler::tool::att_markers
