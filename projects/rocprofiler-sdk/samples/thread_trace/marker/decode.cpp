// SPDX-License-Identifier: MIT
// Decodes the markers in a marker-trace capture directory.
//
//   marker-trace-decode <capture-dir> [--csv FILE] [--perfetto FILE]
//                       [--tracks waves|counters|both] [--resolution-ns N]
//
// Every shader-engine stream is memory-mapped and decoded one segment at a
// time, so markers never join data across a trace restart.
//
// Marker timestamps are in the shader clock of their stream. Each segment is
// decoded twice: first for its realtime records, which pair shader clock with
// the GPU reference clock, then for markers. The chunk clock pairs in the
// manifest map the reference clock to CPU nanoseconds, the domain of the
// kernel-dispatch and host-API tables, so all of them share one timeline.
//
// --csv writes one row per marker (time_ns is CPU time, -1 when unknown).
// --perfetto writes a Perfetto protobuf trace (.pftrace) with kernels per
// queue and HIP calls per host thread. --tracks selects how markers appear:
// "waves" gives scopes and points per wave slot; "counters" (default) gives one
// counter per GPU and scope name with the number of waves inside such a scope;
// "both" writes both. SPM counters, when captured, become one counter track
// each per GPU, summed over instances.
//
// --resolution-ns N shrinks the trace: SPM samples are summed into N ns bins,
// marker counters keep one value per bin, and host API calls and kernels
// shorter than N are dropped. Wave tracks are not affected.
#include <nlohmann/json.hpp>
#include "perfetto.hpp"
#include "spm_sample.hpp"

#include "rocprof_trace_decoder/rocprof_trace_decoder.h"

#include <cxxabi.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace
{
using Value = nlohmann::json;

void
check(rocprofiler_thread_trace_decoder_status_t status, const std::string& what)
{
    if(status != ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS)
        throw std::runtime_error(what + ": " + rocprof_trace_decoder_get_status_string(status));
}

// A reference capture may omit a table when it has no records of that kind.
template <class F>
void
read_tsv(const std::string& path, size_t columns, F consume)
{
    if(!std::filesystem::exists(path)) return;
    std::ifstream file(path);
    if(!file) throw std::runtime_error("cannot open " + path);
    std::string line;
    std::getline(file, line);  // Header.
    std::vector<std::string> row(columns);
    while(std::getline(file, line))
    {
        size_t begin = 0;
        for(size_t i = 0; i < columns; ++i)
        {
            auto end = i + 1 == columns ? line.size() : line.find('\t', begin);
            if(end == std::string::npos) throw std::runtime_error("incomplete row in " + path);
            row[i].assign(line, begin, end - begin);
            begin = end + 1;
        }
        consume(row);
    }
    if(file.bad()) throw std::runtime_error("cannot read " + path);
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
        auto it = std::upper_bound(points.begin(), points.end(), std::pair{x, -1e300});
        if(it == points.begin()) ++it;
        if(it == points.end()) --it;
        const auto& [x1, y1] = *it;
        const auto& [x0, y0] = *(it - 1);
        return y0 + (x - x0) * (y1 - y0) / (x1 - x0);
    }

private:
    std::vector<std::pair<double, double>> points;
};

struct Dispatch
{
    uint64_t start = 0;
    uint64_t end   = 0;
};

struct Totals
{
    uint64_t markers          = 0;
    uint64_t payload_words    = 0;
    uint64_t incomplete       = 0;  ///< Markers with dropped payload words.
    uint64_t waves            = 0;  ///< Markers flagged NEW_WAVE.
    uint64_t unknown          = 0;
    uint64_t invalid          = 0;  ///< Markers reporting undecodable data.
    uint64_t untimed          = 0;  ///< No clock conversion available.
    uint64_t near_dispatch    = 0;  ///< Outside every dispatch by at most DispatchSlackNs.
    uint64_t outside_dispatch = 0;  ///< Further outside every dispatch on the agent.
    double   max_outside_ns   = 0;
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

/// One wave-track event, buffered per slot until the segment is decoded:
/// wave start/end (occupancy) and markers arrive in separate batches.
struct WaveEvent
{
    enum Kind : uint8_t
    {
        Start,
        Marker,
        End
    };  // Equal times order start, markers, end.
    uint64_t              ns;
    Kind                  kind;
    uint64_t              seq;    ///< Arrival order among markers.
    uint32_t              flags;  ///< Marker flags.
    uint32_t              name;   ///< Index into Sink::names: kernel or marker name.
    uint32_t              marker_id;
    uint32_t              dropped;  ///< Payload words lost.
    std::vector<uint32_t> payload;
};

struct WaveTrack
{
    uint64_t track     = 0;
    bool     wave_open = false;
    bool     ended     = false;  ///< Wave end seen; late markers may still follow.
    uint32_t depth     = 0;      ///< Open marker scopes inside the wave.
    uint64_t last_ns   = 0;
};

struct Sink
{
    Totals                          totals;
    std::FILE*                      csv            = nullptr;
    marker_trace::perfetto::Writer* trace          = nullptr;
    bool                            wave_tracks    = false;
    bool                            counter_tracks = false;
    uint64_t                        agent          = 0;
    uint64_t        agent_track   = 0;  ///< Parent of the agent's wave and counter tracks.
    uint64_t        shader_engine = 0;
    const ClockMap* shader_to_ref = nullptr;
    const ClockMap* ref_to_cpu    = nullptr;
    const std::vector<Dispatch>* dispatches = nullptr;  ///< Sorted by start.
    /// (code object, entry offset) -> demangled kernel name.
    const std::map<std::pair<uint64_t, uint64_t>, std::string>* kernels = nullptr;
    std::unordered_map<uint64_t, CounterSlot>                   counter_slots;
    std::map<std::pair<uint64_t, std::string>, uint32_t> counter_ids;  ///< (agent, scope name)
    std::vector<std::pair<uint64_t, std::string>>        counters;     ///< By counter ID.
    std::vector<CounterDelta>                            deltas;
    uint64_t                                             resolution = 0;
    std::map<std::pair<uint64_t, uint32_t>, int64_t>     binned_deltas;

    void delta(uint64_t ns, uint32_t counter, int change)
    {
        if(resolution > 1)
            binned_deltas[{ns - ns % resolution, counter}] += change;
        else
            deltas.push_back({ns, counter, change});
    }
    std::unordered_map<uint64_t, std::vector<WaveEvent>>
                                              wave_events;  ///< Current segment, by slot key.
    std::unordered_map<uint64_t, WaveTrack>   wave_tracks_by_slot;
    std::unordered_map<std::string, uint32_t> name_ids;
    std::vector<std::string>                  names;
    uint64_t                                  seq = 0;
    uint64_t orphan_exits                         = 0;  ///< Exits with no open scope in their wave.
    uint64_t unresolved_kernels = 0;  ///< Wave starts whose entry matches no kernel symbol.
    ClockMap realtime;                ///< Pass 1 output.
};

std::string
demangle(const std::string& name)
{
    if(name.size() < 3 || name[0] != '_' || name[1] != 'Z') return name;
    int         status = 0;
    char*       out    = abi::__cxa_demangle(name.c_str(), nullptr, nullptr, &status);
    std::string result = status == 0 && out ? out : name;
    std::free(out);
    return result;
}

uint32_t
name_id(Sink& sink, const std::string& name)
{
    auto [it, inserted] = sink.name_ids.try_emplace(name, sink.names.size());
    if(inserted) sink.names.push_back(demangle(name));
    return it->second;
}

// Slot maps are local to one (agent, shader engine) stream.
uint32_t
slot_key(uint8_t cu, uint8_t simd, uint8_t wave)
{
    return (uint32_t{cu} << 16) | (uint32_t{simd} << 8) | wave;
}

double
to_cpu_ns(const Sink& sink, int64_t shader_time)
{
    if(!sink.shader_to_ref->valid() || !sink.ref_to_cpu->valid()) return -1;
    return (*sink.ref_to_cpu)((*sink.shader_to_ref)(static_cast<double>(shader_time)));
}

// Dispatch timestamps bound a kernel's waves only approximately: the first
// markers of back-to-back kernels can precede the reported start by ~200 ns.
constexpr double DispatchSlackNs = 1000;

void
check_dispatch(Sink& sink, double ns)
{
    const auto& dispatches = *sink.dispatches;
    if(dispatches.empty())
    {
        ++sink.totals.outside_dispatch;
        return;
    }
    // End times are prefix maxima, so a single lookup covers overlapping queues.
    auto it =
        std::upper_bound(dispatches.begin(), dispatches.end(), ns, [](double t, const Dispatch& d) {
            return t < d.start;
        });
    double nearest = 1e300;
    if(it != dispatches.begin())
    {
        const auto end = std::prev(it)->end;
        if(ns <= end) return;
        nearest = ns - end;
    }
    if(it != dispatches.end()) nearest = std::min(nearest, it->start - ns);
    sink.totals.max_outside_ns = std::max(sink.totals.max_outside_ns, nearest);
    ++(nearest <= DispatchSlackNs ? sink.totals.near_dispatch : sink.totals.outside_dispatch);
}

uint32_t
counter_id(Sink& sink, const std::string& name)
{
    auto [it, inserted] = sink.counter_ids.try_emplace({sink.agent, name}, sink.counters.size());
    if(inserted) sink.counters.emplace_back(sink.agent, demangle(name));
    return it->second;
}

// A wave counts once per name, even inside nested scopes of the same name.
void
count_marker(Sink& sink, const rocprofiler_thread_trace_decoder_marker_t& marker, uint64_t ns)
{
    const auto& sd       = marker.shaderdata;
    auto&       slot     = sink.counter_slots[slot_key(sd.cu, sd.simd, sd.wave_id)];
    auto        in_scope = [&](uint32_t id) {
        return std::find(slot.scopes.begin(), slot.scopes.end(), id) != slot.scopes.end();
    };
    auto pop = [&](uint64_t at) {
        const uint32_t id = slot.scopes.back();
        slot.scopes.pop_back();
        if(!in_scope(id)) sink.delta(at, id, -1);
    };
    // A new wave cannot continue the previous wave's scopes.
    if(marker.marker_flags & ROCPROFILER_THREAD_TRACE_DECODER_MARKER_FLAGS_NEW_WAVE)
        while(!slot.scopes.empty())
            pop(slot.last_ns);
    slot.last_ns = ns;
    // The rest of the wave could not be decoded.
    if(marker.marker_flags & ROCPROFILER_THREAD_TRACE_DECODER_MARKER_FLAGS_INVALID)
        while(!slot.scopes.empty())
            pop(ns);
    if((marker.marker_flags & ROCPROFILER_THREAD_TRACE_DECODER_MARKER_FLAGS_EXIT_PREVIOUS) &&
       !slot.scopes.empty())
        pop(ns);
    if(marker.marker_flags & ROCPROFILER_THREAD_TRACE_DECODER_MARKER_FLAGS_ENTER)
    {
        const uint32_t id = counter_id(
            sink, marker.name ? marker.name : "marker#" + std::to_string(marker.marker_id));
        if(!in_scope(id)) sink.delta(ns, id, 1);
        slot.scopes.push_back(id);
    }
}

void
buffer_marker(Sink& sink, const rocprofiler_thread_trace_decoder_marker_t& marker, uint64_t ns)
{
    const auto& sd = marker.shaderdata;
    WaveEvent   event{ns,
                    WaveEvent::Marker,
                    sink.seq++,
                    marker.marker_flags,
                    0,
                    marker.marker_id,
                    marker.payload_dropped,
                    {}};
    // Exits only close a scope; they need no name.
    if(marker.marker_flags & ROCPROFILER_THREAD_TRACE_DECODER_MARKER_FLAGS_INVALID)
        event.name = name_id(sink, "invalid marker data");
    else if(marker.marker_flags & ROCPROFILER_THREAD_TRACE_DECODER_MARKER_FLAGS_ENTER ||
            !(marker.marker_flags & ROCPROFILER_THREAD_TRACE_DECODER_MARKER_FLAGS_EXIT_PREVIOUS))
        event.name =
            name_id(sink, marker.name ? marker.name : "marker#" + std::to_string(marker.marker_id));
    if(marker.payload_count)
        event.payload.assign(marker.payload, marker.payload + marker.payload_count);
    sink.wave_events[slot_key(sd.cu, sd.simd, sd.wave_id)].push_back(std::move(event));
}

void
buffer_occupancy(Sink& sink, const rocprofiler_thread_trace_decoder_occupancy_t& record)
{
    const double ns = to_cpu_ns(sink, static_cast<int64_t>(record.time));
    if(ns < 0) return;
    WaveEvent event{static_cast<uint64_t>(ns + 0.5),
                    record.start ? WaveEvent::Start : WaveEvent::End,
                    0,
                    0,
                    0,
                    0,
                    0,
                    {}};
    if(record.start)
    {
        auto it = sink.kernels->find({record.pc.code_object_id, record.pc.address});
        if(it != sink.kernels->end())
            event.name = name_id(sink, it->second);
        else
        {
            ++sink.unresolved_kernels;
            char label[64];
            std::snprintf(label,
                          sizeof(label),
                          "kernel@co%lu+0x%lx",
                          static_cast<unsigned long>(record.pc.code_object_id),
                          static_cast<unsigned long>(record.pc.address));
            event.name = name_id(sink, label);
        }
    }
    sink.wave_events[slot_key(record.cu, record.simd, record.wave_id)].push_back(std::move(event));
}

/// Emits the buffered wave events of the current segment. Each wave is a root
/// slice named after its kernel; marker scopes nest inside it.
///
/// A wave's last markers can reach the trace after its wave-end token. The
/// decoder still attributes them to that wave (they carry no NEW_WAVE), so the
/// wave stays open past its end until the next wave starts in the slot, a
/// NEW_WAVE marker arrives, or the segment ends. Timestamps on a track never
/// decrease, so the nesting stays valid.
void
flush_waves(Sink& sink)
{
    using marker_trace::perfetto::Annotation;
    for(auto& [key, events] : sink.wave_events)
    {
        std::sort(events.begin(), events.end(), [](const WaveEvent& a, const WaveEvent& b) {
            return a.ns != b.ns ? a.ns < b.ns : a.kind != b.kind ? a.kind < b.kind : a.seq < b.seq;
        });
        auto& wave = sink.wave_tracks_by_slot[key];
        if(!wave.track)
            wave.track = sink.trace->track(sink.agent_track,
                                           "SE" + std::to_string(sink.shader_engine) + " WGP" +
                                               std::to_string(key >> 16) + " SIMD" +
                                               std::to_string((key >> 8) & 0xFF) + " wave" +
                                               std::to_string(key & 0xFF));
        auto close_all = [&](uint64_t ns) {
            for(; wave.depth; --wave.depth)
                sink.trace->end(wave.track, ns);
            if(wave.wave_open) sink.trace->end(wave.track, ns);
            wave.wave_open = wave.ended = false;
        };
        for(const auto& event : events)
        {
            const uint64_t ns = std::max(event.ns, wave.last_ns);
            if(event.kind == WaveEvent::Start)
            {
                close_all(wave.last_ns);
                wave.last_ns = ns;
                sink.trace->begin(wave.track, ns, sink.names[event.name]);
                wave.wave_open = true;
                continue;
            }
            wave.last_ns = ns;
            if(event.kind == WaveEvent::End)
            {
                wave.ended = true;
                continue;
            }
            if(event.flags & ROCPROFILER_THREAD_TRACE_DECODER_MARKER_FLAGS_NEW_WAVE)
            {
                if(wave.ended)
                    close_all(ns);
                else
                    for(; wave.depth; --wave.depth)
                        sink.trace->end(wave.track, ns);
            }
            if(event.flags & ROCPROFILER_THREAD_TRACE_DECODER_MARKER_FLAGS_INVALID)
                for(; wave.depth; --wave.depth)
                    sink.trace->end(wave.track, ns);
            const bool exit =
                event.flags & ROCPROFILER_THREAD_TRACE_DECODER_MARKER_FLAGS_EXIT_PREVIOUS;
            const bool enter = event.flags & ROCPROFILER_THREAD_TRACE_DECODER_MARKER_FLAGS_ENTER;
            if(exit)
            {
                if(wave.depth)
                {
                    sink.trace->end(wave.track, ns);
                    --wave.depth;
                }
                else
                    ++sink.orphan_exits;
                if(!enter) continue;
            }
            std::vector<Annotation> args{Annotation::uint("marker_id", event.marker_id)};
            if(event.payload.size() == 1)
                args.push_back(Annotation::uint("payload", event.payload[0]));
            else if(!event.payload.empty())
            {
                std::string words;
                char        word[12];
                for(size_t i = 0; i < event.payload.size(); ++i)
                {
                    std::snprintf(word, sizeof(word), i ? " %08x" : "%08x", event.payload[i]);
                    words += word;
                }
                args.push_back(Annotation::string("payload", std::move(words)));
            }
            if(event.dropped) args.push_back(Annotation::uint("payload_dropped", event.dropped));
            if(enter)
            {
                sink.trace->begin(wave.track, ns, sink.names[event.name], args);
                ++wave.depth;
            }
            else
                sink.trace->instant(wave.track, ns, sink.names[event.name], args);
        }
        // Waves do not continue across a segment boundary.
        close_all(wave.last_ns);
    }
    sink.wave_events.clear();
}

/// Writes one counter track per (agent, scope name) from the collected changes.
/// With a resolution, each counter keeps its last value in every bin.
void
write_counters(Sink& sink, const std::map<uint64_t, uint64_t>& agent_tracks)
{
    std::vector<uint64_t> tracks;
    for(const auto& [agent, name] : sink.counters)
        tracks.push_back(sink.trace->counter_track(agent_tracks.at(agent), "waves in " + name));
    std::vector<int64_t> values(tracks.size());
    auto                 emit = [&](uint64_t ns, uint32_t id, int64_t delta) {
        values[id] += delta;
        sink.trace->counter(tracks[id], ns, values[id]);
    };
    if(sink.resolution > 1)
    {
        for(const auto& [key, delta] : sink.binned_deltas)
            emit(key.first, key.second, delta);
        return;
    }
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
        emit(sample.ns, sample.counter, sample.delta);
    }
}

rocprofiler_thread_trace_decoder_status_t
on_records(rocprofiler_thread_trace_decoder_record_type_t type,
           void*                                          data,
           uint64_t                                       count,
           void*                                          userdata)
{
    auto& sink = *static_cast<Sink*>(userdata);
    if(type == ROCPROFILER_THREAD_TRACE_DECODER_RECORD_REALTIME)
    {
        auto* records = static_cast<const rocprofiler_thread_trace_decoder_realtime_t*>(data);
        for(uint64_t i = 0; i < count; ++i)
            sink.realtime.add(static_cast<double>(records[i].shader_clock),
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
    if(type == ROCPROFILER_THREAD_TRACE_DECODER_RECORD_OCCUPANCY)
    {
        auto* records = static_cast<const rocprofiler_thread_trace_decoder_occupancy_t*>(data);
        for(uint64_t i = 0; i < count; ++i)
            buffer_occupancy(sink, records[i]);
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
        auto& totals = sink.totals;
        ++totals.markers;
        totals.payload_words += marker.payload_count;
        if(marker.payload_dropped) ++totals.incomplete;
        if(marker.marker_flags & ROCPROFILER_THREAD_TRACE_DECODER_MARKER_FLAGS_NEW_WAVE)
            ++totals.waves;
        if(marker.marker_flags & ROCPROFILER_THREAD_TRACE_DECODER_MARKER_FLAGS_INVALID)
            ++totals.invalid;
        else if(marker.marker_kind == ROCPROFILER_THREAD_TRACE_DECODER_MARKER_KIND_UNKNOWN)
            ++totals.unknown;

        const double ns = to_cpu_ns(sink, marker.shaderdata.time);
        if(ns < 0)
            ++totals.untimed;
        else
        {
            check_dispatch(sink, ns);
            const auto rounded = static_cast<uint64_t>(ns + 0.5);
            if(sink.counter_tracks) count_marker(sink, marker, rounded);
            if(sink.wave_tracks) buffer_marker(sink, marker, rounded);
        }
        if(!sink.csv) continue;

        const auto& sd = marker.shaderdata;
        std::fprintf(sink.csv,
                     "%lu,%lu,%u,%u,%u,%ld,%.0f,%u,%lu,%u,%u,",
                     static_cast<unsigned long>(sink.agent),
                     static_cast<unsigned long>(sink.shader_engine),
                     sd.cu,
                     sd.simd,
                     sd.wave_id,
                     static_cast<long>(sd.time),
                     ns,
                     marker.marker_flags,
                     static_cast<unsigned long>(marker.kernel_entry.code_object_id),
                     marker.marker_id,
                     marker.marker_kind);
        const char* name = marker.name ? marker.name : "";
        if(std::strpbrk(name, ",\"\r\n"))
        {
            std::fputc('"', sink.csv);
            for(; *name; ++name)
            {
                if(*name == '"') std::fputc('"', sink.csv);
                std::fputc(*name, sink.csv);
            }
            std::fputc('"', sink.csv);
        }
        else
            std::fputs(name, sink.csv);
        std::fputc(',', sink.csv);
        for(uint32_t word = 0; word < marker.payload_count; ++word)
            std::fprintf(sink.csv, word ? " %08x" : "%08x", marker.payload[word]);
        std::fputc('\n', sink.csv);
    }
    return ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS;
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

uint64_t
u64(std::string_view text)
{
    uint64_t result   = 0;
    auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), result);
    if(error != std::errc{} || end != text.data() + text.size())
        throw std::runtime_error("invalid unsigned integer: " + std::string(text));
    return result;
}

/// Writes one counter track per SPM counter and GPU. A sample counts the events
/// since the previous one, so its value is drawn from the previous sample's
/// time. With a resolution, samples are summed into bins instead.
void
write_spm(marker_trace::perfetto::Writer&     trace,
          const Value&                        manifest,
          const std::string&                  directory,
          const std::map<uint64_t, ClockMap>& ref_to_cpu,
          const std::map<uint64_t, uint64_t>& agent_tracks,
          uint64_t                            resolution)
{
    std::map<std::pair<uint64_t, uint64_t>, std::string> names;  ///< (agent, counter)
    read_tsv(directory + "/spm_counters.tsv", 3, [&](const auto& row) {
        names[{u64(row[0]), u64(row[1])}] = row[2];
    });
    for(const auto& stream : manifest.at("spm"))
    {
        const uint64_t agent = stream.at("agent").get<uint64_t>();
        // gfx9 SPM uses shader cycles. Converting it requires SQ_CYCLES rather than
        // the GPU reference-clock pairs used for RDNA samples.
        const auto& agents = manifest.at("agents");
        auto        device = std::find_if(
            agents.begin(), agents.end(), [agent](const Value& a) { return a.at("id") == agent; });
        if(device != agents.end() && device->at("name").get<std::string>().rfind("gfx9", 0) == 0)
        {
            std::fprintf(stderr,
                         "agent %lu: gfx9 SPM samples are available in the raw capture only\n",
                         static_cast<unsigned long>(agent));
            continue;
        }
        auto clock  = ref_to_cpu.find(agent);
        auto parent = agent_tracks.find(agent);
        if(clock == ref_to_cpu.end() || !clock->second.valid() || parent == agent_tracks.end())
        {
            std::fprintf(stderr,
                         "agent %lu: SPM samples without clock data\n",
                         static_cast<unsigned long>(agent));
            continue;
        }
        // A callback boundary can split a timestamp. Sort compact records once, then
        // merge both partial sums and display bins in a single sequential pass.
        using marker_trace::SpmSample;
        const auto path  = directory + "/" + stream.at("file").get<std::string>();
        const auto count = stream.at("samples").get<uint64_t>();
        if(count > SIZE_MAX / sizeof(SpmSample) ||
           std::filesystem::file_size(path) != count * sizeof(SpmSample))
            throw std::runtime_error("incomplete SPM samples in " + path);
        std::vector<SpmSample> samples(count);
        std::ifstream          file(path, std::ios::binary);
        if(!file.read(reinterpret_cast<char*>(samples.data()), count * sizeof(SpmSample)))
            throw std::runtime_error("cannot read " + path);
        std::sort(samples.begin(), samples.end(), [](const auto& a, const auto& b) {
            return std::tie(a.counter_id, a.timestamp) < std::tie(b.counter_id, b.timestamp);
        });
        size_t counters = 0;
        for(size_t i = 0; i < samples.size(); ++counters)
        {
            const auto counter = samples[i].counter_id;
            auto       name    = names.find({agent, counter});
            const auto track   = trace.counter_track(
                parent->second,
                "SPM " + (name == names.end() ? std::to_string(counter) : name->second));
            std::optional<uint64_t> bin;
            double                  sum = 0, last = -1, previous = -1;
            auto                    emit = [&] {
                if(bin && last != sum) trace.counter(track, *bin, last = sum);
            };
            do
            {
                auto sample = samples[i++];
                while(i < samples.size() && samples[i].counter_id == counter &&
                      samples[i].timestamp == sample.timestamp)
                    sample.value += samples[i++].value;
                if(previous >= 0)
                {
                    const auto start = static_cast<uint64_t>(previous + 0.5);
                    const auto ns    = resolution > 1 ? start - start % resolution : start;
                    if(bin != ns)
                    {
                        emit();
                        bin = ns;
                        sum = 0;
                    }
                    sum += sample.value;
                }
                previous = clock->second(static_cast<double>(sample.timestamp));
            } while(i < samples.size() && samples[i].counter_id == counter);
            emit();
            if(previous >= 0)
            {
                const auto end = static_cast<uint64_t>(previous + 0.5);
                trace.counter(
                    track, resolution > 1 ? end - end % resolution + resolution : end, 0.0);
            }
        }
        std::printf("agent %lu: %lu SPM samples, %zu counters\n",
                    static_cast<unsigned long>(agent),
                    static_cast<unsigned long>(stream.at("samples").get<uint64_t>()),
                    counters);
    }
}

int
run(int argc, char** argv)
{
    if(argc < 2 || std::strcmp(argv[1], "--help") == 0)
    {
        std::fprintf(
            stderr,
            "usage: %s <capture-dir> [--csv FILE] [--perfetto FILE] [--tracks waves|counters|both] "
            "[--resolution-ns N]\n",
            argv[0]);
        return argc < 2 ? 2 : 0;
    }
    const std::string directory = argv[1];
    std::string       csv_path, perfetto_path, tracks = "counters";
    uint64_t          resolution = 0;
    for(int i = 2; i < argc; ++i)
    {
        if(std::strcmp(argv[i], "--csv") == 0 && i + 1 < argc)
            csv_path = argv[++i];
        else if(std::strcmp(argv[i], "--perfetto") == 0 && i + 1 < argc)
            perfetto_path = argv[++i];
        else if(std::strcmp(argv[i], "--resolution-ns") == 0 && i + 1 < argc)
            resolution = u64(argv[++i]);
        else if(std::strcmp(argv[i], "--tracks") == 0 && i + 1 < argc)
        {
            tracks = argv[++i];
            if(tracks != "waves" && tracks != "counters" && tracks != "both")
            {
                std::fprintf(stderr, "--tracks must be waves, counters or both\n");
                return 2;
            }
        }
        else
        {
            std::fprintf(stderr, "unknown argument: %s\n", argv[i]);
            return 2;
        }
    }

    std::ifstream manifest_file(directory + "/manifest.json");
    if(!manifest_file) throw std::runtime_error("cannot open " + directory + "/manifest.json");
    const Value manifest = Value::parse(manifest_file);
    if(manifest.at("version") != 1) throw std::runtime_error("unsupported capture format");

    auto aliases = [](const std::string& a, const std::string& b) {
        namespace fs = std::filesystem;
        return !a.empty() && !b.empty() &&
               (fs::weakly_canonical(fs::absolute(a)) == fs::weakly_canonical(fs::absolute(b)) ||
                (fs::exists(a) && fs::exists(b) && fs::equivalent(a, b)));
    };
    if(aliases(csv_path, perfetto_path))
        throw std::runtime_error("CSV and Perfetto require distinct output files");
    auto protect = [&](const std::string& name) {
        const auto input = directory + "/" + name;
        if(aliases(csv_path, input) || aliases(perfetto_path, input))
            throw std::runtime_error("output would overwrite capture input " + input);
    };
    for(const auto* name : {"manifest.json",
                            "kernel_symbols.tsv",
                            "host_operations.tsv",
                            "host_api.tsv",
                            "kernel_dispatches.tsv",
                            "spm_counters.tsv"})
        protect(name);
    for(const auto* key : {"code_objects", "streams", "spm"})
        if(manifest.contains(key))
            for(const auto& entry : manifest.at(key))
                protect(entry.at("file").get<std::string>());

    // GPU virtual address spaces can overlap. Load only the code objects of the agent
    // whose traces will be parsed with each handle.
    std::map<uint64_t, Decoder> decoders;
    for(const auto& stream : manifest.at("streams"))
        decoders.try_emplace(stream.at("agent").get<uint64_t>());
    for(const auto& object : manifest.at("code_objects"))
    {
        const auto decoder = decoders.find(object.at("agent").get<uint64_t>());
        if(decoder == decoders.end()) continue;
        const MappedFile elf(directory + "/" + object.at("file").get<std::string>());
        const uint64_t   size = object.at("load_size").get<uint64_t>()
                                    ? object.at("load_size").get<uint64_t>()
                                    : elf.length();
        const auto       status =
            rocprof_trace_decoder_codeobj_load(decoder->second.handle,
                                               object.at("id").get<uint64_t>(),
                                               object.at("load_base").get<uint64_t>(),
                                               size,
                                               elf.bytes(),
                                               elf.length());
        check(status, "load code object " + object.at("file").get<std::string>());
    }

    // All streams of an agent share its reference clock, so pool their pairs.
    std::map<uint64_t, ClockMap> ref_to_cpu;
    for(const auto& stream : manifest.at("streams"))
        for(const auto& pair : stream.at("clock"))
            ref_to_cpu[stream.at("agent").get<uint64_t>()].add(
                static_cast<double>(pair.at(0).get<uint64_t>()),
                static_cast<double>(pair.at(1).get<uint64_t>()));
    for(auto& [agent, map] : ref_to_cpu)
        map.finish();

    // Kernel names by ID (dispatches) and by entry point (waves). A wave's PC
    // is an offset from its code object's load base.
    std::map<uint64_t, uint64_t> load_bases;
    for(const auto& object : manifest.at("code_objects"))
        load_bases[object.at("id").get<uint64_t>()] = object.at("load_base").get<uint64_t>();
    std::map<uint64_t, std::string>                      kernel_names;
    std::map<std::pair<uint64_t, uint64_t>, std::string> kernel_entries;
    read_tsv(directory + "/kernel_symbols.tsv", 4, [&](const auto& row) {
        std::string name = row[3];
        if(name.size() > 3 && name.compare(name.size() - 3, 3, ".kd") == 0)
            name.resize(name.size() - 3);
        name                       = demangle(name);
        kernel_names[u64(row[0])]  = name;
        const uint64_t code_object = u64(row[1]), entry = u64(row[2]);
        auto           base = load_bases.find(code_object);
        if(base != load_bases.end() && entry >= base->second)
            kernel_entries[{code_object, entry - base->second}] = name;
    });
    std::map<uint64_t, std::vector<Dispatch>> dispatches;
    using marker_trace::perfetto::Annotation;
    std::unique_ptr<marker_trace::perfetto::Writer> trace;
    std::map<uint64_t, uint64_t>                    agent_tracks;
    const uint64_t                                  host_pid = manifest.at("pid").get<uint64_t>();
    if(!perfetto_path.empty())
    {
        trace = std::make_unique<marker_trace::perfetto::Writer>(perfetto_path);
        trace->process(host_pid, "host (pid " + std::to_string(host_pid) + ")");
        std::map<std::pair<uint32_t, uint32_t>, std::string> operations;
        read_tsv(directory + "/host_operations.tsv", 3, [&](const auto& row) {
            operations[{uint32_t(u64(row[0])), uint32_t(u64(row[1]))}] = row[2];
        });
        std::map<uint64_t, uint64_t> thread_tracks;
        read_tsv(directory + "/host_api.tsv", 6, [&](const auto& row) {
            if(u64(row[5]) - u64(row[4]) < resolution) return;
            const uint64_t thread = u64(row[2]);
            auto&          track  = thread_tracks[thread];
            if(!track) track = trace->thread(host_pid, thread, "thread " + std::to_string(thread));
            auto it = operations.find({uint32_t(u64(row[0])), uint32_t(u64(row[1]))});
            trace->begin(track,
                         u64(row[4]),
                         it == operations.end() ? "op " + row[1] : it->second,
                         {Annotation::uint("correlation_id", u64(row[3]))});
            trace->end(track, u64(row[5]));
        });

        // Each GPU is a process-like group of queue and wave-slot tracks.
        uint64_t next_pid = host_pid + 1;
        for(const auto& agent : manifest.at("agents"))
            agent_tracks[agent.at("id").get<uint64_t>()] =
                trace->process(next_pid++,
                               "GPU " + agent.at("name").get<std::string>() + " (agent " +
                                   std::to_string(agent.at("id").get<uint64_t>()) + ")");
        if(manifest.contains("spm"))
            write_spm(*trace, manifest, directory, ref_to_cpu, agent_tracks, resolution);
    }
    std::map<std::pair<uint64_t, uint64_t>, uint64_t> queue_tracks;
    read_tsv(directory + "/kernel_dispatches.tsv", 10, [&](const auto& row) {
        dispatches[u64(row[0])].push_back({u64(row[6]), u64(row[7])});
        if(!trace || !agent_tracks.count(u64(row[0])) || u64(row[7]) - u64(row[6]) < resolution)
            return;
        auto& track = queue_tracks[{u64(row[0]), u64(row[1])}];
        if(!track) track = trace->track(agent_tracks[u64(row[0])], "queue " + row[1]);
        auto name = kernel_names.find(u64(row[2]));
        trace->begin(track,
                     u64(row[6]),
                     name == kernel_names.end() ? "kernel " + row[2] : name->second,
                     {Annotation::uint("dispatch_id", u64(row[3])),
                      Annotation::uint("correlation_id", u64(row[4])),
                      Annotation::string("grid", row[8]),
                      Annotation::string("workgroup", row[9])});
        trace->end(track, u64(row[7]));
    });
    for(auto& [agent, list] : dispatches)
    {
        std::sort(list.begin(), list.end(), [](const Dispatch& a, const Dispatch& b) {
            return a.start < b.start;
        });
        for(size_t i = 1; i < list.size(); ++i)
            list[i].end = std::max(list[i - 1].end, list[i].end);
    }

    Sink sink;
    sink.trace          = trace.get();
    sink.resolution     = resolution;
    sink.kernels        = &kernel_entries;
    sink.wave_tracks    = trace && tracks != "counters";
    sink.counter_tracks = trace && tracks != "waves";
    std::unique_ptr<std::FILE, int (*)(std::FILE*)> csv(nullptr, &std::fclose);
    if(!csv_path.empty())
    {
        csv.reset(std::fopen(csv_path.c_str(), "w"));
        sink.csv = csv.get();
        if(!sink.csv) throw std::runtime_error("cannot create " + csv_path);
        std::fputs("agent,se,cu,simd,wave,shader_time,time_ns,flags,code_object,marker_id,kind,"
                   "name,payload\n",
                   sink.csv);
    }

    const ClockMap              no_clock;
    const std::vector<Dispatch> no_dispatches;
    uint64_t                    total_bytes = 0;
    const auto                  begin       = std::chrono::steady_clock::now();
    for(const auto& stream : manifest.at("streams"))
    {
        const auto handle = decoders.at(stream.at("agent").get<uint64_t>()).handle;
        sink.wave_tracks_by_slot.clear();
        sink.agent         = stream.at("agent").get<uint64_t>();
        sink.agent_track   = agent_tracks.count(sink.agent) ? agent_tracks[sink.agent] : 0;
        sink.shader_engine = stream.at("shader_engine").get<uint64_t>();
        sink.ref_to_cpu    = ref_to_cpu.count(sink.agent) ? &ref_to_cpu[sink.agent] : &no_clock;
        sink.dispatches = dispatches.count(sink.agent) ? &dispatches[sink.agent] : &no_dispatches;
        const MappedFile file(directory + "/" + stream.at("file").get<std::string>());
        const auto&      segments = stream.at("segments");
        if(stream.at("bytes") != file.length() ||
           (file.length() && (segments.empty() || segments.at(0).at("offset") != 0)))
            throw std::runtime_error("incomplete trace stream " +
                                     stream.at("file").get<std::string>());
        const Totals before = sink.totals;
        for(size_t i = 0; i < segments.size(); ++i)
        {
            const uint64_t offset = segments[i].at("offset").get<uint64_t>();
            const uint64_t end    = i + 1 < segments.size()
                                        ? segments[i + 1].at("offset").get<uint64_t>()
                                        : file.length();
            if(end < offset || end > file.length())
                throw std::runtime_error("invalid segment offsets");
            if(end == offset) continue;
            if(segments[i].at("data_lost").get<bool>() || segments[i].at("gap_before").get<bool>())
                std::fprintf(stderr,
                             "agent %lu SE %lu: segment %zu follows lost trace data\n",
                             static_cast<unsigned long>(sink.agent),
                             static_cast<unsigned long>(sink.shader_engine),
                             i);
            const uint8_t* bytes = file.bytes() + offset;
            // Pass 1: shader clock to reference clock for this segment.
            sink.realtime.clear();
            set_filter(handle, {ROCPROFILER_THREAD_TRACE_DECODER_RECORD_REALTIME});
            check(rocprof_trace_decoder_parse(handle, bytes, end - offset, on_records, &sink),
                  "parse");
            sink.realtime.finish();
            sink.shader_to_ref = &sink.realtime;
            // Pass 2: markers, plus wave start/end for the wave tracks.
            if(sink.wave_tracks)
                set_filter(handle,
                           {ROCPROFILER_THREAD_TRACE_DECODER_RECORD_MARKER,
                            ROCPROFILER_THREAD_TRACE_DECODER_RECORD_INFO,
                            ROCPROFILER_THREAD_TRACE_DECODER_RECORD_OCCUPANCY});
            else
                set_filter(handle,
                           {ROCPROFILER_THREAD_TRACE_DECODER_RECORD_MARKER,
                            ROCPROFILER_THREAD_TRACE_DECODER_RECORD_INFO});
            check(rocprof_trace_decoder_parse(handle, bytes, end - offset, on_records, &sink),
                  "parse");
            total_bytes += end - offset;
            // Scopes cannot continue across a segment boundary.
            if(sink.trace)
                for(auto& [key, slot] : sink.counter_slots)
                    while(!slot.scopes.empty())
                    {
                        const uint32_t id = slot.scopes.back();
                        slot.scopes.pop_back();
                        if(std::find(slot.scopes.begin(), slot.scopes.end(), id) ==
                           slot.scopes.end())
                            sink.delta(slot.last_ns, id, -1);
                    }
            sink.counter_slots.clear();
            if(sink.wave_tracks) flush_waves(sink);
        }
        std::printf("agent %lu SE %lu: %lu bytes, %zu segment(s), %lu markers, %lu waves, %lu "
                    "payload words, "
                    "%lu incomplete, %lu unknown, %lu invalid\n",
                    static_cast<unsigned long>(sink.agent),
                    static_cast<unsigned long>(sink.shader_engine),
                    static_cast<unsigned long>(file.length()),
                    segments.size(),
                    static_cast<unsigned long>(sink.totals.markers - before.markers),
                    static_cast<unsigned long>(sink.totals.waves - before.waves),
                    static_cast<unsigned long>(sink.totals.payload_words - before.payload_words),
                    static_cast<unsigned long>(sink.totals.incomplete - before.incomplete),
                    static_cast<unsigned long>(sink.totals.unknown - before.unknown),
                    static_cast<unsigned long>(sink.totals.invalid - before.invalid));
    }
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
    const auto& totals = sink.totals;
    std::printf("total: %lu markers, %lu waves, %lu payload words, %lu incomplete, %lu unknown, "
                "%lu invalid; "
                "%.1f MB decoded at %.0f MB/s\n",
                static_cast<unsigned long>(totals.markers),
                static_cast<unsigned long>(totals.waves),
                static_cast<unsigned long>(totals.payload_words),
                static_cast<unsigned long>(totals.incomplete),
                static_cast<unsigned long>(totals.unknown),
                static_cast<unsigned long>(totals.invalid),
                total_bytes / 1e6,
                seconds > 0 ? total_bytes / seconds / 1e6 : 0.0);
    std::printf("timing: %lu markers without clock data, %lu outside every kernel dispatch, %lu "
                "within %.0f ns of one "
                "(max %.0f ns away)\n",
                static_cast<unsigned long>(totals.untimed),
                static_cast<unsigned long>(totals.outside_dispatch),
                static_cast<unsigned long>(totals.near_dispatch),
                DispatchSlackNs,
                totals.max_outside_ns);

    if(sink.wave_tracks)
        std::printf("waves: %lu wave starts without a kernel symbol, %lu exits without an open "
                    "scope in their wave\n",
                    static_cast<unsigned long>(sink.unresolved_kernels),
                    static_cast<unsigned long>(sink.orphan_exits));
    if(sink.counter_tracks) write_counters(sink, agent_tracks);
    if(sink.csv)
    {
        const bool failed = std::ferror(sink.csv) != 0;
        if(std::fclose(csv.release()) != 0 || failed)
            throw std::runtime_error("cannot write " + csv_path);
    }
    if(trace) trace->finish();
    return 0;
}
}  // namespace

int
main(int argc, char** argv)
{
    try
    {
        return run(argc, argv);
    } catch(const std::exception& error)
    {
        std::fprintf(stderr, "marker-trace-decode: %s\n", error.what());
        return 1;
    }
}
