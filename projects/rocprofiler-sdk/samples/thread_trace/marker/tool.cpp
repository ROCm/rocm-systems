// SPDX-License-Identifier: MIT
#include "capture.hpp"
#include "spm_sample.hpp"

#include <rocprofiler-sdk/buffer_tracing.h>
#include <rocprofiler-sdk/callback_tracing.h>
#include <rocprofiler-sdk/experimental/spm.h>
#include <rocprofiler-sdk/experimental/thread-trace/agent.h>
#include <rocprofiler-sdk/registration.h>
#include <rocprofiler-sdk/rocprofiler.h>

#include <sys/stat.h>
#include <atomic>
#include <bitset>
#include <cctype>
#include <cinttypes>
#include <optional>
#include <sstream>
#include <unordered_map>

namespace marker_trace
{
namespace
{
void
check(rocprofiler_status_t status, const char* operation)
{
    if(status != ROCPROFILER_STATUS_SUCCESS)
        throw std::runtime_error(std::string(operation) + ": " +
                                 rocprofiler_get_status_string(status));
}

uint64_t
number(const std::string& text)
{
    if(text.empty() || !std::isdigit(static_cast<unsigned char>(text.front())))
        throw std::invalid_argument("expected unsigned integer: " + text);
    size_t end   = 0;
    auto   value = std::stoull(text, &end, 0);
    if(end != text.size()) throw std::invalid_argument("invalid integer: " + text);
    return value;
}

uint64_t
setting(const json& config, const char* key, uint64_t fallback, const char* env = nullptr)
{
    if(env)
        if(const auto* value = std::getenv(env)) return number(value);
    if(!config.contains(key)) return fallback;
    if(!config.at(key).is_number_unsigned())
        throw std::invalid_argument(std::string(key) + " must be an unsigned integer");
    return config.at(key).get<uint64_t>();
}

uint64_t
mib(uint64_t value)
{
    if(value > (SIZE_MAX >> 20)) throw std::invalid_argument("buffer size overflows");
    return value << 20;
}

struct Config
{
    uint64_t                 mask, buffer, queue;
    std::optional<uint64_t>  buffers;
    bool                     debug, refclk = false;
    uint64_t                 interval = 4096;
    std::vector<std::string> counters;

    Config()
    {
        auto root = json::object();
        if(const char* path = std::getenv("MARKER_TRACE_CONFIG"))
        {
            std::ifstream file(path);
            if(!file) throw std::runtime_error(std::string("cannot open ") + path);
            root = json::parse(file);
            if(!root.is_object()) throw std::invalid_argument("expected configuration object");
        }
        mask   = setting(root, "shader_engine_mask", 0, "MARKER_TRACE_SE_MASK");
        buffer = mib(setting(root, "buffer_mb", 32, "MARKER_TRACE_BUFFER_MB"));
        if(!buffer || buffer >= (uint64_t{1} << 34))
            throw std::invalid_argument("buffer_mb must be 1..16383");
        queue = mib(setting(root, "queue_mb", 512, "MARKER_TRACE_QUEUE_MB"));
        if(const char* value = std::getenv("MARKER_TRACE_NUM_BUFFERS"))
        {
            buffers = number(value);
            if(*buffers < 3 || *buffers > 64)
                throw std::invalid_argument("MARKER_TRACE_NUM_BUFFERS must be 3..64");
        }
        debug = setting(root, "debug", 0, "MARKER_TRACE_DEBUG") != 0;
        if(root.contains("spm"))
        {
            const auto& spm = root.at("spm");
            if(!spm.is_object()) throw std::invalid_argument("expected spm configuration object");
            counters        = spm.value("counters", counters);
            interval        = setting(spm, "sample_interval", interval);
            const auto unit = spm.value("sample_interval_unit", std::string{"sclk_cycles"});
            if(unit != "sclk_cycles" && unit != "refclk_cycles")
                throw std::invalid_argument("invalid SPM interval unit");
            refclk = unit == "refclk_cycles";
        }
    }
};

struct Capture;
struct Agent
{
    explicit Agent(Capture& session)
    : capture(session)
    {}
    Capture&                                       capture;
    rocprofiler_agent_id_t                         id{};
    rocprofiler_context_id_t                       context{}, spm_context{};
    rocprofiler_buffer_id_t                        spm_buffer{};
    std::optional<rocprofiler_counter_config_id_t> spm_config;
    std::vector<std::unique_ptr<TraceStream>>      streams;
    std::string                                    spm_name;
    std::ofstream                                  spm_file;
    std::mutex                                     spm_mutex;
    uint64_t                                       samples = 0;
};

struct Capture
{
    Config                              config;
    fs::path                            dir;
    rocprofiler_context_id_t            host{};
    rocprofiler_buffer_id_t             host_buffer{};
    bool                                has_host_buffer = false;
    std::vector<std::unique_ptr<Agent>> agents;
    size_t                              stream_count = 0;
    std::mutex                          objects_mutex, host_mutex;
    std::map<uint64_t, json>            objects;
    json                                agent_info = json::array();
    std::ofstream                       symbols, dispatches, api, operations, counter_names;
    uint64_t                            start_ns = 0;
    std::atomic<bool>                   failed{false};

    // Never unwind into the runtime or terminate the application on a capture I/O failure.
    template <class F>
    void record(F&& f) noexcept
    {
        if(failed.load(std::memory_order_relaxed)) return;
        try
        {
            f();
        } catch(const std::exception& e)
        {
            if(!failed.exchange(true)) std::fprintf(stderr, "marker-trace: %s\n", e.what());
        }
    }

    void open()
    {
        const char* requested = std::getenv("MARKER_TRACE_OUTPUT");
        dir                   = fs::absolute(requested && *requested ? requested
                                                                     : "marker-trace-" + std::to_string(getpid()));
        if(::mkdir(dir.c_str(), 0700) != 0)
            throw std::system_error(errno, std::generic_category(), dir.string());
        auto table = [&](const char* name, const char* header) {
            auto out = output(dir / name);
            out << header << '\n';
            return out;
        };
        symbols    = table("kernel_symbols.tsv", "kernel_id\tcode_object_id\tentry_address\tname");
        dispatches = table("kernel_dispatches.tsv",
                           "agent\tqueue\tkernel_id\tdispatch_id\tcorrelation_id\tthread_id\tstart_"
                           "ns\tend_ns\tgrid\tworkgroup");
        api =
            table("host_api.tsv", "domain\toperation\tthread_id\tcorrelation_id\tstart_ns\tend_ns");
        operations = table("host_operations.tsv", "domain\toperation\tname");
        if(!config.counters.empty())
            counter_names = table("spm_counters.tsv", "agent\tcounter\tname");
        check(rocprofiler_get_timestamp(&start_ns), "start timestamp");
    }

    void finish()
    {
        json streams = json::array(), spm = json::array(), code_objects = json::array();
        for(auto& agent : agents)
        {
            for(size_t se = 0; se < agent->streams.size(); ++se)
                if(agent->streams[se])
                {
                    auto stream = agent->streams[se]->finish(agent->id.handle, se);
                    if(!stream.is_null()) streams.push_back(std::move(stream));
                }
            if(agent->spm_file.is_open())
            {
                agent->spm_file.close();
                spm.push_back({{"agent", agent->id.handle},
                               {"file", agent->spm_name},
                               {"samples", agent->samples}});
            }
        }
        for(auto& [id, object] : objects)
            code_objects.push_back(std::move(object));
        for(auto* file : {&symbols, &dispatches, &api, &operations, &counter_names})
            if(file->is_open()) file->close();
        uint64_t end_ns = 0;
        check(rocprofiler_get_timestamp(&end_ns), "end timestamp");
        json manifest = {{"version", 1},
                         {"pid", getpid()},
                         {"start_ns", start_ns},
                         {"end_ns", end_ns},
                         {"agents", std::move(agent_info)},
                         {"code_objects", std::move(code_objects)},
                         {"streams", std::move(streams)},
                         {"spm", std::move(spm)},
                         {"malformed_frames", 0}};
        auto out      = output(dir / "manifest.json.tmp");
        out << manifest << '\n';
        out.close();
        fs::rename(dir / "manifest.json.tmp", dir / "manifest.json");
    }
};

void
save_elf(const fs::path& path, const rocprofiler_callback_tracing_code_object_load_data_t& data)
{
    auto out = output(path);
    if(data.storage_type == ROCPROFILER_CODE_OBJECT_STORAGE_TYPE_MEMORY)
    {
        if(!data.memory_base || !data.memory_size)
            throw std::runtime_error("empty in-memory code object");
        out.write(reinterpret_cast<const char*>(data.memory_base), data.memory_size);
    }
    else
    {
        struct stat st
        {};
        if(data.storage_type != ROCPROFILER_CODE_OBJECT_STORAGE_TYPE_FILE ||
           fstat(data.storage_file, &st) < 0 || st.st_size <= 0)
            throw std::runtime_error("cannot stat code object " + path.string());
        uint64_t          offset = 0, size = 0;
        const std::string uri  = data.uri ? data.uri : "";
        const auto        hash = uri.find('#');
        if(hash != std::string::npos)
        {
            std::istringstream params(uri.substr(hash + 1));
            for(std::string p; std::getline(params, p, '&');)
            {
                if(p.compare(0, 7, "offset=") == 0) offset = number(p.substr(7));
                if(p.compare(0, 5, "size=") == 0) size = number(p.substr(5));
            }
        }
        const auto length = static_cast<uint64_t>(st.st_size);
        if(offset >= length || size > length - offset)
            throw std::runtime_error("invalid code object range in " + uri);
        if(!size) size = length - offset;
        char block[64 * 1024];
        while(size)
        {
            const auto n =
                pread(data.storage_file, block, std::min<uint64_t>(sizeof(block), size), offset);
            if(n < 0 && errno == EINTR) continue;
            if(n <= 0) throw std::runtime_error("short code object read in " + uri);
            out.write(block, n);
            offset += n;
            size -= n;
        }
    }
    out.close();
}

void
on_object(rocprofiler_callback_tracing_record_t r, rocprofiler_user_data_t*, void* userdata)
{
    auto& c = *static_cast<Capture*>(userdata);
    c.record([&] {
        std::lock_guard lock(c.objects_mutex);
        if(r.operation == ROCPROFILER_CODE_OBJECT_DEVICE_KERNEL_SYMBOL_REGISTER &&
           r.phase == ROCPROFILER_CALLBACK_PHASE_LOAD)
        {
            const auto& d = *static_cast<
                rocprofiler_callback_tracing_code_object_kernel_symbol_register_data_t*>(r.payload);
            c.symbols << d.kernel_id << '\t' << d.code_object_id << '\t'
                      << d.kernel_object + d.kernel_code_entry_byte_offset << '\t'
                      << (d.kernel_name ? d.kernel_name : "") << '\n';
        }
        if(r.operation != ROCPROFILER_CODE_OBJECT_LOAD) return;
        const auto& d =
            *static_cast<rocprofiler_callback_tracing_code_object_load_data_t*>(r.payload);
        if(r.phase == ROCPROFILER_CALLBACK_PHASE_UNLOAD)
        {
            if(auto it = c.objects.find(d.code_object_id); it != c.objects.end())
                it->second["unloaded"] = true;
            return;
        }
        if(r.phase != ROCPROFILER_CALLBACK_PHASE_LOAD) return;
        const auto name = "agent" + std::to_string(d.agent_id.handle) + "_code_object_id_" +
                          std::to_string(d.code_object_id) + ".out";
        save_elf(c.dir / name, d);
        c.objects[d.code_object_id] = {{"id", d.code_object_id},
                                       {"agent", d.agent_id.handle},
                                       {"load_base", d.load_base},
                                       {"load_size", d.load_size},
                                       {"load_delta", d.load_delta},
                                       {"uri", d.uri ? d.uri : ""},
                                       {"file", name},
                                       {"unloaded", false}};
    });
}

void
on_shader(rocprofiler_thread_trace_shader_data_t d, rocprofiler_user_data_t userdata)
{
    auto& a = *static_cast<Agent*>(userdata.ptr);
    a.capture.record([&] {
        auto& stream = a.streams.at(d.shader_engine_id);
        if(!stream || d.agent.handle != a.id.handle)
            throw std::runtime_error("unexpected trace stream");
        if(a.capture.config.debug)
            std::fprintf(stderr,
                         "marker-trace: agent=%" PRIu64 " SE=%" PRId64 " chunk=%" PRIu64
                         " bytes=%" PRIu64 " flags=%u\n",
                         a.id.handle,
                         d.shader_engine_id,
                         d.chunk_index,
                         d.data_size,
                         unsigned(d.flags));
        stream->receive(d, a.capture.config.queue / a.capture.stream_count);
    });
}

void
on_host(rocprofiler_context_id_t,
        rocprofiler_buffer_id_t,
        rocprofiler_record_header_t** headers,
        size_t                        count,
        void*                         userdata,
        uint64_t                      dropped)
{
    auto& c = *static_cast<Capture*>(userdata);
    c.record([&] {
        if(dropped) throw std::runtime_error("host trace records dropped");
        std::lock_guard lock(c.host_mutex);
        for(size_t i = 0; i < count; ++i)
        {
            const auto& h = *headers[i];
            if(h.category != ROCPROFILER_BUFFER_CATEGORY_TRACING) continue;
            if(h.kind == ROCPROFILER_BUFFER_TRACING_KERNEL_DISPATCH)
            {
                const auto& r =
                    *static_cast<rocprofiler_buffer_tracing_kernel_dispatch_record_t*>(h.payload);
                const auto& d = r.dispatch_info;
                c.dispatches << d.agent_id.handle << '\t' << d.queue_id.handle << '\t'
                             << d.kernel_id << '\t' << d.dispatch_id << '\t'
                             << r.correlation_id.internal << '\t' << r.thread_id << '\t'
                             << r.start_timestamp << '\t' << r.end_timestamp << '\t'
                             << d.grid_size.x << 'x' << d.grid_size.y << 'x' << d.grid_size.z
                             << '\t' << d.workgroup_size.x << 'x' << d.workgroup_size.y << 'x'
                             << d.workgroup_size.z << '\n';
            }
            else if(h.kind == ROCPROFILER_BUFFER_TRACING_HIP_RUNTIME_API)
            {
                const auto& r =
                    *static_cast<rocprofiler_buffer_tracing_hip_api_record_t*>(h.payload);
                c.api << r.kind << '\t' << r.operation << '\t' << r.thread_id << '\t'
                      << r.correlation_id.internal << '\t' << r.start_timestamp << '\t'
                      << r.end_timestamp << '\n';
            }
        }
    });
}

void
on_spm(rocprofiler_context_id_t,
       rocprofiler_buffer_id_t,
       rocprofiler_record_header_t** headers,
       size_t                        count,
       void*                         userdata,
       uint64_t                      dropped)
{
    auto& a = *static_cast<Agent*>(userdata);
    a.capture.record([&] {
        if(dropped) throw std::runtime_error("SPM records dropped");
        // Reduce per-instance records before writing. A sample spanning callbacks contributes
        // partial sums, combined by (counter, timestamp) in the offline reader.
        std::unordered_map<uint64_t, std::unordered_map<uint64_t, double>> sums;
        for(size_t i = 0; i < count; ++i)
        {
            const auto& h = *headers[i];
            if(h.category != ROCPROFILER_BUFFER_CATEGORY_COUNTERS ||
               h.kind != ROCPROFILER_COUNTER_RECORD_VALUE)
                continue;
            const auto&              r = *static_cast<rocprofiler_spm_counter_record_t*>(h.payload);
            rocprofiler_counter_id_t counter{};
            check(rocprofiler_query_record_counter_id(r.id, &counter), "SPM counter ID");
            sums[counter.handle][r.timestamp] += r.value;
        }
        if(sums.empty()) return;
        std::vector<SpmSample> samples;
        for(const auto& [counter, timestamps] : sums)
            for(const auto& [timestamp, value] : timestamps)
                samples.push_back({timestamp, counter, value});
        std::lock_guard lock(a.spm_mutex);
        if(!a.spm_file.is_open()) a.spm_file = output(a.capture.dir / a.spm_name);
        a.spm_file.write(reinterpret_cast<const char*>(samples.data()),
                         samples.size() * sizeof(SpmSample));
        a.samples += samples.size();
    });
}

void
configure_spm(Agent& a)
{
    auto&                                 c = a.capture;
    std::vector<rocprofiler_counter_id_t> selected;
    auto                                  enumerate =
        [](rocprofiler_agent_id_t, rocprofiler_counter_id_t* list, size_t n, void* arg) {
            auto& out = *static_cast<std::vector<rocprofiler_counter_id_t>*>(arg);
            try
            {
                if(n) out.assign(list, list + n);
            } catch(const std::exception&)
            {
                return ROCPROFILER_STATUS_ERROR;
            }
            return ROCPROFILER_STATUS_SUCCESS;
        };
    std::vector<rocprofiler_counter_id_t> supported;
    auto status = rocprofiler_spm_iterate_agent_supported_counters(a.id, enumerate, &supported);
    if(status == ROCPROFILER_STATUS_ERROR_AGENT_ARCH_NOT_SUPPORTED)
    {
        std::fprintf(stderr, "marker-trace: SPM unavailable on agent %" PRIu64 "\n", a.id.handle);
        return;
    }
    check(status, "SPM counter enumeration");
    for(const auto& name : c.config.counters)
    {
        auto it = std::find_if(supported.begin(), supported.end(), [&](auto id) {
            rocprofiler_counter_info_v0_t info{};
            check(rocprofiler_query_counter_info(id, ROCPROFILER_COUNTER_INFO_VERSION_0, &info),
                  "SPM counter info");
            return info.name && name == info.name;
        });
        if(it == supported.end()) throw std::runtime_error("unavailable SPM counter " + name);
        selected.push_back(*it);
        c.counter_names << a.id.handle << '\t' << it->handle << '\t' << name << '\n';
    }
    rocprofiler_spm_parameters_t interval{};
    interval.size  = sizeof(interval);
    interval.type  = c.config.refclk ? ROCPROFILER_SPM_PARAMETER_TYPE_SAMPLE_INTERVAL_REFCLK_CYCLES
                                     : ROCPROFILER_SPM_PARAMETER_TYPE_SAMPLE_INTERVAL_SCLK_CYCLES;
    interval.value = c.config.interval;
    rocprofiler_spm_parameters_t*   params[] = {&interval};
    rocprofiler_counter_config_id_t config{};
    check(rocprofiler_spm_create_counter_config(
              a.id, selected.data(), selected.size(), params, 1, &config),
          "SPM configuration");
    a.spm_config = config;
    check(rocprofiler_create_context(&a.spm_context), "SPM context");
    check(rocprofiler_create_buffer(a.spm_context,
                                    8 << 20,
                                    6 << 20,
                                    ROCPROFILER_BUFFER_POLICY_LOSSLESS,
                                    on_spm,
                                    &a,
                                    &a.spm_buffer),
          "SPM buffer");
    a.spm_name = "spm_agent" + std::to_string(a.id.handle) + ".bin";
    check(rocprofiler_configure_spm_device_counting_service(
              a.spm_context,
              a.spm_buffer,
              a.id,
              [](rocprofiler_context_id_t ctx,
                 rocprofiler_agent_id_t,
                 rocprofiler_device_counting_agent_cb_t set_config,
                 void*                                  p) {
                  auto& agent = *static_cast<Agent*>(p);
                  agent.capture.record(
                      [&] { check(set_config(ctx, *agent.spm_config), "set SPM configuration"); });
              },
              &a),
          "SPM service");
}

rocprofiler_status_t
configure_agents(rocprofiler_agent_version_t, const void** agents, size_t n, void* userdata)
{
    auto& c = *static_cast<Capture*>(userdata);
    c.record([&] {
        for(size_t i = 0; i < n; ++i)
        {
            const auto& info = *static_cast<const rocprofiler_agent_v0_t*>(agents[i]);
            if(info.type != ROCPROFILER_AGENT_TYPE_GPU) continue;
            // The SDK implements multi-buffer SQTT on MI3xx and gfx12. Other agents can
            // be present in the same process (e.g. a gfx1036 integrated GPU).
            const auto family = info.gfx_target_version / 100;
            if(family != 904 && family != 905 && info.gfx_target_version / 10000 != 12) continue;
            const auto     engines = std::min(info.num_shader_banks, 64u);
            const uint64_t all     = engines == 64 ? UINT64_MAX : (uint64_t{1} << engines) - 1;
            const auto     mask    = c.config.mask ? c.config.mask & all : all;
            if(!mask) continue;
            const size_t traced = std::bitset<64>(mask).count();
            if(c.config.buffer > SIZE_MAX / traced)
                throw std::invalid_argument("combined GPU buffer size overflows");
            auto& a = *c.agents.emplace_back(std::make_unique<Agent>(c));
            a.id    = info.id;
            a.streams.resize(engines);
            for(unsigned se = 0; se < engines; ++se)
                if(mask & (uint64_t{1} << se))
                {
                    const auto file =
                        "agent" + std::to_string(a.id.handle) + "_se" + std::to_string(se) + ".att";
                    a.streams[se] = std::make_unique<TraceStream>(c.dir / file);
                }
            c.stream_count += traced;
            rocprofiler_thread_trace_parameter_t params[] = {
                {ROCPROFILER_THREAD_TRACE_PARAMETER_SHADER_ENGINE_MASK, {mask}},
                {ROCPROFILER_THREAD_TRACE_PARAMETER_BUFFER_SIZE, {c.config.buffer * traced}},
                {ROCPROFILER_THREAD_TRACE_PARAMETER_NUM_BUFFERS,
                 {c.config.buffers.value_or(std::min<size_t>(64, 4 + traced))}},
                {ROCPROFILER_THREAD_TRACE_PARAMETER_NO_DETAIL, {1}}};
            check(rocprofiler_create_context(&a.context), "thread trace context");
            rocprofiler_user_data_t data{};
            data.ptr = &a;
            check(rocprofiler_configure_device_thread_trace_service(
                      a.context, a.id, params, std::size(params), on_shader, data),
                  "thread trace configuration");
            if(!c.config.counters.empty()) configure_spm(a);
            c.agent_info.push_back({{"id", a.id.handle},
                                    {"name", info.name},
                                    {"shader_engines", engines},
                                    {"shader_engine_mask", mask}});
        }
    });
    return c.failed ? ROCPROFILER_STATUS_ERROR : ROCPROFILER_STATUS_SUCCESS;
}

Capture* session = nullptr;

int
init(rocprofiler_client_finalize_t, void*)
{
    try
    {
        session = new Capture;
    } catch(const std::exception& e)
    {
        std::fprintf(stderr, "marker-trace: %s\n", e.what());
        return -1;
    }
    auto&                                 c = *session;
    std::vector<rocprofiler_context_id_t> started;
    c.record([&] {
        c.open();
        if(!c.config.counters.empty() && setenv("ROCPROFILER_SPM_BETA_ENABLED", "1", 0) != 0)
            throw std::system_error(errno, std::generic_category(), "enable SPM");
        check(rocprofiler_create_context(&c.host), "host context");
        check(rocprofiler_configure_callback_tracing_service(
                  c.host, ROCPROFILER_CALLBACK_TRACING_CODE_OBJECT, nullptr, 0, on_object, &c),
              "code object service");
        check(rocprofiler_create_buffer(c.host,
                                        4 << 20,
                                        3 << 20,
                                        ROCPROFILER_BUFFER_POLICY_LOSSLESS,
                                        on_host,
                                        &c,
                                        &c.host_buffer),
              "host buffer");
        c.has_host_buffer = true;
        for(auto kind : {ROCPROFILER_BUFFER_TRACING_KERNEL_DISPATCH,
                         ROCPROFILER_BUFFER_TRACING_HIP_RUNTIME_API})
            check(rocprofiler_configure_buffer_tracing_service(
                      c.host, kind, nullptr, 0, c.host_buffer),
                  "host tracing service");
        check(rocprofiler_iterate_buffer_tracing_kind_operations(
                  ROCPROFILER_BUFFER_TRACING_HIP_RUNTIME_API,
                  [](rocprofiler_buffer_tracing_kind_t kind,
                     rocprofiler_tracing_operation_t   op,
                     void*                             p) {
                      auto& capture = *static_cast<Capture*>(p);
                      capture.record([&] {
                          const char* name = nullptr;
                          check(rocprofiler_query_buffer_tracing_kind_operation_name(
                                    kind, op, &name, nullptr),
                                "HIP operation name");
                          capture.operations << kind << '\t' << op << '\t' << name << '\n';
                      });
                      return int(capture.failed.load());
                  },
                  &c),
              "HIP operations");
        check(rocprofiler_query_available_agents(ROCPROFILER_AGENT_INFO_VERSION_0,
                                                 configure_agents,
                                                 sizeof(rocprofiler_agent_v0_t),
                                                 &c),
              "agent enumeration");
        if(!c.stream_count) throw std::runtime_error("no GPU shader engines selected");
        started.reserve(1 + 2 * c.agents.size());
        check(rocprofiler_start_context(c.host), "start host tracing");
        started.push_back(c.host);
        for(auto& a : c.agents)
        {
            check(rocprofiler_start_context(a->context), "start thread trace");
            started.push_back(a->context);
            if(a->spm_config)
            {
                auto status = rocprofiler_start_context(a->spm_context);
                if(status != ROCPROFILER_STATUS_ERROR_HSA_NOT_LOADED) check(status, "start SPM");
                started.push_back(a->spm_context);
            }
        }
    });
    if(c.failed)
    {
        for(auto it = started.rbegin(); it != started.rend(); ++it)
            rocprofiler_stop_context(*it);
        return -1;
    }
    return 0;
}

void
fini(void*)
{
    // The SDK stops the client's contexts before finalize. Flush every existing buffer, even
    // after an earlier error, before releasing the callback data.
    std::unique_ptr<Capture> c(session);
    session = nullptr;
    if(!c) return;
    auto cleanup = [&](rocprofiler_status_t status, const char* what) {
        if(status != ROCPROFILER_STATUS_SUCCESS) c->record([&] { check(status, what); });
    };
    if(c->has_host_buffer) cleanup(rocprofiler_flush_buffer(c->host_buffer), "flush host buffer");
    for(auto& a : c->agents)
    {
        if(!a->spm_name.empty())
            cleanup(rocprofiler_flush_buffer(a->spm_buffer), "flush SPM buffer");
        if(a->spm_config)
            cleanup(rocprofiler_spm_destroy_counter_config(*a->spm_config),
                    "destroy SPM configuration");
    }
    c->record([&] { c->finish(); });
}
}  // namespace
}  // namespace marker_trace

extern "C" ROCPROFILER_EXPORT rocprofiler_tool_configure_result_t*
rocprofiler_configure(uint32_t, const char*, uint32_t priority, rocprofiler_client_id_t* id)
{
    if(priority) return nullptr;
    id->name = "marker-trace";
    static rocprofiler_tool_configure_result_t result{
        sizeof(result), marker_trace::init, marker_trace::fini, nullptr};
    return &result;
}
