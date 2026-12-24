// SPDX-License-Identifier: MIT
#include "capture.hpp"
#include "trace_stream.hpp"

#include <rocprofiler-sdk/experimental/thread-trace/agent.h>
#include <rocprofiler-sdk/rocprofiler.h>

#include <sys/stat.h>
#include <atomic>
#include <bitset>
#include <cctype>
#include <sstream>
#include <utility>

namespace rocprofiler::tool::att_markers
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

struct Capture;
struct Agent
{
    explicit Agent(Capture& session)
    : capture(session)
    {}
    Capture&                                  capture;
    rocprofiler_agent_id_t                    id{};
    rocprofiler_context_id_t                  context{};
    std::vector<std::unique_ptr<TraceStream>> streams;
};

struct Capture
{
    explicit Capture(const CaptureOptions& settings)
    : options(settings)
    , dir(fs::absolute(settings.directory))
    {
        if(!options.buffer_bytes) throw std::invalid_argument("ATT buffer size must be positive");
        if(::mkdir(dir.c_str(), 0700) != 0)
            throw std::system_error(errno, std::generic_category(), dir.string());
    }
    CaptureOptions                      options;
    fs::path                            dir;
    std::vector<std::unique_ptr<Agent>> agents;
    size_t                              stream_count = 0;
    std::mutex                          objects_mutex;
    std::map<uint64_t, json>            objects;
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
            if(!failed.exchange(true))
                std::fprintf(stderr, "rocprofv3 --att-markers: %s\n", e.what());
        }
    }

    uint64_t finish()
    {
        uint64_t bytes   = 0;
        json     streams = json::array(), code_objects = json::array();
        for(auto& agent : agents)
        {
            for(size_t se = 0; se < agent->streams.size(); ++se)
                if(agent->streams[se])
                {
                    auto stream = agent->streams[se]->finish(agent->id.handle, se);
                    if(!stream.is_null())
                    {
                        bytes += stream.at("bytes").get<uint64_t>();
                        streams.push_back(std::move(stream));
                    }
                }
        }
        for(auto& [id, object] : objects)
            code_objects.push_back(std::move(object));
        json manifest = {{"version", 1},
                         {"pid", getpid()},
                         {"code_objects", std::move(code_objects)},
                         {"streams", std::move(streams)}};
        auto out      = output(dir / "manifest.json.tmp");
        out << manifest << '\n';
        out.close();
        fs::rename(dir / "manifest.json.tmp", dir / "manifest.json");
        return bytes;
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
        const auto        hash = uri.find_first_of("#?");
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
on_shader(rocprofiler_thread_trace_shader_data_t d, rocprofiler_user_data_t userdata)
{
    auto& a = *static_cast<Agent*>(userdata.ptr);
    a.capture.record([&] {
        auto& stream = a.streams.at(d.shader_engine_id);
        if(!stream || d.agent.handle != a.id.handle)
            throw std::runtime_error("unexpected trace stream");
        // Bound the total memory retained by out-of-order SDK callbacks across all streams.
        constexpr size_t pending_bytes = size_t{512} << 20;
        stream->receive(d, pending_bytes / a.capture.stream_count);
    });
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
            if(!c.options.gpu_indices.empty() &&
               !c.options.gpu_indices.count(info.logical_node_type_id))
                continue;
            // The SDK implements multi-buffer SQTT on MI3xx and gfx12. Other agents can
            // be present in the same process (e.g. a gfx1036 integrated GPU).
            const auto family = info.gfx_target_version / 100;
            if(family != 904 && family != 905 && info.gfx_target_version / 10000 != 12) continue;
            const auto     engines = std::min(info.num_shader_banks, 64u);
            const uint64_t all     = engines == 64 ? UINT64_MAX : (uint64_t{1} << engines) - 1;
            const auto     mask =
                c.options.shader_engine_mask ? c.options.shader_engine_mask & all : all;
            if(!mask) continue;
            const size_t traced = std::bitset<64>(mask).count();
            auto&        a      = *c.agents.emplace_back(std::make_unique<Agent>(c));
            a.id                = info.id;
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
                {ROCPROFILER_THREAD_TRACE_PARAMETER_BUFFER_SIZE, {c.options.buffer_bytes}},
                {ROCPROFILER_THREAD_TRACE_PARAMETER_NUM_BUFFERS,
                 {std::min<size_t>(64, 4 + traced)}},
                {ROCPROFILER_THREAD_TRACE_PARAMETER_NO_DETAIL, {1}}};
            check(rocprofiler_create_context(&a.context), "thread trace context");
            rocprofiler_user_data_t data{};
            data.ptr = &a;
            check(rocprofiler_configure_device_thread_trace_service(
                      a.context, a.id, params, std::size(params), on_shader, data),
                  "thread trace configuration");
        }
    });
    return c.failed ? ROCPROFILER_STATUS_ERROR : ROCPROFILER_STATUS_SUCCESS;
}

// The SDK owns the callback lifetime through client finalization.
Capture* session = nullptr;
}  // namespace

bool
start(const CaptureOptions& options)
{
    std::vector<rocprofiler_context_id_t> started;
    try
    {
        session = new Capture(options);
        auto& c = *session;
        check(rocprofiler_query_available_agents(ROCPROFILER_AGENT_INFO_VERSION_0,
                                                 configure_agents,
                                                 sizeof(rocprofiler_agent_v0_t),
                                                 &c),
              "agent enumeration");
        if(!c.stream_count) throw std::runtime_error("no GPU shader engines selected");
        started.reserve(c.agents.size());
        for(auto& a : c.agents)
        {
            check(rocprofiler_start_context(a->context), "start thread trace");
            started.push_back(a->context);
        }
        return true;
    } catch(const std::exception& e)
    {
        std::fprintf(stderr, "rocprofv3 --att-markers: %s\n", e.what());
        for(auto it = started.rbegin(); it != started.rend(); ++it)
            rocprofiler_stop_context(*it);
        return false;
    }
}

void
code_object_load(const rocprofiler_callback_tracing_code_object_load_data_t& d)
{
    auto& c = *session;
    c.record([&] {
        if(std::none_of(c.agents.begin(), c.agents.end(), [&](const auto& agent) {
               return agent->id.handle == d.agent_id.handle;
           }))
            return;
        const auto name = "agent" + std::to_string(d.agent_id.handle) + "_code_object_id_" +
                          std::to_string(d.code_object_id) + ".out";
        save_elf(c.dir / name, d);
        std::lock_guard lock(c.objects_mutex);
        c.objects[d.code_object_id] = {{"id", d.code_object_id},
                                       {"agent", d.agent_id.handle},
                                       {"load_base", d.load_base},
                                       {"load_size", d.load_size},
                                       {"file", name}};
    });
}

std::optional<uint64_t>
finish()
{
    // The SDK stops the client's contexts and drains shader callbacks before finalization.
    std::unique_ptr<Capture> c(std::exchange(session, nullptr));
    if(!c) return std::nullopt;
    std::optional<uint64_t> bytes;
    c->record([&] { bytes = c->finish(); });
    return bytes;
}
}  // namespace rocprofiler::tool::att_markers
