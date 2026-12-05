#include "ph_ctx.hpp"
#include "catalog_aggregate_store.hpp"
#include "debug.hpp"
#include "event_query.hpp"
#include "file_probe_failure.hpp"
#include "ph_future.hpp"
#include "populate_reader_catalog.hpp"
#include "profiler-hub/cpp/reader.hpp"
#include "read_progress.hpp"
#include "reader_catalog.hpp"
#include "sql_cancel.hpp"
#include "trace_trim.hpp"
#include "track_file_store.hpp"
#include "track_read_options.hpp"

#include <algorithm>
#include <limits>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>

namespace
{

ph_track_category_t
to_c_track_category(profiler_hub::reader_types::track_kind_t kind)
{
    using profiler_hub::reader_types::track_kind_t;
    switch(kind)
    {
        case track_kind_t::thread: return PH_TRACK_CATEGORY_THREAD;
        case track_kind_t::thread_sample: return PH_TRACK_CATEGORY_THREAD_SAMPLE;
        case track_kind_t::pmc_agent: return PH_TRACK_CATEGORY_PMC_AGENT;
        case track_kind_t::pmc_kernel: return PH_TRACK_CATEGORY_PMC_KERNEL;
        case track_kind_t::pmc_memory: return PH_TRACK_CATEGORY_PMC_MEMORY;
        case track_kind_t::kernel_dispatch_agent_queue:
            return PH_TRACK_CATEGORY_KERNEL_DISPATCH_AGENT_QUEUE;
        case track_kind_t::memory_allocate_agent_queue:
            return PH_TRACK_CATEGORY_MEMORY_ALLOCATE_AGENT_QUEUE;
        case track_kind_t::memory_copy_agent_queue:
            return PH_TRACK_CATEGORY_MEMORY_COPY_AGENT_QUEUE;
        case track_kind_t::hip_event_agent_queue:
            return PH_TRACK_CATEGORY_HIP_EVENT_AGENT_QUEUE;
        case track_kind_t::stream: return PH_TRACK_CATEGORY_STREAM;
    }
    return PH_TRACK_CATEGORY_THREAD;
}

ph_optional_uint64_t
optional_uint64(const std::optional<size_t>& value)
{
    if(!value.has_value())
    {
        return ph_optional_uint64_t{ .value = 0, .is_valid = 0 };
    }
    return ph_optional_uint64_t{ .value    = static_cast<uint64_t>(value.value()),
                                 .is_valid = 1 };
}

std::optional<profiler_hub::reader_types::event_type_t>
to_reader_event_type(ph_event_type_t type)
{
    using profiler_hub::reader_types::event_type_t;
    switch(type)
    {
        case PH_EVENT_TYPE_REGION: return event_type_t::region;
        case PH_EVENT_TYPE_KERNEL_DISPATCH: return event_type_t::kernel_dispatch;
        case PH_EVENT_TYPE_MEMORY_COPY: return event_type_t::memory_copy;
        case PH_EVENT_TYPE_MEMORY_ALLOCATE: return event_type_t::memory_allocate;
        case PH_EVENT_TYPE_HIP_EVENT: return event_type_t::hip_event;
        case PH_EVENT_TYPE_REGION_SAMPLE:
        case PH_EVENT_TYPE_PMC_COUNTER:
        case PH_EVENT_TYPE_PMC_SAMPLE:
        case PH_EVENT_TYPE_MEMORY_ACTIVITY: break;
    }
    return std::nullopt;
}

ph_event_type_t
to_c_event_type(profiler_hub::reader_types::event_type_t type)
{
    using profiler_hub::reader_types::event_type_t;
    switch(type)
    {
        case event_type_t::region: return PH_EVENT_TYPE_REGION;
        case event_type_t::kernel_dispatch: return PH_EVENT_TYPE_KERNEL_DISPATCH;
        case event_type_t::memory_copy: return PH_EVENT_TYPE_MEMORY_COPY;
        case event_type_t::memory_allocate: return PH_EVENT_TYPE_MEMORY_ALLOCATE;
        case event_type_t::hip_event: return PH_EVENT_TYPE_HIP_EVENT;
        case event_type_t::sample:
        case event_type_t::pmc_event: break;
    }
    throw std::invalid_argument{ "event type is not a duration event" };
}

// A device row is on its queue track and on its stream track. Lower wins, in
// the order resolve_track picks a track, so a group member sits where the
// correlated-events read places it.
uint32_t
placement_rank(profiler_hub::reader_types::track_kind_t kind)
{
    using profiler_hub::reader_types::track_kind_t;
    switch(kind)
    {
        case track_kind_t::kernel_dispatch_agent_queue:
        case track_kind_t::memory_allocate_agent_queue:
        case track_kind_t::memory_copy_agent_queue:
        case track_kind_t::hip_event_agent_queue: return 0;
        case track_kind_t::stream: return 1;
        case track_kind_t::thread_sample: return 2;
        case track_kind_t::thread:
        case track_kind_t::pmc_agent:
        case track_kind_t::pmc_kernel:
        case track_kind_t::pmc_memory: break;
    }
    return 3;
}

bool
track_holds_event(const profiler_hub::reader_types::track_info_ptr_t& track,
                  profiler_hub::reader_types::event_type_t            type)
{
    using profiler_hub::reader_types::event_type_t;
    using profiler_hub::reader_types::track_kind_t;
    if(!track) return false;
    switch(track->category)
    {
        case track_kind_t::kernel_dispatch_agent_queue:
            return type == event_type_t::kernel_dispatch;
        case track_kind_t::memory_allocate_agent_queue:
            return type == event_type_t::memory_allocate;
        case track_kind_t::memory_copy_agent_queue:
            return type == event_type_t::memory_copy;
        case track_kind_t::hip_event_agent_queue: return type == event_type_t::hip_event;
        case track_kind_t::stream: return type != event_type_t::region;
        case track_kind_t::thread:
        case track_kind_t::thread_sample: return true;
        case track_kind_t::pmc_agent:
        case track_kind_t::pmc_kernel:
        case track_kind_t::pmc_memory: return false;
    }
    return false;
}

const char*
text_or_empty(const std::string& text)
{
    return text.c_str();
}

ph_optional_uint64_t
optional_size(const std::optional<size_t>& value)
{
    if(!value.has_value())
    {
        return ph_optional_uint64_t{ .value = 0, .is_valid = 0 };
    }
    return ph_optional_uint64_t{ .value    = static_cast<uint64_t>(value.value()),
                                 .is_valid = 1 };
}

ph_event_data_t
to_c_event_data(const profiler_hub::reader_types::event_data_ptr_t& event)
{
    ph_event_data_t view{};
    if(!event) return view;
    view.is_valid        = 1;
    view.stack_id        = event->stack_id;
    view.parent_stack_id = event->parent_stack_id;
    view.correlation_id  = event->correlation_id;
    view.event_category  = text_or_empty(event->event_category);
    view.extdata         = text_or_empty(event->extdata);
    return view;
}

ph_detail_node_t
to_c_detail_node(const profiler_hub::reader_types::node_info_ptr_t& node)
{
    ph_detail_node_t view{};
    if(!node) return view;
    view.is_valid      = 1;
    view.node_id       = node->node_id;
    view.hash          = node->hash;
    view.machine_id    = text_or_empty(node->machine_id);
    view.system_name   = text_or_empty(node->system_name);
    view.hostname      = text_or_empty(node->hostname);
    view.release       = text_or_empty(node->release);
    view.version       = text_or_empty(node->version);
    view.hardware_name = text_or_empty(node->hardware_name);
    view.domain_name   = text_or_empty(node->domain_name);
    return view;
}

ph_detail_process_t
to_c_detail_process(const profiler_hub::reader_types::process_info_ptr_t& process)
{
    ph_detail_process_t view{};
    if(!process) return view;
    view.is_valid    = 1;
    view.id          = process->id;
    view.pid         = process->pid;
    view.ppid        = optional_size(process->ppid);
    view.init        = optional_size(process->init);
    view.fini        = optional_size(process->fini);
    view.start       = optional_size(process->start);
    view.end         = optional_size(process->end);
    view.command     = text_or_empty(process->command);
    view.environment = text_or_empty(process->environment);
    view.extdata     = text_or_empty(process->extdata);
    return view;
}

ph_detail_thread_t
to_c_detail_thread(const profiler_hub::reader_types::thread_info_ptr_t& thread)
{
    ph_detail_thread_t view{};
    if(!thread) return view;
    view.is_valid          = 1;
    view.id                = thread->id;
    view.thread_id         = thread->thread_id;
    view.parent_process_id = optional_size(thread->parent_process_id);
    view.start             = optional_size(thread->start);
    view.end               = optional_size(thread->end);
    view.name              = text_or_empty(thread->name);
    view.extdata           = text_or_empty(thread->extdata);
    return view;
}

ph_detail_agent_t
to_c_detail_agent(const profiler_hub::reader_types::agent_info_ptr_t& agent)
{
    ph_detail_agent_t view{};
    if(!agent) return view;
    view.is_valid       = 1;
    view.id             = agent->id;
    view.type_index     = agent->type_index;
    view.absolute_index = optional_size(agent->absolute_index);
    view.logical_index  = optional_size(agent->logical_index);
    view.uuid           = optional_size(agent->uuid);
    view.agent_type     = text_or_empty(agent->agent_type);
    view.name           = text_or_empty(agent->name);
    view.model_name     = text_or_empty(agent->model_name);
    view.vendor_name    = text_or_empty(agent->vendor_name);
    view.product_name   = text_or_empty(agent->product_name);
    view.user_name      = text_or_empty(agent->user_name);
    view.extdata        = text_or_empty(agent->extdata);
    return view;
}

ph_detail_stream_t
to_c_detail_stream(const profiler_hub::reader_types::stream_info_ptr_t& stream)
{
    ph_detail_stream_t view{};
    if(!stream) return view;
    view.is_valid  = 1;
    view.stream_id = stream->stream_id;
    view.nid       = stream->nid;
    view.pid       = stream->pid;
    view.name      = text_or_empty(stream->name);
    view.extdata   = text_or_empty(stream->extdata);
    return view;
}

ph_detail_queue_t
to_c_detail_queue(const profiler_hub::reader_types::queue_info_ptr_t& queue)
{
    ph_detail_queue_t view{};
    if(!queue) return view;
    view.is_valid = 1;
    view.queue_id = queue->queue_id;
    view.nid      = queue->nid;
    view.pid      = queue->pid;
    view.name     = text_or_empty(queue->name);
    view.extdata  = text_or_empty(queue->extdata);
    return view;
}

ph_detail_code_object_t
to_c_detail_code_object(const profiler_hub::reader_types::code_object_info_ptr_t& object)
{
    ph_detail_code_object_t view{};
    if(!object) return view;
    view.is_valid     = 1;
    view.id           = object->id;
    view.load_base    = optional_size(object->load_base);
    view.load_size    = optional_size(object->load_size);
    view.load_delta   = optional_size(object->load_delta);
    view.uri          = text_or_empty(object->uri);
    view.storage_type = text_or_empty(object->storage_type);
    view.extdata      = text_or_empty(object->extdata);
    return view;
}

ph_detail_kernel_symbol_t
to_c_detail_kernel_symbol(
    const profiler_hub::reader_types::kernel_symbol_info_ptr_t& symbol)
{
    ph_detail_kernel_symbol_t view{};
    if(!symbol) return view;
    view.is_valid                  = 1;
    view.id                        = symbol->id;
    view.kernel_object             = optional_size(symbol->kernel_object);
    view.kernarg_segment_size      = optional_size(symbol->kernarg_segment_size);
    view.kernarg_segment_alignment = optional_size(symbol->kernarg_segment_alignment);
    view.group_segment_size        = optional_size(symbol->group_segment_size);
    view.private_segment_size      = optional_size(symbol->private_segment_size);
    view.sgpr_count                = optional_size(symbol->sgpr_count);
    view.arch_vgpr_count           = optional_size(symbol->arch_vgpr_count);
    view.accum_vgpr_count          = optional_size(symbol->accum_vgpr_count);
    view.name                      = text_or_empty(symbol->name);
    view.display_name              = text_or_empty(symbol->display_name);
    view.extdata                   = text_or_empty(symbol->extdata);
    return view;
}

ph_address_range_t
to_c_address_range(
    const std::optional<profiler_hub::reader_types::address_range_info_t>& range)
{
    ph_address_range_t view{};
    if(!range.has_value()) return view;
    view.is_valid     = 1;
    view.address_base = static_cast<uint64_t>(range->address_base);
    view.address_low  = static_cast<uint64_t>(range->address_low);
    view.address_high = static_cast<uint64_t>(range->address_high);
    view.extdata      = text_or_empty(range->extdata);
    return view;
}

ph_program_counter_t
to_c_program_counter(
    const std::optional<profiler_hub::reader_types::program_counter_info_t>& counter)
{
    ph_program_counter_t view{};
    if(!counter.has_value()) return view;
    view.is_valid    = 1;
    view.event_id    = static_cast<uint64_t>(counter->event_id);
    view.function    = text_or_empty(counter->function);
    view.filename    = text_or_empty(counter->filename);
    view.line_number = optional_size(counter->line_number);
    view.extdata     = text_or_empty(counter->extdata);
    return view;
}

ph_stack_frame_t
to_c_stack_frame(const profiler_hub::reader_types::stack_frame_t& frame)
{
    return ph_stack_frame_t{
        .program_counter = to_c_program_counter(frame.program_counter),
        .address_range   = to_c_address_range(frame.address_range),
        .extdata         = text_or_empty(frame.extdata),
    };
}

profiler_hub::reader_types::timeline_event_t
detail_source(uint64_t event_id, profiler_hub::reader_types::event_type_t type)
{
    profiler_hub::reader_types::timeline_event_t source;
    source.unique_identifier = { .id = static_cast<size_t>(event_id), .type = type };
    return source;
}

std::uint32_t
to_list_size(std::size_t size)
{
    if(size > std::numeric_limits<std::uint32_t>::max())
    {
        throw std::length_error{ "result has more elements than the C API can report" };
    }
    return static_cast<std::uint32_t>(size);
}

}  // namespace

size_t
ph_ctx::default_thread_pool_size()
{
    return std::max<size_t>(1, std::thread::hardware_concurrency() / 2);
}

size_t
ph_ctx::default_connection_count()
{
    return 8;
}

std::vector<ph_ctx::accepted_source_t>
ph_ctx::accept_traces(const std::vector<std::string>& trace_paths)
{
    if(trace_paths.empty())
    {
        profiler_hub::reader_types::file_probe_result_t failure;
        failure.status  = PH_RESULT_INVALID_ARGUMENT;
        failure.message = "no trace files were given";
        throw profiler_hub::file_probe_failure{ failure };
    }

    std::vector<accepted_source_t> accepted;
    for(const std::string& path : trace_paths)
    {
        const auto probe = profiler_hub::probe_file(path);
        if(probe.status != PH_RESULT_SUCCESS)
        {
            throw profiler_hub::file_probe_failure{ probe };
        }
        const std::vector<std::string> uuids =
            probe.uuids.empty() ? std::vector<std::string>{ probe.uuid } : probe.uuids;
        for(const std::string& uuid : uuids)
        {
            accepted.push_back(accepted_source_t{
                path,
                uuid,
                ph_schema_version_t{ .major = probe.schema_version.major,
                                     .minor = probe.schema_version.minor,
                                     .patch = probe.schema_version.patch },
                probe.trace_schema,
            });
        }
    }
    return accepted;
}

void
ph_ctx::open_sources()
{
    if(!m_sources.empty()) return;

    m_sources.reserve(m_accepted.size());
    for(const accepted_source_t& accepted : m_accepted)
    {
        auto source     = std::make_unique<trace_source_t>();
        source->path    = accepted.path;
        source->uuid    = accepted.uuid;
        source->catalog = std::make_shared<profiler_hub::reader_catalog_t>();
        source->pool    = std::make_unique<profiler_hub::common::connection_pool>(
            source->path,
            default_connection_count(),
            source->catalog,
            source->uuid,
            profiler_hub::reader_types::trace_format_t{
                accepted.schema,
                profiler_hub::version_t{ accepted.version.major,
                                         accepted.version.minor,
                                         accepted.version.patch } });
        source->connections =
            std::make_unique<profiler_hub::pooled_connection_source>(*source->pool);
        source->reader = std::make_unique<profiler_hub::cached_track_reader>(
            *source->connections, m_thread_pool, m_read_options);
        m_sources.push_back(std::move(source));
    }
}

ph_ctx::trace_source_t&
ph_ctx::source_at(uint32_t index)
{
    return *m_sources.at(index);
}

const ph_ctx::trace_source_t&
ph_ctx::source_at(uint32_t index) const
{
    return *m_sources.at(index);
}

const ph_ctx::placed_track_t*
ph_ctx::place_of(uint32_t track_id) const
{
    const auto found = m_track_by_id.find(track_id);
    if(found == m_track_by_id.end()) return nullptr;
    return &found->second;
}

ph_ctx::trace_source_t*
ph_ctx::source_for_event(uint32_t track_id, uint64_t event_id, ph_event_type_t event_type)
{
    const auto type = to_reader_event_type(event_type);
    if(!type.has_value() || m_sources.empty()) return nullptr;
    if(m_sources.size() == 1) return &source_at(0);

    profiler_hub::reader_types::timeline_event_t query;
    query.unique_identifier = { .id   = static_cast<size_t>(event_id),
                                .type = type.value() };
    const auto contains     = [&query](trace_source_t& held) {
        const auto track = held.pool->with_connection(
            [&query](profiler_hub::common::connection& connection) {
                return connection.reader().track_of(query);
            });
        return static_cast<bool>(track);
    };

    if(const placed_track_t* place = place_of(track_id))
    {
        trace_source_t& held = source_at(place->source_index);
        if(contains(held)) return &held;
    }
    for(uint32_t index = 0; index < m_sources.size(); ++index)
    {
        trace_source_t& held = source_at(index);
        if(contains(held)) return &held;
    }
    return nullptr;
}

ph_optional_uint64_t
ph_ctx::global_track_id(const trace_source_t&                               source,
                        const profiler_hub::reader_types::track_info_ptr_t& track) const
{
    if(!track) return ph_optional_uint64_t{ .value = 0, .is_valid = 0 };
    const auto found = source.global_of_local.find(static_cast<uint32_t>(track->id));
    if(found == source.global_of_local.end())
    {
        return ph_optional_uint64_t{ .value = 0, .is_valid = 0 };
    }
    return ph_optional_uint64_t{ .value = found->second, .is_valid = 1 };
}

uint32_t
ph_ctx::trace_source_count() const
{
    return static_cast<uint32_t>(m_sources.size());
}

const char*
ph_ctx::trace_source_path(uint32_t index) const
{
    return source_at(index).path.c_str();
}

const char*
ph_ctx::trace_source_guid(uint32_t index) const
{
    return source_at(index).uuid.c_str();
}

const std::shared_ptr<profiler_hub::reader_catalog_t>&
ph_ctx::catalog() const
{
    return catalog_at(0);
}

const std::shared_ptr<profiler_hub::reader_catalog_t>&
ph_ctx::catalog_at(uint32_t index) const
{
    return source_at(index).catalog;
}

ph_ctx::ph_ctx(std::string_view trace_path)
: ph_ctx{ std::vector<std::string>{ std::string{ trace_path } } }
{}

ph_ctx::ph_ctx(std::vector<std::string> trace_paths)
: ph_ctx{ std::move(trace_paths), std::string{} }
{}

ph_ctx::ph_ctx(std::vector<std::string> trace_paths, std::string cache_directory)
: ph_ctx{ accept_traces(trace_paths), std::move(cache_directory) }
{}

ph_ctx::ph_ctx(std::vector<accepted_source_t> accepted, std::string cache_directory)
: m_accepted{ std::move(accepted) }
, m_cache_directory{ std::move(cache_directory) }
, m_file_path{ m_accepted.empty() ? std::string{} : m_accepted.front().path }
, m_schema_version{ m_accepted.empty() ? ph_schema_version_t{}
                                       : m_accepted.front().version }
, m_trace_schema{ m_accepted.empty() ? profiler_hub::reader_types::trace_schema_t::unknown
                                     : m_accepted.front().schema }
{}

ph_ctx::~ph_ctx()
{
    if(!m_load_task) return;

    std::ignore = m_load_task->cancel();
    m_load_task->wait();

    // A load that never got a worker did not run, so nobody ended its future.
    set_load_state_if_loading(load_state_t::cancelled);
    m_load_future->finish(PH_FUTURE_CANCELLED, PH_RESULT_CANCELLED);
}

void
ph_ctx::load()
{
    try
    {
        std::ignore = read_trace([] { return false; }, {});
    } catch(...)
    {
        set_load_state(load_state_t::failed);
        throw;
    }
    set_load_state(load_state_t::ready);
}

void
ph_ctx::load_async(std::shared_ptr<ph_future> future)
{
    m_load_future = future;
    m_load_task   = m_thread_pool.submit([this, future](const std::stop_token& token) {
        const auto stop_requested = [&] {
            return token.stop_requested() || future->stop_token().stop_requested();
        };
        const auto progress = [&](double value, ph_progress_description_t description) {
            future->report_progress(value, description);
        };

        try
        {
            const profiler_hub::sql_cancel_scope cancel{ future.get() };
            if(read_trace(stop_requested, progress))
            {
                set_load_state(load_state_t::ready);
                future->finish(PH_FUTURE_FINISHED, PH_RESULT_SUCCESS);
            }
            else
            {
                set_load_state(load_state_t::cancelled);
                future->finish(PH_FUTURE_CANCELLED, PH_RESULT_CANCELLED);
            }
        } catch(const profiler_hub::operation_cancelled&)
        {
            set_load_state(load_state_t::cancelled);
            future->finish(PH_FUTURE_CANCELLED, PH_RESULT_CANCELLED);
        } catch(...)
        {
            set_load_state(load_state_t::failed);
            future->finish(PH_FUTURE_ERROR, PH_RESULT_CONTEXT_ALLOCATION_FAILED);
        }
    });
}

void
ph_ctx::run_async(std::shared_ptr<ph_future>   future,
                  std::function<ph_result_t()> operation)
{
    m_operations.add(future);
    try
    {
        std::ignore =
            m_thread_pool.submit([this, future, operation = std::move(operation)](
                                     const std::stop_token& token) {
                try
                {
                    try
                    {
                        if(token.stop_requested() ||
                           future->stop_token().stop_requested())
                        {
                            future->finish(PH_FUTURE_CANCELLED, PH_RESULT_CANCELLED);
                        }
                        else
                        {
                            const profiler_hub::sql_cancel_scope cancel{ future.get() };
                            const auto                           result = operation();
                            ph_future_status_t                   status = PH_FUTURE_ERROR;
                            if(result == PH_RESULT_SUCCESS)
                            {
                                status = PH_FUTURE_FINISHED;
                            }
                            else if(result == PH_RESULT_CANCELLED)
                            {
                                status = PH_FUTURE_CANCELLED;
                            }
                            future->finish(status, result);
                        }
                    } catch(const profiler_hub::operation_cancelled&)
                    {
                        future->finish(PH_FUTURE_CANCELLED, PH_RESULT_CANCELLED);
                    } catch(...)
                    {
                        future->finish(PH_FUTURE_ERROR, PH_RESULT_INTERNAL_ERROR);
                    }
                } catch(...)
                {
                    // The caller's on_finished callback may throw. The future is
                    // still removed from the pending set below.
                }
                m_operations.remove(future);
            });
    } catch(...)
    {
        m_operations.remove(future);
        throw;
    }
}

ph_result_t
ph_ctx::wait_until_ready()
{
    std::unique_lock lock{ m_state_mutex };
    m_state_cv.wait(lock, [this] { return m_state != load_state_t::loading; });

    switch(m_state)
    {
        case load_state_t::ready: return PH_RESULT_SUCCESS;
        case load_state_t::cancelled: return PH_RESULT_CANCELLED;
        case load_state_t::loading:
        case load_state_t::failed: break;
    }
    return PH_RESULT_INVALID_CONTEXT;
}

void
ph_ctx::set_load_state(load_state_t state)
{
    {
        const std::scoped_lock lock{ m_state_mutex };
        m_state = state;
    }
    m_state_cv.notify_all();
}

void
ph_ctx::set_load_state_if_loading(load_state_t state)
{
    {
        const std::scoped_lock lock{ m_state_mutex };
        if(m_state != load_state_t::loading) return;
        m_state = state;
    }
    m_state_cv.notify_all();
}

bool
ph_ctx::read_trace(const stop_requested_fn& stop_requested, const progress_fn& progress)
{
    if(stop_requested()) return false;

    // One rising percentage across all phases, so a message never shares its
    // percentage with the one before it.
    profiler_hub::read_progress_t report{ progress };

    report.step("Reading schema version");
    open_sources();

    report.step("Building reader catalog");
    std::vector<std::string> cache_paths;
    cache_paths.reserve(m_accepted.size());
    for(const accepted_source_t& accepted : m_accepted)
    {
        cache_paths.push_back(accepted.path);
    }
    for(uint32_t index = 0; index < m_sources.size(); ++index)
    {
        trace_source_t& source = *m_sources[index];
        const bool      rocpd_source =
            index < m_accepted.size() &&
            m_accepted[index].schema == profiler_hub::reader_types::trace_schema_t::rocpd;
        const bool legacy_rocpd = rocpd_source && m_accepted[index].version.major == 2;
        const bool modern_rocpd = rocpd_source && m_accepted[index].version.major >= 3;
        if(legacy_rocpd || modern_rocpd)
        {
            source.catalog->aggregate_cache_root   = m_cache_directory;
            source.catalog->aggregate_cache_paths  = cache_paths;
            source.catalog->aggregate_cache_source = index;
        }
        // With several traces open, say which one a message is about.
        const std::string trace_prefix =
            m_sources.size() > 1 ? "Trace " + std::to_string(index + 1) + " of " +
                                       std::to_string(m_sources.size()) + ": "
                                 : std::string{};
        // Index creation is the only catalog phase with a real fraction. It
        // spreads over a share of the range.
        report.set_window(0.20 / static_cast<double>(m_sources.size()));
        const auto catalog_report = [&](const std::string&           text,
                                        const std::optional<double>& fraction) {
            if(fraction.has_value())
            {
                report.within(*fraction, trace_prefix + text);
            }
            else
            {
                report.step(trace_prefix + text);
            }
        };
        populate_reader_catalog(
            m_thread_pool, *source.pool, *source.catalog, catalog_report);
        if(legacy_rocpd && !source.catalog->derived_aggregates_ready)
        {
            report.step(trace_prefix + "Saving aggregate cache");
            save_catalog_aggregates(*source.catalog);
        }
        if(modern_rocpd && !source.catalog->derived_aggregates_ready)
        {
            report.step(trace_prefix + "Saving derived tracks");
            save_derived_tracks(*source.catalog);
        }
        source.catalog->publish_memory_activity_pmc_infos();
        if(stop_requested()) return false;
    }

    report.step("Building track list");
    initialize_track_list();
    prepare_track_store(report);
    // A usable track cache already holds the groups; group_index() reads them.
    if(!m_track_store || !m_track_store->ready()) collect_event_group_keys(report);
    if(!load_all_tracks(stop_requested, report)) return false;
    attach_track_store();

    report.step("Reading node agents");
    initialize_node_agents();
    report.step("Reading processes");
    initialize_node_processes();
    report.step("Reading threads");
    initialize_node_threads();
    report.step("Reading streams");
    initialize_node_streams();
    report.step("Reading queues");
    initialize_node_queues();
    report.step("Reading PMC info");
    initialize_node_pmc_infos();
    report.step("Reading stream hardware links");
    initialize_stream_hardware_links();
    report.finish("Reading node info");
    initialize_node_info();
    return true;
}

ph_schema_version_t
ph_ctx::get_schema_version()
{
    return m_schema_version;
}

ph_result_t
ph_ctx::trim_trace(uint64_t    start_ts,
                   uint64_t    end_ts,
                   const char* output_path,
                   ph_future*  future)
{
    if(output_path == nullptr || output_path[0] == '\0')
        return PH_RESULT_INVALID_ARGUMENT;
    if(const ph_result_t ready = wait_until_ready(); ready != PH_RESULT_SUCCESS)
        return ready;
    if(m_sources.empty()) return PH_RESULT_INVALID_FILE;

    // SaveTrimmedData adds source 0's origin when that origin is greater than
    // zero. Subtract it back, then put the same displayed range on each source.
    constexpr uint64_t k_unset   = std::numeric_limits<uint64_t>::max();
    const auto         origin_of = [this](uint32_t source_index) {
        uint64_t origin = k_unset;
        for(const ph_track_t& track : m_c_tracks)
        {
            if(track.source_index == source_index)
                origin = std::min(origin, track.start_ts);
        }
        return origin;
    };
    const uint64_t base      = origin_of(0);
    uint64_t       rel_start = start_ts;
    uint64_t       rel_end   = end_ts;
    if(base != k_unset && base > 0)
    {
        rel_start = start_ts > base ? start_ts - base : 0;
        rel_end   = end_ts > base ? end_ts - base : 0;
    }
    const auto place = [](uint64_t origin, uint64_t relative) {
        return origin > k_unset - relative ? k_unset : origin + relative;
    };

    std::vector<profiler_hub::trim_source_t> inputs;
    inputs.reserve(m_sources.size());
    for(uint32_t index = 0; index < m_sources.size(); ++index)
    {
        const trace_source_t& source = source_at(index);
        const uint64_t        origin = origin_of(index);
        const uint64_t        window_start =
            origin == k_unset ? start_ts : place(origin, rel_start);
        const uint64_t window_end = origin == k_unset ? end_ts : place(origin, rel_end);
        inputs.push_back(profiler_hub::trim_source_t{
            source.path, source.uuid, window_start, window_end });
    }

    const profiler_hub::version_t version{ m_schema_version.major,
                                           m_schema_version.minor,
                                           m_schema_version.patch };
    return profiler_hub::trim_trace_files(
        inputs, output_path, m_trace_schema, version, future);
}

ph_track_list_t
ph_ctx::get_track_list()
{
    LOG_DEBUG("[Profiler-Hub] Get track list");
    return ph_track_list_t{ .list_size = static_cast<std::uint32_t>(m_c_tracks.size()),
                            .tracks    = m_c_tracks.data() };
}

ph_node_t
ph_ctx::get_node()
{
    return source_node(0);
}

ph_node_t
ph_ctx::source_node(uint32_t index) const
{
    return source_at(index).node;
}

ph_event_list_t
ph_ctx::get_track_events(uint32_t track_id, uint64_t start_ts, uint64_t end_ts)
{
    LOG_DEBUG("[Profiler-Hub] Get track events. Track id {}, time slice [{} - {}]",
              track_id,
              start_ts,
              end_ts);
    const placed_track_t* place = place_of(track_id);
    if(place == nullptr)
    {
        return ph_event_list_t{ .list_size = 0, .events = nullptr };
    }

    if(m_track_store && m_track_store->ready() && m_track_store->has_events(track_id))
    {
        return m_track_store->events(track_id, start_ts, end_ts);
    }

    ph_event_list_t loaded =
        source_at(place->source_index).reader->events(place->track, start_ts, end_ts);
    if(loaded.events != nullptr)
    {
        for(uint32_t index = 0; index < loaded.list_size; ++index)
        {
            loaded.events[index].track_id = track_id;
        }
    }
    return loaded;
}

void
ph_ctx::release_track_events(ph_event_list_t* events)
{
    if(events == nullptr) return;
    if(m_track_store) m_track_store->release_events(events->events);
    *events = ph_event_list_t{ .list_size = 0, .events = nullptr };
}

void
ph_ctx::release_track_samples(ph_sample_list_t* samples)
{
    if(samples == nullptr) return;
    if(m_track_store) m_track_store->release_samples(samples->samples);
    *samples = ph_sample_list_t{ .list_size = 0, .samples = nullptr };
}

const char*
ph_ctx::keep_event_name(std::string_view text)
{
    if(text.empty()) return "";
    const std::lock_guard<std::mutex> lock{ m_event_name_mutex };
    return m_event_names.emplace(text).first->c_str();
}

std::optional<ph_ctx::placed_event_t>
ph_ctx::place_event(trace_source_t&                                     held,
                    const profiler_hub::reader_types::timeline_event_t& event)
{
    const ph_event_type_t type = to_c_event_type(event.unique_identifier.type);
    const uint64_t        id   = event.unique_identifier.id;

    std::optional<uint32_t>                      depth;
    profiler_hub::reader_types::track_info_ptr_t placed_track;
    if(event.track)
    {
        depth = held.reader->nesting_depth_of(event.track, id, type);
        if(depth.has_value()) placed_track = event.track;
    }
    if(!depth.has_value())
    {
        for(const auto& track : held.catalog->tracks)
        {
            if(track == event.track ||
               !track_holds_event(track, event.unique_identifier.type))
            {
                continue;
            }
            depth = held.reader->nesting_depth_of(track, id, type);
            if(depth.has_value())
            {
                placed_track = track;
                break;
            }
        }
    }
    if(!depth.has_value() || !placed_track) return std::nullopt;

    const ph_optional_uint64_t global = global_track_id(held, placed_track);
    return placed_event_t{ .track_id      = global.is_valid != 0
                                                ? static_cast<uint32_t>(global.value)
                                                : 0,
                           .nesting_depth = depth.value() };
}

std::optional<ph_event_list_t>
ph_ctx::get_correlated_events(uint32_t        track_id,
                              uint64_t        event_id,
                              ph_event_type_t event_type)
{
    LOG_DEBUG("[Profiler-Hub] Get correlated events. Event id {}, type {}",
              event_id,
              static_cast<int>(event_type));

    trace_source_t* held_ptr = source_for_event(track_id, event_id, event_type);
    if(held_ptr == nullptr)
    {
        return ph_event_list_t{ .list_size = 0, .events = nullptr };
    }
    trace_source_t& held = *held_ptr;

    const auto type = to_reader_event_type(event_type);
    if(!type.has_value())
    {
        return ph_event_list_t{ .list_size = 0, .events = nullptr };
    }

    profiler_hub::reader_types::timeline_event_t source;
    source.unique_identifier = { .id   = static_cast<size_t>(event_id),
                                 .type = type.value() };

    const auto correlated = held.pool->with_connection(
        [&source](profiler_hub::common::connection& connection) {
            return connection.reader().get_correlated_events(source);
        });

    std::vector<ph_event_t> converted;
    converted.reserve(correlated.size());
    for(const auto& event : correlated)
    {
        const auto placed = place_event(held, event);
        if(!placed.has_value()) continue;
        converted.push_back(ph_event_t{
            .id            = event.unique_identifier.id,
            .start         = event.start_timestamp,
            .end           = event.end_timestamp,
            .name          = keep_event_name(event.display_name),
            .type          = to_c_event_type(event.unique_identifier.type),
            .nesting_depth = placed->nesting_depth,
            .track_id      = placed->track_id,
        });
    }

    if(converted.empty())
    {
        return ph_event_list_t{ .list_size = 0, .events = nullptr };
    }

    const std::lock_guard<std::mutex> lock{ m_correlated_events_mutex };
    m_correlated_events.push_back(std::move(converted));
    auto& stored = m_correlated_events.back();
    return ph_event_list_t{ .list_size = to_list_size(stored.size()),
                            .events    = stored.data() };
}

std::optional<uint32_t>
ph_ctx::source_index_of_event(uint32_t        track_id,
                              uint64_t        event_id,
                              ph_event_type_t event_type)
{
    const trace_source_t* held = source_for_event(track_id, event_id, event_type);
    if(held == nullptr) return std::nullopt;
    for(uint32_t index = 0; index < m_sources.size(); ++index)
    {
        if(&source_at(index) == held) return index;
    }
    return std::nullopt;
}

ph_event_group_list_t
ph_ctx::get_event_groups(const ph_event_group_filter_t& filter)
{
    const ph_event_group_list_t empty{};

    profiler_hub::event_group_selection_t selection;
    if(filter.time.is_valid != 0)
    {
        selection.window = std::pair{ filter.time.start, filter.time.end };
    }
    if(filter.tracks != nullptr)
    {
        selection.tracks.assign(filter.tracks, filter.tracks + filter.track_count);
    }
    if(filter.event_types != nullptr)
    {
        selection.event_types.assign(filter.event_types,
                                     filter.event_types + filter.event_type_count);
    }
    if(filter.event_count != 0)
    {
        for(uint32_t index = 0; index < filter.event_count; ++index)
        {
            const ph_event_t& event = filter.events[index];
            const auto        source =
                source_index_of_event(event.track_id, event.id, event.type);
            if(!source.has_value()) continue;
            selection.events.push_back(profiler_hub::event_group_selection_t::event_key_t{
                .source_index = source.value(), .type = event.type, .id = event.id });
        }
        // None of the requested events is in the trace: nothing to return,
        // rather than every group in the window.
        if(selection.events.empty()) return empty;
    }
    selection.max_groups = filter.max_groups;

    const profiler_hub::event_group_index* index =
        filter.source == PH_EVENT_GROUP_SOURCE_INDEX ? group_index() : nullptr;
    auto result = std::make_unique<profiler_hub::event_group_result_t>(
        index != nullptr ? index->select(selection)
                         : read_event_groups_from_database(selection));

    ph_event_group_list_t list{};
    list.matched_group_count = result->matched_group_count;
    if(result->groups.empty()) return list;
    list.group_count  = to_list_size(result->groups.size());
    list.groups       = result->groups.data();
    list.member_count = to_list_size(result->members.size());
    list.members      = result->members.data();

    const std::lock_guard<std::mutex> lock{ m_group_result_mutex };
    m_group_results.push_back(std::move(result));
    return list;
}

void
ph_ctx::release_event_groups(ph_event_group_list_t* groups)
{
    if(groups == nullptr) return;
    if(groups->groups != nullptr)
    {
        const std::lock_guard<std::mutex> lock{ m_group_result_mutex };
        const auto                        found = std::find_if(
            m_group_results.begin(), m_group_results.end(), [groups](const auto& held) {
                return held->groups.data() == groups->groups;
            });
        if(found != m_group_results.end()) m_group_results.erase(found);
    }
    *groups = ph_event_group_list_t{};
}

const profiler_hub::event_group_index*
ph_ctx::group_index()
{
    std::call_once(m_group_index_once, [this] {
        if(m_group_index_ready || !m_track_store || !m_track_store->ready()) return;
        auto members = m_track_store->read_groups();
        if(!members.has_value()) return;
        m_group_index.assign(std::move(members.value()));
        m_group_index_ready = true;
    });
    return m_group_index_ready ? &m_group_index : nullptr;
}

profiler_hub::event_group_result_t
ph_ctx::read_event_groups_from_database(
    const profiler_hub::event_group_selection_t& selection)
{
    std::vector<uint32_t> tracks = selection.tracks;
    std::sort(tracks.begin(), tracks.end());
    std::vector<uint32_t> types = selection.event_types;
    std::sort(types.begin(), types.end());
    const auto listed = [](const std::vector<uint32_t>& values, uint32_t value) {
        return values.empty() || std::binary_search(values.begin(), values.end(), value);
    };

    std::vector<profiler_hub::event_group_member_t> members;
    for(uint32_t source_index = 0; source_index < m_sources.size(); ++source_index)
    {
        trace_source_t&     held = source_at(source_index);
        std::vector<size_t> group_ids;
        if(!selection.events.empty())
        {
            for(const auto& key : selection.events)
            {
                if(key.source_index != source_index) continue;
                const auto type = to_reader_event_type(key.type);
                if(!type.has_value()) continue;
                profiler_hub::reader_types::timeline_event_t event{};
                event.unique_identifier = { .id   = static_cast<size_t>(key.id),
                                            .type = type.value() };
                const auto group        = held.pool->with_connection(
                    [&event](profiler_hub::common::connection& connection) {
                        return connection.reader().get_event_group_id(event);
                    });
                if(group.has_value()) group_ids.push_back(group.value());
            }
        }
        else
        {
            profiler_hub::reader_types::time_window_t window;
            if(selection.window.has_value())
            {
                window.start = selection.window->first;
                window.end   = selection.window->second;
            }
            const auto rows = held.pool->with_connection(
                [&window](profiler_hub::common::connection& connection) {
                    return connection.reader().get_grouped_events(window);
                });
            for(const auto& row : rows)
            {
                const auto type = static_cast<uint32_t>(
                    to_c_event_type(row.event.unique_identifier.type));
                if(!listed(types, type)) continue;
                if(!tracks.empty())
                {
                    const ph_optional_uint64_t global =
                        global_track_id(held, row.event.track);
                    if(global.is_valid == 0 ||
                       !listed(tracks, static_cast<uint32_t>(global.value)))
                    {
                        continue;
                    }
                }
                group_ids.push_back(row.group_id);
            }
        }
        std::sort(group_ids.begin(), group_ids.end());
        group_ids.erase(std::unique(group_ids.begin(), group_ids.end()), group_ids.end());
        if(group_ids.empty()) continue;

        const auto rows = held.pool->with_connection(
            [&group_ids](profiler_hub::common::connection& connection) {
                return connection.reader().get_event_group_members(group_ids);
            });
        for(const auto& row : rows)
        {
            const auto placed = place_event(held, row.event);
            if(!placed.has_value()) continue;
            profiler_hub::event_group_member_t member;
            member.group_id     = row.group_id;
            member.source_index = source_index;
            member.event        = ph_event_t{
                       .id            = row.event.unique_identifier.id,
                       .start         = row.event.start_timestamp,
                       .end           = row.event.end_timestamp,
                       .name          = keep_event_name(row.event.display_name),
                       .type          = to_c_event_type(row.event.unique_identifier.type),
                       .nesting_depth = placed->nesting_depth,
                       .track_id      = placed->track_id,
            };
            members.push_back(member);
        }
    }

    profiler_hub::event_group_index index;
    index.assign(std::move(members));
    return index.select(selection);
}

void
ph_ctx::collect_event_group_keys(profiler_hub::read_progress_t& progress)
{
    progress.step("Finding related events");
    try
    {
        size_t key_count = 0;
        for(uint32_t index = 0; index < m_sources.size(); ++index)
        {
            const auto keys = source_at(index).pool->with_connection(
                [](profiler_hub::common::connection& connection) {
                    return connection.reader().get_event_group_keys();
                });
            for(const auto& key : keys)
            {
                m_group_index.expect(
                    index, to_c_event_type(key.event.type), key.event.id, key.group_id);
            }
            key_count += keys.size();
        }
        LOG_INFO("[Profiler-Hub] {} events share a stack id with another event",
                 key_count);
    } catch(const std::exception& failure)
    {
        LOG_WARNING("[Profiler-Hub] Event groups are read from the trace on request: {}",
                    failure.what());
        m_group_keys_failed = true;
        m_group_index       = {};
    }
}

ph_call_stack_t
ph_ctx::get_call_stack(uint32_t track_id, uint64_t event_id, ph_event_type_t event_type)
{
    LOG_DEBUG("[Profiler-Hub] Get call stack. Event id {}, type {}",
              event_id,
              static_cast<int>(event_type));

    trace_source_t* origin_ptr = source_for_event(track_id, event_id, event_type);
    if(origin_ptr == nullptr)
    {
        return ph_call_stack_t{ .list_size = 0, .frames = nullptr };
    }
    trace_source_t& origin = *origin_ptr;

    const auto type = to_reader_event_type(event_type);
    if(!type.has_value())
    {
        return ph_call_stack_t{ .list_size = 0, .frames = nullptr };
    }

    const auto source = detail_source(event_id, type.value());
    auto       stack  = origin.pool->with_connection(
        [&source](profiler_hub::common::connection& connection) {
            return connection.reader().get_call_stack(source);
        });
    if(stack.empty())
    {
        return ph_call_stack_t{ .list_size = 0, .frames = nullptr };
    }

    auto held  = std::make_unique<call_stack_hold>();
    held->data = std::move(stack);
    held->frames.reserve(held->data.size());
    for(const auto& frame : held->data)
    {
        held->frames.push_back(to_c_stack_frame(frame));
    }

    const ph_call_stack_t view{ .list_size = to_list_size(held->frames.size()),
                                .frames    = held->frames.data() };
    const std::lock_guard<std::mutex> lock{ m_call_stack_mutex };
    m_call_stacks.push_back(std::move(held));
    return view;
}

std::optional<uint32_t>
ph_ctx::track_id_of(uint32_t track_id, uint64_t event_id, ph_event_type_t event_type)
{
    if(place_of(track_id) != nullptr) return track_id;

    const auto type = to_reader_event_type(event_type);
    if(!type.has_value()) return std::nullopt;

    profiler_hub::reader_types::timeline_event_t source;
    source.unique_identifier = { .id   = static_cast<size_t>(event_id),
                                 .type = type.value() };
    for(uint32_t index = 0; index < m_sources.size(); ++index)
    {
        trace_source_t& held  = source_at(index);
        const auto      track = held.pool->with_connection(
            [&source](profiler_hub::common::connection& connection) {
                return connection.reader().track_of(source);
            });
        if(!track) continue;
        const ph_optional_uint64_t global = global_track_id(held, track);
        if(global.is_valid != 0) return static_cast<uint32_t>(global.value);
    }
    return std::nullopt;
}

ph_region_details_t
ph_ctx::get_region_details(uint32_t track_id, uint64_t event_id)
{
    const placed_track_t* place = place_of(track_id);
    if(place == nullptr) return ph_region_details_t{};
    const auto source =
        detail_source(event_id, profiler_hub::reader_types::event_type_t::region);
    auto details = source_at(place->source_index)
                       .pool->with_connection(
                           [&source](profiler_hub::common::connection& connection) {
                               return connection.reader().get_region_details(source);
                           });
    if(!details.has_value())
    {
        return ph_region_details_t{};
    }

    auto held  = std::make_unique<region_detail_hold>();
    held->data = std::move(details.value());
    held->args.reserve(held->data.args.size());
    for(const auto& arg : held->data.args)
    {
        held->args.push_back(ph_arg_data_t{ .position = arg.position,
                                            .type     = text_or_empty(arg.type),
                                            .name     = text_or_empty(arg.name),
                                            .value    = text_or_empty(arg.value),
                                            .extdata  = text_or_empty(arg.extdata) });
    }
    held->view = ph_region_details_t{
        .is_valid        = 1,
        .start_timestamp = held->data.start_timestamp,
        .end_timestamp   = held->data.end_timestamp,
        .name            = text_or_empty(held->data.name),
        .extdata         = text_or_empty(held->data.extdata),
        .event           = to_c_event_data(held->data.event),
        .arg_count       = to_list_size(held->args.size()),
        .args            = held->args.empty() ? nullptr : held->args.data(),
    };
    const ph_region_details_t         view = held->view;
    const std::lock_guard<std::mutex> lock{ m_detail_mutex };
    m_region_details.push_back(std::move(held));
    return view;
}

ph_kernel_dispatch_details_t
ph_ctx::get_kernel_dispatch_details(uint32_t track_id, uint64_t event_id)
{
    const placed_track_t* place = place_of(track_id);
    if(place == nullptr) return ph_kernel_dispatch_details_t{};
    const auto source = detail_source(
        event_id, profiler_hub::reader_types::event_type_t::kernel_dispatch);
    auto details =
        source_at(place->source_index)
            .pool->with_connection(
                [&source](profiler_hub::common::connection& connection) {
                    return connection.reader().get_kernel_dispatch_details(source);
                });
    if(!details.has_value())
    {
        return ph_kernel_dispatch_details_t{};
    }

    auto held        = std::make_unique<kernel_detail_hold>();
    held->data       = std::move(details.value());
    const auto& data = held->data;
    held->view       = ph_kernel_dispatch_details_t{
              .is_valid             = 1,
              .dispatch_id          = data.dispatch_id,
              .start_timestamp      = data.start_timestamp,
              .end_timestamp        = data.end_timestamp,
              .private_segment_size = data.private_segment_size.value_or(0),
              .group_segment_size   = data.group_segment_size.value_or(0),
              .workgroup_size_x     = data.workgroup_size_x,
              .workgroup_size_y     = data.workgroup_size_y,
              .workgroup_size_z     = data.workgroup_size_z,
              .grid_size_x          = data.grid_size_x,
              .grid_size_y          = data.grid_size_y,
              .grid_size_z          = data.grid_size_z,
              .name                 = text_or_empty(data.name),
              .extdata              = text_or_empty(data.extdata),
              .event                = to_c_event_data(data.event),
              .node_info            = to_c_detail_node(data.node_info),
              .process_info         = to_c_detail_process(data.process_info),
              .thread_info          = to_c_detail_thread(data.thread_info),
              .agent_info           = to_c_detail_agent(data.agent_info),
              .kernel_symbol_info   = to_c_detail_kernel_symbol(data.kernel_symbol_info),
              .code_object_info     = to_c_detail_code_object(data.code_object_info),
              .stream_info          = to_c_detail_stream(data.stream_info),
              .queue_info           = to_c_detail_queue(data.queue_info),
    };
    const ph_kernel_dispatch_details_t view = held->view;
    const std::lock_guard<std::mutex>  lock{ m_detail_mutex };
    m_kernel_details.push_back(std::move(held));
    return view;
}

ph_memory_copy_details_t
ph_ctx::get_memory_copy_details(uint32_t track_id, uint64_t event_id)
{
    const placed_track_t* place = place_of(track_id);
    if(place == nullptr) return ph_memory_copy_details_t{};
    const auto source =
        detail_source(event_id, profiler_hub::reader_types::event_type_t::memory_copy);
    auto details = source_at(place->source_index)
                       .pool->with_connection(
                           [&source](profiler_hub::common::connection& connection) {
                               return connection.reader().get_memory_copy_details(source);
                           });
    if(!details.has_value())
    {
        return ph_memory_copy_details_t{};
    }

    auto held        = std::make_unique<copy_detail_hold>();
    held->data       = std::move(details.value());
    const auto& data = held->data;
    held->view       = ph_memory_copy_details_t{
              .is_valid        = 1,
              .start_timestamp = data.start_timestamp,
              .end_timestamp   = data.end_timestamp,
              .dst_address     = optional_size(data.dst_address),
              .src_address     = optional_size(data.src_address),
              .size            = data.size,
              .name            = text_or_empty(data.name),
              .region_name     = text_or_empty(data.region_name),
              .extdata         = text_or_empty(data.extdata),
              .event           = to_c_event_data(data.event),
              .dst_agent_id    = to_c_detail_agent(data.dst_agent_id),
              .src_agent_id    = to_c_detail_agent(data.src_agent_id),
              .node_info       = to_c_detail_node(data.node_info),
              .process_info    = to_c_detail_process(data.process_info),
              .thread_info     = to_c_detail_thread(data.thread_info),
              .stream_info     = to_c_detail_stream(data.stream_info),
              .queue_info      = to_c_detail_queue(data.queue_info),
    };
    const ph_memory_copy_details_t    view = held->view;
    const std::lock_guard<std::mutex> lock{ m_detail_mutex };
    m_copy_details.push_back(std::move(held));
    return view;
}

ph_memory_alloc_details_t
ph_ctx::get_memory_alloc_details(uint32_t track_id, uint64_t event_id)
{
    const placed_track_t* place = place_of(track_id);
    if(place == nullptr)
    {
        return ph_memory_alloc_details_t{};
    }
    const auto source = detail_source(
        event_id, profiler_hub::reader_types::event_type_t::memory_allocate);
    auto details =
        source_at(place->source_index)
            .pool->with_connection(
                [&source](profiler_hub::common::connection& connection) {
                    return connection.reader().get_memory_alloc_details(source);
                });
    if(!details.has_value())
    {
        return ph_memory_alloc_details_t{};
    }

    auto held        = std::make_unique<alloc_detail_hold>();
    held->data       = std::move(details.value());
    const auto& data = held->data;
    held->view       = ph_memory_alloc_details_t{
              .is_valid        = 1,
              .start_timestamp = data.start_timestamp,
              .end_timestamp   = data.end_timestamp,
              .address         = optional_size(data.address),
              .size            = data.size,
              .type            = text_or_empty(data.type),
              .level           = text_or_empty(data.level),
              .extdata         = text_or_empty(data.extdata),
              .event           = to_c_event_data(data.event),
              .node_info       = to_c_detail_node(data.node_info),
              .process_info    = to_c_detail_process(data.process_info),
              .thread_info     = to_c_detail_thread(data.thread_info),
              .agent_info      = to_c_detail_agent(data.agent_info),
              .stream_info     = to_c_detail_stream(data.stream_info),
              .queue_info      = to_c_detail_queue(data.queue_info),
    };
    const ph_memory_alloc_details_t   view = held->view;
    const std::lock_guard<std::mutex> lock{ m_detail_mutex };
    m_alloc_details.push_back(std::move(held));
    return view;
}

uint32_t
ph_ctx::read_table_events(const profiler_hub::resolved_event_query& query,
                          uint32_t                                  event_type,
                          uint64_t                                  after_id,
                          uint64_t                                  last_id,
                          ph_table_event*                           rows,
                          uint32_t                                  capacity)
{
    uint32_t source_index = 0;
    if(query.source_index.has_value())
    {
        source_index = query.source_index.value();
    }
    else if(!query.tracks.empty())
    {
        const placed_track_t* place = place_of(query.tracks.front());
        if(place == nullptr)
        {
            return 0;
        }
        source_index = place->source_index;
    }
    else if(m_sources.size() != 1)
    {
        return 0;
    }
    if(source_index >= m_sources.size())
    {
        return 0;
    }

    profiler_hub::resolved_event_query local  = query;
    trace_source_t&                    origin = source_at(source_index);
    local.tracks.clear();
    local.tracks.reserve(query.tracks.size());
    for(const uint32_t global_id : query.tracks)
    {
        const placed_track_t* place = place_of(global_id);
        if(place == nullptr || place->source_index != source_index)
        {
            continue;
        }
        local.tracks.push_back(static_cast<uint32_t>(place->track->id));
    }
    if(!local.search_strings.empty())
    {
        profiler_hub::resolve_event_query_strings(
            *origin.catalog, local, local.match_substring, local.match_partial);
    }

    return origin.pool->with_connection(
        [&](profiler_hub::common::connection& connection) {
            return connection.reader().read_table_events(
                local, event_type, after_id, last_id, rows, capacity);
        });
}

bool
ph_ctx::summarize_name_durations(const profiler_hub::resolved_event_query& query,
                                 uint32_t                                  event_type,
                                 std::vector<profiler_hub::name_duration_summary_t>& rows)
{
    rows.clear();
    uint32_t source_index = 0;
    if(query.source_index.has_value())
    {
        source_index = query.source_index.value();
    }
    else if(!query.tracks.empty())
    {
        const placed_track_t* place = place_of(query.tracks.front());
        if(place == nullptr) return true;
        source_index = place->source_index;
    }
    else if(m_sources.size() != 1)
    {
        return true;
    }
    if(source_index >= m_sources.size()) return true;

    profiler_hub::resolved_event_query local  = query;
    trace_source_t&                    origin = source_at(source_index);
    local.tracks.clear();
    local.tracks.reserve(query.tracks.size());
    for(const uint32_t global_id : query.tracks)
    {
        const placed_track_t* place = place_of(global_id);
        if(place == nullptr || place->source_index != source_index) continue;
        local.tracks.push_back(static_cast<uint32_t>(place->track->id));
    }
    if(!query.tracks.empty() && local.tracks.empty()) return true;
    if(!local.search_strings.empty())
    {
        profiler_hub::resolve_event_query_strings(
            *origin.catalog, local, local.match_substring, local.match_partial);
    }
    return origin.pool->with_connection(
        [&](profiler_hub::common::connection& connection) {
            return connection.reader().summarize_name_durations(local, event_type, rows);
        });
}

bool
ph_ctx::table_event_id_span(const profiler_hub::resolved_event_query& query,
                            uint32_t                                  event_type,
                            uint64_t&                                 first_id,
                            uint64_t&                                 last_id)
{
    if(!query.source_index.has_value() && m_sources.size() != 1)
    {
        return false;
    }
    const uint32_t source_index = query.source_index.value_or(0);
    if(source_index >= m_sources.size())
    {
        return false;
    }
    return source_at(source_index)
        .pool->with_connection([&](profiler_hub::common::connection& connection) {
            return connection.reader().table_event_id_span(event_type, first_id, last_id);
        });
}

ph_sample_list_t
ph_ctx::get_track_samples(uint32_t track_id, uint64_t start_ts, uint64_t end_ts)
{
    LOG_DEBUG("[Profiler-Hub] Get track samples. Track id {}, time slice [{} - {}]",
              track_id,
              start_ts,
              end_ts);
    const placed_track_t* place = place_of(track_id);
    if(place == nullptr)
    {
        return ph_sample_list_t{ .list_size = 0, .samples = nullptr };
    }

    if(m_track_store && m_track_store->ready() && m_track_store->has_samples(track_id))
    {
        return m_track_store->samples(track_id, start_ts, end_ts);
    }

    return source_at(place->source_index).reader->samples(place->track, start_ts, end_ts);
}

namespace
{
std::uint32_t
narrow_histogram_count(std::size_t value)
{
    if(value > std::numeric_limits<std::uint32_t>::max())
    {
        throw std::overflow_error{ "histogram value does not fit uint32_t" };
    }
    return static_cast<std::uint32_t>(value);
}
}  // namespace

void
ph_ctx::build_histogram(
    uint32_t                                                      max_buckets,
    ph_histogram_t&                                               output,
    const std::function<void(double, ph_progress_description_t)>& progress)
{
    if(m_track_store && m_track_store->ready())
    {
        if(progress) progress(0.5, "Reading track histogram from cache");
        const profiler_hub::histogram_grid_t   grid = histogram_grid(max_buckets);
        const profiler_hub::stored_histogram_t stored =
            m_track_store->histogram(static_cast<uint64_t>(grid.origin),
                                     static_cast<uint64_t>(grid.bucket_size),
                                     static_cast<uint64_t>(grid.bucket_count));

        auto storage = std::make_unique<c_histogram_storage_t>();
        storage->tracks.reserve(stored.tracks.size());
        storage->buckets.reserve(stored.tracks.size());
        for(const auto& source_track : stored.tracks)
        {
            storage->buckets.push_back(source_track.buckets);
            auto& destination = storage->buckets.back();
            storage->tracks.push_back(ph_track_histogram_t{
                source_track.track_id,
                narrow_histogram_count(destination.size()),
                destination.empty() ? nullptr : destination.data() });
        }
        storage->histogram =
            ph_histogram_t{ stored.origin_ts,
                            stored.bucket_size,
                            narrow_histogram_count(stored.bucket_count),
                            narrow_histogram_count(storage->tracks.size()),
                            storage->tracks.empty() ? nullptr : storage->tracks.data() };
        output = storage->histogram;
        const std::lock_guard<std::mutex> lock{ m_histogram_mutex };
        m_histograms.push_back(std::move(storage));
        return;
    }

    const profiler_hub::histogram_grid_t grid = histogram_grid(max_buckets);
    std::vector<profiler_hub::reader_types::histogram_t> parts;
    parts.reserve(m_sources.size());
    for(const std::unique_ptr<trace_source_t>& held : m_sources)
    {
        using profiler_hub::reader_types::timestamp_ns_t;
        if(progress)
        {
            const std::string text = "Building track histogram from the trace (" +
                                     std::to_string(parts.size() + 1) + " of " +
                                     std::to_string(m_sources.size()) + " files)";
            // The middle of this file's share, so the value is never 0.
            progress((static_cast<double>(parts.size()) + 0.5) /
                         static_cast<double>(m_sources.size()),
                     text.c_str());
        }
        bool           source_any = false;
        timestamp_ns_t origin     = 0;
        for(const auto& track : held->catalog->tracks)
        {
            if(!track || track->event_count == 0) continue;
            if(!source_any || track->start_ts < origin) origin = track->start_ts;
            source_any = true;
        }
        parts.push_back(held->pool->with_connection(
            [origin, &grid](profiler_hub::common::connection& connection) {
                return connection.reader().get_histogram(
                    origin, grid.bucket_size, grid.bucket_count);
            }));
    }

    std::size_t track_total = 0;
    for(const auto& part : parts)
    {
        track_total += part.tracks.size();
    }

    auto storage = std::make_unique<c_histogram_storage_t>();
    storage->tracks.reserve(track_total);
    storage->buckets.reserve(track_total);

    for(std::size_t index = 0; index < parts.size(); ++index)
    {
        const auto&           part = parts[index];
        const trace_source_t& held = *m_sources[index];
        for(const auto& source_track : part.tracks)
        {
            if(!source_track.track)
            {
                continue;
            }
            const uint32_t local_id     = narrow_histogram_count(source_track.track->id);
            uint32_t       published_id = local_id;
            if(m_sources.size() != 1)
            {
                const auto found = held.global_of_local.find(local_id);
                if(found == held.global_of_local.end())
                {
                    continue;
                }
                published_id = found->second;
            }

            storage->buckets.emplace_back();
            auto& destination = storage->buckets.back();
            destination.reserve(source_track.buckets.size());
            for(const auto& bucket : source_track.buckets)
            {
                destination.push_back(
                    ph_histogram_bucket_t{ narrow_histogram_count(bucket.bucket_index),
                                           static_cast<std::uint64_t>(bucket.event_count),
                                           bucket.value });
            }
            storage->tracks.push_back(ph_track_histogram_t{
                published_id,
                narrow_histogram_count(destination.size()),
                destination.empty() ? nullptr : destination.data() });
        }
    }

    storage->histogram =
        ph_histogram_t{ static_cast<std::uint64_t>(grid.origin),
                        static_cast<std::uint64_t>(grid.bucket_size),
                        narrow_histogram_count(grid.bucket_count),
                        narrow_histogram_count(storage->tracks.size()),
                        storage->tracks.empty() ? nullptr : storage->tracks.data() };
    output = storage->histogram;

    const std::lock_guard<std::mutex> lock{ m_histogram_mutex };
    m_histograms.push_back(std::move(storage));
}

void
ph_ctx::initialize_track_list()
{
    const bool    single_source = m_sources.size() == 1;
    std::uint32_t next_id       = 0;
    for(std::uint32_t source_index = 0; source_index < m_sources.size(); ++source_index)
    {
        trace_source_t& source = source_at(source_index);
        source.track_offset    = static_cast<std::uint32_t>(m_c_tracks.size());
        for(const auto& track : source.catalog->tracks)
        {
            if(track->event_count == 0)
            {
                continue;
            }

            const std::uint32_t local_id  = static_cast<std::uint32_t>(track->id);
            const std::uint32_t global_id = single_source ? local_id : next_id++;
            source.global_of_local.emplace(local_id, global_id);
            m_track_by_id.emplace(global_id, placed_track_t{ source_index, track });
            m_c_tracks.push_back(ph_track_t{
                .id             = global_id,
                .track_name     = track->name.c_str(),
                .nid            = track->node_info
                                      ? static_cast<std::uint64_t>(track->node_info->node_id)
                                      : 0,
                .pid            = track->process_info
                                      ? static_cast<std::uint64_t>(track->process_info->pid)
                                      : 0,
                .tid            = track->thread_info
                                      ? static_cast<std::uint64_t>(track->thread_info->thread_id)
                                      : 0,
                .event_count    = static_cast<std::uint32_t>(std::min<size_t>(
                    track->event_count, std::numeric_limits<std::uint32_t>::max())),
                .agent_id       = static_cast<std::uint64_t>(track->agent_id),
                .category       = to_c_track_category(track->category),
                .queue_id       = static_cast<std::uint64_t>(track->queue_id),
                .stream_id      = static_cast<std::uint64_t>(track->stream_id),
                .start_ts       = static_cast<std::uint64_t>(track->start_ts),
                .end_ts         = static_cast<std::uint64_t>(track->end_ts),
                .value_range    = track->value_range
                                      ? ph_value_range_t{ track->value_range->min,
                                                       track->value_range->max,
                                                       1 }
                                      : ph_value_range_t{},
                .process_row_id = track->process_info ? static_cast<std::uint64_t>(
                                                            track->process_info->id)
                                                      : 0,
                .thread_row_id  = track->thread_info
                                      ? static_cast<std::uint64_t>(track->thread_info->id)
                                      : 0,
                .pmc_id         = static_cast<std::uint64_t>(track->pmc_id),
                .source_index   = source_index,
            });
        }
        source.track_count =
            static_cast<std::uint32_t>(m_c_tracks.size()) - source.track_offset;
    }
}

namespace
{
constexpr uint32_t k_stored_histogram_buckets = 500;

uint32_t
narrow_event_count(uint64_t value)
{
    if(value > std::numeric_limits<uint32_t>::max())
    {
        throw std::length_error{ "track has more events than the C API can report" };
    }
    return static_cast<uint32_t>(value);
}
}  // namespace

profiler_hub::histogram_grid_t
ph_ctx::histogram_grid(size_t max_buckets) const
{
    using profiler_hub::reader_types::timestamp_ns_t;
    bool           any     = false;
    timestamp_ns_t longest = 0;
    for(const std::unique_ptr<trace_source_t>& source : m_sources)
    {
        bool           source_any = false;
        timestamp_ns_t origin     = 0;
        timestamp_ns_t end        = 0;
        for(const auto& track : source->catalog->tracks)
        {
            if(!track || track->event_count == 0) continue;
            if(!source_any || track->start_ts < origin) origin = track->start_ts;
            if(!source_any || track->end_ts > end) end = track->end_ts;
            source_any = true;
        }
        if(!source_any || end < origin) continue;
        const timestamp_ns_t span = end - origin;
        if(!any || span > longest) longest = span;
        any = true;
    }
    // Bucket 0 is each source's own start. The width is the longest source,
    // which is the span the legacy histogram calls trace_duration. One grid
    // from the earliest timestamp to the latest makes a multi-node clock gap
    // the bucket width, and every source then occupies a single bucket.
    return profiler_hub::make_histogram_grid(0, longest, any, max_buckets);
}

void
ph_ctx::prepare_track_store(profiler_hub::read_progress_t& progress)
{
    if(m_cache_directory.empty() || m_sources.empty()) return;

    progress.step("Opening track cache");
    auto                     store = std::make_unique<profiler_hub::track_file_store>();
    std::vector<std::string> paths;
    paths.reserve(m_sources.size());
    for(const std::unique_ptr<trace_source_t>& source : m_sources)
    {
        paths.push_back(source->path);
    }

    const bool opened = store->open(m_cache_directory,
                                    paths,
                                    static_cast<uint32_t>(m_trace_schema),
                                    m_schema_version.major,
                                    m_schema_version.minor,
                                    m_schema_version.patch);
    if(!opened)
    {
        LOG_WARNING("[Profiler-Hub] Track cache is not available. Timeline data stays in "
                    "memory.");
        return;
    }
    if(!store->ready() && !store->begin_write())
    {
        LOG_WARNING("[Profiler-Hub] Track cache {} cannot be created. Timeline data "
                    "stays in memory.",
                    store->directory());
        return;
    }
    if(store->writing())
    {
        const profiler_hub::histogram_grid_t grid =
            histogram_grid(k_stored_histogram_buckets);
        store->set_histogram_grid(static_cast<uint64_t>(grid.origin),
                                  static_cast<uint64_t>(grid.bucket_size),
                                  static_cast<uint64_t>(grid.bucket_count));
        LOG_INFO("[Profiler-Hub] Writing track cache {}: {}",
                 store->directory(),
                 store->stale_reason());
        progress.step("Track cache cannot be used: " + store->stale_reason());
    }
    else
    {
        LOG_INFO("[Profiler-Hub] Using track cache {}", store->directory());
        progress.step("Track cache found");
    }
    m_track_store = std::move(store);
}

void
ph_ctx::attach_track_store()
{
    if(!m_track_store || !m_track_store->ready()) return;
    for(uint32_t index = 0; index < m_sources.size(); ++index)
    {
        source_at(index).reader->set_track_store(m_track_store.get(), index);
    }
}

bool
ph_ctx::load_all_tracks(const stop_requested_fn&       stop_requested,
                        profiler_hub::read_progress_t& progress)
{
    const auto total_events = std::accumulate(
        m_c_tracks.begin(),
        m_c_tracks.end(),
        uint64_t{ 0 },
        [](uint64_t sum, const auto& track) { return sum + track.event_count; });

    const bool writing       = m_track_store && m_track_store->writing();
    const bool cached        = m_track_store && m_track_store->ready();
    uint64_t   loaded_events = 0;
    size_t     visited       = 0;
    // The tracks take most of the range. Finishing the cache and reading the
    // node lists use the rest.
    progress.set_window_until(0.90);
    for(auto& c_track : m_c_tracks)
    {
        if(stop_requested()) return false;
        ++visited;

        if(total_events != 0)
        {
            const std::string text = std::string{ writing  ? "Writing track files"
                                                  : cached ? "Loading tracks from cache"
                                                           : "Loading tracks" } +
                                     " (" + std::to_string(visited) + " of " +
                                     std::to_string(m_c_tracks.size()) + " tracks)";
            progress.within(static_cast<double>(loaded_events) /
                                static_cast<double>(total_events),
                            text);
        }

        const placed_track_t* place = place_of(c_track.id);
        if(place == nullptr) return false;
        const auto& track  = place->track;
        auto&       reader = *source_at(place->source_index).reader;
        const auto  kind   = track->category;
        const bool  samples =
            kind == profiler_hub::reader_types::track_kind_t::pmc_agent ||
            kind == profiler_hub::reader_types::track_kind_t::pmc_memory;
        const bool duration =
            kind != profiler_hub::reader_types::track_kind_t::pmc_agent &&
            kind != profiler_hub::reader_types::track_kind_t::pmc_kernel &&
            kind != profiler_hub::reader_types::track_kind_t::pmc_memory;

        if(cached)
        {
            if(duration && m_track_store->has_events(c_track.id))
            {
                c_track.nesting_depth = m_track_store->nesting_depth(c_track.id);
                c_track.event_count =
                    narrow_event_count(m_track_store->record_count(c_track.id));
            }
        }
        else if(writing)
        {
            if(samples)
            {
                const std::vector<ph_sample_t> loaded = reader.load_samples(track);
                m_track_store->write_samples(c_track.id,
                                             place->source_index,
                                             static_cast<uint32_t>(track->id),
                                             loaded,
                                             static_cast<uint64_t>(track->end_ts));
            }
            else if(duration)
            {
                const std::vector<ph_event_t> loaded =
                    reader.load_events(track, [this](std::string_view text) {
                        return m_track_store->intern(text);
                    });
                uint32_t deepest = 0;
                for(const ph_event_t& event : loaded)
                {
                    deepest = std::max(deepest, event.nesting_depth);
                }
                m_track_store->write_events(c_track.id,
                                            place->source_index,
                                            static_cast<uint32_t>(track->id),
                                            loaded);
                m_group_index.place(place->source_index,
                                    c_track.id,
                                    placement_rank(kind),
                                    loaded.data(),
                                    loaded.size());
                c_track.nesting_depth = deepest;
                c_track.event_count   = narrow_event_count(loaded.size());
            }
        }
        else if(samples || kind == profiler_hub::reader_types::track_kind_t::pmc_kernel)
        {
            if(samples)
            {
                std::ignore = reader.samples(track, 0, 0);
            }
        }
        else
        {
            const auto loaded = reader.events(track, 0, 0);
            m_group_index.place(place->source_index,
                                c_track.id,
                                placement_rank(kind),
                                loaded.events,
                                loaded.list_size);
            c_track.nesting_depth = reader.nesting_depth(track);
            c_track.event_count   = loaded.list_size;
        }

        loaded_events += c_track.event_count;
    }

    if(!cached && !m_group_keys_failed)
    {
        m_group_index.finish();
        m_group_index_ready = true;
        LOG_INFO("[Profiler-Hub] {} event groups with {} members",
                 m_group_index.group_count(),
                 m_group_index.members().size());
    }

    if(writing)
    {
        if(stop_requested()) return false;
        progress.step("Finishing track cache");
        if(m_group_index_ready) m_track_store->write_groups(m_group_index.members());
        if(!m_track_store->finish_write())
        {
            throw std::runtime_error{ "the track cache could not be saved" };
        }
    }
    return true;
}

void
ph_ctx::initialize_node_info()
{
    for(std::uint32_t index = 0; index < m_sources.size(); ++index)
    {
        trace_source_t& source = source_at(index);
        source.nodes           = source.catalog->nodes;
        source.node.info       = ph_node_info_t{ .id            = 0,
                                                 .machine_id    = "",
                                                 .system_name   = "",
                                                 .hostname      = "",
                                                 .release       = "",
                                                 .version       = "",
                                                 .hardware_name = "",
                                                 .domain_name   = "" };
        if(!source.nodes.empty())
        {
            const auto& node = source.nodes[0];
            source.node.info = {
                .id            = static_cast<uint64_t>(node->node_id),
                .machine_id    = node->machine_id.c_str(),
                .system_name   = node->system_name.c_str(),
                .hostname      = node->hostname.c_str(),
                .release       = node->release.c_str(),
                .version       = node->version.c_str(),
                .hardware_name = node->hardware_name.c_str(),
                .domain_name   = node->domain_name.c_str(),
            };
        }

        source.node.agents = ph_agent_list_t{ .list_size = static_cast<std::uint32_t>(
                                                  source.c_agents.size()),
                                              .agents = source.c_agents.data() };
        source.node.process_list =
            ph_process_list_t{ .list_size =
                                   static_cast<std::uint32_t>(source.c_processes.size()),
                               .processes = source.c_processes.data() };
        source.node.track_list =
            ph_track_list_t{ .list_size = source.track_count,
                             .tracks    = source.track_count == 0
                                              ? nullptr
                                              : m_c_tracks.data() + source.track_offset };
        source.node.thread_list =
            ph_thread_list_t{ .list_size =
                                  static_cast<std::uint32_t>(source.c_threads.size()),
                              .threads = source.c_threads.data() };
        source.node.stream_list =
            ph_stream_list_t{ .list_size =
                                  static_cast<std::uint32_t>(source.c_streams.size()),
                              .streams = source.c_streams.data() };
        source.node.queue_list = ph_queue_list_t{ .list_size = static_cast<std::uint32_t>(
                                                      source.c_queues.size()),
                                                  .queues = source.c_queues.data() };
        source.node.pmc_info_list =
            ph_pmc_info_list_t{ .list_size =
                                    static_cast<std::uint32_t>(source.c_pmc_infos.size()),
                                .pmc_infos = source.c_pmc_infos.data() };
        source.node.stream_hardware_links = ph_stream_hardware_link_list_t{
            .list_size =
                static_cast<std::uint32_t>(source.c_stream_hardware_links.size()),
            .links = source.c_stream_hardware_links.data()
        };
    }
}

void
ph_ctx::initialize_node_agents()
{
    for(std::uint32_t index = 0; index < m_sources.size(); ++index)
    {
        trace_source_t& source = source_at(index);
        source.agents          = source.catalog->agents;
        source.c_agents.reserve(source.agents.size());
        for(const auto& agent : source.agents)
        {
            source.c_agents.push_back(ph_agent_t{
                .id             = static_cast<std::uint64_t>(agent->type_index),
                .agent_type     = agent->agent_type.c_str(),
                .name           = agent->name.c_str(),
                .model_name     = agent->model_name.c_str(),
                .vendor_name    = agent->vendor_name.c_str(),
                .product_name   = agent->product_name.c_str(),
                .user_name      = agent->user_name.c_str(),
                .extdata        = agent->extdata.c_str(),
                .absolute_index = optional_uint64(agent->absolute_index),
                .logical_index  = optional_uint64(agent->logical_index),
                .uuid           = optional_uint64(agent->uuid),
                .row_id         = static_cast<std::uint64_t>(agent->id),
            });
        }
    }
}

void
ph_ctx::initialize_node_processes()
{
    for(std::uint32_t index = 0; index < m_sources.size(); ++index)
    {
        trace_source_t& source = source_at(index);
        source.processes       = source.catalog->processes;
        source.c_processes.reserve(source.processes.size());
        for(const auto& process : source.processes)
        {
            source.c_processes.push_back(ph_process_t{
                .id          = static_cast<std::uint64_t>(process->pid),
                .command     = process->command.c_str(),
                .environment = process->environment.c_str(),
                .extdata     = process->extdata.c_str(),
                .ppid        = optional_uint64(process->ppid),
                .init        = optional_uint64(process->init),
                .fini        = optional_uint64(process->fini),
                .start       = optional_uint64(process->start),
                .end         = optional_uint64(process->end),
                .row_id      = static_cast<std::uint64_t>(process->id),
            });
        }
    }
}

void
ph_ctx::initialize_node_threads()
{
    for(std::uint32_t index = 0; index < m_sources.size(); ++index)
    {
        trace_source_t& source = source_at(index);
        source.threads         = source.catalog->threads;
        source.c_threads.reserve(source.threads.size());
        for(const auto& thread : source.threads)
        {
            source.c_threads.push_back(ph_thread_t{
                .thread_id         = static_cast<uint64_t>(thread->thread_id),
                .name              = thread->name.c_str(),
                .extdata           = thread->extdata.c_str(),
                .parent_process_id = optional_uint64(thread->parent_process_id),
                .start             = optional_uint64(thread->start),
                .end               = optional_uint64(thread->end),
                .row_id            = static_cast<uint64_t>(thread->id),
            });
        }
    }
}

void
ph_ctx::initialize_node_streams()
{
    for(std::uint32_t index = 0; index < m_sources.size(); ++index)
    {
        trace_source_t& source = source_at(index);
        source.streams         = source.catalog->streams;
        source.c_streams.reserve(source.streams.size());
        for(const auto& stream : source.streams)
        {
            source.c_streams.push_back(ph_stream_t{
                .stream_id = static_cast<uint64_t>(stream->stream_id),
                .name      = stream->name.c_str(),
                .extdata   = stream->extdata.c_str(),
                .nid       = static_cast<uint64_t>(stream->nid),
                .pid       = static_cast<uint64_t>(stream->pid),
            });
        }
    }
}

void
ph_ctx::initialize_node_queues()
{
    for(std::uint32_t index = 0; index < m_sources.size(); ++index)
    {
        trace_source_t& source = source_at(index);
        source.queues          = source.catalog->queues;
        source.c_queues.reserve(source.queues.size());
        for(const auto& queue : source.queues)
        {
            source.c_queues.push_back(ph_queue_t{
                .queue_id = static_cast<uint64_t>(queue->queue_id),
                .name     = queue->name.c_str(),
                .extdata  = queue->extdata.c_str(),
                .nid      = static_cast<uint64_t>(queue->nid),
                .pid      = static_cast<uint64_t>(queue->pid),
            });
        }
    }
}

void
ph_ctx::initialize_node_pmc_infos()
{
    for(std::uint32_t index = 0; index < m_sources.size(); ++index)
    {
        trace_source_t& source = source_at(index);
        source.pmc_infos       = source.catalog->pmc_infos;
        source.c_pmc_infos.reserve(source.pmc_infos.size());
        for(const auto& pmc_info : source.pmc_infos)
        {
            source.c_pmc_infos.push_back(ph_pmc_info_t{
                .name             = pmc_info->name.c_str(),
                .target_arch      = pmc_info->target_arch.c_str(),
                .symbol           = pmc_info->symbol.c_str(),
                .description      = pmc_info->description.c_str(),
                .long_description = pmc_info->long_description.c_str(),
                .component        = pmc_info->component.c_str(),
                .units            = pmc_info->units.c_str(),
                .value_type       = pmc_info->value_type.c_str(),
                .block            = pmc_info->block.c_str(),
                .expression       = pmc_info->expression.c_str(),
                .extdata          = pmc_info->extdata.c_str(),
                .event_code       = optional_uint64(pmc_info->event_code),
                .instance_id      = optional_uint64(pmc_info->instance_id),
                .is_constant      = optional_uint64(pmc_info->is_constant),
                .is_derived       = optional_uint64(pmc_info->is_derived),
                .id               = static_cast<uint64_t>(pmc_info->id),
            });
        }
    }
}

void
ph_ctx::initialize_stream_hardware_links()
{
    for(std::uint32_t index = 0; index < m_sources.size(); ++index)
    {
        trace_source_t& source = source_at(index);
        const auto&     links  = source.catalog->stream_hardware_links;
        source.c_stream_hardware_links.reserve(links.size());
        for(const auto& link : links)
        {
            source.c_stream_hardware_links.push_back(ph_stream_hardware_link_t{
                .category          = to_c_track_category(link.category),
                .nid               = static_cast<std::uint64_t>(link.nid),
                .pid               = static_cast<std::uint64_t>(link.pid),
                .stream_id         = static_cast<std::uint64_t>(link.stream_id),
                .agent_id          = optional_uint64(link.agent_id),
                .queue_id          = optional_uint64(link.queue_id),
                .stream_track_id   = global_track_id(source, link.stream_track),
                .hardware_track_id = global_track_id(source, link.hardware_track),
            });
        }
    }
}
