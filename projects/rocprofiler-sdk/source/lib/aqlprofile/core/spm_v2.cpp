//
//
//

#include "lib/aqlprofile/hsa_includes.h"
#include "lib/aqlprofile/aqlprofile.hpp"
#include "lib/aqlprofile/core/spm_common.hpp"
#include "lib/aqlprofile/core/memorymanager.hpp"
#include "lib/aqlprofile/core/commandbuffermgr.hpp"

#include "lib/aqlprofile/core/logger.hpp"
#include "lib/aqlprofile/core/pm4_factory.h"
#include "lib/common/static_object.hpp"
#include "lib/common/environment.hpp"

#include <thread>
#include <condition_variable>
#include <map>
#include <array>
#include <shared_mutex>
#include <filesystem>
#include <atomic>
#include <chrono>
#include <cstdio>

// On Windows the .def file controls symbol export; no declspec needed.
// On Linux use visibility("default") to mark public API symbols.
#ifdef _WIN32
#    define PUBLIC_API
#else
#    define PUBLIC_API __attribute__((visibility("default")))
#endif

static void
producer(std::shared_ptr<class spm_state_t> s);
static void
consumer(std::shared_ptr<class spm_state_t> s,
         aqlprofile_spm_data_callback_t     callback,
         void*                              userdata);
bool
has_drained_past_end_timestamps(uint32_t                       num_xcc,
                                const SpmControl*              controls,
                                const std::array<uint64_t, 8>& consumer_last_ts);
size_t
trim_spm_segments(const SpmBufferDesc& desc,
                  const void*          spm_data,
                  size_t               size,
                  uint64_t             begin_ts,
                  uint64_t             end_ts,
                  bool                 allow_post_end_segment,
                  size_t*              offset_out);

#define CHECKHSA(x, action)                                                                        \
    {                                                                                              \
        auto _status = (x);                                                                        \
        if(_status != HSA_STATUS_SUCCESS)                                                          \
        {                                                                                          \
            std::cerr << __FILE__ << ':' << __LINE__ << " error:" << _status << std::endl;         \
            action;                                                                                \
        }                                                                                          \
    }

struct spm_set_dest_buffer_args
{
    hsa_agent_t hsa_agent{0};
    size_t      buf_size{0};
    uint32_t    timeout{0};
    uint32_t    size_copied{0};
    void*       dest_buf{nullptr};
    bool        is_data_loss{false};
};

bool
has_new_visible_begin_timestamp(uint32_t                       num_xcc,
                                const std::array<uint64_t, 8>& current_begin_ts,
                                const std::array<uint64_t, 8>& last_begin_ts);

struct spm_state_t : public spm_set_dest_buffer_args
{
    static constexpr auto     kPerXccDrainTimeout = std::chrono::seconds{1};
    static constexpr uint32_t kMaxXcc             = 8;

    aqlprofile_agent_handle_t aql_agent{};
    std::thread*              manager_thread{nullptr};
    std::mutex                work_mutex{};
    std::condition_variable   work_cond{};
    std::atomic<bool>         data_ready{};
    std::atomic<bool>         cons_buf_free{true};

    std::atomic<int>   signal_data_loss{};
    std::atomic<bool>  stop_prod_thread{};
    std::atomic<bool>  stop_cons_thread{};
    std::atomic<void*> prod_buf{nullptr};
    std::atomic<void*> cons_buf{nullptr};
    uint32_t           num_xcc{0};
    size_t             buf_size_xcc{0};

    void*                                                  output_buffer_ptr{nullptr};
    size_t                                                 output_buffer_size{0};
    std::unique_ptr<SPMMemoryManager>                      memory{nullptr};
    std::array<size_t, AQLPROFILE_SPM_PARAMETER_TYPE_LAST> parameters;

    void configure_runtime_state(SpmBufferDesc* _desc, SpmControl* _controls, bool _wait_mode)
    {
        desc      = _desc;
        controls  = _controls;
        wait_mode = _wait_mode;
    }

    bool runtime_state_ready() const { return num_xcc != 0 && controls != nullptr; }

    static constexpr uint32_t max_xcc_capacity() { return kMaxXcc; }

    void reset_control_state()
    {
        if(controls == nullptr) return;

        for(uint32_t xcc = 0; xcc < num_xcc; ++xcc)
            controls[xcc] = {};

        for(auto& ts : consumer_last_ts)
            ts.store(0, std::memory_order_relaxed);

        for(auto& emitted : post_end_segment_emitted)
            emitted.store(false, std::memory_order_relaxed);

        end_ts_visible_start   = std::chrono::steady_clock::time_point{};
        ready_signals_released = false;
        last_begin_ts.fill(0);
    }

    bool drained_past_end_timestamps() const
    {
        std::array<uint64_t, 8> last_ts{};
        for(uint32_t xcc_index = 0; xcc_index < num_xcc; ++xcc_index)
            last_ts.at(xcc_index) = consumer_last_ts.at(xcc_index).load(std::memory_order_acquire);

        return has_drained_past_end_timestamps(num_xcc, controls, last_ts);
    }

    void check_timeout()
    {
        if(!wait_mode) return;

        // Re-arm the watchdog for the next begin/end window. Repeated Begin()/End() pairs can
        // run inside one long-lived SPM session, so timeout state must reset on a new begin
        // timestamp, not only when the producer thread starts.
        if(has_visible_begin_timestamps())
        {
            auto current_begin_ts = current_begin_timestamps();
            if(has_new_visible_begin_timestamp(num_xcc, current_begin_ts, last_begin_ts))
            {
                end_ts_visible_start   = std::chrono::steady_clock::time_point{};
                ready_signals_released = false;
                last_begin_ts          = current_begin_ts;
            }
        }

        // Once End() has published end_ts, start a bounded grace window in the normal producer
        // path. If the consumer still has not drained past end_ts after that window, release the
        // ready signal so the later stop packet wait does not deadlock forever upstream of
        // aqlprofile_spm_stop().
        release_ready_signals_on_end_timestamp_timeout();
    }

    void release_ready_signals() const
    {
        if(!wait_mode || controls == nullptr) return;
        for(uint32_t xcc = 0; xcc < num_xcc; ++xcc)
            controls[xcc].ready_signal = 1;
    }

    void release_ready_signal_if_past_end(int xcc_index, uint64_t timestamp) const
    {
        if(wait_mode && controls && controls[xcc_index].end_ts > controls[xcc_index].begin_ts &&
           timestamp > controls[xcc_index].end_ts)
        {
            controls[xcc_index].ready_signal = 1;
        }
    }

    bool has_visible_end_timestamps() const
    {
        for(uint32_t xcc_index = 0; xcc_index < num_xcc; ++xcc_index)
        {
            if(controls[xcc_index].end_ts > controls[xcc_index].begin_ts) return true;
        }

        return false;
    }

    bool has_visible_begin_timestamps() const
    {
        for(uint32_t xcc_index = 0; xcc_index < num_xcc; ++xcc_index)
        {
            if(controls[xcc_index].begin_ts != 0) return true;
        }

        return false;
    }

    std::array<uint64_t, 8> current_begin_timestamps() const
    {
        std::array<uint64_t, 8> begin_ts{};

        for(uint32_t xcc_index = 0; xcc_index < num_xcc; ++xcc_index)
            begin_ts[xcc_index] = controls[xcc_index].begin_ts;

        return begin_ts;
    }

    auto drain_timeout() const { return kPerXccDrainTimeout * std::max<uint32_t>(num_xcc, 1); }

    void release_ready_signals_on_end_timestamp_timeout()
    {
        if(ready_signals_released || drained_past_end_timestamps()) return;
        if(!has_visible_end_timestamps()) return;

        if(end_ts_visible_start == std::chrono::steady_clock::time_point{})
            end_ts_visible_start = std::chrono::steady_clock::now();

        if(std::chrono::steady_clock::now() - end_ts_visible_start < drain_timeout()) return;

        ROCP_WARNING << "SPM end timestamp visible but consumer did not drain past end in time; "
                        "forcing ready_signal release";
        release_ready_signals();
        ready_signals_released = true;
    }

    void emit_trimmed_callback(int                            xcc_index,
                               kfd_ioctl_spm_buffer_header*   buf_info,
                               int                            flags,
                               aqlprofile_spm_data_callback_t callback,
                               void*                          userdata)
    {
        size_t     trimmed_offset = 0;
        const bool allow_post_end_segment =
            !post_end_segment_emitted.at(xcc_index).load(std::memory_order_relaxed);
        const size_t trimmed_size = trim_spm_segments(*desc,
                                                      (void*) (buf_info + 1),
                                                      buf_info->bytes_copied,
                                                      controls ? controls[xcc_index].begin_ts : 0,
                                                      controls ? controls[xcc_index].end_ts : 0,
                                                      allow_post_end_segment,
                                                      &trimmed_offset);

        if(trimmed_size == 0) return;

        if(controls && controls[xcc_index].end_ts > controls[xcc_index].begin_ts)
        {
            const auto seg_size = (desc->global_num_line + desc->se_num_line * desc->num_se) * 32;
            if(seg_size > 0)
            {
                auto* trimmed_base = static_cast<uint8_t*>((void*) (buf_info + 1)) + trimmed_offset;
                const auto* last_segment   = trimmed_base + trimmed_size - seg_size;
                const auto  last_timestamp = *reinterpret_cast<const uint64_t*>(last_segment);
                if(last_timestamp > controls[xcc_index].end_ts)
                    post_end_segment_emitted.at(xcc_index).store(true, std::memory_order_relaxed);
            }
        }

        callback(xcc_index,
                 static_cast<uint8_t*>((void*) (buf_info + 1)) + trimmed_offset,
                 trimmed_size,
                 flags,
                 userdata);
    }

    void store_consumer_last_timestamp(int xcc_index, uint64_t timestamp)
    {
        consumer_last_ts.at(xcc_index).store(timestamp, std::memory_order_release);
    }

private:
    SpmBufferDesc*                        desc{nullptr};
    SpmControl*                           controls{nullptr};
    bool                                  wait_mode{false};
    std::array<std::atomic<uint64_t>, 8>  consumer_last_ts{};
    std::array<std::atomic<bool>, 8>      post_end_segment_emitted{};
    std::chrono::steady_clock::time_point end_ts_visible_start{};
    bool                                  ready_signals_released{false};
    std::array<uint64_t, 8>               last_begin_ts{};
};

uint64_t
decode_segment_timestamp(const SpmBufferDesc& desc, const void* spm_data, size_t size)
{
    if(size == 0 || spm_data == nullptr) return 0;

    const auto seg_size = (desc.global_num_line + desc.se_num_line * desc.num_se) * 32;
    if(seg_size == 0 || size < seg_size) return 0;

    const auto* last_segment = static_cast<const uint8_t*>(spm_data) + size - seg_size;
    return *reinterpret_cast<const uint64_t*>(last_segment);
}

bool
has_drained_past_end_timestamps(uint32_t                       num_xcc,
                                const SpmControl*              controls,
                                const std::array<uint64_t, 8>& consumer_last_ts)
{
    if(num_xcc == 0) return true;
    if(controls == nullptr) return true;

    for(uint32_t xcc_index = 0; xcc_index < num_xcc; ++xcc_index)
    {
        const auto begin_ts = controls[xcc_index].begin_ts;
        const auto end_ts   = controls[xcc_index].end_ts;
        if(end_ts <= begin_ts) continue;
        if(consumer_last_ts.at(xcc_index) <= end_ts) return false;
    }
    return true;
}

bool
has_new_visible_begin_timestamp(uint32_t                       num_xcc,
                                const std::array<uint64_t, 8>& current_begin_ts,
                                const std::array<uint64_t, 8>& last_begin_ts)
{
    for(uint32_t xcc_index = 0; xcc_index < num_xcc; ++xcc_index)
    {
        const auto begin_ts = current_begin_ts.at(xcc_index);
        if(begin_ts != 0 && begin_ts != last_begin_ts.at(xcc_index)) return true;
    }

    return false;
}

size_t
trim_spm_segments(const SpmBufferDesc& desc,
                  const void*          spm_data,
                  size_t               size,
                  uint64_t             begin_ts,
                  uint64_t             end_ts,
                  bool                 allow_post_end_segment,
                  size_t*              offset_out)
{
    if(offset_out == nullptr) return size;

    *offset_out = 0;

    if(spm_data == nullptr || size == 0) return size;

    const auto seg_size = (desc.global_num_line + desc.se_num_line * desc.num_se) * 32;
    if(seg_size == 0 || size < seg_size) return size;

    const auto  seg_count = size / seg_size;
    const auto* bytes     = static_cast<const uint8_t*>(spm_data);

    // SPM can start streaming before Begin() has copied out begin_ts. In that transient window,
    // drop the payload instead of treating it as fatal because those samples are still pre-begin.
    if(begin_ts == 0) return 0;

    size_t first_keep = 0;
    while(first_keep < seg_count)
    {
        const auto timestamp = *reinterpret_cast<const uint64_t*>(bytes + first_keep * seg_size);
        if(timestamp >= begin_ts) break;
        ++first_keep;
    }

    size_t last_keep = seg_count;
    if(end_ts > begin_ts)
    {
        for(size_t idx = first_keep; idx < seg_count; ++idx)
        {
            const auto timestamp = *reinterpret_cast<const uint64_t*>(bytes + idx * seg_size);
            if(timestamp > end_ts)
            {
                // Keep the first segment after end_ts because it still carries the
                // final partial interval that crosses the stop boundary.
                last_keep = allow_post_end_segment ? (idx + 1) : idx;
                break;
            }
        }
    }

    if(first_keep >= seg_count || first_keep >= last_keep) return 0;

    *offset_out = first_keep * seg_size;
    return (last_keep - first_keep) * seg_size;
}

inline static hsa_status_t
HsaSpmSetDestBuffer(spm_set_dest_buffer_args& args)
{
    if(args.hsa_agent.handle == 0) throw std::runtime_error("Invalid hsa agent");
    return rocprofiler::aqlprofile::get_amd_ext_table()->hsa_amd_spm_set_dest_buffer_fn(
        args.hsa_agent,
        args.buf_size,
        &args.timeout,
        &args.size_copied,
        args.dest_buf,
        &args.is_data_loss);
}

class ManagerThread
{
public:
    ManagerThread(std::shared_ptr<spm_state_t>   _s,
                  aqlprofile_spm_data_callback_t cb,
                  void*                          userdata)
    : s(_s)
    , agent(_s->hsa_agent)
    {
        if(agent.handle == 0) throw std::runtime_error("Invalid hsa agent");
        s->stop_cons_thread = false;
        s->stop_prod_thread = false;

        status = rocprofiler::aqlprofile::get_amd_ext_table()->hsa_amd_spm_acquire_fn(s->hsa_agent);
        CHECKHSA(status, return );

        // This non-blocking (timeout = 0) HsaSpmSetDestBuffer() call will clear up all the
        // residual counters from previous SPM runs. Most of the time, nothing will be copied.
        // This call will also trigger KFD to call spm_start() function. We must make sure
        // spm_start() is finished before we give back the control to caller of
        // start_spm_threads().
        spm_set_dest_buffer_args args = *s;
        args.size_copied              = 0;
        args.timeout                  = 0;
        if(HsaSpmSetDestBuffer(args) != HSA_STATUS_SUCCESS)
            throw std::runtime_error("hsa_amd_spm_set_dest_buffer() init error");

        producer_thread = std::thread(producer, s);
        consumer_thread = std::thread(consumer, s, cb, userdata);
    }

    ~ManagerThread()
    {
        s->stop_prod_thread.store(true);

        if(producer_thread.joinable()) producer_thread.join();
        if(consumer_thread.joinable()) consumer_thread.join();

        rocprofiler::aqlprofile::get_amd_ext_table()->hsa_amd_spm_release_fn(this->agent);
    }

    hsa_status_t status = HSA_STATUS_ERROR;

private:
    std::thread                  producer_thread{};
    std::thread                  consumer_thread{};
    std::shared_ptr<spm_state_t> s{nullptr};

    hsa_agent_t agent;
};

namespace aqlprofile
{
namespace spm
{
bool
is_virtualization_enabled()
{
    // Check if GPU virtualization (SR-IOV) is enabled by looking for virtual function indicators
    //
    // In SR-IOV GPU virtualization:
    // - Physical Function (PF): The actual GPU hardware device
    // - Virtual Function (VF): Virtualized GPU instances derived from the PF
    //
    // The /sys/class/drm/card*/device/physfn symlink exists ONLY on VF devices
    // and points back to their corresponding PF device. If this link exists,
    // the GPU is running as a virtual function (virtualization enabled).

    try
    {
        for(const auto& entry : std::filesystem::directory_iterator("/sys/class/drm"))
        {
            if(entry.path().filename().string().substr(0, 4) == "card" &&
               std::filesystem::exists(entry.path() / "device" / "physfn"))
            {
                return true;
            }
        }
    } catch(...)
    {
        // If filesystem access fails, assume no virtualization; fall-through
    }
    return false;
}

bool
is_agent_supported_for_spm(const AgentInfo* agentInfo)
{
    // Check value, not just presence (must be non-empty and non-zero to override)
    auto env_val = rocprofiler::common::get_env_optional("AQLPROFILE_SPM_OVERRIDE_AGENT_CHECK");
    if(env_val && !env_val->empty() && env_val->front() != '0') return true;

    // if the device is gfx90a, then spm is not supported
    if(strncmp(agentInfo->gfxip, "gfx90a", 6) == 0)
    {
        AQL_INFO << "Streaming Performance Monitor (SPM) is not supported on gfx90a devices";
        return false;
    }
    else if(strncmp(agentInfo->gfxip, "gfx942", 6) == 0)
    {
        // if the device is gfx942, check if virtualization is enabled
        if(is_virtualization_enabled())
        {
            AQL_INFO << "Streaming Performance Monitor (SPM) is not supported on gfx942 devices "
                        "when GPU virtualization (SR-IOV) is enabled";
            return false;
        }
    }
    return true;
}

std::vector<aqlprofile_spm_parameter_t> default_spm_params = {
    {AQLPROFILE_SPM_PARAMETER_TYPE_BUFFER_SIZE, 1 << 26},      // 64MB
    {AQLPROFILE_SPM_PARAMETER_TYPE_SAMPLE_INTERVAL, 1 << 13},  // 4us
    {AQLPROFILE_SPM_PARAMETER_TYPE_TIMEOUT, 0},                // 0ms
    {AQLPROFILE_SPM_PARAMETER_TYPE_SAMPLE_MODE, AQLPROFILE_SPM_PARAMETER_SAMPLE_MODE_SCLK}};
static_assert(AQLPROFILE_SPM_PARAMETER_TYPE_LAST == 4 && "Dont forget to add default param!");

static bool
resolve_spm_depth(aql_profile::Pm4Factory*      pm4_factory,
                  const aqlprofile_pmc_event_t& event,
                  aqlprofile_spm_depth_t*       resolved_depth = nullptr)
{
    const auto depth_name = [](aqlprofile_spm_depth_t depth) {
        switch(depth)
        {
            case AQLPROFILE_SPM_DEPTH_NONE: return "default";
            case AQLPROFILE_SPM_DEPTH_16_BITS: return "16-bit";
            case AQLPROFILE_SPM_DEPTH_32_BITS: return "32-bit";
            default: return "unknown";
        }
    };

    // SPM counter allocation does not place SP events on the SP-capable SQ counters.
    if(pm4_factory->IsSqSpEvent(event)) return false;

    const auto requested_depth = static_cast<aqlprofile_spm_depth_t>(event.flags.spm_flags.depth);
    const bool is_gfx9_sq      = (pm4_factory->GetGpuId() <= aql_profile::GFX10_GPU_ID &&
                             event.block_name == HSA_VEN_AMD_AQLPROFILE_BLOCK_NAME_SQ);
    const bool is_gfx12_sqc =
        (pm4_factory->GetGpuId() > aql_profile::GFX10_GPU_ID &&
         pm4_factory->GetBlockInfo(event.block_name)->attr & CounterBlockSqAttr &&
         event.block_name !=
             static_cast<hsa_ven_amd_aqlprofile_block_name_t>(AQLPROFILE_BLOCK_NAME_SQG));
    const bool is_gfx12_sqg           = (pm4_factory->GetGpuId() > aql_profile::GFX10_GPU_ID &&
                               event.block_name == static_cast<hsa_ven_amd_aqlprofile_block_name_t>(
                                                       AQLPROFILE_BLOCK_NAME_SQG));
    const bool requires_32bit_default = is_gfx9_sq || is_gfx12_sqg;

    if(requested_depth == AQLPROFILE_SPM_DEPTH_NONE)
    {
        if(resolved_depth)
            *resolved_depth = requires_32bit_default ? AQLPROFILE_SPM_DEPTH_32_BITS
                                                     : AQLPROFILE_SPM_DEPTH_16_BITS;
        return true;
    }

    if(requested_depth != AQLPROFILE_SPM_DEPTH_16_BITS &&
       requested_depth != AQLPROFILE_SPM_DEPTH_32_BITS)
    {
        WARN_LOGGING("unsupported explicit SPM depth {} requested",
                     static_cast<int>(requested_depth));
        return false;
    }

    if(is_gfx12_sqc && requested_depth == AQLPROFILE_SPM_DEPTH_32_BITS &&
       !pm4_factory->SpmSq32BitEnabled())
    {
        WARN_LOGGING("gfx12 SQ/SP 32-bit SPM depth is disabled, but {} was requested",
                     depth_name(requested_depth));
        return false;
    }

    if(requires_32bit_default && requested_depth != AQLPROFILE_SPM_DEPTH_32_BITS)
    {
        WARN_LOGGING("{} requires 32-bit SPM depth, but {} was requested",
                     (is_gfx9_sq ? "gfx9 SQ" : "gfx12 SQG"),
                     depth_name(requested_depth));
        return false;
    }

    if(resolved_depth) *resolved_depth = requested_depth;
    return true;
}

static uint32_t
normalize_spm_sample_interval(aql_profile::Pm4Factory* pm4_factory, uint64_t requested)
{
    if(requested == 0 || requested > 0x10000) throw HSA_STATUS_ERROR_INVALID_ARGUMENT;

    if(pm4_factory->GetGpuId() <= aql_profile::GFX10_GPU_ID)
        return static_cast<uint32_t>((requested + 16) & ~31ull);

    return static_cast<uint32_t>(requested);
}

static std::vector<aqlprofile_spm_available_configuration_t>
get_spm_available_configurations(aql_profile::Pm4Factory* pm4_factory)
{
    auto add_interval_mode = [](std::vector<aqlprofile_spm_available_configuration_t>& configs,
                                uint64_t                                               min_interval,
                                uint64_t                                               max_interval,
                                aqlprofile_spm_parameter_interval_mode_t               mode) {
        auto& interval_config                 = configs.emplace_back();
        interval_config.type                  = AQLPROFILE_SPM_PARAMETER_TYPE_SAMPLE_INTERVAL;
        interval_config.interval.min_interval = min_interval;
        interval_config.interval.max_interval = max_interval;
        interval_config.interval.mode         = mode;
    };

    auto configs = std::vector<aqlprofile_spm_available_configuration_t>{};

    if(pm4_factory->GetGpuId() <= aql_profile::GFX10_GPU_ID)
    {
        add_interval_mode(configs,
                          32,            // Minimum is 32 clocks by HW design.
                          0x10000 - 32,  // Maximum value by HW design. Must be multiples of 32.
                          AQLPROFILE_SPM_PARAMETER_SAMPLE_MODE_SCLK);
    }
    else
    {
        add_interval_mode(configs, 1, 0x10000, AQLPROFILE_SPM_PARAMETER_SAMPLE_MODE_SCLK);
        add_interval_mode(configs, 1, 0x10000, AQLPROFILE_SPM_PARAMETER_SAMPLE_MODE_REFCLK);
    }

    return configs;
}

counter_des_t
GetCounter(aql_profile::Pm4Factory* pm4_factory, const aqlprofile_pmc_event_t& event)
{
    const GpuBlockInfo* block_info = pm4_factory->GetBlockInfo(event.block_name);
    const block_des_t   block_des  = {block_info->id, event.block_index};

    // Preserve current behavior, but make it obvious when callers enter paths
    // we have intentionally not validated yet.
    if(int(event.block_name) == AQLPROFILE_BLOCK_NAME_SP)
        WARN_LOGGING("SP block used in SPM path without explicit validation coverage yet");

    const bool is_sq_accum_counter =
        event.flags.raw && (block_info->attr & CounterBlockSqAttr) &&
        event.block_name !=
            static_cast<hsa_ven_amd_aqlprofile_block_name_t>(AQLPROFILE_BLOCK_NAME_SQG) &&
        event.flags.sq_flags.accum != 0;
    const bool is_sqg_accum_counter =
        event.flags.raw &&
        event.block_name ==
            static_cast<hsa_ven_amd_aqlprofile_block_name_t>(AQLPROFILE_BLOCK_NAME_SQG) &&
        event.flags.sq_flags.accum != 0;
    if(is_sq_accum_counter || is_sqg_accum_counter)
        WARN_LOGGING(
            "ACCUM_PREV counter used in SPM path without explicit validation coverage yet");

    aqlprofile_spm_depth_t resolved_depth = AQLPROFILE_SPM_DEPTH_NONE;
    if(!resolve_spm_depth(pm4_factory, event, &resolved_depth))
        throw HSA_STATUS_ERROR_INVALID_ARGUMENT;

    return {event.event_id, 0, block_des, block_info, resolved_depth};
}

struct spm_counter_des_t
{
    uint32_t index    = 0;  // in 16bit
    bool     is_32bit = false;
};

void
AllocateCounter(counter_des_t&                                          counter_des,
                aql_profile::Pm4Factory*                                pm4_factory,
                std::map<block_des_t, spm_counter_des_t, lt_block_des>& index_map)
{
    const auto block_info = counter_des.block_info;
    const auto block_des  = counter_des.block_des;
    const auto is_32bit   = counter_des.spm_depth == AQLPROFILE_SPM_DEPTH_32_BITS;
    const auto is_sqc_even_mirror =
        (pm4_factory->GetGpuId() > aql_profile::GFX10_GPU_ID &&
         (block_info->attr & CounterBlockSqAttr) &&
         block_des.id != static_cast<uint32_t>(AQLPROFILE_BLOCK_NAME_SQG));
    const auto is_gfx12_sqc = (pm4_factory->GetGpuId() > aql_profile::GFX10_GPU_ID &&
                               block_des.id == HSA_VEN_AMD_AQLPROFILE_BLOCK_NAME_SQ);
    const auto is_odd_only_sqattr_16bit =
        (is_sqc_even_mirror && !is_32bit && !pm4_factory->SpmSqEvenLaneEnabled());
    const auto ret            = index_map.insert({block_des, {0, is_32bit}});
    auto       reg_index      = ret.first->second.index;
    const auto is_first_16bit = !is_32bit && ret.first->second.is_32bit;

    ret.first->second.is_32bit = is_32bit;

    if(is_first_16bit && !is_gfx12_sqc && (reg_index % 4))
        reg_index = ret.first->second.index = (ret.first->second.index + 3) & ~3;

    if(block_info->spm_counter_count == 0)
        throw std::runtime_error(std::string("SPM not supported for block ") + block_info->name);

    if(reg_index >= block_info->spm_counter_count)
        throw std::runtime_error(
            std::string("Event is out of block counter registers number limit for ") +
            block_info->name);

    counter_des.index = reg_index;

    ret.first->second.index += is_odd_only_sqattr_16bit ? 2 : 1;

    if(is_32bit) ret.first->second.index++;
}

pm4_builder::counters_vector
CountersVec(const aqlprofile_pmc_event_t* events,
            size_t                        num_events,
            aql_profile::Pm4Factory*      pm4_factory)
{
    pm4_builder::counters_vector                           vec;
    std::map<block_des_t, spm_counter_des_t, lt_block_des> index_map;
    const uint32_t shader_arrays_per_se = pm4_factory->GetShaderArraysNumber();
    const uint32_t wgps_per_sa          = pm4_factory->GetNumWGPs();
    vec.set_original_event_count(num_events);

    for(size_t i = 0; i < num_events; i++)
        vec.push_back(GetCounter(pm4_factory, events[i]));

    for(size_t i = 0; i < num_events; i++)
    {
        const auto&         event      = events[i];
        const GpuBlockInfo* block_info = pm4_factory->GetBlockInfo(event.block_name);
        const uint32_t      sa_count =
            (block_info->attr & CounterBlockSaAttr) ? shader_arrays_per_se : 1;
        const uint32_t wgp_count = (block_info->attr & CounterBlockWgpAttr) ? wgps_per_sa : 1;
        if((sa_count == 1) && (wgp_count == 1)) continue;

        for(uint32_t sa = 0; sa < sa_count; ++sa)
        {
            for(uint32_t wgp = 0; wgp < wgp_count; ++wgp)
            {
                if((sa == 0) && (wgp == 0)) continue;

                auto expanded_event = event;
                expanded_event.block_index =
                    pm4_factory->EncodeSpmBlockIndex(event.block_index, sa, wgp);
                vec.push_back(GetCounter(pm4_factory, expanded_event));
            }
        }
    }

    static aqlprofile_spm_depth_t depth[] = {AQLPROFILE_SPM_DEPTH_32_BITS,
                                             AQLPROFILE_SPM_DEPTH_16_BITS};
    for(uint32_t n = 0; n < 2; n++)
    {
        for(uint32_t index = 0; index < vec.size(); ++index)
        {
            auto& counter_des = vec[index];
            if(counter_des.spm_depth != depth[n]) continue;
            AllocateCounter(counter_des, pm4_factory, index_map);
        }
    }

    return vec;
}

class SpmStateMap
{
public:
    std::shared_ptr<spm_state_t> query(aqlprofile_handle_t handle)
    {
        auto lock = std::shared_lock{mut};
        auto it   = map.find(handle);
        if(it != map.end()) return it->second;
        return nullptr;
    }
    void insert(aqlprofile_handle_t handle, std::shared_ptr<spm_state_t> state)
    {
        auto lock = std::unique_lock{mut};
        map.emplace(handle, std::move(state));
    }
    void remove(aqlprofile_handle_t handle)
    {
        auto lock = std::unique_lock{mut};
        try
        {
            map.at(handle)->manager_thread = nullptr;
            map.at(handle)->memory         = nullptr;
            map.erase(handle);
        } catch(...)
        {}
    }
    bool setthread(aqlprofile_handle_t handle, std::unique_ptr<ManagerThread>&& thread)
    {
        auto lock       = std::unique_lock{mut};
        bool bret       = threads.find(handle) != threads.end();
        threads[handle] = std::move(thread);
        return bret;
    }

private:
    std::shared_mutex                                             mut;
    std::map<aqlprofile_handle_t, std::shared_ptr<spm_state_t>>   map{};
    std::map<aqlprofile_handle_t, std::unique_ptr<ManagerThread>> threads{};
};

// Lazy-init via rocprofiler::common::static_object; destroyed in destroy_static_objects() at exit.
SpmStateMap*
spm_state_map()
{
    static auto*& _v = rocprofiler::common::static_object<SpmStateMap>::construct();
    return _v;
}

hsa_status_t
_internal_aqlprofile_spm_create_packets(aqlprofile_handle_t*          handle,
                                        aqlprofile_spm_buffer_desc_t* out_desc,
                                        aqlprofile_spm_aql_packets_t* packets,
                                        aqlprofile_spm_profile_t      profile,
                                        size_t                        flags)
{
    if(!is_agent_supported_for_spm(aql_profile::GetAgentInfo(profile.aql_agent)))
        return HSA_STATUS_ERROR_INVALID_AGENT;

    auto s       = std::make_shared<spm_state_t>();
    s->aql_agent = profile.aql_agent;
    s->hsa_agent = profile.hsa_agent;

    auto& params = s->parameters;
    for(auto& p : default_spm_params)
        params.at(p.type) = p.value;  // Set default params

    try
    {
        for(size_t i = 0; i < profile.parameter_count; i++)
            params.at(profile.parameters[i].type) = profile.parameters[i].value;
    } catch(...)
    {
        return HSA_STATUS_ERROR_INVALID_ARGUMENT;
    }

    s->memory    = std::make_unique<SPMMemoryManager>(profile.aql_agent,
                                                   profile.hsa_agent,
                                                   profile.alloc_cb,
                                                   profile.dealloc_cb,
                                                   profile.userdata);
    auto& memory = s->memory;

    try
    {
        memory->CreateOutputBuf(params.at(AQLPROFILE_SPM_PARAMETER_TYPE_BUFFER_SIZE) +
                                SPM_DESC_SIZE);
    } catch(...)
    {
        return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
    }

    {
        aql_profile::Pm4Factory* pm4_factory = nullptr;
        try
        {
            pm4_factory = aql_profile::Pm4Factory::Create(profile.aql_agent);
            if(!pm4_factory) throw std::exception();
        } catch(...)
        {
            return HSA_STATUS_ERROR_INVALID_AGENT;
        }

        const pm4_builder::counters_vector countersVec =
            CountersVec(profile.events, profile.event_count, pm4_factory);
        if(countersVec.size() > SPM_COUNTER_MAP_CAPACITY) return HSA_STATUS_ERROR_OUT_OF_RESOURCES;

        pm4_builder::TraceConfig& trace_config = memory->config;

        trace_config.spm_has_core1 = (pm4_factory->GetGpuId() == aql_profile::MI100_GPU_ID) ||
                                     (pm4_factory->GetGpuId() == aql_profile::MI200_GPU_ID);
        trace_config.spm_force_sample_before_stop =
            pm4_factory->GetGpuId() >= aql_profile::GFX11_GPU_ID;
        trace_config.spm_enable_sq_32bit     = pm4_factory->SpmSq32BitEnabled();
        trace_config.spm_enable_sq_even_lane = pm4_factory->SpmSqEvenLaneEnabled();
        trace_config.spm_sample_delay_max    = pm4_factory->GetSpmSampleDelayMax();
        trace_config.sampleRate              = normalize_spm_sample_interval(
            pm4_factory, s->parameters.at(AQLPROFILE_SPM_PARAMETER_TYPE_SAMPLE_INTERVAL));
        if(trace_config.sampleRate == 0) return HSA_STATUS_ERROR_INVALID_ARGUMENT;

        const uint32_t sample_mode = s->parameters.at(AQLPROFILE_SPM_PARAMETER_TYPE_SAMPLE_MODE);
        if(sample_mode != AQLPROFILE_SPM_PARAMETER_SAMPLE_MODE_SCLK &&
           sample_mode != AQLPROFILE_SPM_PARAMETER_SAMPLE_MODE_REFCLK)
            return HSA_STATUS_ERROR_INVALID_ARGUMENT;
        if(sample_mode == AQLPROFILE_SPM_PARAMETER_SAMPLE_MODE_REFCLK &&
           pm4_factory->GetGpuId() < aql_profile::GFX12_GPU_ID)
            return HSA_STATUS_ERROR_INVALID_ARGUMENT;
        trace_config.spm_sample_interval_type =
            (sample_mode == AQLPROFILE_SPM_PARAMETER_SAMPLE_MODE_REFCLK) ? 1u : 0u;

        trace_config.xcc_number = pm4_factory->GetXccNumber();
        trace_config.se_number  = pm4_factory->GetShaderEnginesNumber() / trace_config.xcc_number;
        trace_config.sa_number  = pm4_factory->GetGpuId() >= aql_profile::GFX10_GPU_ID
                                      ? pm4_factory->GetShaderArraysNumber()
                                      : 0;
        trace_config.wgp_per_sa = pm4_factory->GetNumWGPs();
        trace_config.spm_emit_wait_before_stop =
            rocprofiler::common::get_env("AQLPROFILE_SPM_EMIT_WAIT_BEFORE_STOP", true);

        if(trace_config.xcc_number == 0 ||
           trace_config.xcc_number > spm_state_t::max_xcc_capacity())
            return HSA_STATUS_ERROR_INVALID_ARGUMENT;

        trace_config.data_buffer_ptr  = memory->GetOutputBuf();
        trace_config.data_buffer_size = memory->GetOutputBufSize();
        try
        {
            const size_t control_size = sizeof(SpmControl) * trace_config.xcc_number;
            memory->CreateControlBuf(control_size);
            trace_config.control_buffer_ptr  = memory->GetControlBuf<SpmControl>();
            trace_config.control_buffer_size = control_size;
        } catch(...)
        {
            return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
        }

        s->reset_control_state();

        pm4_builder::CmdBuffer start_cmd;
        pm4_builder::CmdBuffer stop_cmd;

        pm4_builder::SpmBuilder* spm_builder = pm4_factory->GetSpmBuilder();
        // Generate commands
        spm_builder->Begin(&start_cmd, &trace_config, countersVec);
        spm_builder->End(&stop_cmd, &trace_config);

        // Copy generated commands
        size_t start_size = aql_profile::CommandBufferMgr::Align(start_cmd.Size());
        size_t stop_size  = aql_profile::CommandBufferMgr::Align(stop_cmd.Size());

        try
        {
            memory->CreateCmdBuf(start_size + stop_size);
        } catch(...)
        {
            return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
        }

        pm4_builder::CmdBuilder* cmd_writer = pm4_factory->GetCmdBuilder();
        uint8_t*                 cmdbuf     = reinterpret_cast<uint8_t*>(memory->GetCmdBuf());

        auto status =
            profile.memcpy_cb(cmdbuf, start_cmd.Data(), start_cmd.Size(), profile.userdata);
        if(status != HSA_STATUS_SUCCESS) return status;
        aql_profile::PopulateAql(cmdbuf, start_cmd.Size(), cmd_writer, &packets->start_packet);
        cmdbuf += start_size;
        status = profile.memcpy_cb(cmdbuf, stop_cmd.Data(), stop_cmd.Size(), profile.userdata);
        if(status != HSA_STATUS_SUCCESS) return status;
        aql_profile::PopulateAql(cmdbuf, stop_cmd.Size(), cmd_writer, &packets->stop_packet);
    }

    s->output_buffer_ptr  = memory->GetOutputBuf();
    s->output_buffer_size = memory->GetOutputBufSize();

    // Populate user output
    handle->handle = memory->GetHandler();
    out_desc->data = memory->GetOutputBuf();
    out_desc->size = SPM_DESC_SIZE;
    spm_state_map()->insert(*handle, s);

    return HSA_STATUS_SUCCESS;
}

}  // namespace spm
}  // namespace aqlprofile

PUBLIC_API hsa_status_t
aqlprofile_spm_create_packets(aqlprofile_handle_t*          handle,
                              aqlprofile_spm_buffer_desc_t* out_desc,
                              aqlprofile_spm_aql_packets_t* packets,
                              aqlprofile_spm_profile_t      profile,
                              size_t                        flags)
{
    try
    {
        return aqlprofile::spm::_internal_aqlprofile_spm_create_packets(
            handle, out_desc, packets, profile, flags);
    } catch(...)
    {
        return HSA_STATUS_ERROR;
    }
    return HSA_STATUS_SUCCESS;
}

PUBLIC_API hsa_status_t
aqlprofile_spm_start(aqlprofile_handle_t            handle,
                     aqlprofile_spm_data_callback_t data_cb,
                     void*                          userdata)
{
    auto s = aqlprofile::spm::spm_state_map()->query(handle);
    if(!s) return HSA_STATUS_ERROR_NOT_INITIALIZED;

    s->reset_control_state();

    // The first page of output_buffer is reserved for SpmBufferDesc
    char*          buf_ptr  = (char*) (s->output_buffer_ptr) + SPM_DESC_SIZE;
    size_t         buf_size = (s->output_buffer_size - SPM_DESC_SIZE) / 3;
    SpmBufferDesc* desc     = (SpmBufferDesc*) s->output_buffer_ptr;
    size_t         seg_size = (desc->global_num_line + desc->se_num_line * desc->num_se) * 32;
    // Align buf_size to the exact multiples of segments, so that every HsaSpmSetDestBuffer
    // will always return complete segments
    if(!desc->num_xcc) desc->num_xcc = 1;

    buf_size /= desc->num_xcc;
    if(seg_size)
    {
        buf_size = (buf_size - sizeof(kfd_ioctl_spm_buffer_header)) / seg_size * seg_size +
                   sizeof(kfd_ioctl_spm_buffer_header);
    }
    buf_size *= desc->num_xcc;

    // Args for hsa_amd_spm_set_dest_buffer
    s->buf_size = buf_size;
    s->timeout  = s->parameters.at(AQLPROFILE_SPM_PARAMETER_TYPE_TIMEOUT);
    s->dest_buf = buf_ptr;

    s->prod_buf     = buf_ptr + buf_size;
    s->cons_buf     = buf_ptr + buf_size * 2;
    s->num_xcc      = desc->num_xcc;
    s->buf_size_xcc = s->buf_size / desc->num_xcc;
    s->configure_runtime_state(desc,
                               s->memory ? s->memory->GetControlBuf<SpmControl>() : nullptr,
                               s->memory && s->memory->config.spm_emit_wait_before_stop);

    if(!s->runtime_state_ready()) return HSA_STATUS_ERROR_NOT_INITIALIZED;

    try
    {
        auto manager = std::make_unique<ManagerThread>(s, data_cb, userdata);

        CHECKHSA(manager->status, return manager->status);
        aqlprofile::spm::spm_state_map()->setthread(handle, std::move(manager));
    } catch(...)
    {
        return HSA_STATUS_ERROR;
    }
    return HSA_STATUS_SUCCESS;
}

PUBLIC_API hsa_status_t
aqlprofile_spm_stop(aqlprofile_handle_t handle)
{
    bool b = aqlprofile::spm::spm_state_map()->setthread(handle, nullptr);
    return b ? HSA_STATUS_SUCCESS : HSA_STATUS_ERROR_NOT_INITIALIZED;
}

PUBLIC_API hsa_status_t
aqlprofile_spm_get_timestamps(aqlprofile_handle_t handle,
                              uint32_t            num_xcc,
                              uint64_t*           begin_ts,
                              uint64_t*           end_ts)
{
    if(begin_ts == nullptr || end_ts == nullptr) return HSA_STATUS_ERROR_INVALID_ARGUMENT;

    auto s = aqlprofile::spm::spm_state_map()->query(handle);
    if(!s) return HSA_STATUS_ERROR_NOT_INITIALIZED;

    if(s->num_xcc == 0) return HSA_STATUS_ERROR_NOT_INITIALIZED;

    const auto* controls = s->memory ? s->memory->GetControlBuf<SpmControl>() : nullptr;
    if(controls == nullptr) return HSA_STATUS_ERROR_NOT_INITIALIZED;

    const auto available_xcc = s->num_xcc;
    if(num_xcc != available_xcc) return HSA_STATUS_ERROR_INVALID_ARGUMENT;

    bool ready = true;
    for(uint32_t xcc = 0; xcc < available_xcc; ++xcc)
    {
        begin_ts[xcc] = controls[xcc].begin_ts;
        end_ts[xcc]   = controls[xcc].end_ts;
        ready &= (begin_ts[xcc] != 0 && end_ts[xcc] != 0);
    }

    return ready ? HSA_STATUS_SUCCESS : HSA_STATUS_ERROR_INVALID_RUNTIME_STATE;
}

PUBLIC_API void
aqlprofile_spm_delete_packets(aqlprofile_handle_t handle)
{
    if(auto* map = rocprofiler::common::static_object<aqlprofile::spm::SpmStateMap>::get())
        map->remove(handle);
}

struct consumer_thread_handle_t
{
    consumer_thread_handle_t(std::shared_ptr<spm_state_t> _s)
    : s(std::move(_s)){};
    ~consumer_thread_handle_t()
    {
        s->release_ready_signals();
        std::unique_lock<std::mutex> lock(s->work_mutex);
        s->stop_cons_thread = true;
        s->work_cond.notify_one();
    }
    void notify()
    {
        s->data_ready = true;
        s->work_cond.notify_one();
    }
    std::shared_ptr<spm_state_t> s;
};

static void
producer(std::shared_ptr<spm_state_t> s)
{
    hsa_status_t             status = HSA_STATUS_SUCCESS;
    spm_set_dest_buffer_args args   = *s;

    consumer_thread_handle_t consumer_handle(s);

    args.timeout = s->timeout;
    while(true)
    {
        args.size_copied = 0;
        args.dest_buf    = s->prod_buf;

        if(HsaSpmSetDestBuffer(args) != HSA_STATUS_SUCCESS)
        {
            std::unique_lock<std::mutex> lock(s->work_mutex);
            std::cerr << "hsa_amd_spm_set_dest_buffer() error" << std::endl;
            s->size_copied = 0;
            consumer_handle.notify();
            return;
        }

        s->check_timeout();

        {
            std::unique_lock<std::mutex> lock(s->work_mutex);

            // Wait until consumer has finished reading cons_buf
            // before rotating, so we don't overwrite data it is still processing.
            s->work_cond.wait(lock, [&s]() { return s->cons_buf_free || s->stop_cons_thread; });

            s->dest_buf = s->prod_buf.exchange(s->cons_buf.exchange(s->dest_buf));

            // In the initial XCC SPM design, 'size_copied' and 'is_data_loss' are stored in
            // kfd_ioctl_spm_buffer_header. They are no longer stored in kfd_ioctl_spm_args.
            // But we still need accumulated version for some quick checks and KFD will add
            // them back to kfd_ioctl_spm_args.
            // This is only a temporary patch as KFD will fix this in ROCm 6.5
            char* base      = (char*) s->cons_buf.load();
            s->size_copied  = 0;
            s->is_data_loss = false;
            for(int i = 0; i < s->num_xcc; i++)
            {
                auto buf_info = (kfd_ioctl_spm_buffer_header*) base;
                s->size_copied += buf_info->bytes_copied;
                s->is_data_loss |= buf_info->has_data_loss;
                base += s->buf_size_xcc;
            }
            s->signal_data_loss.fetch_or(s->is_data_loss);

            s->cons_buf_free = false;
            consumer_handle.notify();
        }

        if(s->stop_prod_thread) break;
        if(s->stop_cons_thread) break;
    }
}

static void
consumer(std::shared_ptr<spm_state_t> s, aqlprofile_spm_data_callback_t callback, void* userdata)
{
    while(true)
    {
        std::unique_lock<std::mutex> lock(s->work_mutex);
        // Wait for data or producer shutdown; do not wait on data_ready alone (see spm_data.cpp).
        s->work_cond.wait(lock, [&s]() { return s->data_ready || s->stop_cons_thread; });
        // Producer destructor set stop_cons_thread; exit without processing stale work.
        if(!s->data_ready) return;
        s->data_ready = false;

        char* base  = (char*) s->cons_buf.load();
        int   flags = s->signal_data_loss.exchange(0) << AQLPROFILE_SPM_DATA_FLAGS_DATA_LOSS;

        lock.unlock();

        for(int i = 0; i < s->num_xcc; i++)
        {
            auto buf_info = (kfd_ioctl_spm_buffer_header*) base;
            if(buf_info->bytes_copied)
            {
                const auto timestamp = decode_segment_timestamp(
                    *reinterpret_cast<SpmBufferDesc*>(s->output_buffer_ptr),
                    (void*) (buf_info + 1),
                    buf_info->bytes_copied);
                if(i < static_cast<int>(s->num_xcc))
                {
                    s->store_consumer_last_timestamp(i, timestamp);
                    s->release_ready_signal_if_past_end(i, timestamp);
                }

                s->emit_trimmed_callback(i, buf_info, flags, callback, userdata);
            }

            base += s->buf_size_xcc;
        }

        // Signal producer that cons_buf is now free for rotation
        {
            std::lock_guard<std::mutex> lk(s->work_mutex);
            s->cons_buf_free = true;
        }
        s->work_cond.notify_one();
    }
}

PUBLIC_API bool
aqlprofile_spm_is_event_supported(aqlprofile_agent_handle_t agent, aqlprofile_pmc_event_t event)
{
    aql_profile::Pm4Factory* pm4_factory = nullptr;
    try
    {
        pm4_factory = aql_profile::Pm4Factory::Create(agent);
        if(!pm4_factory) return false;
    } catch(...)
    {
        return false;
    }

    const auto gpu_id = pm4_factory->GetGpuId();
    // gfx1200 and gfx1201 share GFX12_GPU_ID. gfx1250 is MI450_GPU_ID.
    if(gpu_id < aql_profile::MI200_GPU_ID ||
       (gpu_id > aql_profile::MI350_GPU_ID && gpu_id != aql_profile::GFX12_GPU_ID &&
        gpu_id != aql_profile::MI450_GPU_ID))
        return false;

    const GpuBlockInfo* block_info = pm4_factory->GetBlockInfo(event.block_name);
    if(!block_info || block_info->spm_counter_count == 0) return false;

    return aqlprofile::spm::resolve_spm_depth(pm4_factory, event);
}

PUBLIC_API hsa_status_t
aqlprofile_spm_query_agent_configurations(aqlprofile_agent_handle_t                    agent,
                                          aqlprofile_spm_available_configurations_cb_t cb,
                                          void*                                        userdata)
{
    if(!cb) return HSA_STATUS_ERROR_INVALID_ARGUMENT;

    aql_profile::Pm4Factory* pm4_factory = nullptr;
    try
    {
        pm4_factory = aql_profile::Pm4Factory::Create(agent);
        if(!pm4_factory) return HSA_STATUS_ERROR_INVALID_AGENT;
    } catch(...)
    {
        return HSA_STATUS_ERROR_INVALID_AGENT;
    }

    if(!aqlprofile::spm::is_agent_supported_for_spm(aql_profile::GetAgentInfo(agent)))
        return HSA_STATUS_ERROR_INVALID_AGENT;

    auto configs = aqlprofile::spm::get_spm_available_configurations(pm4_factory);

    return cb(configs.data(), configs.size(), userdata);
}
