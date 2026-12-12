// MIT License
//
// Copyright (c) 2023-2026 Advanced Micro Devices, Inc. All rights reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#ifndef _GNU_SOURCE
#    define _GNU_SOURCE 1  // for RTLD_NEXT
#endif

#include "lib/rocprofiler-sdk/ompt/ompt.hpp"
#include "lib/common/logging.hpp"
#include "lib/common/static_object.hpp"
#include "lib/rocprofiler-sdk/ompt/details/format.hpp"  // NOLINT(unused-includes)
#include "lib/rocprofiler-sdk/registration.hpp"
#include "lib/rocprofiler-sdk/runtime_initialization.hpp"

#include <rocprofiler-sdk/fwd.h>
#include <rocprofiler-sdk/ompt.h>
#include <rocprofiler-sdk/ompt/api_args.h>
#include <rocprofiler-sdk/ompt/omp-tools.h>

#include <dlfcn.h>
#include <fmt/format.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace rocprofiler
{
namespace ompt
{
namespace
{
ompt_start_tool_result_t*
get_start_tool_result()
{
    static auto*& obj = common::static_object<ompt_start_tool_result_t>::construct();
    return obj;
}

namespace
{
// These three values are atomic because they are written by the OMPT runtime tool
// entry points (which the OpenMP runtime invokes on its own threads during startup/
// shutdown) and read concurrently by the public query APIs that any user thread may
// call:
//   - init_status:       written in initialize() (-1 on entry, 1 once callbacks are
//                        registered); read in rocprofiler_ompt_is_initialized() and in
//                        rocprofiler_ompt_start_tool() (to reject double-initialization).
//   - fini_status:       written in finalize() (-1 on entry, 1 when done); read in
//                        rocprofiler_ompt_is_finalized().
//   - omp_version_value: written in rocprofiler_ompt_start_tool(); read in initialize()
//                        (forwarded to runtime_init::initialize), which can run on a
//                        different thread than start_tool.
// Using atomics prevents a data race between those writers and readers.
auto                                  init_status            = std::atomic<int>{0};
auto                                  fini_status            = std::atomic<int>{0};
auto                                  omp_version_value      = std::atomic<uint64_t>{0};
ompt_finalize_tool_t                  tool_finalize          = nullptr;
ompt_set_callback_t                   set_callback           = nullptr;
rocprofiler_ompt_callback_functions_t ompt_callback_table    = {};
ompt_get_thread_data_t                real_get_thread_data   = nullptr;
ompt_get_parallel_info_t              real_get_parallel_info = nullptr;
ompt_get_task_info_t                  real_get_task_info     = nullptr;
ompt_get_target_info_t                real_get_target_info   = nullptr;
}  // namespace

void
set_ompt_callbacks()
{
    // set all the ompt callbacks that might be used

    auto cb = [](const char* cbname, ompt_callback_t* cbf, int cbnum) {
        ompt_set_result_t result = set_callback(static_cast<ompt_callbacks_t>(cbnum), *cbf);
        ROCP_WARNING_IF(result != ompt_set_always)
            << "rocprofiler-sdk OpenMP tools set_callback returned " << result
            << fmt::format(" (set result = {})", result) << " for " << cbname << " (id=" << cbnum
            << ")";
    };
    ompt::update_table(cb);
    ompt::update_callback(ompt_callback_table);
}

// proxies for some entry points that use ompt_data_t *
ompt_data_t*
proxy_get_thread_data()
{
    ompt_data_t* real = real_get_thread_data();
    auto*        ret  = ompt::proxy_data_ptr(real);
    return ret;
}

int
proxy_get_parallel_info(int ancestor_level, ompt_data_t** parallel_data, int* team_size)
{
    ompt_data_t* tdata;
    int          tteam_size;
    int          ret = real_get_parallel_info(ancestor_level, &tdata, &tteam_size);
    if(ret != 2) return ret;
    if(team_size != nullptr) *team_size = tteam_size;
    if(parallel_data != nullptr) *parallel_data = ompt::proxy_data_ptr(tdata);
    return ret;
}

int
proxy_get_task_info(int            ancestor_level,
                    int*           flags,
                    ompt_data_t**  task_data,
                    ompt_frame_t** task_frame,
                    ompt_data_t**  parallel_data,
                    int*           thread_num)
{
    int           tflags, tthread_num;
    ompt_data_t * ttask_data, *tparallel_data;
    ompt_frame_t* ttask_frame;
    int           ret = real_get_task_info(
        ancestor_level, &tflags, &ttask_data, &ttask_frame, &tparallel_data, &tthread_num);
    if(ret != 2) return ret;
    if(flags != nullptr) *flags = tflags;
    if(task_data != nullptr) *task_data = ompt::proxy_data_ptr(ttask_data);
    if(task_frame != nullptr) *task_frame = ttask_frame;
    if(parallel_data != nullptr) *parallel_data = ompt::proxy_data_ptr(tparallel_data);
    if(thread_num != nullptr) *thread_num = tthread_num;
    return ret;
}

int
proxy_get_target_info(uint64_t* device_num, ompt_id_t* target_id, ompt_id_t* host_op_id)
{
    uint64_t  tdevice_num;
    ompt_id_t ttarget_id, thost_op_id;
    int       ret = real_get_target_info(&tdevice_num, &ttarget_id, &thost_op_id);
    if(ret != 1) return ret;
    if(device_num != nullptr) *device_num = tdevice_num;
    if(target_id != nullptr) *target_id = ttarget_id;
    if(host_op_id != nullptr) *host_op_id = thost_op_id;
    return ret;
}

#define SETCB(name)                                                                                \
    ompt_callback_table.ompt_##name = reinterpret_cast<ompt_##name##_t>(lookup("ompt_" #name));    \
    LOG_IF(FATAL, ompt_callback_table.ompt_##name == nullptr)                                      \
        << "rocprofiler-sdk OMPT cannot find "                                                     \
           "ompt_" #name

#define PROXYCB(name)                                                                              \
    SETCB(name);                                                                                   \
    real_##name                     = ompt_callback_table.ompt_##name;                             \
    ompt_callback_table.ompt_##name = proxy_##name

int
initialize(ompt_function_lookup_t lookup, int /*initial_device_num*/, ompt_data_t* /*tool_data*/)
{
    init_status.store(-1);

    tool_finalize = static_cast<ompt_finalize_tool_t>(lookup("ompt_finalize_tool"));
    LOG_IF(FATAL, tool_finalize == nullptr)
        << "rocprofiler-sdk OMPT cannot find ompt_finalize_tool";

    set_callback = reinterpret_cast<ompt_set_callback_t>(lookup("ompt_set_callback"));
    LOG_IF(FATAL, set_callback == nullptr) << "rocprofiler-sdk OMPT cannot find ompt_set_callback";

    SETCB(enumerate_states);
    SETCB(enumerate_mutex_impls);
    PROXYCB(get_thread_data);  // <- need proxy
    SETCB(get_num_places);
    SETCB(get_place_proc_ids);
    SETCB(get_place_num);
    SETCB(get_partition_place_nums);
    SETCB(get_proc_id);
    SETCB(get_state);
    PROXYCB(get_parallel_info);  // <= need proxy
    PROXYCB(get_task_info);      // <= need proxy
    SETCB(get_task_memory);
    SETCB(get_num_devices);
    SETCB(get_num_procs);
    PROXYCB(get_target_info);  // <= need proxy
    SETCB(get_unique_id);

    set_ompt_callbacks();
    init_status.store(1);

    ::rocprofiler::runtime_init::initialize(
        ROCPROFILER_RUNTIME_INITIALIZATION_OMPT, omp_version_value.load(), 0);

    return 1;  // bizarre aberration in the OMPT spec, not 0
}
#undef SETCB

void
finalize(ompt_data_t* /*tool_data*/)
{
    fini_status.store(-1);

    // do whatever for finalization

    fini_status.store(1);
}
}  // namespace

void
finalize_ompt()
{
    if(rocprofiler::ompt::tool_finalize) rocprofiler::ompt::tool_finalize();
}
}  // namespace ompt
}  // namespace rocprofiler

extern "C" {

rocprofiler_status_t
rocprofiler_ompt_is_initialized(int* status)
{
    *status = ::rocprofiler::ompt::init_status.load();
    return ROCPROFILER_STATUS_SUCCESS;
}

rocprofiler_status_t
rocprofiler_ompt_is_finalized(int* status)
{
    *status = ::rocprofiler::ompt::fini_status.load();
    return ROCPROFILER_STATUS_SUCCESS;
}

ompt_start_tool_result_t*
rocprofiler_ompt_start_tool(unsigned int omp_version, const char* /*runtime_version*/)
{
    // A status of -1 means SDK initialization is already in progress on this thread:
    // proceeding would re-enter the locked std::call_once guard in
    // registration::initialize() and deadlock (the original ROCM-25067 scenario).
    //
    // A status of 0 (not started) is safe to handle here when this function is reached
    // via librocprof-sys-dl.so's ompt_start_tool wrapper:
    //   1. That wrapper calls get_indirect() first. By the time ompt_start_tool_f is
    //      invoked, get_indirect() has already returned and its static-init guard is
    //      unlocked -- so the registration::initialize() -> rocprofiler_configure ->
    //      get_indirect() path below cannot cause recursive_init_error.
    //   2. find_clients() discovers the dl.so client via RTLD_NOLOAD (it is already in
    //      the process via LD_PRELOAD), so no new dlopen is performed, no library
    //      constructors run, and no OpenMP re-entry can occur.
    // This fixes GPU OpenMP offloading binaries where the offload library's .init_array
    // triggers HSA -> rocprofiler-register -> rocprofiler_configure before the OpenMP
    // runtime has finished initializing (AIPROFSYST-894, regression from ROCM-25067).
    if(::rocprofiler::registration::get_init_status() < 0)
    {
        ROCP_WARNING << "rocprofiler-sdk OMPT support is not enabled: rocprofiler-sdk "
                        "initialization is already in progress on this thread.";
        return nullptr;
    }

    auto _init_status = ::rocprofiler::ompt::init_status.load();
    if(_init_status != 0)
    {
        ROCP_ERROR << "rocprofiler-sdk OMPT backend has already been initialized: " << _init_status;
        return nullptr;
    }

    // When get_init_status() was already > 0 on entry the call below is idempotent.
    // When get_init_status() was 0 on entry (GPU offload path, see comment above) this
    // performs the full client discovery and initialization now.
    ::rocprofiler::registration::initialize();

    // Take the OMPT tool role only when a registered client subscribes to OMPT. Every route
    // into the SDK's OMPT support reaches here, including a user's own OMPT tool calling this
    // directly to hand the role over.
    if(!::rocprofiler::ompt::ompt_service_requested())
    {
        ROCP_INFO << "no rocprofiler client subscribes to OMPT; declining the OMPT tool role";
        return nullptr;
    }

    ::rocprofiler::ompt::omp_version_value.store(static_cast<uint64_t>(omp_version));

    auto* _result = ::rocprofiler::ompt::get_start_tool_result();

    if(_result)
    {
        _result->initialize = ::rocprofiler::ompt::initialize;
        _result->finalize   = ::rocprofiler::ompt::finalize;
    }

    return _result;
}
}
