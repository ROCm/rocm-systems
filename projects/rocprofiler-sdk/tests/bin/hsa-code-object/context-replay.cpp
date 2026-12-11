// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

#include "hsa_code_object_app.h"

#include <hsa/hsa_ven_amd_loader.h>
#include <rocprofiler-sdk/callback_tracing.h>
#include <rocprofiler-sdk/registration.h>
#include <rocprofiler-sdk/rocprofiler.h>

#include <algorithm>
#include <atomic>
#include <iterator>
#include <map>
#include <optional>
#include <string_view>
#include <thread>

namespace
{
void
check(bool ok, const char* expression)
{
    if(ok) return;
    std::cerr << "Code object replay: " << expression << '\n';
    std::abort();
}
#define REQUIRE(expr) check((expr), #expr)

using object_t = MQDependencyTest::CodeObject;
using event_id = std::pair<uint64_t, uint64_t>;  // (object ID, kernel ID or zero for object LOAD)
constexpr auto object_op = ROCPROFILER_CODE_OBJECT_LOAD;
constexpr auto device_op = ROCPROFILER_CODE_OBJECT_DEVICE_KERNEL_SYMBOL_REGISTER;
constexpr auto host_op   = ROCPROFILER_CODE_OBJECT_HOST_KERNEL_SYMBOL_REGISTER;

struct subscriber
{
    rocprofiler_context_id_t     id{};
    std::map<event_id, bool>     events;  // true after matching UNLOAD
    std::map<event_id, uint64_t> hosts;
};
subscriber                             early, late, retiring, during_unload;
std::optional<rocprofiler_client_id_t> retiring_client;
rocprofiler_client_finalize_t          retire     = nullptr;
uint64_t                               first_base = 0;
std::vector<char>                      expected_image;
bool                                   nest = false;
std::string_view                       finalizer_case;
std::optional<rocprofiler_client_id_t> early_client;
rocprofiler_client_finalize_t          finalize_early = nullptr;
std::atomic<bool>                      replay_entered{false};
int                                    early_finalizations = 0;

void
callback(rocprofiler_callback_tracing_record_t r, rocprofiler_user_data_t* cookie, void* arg)
{
    auto& sub = *static_cast<subscriber*>(arg);
    REQUIRE(r.context_id.handle == sub.id.handle);
    event_id key{};
    if(r.operation == object_op)
    {
        const auto& d =
            *static_cast<rocprofiler_callback_tracing_code_object_load_data_t*>(r.payload);
        const bool first = first_base != 0 && d.load_base == first_base;
        if(!first &&
           (d.uri == nullptr || std::string_view{d.uri}.find("_copy") == std::string_view::npos))
            return;
        if(first && !expected_image.empty())
        {
            REQUIRE(d.storage_type == ROCPROFILER_CODE_OBJECT_STORAGE_TYPE_MEMORY);
            REQUIRE(d.memory_size == expected_image.size() && d.memory_base != 0);
            // NOLINTNEXTLINE(performance-no-int-to-ptr)
            REQUIRE(std::memcmp(reinterpret_cast<const void*>(d.memory_base),
                                expected_image.data(),
                                d.memory_size) == 0);
        }
        key = {d.code_object_id, 0};
    }
    else if(r.operation == device_op)
    {
        const auto& d =
            *static_cast<rocprofiler_callback_tracing_code_object_kernel_symbol_register_data_t*>(
                r.payload);
        auto name = std::string_view{d.kernel_name};
        if(name.substr(0, 4) != "copy") return;
        key = {d.code_object_id, d.kernel_id};
    }
    else
    {
        REQUIRE(r.operation == host_op && r.phase == ROCPROFILER_CALLBACK_PHASE_LOAD);
        const auto& d = *static_cast<
            rocprofiler_callback_tracing_code_object_host_kernel_symbol_register_data_t*>(
            r.payload);
        key = {d.code_object_id, d.kernel_id};
        if(sub.events.count(key) == 0) return;
        REQUIRE(!sub.events.at(key) && d.host_function_id != 0 && d.host_function.ptr);
        REQUIRE(sub.hosts.emplace(key, d.host_function_id).second);
        cookie->ptr = nullptr;  // Host delivery must not overwrite the device LOAD cookie.
        return;
    }
    if(r.phase == ROCPROFILER_CALLBACK_PHASE_LOAD)
    {
        auto [it, fresh] = sub.events.emplace(key, false);
        REQUIRE(fresh);
        cookie->ptr = &it->second;
        if(&sub == &retiring)
        {
            REQUIRE(sub.events.size() == 1 && r.operation == device_op);
            retire(retiring_client.value());
            REQUIRE(cookie->ptr == &it->second);  // The in-flight cookie outlives retirement.
        }
        else if(nest && &sub == &late && r.operation == object_op)
        {
            nest = false;
            REQUIRE(rocprofiler_start_context(retiring.id) == ROCPROFILER_STATUS_SUCCESS);
        }
        else if(&sub == &late && r.operation == object_op && !finalizer_case.empty())
        {
            if(finalizer_case == "finalize-concurrent")
            {
                replay_entered.store(true);
                // The worker has entered the finalizer once it stops the early context.
                int active = 1;
                while(active != 0)
                {
                    REQUIRE(rocprofiler_context_is_active(early.id, &active) ==
                            ROCPROFILER_STATUS_SUCCESS);
                    if(active != 0) std::this_thread::yield();
                }
            }
            finalize_early(early_client.value());
        }
    }
    else
    {
        REQUIRE(r.phase == ROCPROFILER_CALLBACK_PHASE_UNLOAD);
        auto& unloaded = sub.events.at(key);
        REQUIRE(!unloaded && cookie->ptr == &unloaded);
        unloaded = true;
        if(&sub == &early && r.operation == object_op && retire != nullptr &&
           during_unload.events.empty())
            REQUIRE(rocprofiler_start_context(during_unload.id) == ROCPROFILER_STATUS_SUCCESS);
    }
}

template <subscriber& Sub>
rocprofiler_tool_configure_result_t*
configure(uint32_t, const char*, uint32_t, rocprofiler_client_id_t* client)
{
    if(&Sub == &retiring) retiring_client.emplace(*client);
    if(&Sub == &early) early_client.emplace(*client);
    static rocprofiler_tool_configure_result_t cfg{
        sizeof(cfg),
        [](rocprofiler_client_finalize_t fini, void*) {
            const rocprofiler_tracing_operation_t ops[] = {device_op, object_op, host_op};
            if(&Sub == &retiring) retire = fini;
            if(&Sub == &early) finalize_early = fini;
            REQUIRE(rocprofiler_create_context(&Sub.id) == ROCPROFILER_STATUS_SUCCESS);
            REQUIRE(rocprofiler_configure_callback_tracing_service(
                        Sub.id,
                        ROCPROFILER_CALLBACK_TRACING_CODE_OBJECT,
                        ops,
                        &Sub == &retiring ? 1 : 3,
                        callback,
                        &Sub) == ROCPROFILER_STATUS_SUCCESS);
            if(&Sub == &late && finalizer_case == "finalize-in-initializer")
                REQUIRE(rocprofiler_start_context(Sub.id) == ROCPROFILER_STATUS_SUCCESS);
            return 0;
        },
        [](void*) {
            if(&Sub == &early) ++early_finalizations;
        },
        nullptr};
    return &cfg;
}

void
start(subscriber& sub)
{
    REQUIRE(rocprofiler_start_context(sub.id) == ROCPROFILER_STATUS_SUCCESS);
}
void
stop(subscriber& sub)
{
    REQUIRE(rocprofiler_stop_context(sub.id) == ROCPROFILER_STATUS_SUCCESS);
}
void
unload(const object_t& obj)
{
    REQUIRE(hsa_executable_destroy(obj.executable) == HSA_STATUS_SUCCESS);
    REQUIRE(hsa_code_object_reader_destroy(obj.code_obj_rdr) == HSA_STATUS_SUCCESS);
    if(obj.file >= 0) REQUIRE(close(obj.file) == 0);
}

// No code-object subscriber exists at freeze. Verify the replayed image as well as IDs/cookies.
void
first_subscriber(const Device& gpu, bool memory)
{
    auto path = std::string{gpu.name} + "_copy.hsaco";
    if(memory)
    {
        auto input = std::ifstream{path, std::ios::binary};
        expected_image.assign(std::istreambuf_iterator<char>{input}, {});
        REQUIRE(!expected_image.empty());
    }
    auto     source = expected_image;
    object_t obj{};
    obj.file = memory ? -1 : open(path.c_str(), O_RDONLY);
    REQUIRE((memory ? hsa_code_object_reader_create_from_memory(
                          source.data(), source.size(), &obj.code_obj_rdr)
                    : hsa_code_object_reader_create_from_file(obj.file, &obj.code_obj_rdr)) ==
            HSA_STATUS_SUCCESS);
    hsa_loaded_code_object_t loaded{};
    REQUIRE(hsa_executable_create_alt(HSA_PROFILE_FULL,
                                      HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT,
                                      nullptr,
                                      &obj.executable) == HSA_STATUS_SUCCESS);
    REQUIRE(hsa_executable_load_agent_code_object(
                obj.executable, gpu.agent, obj.code_obj_rdr, nullptr, &loaded) ==
            HSA_STATUS_SUCCESS);
    REQUIRE(hsa_executable_freeze(obj.executable, nullptr) == HSA_STATUS_SUCCESS);
    hsa_ven_amd_loader_1_01_pfn_t loader{};
    REQUIRE(hsa_system_get_major_extension_table(
                HSA_EXTENSION_AMD_LOADER, 1, sizeof(loader), &loader) == HSA_STATUS_SUCCESS);
    REQUIRE(loader.hsa_ven_amd_loader_loaded_code_object_get_info(
                loaded, HSA_VEN_AMD_LOADER_LOADED_CODE_OBJECT_INFO_LOAD_BASE, &first_base) ==
            HSA_STATUS_SUCCESS);
    REQUIRE(first_base != 0);
    if(memory) std::fill(source.begin(), source.end(), '\0');
    REQUIRE(rocprofiler_force_configure(configure<late>) == ROCPROFILER_STATUS_SUCCESS);
    start(late);
    REQUIRE(late.events.size() == 4);  // One object and three kernel symbols.
    if(memory) std::copy(expected_image.begin(), expected_image.end(), source.begin());
    unload(obj);
    for(auto& entry : late.events)
        REQUIRE(entry.second);
}
}  // namespace

int
main(int argc, char** argv)
{
    if(argc == 2 && std::string_view{argv[1]}.substr(0, 9) == "finalize-") finalizer_case = argv[1];
    const bool first     = argc == 2 && finalizer_case.empty();
    const bool host      = argc >= 3;
    auto       bootstrap = +[](uint32_t, const char*, uint32_t, rocprofiler_client_id_t*) {
        static rocprofiler_tool_configure_result_t cfg{sizeof(cfg), nullptr, nullptr, nullptr};
        return &cfg;
    };
    REQUIRE(rocprofiler_force_configure(first ? bootstrap : configure<early>) ==
            ROCPROFILER_STATUS_SUCCESS);
    MQDependencyTest hsa;
    REQUIRE(hsa.device_discovery());
    auto gpu = std::find_if(hsa.gpu.begin(), hsa.gpu.end(), [&](const Device& d) {
        return !host || std::find(argv + 2, argv + argc, std::string_view{d.name}) != argv + argc;
    });
    if(host && gpu == hsa.gpu.end())
    {
        std::cout << "SKIP: no GPU matching the built HSA fixtures\n";
        return 0;
    }
    REQUIRE(gpu != hsa.gpu.end());
    if(first)
    {
        REQUIRE(std::string_view{argv[1]} == "first-memory" ||
                std::string_view{argv[1]} == "first-file");
        first_subscriber(*gpu, std::string_view{argv[1]} == "first-memory");
        return 0;
    }
    auto load = [&](const char* suffix) {
        object_t obj{};
        REQUIRE(hsa.load_code_object(std::string{gpu->name} + suffix, gpu->agent, obj));
        return obj;
    };
    start(early);
    auto a = load("_copy.hsaco");
    REQUIRE(early.events.size() == 4);
    REQUIRE(rocprofiler_force_configure(configure<late>) == ROCPROFILER_STATUS_SUCCESS);
    if(!finalizer_case.empty())
    {
        if(finalizer_case == "finalize-concurrent")
        {
            auto worker = std::thread{[]() {
                while(!replay_entered.load())
                    std::this_thread::yield();
                finalize_early(early_client.value());
            }};
            start(late);
            worker.join();
        }
        REQUIRE(early_finalizations == 1 && late.events == early.events);
        unload(a);
        for(const auto& [key, unloaded] : late.events)
            REQUIRE(unloaded && !early.events.at(key));
        return 0;
    }
    if(!host)
    {
        REQUIRE(rocprofiler_force_configure(configure<retiring>) == ROCPROFILER_STATUS_SUCCESS);
        REQUIRE(rocprofiler_force_configure(configure<during_unload>) ==
                ROCPROFILER_STATUS_SUCCESS);
        nest = true;
    }
    start(late);
    REQUIRE(late.events == early.events);
    stop(late);
    if(host)
    {
        // All three wait on copyA. Unload one before registration is delivered.
        auto  b   = load("_copy.hsaco");
        auto  c   = load("_copy.hsaco");
        auto* lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
        REQUIRE(lib && early.hosts.empty() && late.hosts.empty());
        unload(a);
        start(late);
        REQUIRE(late.hosts.size() == 2 && early.hosts.empty());
        auto other = load("_copy_memory.hsaco");  // Unrelated freeze drains pending registrations.
        REQUIRE(early.hosts == late.hosts);
        unload(other);
        unload(b);
        unload(c);
        REQUIRE(dlclose(lib) == 0);
    }
    else
    {
        REQUIRE(retiring.events.size() == 1);
        auto b = load("_copy_memory.hsaco");
        REQUIRE(early.events.size() == 8 && late.events.size() == 4);
        start(late);
        REQUIRE(late.events == early.events);
        stop(late);
        start(late);
        stop(late);  // No duplicate LOAD; stopped context still owns UNLOAD.
        unload(a);
        REQUIRE(during_unload.events.size() == 4);  // Only B was live during A's UNLOAD.
        for(auto& entry : during_unload.events)
            REQUIRE(!entry.second && !early.events.at(entry.first));
        unload(b);
        for(auto& entry : during_unload.events)
            REQUIRE(entry.second && early.events.at(entry.first));
        REQUIRE(retiring.events.size() == 1);
    }
    REQUIRE(late.events == early.events);
    for(auto& entry : early.events)
        REQUIRE(entry.second);
}
