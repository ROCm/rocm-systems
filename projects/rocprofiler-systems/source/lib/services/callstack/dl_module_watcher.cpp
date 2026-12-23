// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Implementation of dl_module_watcher. See the header
// for the contract.

#include "services/callstack/dl_module_watcher.hpp"
#include "services/callstack/clock_kind.hpp"
#include "services/callstack/records.hpp"
#include "services/callstack/self_exe.hpp"
#include "services/callstack/time.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <optional>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include <elf.h>
#include <link.h>
#include <unistd.h>

namespace rocprofsys::services::callstack
{

namespace
{

constexpr const char* k_vdso_path     = "[vdso]";
constexpr const char* k_main_exe_path = "[main-exe]";

struct phdr_collect_ctx
{
    std::vector<module_info>* out                 = nullptr;
    const std::string*        main_exe_path       = nullptr;
    bool                      saw_main_executable = false;
};

[[nodiscard]] module_info
build_module_from_phdr(const dl_phdr_info& info, const std::string& path_override)
{
    module_info mod{};
    mod.base_va = info.dlpi_addr;
    mod.path    = path_override.empty() ? std::string(info.dlpi_name) : path_override;

    const auto page_size = static_cast<std::uint64_t>(::sysconf(_SC_PAGESIZE));

    bool found_text = false;
    for(std::uint16_t i = 0; i < info.dlpi_phnum; ++i)
    {
        const auto& phdr = info.dlpi_phdr[i];
        if(phdr.p_type == PT_LOAD && (phdr.p_flags & PF_X) != 0 && !found_text)
        {
            const std::uint64_t seg_start =
                (info.dlpi_addr + phdr.p_vaddr) & ~(page_size - 1);
            const std::uint64_t seg_end =
                (info.dlpi_addr + phdr.p_vaddr + phdr.p_memsz + page_size - 1) &
                ~(page_size - 1);
            mod.base_va     = seg_start;
            mod.size        = seg_end - seg_start;
            mod.file_offset = phdr.p_offset & ~(page_size - 1);
            found_text      = true;
        }
    }
    return mod;
}

int
dl_iterate_callback(struct dl_phdr_info* info, std::size_t /*size*/, void* data)
{
    auto* ctx = static_cast<phdr_collect_ctx*>(data);

    std::string path_override;
    const bool  name_empty = info->dlpi_name == nullptr || info->dlpi_name[0] == '\0';
    if(name_empty)
    {
        // dl_iterate_phdr reports the main executable with an empty
        // name on the very first callback. vDSO and other anonymous
        // mappings also arrive nameless; the main exe is the one whose
        // base_va matches dlpi_addr of the first iteration, which is
        // also the one we have not yet labelled.
        if(!ctx->saw_main_executable)
        {
            path_override = ctx->main_exe_path != nullptr && !ctx->main_exe_path->empty()
                                ? *ctx->main_exe_path
                                : std::string{ k_main_exe_path };
            ctx->saw_main_executable = true;
        }
        else
        {
            path_override = k_vdso_path;
        }
    }

    module_info mod = build_module_from_phdr(*info, path_override);
    if(mod.size != 0 || mod.base_va != 0 || !mod.path.empty())
    {
        ctx->out->push_back(std::move(mod));
    }
    return 0;
}

using generation = std::pair<unsigned long long, unsigned long long>;

int
read_generation_callback(struct dl_phdr_info* info, std::size_t size, void* data)
{
    constexpr std::size_t k_needed =
        offsetof(dl_phdr_info, dlpi_subs) + sizeof(info->dlpi_subs);
    if(size < k_needed)
    {
        return 0;
    }
    auto* gen = static_cast<generation*>(data);
    *gen      = { info->dlpi_adds, info->dlpi_subs };
    return 1;
}

[[nodiscard]] std::optional<generation>
read_generation()
{
    generation gen{};
    if(dl_iterate_phdr(&read_generation_callback, &gen) == 0)
    {
        return std::nullopt;
    }
    return gen;
}

// What tells one loaded module from another.
struct module_key
{
    std::uint64_t base_va;
    std::string   path;

    bool operator==(const module_key& other) const noexcept
    {
        return base_va == other.base_va && path == other.path;
    }
};

struct module_key_hash
{
    std::size_t operator()(const module_key& key) const noexcept
    {
        // The mixing step of boost::hash_combine.
        constexpr std::size_t k_golden_ratio = 0x9e3779b97f4a7c15ULL;
        constexpr std::size_t k_left_shift   = 6;
        const std::size_t     base_hash      = std::hash<std::uint64_t>{}(key.base_va);
        const std::size_t     path_hash      = std::hash<std::string>{}(key.path);
        return base_hash ^ (path_hash + k_golden_ratio + (base_hash << k_left_shift) +
                            (base_hash >> 2));
    }
};

using module_key_set = std::unordered_set<module_key, module_key_hash>;

[[nodiscard]] module_key_set
keys_of(const std::vector<module_info>& modules)
{
    module_key_set keys;
    keys.reserve(modules.size());
    for(const auto& mod : modules)
    {
        keys.insert(module_key{ .base_va = mod.base_va, .path = mod.path });
    }
    return keys;
}

void
append_removed(const std::vector<module_info>& known, const module_key_set& current_keys,
               std::uint64_t wall_ns, std::vector<maps_delta_record>& deltas)
{
    for(const auto& prev : known)
    {
        if(!current_keys.contains(
               module_key{ .base_va = prev.base_va, .path = prev.path }))
        {
            maps_delta_record delta;
            delta.wall_ns   = wall_ns;
            delta.operation = maps_delta_record::op::remove;
            delta.module    = prev;
            deltas.push_back(std::move(delta));
        }
    }
}

// When an added module is stamped.
struct add_times
{
    std::uint64_t previous_ns;
    std::uint64_t now_ns;
};

// @p deltas holds the removes of the same poll, and nothing else.
void
append_added(const std::vector<module_info>& current, const module_key_set& known_keys,
             add_times times, std::vector<maps_delta_record>& deltas)
{
    std::unordered_set<std::uint64_t> removed_bases;
    for(const auto& removed : deltas)
    {
        removed_bases.insert(removed.module.base_va);
    }

    for(const auto& cur : current)
    {
        if(!known_keys.contains(module_key{ .base_va = cur.base_va, .path = cur.path }))
        {
            maps_delta_record delta;
            delta.wall_ns =
                removed_bases.contains(cur.base_va) ? times.now_ns : times.previous_ns;
            delta.operation = maps_delta_record::op::add;
            delta.module    = cur;
            deltas.push_back(std::move(delta));
        }
    }
}

}  // namespace

dl_module_watcher::dl_module_watcher(clock_kind clock) noexcept
: m_clock{ clock }
{}

dl_module_watcher::~dl_module_watcher() = default;

std::uint64_t
dl_module_watcher::now_wall_ns() const noexcept
{
    return clock_now_ns(m_clock);
}

std::vector<module_info>
dl_module_watcher::collect_current_modules() const
{
    std::vector<module_info> out;

    const std::string main_exe = self_exe_path();
    phdr_collect_ctx  ctx{ .out                 = &out,
                           .main_exe_path       = &main_exe,
                           .saw_main_executable = false };
    dl_iterate_phdr(&dl_iterate_callback, &ctx);
    return out;
}

maps_init_record
dl_module_watcher::snapshot()
{
    m_last_observed_ns       = now_wall_ns();
    m_generation             = read_generation();
    auto             current = collect_current_modules();
    maps_init_record rec;
    rec.wall_ns = m_last_observed_ns;
    rec.modules = current;
    m_known     = std::move(current);
    return rec;
}

std::vector<maps_delta_record>
dl_module_watcher::poll()
{
    const std::uint64_t previous_observed_ns = m_last_observed_ns;
    m_last_observed_ns                       = now_wall_ns();

    const auto generation_now = read_generation();
    if(generation_now && m_generation && *generation_now == *m_generation)
    {
        return {};
    }
    m_generation = generation_now;

    auto current = collect_current_modules();

    // Identity is (base_va, path); fold both into one hash key so the
    // diff runs in O(N) instead of the two O(N^2) any_of scans this
    // function used to do.
    const auto current_keys = keys_of(current);
    const auto known_keys   = keys_of(m_known);

    std::vector<maps_delta_record> deltas;
    const std::uint64_t            wall = now_wall_ns();

    // Removes first, then adds: preserves the emit order of the old
    // any_of-pair implementation for callers that read deltas in order.
    append_removed(m_known, current_keys, wall, deltas);
    append_added(current, known_keys,
                 { .previous_ns = previous_observed_ns, .now_ns = wall }, deltas);

    m_known = std::move(current);
    return deltas;
}

}  // namespace rocprofsys::services::callstack
