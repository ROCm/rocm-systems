// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

// Helpers shared by the backend<fake_wrapper> tests: scripted state, builders for fake
// events and components, and a handle to build a backend on that state.

#include "backends/papi/backend.hpp"
#include "backends/papi/types.hpp"
#include "fake_posix.hpp"
#include "fake_wrapper.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace rocprofsys::backends::papi::testing
{
using fake_backend = backend<fake_wrapper, fake_posix>;

// Resets the one scripted state and builds a backend on it. Plain TEST() and this helper
// instead of a ::testing::Test fixture: a fixture is an abstract class, which the naming
// rules require to be called *_interface.
struct fake_papi
{
    fake_papi() { reset_state(); }

    [[nodiscard]] static fake_backend make_backend() { return fake_backend{}; }

    fake_papi_state& state = get_state();
};

inline fake_event
event(const std::string& name, std::vector<std::string> umasks = {})
{
    return { .name        = name,
             .short_descr = {},
             .long_descr  = name + " description",
             .umasks      = std::move(umasks) };
}

inline fake_component
perf_event(std::vector<fake_event> natives)
{
    return { .name     = "perf_event",
             .disabled = false,
             .natives  = std::move(natives),
             .attach   = true };
}

inline fake_component
component(const std::string& name, std::vector<fake_event> natives)
{
    return { .name = name, .disabled = false, .natives = std::move(natives) };
}

// perf_event twice (as rocprofiler-systems builds PAPI) around io and net.
inline fake_papi
papi_with_components()
{
    fake_papi papi;
    papi.state.presets    = { event("PAPI_TOT_INS") };
    papi.state.components = {
        perf_event({ event("perf::CYCLES") }),
        component("io", { event("io:::rchar") }),
        component("net", { event("net:::lo:rx:byte"), event("net:::lo:tx:byte") }),
        perf_event({ event("perf::INSTRUCTIONS") }),
    };
    return papi;
}

inline std::vector<std::string>
names_of(const std::vector<event_info>& events)
{
    std::vector<std::string> names;
    names.reserve(events.size());
    for(const auto& info : events)
    {
        names.push_back(info.name);
    }
    return names;
}

inline fake_component
disabled_component(const std::string& name, std::string reason, std::int32_t code)
{
    return { .name            = name,
             .disabled        = true,
             .natives         = { event(name + ":::x") },
             .disabled_reason = std::move(reason),
             .disabled_code   = code };
}

inline fake_component
component_with_events(const std::string& name, std::size_t count)
{
    fake_component result = component(name, {});
    result.natives.reserve(count);
    for(std::size_t index = 0; index < count; ++index)
    {
        result.natives.push_back(event(name + ":::e" + std::to_string(index)));
    }
    return result;
}

inline std::vector<std::string>
numbered_events(const std::string& prefix, std::size_t count)
{
    std::vector<std::string> names;
    names.reserve(count);
    for(std::size_t index = 0; index < count; ++index)
    {
        names.push_back(prefix + std::to_string(index));
    }
    return names;
}

// Expects validate_set(names) to throw std::invalid_argument and returns its message.
inline std::string
rejection_of(const fake_backend& backend, const std::vector<std::string>& names,
             multiplexing mode = multiplexing::off)
{
    try
    {
        static_cast<void>(backend.validate_set(names, mode));
    } catch(const std::invalid_argument& error)
    {
        return error.what();
    }
    ADD_FAILURE() << "validate_set accepted the events";
    return {};
}
}  // namespace rocprofsys::backends::papi::testing
