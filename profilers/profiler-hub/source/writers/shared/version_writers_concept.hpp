// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// What the version writers of every API version provide. A version states it with a
// static_assert, so a version that lacks a writer fails to compile where the version is
// defined. The versions share no base class for it.
#pragma once

#include "writers/shared/writer_resources.hpp"

#include <concepts>

namespace profiler_hub::writers
{

template <typename T>
concept version_writers_contract =
    std::derived_from<T, writer_resources> && requires(T& v) {
        v.info;
        v.region;
        v.pmc_info;
        v.pmc_event;
        v.flush();
    };

}  // namespace profiler_hub::writers
