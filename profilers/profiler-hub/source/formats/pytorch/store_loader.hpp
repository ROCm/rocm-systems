// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "pytorch_store.hpp"

#include <functional>
#include <string>

namespace profiler_hub::pytorch
{
/** @brief Turns a trace file into a store. */
class store_loader
{
public:
    store_loader()          = default;
    virtual ~store_loader() = default;

    store_loader(const store_loader&)            = delete;
    store_loader& operator=(const store_loader&) = delete;
    store_loader(store_loader&&)                 = delete;
    store_loader& operator=(store_loader&&)      = delete;

    /** @brief The store for the file at @p path; throws when the file cannot be loaded.
     *         @p cancelled is polled while the file is read. */
    [[nodiscard]] virtual pytorch_store_t load(
        const std::string&           path,
        const std::function<bool()>& cancelled) const = 0;
};
}  // namespace profiler_hub::pytorch
