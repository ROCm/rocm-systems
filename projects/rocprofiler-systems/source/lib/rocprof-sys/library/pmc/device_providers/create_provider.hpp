// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "logger/debug.hpp"

#include <stdexcept>
#include <string_view>

namespace rocprofsys::pmc::device_providers
{

/** @brief Returns the started provider, or null (logged) when it failed to start.
 *
 * Calls the given Factory's create() method to instantiate a provider. If a
 * std::runtime_error is thrown, logs the error and returns nullptr. Any other
 * exception propagates.
 *
 * @tparam Factory A type with a static create() method.
 * @param what A descriptive name of the provider (e.g. "AMD SMI").
 * @return The created provider, or nullptr if the factory threw
 *         std::runtime_error.
 */
template <typename Factory>
[[nodiscard]] auto
create_provider(std::string_view what) -> decltype(Factory::create())
{
    try
    {
        return Factory::create();
    } catch(const std::runtime_error& error)
    {
        LOG_ERROR("Failed to start the {} provider: {}", what, error.what());
        return nullptr;
    }
}

}  // namespace rocprofsys::pmc::device_providers
