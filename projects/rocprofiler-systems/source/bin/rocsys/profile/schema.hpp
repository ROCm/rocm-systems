// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocsys/verb/parse.hpp"

#include "common/preset_registry.hpp"

#include <memory>

namespace rocprofsys::rocsys::profile
{
/**
 * The catalog of `rocsys profile`. Its schema, the one place the verb's options are
 * defined, holds:
 * - the hand-written rows (basic), from rocprof-sys-run's options, without the ones
 *   rocsys owns or drops: no --trace, --profile, --flat-profile, or --use-rocpd, since
 *   --output-format chooses the outputs;
 * - rows without a spelling for the output switches --output-format sets;
 * - the rows the tool generates from runtime settings (advanced).
 * What an option writes besides its own variable is in its row: assigns, forwards, and
 * choice_flags. Preset variables without a row pass through the parser.
 * @throws std::logic_error if two rows clash, which is a bug in the catalog.
 */
[[nodiscard]] verb::catalog
make_catalog(std::shared_ptr<preset_registry> presets);
}  // namespace rocprofsys::rocsys::profile
