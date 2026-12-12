// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocsys/verb/parse.hpp"

#include "common/preset_registry.hpp"

#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace rocprofsys::rocsys::profile
{
/// Operation names of each ROCm domain that has a filter, keyed by the domain as
/// ROCPROFSYS_ROCM_<DOMAIN>_OPERATIONS spells it, in lower case, such as
/// "hip_runtime_api". rocsys asks the SDK, so its core library needs no SDK link.
using operations_t = std::map<std::string, std::vector<std::string>, std::less<>>;

/**
 * The catalog of `rocsys profile`. Its schema, the one place the verb's options are
 * defined, holds:
 * - the hand-written rows (basic), from rocprof-sys-run's options, without the ones
 *   rocsys owns or drops: no --trace, --profile, --flat-profile, or --use-rocpd, since
 *   --output-format chooses the outputs;
 * - rows without a spelling for the output switches --output-format sets;
 * - the rows the tool generates from runtime settings (advanced);
 * - three --rocm-<domain>-operations rows for each domain of @p operations, whose
 *   names the catalog's backend lists.
 * What an option writes besides its own variable is in its row: assigns, forwards, and
 * choice_flags. Preset variables without a row pass through the parser.
 * @throws std::logic_error if two rows clash, which is a bug in the catalog.
 */
[[nodiscard]] verb::catalog
make_catalog(operations_t operations, std::shared_ptr<preset_registry> presets);
}  // namespace rocprofsys::rocsys::profile
