// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

// Include the <timemory/...> header which defines each symbol you use.
#include "common.hpp"
#include "common/defines.h"
#include "components/fwd.hpp"

namespace tim
{
struct settings;
namespace audit
{}
namespace component
{}
namespace dmp
{}
namespace operation
{}
namespace quirk
{}
}  // namespace tim

namespace rocprofsys
{
namespace audit     = ::tim::audit;      // NOLINT
namespace comp      = ::tim::component;  // NOLINT
namespace dmp       = ::tim::dmp;        // NOLINT
namespace operation = ::tim::operation;  // NOLINT
namespace quirk     = ::tim::quirk;      // NOLINT

using settings = ::tim::settings;  // NOLINT

}  // namespace rocprofsys
