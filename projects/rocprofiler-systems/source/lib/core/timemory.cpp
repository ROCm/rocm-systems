// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "timemory.hpp"

#include <timemory/components/macros.hpp>
#include <timemory/components/timing/extern.hpp>
#include <timemory/components/user_bundle/components.hpp>
#include <timemory/components/user_bundle/extern.hpp>

using namespace rocprofsys;

TIMEMORY_INITIALIZE_STORAGE(comp::wall_clock, comp::user_global_bundle)
