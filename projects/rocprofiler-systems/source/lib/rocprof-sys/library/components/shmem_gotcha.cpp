// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "library/components/shmem_gotcha.hpp"
#include "library/components/shmem_gotcha_policy.hpp"

#include <timemory/components/macros.hpp>
#include <timemory/storage/definition.hpp>  // IWYU pragma: keep

TIMEMORY_STORAGE_INITIALIZER(
    rocprofsys::component::shmem_gotcha<rocprofsys::DefaultSHMEMPolicy>)
