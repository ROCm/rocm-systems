// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocsys/options.hpp"
#include "rocsys/verb/parse.hpp"

#include "parser/backend.hpp"
#include "parser/schema.hpp"

#include <memory>
#include <string>
#include <vector>

namespace rocprofsys::rocsys
{
/// Every rocsys option, in help order. An option that is not given writes nothing, so
/// the tool keeps its own default. The --traces help lists @p default_domains, the
/// ROCPROFSYS_ROCM_DOMAINS values the tool traces when that variable is not set, among
/// its defaults.
/// @throws std::logic_error if two options share an id or a spelling.
[[nodiscard]] parser::schema
make_schema(const std::vector<std::string>& default_domains);

/// The backend that holds every --traces name: the runtimes mpi, ucx, and openshmem;
/// the aliases hip, hsa, rccl, and openmp, each when its domain (hip_api, hsa_api,
/// rccl_api, ompt) is in @p supported_domains; then @p supported_domains, the
/// ROCPROFSYS_ROCM_DOMAINS values the installed rocprofiler-sdk takes, as the tool
/// spells them.
[[nodiscard]] std::unique_ptr<parser::backend_interface>
make_trace_backend(std::vector<std::string> supported_domains);

/// Variables that --traces writes for @p names, the --traces values as typed. Each
/// name that is not a runtime is a ROCPROFSYS_ROCM_DOMAINS value, once each in the
/// order given, with an alias read as its domain. A listed runtime is on and every
/// other runtime is off. ROCPROFSYS_USE_OMPT, which the OpenMP tool needs to start, is
/// on when the domains include ompt, and off otherwise. ROCPROFSYS_USE_RCCLP is off, so
/// it adds no domain the names leave out.
[[nodiscard]] parser::value_map_t
traces_environment(const std::vector<std::string>& names);

/// The rocsys layer: make_schema() over @p domains.defaults, with the --traces backend
/// over @p domains.supported.
[[nodiscard]] verb::catalog
make_catalog(const rocm_domains& domains);
}  // namespace rocprofsys::rocsys
