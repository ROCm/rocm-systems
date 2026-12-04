// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file vfio_server.h
/// @brief Entry points that serve local PCI functions to a VMM until interrupted.
///
/// @details This is the body of the CLI's vfio-user mode, kept out of the CLI so
/// the front end stays a thin argument parser and so nothing outside this
/// library links libvfio-user.

#pragma once

#include <string>
#include <vector>

namespace rocjitsu {

/// @brief Serve every local GPU in one node through its own PCI function.
/// @param[in] config_path Simulation config describing the local GPU node.
/// @param[in] socket_paths One AF_UNIX filesystem path per local GPU, in local
/// GPU ordinal order. Paths must be nonempty, unique after lexical normalization,
/// and short enough for sockaddr_un::sun_path.
/// @param[in] ready_fd Optional pipe descriptor notified once every socket is ready.
/// @returns A process exit status: zero on an orderly shutdown.
/// @details Blocks. All functions share one simulation engine and one process
/// lifetime. A permanently stopped function fails the multi-function session.
int run_vfio_server(const std::string &config_path, const std::vector<std::string> &socket_paths,
                    int ready_fd, bool trace_fabric_effects);

} // namespace rocjitsu
