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
///
/// The CPU dispatch width the config resolves is applied only when
/// @p socket_paths names a single function. Every GPU of a larger group
/// dispatches serially whatever the config asks for: grouped functions copy
/// guest memory through the serialized transport rather than through the
/// windows mapped into this process, and dispatch workers queueing for
/// serialized memory access were measured several times slower than serial
/// dispatch. A config that sets a width above one is told so in a warning.
///
/// @p experimental_message_stores turns on
/// @ref VfioDeviceHost::enable_message_stores for the function. It is refused
/// for a node of more than one function.
int run_vfio_server(const std::string &config_path, const std::vector<std::string> &socket_paths,
                    int ready_fd, bool trace_fabric_effects,
                    bool experimental_message_stores = false);

/// @brief Run the server and report the dispatch width each function ended up with.
/// @param[in] config_path Simulation config describing the local GPU node.
/// @param[in] socket_paths One AF_UNIX filesystem path per local GPU.
/// @param[in] ready_fd Optional pipe descriptor notified once every socket is ready.
/// @param[in] dispatch_fd Descriptor the widths are written to. It stays the
/// caller's to close.
/// @returns A process exit status: zero on an orderly shutdown.
/// @details Test-only entry point. The width a served GPU dispatches at depends
/// on how many functions the server presents, is decided while the server
/// starts, and cannot be seen from outside the process. Before readiness is
/// published this writes one native-endian uint32_t per local GPU to
/// @p dispatch_fd, in local GPU ordinal order: the effective CPU dispatch width
/// of the SoC behind that function. One more follows: how many dispatch
/// workers this server has started, counting those of any pool built and then
/// discarded. A server that fails to start writes fewer, or none.
int run_vfio_server_reporting_dispatch_for_test(const std::string &config_path,
                                                const std::vector<std::string> &socket_paths,
                                                int ready_fd, int dispatch_fd);

} // namespace rocjitsu
