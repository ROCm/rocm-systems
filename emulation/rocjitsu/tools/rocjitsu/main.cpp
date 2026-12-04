// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file main.cpp
/// @brief rocjitsu CLI — launcher for GPU simulation via LD_PRELOAD interposition.
///
/// @details Common usage patterns:
///   rocjitsu [--profile mi350x] -- ./app          (local mode with bundled profile)
///   rocjitsu --config foo.json -- ./app           (local mode with explicit config)
///   rocjitsu --daemon --config foo.json -- ./app  (daemon mode: fork daemon + launch app)
///   rocjitsu --daemon --config foo.json           (daemon-only: run daemon server)
///   rocjitsu --attach default -- ./app            (attach to a running daemon)
///   rocjitsu paths [--json]                       (show config/runtime paths)
///
/// Builds configured with ROCJITSU_ENABLE_VFIO additionally support
///   rocjitsu --config foo.json --vfio-socket <path>  (serve a PCI device to a VMM)

#include "rocjitsu/daemon/rj_daemon.h"
#if defined(RJ_ENABLE_VFIO_USER)
#include "rocjitsu/vmm/vfu/vfio_server.h"
#endif

#include "rocjitsu/base/rj_version.h"
#include "rocjitsu/config/config_common.h"
#include "rocjitsu/config/config_loader.h"
#include "rocjitsu/config/dbt_guest_config.h"
#include "rocjitsu/config/effective_config.h"
#include "rocjitsu/config/system_graph.h"
#include "rocjitsu/kmd/linux/amdgpu_properties.h"
#include "rocjitsu/kmd/linux/host_mapping_lock.h"
#include "rocjitsu/kmd/linux/rpc.h"
#include "rocjitsu/vm/amdgpu/partitioning.h"
#include "rocjitsu/vm/plugins/plugin_config_resolver.h"
#include "rocjitsu/vm/plugins/plugin_library_name.h"
#include "util/diagnostic.h"

#include "embedded_schema.h"
#include "json_output.h"
#include "launch_flags.h"
#include "launch_preload.h"
#include "rocm_visibility.h"

#include <algorithm>
#include <arpa/inet.h>
#include <array>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <iterator>
#include <netinet/in.h>
#include <optional>
#include <poll.h>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/prctl.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>
#include <utility>
#include <vector>

#ifndef RJ_SOURCE_CONFIG_DIR
#define RJ_SOURCE_CONFIG_DIR ""
#endif

#ifndef RJ_INSTALL_CONFIG_DIR
#define RJ_INSTALL_CONFIG_DIR ""
#endif

#ifndef RJ_INSTALL_CONFIG_RELDIR
#define RJ_INSTALL_CONFIG_RELDIR ""
#endif

using namespace rocjitsu;

namespace {

constexpr int kDaemonReadyTimeoutMs = 30'000;
constexpr uint32_t kMaxProcessGridWorldSize = 4096;
constexpr int kProcessGridCleanupPollTimeoutMs = 100;
constexpr int kProcessGridIdlePollTimeoutMs = 1'000;
constexpr auto kProcessGridTerminateGrace = std::chrono::seconds(5);

class ProcessGrid {
public:
  uint32_t num_nodes = 1;
  uint32_t nproc_per_node = 1;
  uint32_t gpus_per_rank = 1;
  bool requested = false;

  uint64_t world_size() const { return uint64_t{num_nodes} * nproc_per_node; }

  uint32_t local_device_rank(uint32_t local_rank) const {
    return gpus_per_rank == 0 ? 0 : local_rank % gpus_per_rank;
  }
};

constexpr std::array<std::string_view, 10> kProcessGridOwnedEnvironment = {{
    "LOCAL_RANK",
    "MASTER_ADDR",
    "MASTER_PORT",
    "NCCL_HOSTID",
    "RANK",
    "ROCJITSU_HEAD_ADDR",
    "ROCJITSU_HEAD_PORT",
    "ROCJITSU_LOCAL_RANK",
    "ROCJITSU_NODE_RANK",
    "WORLD_SIZE",
}};

constexpr std::array<std::pair<std::string_view, std::string_view>, 13>
    kProcessGridEnvironmentDefaults = {{
        {"HSA_ENABLE_SDMA", "1"},
        {"ROCPROFILER_REGISTER_ENABLED", "0"},
        {"HSA_NO_SCRATCH_RECLAIM", "1"},
        {"NCCL_P2P_DISABLE", "1"},
        {"NCCL_SHM_DISABLE", "1"},
        {"NCCL_SOCKET_NTHREADS", "1"},
        {"NCCL_NSOCKS_PERTHREAD", "1"},
        {"NCCL_SOCKET_IFNAME", "lo"},
        {"NCCL_MAX_NCHANNELS", "1"},
        {"NCCL_MIN_NCHANNELS", "1"},
        {"NCCL_NET_GDR_LEVEL", "LOC"},
        {"NCCL_IB_DISABLE", "1"},
        {"NCCL_CUMEM_ENABLE", "0"},
    }};

int run_daemon_server(std::optional<config::ConfigParseScope> &parse_scope, const char *config_path,
                      const std::string &socket_path, int ready_fd, bool trace_fabric_effects) {
  sigset_t daemon_signals;
  sigemptyset(&daemon_signals);
  sigaddset(&daemon_signals, SIGINT);
  sigaddset(&daemon_signals, SIGTERM);
  sigset_t previous_signals;
  if (sigprocmask(SIG_BLOCK, &daemon_signals, &previous_signals) != 0) {
    std::cerr << std::format("rocjitsu: failed to block daemon signals: {}\n", strerror(errno));
    if (ready_fd >= 0)
      close(ready_fd);
    return 1;
  }

  rj_daemon_t *daemon = nullptr;
  const std::string resolved_socket_path =
      socket_path.empty() ? rpc_default_socket_path() : socket_path;
  std::ifstream config_stream(config_path);
  const std::string json((std::istreambuf_iterator<char>(config_stream)),
                         std::istreambuf_iterator<char>());
  if (!config_stream) {
    std::cerr << std::format("rocjitsu: failed to read daemon configuration from {}\n",
                             config_path);
    if (ready_fd >= 0)
      close(ready_fd);
    sigprocmask(SIG_SETMASK, &previous_signals, nullptr);
    return 1;
  }
  const rj_daemon_options_t options{
      .struct_size = sizeof(rj_daemon_options_t),
      .flags =
          trace_fabric_effects ? static_cast<uint32_t>(RJ_DAEMON_OPTION_TRACE_FABRIC_EFFECTS) : 0u,
      .fabric_trace_capacity = 0,
  };
  // Daemon clients live in other processes. Their host views inside this
  // dedicated server are installed and removed by the simulator.
  host_mapping_lock().set_mapping_changes_observed(true);
  const auto status =
      rj_daemon_start_with_options(json.c_str(), resolved_socket_path.c_str(), &options, &daemon);
  parse_scope.reset();
  if (status != ROCJITSU_STATUS_SUCCESS) {
    std::cerr << std::format("rocjitsu: failed to start daemon from {} at {}\n", config_path,
                             resolved_socket_path);
    if (ready_fd >= 0)
      close(ready_fd);
    sigprocmask(SIG_SETMASK, &previous_signals, nullptr);
    return 1;
  }

  if (ready_fd >= 0) {
    const uint8_t ready = 1;
    ssize_t written = 0;
    do {
      written = write(ready_fd, &ready, sizeof(ready));
    } while (written < 0 && errno == EINTR);
    close(ready_fd);
    if (written != static_cast<ssize_t>(sizeof(ready))) {
      rj_daemon_stop(daemon);
      sigprocmask(SIG_SETMASK, &previous_signals, nullptr);
      return 1;
    }
  }

  while (rj_daemon_status(daemon) == RJ_DAEMON_STATUS_RUNNING) {
    const timespec timeout{.tv_sec = 0, .tv_nsec = 100'000'000};
    const int signal = sigtimedwait(&daemon_signals, nullptr, &timeout);
    if (signal == SIGINT || signal == SIGTERM)
      break;
    if (signal < 0 && errno != EAGAIN && errno != EINTR)
      break;
  }

  const bool failed = rj_daemon_status(daemon) == RJ_DAEMON_STATUS_ERROR;
  rj_daemon_stop(daemon);
  if (!socket_path.empty()) {
    std::error_code remove_error;
    std::filesystem::remove(std::filesystem::path(socket_path).parent_path(), remove_error);
  }
  sigprocmask(SIG_SETMASK, &previous_signals, nullptr);
  return failed ? 1 : 0;
}

std::optional<std::filesystem::path> current_executable_path() {
  std::vector<char> buffer(256);
  for (;;) {
    ssize_t n = readlink("/proc/self/exe", buffer.data(), buffer.size());
    if (n < 0)
      return std::nullopt;
    if (static_cast<size_t>(n) < buffer.size())
      return std::filesystem::path(std::string(buffer.data(), static_cast<size_t>(n)));
    buffer.resize(buffer.size() * 2);
  }
}

std::string canonical_existing_path(const std::filesystem::path &candidate) {
  std::error_code ec;
  if (!std::filesystem::exists(candidate, ec) || ec)
    return {};

  // The launcher should keep probing candidate layouts when a path disappears
  // or cannot be canonicalized, rather than letting a filesystem exception
  // terminate the process before exec.
  std::filesystem::path canonical = std::filesystem::canonical(candidate, ec);
  return ec ? std::string{} : canonical.string();
}

std::string find_runtime_lib(std::string_view lib_name) {
  auto self = current_executable_path();
  if (!self)
    return {};
  auto bin_dir = self->parent_path();
  const std::filesystem::path library_name{std::string(lib_name)};

  // Installed layouts use <prefix>/lib or <prefix>/lib64. CMake build trees may
  // place shared libraries either at the build root or under target directories,
  // so use the same ordered probe list for both the interposer and HSA hooks.
  for (const auto &candidate : {
           bin_dir / ".." / "lib" / library_name,
           bin_dir / ".." / "lib64" / library_name,
           bin_dir / ".." / ".." / library_name,
           bin_dir / ".." / ".." / "lib" / "rocjitsu" / "src" / "rocjitsu" / "hooks" / library_name,
           bin_dir / ".." / ".." / "lib64" / "rocjitsu" / "src" / "rocjitsu" / "hooks" /
               library_name,
       }) {
    if (std::string path = canonical_existing_path(candidate); !path.empty())
      return path;
  }
  return {};
}

#ifndef RJ_INTERPOSER_LIB_NAME
#define RJ_INTERPOSER_LIB_NAME "librocjitsu.so"
#endif
std::string find_interposer_lib() { return find_runtime_lib(RJ_INTERPOSER_LIB_NAME); }

std::string find_hooks_lib() { return find_runtime_lib("librocjitsu_hooks.so"); }

std::string ascii_lower(std::string_view text) {
  std::string out;
  out.reserve(text.size());
  for (unsigned char c : text)
    out.push_back(static_cast<char>(std::tolower(c)));
  return out;
}

struct ProfileAlias {
  std::string_view name;
  std::string_view config_stem;
};

constexpr std::string_view kDefaultProfile = "mi350x";

constexpr ProfileAlias kProfileAliases[] = {
    {.name = "mi300x", .config_stem = "gfx942_cdna3"},
    // FIXME: Add exact SKU configs when these devices need values that differ
    // from the closest bundled configs.
    {.name = "mi350x", .config_stem = "gfx950_mi350x"},
    {.name = "mi450x", .config_stem = "gfx1250_mi455x"},
};

void append_unique_path(std::vector<std::filesystem::path> &paths, std::filesystem::path path) {
  if (path.empty())
    return;
  std::error_code error;
  std::filesystem::path normalized = std::filesystem::weakly_canonical(path, error);
  if (!error)
    path = std::move(normalized);
  if (std::ranges::none_of(paths, [&](const auto &existing) { return existing == path; }))
    paths.push_back(std::move(path));
}

std::vector<std::filesystem::path> profile_config_search_dirs() {
  std::vector<std::filesystem::path> dirs;
  if (auto self = current_executable_path()) {
    const std::filesystem::path bin_dir = self->parent_path();

    // Executable-relative paths support relocated installs and build-tree runs.
    // The build stages configs at <build>/configs, which is reached from the
    // default <build>/tools/rocjitsu/rocjitsu location by the ../../configs probe.
    append_unique_path(dirs, bin_dir / ".." / RJ_INSTALL_CONFIG_RELDIR);
    append_unique_path(dirs, bin_dir / ".." / "share" / "rocjitsu" / "configs");
    append_unique_path(dirs, bin_dir / ".." / ".." / "configs");
  }

  // The configured install prefix is a fallback for non-relocated installs.
  append_unique_path(dirs, RJ_INSTALL_CONFIG_DIR);

  // Source and current-directory fallbacks are development conveniences. They are
  // intentionally after executable-local directories so packaged and build-tree
  // launches use the configs that were staged with the binary first.
  append_unique_path(dirs, RJ_SOURCE_CONFIG_DIR);
  std::error_code cwd_error;
  if (std::filesystem::path cwd = std::filesystem::current_path(cwd_error); !cwd_error) {
    append_unique_path(dirs, cwd / "emulation" / "rocjitsu" / "configs");
    append_unique_path(dirs, cwd / "configs");
  }
  return dirs;
}

void append_unique_string(std::vector<std::string> &values, std::string value) {
  if (value.empty())
    return;
  if (std::ranges::none_of(values, [&](const std::string &existing) { return existing == value; }))
    values.push_back(std::move(value));
}

std::optional<std::filesystem::path>
find_profile_config_stem(std::string_view stem, const std::vector<std::filesystem::path> &dirs) {
  const std::filesystem::path filename = std::string(stem) + ".json";
  for (const auto &dir : dirs) {
    const std::filesystem::path candidate = dir / filename;
    std::error_code exists_error;
    if (!std::filesystem::exists(candidate, exists_error) || exists_error)
      continue;
    if (std::string canonical = canonical_existing_path(candidate); !canonical.empty())
      return std::filesystem::path(std::move(canonical));
    return candidate;
  }
  return std::nullopt;
}

std::vector<std::string> profile_config_stems_for(std::string_view profile) {
  std::vector<std::string> stems;
  const std::string normalized = ascii_lower(profile);
  for (const ProfileAlias &alias : kProfileAliases) {
    if (alias.name == normalized)
      append_unique_string(stems, std::string(alias.config_stem));
  }
  append_unique_string(stems, normalized);
  return stems;
}

std::vector<std::string> known_profile_names(const std::vector<std::filesystem::path> &dirs) {
  std::vector<std::string> names;
  for (const auto &dir : dirs) {
    std::error_code error;
    std::filesystem::directory_iterator it(dir, error);
    const std::filesystem::directory_iterator end;
    for (; !error && it != end; it.increment(error)) {
      std::error_code status_error;
      if (!it->is_regular_file(status_error) || status_error)
        continue;
      if (it->path().extension() != ".json")
        continue;
      append_unique_string(names, ascii_lower(it->path().stem().string()));
    }
  }

  for (const ProfileAlias &alias : kProfileAliases) {
    if (find_profile_config_stem(alias.config_stem, dirs))
      append_unique_string(names, std::string(alias.name));
  }
  std::ranges::sort(names);
  return names;
}

std::string join_profile_names(const std::vector<std::string> &names) {
  std::string joined;
  for (const std::string &name : names) {
    if (!joined.empty())
      joined += ", ";
    joined += name;
  }
  return joined.empty() ? std::string("<none>") : joined;
}

std::string path_list_for_error(const std::vector<std::filesystem::path> &paths) {
  std::string out;
  for (const auto &path : paths) {
    if (!out.empty())
      out += ", ";
    out += path.string();
  }
  return out;
}

std::optional<std::filesystem::path> resolve_profile_config(std::string_view profile,
                                                            std::string &error) {
  const std::vector<std::filesystem::path> dirs = profile_config_search_dirs();
  for (const std::string &stem : profile_config_stems_for(profile)) {
    if (std::optional<std::filesystem::path> config = find_profile_config_stem(stem, dirs))
      return config;
  }

  error = std::format("unknown profile '{}'; known profiles: {}", profile,
                      join_profile_names(known_profile_names(dirs)));
  if (!dirs.empty())
    error += std::format("; searched: {}", path_list_for_error(dirs));
  return std::nullopt;
}

bool looks_like_path(std::string_view text) {
  return text == "." || text == ".." || text.find('/') != std::string_view::npos;
}

std::optional<std::filesystem::path>
resolve_attach_target(std::string_view target, const std::filesystem::path &default_runtime_dir,
                      std::string &error) {
  std::filesystem::path runtime_dir;
  if (target == "default") {
    runtime_dir = default_runtime_dir;
  } else {
    std::filesystem::path selected{std::string(target)};
    if (!looks_like_path(target)) {
      runtime_dir = default_runtime_dir / selected;
    } else if (selected.filename() == "daemon.sock") {
      runtime_dir = selected.parent_path();
    } else {
      runtime_dir = selected;
    }
  }

  if (runtime_dir.empty()) {
    error = "attach target resolves to an empty runtime directory";
    return std::nullopt;
  }

  std::filesystem::path socket_path = runtime_dir / "daemon.sock";
  std::error_code socket_error;
  if (!std::filesystem::is_socket(socket_path, socket_error) || socket_error) {
    error = std::format("no daemon socket at {}", socket_path.string());
    return std::nullopt;
  }

  if (std::string canonical = canonical_existing_path(runtime_dir); !canonical.empty())
    runtime_dir = std::filesystem::path(std::move(canonical));
  return runtime_dir;
}

std::string name_list(const std::vector<std::string> &names) {
  if (names.empty())
    return "(none)";
  std::string out;
  for (const std::string &name : names) {
    if (!out.empty())
      out += ", ";
    out += name;
  }
  return out;
}

void write_json_string_array(std::string_view key, const std::vector<std::string> &values,
                             bool comma = true) {
  std::cout << "    ";
  rocjitsu::cli::write_json_string(std::cout, key);
  std::cout << ": [";
  for (size_t i = 0; i < values.size(); ++i) {
    if (i != 0)
      std::cout << ", ";
    rocjitsu::cli::write_json_string(std::cout, values[i]);
  }
  std::cout << "]";
  if (comma)
    std::cout << ",";
  std::cout << "\n";
}

std::vector<std::string> discover_runtime_plugins(const std::string &runtime_lib_path) {
  if (runtime_lib_path.empty())
    return {};

  std::vector<std::string> names;
  const std::filesystem::path plugin_dir = std::filesystem::path(runtime_lib_path).parent_path();
  std::error_code error;
  std::filesystem::directory_iterator it(plugin_dir, error);
  const std::filesystem::directory_iterator end;
  for (; !error && it != end; it.increment(error)) {
    const std::string filename = it->path().filename().string();
    if (!filename.starts_with(kPluginLibraryPrefix) || !filename.ends_with(kPluginLibrarySuffix))
      continue;
    std::string name =
        filename.substr(kPluginLibraryPrefix.size(), filename.size() - kPluginLibraryPrefix.size() -
                                                         kPluginLibrarySuffix.size());
    if (!name.empty())
      names.emplace_back(std::move(name));
  }
  std::ranges::sort(names);
  names.erase(std::unique(names.begin(), names.end()), names.end());
  return names;
}

constexpr std::array<std::string_view, 7> kLaunchOptionKeys = {
    "async_helper_threads", "cpu_dispatch_threads", "cpu_thread_budget", "exec_mode",
    "gpus_per_node",        "num_threads",          "wait_checking",
};

std::vector<std::string> launch_option_key_names() {
  std::vector<std::string> names;
  names.reserve(kLaunchOptionKeys.size());
  for (std::string_view key : kLaunchOptionKeys)
    names.emplace_back(key);
  return names;
}

void print_backends(bool json, bool long_output) {
  constexpr std::string_view name = "rocjitsu";
  constexpr std::string_view description =
      "ROCm just-in-time GPU emulation backend (cycle-accurate or functional)";
  constexpr std::string_view support_reason = "software emulator; no special hardware required";
  const std::string runtime = find_interposer_lib();
  const bool installed = !runtime.empty();
  const std::vector<std::string> options = launch_option_key_names();
  const std::vector<std::string> plugins = discover_runtime_plugins(runtime);

  if (json) {
    std::cout << "[\n";
    std::cout << "  {\n";
    rocjitsu::cli::write_json_string_field(std::cout, "name", name);
    std::cout << "    \"default\": true,\n";
    rocjitsu::cli::write_json_string_field(std::cout, "version", rj_get_version_string());
    std::cout << "    \"config_version\": " << rocjitsu::config::kConfigVersion << ",\n";
    rocjitsu::cli::write_json_string_field(std::cout, "description", description);
    std::cout << "    \"installed\": " << (installed ? "true" : "false") << ",\n";
    std::cout << "    \"runtime\": {\n";
    if (installed) {
      rocjitsu::cli::write_json_string_field(std::cout, "state", "found");
      std::cout << "      ";
      rocjitsu::cli::write_json_string(std::cout, "path");
      std::cout << ": ";
      rocjitsu::cli::write_json_string(std::cout, runtime);
      std::cout << "\n";
    } else {
      rocjitsu::cli::write_json_string_field(std::cout, "state", "missing");
      std::cout << "      ";
      rocjitsu::cli::write_json_string(std::cout, "lib_name");
      std::cout << ": ";
      rocjitsu::cli::write_json_string(std::cout, "librocjitsu.so");
      std::cout << "\n";
    }
    std::cout << "    },\n";
    std::cout << "    \"support\": {\n";
    std::cout << "      \"supported\": true,\n";
    std::cout << "      \"reason\": ";
    rocjitsu::cli::write_json_string(std::cout, support_reason);
    std::cout << "\n";
    std::cout << "    },\n";
    write_json_string_array("options", options);
    rocjitsu::cli::write_json_string_field(std::cout, "plugins_source",
                                           "files found beside librocjitsu.so");
    write_json_string_array("plugins", plugins, false);
    std::cout << "  }\n";
    std::cout << "]\n";
    return;
  }

  if (long_output) {
    std::cout << name << " (default)\n";
    std::cout << "  " << description << "\n";
    std::cout << "  installed: " << (installed ? "yes" : "no") << "\n";
    std::cout << "  runtime:   " << (installed ? runtime : "not found") << "\n";
    std::cout << "  supported: yes  (" << support_reason << ")\n";
    std::cout << "  config_version: " << rocjitsu::config::kConfigVersion << "\n";
    std::cout << "  options:   " << name_list(options) << "\n";
    std::cout << "  plugins beside librocjitsu.so: " << name_list(plugins) << "\n";
    return;
  }

  std::cout << std::format("{:<13} {:<10} {:<10} DESCRIPTION\n", "NAME", "INSTALLED", "SUPPORTED");
  std::cout << std::format("{:<13} {:<10} {:<10} {}\n", "rocjitsu*", installed ? "yes" : "no",
                           "yes", description);
  std::cout << "\n* = default backend for rocjitsu launches\n";
}

void print_backends_usage() {
  std::cerr << "Usage: rocjitsu backends [-l|--long] [--json]\n"
               "\n"
               "List the launch backends this rocjitsu CLI can run.\n";
}

void print_paths(bool json) {
  const std::vector<std::filesystem::path> config_dirs = profile_config_search_dirs();
  const std::string runtime_dir = rpc_default_runtime_dir();
  const std::string daemon_socket = rpc_default_socket_path();
  const std::string config_handoff_path = rpc_default_config_file_path();

  if (json) {
    std::cout << "{\n";
    std::cout << "  \"config_search_dirs\": [\n";
    for (size_t i = 0; i < config_dirs.size(); ++i) {
      std::cout << "    ";
      rocjitsu::cli::write_json_string(std::cout, config_dirs[i].string());
      if (i + 1 != config_dirs.size())
        std::cout << ",";
      std::cout << "\n";
    }
    std::cout << "  ],\n";
    rocjitsu::cli::write_json_string_field(std::cout, "runtime_dir", runtime_dir);
    rocjitsu::cli::write_json_string_field(std::cout, "daemon_socket", daemon_socket);
    rocjitsu::cli::write_json_string_field(std::cout, "config_handoff_path", config_handoff_path,
                                           false);
    std::cout << "}\n";
    return;
  }

  std::cout << "config_search_dirs:\n";
  for (const auto &dir : config_dirs)
    std::cout << "  " << dir.string() << "\n";
  std::cout << "runtime_dir: " << runtime_dir << "\n";
  std::cout << "daemon_socket: " << daemon_socket << "\n";
  std::cout << "config_handoff_path: " << config_handoff_path << "\n";
}

void print_paths_usage() {
  std::cerr << "Usage: rocjitsu paths [--json]\n"
               "\n"
               "Print the config search roots and runtime paths the rocjitsu CLI uses.\n";
}

void cleanup_runtime_files(const std::filesystem::path &invocation_runtime_dir) {
  std::error_code error;
  std::filesystem::remove_all(invocation_runtime_dir, error);

  std::error_code parent_error;
  std::filesystem::remove(invocation_runtime_dir.parent_path(), parent_error);
}

bool daemon_socket_accepts_connections(const std::filesystem::path &socket_path) {
  std::error_code socket_error;
  if (!std::filesystem::is_socket(socket_path, socket_error) || socket_error)
    return false;

  const std::string path = socket_path.string();
  sockaddr_un address{};
  address.sun_family = AF_UNIX;
  if (path.size() >= sizeof(address.sun_path))
    return false;
  std::memcpy(address.sun_path, path.c_str(), path.size() + 1);

  const int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0);
  if (fd < 0)
    return false;
  const int result = connect(fd, reinterpret_cast<const sockaddr *>(&address), sizeof(address));
  const bool connected = result == 0 || errno == EINPROGRESS || errno == EAGAIN;
  close(fd);
  return connected;
}

// Best-effort reap of per-PID runtime dirs left behind by prior invocations that
// exited via execvp (which never returns, so cleanup_runtime_files does not run).
// Each numeric <pid> subdir of the reserved invocation root is removed if that
// PID is no longer alive, so a recycled PID cannot inherit a stale
// config_path/daemon.sock. Named daemon directories live directly under the
// runtime root and are never removed by this launcher-owned reaper.
void reap_stale_runtime_dirs(const std::filesystem::path &root) {
  // Never iterate an empty root: directory_iterator("") scans the CWD, which would
  // let this reaper remove_all unrelated numeric directories.
  if (root.empty())
    return;
  // Advance the iterator with an error_code (not the throwing operator++): another
  // launcher may remove_all an entry concurrently, and a throw here would abort the
  // launcher before exec. Best-effort — any filesystem error just ends the scan.
  std::error_code error;
  std::filesystem::directory_iterator it(root, error);
  const std::filesystem::directory_iterator end;
  for (; !error && it != end; it.increment(error)) {
    // Only real per-PID directories are reapable. Use symlink_status() (which does
    // NOT follow the link) and require a plain directory: is_directory() follows
    // symlinks, so a numeric symlink pointing at a directory would otherwise pass
    // and have its target remove_all'd — never chase a symlink out of the runtime
    // root.
    std::error_code status_error;
    auto status = std::filesystem::symlink_status(it->path(), status_error);
    if (status_error || status.type() != std::filesystem::file_type::directory)
      continue;
    const std::string name = it->path().filename().string();
    if (!std::ranges::all_of(name, [](unsigned char c) { return std::isdigit(c); }))
      continue;
    pid_t pid = 0;
    auto [ptr, parse_error] = std::from_chars(name.data(), name.data() + name.size(), pid);
    if (parse_error != std::errc{} || ptr != name.data() + name.size() || pid <= 0)
      continue;
    if (daemon_socket_accepts_connections(it->path() / "daemon.sock"))
      continue;
    // kill(pid, 0) probes existence without signalling: ESRCH means the process
    // is gone and its runtime dir is safe to reclaim. EPERM/success mean it is
    // still alive (possibly another user's PID), so leave it alone.
    if (kill(pid, 0) != 0 && errno == ESRCH) {
      std::error_code remove_error;
      std::filesystem::remove_all(it->path(), remove_error);
    }
  }
}

using KfdGpuOrdinal = rocjitsu::launcher::VisibleGpu;

std::optional<uint32_t> read_u32_file(const std::filesystem::path &path) {
  std::ifstream in(path);
  uint32_t value = 0;
  if (!(in >> value))
    return std::nullopt;
  return value;
}

std::optional<uint32_t> read_u32_property(const std::filesystem::path &path, std::string_view key) {
  std::ifstream in(path);
  std::string name;
  uint64_t value = 0;
  while (in >> name >> value) {
    if (name == key)
      return static_cast<uint32_t>(value);
  }
  return std::nullopt;
}

std::optional<uint64_t> read_u64_property(const std::filesystem::path &path, std::string_view key) {
  std::ifstream in(path);
  std::string name;
  uint64_t value = 0;
  while (in >> name >> value) {
    if (name == key)
      return value;
  }
  return std::nullopt;
}

util::FailureOr<std::vector<KfdGpuOrdinal>>
real_kfd_gpu_ordinals(util::DiagnosticEmitter emit_error) {
  std::filesystem::path nodes_dir = "/sys/devices/virtual/kfd/kfd/topology/nodes";
  std::error_code ec;
  const bool exists = std::filesystem::exists(nodes_dir, ec);
  if (ec)
    return emit_error.emit() << "cannot inspect KFD topology: " << nodes_dir << ": "
                             << ec.message();
  if (!exists)
    nodes_dir = "/sys/class/kfd/kfd/topology/nodes";

  struct KfdNodeInfo {
    uint32_t node_id = 0;
    uint32_t gpu_id = 0;
    uint32_t gfx_target_version = 0;
    uint64_t unique_id = 0;
  };

  std::vector<KfdNodeInfo> nodes;
  for (std::filesystem::directory_iterator node(nodes_dir, ec), end; node != end;
       node.increment(ec)) {
    const bool is_directory = node->is_directory(ec);
    if (ec)
      return emit_error.emit() << "cannot inspect KFD node: " << node->path() << ": "
                               << ec.message();
    if (!is_directory)
      continue;

    std::string name = node->path().filename().string();
    const std::optional<uint32_t> node_id = config::parse_uint32(name);
    if (!node_id)
      continue;

    auto gpu_id = read_u32_file(node->path() / "gpu_id");
    if (gpu_id && *gpu_id != 0) {
      const std::filesystem::path properties = node->path() / "properties";
      uint32_t gfx_target_version = read_u32_property(properties, "gfx_target_version").value_or(0);
      uint64_t unique_id = read_u64_property(properties, "unique_id").value_or(0);
      nodes.push_back({*node_id, *gpu_id, gfx_target_version, unique_id});
    }
  }
  if (ec)
    return emit_error.emit() << "cannot read KFD topology: " << nodes_dir << ": " << ec.message();

  std::ranges::sort(nodes, {}, &KfdNodeInfo::node_id);

  std::vector<KfdGpuOrdinal> gpus;
  gpus.reserve(nodes.size());
  for (uint32_t ordinal = 0; ordinal < nodes.size(); ++ordinal)
    gpus.push_back({ordinal, nodes[ordinal].gpu_id, nodes[ordinal].gfx_target_version,
                    nodes[ordinal].unique_id});
  return rocjitsu::launcher::enumerate_kfd_gpus(gpus);
}

std::optional<std::string_view> environment_value(const char *name) {
  const char *value = std::getenv(name);
  return value == nullptr ? std::nullopt : std::optional<std::string_view>(value);
}

struct KeyValueAssignment {
  std::string_view key;
  std::string_view value;
};

std::optional<KeyValueAssignment> split_key_value_option(std::string_view option,
                                                         std::string_view assignment) {
  const size_t equals = assignment.find('=');
  if (equals == std::string_view::npos) {
    std::cerr << std::format("rocjitsu: {} expects KEY=VALUE, got: {}\n", option, assignment);
    return std::nullopt;
  }
  if (equals == 0) {
    std::cerr << std::format("rocjitsu: {} key is empty in: {}\n", option, assignment);
    return std::nullopt;
  }
  return KeyValueAssignment{assignment.substr(0, equals), assignment.substr(equals + 1)};
}

bool append_env_override(std::string_view assignment,
                         std::vector<std::pair<std::string, std::string>> &overrides) {
  const std::optional<KeyValueAssignment> split = split_key_value_option("--env", assignment);
  if (!split)
    return false;
  overrides.emplace_back(std::string(split->key), std::string(split->value));
  return true;
}

bool process_grid_owns_environment_variable(std::string_view name) {
  return std::ranges::find(kProcessGridOwnedEnvironment, name) !=
         kProcessGridOwnedEnvironment.end();
}

bool reject_process_grid_environment_overrides(
    const std::vector<std::pair<std::string, std::string>> &overrides) {
  for (const auto &[name, value] : overrides) {
    (void)value;
    if (!process_grid_owns_environment_variable(name))
      continue;
    std::cerr << std::format(
        "rocjitsu: process grid owns environment variable {}; remove --env {}=... "
        "or run without process-grid options\n",
        name, name);
    return true;
  }
  return false;
}

bool config_requests_file_sink(std::string_view json) {
  flexbuffers::Builder builder;
  if (!rocjitsu::plugin_detail::flexbuffer_from_json(std::string(json), builder))
    return false;

  const flexbuffers::Reference root = flexbuffers::GetRoot(builder.GetBuffer());
  if (!root.IsMap())
    return false;
  const flexbuffers::Reference sinks = root.AsMap()["sinks"];
  if (!sinks.IsMap())
    return false;
  const flexbuffers::Reference types = sinks.AsMap()["types"];
  const flexbuffers::Reference dir = sinks.AsMap()["dir"];
  if (!types.IsVector() || !dir.IsString() || std::string_view(dir.AsString().c_str()).empty())
    return false;

  const flexbuffers::Vector items = types.AsVector();
  for (size_t i = 0; i < items.size(); ++i) {
    const flexbuffers::Reference item = items[i];
    if (item.IsString() && std::string_view(item.AsString().c_str()) == "file")
      return true;
  }
  return false;
}

bool reject_process_grid_file_sinks(std::string_view config_path) {
  util::StringDiagnostic diagnostic;
  rocjitsu::FailureOr<std::string> json =
      rocjitsu::config::read_config_file(std::string(config_path), diagnostic.emitter());
  if (json.failed())
    return false;
  if (!config_requests_file_sink(json.value()))
    return false;
  std::cerr << "rocjitsu: process grid does not support config file sinks because ranks would "
               "share the same plugin log paths; remove sinks type 'file' or run one rank\n";
  return true;
}

void set_default_environment(rocjitsu::launcher::LaunchEnvironment &environment,
                             std::string_view name, std::string_view value) {
  const std::string key(name);
  if (environment.get(key) == nullptr)
    environment.set(key, std::string(value));
}

void apply_process_grid_environment_defaults(rocjitsu::launcher::LaunchEnvironment &environment) {
  for (const auto &[name, value] : kProcessGridEnvironmentDefaults)
    set_default_environment(environment, name, value);
}

bool apply_unsigned_config_option(std::string_view key, std::string_view value,
                                  std::optional<uint32_t> &target) {
  target = config::parse_uint32(value);
  if (!target) {
    std::cerr << std::format("rocjitsu: --option {} requires an unsigned integer\n", key);
    return false;
  }
  return true;
}

std::string launch_option_key_list() {
  std::string options;
  for (std::string_view key : kLaunchOptionKeys) {
    if (!options.empty())
      options += ", ";
    options += key;
  }
  return options;
}

std::optional<uint32_t> parse_positive_uint32(std::string_view value) {
  std::optional<uint32_t> parsed = config::parse_uint32(value);
  if (!parsed || *parsed == 0)
    return std::nullopt;
  return parsed;
}

bool apply_gpus_per_node_config_option(std::string_view value_name, std::string_view value,
                                       std::optional<uint32_t> &target) {
  std::optional<uint32_t> parsed = parse_positive_uint32(value);
  if (!parsed) {
    std::cerr << std::format("rocjitsu: {} requires a positive integer\n", value_name);
    return false;
  }
  target = *parsed;
  return true;
}

bool apply_config_option(std::string_view assignment, config::LaunchOverrides &overrides) {
  const std::optional<KeyValueAssignment> split = split_key_value_option("--option", assignment);
  if (!split)
    return false;

  const std::string_view key = split->key;
  const std::string_view value = split->value;
  if (key == "exec_mode") {
    if (value != "functional" && value != "clocked") {
      std::cerr << "rocjitsu: --option exec_mode requires functional or clocked\n";
      return false;
    }
    overrides.exec_mode = std::string(value);
    return true;
  }
  if (key == "gpus_per_node") {
    return apply_gpus_per_node_config_option("--option gpus_per_node", value,
                                             overrides.gpus_per_node);
  }
  if (key == "num_threads")
    return apply_unsigned_config_option(key, value, overrides.num_threads);
  if (key == "cpu_dispatch_threads")
    return apply_unsigned_config_option(key, value, overrides.cpu_dispatch_threads);
  if (key == "async_helper_threads") {
    overrides.async_helper_threads = config::parse_async_helper_threads(value);
    if (!overrides.async_helper_threads) {
      std::cerr << "rocjitsu: --option async_helper_threads requires -1 or a nonnegative integer "
                   "up to 128\n";
      return false;
    }
    return true;
  }
  if (key == "cpu_thread_budget")
    return apply_unsigned_config_option(key, value, overrides.cpu_thread_budget);
  if (key == "wait_checking") {
    overrides.wait_checking = config::parse_wait_checking(value);
    if (!overrides.wait_checking) {
      std::cerr << "rocjitsu: --option wait_checking requires on, off, or all\n";
      return false;
    }
    return true;
  }

  std::cerr << std::format("rocjitsu: unknown --option key '{}'; known options: {}\n", key,
                           launch_option_key_list());
  return false;
}
std::optional<uint16_t> pick_head_port() {
  const int fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
  if (fd < 0)
    return std::nullopt;

  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = 0;
  if (bind(fd, reinterpret_cast<const sockaddr *>(&addr), sizeof(addr)) != 0) {
    close(fd);
    return std::nullopt;
  }

  socklen_t len = sizeof(addr);
  if (getsockname(fd, reinterpret_cast<sockaddr *>(&addr), &len) != 0) {
    close(fd);
    return std::nullopt;
  }
  close(fd);
  return ntohs(addr.sin_port);
}

void apply_process_grid_environment(rocjitsu::launcher::LaunchEnvironment &environment,
                                    const ProcessGrid &grid, uint32_t node_rank,
                                    uint32_t local_rank, uint16_t head_port) {
  const uint32_t global_rank = node_rank * grid.nproc_per_node + local_rank;
  const std::string head_addr = "127.0.0.1";
  const std::string port = std::to_string(head_port);
  environment.set("ROCJITSU_NODE_RANK", std::to_string(node_rank));
  environment.set("RANK", std::to_string(global_rank));
  environment.set("ROCJITSU_HEAD_ADDR", head_addr);
  environment.set("ROCJITSU_HEAD_PORT", port);
  environment.set("MASTER_ADDR", head_addr);
  environment.set("MASTER_PORT", port);
  environment.set("WORLD_SIZE", std::to_string(grid.world_size()));
  environment.set("LOCAL_RANK", std::to_string(grid.local_device_rank(local_rank)));
  environment.set("ROCJITSU_LOCAL_RANK", std::to_string(local_rank));
  environment.set("NCCL_HOSTID", std::format("rocjitsu-rank-{}", global_rank));
}

int child_status_to_exit_code(int status) {
  if (WIFEXITED(status))
    return WEXITSTATUS(status);
  if (WIFSIGNALED(status))
    return 128 + WTERMSIG(status);
  return 1;
}

void reraise_process_grid_signal(int signal) {
  if (signal <= 0)
    return;

  struct sigaction action {};
  action.sa_handler = SIG_DFL;
  sigemptyset(&action.sa_mask);
  sigaction(signal, &action, nullptr);

  sigset_t unblocked;
  sigemptyset(&unblocked);
  sigaddset(&unblocked, signal);
  sigprocmask(SIG_UNBLOCK, &unblocked, nullptr);
  raise(signal);
}

struct ProcessGridRank {
  pid_t pid = -1;
  pid_t pgid = -1;
  uint32_t global_rank = 0;
  bool leader_running = true;
  bool group_present = true;
  bool cleanup_started = false;
  bool cleanup_escalated = false;
  std::chrono::steady_clock::time_point cleanup_started_at{};
};

struct AdoptedProcessGridChild {
  pid_t pid = -1;
  pid_t pgid = -1;
  std::optional<uint32_t> global_rank;
  bool running = true;
  bool cleanup_started = false;
  bool cleanup_escalated = false;
  std::chrono::steady_clock::time_point cleanup_started_at{};
};

struct ProcStat {
  pid_t pid = -1;
  pid_t ppid = -1;
  pid_t pgid = -1;
  char state = 0;
};

std::optional<ProcStat> parse_proc_stat(pid_t pid, std::string_view stat_line) {
  const size_t command_end = stat_line.rfind(')');
  if (command_end == std::string::npos || command_end + 4 >= stat_line.size())
    return std::nullopt;

  ProcStat stat;
  stat.pid = pid;
  stat.state = stat_line[command_end + 2];
  std::istringstream fields{std::string(stat_line.substr(command_end + 4))};
  fields >> stat.ppid >> stat.pgid;
  if (!fields)
    return std::nullopt;
  return stat;
}

void report_process_grid_rank_failure(const ProcessGridRank &rank, int status) {
  if (WIFEXITED(status)) {
    std::cerr << std::format("rocjitsu: process-grid rank {} exited with status {}\n",
                             rank.global_rank, WEXITSTATUS(status));
    return;
  }
  if (WIFSIGNALED(status)) {
    std::cerr << std::format("rocjitsu: process-grid rank {} terminated by signal {}\n",
                             rank.global_rank, WTERMSIG(status));
    return;
  }
  std::cerr << std::format("rocjitsu: process-grid rank {} ended with unknown status\n",
                           rank.global_rank);
}

bool process_group_exists(pid_t pgid) {
  if (pgid <= 0)
    return false;
  errno = 0;
  if (kill(-pgid, 0) == 0)
    return true;
  return errno != ESRCH;
}

std::optional<ProcStat> read_proc_stat(pid_t pid) {
  std::ifstream stat_file(std::format("/proc/{}/stat", pid));
  std::string stat_line;
  if (!std::getline(stat_file, stat_line))
    return std::nullopt;

  return parse_proc_stat(pid, stat_line);
}

std::optional<ProcStat> read_proc_stat(const std::filesystem::directory_entry &entry) {
  const std::string name = entry.path().filename().string();
  if (name.empty() ||
      !std::ranges::all_of(name, [](unsigned char ch) { return std::isdigit(ch) != 0; }))
    return std::nullopt;

  pid_t pid = -1;
  const auto [end, ec] = std::from_chars(name.data(), name.data() + name.size(), pid);
  if (ec != std::errc() || end != name.data() + name.size())
    return std::nullopt;

  return read_proc_stat(pid);
}

std::optional<uint32_t> parse_process_grid_rank(std::string_view text) {
  uint32_t value = 0;
  const char *begin = text.data();
  const char *end = begin + text.size();
  const auto [parsed_end, ec] = std::from_chars(begin, end, value);
  if (ec != std::errc() || parsed_end != end)
    return std::nullopt;
  return value;
}

std::optional<uint32_t> read_process_grid_rank_from_environ(pid_t pid) {
  std::ifstream environ(std::format("/proc/{}/environ", pid), std::ios::binary);
  if (!environ)
    return std::nullopt;

  const std::string data((std::istreambuf_iterator<char>(environ)),
                         std::istreambuf_iterator<char>());
  size_t begin = 0;
  while (begin < data.size()) {
    const size_t end = data.find('\0', begin);
    const std::string_view entry(data.data() + begin,
                                 (end == std::string::npos ? data.size() : end) - begin);
    constexpr std::string_view rank_prefix = "RANK=";
    if (entry.starts_with(rank_prefix))
      return parse_process_grid_rank(entry.substr(rank_prefix.size()));
    if (end == std::string::npos)
      break;
    begin = end + 1;
  }
  return std::nullopt;
}

std::optional<bool> process_group_has_non_zombie_members(pid_t pgid) {
  if (pgid <= 0)
    return false;

  std::error_code ec;
  const std::filesystem::directory_options options =
      std::filesystem::directory_options::skip_permission_denied;
  std::filesystem::directory_iterator it("/proc", options, ec);
  if (ec)
    return std::nullopt;

  const std::filesystem::directory_iterator end;
  for (; it != end; it.increment(ec)) {
    if (ec)
      return std::nullopt;

    const std::optional<ProcStat> stat = read_proc_stat(*it);
    if (!stat || stat->pgid != pgid)
      continue;
    if (stat->state != 'Z')
      return true;
  }

  return false;
}

void refresh_process_grid_groups(std::vector<ProcessGridRank> &ranks) {
  for (ProcessGridRank &rank : ranks) {
    if (!rank.group_present)
      continue;

    if (!process_group_exists(rank.pgid)) {
      rank.group_present = false;
      continue;
    }

    if (!rank.cleanup_escalated)
      continue;

    const std::optional<bool> has_non_zombie_members =
        process_group_has_non_zombie_members(rank.pgid);
    if (has_non_zombie_members.has_value() && !*has_non_zombie_members)
      rank.group_present = false;
  }
}

bool refresh_adopted_process_grid_child(AdoptedProcessGridChild &child) {
  if (!child.running)
    return false;

  const std::optional<ProcStat> stat = read_proc_stat(child.pid);
  if (!stat) {
    child.running = false;
    return false;
  }

  child.pgid = stat->pgid;
  return true;
}

bool process_grid_has_live_work(const std::vector<ProcessGridRank> &ranks,
                                const std::vector<AdoptedProcessGridChild> &adopted_children) {
  return std::ranges::any_of(ranks,
                             [](const ProcessGridRank &rank) {
                               return rank.leader_running || rank.group_present;
                             }) ||
         std::ranges::any_of(adopted_children,
                             [](const AdoptedProcessGridChild &child) { return child.running; });
}

bool process_grid_cleanup_in_progress(
    const std::vector<ProcessGridRank> &ranks,
    const std::vector<AdoptedProcessGridChild> &adopted_children) {
  return std::ranges::any_of(ranks, &ProcessGridRank::cleanup_started) ||
         std::ranges::any_of(adopted_children, &AdoptedProcessGridChild::cleanup_started);
}

void signal_process_grid_rank(ProcessGridRank &rank, int signal) {
  if (rank.pgid <= 0 || !rank.group_present)
    return;
  if (kill(-rank.pgid, signal) != 0 && errno == ESRCH)
    rank.group_present = false;
}

bool process_grid_group_was_signaled(const std::vector<pid_t> &signaled_groups, pid_t pgid) {
  return pgid > 0 && std::ranges::find(signaled_groups, pgid) != signaled_groups.end();
}

void remember_process_grid_signaled_group(std::vector<pid_t> &signaled_groups, pid_t pgid) {
  if (pgid <= 0 || process_grid_group_was_signaled(signaled_groups, pgid))
    return;
  signaled_groups.push_back(pgid);
}

void forward_process_grid_signal(std::vector<ProcessGridRank> &ranks, int signal) {
  refresh_process_grid_groups(ranks);
  for (ProcessGridRank &rank : ranks)
    signal_process_grid_rank(rank, signal);
}

void begin_process_grid_rank_cleanup_at(ProcessGridRank &rank, int signal,
                                        std::chrono::steady_clock::time_point started_at,
                                        std::vector<pid_t> &signaled_groups) {
  if (rank.cleanup_started)
    return;
  const bool already_signaled = process_grid_group_was_signaled(signaled_groups, rank.pgid);
  if (!already_signaled) {
    const bool signal_targets_group = rank.pgid > 0 && rank.group_present;
    signal_process_grid_rank(rank, signal);
    if (signal_targets_group && rank.group_present)
      remember_process_grid_signaled_group(signaled_groups, rank.pgid);
  }
  rank.cleanup_started_at = started_at;
  rank.cleanup_started = true;
}

void begin_process_grid_rank_cleanup(ProcessGridRank &rank, int signal,
                                     std::vector<pid_t> &signaled_groups) {
  begin_process_grid_rank_cleanup_at(rank, signal, std::chrono::steady_clock::now(),
                                     signaled_groups);
}

void signal_adopted_process_grid_child(AdoptedProcessGridChild &child, int signal,
                                       std::vector<pid_t> *signaled_groups = nullptr) {
  if (!child.running)
    return;
  if (!refresh_adopted_process_grid_child(child))
    return;

  const pid_t launcher_pgid = getpgrp();
  if (child.pgid > 0 && child.pgid != launcher_pgid) {
    if (signaled_groups != nullptr && process_grid_group_was_signaled(*signaled_groups, child.pgid))
      return;
    if (kill(-child.pgid, signal) == 0 || errno != ESRCH) {
      if (signaled_groups != nullptr)
        remember_process_grid_signaled_group(*signaled_groups, child.pgid);
      return;
    }
  }

  if (kill(child.pid, signal) != 0 && errno == ESRCH)
    child.running = false;
}

void begin_adopted_process_grid_child_cleanup_at(AdoptedProcessGridChild &child, int signal,
                                                 std::chrono::steady_clock::time_point started_at,
                                                 std::vector<pid_t> &signaled_groups,
                                                 bool already_signaled = false) {
  if (child.cleanup_started)
    return;
  if (!already_signaled)
    signal_adopted_process_grid_child(child, signal, &signaled_groups);
  child.cleanup_started_at = started_at;
  child.cleanup_started = true;
}

void begin_adopted_process_grid_child_cleanup(AdoptedProcessGridChild &child, int signal,
                                              std::vector<pid_t> &signaled_groups) {
  begin_adopted_process_grid_child_cleanup_at(child, signal, std::chrono::steady_clock::now(),
                                              signaled_groups);
}

void begin_process_grid_termination(std::vector<ProcessGridRank> &ranks,
                                    std::vector<AdoptedProcessGridChild> &adopted_children,
                                    int signal, std::chrono::steady_clock::time_point started_at,
                                    std::vector<pid_t> &signaled_groups) {
  for (ProcessGridRank &rank : ranks)
    begin_process_grid_rank_cleanup_at(rank, signal, started_at, signaled_groups);

  for (AdoptedProcessGridChild &child : adopted_children) {
    if (!refresh_adopted_process_grid_child(child))
      continue;
    const bool already_signaled = process_grid_group_was_signaled(signaled_groups, child.pgid);
    begin_adopted_process_grid_child_cleanup_at(child, signal, started_at, signaled_groups,
                                                already_signaled);
  }
}

ProcessGridRank *find_adopted_process_grid_child_owner(std::vector<ProcessGridRank> &ranks,
                                                       const AdoptedProcessGridChild &child) {
  if (child.global_rank) {
    auto by_rank = std::ranges::find_if(
        ranks, [&](const ProcessGridRank &rank) { return rank.global_rank == *child.global_rank; });
    if (by_rank != ranks.end())
      return &*by_rank;
  }
  if (child.pgid > 0) {
    auto by_group = std::ranges::find_if(
        ranks, [&](const ProcessGridRank &rank) { return rank.pgid == child.pgid; });
    if (by_group != ranks.end())
      return &*by_group;
  }
  return nullptr;
}

void adopt_process_grid_children(const std::vector<ProcessGridRank> &ranks,
                                 std::vector<AdoptedProcessGridChild> &adopted_children) {
  std::error_code ec;
  const std::filesystem::directory_options options =
      std::filesystem::directory_options::skip_permission_denied;
  std::filesystem::directory_iterator it("/proc", options, ec);
  if (ec)
    return;

  const pid_t launcher_pid = getpid();
  const std::filesystem::directory_iterator end;
  for (; it != end; it.increment(ec)) {
    if (ec)
      return;

    const std::optional<ProcStat> stat = read_proc_stat(*it);
    if (!stat || stat->ppid != launcher_pid)
      continue;
    if (std::ranges::any_of(ranks, [&](const ProcessGridRank &rank) {
          return rank.leader_running && rank.pid == stat->pid;
        }))
      continue;
    if (std::ranges::any_of(adopted_children, [&](const AdoptedProcessGridChild &child) {
          return child.running && child.pid == stat->pid;
        }))
      continue;

    AdoptedProcessGridChild child{.pid = stat->pid,
                                  .pgid = stat->pgid,
                                  .global_rank = read_process_grid_rank_from_environ(stat->pid)};
    adopted_children.push_back(child);
  }
}

void start_finished_rank_cleanup(std::vector<ProcessGridRank> &ranks,
                                 std::vector<pid_t> &signaled_groups) {
  for (ProcessGridRank &rank : ranks)
    if (!rank.leader_running && rank.group_present && !rank.cleanup_started)
      begin_process_grid_rank_cleanup(rank, SIGTERM, signaled_groups);
}

void start_adopted_process_grid_child_cleanup(
    std::vector<ProcessGridRank> &ranks, std::vector<AdoptedProcessGridChild> &adopted_children,
    bool terminating, int termination_signal,
    std::optional<std::chrono::steady_clock::time_point> termination_started_at,
    std::vector<pid_t> &signaled_groups) {
  const bool any_rank_leader_running = std::ranges::any_of(ranks, &ProcessGridRank::leader_running);
  const auto now = std::chrono::steady_clock::now();
  for (AdoptedProcessGridChild &child : adopted_children) {
    if (!child.running || child.cleanup_started)
      continue;
    if (!refresh_adopted_process_grid_child(child))
      continue;

    ProcessGridRank *owner = find_adopted_process_grid_child_owner(ranks, child);
    if (terminating) {
      const bool already_signaled = process_grid_group_was_signaled(signaled_groups, child.pgid) ||
                                    (owner != nullptr && owner->cleanup_started && child.pgid > 0 &&
                                     child.pgid == owner->pgid);
      begin_adopted_process_grid_child_cleanup_at(child, termination_signal,
                                                  termination_started_at.value_or(now),
                                                  signaled_groups, already_signaled);
      continue;
    }

    if (owner != nullptr && !owner->leader_running) {
      if (!owner->cleanup_started)
        begin_process_grid_rank_cleanup(*owner, SIGTERM, signaled_groups);
      const bool already_signaled = process_grid_group_was_signaled(signaled_groups, child.pgid) ||
                                    (child.pgid > 0 && child.pgid == owner->pgid);
      begin_adopted_process_grid_child_cleanup_at(child, SIGTERM, owner->cleanup_started_at,
                                                  signaled_groups, already_signaled);
      continue;
    }

    if (owner == nullptr && !any_rank_leader_running)
      begin_adopted_process_grid_child_cleanup(child, SIGTERM, signaled_groups);
  }
}

void escalate_process_grid_cleanup(std::vector<ProcessGridRank> &ranks,
                                   std::vector<AdoptedProcessGridChild> &adopted_children) {
  const auto now = std::chrono::steady_clock::now();
  for (ProcessGridRank &rank : ranks) {
    if (!rank.cleanup_started || rank.cleanup_escalated || !rank.group_present)
      continue;
    if (now - rank.cleanup_started_at < kProcessGridTerminateGrace)
      continue;
    signal_process_grid_rank(rank, SIGKILL);
    rank.cleanup_escalated = true;
  }
  for (AdoptedProcessGridChild &child : adopted_children) {
    if (!child.cleanup_started || child.cleanup_escalated || !child.running)
      continue;
    if (now - child.cleanup_started_at < kProcessGridTerminateGrace)
      continue;
    signal_adopted_process_grid_child(child, SIGKILL);
    child.cleanup_escalated = true;
  }
}

bool reap_process_grid_children(std::vector<ProcessGridRank> &ranks,
                                std::vector<AdoptedProcessGridChild> &adopted_children,
                                int &exit_code) {
  bool start_shutdown = false;
  for (;;) {
    int status = 0;
    const pid_t done = waitpid(-1, &status, WNOHANG);
    if (done > 0) {
      auto found = std::ranges::find_if(ranks, [&](const ProcessGridRank &rank) {
        return rank.leader_running && rank.pid == done;
      });
      if (found == ranks.end()) {
        auto adopted =
            std::ranges::find_if(adopted_children, [&](const AdoptedProcessGridChild &child) {
              return child.running && child.pid == done;
            });
        if (adopted != adopted_children.end())
          adopted->running = false;
        continue;
      }
      found->leader_running = false;
      const int child_exit = child_status_to_exit_code(status);
      if (child_exit != 0 && exit_code == 0) {
        report_process_grid_rank_failure(*found, status);
        exit_code = child_exit;
        start_shutdown = true;
      }
      continue;
    }
    if (done == 0)
      return start_shutdown;
    if (errno == EINTR)
      continue;
    if (errno == ECHILD) {
      if (std::ranges::any_of(ranks, &ProcessGridRank::leader_running)) {
        std::cerr << "rocjitsu: lost process-grid child status while ranks were still tracked\n";
        if (exit_code == 0)
          exit_code = 1;
        for (ProcessGridRank &rank : ranks)
          rank.leader_running = false;
        return true;
      }
      for (AdoptedProcessGridChild &child : adopted_children)
        child.running = false;
      return start_shutdown;
    }
    std::cerr << std::format("rocjitsu: waitpid failed: {}\n", strerror(errno));
    if (exit_code == 0)
      exit_code = 1;
    return true;
  }
}

int wait_for_process_grid(std::vector<ProcessGridRank> ranks, const sigset_t &control_signals,
                          int &handled_signal, std::vector<pid_t> signaled_groups = {},
                          int initial_exit_code = 0, int initial_shutdown_signal = 0) {
  int exit_code = initial_exit_code;
  bool terminating = false;
  int termination_signal = SIGTERM;
  std::optional<std::chrono::steady_clock::time_point> termination_started_at;
  std::vector<AdoptedProcessGridChild> adopted_children;
  auto begin_termination = [&](int signal) {
    if (terminating)
      return;
    const auto started_at = std::chrono::steady_clock::now();
    termination_signal = signal;
    termination_started_at = started_at;
    begin_process_grid_termination(ranks, adopted_children, signal, started_at, signaled_groups);
    terminating = true;
    refresh_process_grid_groups(ranks);
  };
  if (initial_shutdown_signal != 0) {
    handled_signal = initial_shutdown_signal;
    begin_termination(initial_shutdown_signal);
  }

  for (;;) {
    if (reap_process_grid_children(ranks, adopted_children, exit_code))
      begin_termination(SIGTERM);

    start_finished_rank_cleanup(ranks, signaled_groups);
    adopt_process_grid_children(ranks, adopted_children);
    start_adopted_process_grid_child_cleanup(ranks, adopted_children, terminating,
                                             termination_signal, termination_started_at,
                                             signaled_groups);
    refresh_process_grid_groups(ranks);
    escalate_process_grid_cleanup(ranks, adopted_children);
    refresh_process_grid_groups(ranks);
    if (!process_grid_has_live_work(ranks, adopted_children))
      break;

    const int timeout_ms = process_grid_cleanup_in_progress(ranks, adopted_children)
                               ? kProcessGridCleanupPollTimeoutMs
                               : kProcessGridIdlePollTimeoutMs;
    const timespec timeout{.tv_sec = timeout_ms / 1000,
                           .tv_nsec = (timeout_ms % 1000) * 1'000'000L};
    const int signal = sigtimedwait(&control_signals, nullptr, &timeout);
    if (signal == SIGCHLD) {
      continue;
    }
    if (signal == SIGUSR1 || signal == SIGUSR2) {
      forward_process_grid_signal(ranks, signal);
      continue;
    }
    if (signal == SIGINT || signal == SIGTERM) {
      if (exit_code == 0)
        exit_code = 128 + signal;
      handled_signal = signal;
      begin_termination(signal);
    } else if (signal < 0 && errno != EAGAIN && errno != EINTR) {
      std::cerr << std::format("rocjitsu: sigtimedwait failed: {}\n", strerror(errno));
      if (exit_code == 0)
        exit_code = 1;
      begin_termination(SIGTERM);
    }
  }

  return exit_code;
}

bool configure_process_grid_stdin(bool inherit_stdin) {
  if (inherit_stdin)
    return true;

  const int dev_null = open("/dev/null", O_RDONLY | O_CLOEXEC);
  if (dev_null < 0) {
    std::cerr << std::format("rocjitsu: failed to open /dev/null for process-grid stdin: {}\n",
                             strerror(errno));
    return false;
  }
  const int result = dup2(dev_null, STDIN_FILENO);
  const int saved_errno = errno;
  close(dev_null);
  if (result < 0) {
    errno = saved_errno;
    std::cerr << std::format("rocjitsu: failed to redirect process-grid stdin: {}\n",
                             strerror(errno));
    return false;
  }
  return true;
}

sigset_t process_grid_control_signals() {
  sigset_t control_signals;
  sigemptyset(&control_signals);
  sigaddset(&control_signals, SIGINT);
  sigaddset(&control_signals, SIGTERM);
  sigaddset(&control_signals, SIGUSR1);
  sigaddset(&control_signals, SIGUSR2);
  sigaddset(&control_signals, SIGCHLD);
  return control_signals;
}

int run_process_grid_supervisor(char *const app_argv[],
                                rocjitsu::launcher::LaunchEnvironment &environment,
                                const ProcessGrid &grid, uint16_t head_port,
                                const sigset_t &rank_signal_mask,
                                const struct sigaction &rank_sigchld_action) {
  int previous_subreaper = 0;
  bool changed_subreaper = false;
  if (prctl(PR_GET_CHILD_SUBREAPER, &previous_subreaper) != 0) {
    std::cerr << std::format("rocjitsu: prctl(PR_GET_CHILD_SUBREAPER) failed: {}\n",
                             strerror(errno));
    return 1;
  }
  if (previous_subreaper == 0) {
    if (prctl(PR_SET_CHILD_SUBREAPER, 1) != 0) {
      std::cerr << std::format("rocjitsu: prctl(PR_SET_CHILD_SUBREAPER) failed: {}\n",
                               strerror(errno));
      return 1;
    }
    changed_subreaper = true;
  }

  sigset_t control_signals = process_grid_control_signals();

  sigset_t supervisor_previous_signals;
  if (sigprocmask(SIG_BLOCK, &control_signals, &supervisor_previous_signals) != 0) {
    std::cerr << std::format("rocjitsu: failed to block process-grid signals: {}\n",
                             strerror(errno));
    if (changed_subreaper)
      prctl(PR_SET_CHILD_SUBREAPER, 0);
    return 1;
  }

  auto restore_launcher_state = [&]() {
    sigprocmask(SIG_SETMASK, &supervisor_previous_signals, nullptr);
    if (changed_subreaper)
      prctl(PR_SET_CHILD_SUBREAPER, 0);
  };
  int handled_signal = 0;
  auto finish_supervisor = [&](int exit_code) {
    restore_launcher_state();
    if (handled_signal != 0)
      reraise_process_grid_signal(handled_signal);
    return exit_code;
  };

  const pid_t launcher_pid = getpid();
  const bool inherit_stdin = grid.world_size() == 1 && !isatty(STDIN_FILENO);
  std::vector<ProcessGridRank> children;
  std::vector<AdoptedProcessGridChild> adopted_children;
  std::vector<pid_t> signaled_groups;
  children.reserve(grid.world_size());
  for (uint32_t node_rank = 0; node_rank < grid.num_nodes; ++node_rank) {
    for (uint32_t local_rank = 0; local_rank < grid.nproc_per_node; ++local_rank) {
      apply_process_grid_environment(environment, grid, node_rank, local_rank, head_port);
      pid_t child = fork();
      if (child < 0) {
        std::cerr << std::format("rocjitsu: fork failed: {}\n", strerror(errno));
        const int exit_code =
            wait_for_process_grid(std::move(children), control_signals, handled_signal,
                                  std::move(signaled_groups), 1, SIGTERM);
        return finish_supervisor(exit_code);
      }
      if (child == 0) {
        sigaction(SIGCHLD, &rank_sigchld_action, nullptr);
        if (prctl(PR_SET_PDEATHSIG, SIGTERM) != 0) {
          std::cerr << std::format("rocjitsu: prctl(PR_SET_PDEATHSIG) failed: {}\n",
                                   strerror(errno));
          _exit(127);
        }
        if (getppid() != launcher_pid)
          _exit(128 + SIGTERM);
        if (setpgid(0, 0) != 0) {
          std::cerr << std::format("rocjitsu: setpgid failed: {}\n", strerror(errno));
          _exit(127);
        }
        sigprocmask(SIG_SETMASK, &rank_signal_mask, nullptr);
        if (!configure_process_grid_stdin(inherit_stdin))
          _exit(127);
        rocjitsu::launcher::execvp_with_environment(app_argv[0], app_argv, environment);
        std::cerr << std::format("rocjitsu: execvp failed: {}\n", strerror(errno));
        _exit(127);
      }
      const int setpgid_result = setpgid(child, child);
      if (setpgid_result != 0 && errno != EACCES && errno != ESRCH) {
        std::cerr << std::format("rocjitsu: setpgid failed: {}\n", strerror(errno));
        kill(child, SIGTERM);
        children.push_back(
            ProcessGridRank{.pid = child,
                            .pgid = child,
                            .global_rank = node_rank * grid.nproc_per_node + local_rank});
        const int exit_code =
            wait_for_process_grid(std::move(children), control_signals, handled_signal,
                                  std::move(signaled_groups), 1, SIGTERM);
        return finish_supervisor(exit_code);
      }
      children.push_back(
          ProcessGridRank{.pid = child,
                          .pgid = child,
                          .global_rank = node_rank * grid.nproc_per_node + local_rank});

      const timespec no_wait{.tv_sec = 0, .tv_nsec = 0};
      const int pending_signal = sigtimedwait(&control_signals, nullptr, &no_wait);
      if (pending_signal == SIGCHLD) {
        int exit_code = 0;
        if (reap_process_grid_children(children, adopted_children, exit_code)) {
          exit_code = wait_for_process_grid(std::move(children), control_signals, handled_signal,
                                            std::move(signaled_groups), exit_code, SIGTERM);
          return finish_supervisor(exit_code);
        }
        start_finished_rank_cleanup(children, signaled_groups);
        refresh_process_grid_groups(children);
        continue;
      }
      if (pending_signal == SIGUSR1 || pending_signal == SIGUSR2) {
        forward_process_grid_signal(children, pending_signal);
        continue;
      }
      if (pending_signal == SIGINT || pending_signal == SIGTERM) {
        const int exit_code =
            wait_for_process_grid(std::move(children), control_signals, handled_signal,
                                  std::move(signaled_groups), 128 + pending_signal, pending_signal);
        return finish_supervisor(exit_code);
      }
      if (pending_signal < 0 && errno != EAGAIN && errno != EINTR) {
        std::cerr << std::format("rocjitsu: sigtimedwait failed: {}\n", strerror(errno));
        const int exit_code =
            wait_for_process_grid(std::move(children), control_signals, handled_signal,
                                  std::move(signaled_groups), 1, SIGTERM);
        return finish_supervisor(exit_code);
      }
    }
  }
  const int exit_code = wait_for_process_grid(std::move(children), control_signals, handled_signal,
                                              std::move(signaled_groups));
  return finish_supervisor(exit_code);
}

int launch_process_grid(char *const app_argv[], rocjitsu::launcher::LaunchEnvironment &environment,
                        const ProcessGrid &grid, uint16_t head_port) {
  struct sigaction previous_sigchld {};
  if (sigaction(SIGCHLD, nullptr, &previous_sigchld) != 0) {
    std::cerr << std::format("rocjitsu: failed to inspect SIGCHLD disposition: {}\n",
                             strerror(errno));
    return 1;
  }

  const bool reset_sigchld =
      previous_sigchld.sa_handler == SIG_IGN || (previous_sigchld.sa_flags & SA_NOCLDWAIT) != 0;
  if (reset_sigchld) {
    struct sigaction default_sigchld {};
    default_sigchld.sa_handler = SIG_DFL;
    sigemptyset(&default_sigchld.sa_mask);
    if (sigaction(SIGCHLD, &default_sigchld, nullptr) != 0) {
      std::cerr << std::format("rocjitsu: failed to reset SIGCHLD for process grid: {}\n",
                               strerror(errno));
      return 1;
    }
  }

  sigset_t control_signals = process_grid_control_signals();
  sigset_t previous_signals;
  if (sigprocmask(SIG_BLOCK, &control_signals, &previous_signals) != 0) {
    std::cerr << std::format("rocjitsu: failed to block process-grid signals: {}\n",
                             strerror(errno));
    if (reset_sigchld)
      sigaction(SIGCHLD, &previous_sigchld, nullptr);
    return 1;
  }

  auto restore_launcher_state = [&]() {
    sigprocmask(SIG_SETMASK, &previous_signals, nullptr);
    if (reset_sigchld)
      sigaction(SIGCHLD, &previous_sigchld, nullptr);
  };

  const pid_t launcher_pid = getpid();
  // Keep the subreaper in a fresh child so children inherited across exec remain
  // outside process-grid cleanup.
  const pid_t supervisor = fork();
  if (supervisor < 0) {
    std::cerr << std::format("rocjitsu: fork failed: {}\n", strerror(errno));
    restore_launcher_state();
    return 1;
  }

  if (supervisor == 0) {
    if (prctl(PR_SET_PDEATHSIG, SIGTERM) != 0) {
      std::cerr << std::format("rocjitsu: prctl(PR_SET_PDEATHSIG) failed: {}\n", strerror(errno));
      _exit(127);
    }
    if (getppid() != launcher_pid)
      _exit(128 + SIGTERM);
    const int exit_code = run_process_grid_supervisor(app_argv, environment, grid, head_port,
                                                      previous_signals, previous_sigchld);
    _exit(exit_code);
  }

  int exit_code = 1;
  int forwarded_shutdown_signal = 0;
  int reraise_signal = 0;
  for (;;) {
    int status = 0;
    const pid_t done = waitpid(supervisor, &status, WNOHANG);
    if (done == supervisor) {
      if (WIFSIGNALED(status))
        reraise_signal = WTERMSIG(status);
      exit_code = child_status_to_exit_code(status);
      break;
    }
    if (done < 0) {
      if (errno == EINTR)
        continue;
      std::cerr << std::format("rocjitsu: waitpid failed: {}\n", strerror(errno));
      break;
    }

    const timespec timeout{.tv_sec = 0, .tv_nsec = kProcessGridCleanupPollTimeoutMs * 1'000'000L};
    const int signal = sigtimedwait(&control_signals, nullptr, &timeout);
    if (signal == SIGCHLD)
      continue;
    if (signal == SIGINT || signal == SIGTERM || signal == SIGUSR1 || signal == SIGUSR2) {
      if ((signal == SIGINT || signal == SIGTERM) && forwarded_shutdown_signal == 0)
        forwarded_shutdown_signal = signal;
      if (kill(supervisor, signal) != 0 && errno != ESRCH) {
        std::cerr << std::format("rocjitsu: failed to signal process-grid supervisor: {}\n",
                                 strerror(errno));
        kill(supervisor, SIGTERM);
      }
      continue;
    }
    if (signal < 0 && errno != EAGAIN && errno != EINTR) {
      std::cerr << std::format("rocjitsu: sigtimedwait failed: {}\n", strerror(errno));
      kill(supervisor, SIGTERM);
    }
  }

  restore_launcher_state();
  if (reraise_signal == 0 && forwarded_shutdown_signal != 0 &&
      exit_code == 128 + forwarded_shutdown_signal)
    reraise_signal = forwarded_shutdown_signal;
  if (reraise_signal != 0)
    reraise_process_grid_signal(reraise_signal);
  return exit_code;
}

bool validate_workdir(const std::filesystem::path &workdir) {
  std::error_code status_error;
  const std::filesystem::file_status status = std::filesystem::status(workdir, status_error);
  if (status_error) {
    if (status_error == std::errc::no_such_file_or_directory ||
        status_error == std::errc::not_a_directory) {
      std::cerr << std::format("rocjitsu: --workdir {}: directory does not exist\n",
                               workdir.string());
      return false;
    }
    std::cerr << std::format("rocjitsu: --workdir {}: {}\n", workdir.string(),
                             status_error.message());
    return false;
  }
  if (!std::filesystem::exists(status)) {
    std::cerr << std::format("rocjitsu: --workdir {}: directory does not exist\n",
                             workdir.string());
    return false;
  }
  if (!std::filesystem::is_directory(status)) {
    std::cerr << std::format("rocjitsu: --workdir {}: not a directory\n", workdir.string());
    return false;
  }
  return true;
}

bool reject_dbt_guest_simulator_config_override(bool override_enabled, std::string_view option_name,
                                                std::string_view config_field,
                                                const config::DbtGuestConfig &dbt_guest) {
  if (!override_enabled || !dbt_guest.enabled || dbt_guest.host.simulator_config_path.empty())
    return false;
  std::cerr << std::format("rocjitsu: {} cannot be combined with a dbt_guest simulator_config; "
                           "set {} in {} instead\n",
                           option_name, config_field, dbt_guest.host.simulator_config_path);
  return true;
}

void preserve_clear_environment_defaults(rocjitsu::launcher::LaunchEnvironment &environment) {
  constexpr std::array<std::string_view, 9> kPreservedNames = {
      "PATH", "HOME", "TERM", "USER", "LOGNAME", "SHELL", "LANG", "LC_ALL", "TMPDIR",
  };

  for (std::string_view name : kPreservedNames) {
    const std::string key(name);
    if (std::optional<std::string_view> value = environment_value(key.c_str()))
      environment.set(key, std::string(*value));
  }
}

std::filesystem::path absolute_runtime_path(std::filesystem::path path) {
  if (path.is_relative())
    path = std::filesystem::absolute(path);
  return path;
}

std::filesystem::path runtime_dir_from_values(std::optional<std::string_view> rocjitsu_runtime_dir,
                                              std::optional<std::string_view> xdg_runtime_dir) {
  return std::filesystem::path(rpc_default_runtime_dir(rocjitsu_runtime_dir, xdg_runtime_dir));
}

std::filesystem::path runtime_dir_from_process_environment() {
  return runtime_dir_from_values(environment_value("ROCJITSU_RUNTIME_DIR"),
                                 environment_value("XDG_RUNTIME_DIR"));
}

std::optional<std::string_view>
launch_environment_value(const rocjitsu::launcher::LaunchEnvironment &environment,
                         const char *name) {
  const char *value = environment.get(name);
  return value == nullptr ? std::nullopt : std::optional<std::string_view>(value);
}

std::filesystem::path
runtime_dir_from_launch_environment(const rocjitsu::launcher::LaunchEnvironment &environment,
                                    const std::filesystem::path &fallback_runtime_dir) {
  const std::optional<std::string_view> rocjitsu_runtime_dir =
      launch_environment_value(environment, "ROCJITSU_RUNTIME_DIR");
  const std::optional<std::string_view> xdg_runtime_dir =
      launch_environment_value(environment, "XDG_RUNTIME_DIR");
  if (rocjitsu_runtime_dir || xdg_runtime_dir)
    return runtime_dir_from_values(rocjitsu_runtime_dir, xdg_runtime_dir);
  return fallback_runtime_dir;
}

bool set_process_runtime_dir(const std::filesystem::path &runtime_dir) {
  const std::string value = runtime_dir.string();
  if (setenv("ROCJITSU_RUNTIME_DIR", value.c_str(), 1) == 0)
    return true;
  std::cerr << std::format("rocjitsu: failed to set runtime directory: {}\n", strerror(errno));
  return false;
}

std::vector<std::string> gdb_wrapped_arguments(char *const app_argv[],
                                               const std::vector<std::string> &commands) {
  std::vector<std::string> args;
  args.emplace_back("rocgdb");
  if (!commands.empty())
    args.emplace_back("--batch");
  args.emplace_back("-ex");
  args.emplace_back("set breakpoint pending on");
  for (const std::string &command : commands) {
    args.emplace_back("-ex");
    args.push_back(command);
  }
  args.emplace_back("--args");
  for (char *const *arg = app_argv; *arg != nullptr; ++arg)
    args.emplace_back(*arg);
  return args;
}

std::vector<char *> argv_pointers(std::vector<std::string> &args) {
  std::vector<char *> pointers;
  pointers.reserve(args.size() + 1);
  for (std::string &arg : args)
    pointers.push_back(arg.data());
  pointers.push_back(nullptr);
  return pointers;
}

bool reject_hardware_dbt_overrides(const config::LaunchOverrides &overrides) {
  if (overrides.empty())
    return false;
  if (overrides.exec_mode) {
    std::cerr << "rocjitsu: --exec-mode cannot be combined with hardware-backed dbt_guest\n";
    return true;
  }
  if (overrides.gpus_per_node) {
    std::cerr << "rocjitsu: --gpus-per-node cannot be combined with hardware-backed dbt_guest\n";
    return true;
  }
  if (!overrides.plugins.empty()) {
    std::cerr << "rocjitsu: --plugin cannot be combined with hardware-backed dbt_guest\n";
    return true;
  }
  if (overrides.cpu_thread_budget) {
    std::cerr
        << "rocjitsu: --cpu-thread-budget cannot be combined with hardware-backed dbt_guest\n";
    return true;
  }
  if (overrides.arithmetic_semantics) {
    std::cerr << "rocjitsu: --bit-exact applies to CPU arithmetic, not hardware DBT execution\n";
    return true;
  }
  if (overrides.wait_checking) {
    std::cerr << "rocjitsu: --wait-checking cannot be combined with hardware-backed dbt_guest\n";
    return true;
  }
  if (overrides.num_threads) {
    std::cerr << "rocjitsu: --option num_threads cannot be combined with hardware-backed "
                 "dbt_guest\n";
    return true;
  }
  if (overrides.cpu_dispatch_threads) {
    std::cerr << "rocjitsu: --option cpu_dispatch_threads cannot be combined with hardware-backed "
                 "dbt_guest\n";
    return true;
  }
  if (overrides.async_helper_threads) {
    std::cerr << "rocjitsu: --option async_helper_threads cannot be combined with hardware-backed "
                 "dbt_guest\n";
    return true;
  }
  std::cerr << "rocjitsu: launch config overrides cannot be combined with hardware-backed "
               "dbt_guest\n";
  return true;
}

bool reject_dbt_guest_launch_overrides(const config::LaunchOverrides &overrides,
                                       const config::DbtGuestConfig &dbt_guest) {
  if (!dbt_guest.enabled || overrides.empty())
    return false;
  if (dbt_guest.host.backend == rocjitsu::config::DbtExecutionBackend::Hardware)
    return reject_hardware_dbt_overrides(overrides);

  // A dbt_guest simulator_config is resolved relative to the config naming it,
  // and it, not this config, is what the host VM is built from. Moving overrides
  // onto a copy would therefore both break that path and miss the config they
  // must reach.
  if (reject_dbt_guest_simulator_config_override(overrides.exec_mode.has_value(), "--exec-mode",
                                                 "exec_mode", dbt_guest))
    return true;
  if (reject_dbt_guest_simulator_config_override(overrides.gpus_per_node.has_value(),
                                                 "--gpus-per-node", "vm.gpu.num_gpus", dbt_guest))
    return true;
  if (reject_dbt_guest_simulator_config_override(!overrides.plugins.empty(), "--plugin", "plugins",
                                                 dbt_guest))
    return true;
  if (reject_dbt_guest_simulator_config_override(overrides.cpu_thread_budget.has_value(),
                                                 "--cpu-thread-budget", "cpu_thread_budget",
                                                 dbt_guest))
    return true;
  if (reject_dbt_guest_simulator_config_override(overrides.arithmetic_semantics.has_value(),
                                                 "--bit-exact", "arithmetic.semantics", dbt_guest))
    return true;
  if (reject_dbt_guest_simulator_config_override(overrides.wait_checking.has_value(),
                                                 "--wait-checking", "wait_checking", dbt_guest))
    return true;
  if (reject_dbt_guest_simulator_config_override(overrides.num_threads.has_value(),
                                                 "--option num_threads", "num_threads", dbt_guest))
    return true;
  if (reject_dbt_guest_simulator_config_override(overrides.cpu_dispatch_threads.has_value(),
                                                 "--option cpu_dispatch_threads",
                                                 "cpu_dispatch_threads", dbt_guest))
    return true;
  if (reject_dbt_guest_simulator_config_override(overrides.async_helper_threads.has_value(),
                                                 "--option async_helper_threads",
                                                 "async_helper_threads", dbt_guest))
    return true;
  if (!dbt_guest.host.simulator_config_path.empty()) {
    std::cerr << std::format("rocjitsu: launch config overrides cannot be combined with a "
                             "dbt_guest simulator_config; set them in {} instead\n",
                             dbt_guest.host.simulator_config_path);
    return true;
  }
  return false;
}

/// @brief Resolve automatic host selection once for every DBT runtime layer.
bool resolve_host_gpu(rocjitsu::config::DbtGuestConfig *dbt_guest,
                      const std::vector<KfdGpuOrdinal> &topology,
                      std::optional<std::string_view> rocr_visible,
                      std::optional<std::string_view> hip_visible,
                      std::optional<std::string_view> cuda_visible) {
  const std::vector<KfdGpuOrdinal> visible_gpus =
      rocjitsu::launcher::effective_visible_gpus(topology, rocr_visible, hip_visible, cuda_visible);

  std::optional<uint32_t> target_version =
      rocjitsu::kmd::gfx_target_version_from_name(dbt_guest->host.isa);
  if (!target_version) {
    std::cerr << std::format("rocjitsu: unrecognized dbt_guest.host_isa '{}'\n",
                             dbt_guest->host.isa);
    return false;
  }

  const rocjitsu::launcher::HostSelection selection =
      rocjitsu::launcher::select_host_gpu(visible_gpus, dbt_guest->host.gpu_id, *target_version);
  if (selection.status == rocjitsu::launcher::HostSelectionStatus::Selected) {
    dbt_guest->host.gpu_id = selection.gpu_id;
    return true;
  }
  if (selection.status == rocjitsu::launcher::HostSelectionStatus::ExplicitGpuHidden) {
    std::cerr << std::format(
        "rocjitsu: dbt_guest.host_gpu_id {} is hidden by ROCm device visibility settings\n",
        dbt_guest->host.gpu_id);
    return false;
  }
  if (selection.status == rocjitsu::launcher::HostSelectionStatus::ExplicitGpuIsaMismatch) {
    std::cerr << std::format("rocjitsu: dbt_guest.host_gpu_id {} does not match host_isa '{}'\n",
                             dbt_guest->host.gpu_id, dbt_guest->host.isa);
    return false;
  }

  std::cerr << std::format("rocjitsu: no host GPU matches dbt_guest.host_isa '{}'\n",
                           dbt_guest->host.isa);
  return false;
}

util::FailureOr<std::vector<KfdGpuOrdinal>>
dbt_execution_gpu_ordinals(const std::string &dbt_config_path,
                           const rocjitsu::config::DbtGuestConfig &dbt_guest,
                           util::DiagnosticEmitter emit_error) {
  if (dbt_guest.host.backend == rocjitsu::config::DbtExecutionBackend::Hardware)
    return real_kfd_gpu_ordinals(emit_error);

  const std::string host_config_path = rocjitsu::config::resolve_dbt_host_config_path(
      dbt_config_path, dbt_guest.host.simulator_config_path);
  auto maybe_loaded =
      rocjitsu::config::load_config(host_config_path, rocjitsu::kEmbeddedSchema, emit_error);
  if (maybe_loaded.failed())
    return util::Result::failure();
  const auto &loaded = maybe_loaded.value();
  std::vector<rocjitsu::config::KfdDeviceConfig> devices = loaded.devices;
  if (devices.empty() && loaded.device.present)
    devices.push_back(loaded.device);

  std::vector<KfdGpuOrdinal> gpus;
  for (uint32_t ordinal = 0; ordinal < devices.size(); ++ordinal) {
    const auto &device = devices[ordinal];
    gpus.push_back({ordinal, device.gpu_id, device.gfx_target_version, device.unique_id});
  }
  return rocjitsu::launcher::enumerate_kfd_gpus(gpus);
}

rocjitsu::FailureOr<bool> config_requires_execution_plugins(const std::string &config_path,
                                                            util::DiagnosticEmitter emit_error) {
  rocjitsu::FailureOr<std::string> json =
      rocjitsu::config::read_config_file(config_path, emit_error);
  if (json.failed())
    return util::Result::failure();
  return rocjitsu::config::json_requires_execution_plugins(json.value(), emit_error);
}

rocjitsu::FailureOr<uint32_t> selected_gpu_count_from_config(const std::string &config_path,
                                                             util::DiagnosticEmitter emit_error) {
  rocjitsu::FailureOr<std::string> json =
      rocjitsu::config::read_config_file(config_path, emit_error);
  if (json.failed())
    return util::Result::failure();

  rocjitsu::FailureOr<std::string> local_node =
      rocjitsu::config::with_parsed_simulation_config_json(
          json.value(), rocjitsu::kEmbeddedSchema, emit_error,
          [](const auto *config) -> rocjitsu::FailureOr<std::string> {
            return config->local_node() ? config->local_node()->str() : std::string{};
          });
  if (local_node.failed())
    return util::Result::failure();

  rocjitsu::FailureOr<rocjitsu::config::SystemGraph> graph =
      rocjitsu::config::load_system_graph_from_string(json.value(), rocjitsu::kEmbeddedSchema,
                                                      emit_error);
  if (graph.failed())
    return util::Result::failure();
  rocjitsu::FailureOr<std::span<const rocjitsu::config::SystemGpuInstance>> gpus =
      graph.value().local_gpus(emit_error, local_node.value());
  if (gpus.failed())
    return util::Result::failure();
  return static_cast<uint32_t>(gpus.value().size());
}

void print_usage() {
  std::cerr
      << "Usage: rocjitsu [options] -- <app> [args...]\n"
         "       rocjitsu [options] --daemon\n"
         "       rocjitsu --attach <id_or_path> [options] -- <app> [args...]\n"
         "       rocjitsu paths [--json]\n"
         "       rocjitsu backends [-l|--long] [--json]\n"
         "       rocjitsu [options] --vfio-socket <path> [--vfio-socket <path> ...]\n"
         "\n"
         "Modes:\n"
         "  rocjitsu --config foo.json -- ./app          Local mode (in-process simulation)\n"
         "  rocjitsu --profile "
      << kDefaultProfile
      << " -- ./app          Run with a bundled profile config\n"
         "  rocjitsu --exec-mode clocked --thread-budget-table\n"
         "                                               Inspect clocked launch planning\n"
         "  rocjitsu --gpus-per-node 2 -- ./app         Set a legacy config GPU count\n"
         "  rocjitsu --num-nodes 2 --nproc-per-node 4 -- ./app\n"
         "                                               Run a local process grid\n"
         "  rocjitsu --daemon --config foo.json -- ./app Daemon mode (fork daemon + launch app)\n"
         "  rocjitsu --daemon --config foo.json          Daemon-only (run server)\n"
         "  rocjitsu --attach default -- ./app           Attach to a running daemon\n"
         "  rocjitsu --config foo.json --vfio-socket <path>\n"
         "                                               Serve a PCI device to a VMM\n"
         "  rocjitsu --config foo.json --vfio-socket /tmp/gpu0.sock --vfio-socket /tmp/gpu1.sock\n"
         "                                               Serve a multi-GPU node to a VMM\n"
         "  rocjitsu paths [--json]                      Print config/runtime paths\n"
         "  rocjitsu backends [-l|--long] [--json]       List backend support\n"
         "\n"
         "Options:\n"
         "  --config <path>   Simulation config JSON. Cannot be combined with --profile.\n"
         "  --profile <name>  Bundled profile config to run. Defaults to "
      << kDefaultProfile
      << " outside attach mode.\n"
         "  --node <id>      Select one local node from a system manifest. Not available\n"
         "                    with --attach or dbt_guest mode.\n"
         "  --exec-mode <mode>\n"
         "                    Override the top-level config exec_mode: functional or clocked.\n"
         "  --plugin <name>   Require an execution plugin for this launch. If the\n"
         "                    config has no entry for it, built-in defaults are used.\n"
         "                    Repeatable. Not available with --attach, --vfio-socket,\n"
         "                    or dbt_guest mode.\n"
         "  --gpus-per-node <n>\n"
         "                    Set vm.gpu.num_gpus for legacy configs. With a system\n"
         "                    manifest, the selected node must already have this count.\n"
         "  --num-nodes <n>  Number of local rank groups to launch; this does not model\n"
         "                    separate machines. Supplying either grid option starts a\n"
         "                    supervisor; omitted dimensions default to 1.\n"
         "                    Omitting both grid options runs the app directly.\n"
         "  --nproc-per-node <n>, --nproc_per_node <n>\n"
         "                    Number of workload processes per node. Even n=1 uses the\n"
         "                    supervisor, sets rank env, and cannot combine with --gdb.\n"
         "                    Each process gets RANK, LOCAL_RANK, WORLD_SIZE,\n"
         "                    MASTER_ADDR/PORT, ROCJITSU_* rank vars, and NCCL_HOSTID.\n"
         "                    LOCAL_RANK names a HIP device ordinal inside that rank's\n"
         "                    private simulator; ROCJITSU_LOCAL_RANK records its launch\n"
         "                    slot within the local rank group.\n"
         "  --daemon         Run a daemon, optionally launching an application.\n"
         "  --attach <id_or_path>\n"
         "                    Attach to an existing daemon target: default, an ID under\n"
         "                    the default runtime directory, a runtime directory path,\n"
         "                    or a daemon.sock path.\n"
         "  --env KEY=VALUE  Add or replace an environment variable for the launched app.\n"
         "  --clear-env-vars Start the launched app with a scrubbed environment that\n"
         "                    keeps process/session basics: PATH, HOME, TERM, USER,\n"
         "                    LOGNAME, SHELL, LANG, LC_ALL, and TMPDIR; apply --env after.\n"
         "  --workdir <dir>  Run the launched app from this existing directory.\n"
         "  --gdb           Run the launched app under rocgdb. Unless --attach is used,\n"
         "                    this starts a daemon so rocgdb and the app share a backend.\n"
         "  --gdb-ex <cmd>  Extra rocgdb command to run before the program. May be repeated\n"
         "                    and implies --gdb; command lists run rocgdb in batch mode.\n"
         "  --option KEY=VALUE, -o KEY=VALUE\n"
         "                    Override a supported launch config value for this run.\n"
         "                    Accepted keys are shown by 'rocjitsu backends --long'.\n"
         "                    Dedicated flags win over --option in either argument order.\n"
         "                    Simulator variables for an implicit debugger daemon must be\n"
         "                    set on rocjitsu itself, not only through --env.\n"
         "  --cpu-thread-budget <n>, --cpu-thread-budget=<n>\n"
         "                    Replace cpu_thread_budget for this launch only; the\n"
         "                    config file is left unchanged. Zero selects automatic\n"
         "                    sizing. Not available with --attach.\n"
         "  --wait-checking <mode>, --wait-checking=<mode>\n"
         "                    Override every CU and GPU for this launch:\n"
         "                    off disables checks, on enables ordinary checks, and\n"
         "                    all includes gfx1250 XCNT checks.\n"
         "                    Omission keeps JSON settings and defaults. The source\n"
         "                    config is unchanged. Not available with --attach.\n"
         "  --bit-exact\n"
         "                    Prefer bit-exact CPU arithmetic for instructions handled by\n"
         "                    rj-arith, permitting approximate fallback where unsupported\n"
         "                    (bit_exact_best_effort). Overrides JSON when enabled; use\n"
         "                    arithmetic.semantics in JSON for strict modes. Not available\n"
         "                    with --attach, hardware DBT, or an external simulator_config.\n"
         "  --vfio-socket <path>\n"
         "                    Serve the configured GPU as a PCI function to a VMM over\n"
         "                    the vfio-user protocol on this AF_UNIX socket, instead of\n"
         "                    launching an application. Requires a build with\n"
         "                    ROCJITSU_ENABLE_VFIO=ON.\n"
         "                    The VMM must share guest RAM through an mmap-able\n"
         "                    descriptor or the device cannot reach it; with QEMU that\n"
         "                    means -object\n"
         "                    memory-backend-memfd,id=mem,size=<N>,share=on together\n"
         "                    with -machine memory-backend=mem.\n"
         "  --thread-budget-table\n"
         "                    Print engine / dispatch allocations without running a VM\n"
         "  --check-vfio-user Report whether this binary includes VFIO-user support\n"
         "  --version, -v     Print build identity and supported config version\n"
         "  --help, -h        Print this help and exit\n"
         "\n"
         "Launch overrides apply only to this invocation and do not rewrite the source config.\n";
}
} // namespace

int main(int argc, char *argv[]) {
  std::signal(SIGPIPE, SIG_IGN);

  if (argc > 1 && std::string_view(argv[1]) == "paths") {
    bool json = false;
    for (int i = 2; i < argc; ++i) {
      std::string_view arg(argv[i]);
      if (arg == "--json") {
        json = true;
      } else if (arg == "--help" || arg == "-h") {
        print_paths_usage();
        return 0;
      } else {
        std::cerr << std::format("rocjitsu paths: unknown flag '{}'\n", arg);
        print_paths_usage();
        return 1;
      }
    }
    print_paths(json);
    return 0;
  }

  if (argc > 1 && std::string_view(argv[1]) == "backends") {
    bool json = false;
    bool long_output = false;
    for (int i = 2; i < argc; ++i) {
      std::string_view arg(argv[i]);
      if (arg == "--json") {
        json = true;
      } else if (arg == "-l" || arg == "--long") {
        long_output = true;
      } else if (arg == "--help" || arg == "-h") {
        print_backends_usage();
        return 0;
      } else {
        std::cerr << std::format("rocjitsu backends: unknown flag '{}'"
                                 "\n",
                                 arg);
        print_backends_usage();
        return 1;
      }
    }
    print_backends(json, long_output);
    return 0;
  }

  auto report_cli_error = [](std::string_view message) { std::cerr << message << "\n"; };
  util::DiagnosticEmitter cli_diagnostic(report_cli_error);
  rocjitsu::cli::Command command{"rocjitsu"};
  rocjitsu::launcher::LaunchFlags flags;
  if (flags.register_flags(command, cli_diagnostic).failed())
    return 1;

  std::vector<std::string> compact_option_values;
  compact_option_values.reserve(argc);
  std::vector<std::string_view> arguments;
  arguments.reserve(argc);
  bool positional_only = false;
  for (int i = 1; i < argc; ++i) {
    std::string_view arg(argv[i]);
    if (!positional_only && arg == "--") {
      positional_only = true;
      arguments.emplace_back(arg);
      continue;
    }
    if (!positional_only && arg.starts_with("-o") && !arg.starts_with("--") && arg.size() > 2) {
      arguments.emplace_back("-o");
      compact_option_values.emplace_back(arg.substr(2));
      arguments.emplace_back(compact_option_values.back());
      continue;
    }
    arguments.emplace_back(arg);
  }

  rocjitsu::FailureOr<rocjitsu::cli::ParsedArguments> parsed =
      rocjitsu::cli::parse(command, arguments, cli_diagnostic);
  if (parsed.failed())
    return 1;

  if (flags.check_vfio_user->value()) {
#if defined(RJ_ENABLE_VFIO_USER)
    std::cout << "vfio-user support enabled\n";
    return 0;
#else
    std::cerr << "rocjitsu: this build has no vfio-user support; reconfigure with "
                 "-DROCJITSU_ENABLE_VFIO=ON\n";
    return 1;
#endif
  }
  if (flags.help->value()) {
    print_usage();
    return 0;
  }
  if (flags.version->value()) {
    std::cout << rj_get_version_string() << "\nconfig_version: " << rocjitsu::config::kConfigVersion
              << "\n";
    return 0;
  }
  if (parsed.value().positionals_before_separator != 0 ||
      (!parsed.value().saw_separator && !parsed.value().positional.empty())) {
    std::cerr << "rocjitsu: application arguments must follow --\n";
    print_usage();
    return 1;
  }

  const char *config_path = flags.config->value().empty() ? nullptr : flags.config->value().c_str();
  const std::string profile_name = flags.profile->value();
  const std::string attach_target_name = flags.attach->value();
  std::string local_node = flags.node->value();
  auto rejects_known_flag_value = [&](std::string_view option, std::string_view value) -> bool {
    if (value.empty() || !command.find_flag(value))
      return false;
    std::cerr << std::format("rocjitsu: {}: requires a value\n", option);
    return true;
  };
  if (config_path && rejects_known_flag_value("--config", config_path))
    return 1;
  if (rejects_known_flag_value("--profile", profile_name))
    return 1;
  if (rejects_known_flag_value("--attach", attach_target_name))
    return 1;
  std::vector<std::string> vfio_sockets = flags.vfio_socket->values();
  std::vector<std::pair<std::string, std::string>> env_overrides;
  for (std::string_view assignment : flags.env->values())
    if (!append_env_override(assignment, env_overrides))
      return 1;
  std::vector<std::string> gdb_commands = flags.gdb_ex->values();
  std::optional<std::filesystem::path> workdir;
  if (!flags.workdir->value().empty())
    workdir = flags.workdir->value();
  const bool thread_budget_table = flags.thread_budget_table->value();

  ProcessGrid process_grid;
  if (flags.num_nodes->value()) {
    if (*flags.num_nodes->value() == 0) {
      std::cerr << "rocjitsu: --num-nodes requires a positive integer\n";
      return 1;
    }
    process_grid.num_nodes = *flags.num_nodes->value();
    process_grid.requested = true;
  }
  if (flags.nproc_per_node->value()) {
    if (*flags.nproc_per_node->value() == 0) {
      std::cerr << "rocjitsu: --nproc-per-node requires a positive integer\n";
      return 1;
    }
    process_grid.nproc_per_node = *flags.nproc_per_node->value();
    process_grid.requested = true;
  }

  config::LaunchOverrides overrides;
  config::LaunchOverrides flag_overrides;
  if (!flags.exec_mode->value().empty()) {
    if (flags.exec_mode->value() != "functional" && flags.exec_mode->value() != "clocked") {
      std::cerr << "rocjitsu: --exec-mode requires functional or clocked\n";
      return 1;
    }
    flag_overrides.exec_mode = flags.exec_mode->value();
  }
  overrides.plugins = flags.plugin->values();
  if (flags.gpus_per_node->value()) {
    if (*flags.gpus_per_node->value() == 0) {
      std::cerr << "rocjitsu: --gpus-per-node requires a positive integer\n";
      return 1;
    }
    flag_overrides.gpus_per_node = flags.gpus_per_node->value();
  }
  for (std::string_view assignment : flags.option->values())
    if (!apply_config_option(assignment, overrides))
      return 1;
  if (flags.bit_exact->value()) {
    overrides.arithmetic_semantics = rocjitsu::amdgpu::ArithmeticSemantics::BitExactBestEffort;
  }
  if (flags.cpu_thread_budget->value())
    flag_overrides.cpu_thread_budget = flags.cpu_thread_budget->value();
  if (flags.wait_checking->value())
    flag_overrides.wait_checking = flags.wait_checking->value();
  if (flag_overrides.exec_mode)
    overrides.exec_mode = flag_overrides.exec_mode;
  if (flag_overrides.gpus_per_node)
    overrides.gpus_per_node = flag_overrides.gpus_per_node;
  if (flag_overrides.cpu_thread_budget)
    overrides.cpu_thread_budget = flag_overrides.cpu_thread_budget;
  if (flag_overrides.wait_checking)
    overrides.wait_checking = flag_overrides.wait_checking;
  if (!local_node.empty())
    overrides.local_node = local_node;

  int vfio_ready_fd = -1;
  if (flags.vfio_ready_fd->value())
    vfio_ready_fd = static_cast<int>(*flags.vfio_ready_fd->value());
  bool daemon_mode = flags.daemon->value();
  const bool attach_mode = !attach_target_name.empty();
  const bool fabric_effect_trace = flags.fabric_effect_trace->value();
  const bool clear_env_vars = flags.clear_env_vars->value();
  const bool gdb = flags.gdb->value();
  std::vector<std::string> app_args = parsed.value().positional;
  const bool has_app = parsed.value().saw_separator && !app_args.empty();
  const bool gdb_requested = gdb || !gdb_commands.empty();

  if (config_path && !profile_name.empty()) {
    std::cerr << "rocjitsu: --config and --profile cannot be combined\n";
    return 1;
  }
  if (attach_mode && !profile_name.empty()) {
    std::cerr << "rocjitsu: --profile cannot be combined with --attach\n";
    return 1;
  }
  if (daemon_mode && attach_mode) {
    std::cerr << "rocjitsu: --daemon cannot be combined with --attach\n";
    return 1;
  }

  if (fabric_effect_trace && (attach_mode || (!daemon_mode && vfio_sockets.empty()))) {
    std::cerr << "rocjitsu: --fabric-effect-trace requires daemon or VFIO server mode\n";
    return 1;
  }
  if (process_grid.world_size() > kMaxProcessGridWorldSize) {
    std::cerr << std::format(
        "rocjitsu: --num-nodes {} --nproc-per-node {} would launch {} processes; maximum is {}\n",
        process_grid.num_nodes, process_grid.nproc_per_node, process_grid.world_size(),
        kMaxProcessGridWorldSize);
    return 1;
  }
  if (process_grid.requested && (daemon_mode || attach_mode)) {
    std::cerr << "rocjitsu: process grid options require local in-process mode\n";
    return 1;
  }
  if (process_grid.requested && (!vfio_sockets.empty() || vfio_ready_fd >= 0)) {
    std::cerr << "rocjitsu: process grid options cannot be combined with --vfio-socket\n";
    return 1;
  }
  if (process_grid.requested && gdb_requested) {
    std::cerr << "rocjitsu: process grid options cannot be combined with --gdb or --gdb-ex\n";
    return 1;
  }
  if (process_grid.requested && reject_process_grid_environment_overrides(env_overrides))
    return 1;

  const bool launch_environment_options =
      clear_env_vars || !env_overrides.empty() || workdir.has_value();
  if (thread_budget_table &&
      (launch_environment_options || gdb_requested || process_grid.requested)) {
    std::cerr << "rocjitsu: --thread-budget-table cannot be combined with launch-only options\n";
    return 1;
  }
  if (!has_app && launch_environment_options) {
    std::cerr << "rocjitsu: launch environment options require an application after --\n";
    return 1;
  }
  if (!has_app && gdb_requested) {
    std::cerr << "rocjitsu: rocgdb options require an application after --\n";
    return 1;
  }
  if (!has_app && process_grid.requested) {
    std::cerr << "rocjitsu: process grid options require an application after --\n";
    return 1;
  }
  if (gdb_requested && !attach_mode)
    daemon_mode = true;
  if (process_grid.requested && daemon_mode) {
    std::cerr << "rocjitsu: process grid options require local in-process mode\n";
    return 1;
  }
  if (workdir && !validate_workdir(*workdir))
    return 1;

  std::string abs_config;
  if (config_path) {
    abs_config = std::filesystem::absolute(config_path).string();
  } else if (!attach_mode) {
    const std::string_view selected_profile =
        !profile_name.empty() ? std::string_view(profile_name) : kDefaultProfile;
    std::string profile_error;
    std::optional<std::filesystem::path> profile_config =
        resolve_profile_config(selected_profile, profile_error);
    if (!profile_config) {
      std::cerr << std::format("rocjitsu: {}\n", profile_error);
      return 1;
    }
    abs_config = std::filesystem::absolute(*profile_config).string();
  }
  if (!abs_config.empty() && !std::filesystem::exists(abs_config)) {
    std::cerr << std::format("rocjitsu: config file not found: {}\n", abs_config);
    return 1;
  }
  // Attaching joins a daemon that already built its machine from its own config,
  // so these overrides cannot change it.
  if (overrides.exec_mode && attach_mode) {
    std::cerr << "rocjitsu: --exec-mode cannot be combined with --attach\n";
    return 1;
  }
  if (overrides.gpus_per_node && attach_mode) {
    std::cerr << "rocjitsu: --gpus-per-node cannot be combined with --attach\n";
    return 1;
  }
  if (!overrides.plugins.empty() && attach_mode) {
    std::cerr << "rocjitsu: --plugin cannot be combined with --attach\n";
    return 1;
  }
  if (!overrides.plugins.empty() && !vfio_sockets.empty()) {
    std::cerr << "rocjitsu: --plugin cannot be combined with --vfio-socket\n";
    return 1;
  }
  if (overrides.cpu_thread_budget && attach_mode) {
    std::cerr << "rocjitsu: --cpu-thread-budget cannot be combined with --attach\n";
    return 1;
  }
  if (overrides.arithmetic_semantics && attach_mode) {
    std::cerr << "rocjitsu: --bit-exact cannot be combined with --attach; "
                 "select it when starting the daemon\n";
    return 1;
  }
  if (overrides.wait_checking && attach_mode) {
    std::cerr << "rocjitsu: --wait-checking cannot be combined with --attach\n";
    return 1;
  }
  if (overrides.num_threads && attach_mode) {
    std::cerr << "rocjitsu: --option num_threads cannot be combined with --attach\n";
    return 1;
  }
  if (overrides.cpu_dispatch_threads && attach_mode) {
    std::cerr << "rocjitsu: --option cpu_dispatch_threads cannot be combined with --attach\n";
    return 1;
  }
  if (overrides.async_helper_threads && attach_mode) {
    std::cerr << "rocjitsu: --option async_helper_threads cannot be combined with --attach\n";
    return 1;
  }
  if (!local_node.empty() && attach_mode) {
    std::cerr << "rocjitsu: --node cannot be combined with --attach\n";
    return 1;
  }
  if (attach_mode && !overrides.empty()) {
    std::cerr << "rocjitsu: launch config overrides cannot be combined with --attach\n";
    return 1;
  }

  // Applying overrides to a copy keeps them inside this launch: the
  // config the user named is never rewritten, and simulations built from other
  // configs in the same process tree keep their own settings.
  util::StringDiagnostic launch_config_diagnostic;
  rocjitsu::config::DbtGuestConfig dbt_guest_config;
  bool dbt_guest_mode = false;
  bool dbt_guest_config_loaded = false;
  auto load_dbt_guest_config = [&]() -> bool {
    if (dbt_guest_config_loaded)
      return true;
    dbt_guest_config_loaded = true;
    if (abs_config.empty())
      return true;
    auto maybe_dbt_guest = rocjitsu::config::load_dbt_guest_config_from_file(
        abs_config, launch_config_diagnostic.emitter());
    if (maybe_dbt_guest.failed()) {
      std::cerr << std::format("rocjitsu: failed to parse config: {}\n",
                               launch_config_diagnostic.message());
      return false;
    }
    dbt_guest_config = std::move(maybe_dbt_guest.value());
    dbt_guest_mode = dbt_guest_config.enabled;
    return true;
  };
  auto config_json_for_this_launch = [&]() -> rocjitsu::FailureOr<std::string> {
    auto json = rocjitsu::config::read_config_file(abs_config, launch_config_diagnostic.emitter());
    if (json.failed())
      return util::Result::failure();
    if (overrides.empty())
      return std::move(json.value());
    return rocjitsu::config::json_with_launch_overrides(json.value(), overrides,
                                                        launch_config_diagnostic.emitter());
  };

  if (thread_budget_table) {
    if (!vfio_sockets.empty() || vfio_ready_fd >= 0 || daemon_mode || attach_mode ||
        parsed.value().saw_separator) {
      std::cerr << "rocjitsu: --thread-budget-table cannot be combined with a launch mode\n";
      return 1;
    }
    if (!load_dbt_guest_config())
      return 1;
    if (dbt_guest_mode && !local_node.empty()) {
      std::cerr << "rocjitsu: --node cannot be combined with dbt_guest mode\n";
      return 1;
    }
    if (reject_dbt_guest_launch_overrides(overrides, dbt_guest_config))
      return 1;
    rocjitsu::FailureOr<std::string> json = config_json_for_this_launch();
    if (json.failed()) {
      std::cerr << std::format("rocjitsu: thread allocation failed: {}\n",
                               launch_config_diagnostic.message());
      return 1;
    }
    auto maybe_settings = rocjitsu::config::load_execution_thread_settings_from_string(
        json.value(), rocjitsu::kEmbeddedSchema, launch_config_diagnostic.emitter());
    if (maybe_settings.failed()) {
      std::cerr << std::format("rocjitsu: thread allocation failed: {}\n",
                               launch_config_diagnostic.message());
      return 1;
    }
    auto &settings = maybe_settings.value();
    const uint32_t host = rocjitsu::amdgpu::available_host_threads();
    std::cout
        << "Budget | num_threads | cpu_dispatch_threads per GPU | async_helper_threads | Total\n";
    auto print = [&](const std::string &label) -> util::Result {
      util::FailureOr<rocjitsu::config::ExecutionThreadAllocation> allocation =
          settings.resolve(host, launch_config_diagnostic.emitter());
      if (allocation.failed())
        return util::Result::failure();
      const auto &plan = allocation.value();
      uint64_t total = uint64_t{plan.engines} + plan.helpers;
      std::string dispatch;
      for (uint32_t width : plan.dispatch) {
        if (!dispatch.empty())
          dispatch += ",";
        dispatch += std::to_string(width);
        total += width - 1;
      }
      std::cout << std::format("{} | {} | {} | {} | {}\n", label, plan.engines, dispatch,
                               plan.helpers, total);
      return util::Result::success();
    };
    if (print("Configured").failed()) {
      std::cerr << std::format("rocjitsu: thread allocation failed: {}\n",
                               launch_config_diagnostic.message());
      return 1;
    }
    for (uint32_t budget : {1u, 2u, 4u, 8u, 12u, 16u, 24u, 32u, 34u, 36u, 40u, 48u, 64u}) {
      settings.request.budget = budget;
      if (print(std::to_string(budget)).failed()) {
        std::cerr << std::format("rocjitsu: thread allocation failed: {}\n",
                                 launch_config_diagnostic.message());
        return 1;
      }
    }
    return 0;
  }

  const rocjitsu::launcher::ParentEnvironment parent_environment =
      clear_env_vars ? rocjitsu::launcher::ParentEnvironment::Omit
                     : rocjitsu::launcher::ParentEnvironment::Inherit;
  rocjitsu::launcher::LaunchEnvironment launch_environment(parent_environment);
  if (clear_env_vars)
    preserve_clear_environment_defaults(launch_environment);
  for (const auto &[name, value] : env_overrides)
    launch_environment.set(name, value);
  if (process_grid.requested)
    apply_process_grid_environment_defaults(launch_environment);

  std::filesystem::path launcher_runtime_dir = runtime_dir_from_process_environment();
  if (workdir && launcher_runtime_dir.is_relative())
    launcher_runtime_dir = absolute_runtime_path(launcher_runtime_dir);
  if (!set_process_runtime_dir(launcher_runtime_dir))
    return 1;

  const pid_t my_pid = getpid();
  const std::filesystem::path invocation_runtime_dir =
      launcher_runtime_dir / "invocations" / std::to_string(my_pid);

  // Reclaim per-PID runtime dirs orphaned by prior runs (execvp never returns, so
  // those invocations could not clean up after themselves). Done for every launch
  // mode, before this invocation creates its own directory.
  reap_stale_runtime_dirs(launcher_runtime_dir / "invocations");

  // The copy lives in this invocation's runtime directory, beside the config-path
  // handoff an exec'd workload already reads, so the same cleanup reclaims it.
  auto write_config_for_this_launch = [&]() {
    if (overrides.empty())
      return true;
    util::StringDiagnostic diagnostic;
    rocjitsu::FailureOr<std::string> written = rocjitsu::config::write_effective_config(
        abs_config, overrides, invocation_runtime_dir, diagnostic.emitter());
    if (written.failed()) {
      std::cerr << std::format("rocjitsu: {}\n", diagnostic.message());
      cleanup_runtime_files(invocation_runtime_dir);
      return false;
    }
    abs_config = std::move(written.value());
    return true;
  };

  // Serving a VMM builds its own machine, with the PCI function inside it, so
  // this is dispatched before the parse that builds one here -- not because no
  // machine is needed, but because the one it needs is assembled differently.
  if (!vfio_sockets.empty()) {
    if (daemon_mode || attach_mode || has_app) {
      std::cerr << "rocjitsu: --vfio-socket serves a VMM and cannot be combined with "
                   "--daemon, --attach, or an application\n";
      return 1;
    }
    if (!write_config_for_this_launch())
      return 1;
#if defined(RJ_ENABLE_VFIO_USER)
    const int status =
        rocjitsu::run_vfio_server(abs_config, vfio_sockets, vfio_ready_fd, fabric_effect_trace);
    cleanup_runtime_files(invocation_runtime_dir);
    return status;
#else
    cleanup_runtime_files(invocation_runtime_dir);
    std::cerr << "rocjitsu: this build has no vfio-user support; reconfigure with "
                 "-DROCJITSU_ENABLE_VFIO=ON\n";
    return 1;
#endif
  }

  if (vfio_ready_fd >= 0) {
    std::cerr << "rocjitsu: --vfio-ready-fd requires --vfio-socket\n";
    return 1;
  }

  std::optional<config::ConfigParseScope> parse_scope{std::in_place};
  if (!load_dbt_guest_config())
    return 1;

  if (dbt_guest_mode && gdb_requested && !attach_mode) {
    std::cerr << "rocjitsu: --gdb requires daemon mode, which dbt_guest does not support yet\n";
    return 1;
  }
  if (dbt_guest_mode && (daemon_mode || attach_mode)) {
    std::cerr << "rocjitsu: dbt_guest mode currently supports local launch only\n";
    return 1;
  }
  if (dbt_guest_mode && !local_node.empty()) {
    std::cerr << "rocjitsu: --node cannot be combined with dbt_guest mode\n";
    return 1;
  }
  if (reject_dbt_guest_launch_overrides(overrides, dbt_guest_config))
    return 1;
  if (!write_config_for_this_launch())
    return 1;

  if (!abs_config.empty()) {
    rocjitsu::FailureOr<bool> plugins_required =
        config_requires_execution_plugins(abs_config, launch_config_diagnostic.emitter());
    if (plugins_required.failed()) {
      std::cerr << std::format("rocjitsu: failed to parse config: {}\n",
                               launch_config_diagnostic.message());
      cleanup_runtime_files(invocation_runtime_dir);
      return 1;
    }
    if (plugins_required.value()) {
      rocjitsu::FailureOr<uint32_t> selected_gpu_count =
          selected_gpu_count_from_config(abs_config, launch_config_diagnostic.emitter());
      if (selected_gpu_count.failed()) {
        std::cerr << std::format("rocjitsu: failed to parse config: {}\n",
                                 launch_config_diagnostic.message());
        cleanup_runtime_files(invocation_runtime_dir);
        return 1;
      }
      if (selected_gpu_count.value() > 1) {
        const bool cli_plugin = !overrides.plugins.empty();
        std::cerr << std::format(
            "rocjitsu: {} currently support{} only one selected GPU; selected node has {} GPUs\n",
            cli_plugin ? "--plugin" : "execution plugins", cli_plugin ? "s" : "",
            selected_gpu_count.value());
        cleanup_runtime_files(invocation_runtime_dir);
        return 1;
      }
    }
  }

  if (process_grid.requested && process_grid.world_size() > 1 && !abs_config.empty()) {
    std::string sink_config_path = abs_config;
    if (dbt_guest_mode &&
        dbt_guest_config.host.backend == rocjitsu::config::DbtExecutionBackend::Simulator) {
      sink_config_path = rocjitsu::config::resolve_dbt_host_config_path(
          abs_config, dbt_guest_config.host.simulator_config_path);
    }
    if (reject_process_grid_file_sinks(sink_config_path))
      return 1;
  }

  if (!dbt_guest_mode && !abs_config.empty()) {
    if (attach_mode) {
      auto graph = rocjitsu::config::load_system_graph(abs_config, rocjitsu::kEmbeddedSchema,
                                                       launch_config_diagnostic.emitter());
      if (graph.failed()) {
        std::cerr << std::format("rocjitsu: failed to parse config: {}\n",
                                 launch_config_diagnostic.message());
        cleanup_runtime_files(invocation_runtime_dir);
        return 1;
      }
      if (graph.value().explicit_manifest) {
        std::cerr << "rocjitsu: failed to parse config: system manifest attach requires daemon "
                     "node identity checking\n";
        cleanup_runtime_files(invocation_runtime_dir);
        return 1;
      }
    }
    auto validated = rocjitsu::config::validate_config(abs_config, rocjitsu::kEmbeddedSchema,
                                                       launch_config_diagnostic.emitter());
    if (validated.failed()) {
      std::cerr << std::format("rocjitsu: failed to parse config: {}\n",
                               launch_config_diagnostic.message());
      cleanup_runtime_files(invocation_runtime_dir);
      return 1;
    }
  }

  if (process_grid.requested && !dbt_guest_mode && !abs_config.empty()) {
    rocjitsu::FailureOr<uint32_t> selected_gpu_count =
        selected_gpu_count_from_config(abs_config, launch_config_diagnostic.emitter());
    if (selected_gpu_count.failed()) {
      std::cerr << std::format("rocjitsu: failed to parse config: {}\n",
                               launch_config_diagnostic.message());
      cleanup_runtime_files(invocation_runtime_dir);
      return 1;
    }
    process_grid.gpus_per_rank = std::max<uint32_t>(1, selected_gpu_count.value());
  }

  if (daemon_mode && !has_app)
    return run_daemon_server(parse_scope, abs_config.c_str(), {}, -1, fabric_effect_trace);

  if (!has_app) {
    std::cerr << "rocjitsu: no application specified after --\n";
    print_usage();
    return 1;
  }

#if defined(RJ_DISABLE_INTERPOSER)
  std::cerr << "rocjitsu: application launches require the interposer; reconfigure with "
               "-DROCJITSU_ENABLE_INTERPOSER=ON\n";
  cleanup_runtime_files(invocation_runtime_dir);
  return 1;
#endif

  std::vector<char *> app_argv_storage = argv_pointers(app_args);
  char **app_argv = app_argv_storage.data();
  std::vector<std::string> gdb_argv_storage;
  std::vector<char *> gdb_argv;
  if (gdb_requested) {
    gdb_argv_storage = gdb_wrapped_arguments(app_argv, gdb_commands);
    gdb_argv = argv_pointers(gdb_argv_storage);
    app_argv = gdb_argv.data();
  }

  std::optional<std::filesystem::path> attach_runtime_dir;
  if (attach_mode) {
    std::filesystem::path default_attach_runtime_dir =
        runtime_dir_from_launch_environment(launch_environment, launcher_runtime_dir);
    if (workdir && default_attach_runtime_dir.is_relative())
      default_attach_runtime_dir = absolute_runtime_path(default_attach_runtime_dir);
    std::string attach_error;
    attach_runtime_dir =
        resolve_attach_target(attach_target_name, default_attach_runtime_dir, attach_error);
    if (!attach_runtime_dir) {
      std::cerr << std::format("rocjitsu: {}\n", attach_error);
      return 1;
    }
  }

  auto lib_path = find_interposer_lib();
  if (lib_path.empty()) {
    std::cerr << "rocjitsu: could not find " << RJ_INTERPOSER_LIB_NAME << '\n';
    return 1;
  }
  rocjitsu::launcher::prepend_launch_preloads(launch_environment, lib_path);

  std::string hooks_path;
  std::vector<KfdGpuOrdinal> dbt_execution_gpus;
  if (dbt_guest_mode) {
    if (dbt_guest_config.guest_isa.empty() || dbt_guest_config.host.isa.empty()) {
      std::cerr << "rocjitsu: dbt_guest requires guest_isa and host_isa\n";
      return 1;
    }
    auto maybe_gpus = dbt_execution_gpu_ordinals(abs_config, dbt_guest_config,
                                                 launch_config_diagnostic.emitter());
    if (maybe_gpus.failed()) {
      std::cerr << std::format("rocjitsu: failed to load DBT execution topology: {}\n",
                               launch_config_diagnostic.message());
      return 1;
    }
    dbt_execution_gpus = std::move(maybe_gpus.value());
    std::optional<std::string_view> child_rocr_visible =
        launch_environment_value(launch_environment, "ROCR_VISIBLE_DEVICES");
    std::optional<std::string> expanded_rocr_visible =
        rocjitsu::launcher::expanded_rocr_visible_devices(dbt_execution_gpus, child_rocr_visible);
    if (expanded_rocr_visible) {
      launch_environment.set("ROCR_VISIBLE_DEVICES", *expanded_rocr_visible);
      child_rocr_visible = *expanded_rocr_visible;
    }
    const std::optional<std::string_view> child_hip_visible =
        launch_environment_value(launch_environment, "HIP_VISIBLE_DEVICES");
    const std::optional<std::string_view> child_cuda_visible =
        launch_environment_value(launch_environment, "CUDA_VISIBLE_DEVICES");

    if (!resolve_host_gpu(&dbt_guest_config, dbt_execution_gpus, child_rocr_visible,
                          child_hip_visible, child_cuda_visible))
      return 1;
    if (std::optional<rocjitsu::launcher::VisibilityOverride> client_visible =
            rocjitsu::launcher::normalized_client_visible_devices(
                dbt_execution_gpus, child_rocr_visible, child_hip_visible, child_cuda_visible,
                dbt_guest_config.host.gpu_id))
      launch_environment.set(client_visible->name, client_visible->value);

    hooks_path = find_hooks_lib();
    if (hooks_path.empty()) {
      std::cerr << "rocjitsu: could not find librocjitsu_hooks.so\n";
      return 1;
    }
    // The HSA hook still uses the legacy tools callback path. Disable the
    // rocprofiler-register table-delivery path so it cannot validate an
    // unshadowed table before rocjitsu installs guest-agent wrappers. Also
    // exclude the overlapping automatic HotSwap hook across ROCr generations.
    rocjitsu::launcher::configure_dbt_guest_tool_environment(launch_environment, hooks_path);
  }

  // Set only where this process forked the daemon itself. A client authorizes
  // that process to reach into its address space, so which PID it is has to
  // come from whoever started it rather than from the socket, and this exec
  // is the last point that still knows.
  std::optional<pid_t> launched_daemon_pid;

  if (daemon_mode && !attach_mode) {
    const std::string socket_path = (invocation_runtime_dir / "daemon.sock").string();
    std::error_code directory_error;
    std::filesystem::create_directories(invocation_runtime_dir, directory_error);
    if (directory_error) {
      std::cerr << std::format("rocjitsu: failed to create runtime directory: {}\n",
                               directory_error.message());
      return 1;
    }

    int ready_pipe[2];
    if (pipe(ready_pipe) != 0) {
      std::cerr << std::format("rocjitsu: pipe failed: {}\n", strerror(errno));
      cleanup_runtime_files(invocation_runtime_dir);
      return 1;
    }

    pid_t daemon_pid = fork();
    if (daemon_pid < 0) {
      std::cerr << std::format("rocjitsu: fork failed: {}\n", strerror(errno));
      close(ready_pipe[0]);
      close(ready_pipe[1]);
      cleanup_runtime_files(invocation_runtime_dir);
      return 1;
    }

    if (daemon_pid == 0) {
      close(ready_pipe[0]);
      prctl(PR_SET_PDEATHSIG, SIGTERM);
      if (gdb_requested && setpgid(0, 0) != 0) {
        std::cerr << std::format("rocjitsu: failed to detach daemon process group: {}\n",
                                 strerror(errno));
        close(ready_pipe[1]);
        return 1;
      }
      return run_daemon_server(parse_scope, abs_config.c_str(), socket_path, ready_pipe[1],
                               fabric_effect_trace);
    }

    close(ready_pipe[1]);
    pollfd ready_poll{.fd = ready_pipe[0], .events = POLLIN | POLLHUP, .revents = 0};
    int poll_result = 0;
    do {
      poll_result = poll(&ready_poll, 1, kDaemonReadyTimeoutMs);
    } while (poll_result < 0 && errno == EINTR);
    uint8_t ready = 0;
    const ssize_t ready_bytes = poll_result > 0 ? read(ready_pipe[0], &ready, sizeof(ready)) : -1;
    close(ready_pipe[0]);
    if (ready_bytes != static_cast<ssize_t>(sizeof(ready)) || ready != 1) {
      std::cerr << "rocjitsu: daemon did not become ready\n";
      kill(daemon_pid, SIGKILL);
      waitpid(daemon_pid, nullptr, 0);
      cleanup_runtime_files(invocation_runtime_dir);
      return 1;
    }
    launched_daemon_pid = daemon_pid;
  } else if (!attach_mode) {
    if (!rocjitsu::config::write_dbt_runtime_config_handoff(abs_config, dbt_guest_config,
                                                            invocation_runtime_dir)) {
      std::cerr << "rocjitsu: failed to write config file\n";
      cleanup_runtime_files(invocation_runtime_dir);
      return 1;
    }
  }

  // Export the invocation runtime dir so every descendant (including grandchild
  // processes spawned through wrappers like ctest) inherits the exact directory
  // holding config_path/daemon.sock. Attach mode exports the resolved daemon
  // runtime directory so a cleared or changed child environment still reaches
  // the socket the launcher validated.
  if (attach_runtime_dir)
    launch_environment.set(rocjitsu::kRpcInvocationDirEnv, attach_runtime_dir->string());
  else
    launch_environment.set(rocjitsu::kRpcInvocationDirEnv, invocation_runtime_dir.string());
  // LaunchEnvironment copies the current environment. Write the selected-daemon
  // requirement from this launch mode so a nested local launch clears an
  // inherited attach requirement instead of reusing the parent selected daemon.
  launch_environment.set(rocjitsu::kRpcRequireSelectedDaemonEnv, attach_runtime_dir ? "1" : "0");
  if (launched_daemon_pid) {
    launch_environment.set(rocjitsu::kRpcDaemonPidEnv, std::to_string(*launched_daemon_pid));
  } else {
    // LaunchEnvironment starts as a copy of this process's environment. A daemon PID is valid
    // only when this launcher just forked that daemon for this child.
    launch_environment.unset(rocjitsu::kRpcDaemonPidEnv);
  }
  std::optional<uint16_t> process_grid_head_port;
  if (process_grid.requested) {
    process_grid_head_port = pick_head_port();
    if (!process_grid_head_port) {
      std::cerr << "rocjitsu: failed to choose a process-grid rendezvous port\n";
      cleanup_runtime_files(invocation_runtime_dir);
      return 1;
    }
  }
  if (workdir && chdir(workdir->c_str()) != 0) {
    std::cerr << std::format("rocjitsu: failed to enter --workdir {}: {}\n", workdir->string(),
                             strerror(errno));
    cleanup_runtime_files(invocation_runtime_dir);
    return 1;
  }
  parse_scope.reset();
  if (process_grid.requested) {
    const int exit_code =
        launch_process_grid(app_argv, launch_environment, process_grid, *process_grid_head_port);
    cleanup_runtime_files(invocation_runtime_dir);
    return exit_code;
  }
  rocjitsu::launcher::execvp_with_environment(app_argv[0], app_argv, launch_environment);

  std::cerr << std::format("rocjitsu: execvp failed: {}\n", strerror(errno));
  cleanup_runtime_files(invocation_runtime_dir);
  return 1;
}
