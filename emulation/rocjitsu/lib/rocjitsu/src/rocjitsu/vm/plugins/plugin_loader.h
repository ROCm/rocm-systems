// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file plugin_loader.h
/// @brief Host-side discovery and loading of execution plugins from shared
/// objects.
///
/// Plugins are enabled and configured through a `plugins` object in the
/// rocjitsu config file:
///
/// @code{.json}
///   "plugins": {
///     "race":    {},
///     "logging": { "verbose": true }
///   }
/// @endcode
///
/// Each key names a plugin; the loader opens `librocjitsu_plugin_<key>.so`
/// via the standard dynamic-linker search path, validates its required exports, resolves
/// the supplied configuration against the plugin's schema (filling in
/// defaults), instantiates the plugin, and adds it to the supplied group.
///
/// Output sinks are also configured from the same config file (see
/// configure_plugin_group()):
///
/// @code{.json}
///   "sinks": { "types": ["stderr", "file"], "dir": "/tmp/out" }
/// @endcode

#pragma once

#include "rocjitsu/vm/plugins/execution_plugin_group.h"
#include "util/diagnostic.h"

#include <memory>
#include <string>

namespace rocjitsu {

/// @brief Loads the plugins named in a config file's `plugins` section.
class PluginLoader {
public:
  /// Parse @p config_json (the full config-file contents), find the top-level
  /// `plugins` object, and load each listed plugin into @p group.
  ///
  /// @p plugin_dir, when non-empty, is a trusted directory that plugin shared
  /// objects are loaded from by explicit path (`<plugin_dir>/librocjitsu_plugin_<name>.so`).
  /// It is required in daemon mode, where the process is not re-`exec`'d and so
  /// cannot rely on a launcher-populated `LD_LIBRARY_PATH`. When empty, a
  /// shared-library host first checks beside its own canonical image. An
  /// adjacent file wins even when loading it fails. The CLI checks its
  /// configured build output or installed prefix. Both then fall back to a
  /// bare soname through the standard dynamic-linker search path.
  ///
  /// Every dynamically loaded plugin instance retains its image through its
  /// destruction callback. The loader also retains each image until an
  /// explicit host unloads librocjitsu after VM teardown; the interposer keeps
  /// those references through process finalization.
  /// Failures (missing library, missing exports, bad config) are reported to the
  /// plugin log and skip that plugin without aborting the others. This low-level
  /// entry point is always best-effort; use configure_plugin_group() with
  /// `"require_all_plugins": true` when every configured plugin is required,
  /// or `"required_plugins": ["name"]` when only specific entries are required.
  ///
  /// @returns The number of plugins successfully added to @p group.
  static int load_from_config(const std::string &config_json, ExecutionPluginGroup &group,
                              const std::string &plugin_dir = {});

  /// Pin the loader module's canonical origin before application code can
  /// change its working directory or loader-path symlinks. The interposer
  /// calls this after initializing its libc pass-throughs.
  static void prepare_load_origin();

  /// Pin an executable's canonical origin from an authoritative path.
  /// @details The CLI passes `/proc/self/exe` before resource discovery so a
  /// PATH launch cannot make a working-directory file look like the executable.
  /// @returns True when @p module_path names an existing object.
  static bool prepare_load_origin(const char *module_path);

  /// Build a fully configured plugin group from @p config_json: wires output
  /// sinks (`"sinks"` object) and loads the plugins (`"plugins"` object). Shared by
  /// the local (interposer) and daemon launch paths so a given config behaves
  /// identically regardless of how the VM is brought up.
  ///
  /// @p plugin_dir has the same meaning as in load_from_config().
  ///
  /// The optional top-level `"require_all_plugins"` boolean defaults to false,
  /// preserving best-effort loading. When true, this function returns failure if any
  /// plugin listed in `"plugins"` cannot be added. A non-boolean value is
  /// rejected. When all plugins are required, an explicitly present `"plugins"`
  /// value must be an object; omitting `"plugins"` is valid and produces an empty
  /// group. The optional top-level `"required_plugins"` array names individual
  /// entries that must load even when the rest of `"plugins"` stays best-effort.
  ///
  /// @returns A non-null group (empty if the config declares no plugins), or failure
  /// for malformed JSON, a non-object root, invalid admission options, or when a required plugin
  /// cannot be added. An empty input string intentionally produces an empty group.
  /// The failure reason is sent to @p emit_error; omitting the emitter discards
  /// the message because FailureOr itself carries no diagnostic text.
  /// Plugin accessors, factories, callbacks and destructors must not throw.
  static util::FailureOr<std::shared_ptr<ExecutionPluginGroup>>
  configure_plugin_group(const std::string &config_json, const std::string &plugin_dir = {},
                         util::DiagnosticEmitter emit_error = {});
};

} // namespace rocjitsu
