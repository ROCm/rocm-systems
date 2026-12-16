// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/plugins/plugin_loader.h"

#include "rocjitsu/vm/plugins/plugin_config_resolver.h"
#include "rocjitsu/vm/plugins/plugin_exports.h"
#include "rocjitsu/vm/plugins/plugin_library_name.h"
#include "rocjitsu/vm/plugins/plugin_sink.h"

#include "util/dynamic_loader.h"
#include "util/host_path.h"
#include "util/log.h"

#include "flatbuffers/flexbuffers.h"
#include "flatbuffers/idl.h"

#include <algorithm>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#if defined(__linux__)
#include <dlfcn.h>
#endif

namespace rocjitsu {
namespace {

using plugin_detail::flexbuffer_from_json;
using plugin_detail::is_valid_plugin_name;
using plugin_detail::resolve_config;

#if defined(__linux__)
struct ModuleOrigin {
  std::filesystem::path directory;
  bool is_executable = false;
};

ModuleOrigin module_origin_from_path(const char *path, bool is_executable) {
  const std::filesystem::path module = util::canonical_host_path(path);
  return module.empty() ? ModuleOrigin{} : ModuleOrigin{module.parent_path(), is_executable};
}

ModuleOrigin capture_module_origin() {
  Dl_info info{};
  if (dladdr(reinterpret_cast<const void *>(&capture_module_origin), &info) == 0 ||
      !info.dli_fname) {
    return {};
  }
  const std::filesystem::path module = util::canonical_host_path(info.dli_fname);
  if (module.empty()) {
    return {};
  }
  const std::filesystem::path executable = util::canonical_host_path("/proc/self/exe");
  return {module.parent_path(), !executable.empty() && module == executable};
}

std::optional<ModuleOrigin> &prepared_module_origin() {
  static std::optional<ModuleOrigin> origin;
  return origin;
}

// Explicit hosts own libc entry points and can resolve the exact loader path
// during DSO initialization. The interposer prepares its origin immediately
// after resolving libc, before application code can change loader symlinks.
#if defined(RJ_DISABLE_INTERPOSER)
const ModuleOrigin kModuleOrigin = capture_module_origin();
#endif

const ModuleOrigin &resolve_module_origin() {
  if (const auto &prepared = prepared_module_origin()) {
    return *prepared;
  }
#if defined(RJ_DISABLE_INTERPOSER)
  return kModuleOrigin;
#else
  static const ModuleOrigin origin = capture_module_origin();
  return origin;
#endif
}

std::string existing_plugin_path(const std::filesystem::path &candidate) {
  std::error_code error;
  if (!std::filesystem::is_regular_file(candidate, error) || error) {
    return {};
  }
  const std::filesystem::path resolved = util::canonical_host_path(candidate.c_str());
  return resolved.empty() ? std::string{} : resolved.string();
}
#endif

using PluginLibrary = std::shared_ptr<void>;

class PluginLibraryTable {
public:
  ~PluginLibraryTable() {
    std::vector<PluginLibrary> libraries;
    {
      std::lock_guard lock(mutex_);
      libraries.swap(libraries_);
    }
    // Plugin finalizers run outside the table lock and in reverse load order.
    for (auto iterator = libraries.rbegin(); iterator != libraries.rend(); ++iterator) {
      iterator->reset();
    }
  }

  void retain(const PluginLibrary &library) {
    std::lock_guard lock(mutex_);
    libraries_.push_back(library);
  }

private:
  // Serializes publication from independent VMs loading plugins concurrently.
  std::mutex mutex_;
  // One retained owner for each successfully constructed plugin instance.
  std::vector<PluginLibrary> libraries_;
};

PluginLibraryTable &plugin_libraries() {
#if defined(RJ_DISABLE_INTERPOSER)
  // Explicit hosts destroy every VM before unloading the embedding library, so
  // the table can close its references during library finalization.
  static PluginLibraryTable table;
  return table;
#else
  // Runtime finalizers can retain plugin objects beyond DSO finalization. Keep
  // their code mapped through process teardown.
  static auto *table = new PluginLibraryTable();
  return *table;
#endif
}

struct PluginLoadResult {
  int count = 0;
  std::vector<std::string> names;
};

bool map_has_key(const flexbuffers::Reference &root, std::string_view key) {
  if (!root.IsMap()) {
    return false;
  }
  auto keys = root.AsMap().Keys();
  for (size_t i = 0; i < keys.size(); ++i) {
    if (std::string_view(keys[i].AsKey()) == key) {
      return true;
    }
  }
  return false;
}

util::FailureOr<bool> parse_require_all_plugins(const flexbuffers::Reference &root,
                                                util::DiagnosticEmitter emit_error) {
  if (!map_has_key(root, "require_all_plugins")) {
    return false;
  }

  auto value = root.AsMap()["require_all_plugins"];
  if (!value.IsBool()) {
    return emit_error.emit() << "top-level 'require_all_plugins' must be a boolean";
  }
  return value.AsBool();
}

util::FailureOr<size_t> configured_plugin_count(const flexbuffers::Reference &root,
                                                bool require_all_plugins,
                                                util::DiagnosticEmitter emit_error) {
  if (!root.IsMap()) {
    return 0;
  }
  if (!map_has_key(root, "plugins")) {
    return 0;
  }

  auto plugins = root.AsMap()["plugins"];
  if (!plugins.IsMap()) {
    if (require_all_plugins) {
      return emit_error.emit()
             << "top-level 'plugins' must be an object when 'require_all_plugins' is true";
    }
    return 0;
  }
  return plugins.AsMap().size();
}

util::FailureOr<std::vector<std::string>>
parse_required_plugins(const flexbuffers::Reference &root, util::DiagnosticEmitter emit_error) {
  if (!map_has_key(root, "required_plugins"))
    return std::vector<std::string>{};

  auto value = root.AsMap()["required_plugins"];
  if (!value.IsUntypedVector())
    return emit_error.emit() << "top-level 'required_plugins' must be an array";

  auto plugins = value.AsVector();
  std::vector<std::string> names;
  names.reserve(plugins.size());
  for (size_t i = 0; i < plugins.size(); ++i) {
    if (!plugins[i].IsString())
      return emit_error.emit() << "top-level 'required_plugins' entries must be strings";
    std::string name = plugins[i].AsString().str();
    if (!is_valid_plugin_name(name))
      return emit_error.emit() << "invalid required plugin name '" << name << "'";
    names.push_back(std::move(name));
  }
  return names;
}

std::string resolve_plugin_path(const std::string &soname, const std::string &plugin_dir) {
  if (!plugin_dir.empty()) {
    return plugin_dir + "/" + soname;
  }

#if defined(__linux__)
  const ModuleOrigin &origin = resolve_module_origin();
  if (!origin.directory.empty()) {
    // Shared-library hosts trust only plugins installed beside that library.
    if (std::string path = existing_plugin_path(origin.directory / soname); !path.empty()) {
      return path;
    }
    if (origin.is_executable) {
#if defined(RJ_PLUGIN_LOADER_BUILD_CLI_DIR) && defined(RJ_PLUGIN_LOADER_BUILD_PLUGIN_DIR)
      const std::filesystem::path build_cli_directory =
          util::canonical_host_path(RJ_PLUGIN_LOADER_BUILD_CLI_DIR);
      if (!build_cli_directory.empty() && origin.directory == build_cli_directory) {
        if (std::string path = existing_plugin_path(
                std::filesystem::path(RJ_PLUGIN_LOADER_BUILD_PLUGIN_DIR) / soname);
            !path.empty()) {
          return path;
        }
      }
#endif
      // An installed CLI searches only the library directories inside its own
      // prefix. The build CLI uses the exact configured directory above.
      for (const char *library_directory : {"lib", "lib64"}) {
        if (std::string path =
                existing_plugin_path(origin.directory / ".." / library_directory / soname);
            !path.empty()) {
          return path;
        }
      }
    }
  }
#endif

  return soname;
}

bool load_one(const std::string &name, const flexbuffers::Reference &user_cfg,
              ExecutionPluginGroup &group, const std::string &plugin_dir) {
  if (!is_valid_plugin_name(name)) {
    util::Logger::warn("plugin '", name,
                       "': invalid name (allowed: letters, digits, '_', '-'), skipping");
    return false;
  }

  // `name` is validated above, so it cannot contain a path separator; joining a
  // trusted `plugin_dir` in front of it stays inside that directory.
  std::string soname = plugin_library_name(name);
  std::string libpath = resolve_plugin_path(soname, plugin_dir);
  util::LibraryHandle handle = util::open_library(libpath.c_str());
  if (!handle) {
    util::Logger::warn("plugin '", name, "': cannot load ", libpath, ": ",
                       util::last_library_error());
    return false;
  }
  PluginLibrary library(handle, [](util::LibraryHandle loaded) { util::close_library(loaded); });

  auto meta_fn = util::lookup_symbol<PluginMetadataFn>(handle, kPluginMetadataSymbol);
  auto create_fn = util::lookup_symbol<PluginCreateFn>(handle, kPluginCreateSymbol);
  auto destroy_fn = util::lookup_symbol<PluginDestroyFn>(handle, kPluginDestroySymbol);
  if (!meta_fn || !create_fn || !destroy_fn) {
    util::Logger::warn("plugin '", name, "': ", soname, " is missing required exports");
    return false;
  }

  const PluginMetadata *meta = meta_fn();
  if (!meta) {
    util::Logger::warn("plugin '", name, "': metadata export returned null");
    return false;
  }
  if (meta->name && name != meta->name) {
    util::Logger::warn("plugin '", name, "': metadata name '", meta->name,
                       "' differs from library name");
  }

  std::string resolved;
  if (!resolve_config(name, meta->config_schema, user_cfg, resolved)) {
    return false;
  }

  PluginHandle raw = create_fn(resolved.c_str());
  auto *plugin = static_cast<ExecutionPlugin *>(raw);
  if (!plugin) {
    util::Logger::warn("plugin '", name, "': create returned null");
    return false;
  }

  // Own the instance through the plugin's own destroy export so allocation and
  // deallocation stay on the same side of the dynamic-library boundary. Keep `handle` open
  // for the whole lifetime of `owned`: on the rejection path the instance is
  // destroyed via its PluginDeleter (the plugin's destroy_fn), which lives in
  // this library, so the library must still be loaded when that happens.
  bool added = false;
  {
    OwnedPlugin owned(plugin, PluginDeleter{destroy_fn, library});
    added = group.add(std::move(owned));
  }
  if (!added) {
    util::Logger::warn("plugin '", name, "': already loaded, skipping duplicate");
    return false;
  }

  // Only publication of the owning reference is shared. Plugin construction,
  // group mutation, callbacks, and eventual dlclose finalizers stay outside
  // the table lock.
  plugin_libraries().retain(library);
  util::Logger::plugins("plugin '", name, "' loaded");
  return true;
}

/// Parse owned output sinks from the optional top-level `sinks` object.
/// Defaults to a single stderr sink when absent.
///
/// @code{.json}
///   "sinks": { "types": ["stderr", "file"], "dir": "/tmp/out" }
/// @endcode
PluginSinkConfig parse_sink_config(const flexbuffers::Reference &root) {
  PluginSinkConfig config;
  flexbuffers::Reference sinks = root.IsMap() ? root.AsMap()["sinks"] : flexbuffers::Reference();

  // Default: stderr only.
  if (!sinks.IsMap()) {
    config.emplace<StderrSink>();
    return config;
  }

  auto sinks_map = sinks.AsMap();
  auto types = sinks_map["types"];
  std::string dir = sinks_map["dir"].IsString() ? sinks_map["dir"].AsString().c_str() : "";

  if (!types.IsVector()) {
    config.emplace<StderrSink>();
    return config;
  }

  auto vec = types.AsVector();
  bool configured = false;
  for (size_t i = 0; i < vec.size(); ++i) {
    std::string token = vec[i].IsString() ? vec[i].AsString().c_str() : "";
    if (token == "stderr") {
      config.emplace<StderrSink>();
      configured = true;
    } else if (token == "stdout") {
      config.emplace<StdoutSink>();
      configured = true;
    } else if (token == "file") {
      if (!dir.empty()) {
        config.set_file_directory(dir);
        configured = true;
      } else {
        util::Logger::warn("sink type 'file' requested but no 'dir' set");
      }
    }
  }
  if (!configured) {
    config.emplace<StderrSink>();
  }
  return config;
}

PluginLoadResult load_plugins_from_config(const std::string &config_json,
                                          ExecutionPluginGroup &group,
                                          const std::string &plugin_dir) {
  flexbuffers::Builder root_fbb;
  if (!flexbuffer_from_json(config_json, root_fbb))
    return {};

  auto root = flexbuffers::GetRoot(root_fbb.GetBuffer());
  if (!root.IsMap())
    return {};

  auto plugins = root.AsMap()["plugins"];
  if (!plugins.IsMap())
    return {};

  auto pmap = plugins.AsMap();
  auto keys = pmap.Keys();
  auto vals = pmap.Values();
  PluginLoadResult result;
  for (size_t i = 0; i < keys.size(); ++i) {
    std::string name = keys[i].AsKey();
    if (load_one(name, vals[i], group, plugin_dir)) {
      ++result.count;
      result.names.push_back(std::move(name));
    }
  }
  return result;
}

std::vector<std::string> missing_required_plugins(const std::vector<std::string> &required,
                                                  const std::vector<std::string> &loaded) {
  std::vector<std::string> missing;
  for (const std::string &name : required)
    if (std::find(loaded.begin(), loaded.end(), name) == loaded.end())
      missing.push_back(name);
  return missing;
}

util::FailureOr<std::shared_ptr<ExecutionPluginGroup>>
report_missing_required_plugins(const std::vector<std::string> &missing,
                                util::DiagnosticEmitter emit_error) {
  if (missing.size() == 1)
    return emit_error.emit() << "required plugin '" << missing.front() << "' failed to load";

  auto diagnostic = emit_error.emit();
  diagnostic << "required plugins failed to load: ";
  for (size_t i = 0; i < missing.size(); ++i) {
    if (i != 0)
      diagnostic << ", ";
    diagnostic << missing[i];
  }
  return diagnostic;
}

} // namespace

void PluginLoader::prepare_load_origin() {
#if defined(__linux__)
  static_cast<void>(resolve_module_origin());
#endif
}

bool PluginLoader::prepare_load_origin(const char *module_path) {
#if defined(__linux__)
  if (!module_path) {
    return false;
  }
  ModuleOrigin origin = module_origin_from_path(module_path, true);
  if (origin.directory.empty()) {
    return false;
  }
  prepared_module_origin() = std::move(origin);
  return true;
#else
  static_cast<void>(module_path);
  return false;
#endif
}

int PluginLoader::load_from_config(const std::string &config_json, ExecutionPluginGroup &group,
                                   const std::string &plugin_dir) {
  return load_plugins_from_config(config_json, group, plugin_dir).count;
}

util::FailureOr<std::shared_ptr<ExecutionPluginGroup>>
PluginLoader::configure_plugin_group(const std::string &config_json, const std::string &plugin_dir,
                                     util::DiagnosticEmitter emit_error) {
  flexbuffers::Builder root_fbb;
  flatbuffers::Parser parser;
  bool parsed =
      !config_json.empty() && parser.ParseFlexBuffer(config_json.c_str(), nullptr, &root_fbb);
  // ParseFlexBuffer accepts a single value without checking the following token.
  // Match the VM parser's whitespace and comment rules after that value.
  if (parsed) {
    size_t offset = static_cast<size_t>(parser.BytesConsumed());
    while ((offset = config_json.find_first_not_of(" \t\r\n", offset)) != std::string::npos) {
      if (config_json.compare(offset, 2, "//") == 0) {
        offset = config_json.find_first_of("\r\n", offset + 2);
        if (offset == std::string::npos) {
          break;
        }
      } else if (config_json.compare(offset, 2, "/*") == 0) {
        const size_t end = config_json.find("*/", offset + 2);
        if (end == std::string::npos) {
          return emit_error.emit() << "invalid plugin configuration JSON: unterminated comment at "
                                      "offset "
                                   << offset;
        }
        offset = end + 2;
      } else {
        return emit_error.emit()
               << "invalid plugin configuration JSON: unexpected content at offset " << offset;
      }
    }
  }
  // Empty input intentionally configures an empty group.
  if (!parsed && !config_json.empty()) {
    return emit_error.emit() << "invalid plugin configuration JSON: " << parser.error_;
  }
  auto root = parsed ? flexbuffers::GetRoot(root_fbb.GetBuffer()) : flexbuffers::Reference();

  if (parsed && !root.IsMap()) {
    return emit_error.emit() << "plugin configuration must be an object";
  }

  if (map_has_key(root, "profiled")) {
    util::Logger::warn("hook profiling was removed; ignoring top-level 'profiled' config");
  }

  const util::FailureOr<bool> require_all = parse_require_all_plugins(root, emit_error);
  if (require_all.failed()) {
    return util::Result::failure();
  }
  const bool require_all_plugins = require_all.value();
  const util::FailureOr<size_t> requested =
      configured_plugin_count(root, require_all_plugins, emit_error);
  if (requested.failed()) {
    return util::Result::failure();
  }
  const size_t requested_plugins = requested.value();
  const util::FailureOr<std::vector<std::string>> required_plugins =
      parse_required_plugins(root, emit_error);
  if (required_plugins.failed())
    return util::Result::failure();
  auto group = std::make_shared<ExecutionPluginGroup>(parse_sink_config(root));
  group->defer_sinks();
  const PluginLoadResult loaded = load_plugins_from_config(config_json, *group, plugin_dir);
  if (require_all_plugins && static_cast<size_t>(loaded.count) != requested_plugins) {
    return emit_error.emit() << "required plugin loading failed: loaded " << loaded.count << " of "
                             << requested_plugins << " configured plugins";
  }
  const std::vector<std::string> missing =
      missing_required_plugins(required_plugins.value(), loaded.names);
  if (!missing.empty())
    return report_missing_required_plugins(missing, emit_error);
  return group;
}

} // namespace rocjitsu
