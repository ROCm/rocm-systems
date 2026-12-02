// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file plugin_sink.h
/// @brief Output sink abstraction for the plugin system.
///
/// Plugins produce diagnostic output (race reports and kernel
/// logs). Rather than writing directly to stderr, plugins write to a
/// PluginSink. This decouples output destination from output generation:
///
///   - Production: StderrSink (default) — same behavior as writing to stderr.
///   - Tests: StringSink — captures output for assertions, no stderr scraping.
///   - Integration tests: FileSink — writes to <dir>/<plugin_name>.log for
///     structured parsing by test harnesses.
///   - Mixed: the plugin group dispatches to multiple configured sinks
///     (e.g., stderr for interactive viewing + file for test parsing).
///
/// ## Wiring
///
/// The ExecutionPluginGroup owns the sink configuration. When a plugin is
/// added to a group via add(), the group constructs a sink for that plugin
/// (combining shared sinks like stderr with per-plugin file sinks) and
/// assigns it. Loader-created groups defer opening files until onInit(), after
/// the outgoing group has shut down and been destroyed. File-only candidates
/// discard output until then. Plugins access their sink via sink().write("message").
///
/// If a plugin is used without a group (unusual), it falls back to a
/// static StderrSink so output is never silently lost.
///
/// ## Configuration (production path)
///
/// Sinks are configured from the top-level `sinks` object in the rocjitsu
/// config (parsed by PluginLoader::configure_plugin_group):
///
/// @code{.json}
///   "sinks": { "types": ["stderr", "file"], "dir": "/tmp/out" }
/// @endcode
///
///   types   Array of sink types: "stderr", "stdout", "file"
///           (default: ["stderr"]).
///   dir     Directory for file sinks. Each plugin writes to
///           <dir>/<plugin_name>.log.

#pragma once

#include "util/log.h"

#include <cerrno>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <new>
#include <string>
#include <string_view>

namespace rocjitsu {

/// @brief Abstract base for plugin output destinations.
/// @details Sink callbacks must not throw. Output is best effort; sink failures
/// must not replace or suppress an execution failure.
class PluginSink {
public:
  virtual ~PluginSink() = default;
  virtual void write(std::string_view msg) = 0;
};

/// @brief Writes to stderr. Thread-safe via stdio locking.
class StderrSink : public PluginSink {
public:
  void write(std::string_view msg) override { std::fwrite(msg.data(), 1, msg.size(), stderr); }

  static StderrSink &instance() {
    // Late local statistics shutdown can still report through this sink. It
    // owns no resources, so leave it alive until the containing module unmaps.
    alignas(StderrSink) static std::byte storage[sizeof(StderrSink)];
    static auto *sink = ::new (storage) StderrSink();
    return *sink;
  }
};

/// @brief Writes to stdout.
class StdoutSink : public PluginSink {
public:
  void write(std::string_view msg) override { std::fwrite(msg.data(), 1, msg.size(), stdout); }
};

/// @brief Writes to a file. Owns the FILE* handle; flushes after each write.
class FileSink : public PluginSink {
public:
  explicit FileSink(const std::string &path) : file_(std::fopen(path.c_str(), "w")) {
    if (!file_) {
      util::Logger::warn("cannot open plugin sink '", path, "': ", std::strerror(errno));
    }
  }

  ~FileSink() override {
    if (file_) {
      std::fclose(file_);
    }
  }

  FileSink(const FileSink &) = delete;
  FileSink &operator=(const FileSink &) = delete;

  bool is_open() const { return file_ != nullptr; }

  void write(std::string_view msg) override {
    if (file_) {
      std::fwrite(msg.data(), 1, msg.size(), file_);
      std::fflush(file_);
    }
  }

private:
  FILE *file_ = nullptr;
};

/// @brief Captures output into a string. For use in unit tests.
class StringSink : public PluginSink {
public:
  void write(std::string_view msg) override { buf_ += msg; }

  const std::string &str() const { return buf_; }

private:
  std::string buf_;
};

} // namespace rocjitsu
