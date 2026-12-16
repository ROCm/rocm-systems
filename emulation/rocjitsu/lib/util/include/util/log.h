// Copyright (c) 2025-2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#ifndef UTIL_LOG_H_
#define UTIL_LOG_H_

#include <algorithm>
#include <atomic>
#include <cctype>
#include <concepts>
#include <cstdlib>
#include <format>
#include <iostream>
#include <mutex>
#include <ostream>
#include <sstream>
#include <string>
#include <string_view>

namespace util {

/// @brief Unified logging and debug output for rocjitsu.
///
/// @details Log groups are bounded at compile time via a bitmask
/// (e.g., cmake -DRJ_LOG_GROUPS=VM) and filtered at runtime via environment
/// variables:
///   - RJ_LOG=quiet|error|warn|info|debug (default: warn; 1 selects warn)
///   - RJ_LOG_GROUPS=OFF|ALL|VM,CP,DBT_HOOKS,PLUGINS,DRIVER
///
/// Group output requires RJ_LOG=info or higher, and the group must also be
/// compiled in.
///
/// All output is mutex-protected to prevent interleaved lines from concurrent
/// threads.
///
/// Two print overloads per group:
///
///   // Variadic fold, args evaluated eagerly:
///   Logger::vm("addr=0x", std::hex, addr, std::dec, " size=", size);
///
///   // Lambda, body only evaluated when group is enabled:
///   Logger::vm([&](auto &os) {
///     os << std::format("addr={:#x} size={}", addr, size);
///   });
///
/// The lambda form is preferred when arguments are expensive to compute
/// (e.g., hex dumps, register snapshots) since the lambda body compiles
/// to nothing when the group is disabled.
class Logger {
public:
  /// @brief Runtime severity levels ordered from quietest to most verbose.
  enum class Level : unsigned {
    QUIET = 0,
    ERROR = 1,
    WARN = 2,
    INFO = 3,
    DEBUG = 4,
  };

  /// @brief Log group IDs, independently enableable via RJ_LOG_GROUPS.
  enum Group : unsigned {
    GROUP_VM = 0,        ///< Instruction execution, VGPR dumps, memory access.
    GROUP_CP = 1,        ///< Command processor: doorbell, dispatch, completion.
    GROUP_DBT_HOOKS = 2, ///< ROCR HSA tools DBT hook tracing.
    GROUP_PLUGINS = 3,   ///< Plugin discovery, loading, and configuration.
    GROUP_DRIVER = 4,    ///< KFD driver: ioctl dispatch, process/session state.
    GROUP_CONSAN = 5,    ///< ConSan qualification, instrumentation and capture.
  };

  static constexpr unsigned kAllGroupsMask = (1u << GROUP_VM) | (1u << GROUP_CP) |
                                             (1u << GROUP_DBT_HOOKS) | (1u << GROUP_PLUGINS) |
                                             (1u << GROUP_DRIVER);

  /// @brief Human-readable group name for log prefixes.
  static constexpr std::string_view group_name(unsigned group_id) {
    switch (group_id) {
    case GROUP_VM:
      return "VM";
    case GROUP_CP:
      return "CP";
    case GROUP_DBT_HOOKS:
      return "DBT_HOOKS";
    case GROUP_PLUGINS:
      return "PLUGINS";
    case GROUP_DRIVER:
      return "DRIVER";
    case GROUP_CONSAN:
      return "CONSAN";
    default:
      return " ";
    }
  }

  /// @brief Bitmask of enabled log groups (compile-time upper bound, via cmake).
#ifdef RJ_LOG_GROUPS
  static constexpr unsigned groups = RJ_LOG_GROUPS;
#else
  static constexpr unsigned groups = 0;
#endif

#ifndef NDEBUG
  static constexpr bool debug_enabled = true;
#else
  static constexpr bool debug_enabled = false;
#endif

  /// @brief Check if a specific group is enabled at compile time.
  static constexpr bool group_enabled(unsigned group_id) {
    return (groups & (1u << group_id)) != 0;
  }

  /// @brief Returns true when any group logging is compiled in.
  static constexpr bool enabled() { return groups != 0; }

  /// @brief Parse a runtime log level string (case-insensitive).
  static Level parse_level(std::string_view raw) {
    std::string val = normalize_token(raw);
    if (val.empty() || val == "1") {
      return Level::WARN;
    }
    if (val == "quiet" || val == "off" || val == "none" || val == "0") {
      return Level::QUIET;
    }
    if (val == "error" || val == "err") {
      return Level::ERROR;
    }
    if (val == "warn" || val == "warning") {
      return Level::WARN;
    }
    if (val == "info") {
      return Level::INFO;
    }
    if (val == "debug" || val == "trace") {
      return Level::DEBUG;
    }
    return Level::WARN;
  }

  /// @brief Parse a runtime RJ_LOG_GROUPS string into a group bitmask.
  static unsigned parse_groups(std::string_view raw) {
    std::string val = normalize_token(raw);
    if (val.empty() || val == "off" || val == "0" || val == "none") {
      return 0;
    }
    if (val == "all") {
      return kAllGroupsMask;
    }
    if (val.rfind("0x", 0) == 0) {
      unsigned long parsed = std::strtoul(val.c_str(), nullptr, 16);
      return static_cast<unsigned>(parsed);
    }
    if (std::all_of(val.begin(), val.end(), [](unsigned char c) { return std::isdigit(c); })) {
      unsigned long parsed = std::strtoul(val.c_str(), nullptr, 10);
      return static_cast<unsigned>(parsed);
    }

    unsigned mask = 0;
    size_t start = 0;
    while (start <= val.size()) {
      size_t comma = val.find(',', start);
      std::string token = normalize_token(
          val.substr(start, comma == std::string::npos ? std::string::npos : comma - start));
      if (token == "all") {
        mask |= kAllGroupsMask;
      }
      for (unsigned id = GROUP_VM; id <= GROUP_DRIVER; ++id) {
        if (token == normalize_token(group_name(id))) {
          mask |= (1u << id);
        }
      }
      if (comma == std::string::npos) {
        break;
      }
      start = comma + 1;
    }
    return mask;
  }

  /// @brief Current runtime log level.
  static Level runtime_level() {
    return static_cast<Level>(runtime_level_storage().load(std::memory_order_relaxed));
  }

  /// @brief Current runtime group bitmask.
  static unsigned runtime_groups() {
    return runtime_groups_storage().load(std::memory_order_relaxed);
  }

  /// @brief Explicitly set runtime level (for programmatic control and unit tests).
  static void set_runtime_level(Level level) {
    runtime_level_storage().store(static_cast<unsigned>(level), std::memory_order_relaxed);
  }

  /// @brief Explicitly set runtime group mask (for programmatic control and unit tests).
  static void set_runtime_groups(unsigned mask) {
    runtime_groups_storage().store(mask, std::memory_order_relaxed);
  }

  /// @brief Re-read RJ_LOG and RJ_LOG_GROUPS from the process environment.
  static void reload_env() {
    set_runtime_level(load_level_from_env());
    set_runtime_groups(load_groups_from_env());
  }

  /// @brief Check if a specific group is enabled at both compile time and runtime.
  static bool runtime_group_enabled(unsigned group_id) {
    const unsigned bit = (1u << group_id);
    if ((groups & bit) == 0) {
      return false;
    }
    return runtime_level() >= Level::INFO && (runtime_groups() & bit) != 0;
  }

  /// @brief Returns true when any group logging is enabled at compile time and runtime.
  static bool runtime_enabled() {
    return groups != 0 && runtime_level() >= Level::INFO && (groups & runtime_groups()) != 0;
  }

  /// @brief Emit debug output. Compiled to nothing in Release builds.
  template <typename... Args> static void debug_print(Args &&...args) {
    if constexpr (debug_enabled) {
      if (runtime_level() < Level::DEBUG) {
        return;
      }
      std::ostringstream buf;
      buf << "[rj debug] ";
      (buf << ... << args);
      buf << '\n';
      emit(buf.str());
    }
  }

  /// @brief Lambda overload, body only evaluated in Debug builds at DEBUG level.
  template <typename Fn>
    requires std::invocable<Fn, std::ostringstream &>
  static void debug_print(Fn &&fn) {
    if constexpr (debug_enabled) {
      if (runtime_level() < Level::DEBUG) {
        return;
      }
      std::ostringstream buf;
      buf << "[rj debug] ";
      fn(buf);
      buf << '\n';
      emit(buf.str());
    }
  }

  /// @brief Emit log output if the specified group is enabled at compile time and runtime.
  /// @details Compiles to nothing for compile-time disabled groups. Thread-safe via
  /// shared mutex.
  template <unsigned GroupId, typename... Args> static void print(Args &&...args) {
    if constexpr ((groups & (1u << GroupId)) != 0) {
      if (!runtime_group_enabled(GroupId)) {
        return;
      }
      std::ostringstream buf;
      buf << std::format("[rj log {}] ", group_name(GroupId));
      (buf << ... << args);
      buf << '\n';
      emit(buf.str());
    }
  }

  /// @brief Lambda overload, body only evaluated when group is enabled.
  /// @details Preferred when arguments are expensive to prepare.
  template <unsigned GroupId, typename Fn>
    requires std::invocable<Fn, std::ostringstream &>
  static void print(Fn &&fn) {
    if constexpr ((groups & (1u << GroupId)) != 0) {
      if (!runtime_group_enabled(GroupId)) {
        return;
      }
      std::ostringstream buf;
      auto pos_before = buf.tellp();
      fn(buf);
      if (buf.tellp() == pos_before) {
        return;
      }
      std::ostringstream out;
      out << std::format("[rj log {}] ", group_name(GroupId));
      out << buf.str() << '\n';
      emit(out.str());
    }
  }

  /// @brief Emit an error message when runtime level >= ERROR.
  template <typename... Args> static void error(Args &&...args) {
    if (runtime_level() < Level::ERROR) {
      return;
    }
    std::ostringstream buf;
    buf << "[rj error] ";
    (buf << ... << args);
    buf << '\n';
    emit(buf.str());
  }

  /// @brief Emit a warning message when runtime level >= WARN (default).
  template <typename... Args> static void warn(Args &&...args) {
    if (runtime_level() < Level::WARN) {
      return;
    }
    std::ostringstream buf;
    buf << "[rj warn] ";
    (buf << ... << args);
    buf << '\n';
    emit(buf.str());
  }

  /// @brief Emit an informational message when runtime level >= INFO.
  template <typename... Args> static void info(Args &&...args) {
    if (runtime_level() < Level::INFO) {
      return;
    }
    std::ostringstream buf;
    buf << "[rj info] ";
    (buf << ... << args);
    buf << '\n';
    emit(buf.str());
  }

  /// @brief Convenience for logging in GROUP_VM, variadic.
  template <typename... Args> static void vm(Args &&...args) {
    print<GROUP_VM>(std::forward<Args>(args)...);
  }

  /// @brief Convenience for logging in GROUP_VM, lambda.
  template <typename Fn>
    requires std::invocable<Fn, std::ostringstream &>
  static void vm(Fn &&fn) {
    print<GROUP_VM>(std::forward<Fn>(fn));
  }

  /// @brief Convenience for logging in GROUP_CP, variadic.
  template <typename... Args> static void cp(Args &&...args) {
    print<GROUP_CP>(std::forward<Args>(args)...);
  }

  /// @brief Convenience for logging in GROUP_CP, lambda.
  template <typename Fn>
    requires std::invocable<Fn, std::ostringstream &>
  static void cp(Fn &&fn) {
    print<GROUP_CP>(std::forward<Fn>(fn));
  }

  /// @brief Convenience for logging ROCR HSA tools DBT hook activity.
  template <typename... Args> static void dbt_hooks(Args &&...args) {
    print<GROUP_DBT_HOOKS>(std::forward<Args>(args)...);
  }

  /// @brief Lambda overload for ROCR HSA tools DBT hook logging.
  template <typename Fn>
    requires std::invocable<Fn, std::ostringstream &>
  static void dbt_hooks(Fn &&fn) {
    print<GROUP_DBT_HOOKS>(std::forward<Fn>(fn));
  }

  /// @brief Convenience for logging plugin discovery/loading, variadic.
  template <typename... Args> static void plugins(Args &&...args) {
    print<GROUP_PLUGINS>(std::forward<Args>(args)...);
  }

  /// @brief Lambda overload for plugin discovery/loading logging.
  template <typename Fn>
    requires std::invocable<Fn, std::ostringstream &>
  static void plugins(Fn &&fn) {
    print<GROUP_PLUGINS>(std::forward<Fn>(fn));
  }

  /// @brief Convenience for logging in GROUP_DRIVER, variadic.
  template <typename... Args> static void driver(Args &&...args) {
    print<GROUP_DRIVER>(std::forward<Args>(args)...);
  }

  /// @brief Convenience for ConSan qualification, instrumentation and capture.
  template <typename... Args> static void consan(Args &&...args) {
    print<GROUP_CONSAN>(std::forward<Args>(args)...);
  }

  template <typename Fn>
    requires std::invocable<Fn, std::ostringstream &>
  static void consan(Fn &&fn) {
    print<GROUP_CONSAN>(std::forward<Fn>(fn));
  }

  /// @brief Convenience for logging in GROUP_DRIVER, lambda.
  template <typename Fn>
    requires std::invocable<Fn, std::ostringstream &>
  static void driver(Fn &&fn) {
    print<GROUP_DRIVER>(std::forward<Fn>(fn));
  }

private:
  static std::string normalize_token(std::string_view sv) {
    size_t first = 0;
    while (first < sv.size() && std::isspace(static_cast<unsigned char>(sv[first]))) {
      ++first;
    }
    size_t last = sv.size();
    while (last > first && std::isspace(static_cast<unsigned char>(sv[last - 1]))) {
      --last;
    }
    std::string out(sv.substr(first, last - first));
    for (char &ch : out) {
      ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return out;
  }

  static Level load_level_from_env() {
    if (const char *env = std::getenv("RJ_LOG")) {
      return parse_level(env);
    }
    return Level::WARN;
  }

  static unsigned load_groups_from_env() {
    if (const char *env = std::getenv("RJ_LOG_GROUPS")) {
      return parse_groups(env);
    }
    return groups;
  }

  static std::atomic<unsigned> &runtime_level_storage() {
    static std::atomic<unsigned> level{static_cast<unsigned>(load_level_from_env())};
    return level;
  }

  static std::atomic<unsigned> &runtime_groups_storage() {
    static std::atomic<unsigned> mask{load_groups_from_env()};
    return mask;
  }

  static std::mutex &mutex() {
    static std::mutex m;
    return m;
  }

  static void emit(const std::string &s) {
    std::lock_guard<std::mutex> lock(mutex());
    std::cerr << s;
  }
};

} // namespace util

#endif // UTIL_LOG_H_
