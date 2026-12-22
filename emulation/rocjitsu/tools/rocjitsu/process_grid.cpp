// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "process_grid.h"

#include "launch_preload.h"

#include <algorithm>
#include <arpa/inet.h>
#include <array>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <iterator>
#include <netinet/in.h>
#include <optional>
#include <ranges>
#include <sstream>
#include <string>
#include <string_view>
#include <sys/prctl.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace rocjitsu::launcher {
namespace {

constexpr int kProcessGridCleanupPollTimeoutMs = 100;
constexpr int kProcessGridIdlePollTimeoutMs = 1'000;
constexpr auto kProcessGridTerminateGrace = std::chrono::seconds(5);
constexpr auto kProcessGridSuccessfulRankDrain = std::chrono::seconds(2);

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

void set_default_environment(LaunchEnvironment &environment, std::string_view name,
                             std::string_view value) {
  const std::string key(name);
  if (environment.get(key) == nullptr) {
    environment.set(key, std::string(value));
  }
}

} // namespace

bool process_grid_owns_environment_variable(std::string_view name) {
  return std::ranges::find(kProcessGridOwnedEnvironment, name) !=
         kProcessGridOwnedEnvironment.end();
}

void apply_process_grid_environment_defaults(LaunchEnvironment &environment) {
  for (const auto &[name, value] : kProcessGridEnvironmentDefaults) {
    set_default_environment(environment, name, value);
  }
}

std::optional<uint16_t> pick_process_grid_head_port() {
  const int fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
  if (fd < 0) {
    return std::nullopt;
  }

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

namespace {

void apply_process_grid_environment(LaunchEnvironment &environment, const ProcessGridOptions &grid,
                                    uint32_t node_rank, uint32_t local_rank, uint16_t head_port) {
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
  environment.set("LOCAL_RANK", std::to_string(local_rank));
  environment.set("ROCJITSU_LOCAL_RANK", std::to_string(local_rank));
  environment.set("NCCL_HOSTID", std::format("rocjitsu-rank-{}", global_rank));
}

int child_status_to_exit_code(int status) {
  if (WIFEXITED(status)) {
    return WEXITSTATUS(status);
  }
  if (WIFSIGNALED(status)) {
    return 128 + WTERMSIG(status);
  }
  return 1;
}

void reraise_process_grid_signal(int signal) {
  if (signal <= 0) {
    return;
  }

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
  int exit_code = 0;
  std::optional<std::chrono::steady_clock::time_point> leader_finished_at;
  bool success_drain_warning_reported = false;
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
  if (command_end == std::string::npos || command_end + 4 >= stat_line.size()) {
    return std::nullopt;
  }

  ProcStat stat;
  stat.pid = pid;
  stat.state = stat_line[command_end + 2];
  std::istringstream fields{std::string(stat_line.substr(command_end + 4))};
  fields >> stat.ppid >> stat.pgid;
  if (!fields) {
    return std::nullopt;
  }
  return stat;
}

std::optional<pid_t> parse_proc_self_stat_pid(std::string_view stat_line) {
  const size_t command_begin = stat_line.find('(');
  if (command_begin == std::string_view::npos || command_begin == 0) {
    return std::nullopt;
  }

  pid_t pid = -1;
  const std::string_view pid_text = stat_line.substr(0, command_begin - 1);
  const auto [end, ec] = std::from_chars(pid_text.data(), pid_text.data() + pid_text.size(), pid);
  if (ec != std::errc() || end != pid_text.data() + pid_text.size()) {
    return std::nullopt;
  }
  return pid;
}

bool procfs_matches_process_namespace() {
  std::ifstream stat_file("/proc/self/stat");
  std::string stat_line;
  if (!std::getline(stat_file, stat_line)) {
    return false;
  }

  const std::optional<pid_t> proc_pid = parse_proc_self_stat_pid(stat_line);
  return proc_pid && *proc_pid == getpid();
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
  if (pgid <= 0) {
    return false;
  }
  errno = 0;
  if (kill(-pgid, 0) == 0) {
    return true;
  }
  return errno != ESRCH;
}

std::optional<ProcStat> read_proc_stat(pid_t pid) {
  std::ifstream stat_file(std::format("/proc/{}/stat", pid));
  std::string stat_line;
  if (!std::getline(stat_file, stat_line)) {
    return std::nullopt;
  }

  return parse_proc_stat(pid, stat_line);
}

std::optional<ProcStat> read_proc_stat(const std::filesystem::directory_entry &entry) {
  const std::string name = entry.path().filename().string();
  if (name.empty() ||
      !std::ranges::all_of(name, [](unsigned char ch) { return std::isdigit(ch) != 0; })) {
    return std::nullopt;
  }

  pid_t pid = -1;
  const auto [end, ec] = std::from_chars(name.data(), name.data() + name.size(), pid);
  if (ec != std::errc() || end != name.data() + name.size()) {
    return std::nullopt;
  }

  return read_proc_stat(pid);
}

std::optional<uint32_t> parse_process_grid_rank(std::string_view text) {
  uint32_t value = 0;
  const char *begin = text.data();
  const char *end = begin + text.size();
  const auto [parsed_end, ec] = std::from_chars(begin, end, value);
  if (ec != std::errc() || parsed_end != end) {
    return std::nullopt;
  }
  return value;
}

std::optional<uint32_t> read_process_grid_rank_from_environ(pid_t pid) {
  std::ifstream environ(std::format("/proc/{}/environ", pid), std::ios::binary);
  if (!environ) {
    return std::nullopt;
  }

  const std::string data((std::istreambuf_iterator<char>(environ)),
                         std::istreambuf_iterator<char>());
  size_t begin = 0;
  while (begin < data.size()) {
    const size_t end = data.find('\0', begin);
    const std::string_view entry(data.data() + begin,
                                 (end == std::string::npos ? data.size() : end) - begin);
    constexpr std::string_view rank_prefix = "RANK=";
    if (entry.starts_with(rank_prefix)) {
      return parse_process_grid_rank(entry.substr(rank_prefix.size()));
    }
    if (end == std::string::npos) {
      break;
    }
    begin = end + 1;
  }
  return std::nullopt;
}

std::optional<bool> process_group_has_non_zombie_members(pid_t pgid) {
  if (pgid <= 0) {
    return false;
  }

  std::error_code ec;
  const std::filesystem::directory_options options =
      std::filesystem::directory_options::skip_permission_denied;
  std::filesystem::directory_iterator it("/proc", options, ec);
  if (ec) {
    return std::nullopt;
  }

  const std::filesystem::directory_iterator end;
  for (; it != end; it.increment(ec)) {
    if (ec) {
      return std::nullopt;
    }

    const std::optional<ProcStat> stat = read_proc_stat(*it);
    if (!stat || stat->pgid != pgid) {
      continue;
    }
    if (stat->state != 'Z') {
      return true;
    }
  }

  return false;
}

void refresh_process_grid_groups(std::vector<ProcessGridRank> &ranks) {
  for (ProcessGridRank &rank : ranks) {
    if (!rank.group_present) {
      continue;
    }

    if (!process_group_exists(rank.pgid)) {
      rank.group_present = false;
      continue;
    }

    if (!rank.cleanup_escalated) {
      continue;
    }

    const std::optional<bool> has_non_zombie_members =
        process_group_has_non_zombie_members(rank.pgid);
    if (has_non_zombie_members.has_value() && !*has_non_zombie_members) {
      rank.group_present = false;
    }
  }
}

bool refresh_adopted_process_grid_child(AdoptedProcessGridChild &child) {
  if (!child.running) {
    return false;
  }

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
  if (rank.pgid <= 0 || !rank.group_present) {
    return;
  }
  if (kill(-rank.pgid, signal) != 0 && errno == ESRCH) {
    rank.group_present = false;
  }
}

bool process_grid_group_was_signaled(const std::vector<pid_t> &signaled_groups, pid_t pgid) {
  return pgid > 0 && std::ranges::find(signaled_groups, pgid) != signaled_groups.end();
}

void remember_process_grid_signaled_group(std::vector<pid_t> &signaled_groups, pid_t pgid) {
  if (pgid <= 0 || process_grid_group_was_signaled(signaled_groups, pgid)) {
    return;
  }
  signaled_groups.push_back(pgid);
}

void forward_process_grid_signal(std::vector<ProcessGridRank> &ranks, int signal) {
  refresh_process_grid_groups(ranks);
  for (ProcessGridRank &rank : ranks) {
    signal_process_grid_rank(rank, signal);
  }
}

void begin_process_grid_rank_cleanup_at(ProcessGridRank &rank, int signal,
                                        std::chrono::steady_clock::time_point started_at,
                                        std::vector<pid_t> &signaled_groups) {
  if (rank.cleanup_started) {
    return;
  }
  const bool already_signaled = process_grid_group_was_signaled(signaled_groups, rank.pgid);
  if (!already_signaled) {
    const bool signal_targets_group = rank.pgid > 0 && rank.group_present;
    signal_process_grid_rank(rank, signal);
    if (signal_targets_group && rank.group_present) {
      remember_process_grid_signaled_group(signaled_groups, rank.pgid);
    }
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
  if (!child.running) {
    return;
  }
  if (!refresh_adopted_process_grid_child(child)) {
    return;
  }

  const pid_t launcher_pgid = getpgrp();
  if (child.pgid > 0 && child.pgid != launcher_pgid) {
    if (signaled_groups != nullptr &&
        process_grid_group_was_signaled(*signaled_groups, child.pgid)) {
      return;
    }
    if (kill(-child.pgid, signal) == 0 || errno != ESRCH) {
      if (signaled_groups != nullptr) {
        remember_process_grid_signaled_group(*signaled_groups, child.pgid);
      }
      return;
    }
  }

  if (kill(child.pid, signal) != 0 && errno == ESRCH) {
    child.running = false;
  }
}

void begin_adopted_process_grid_child_cleanup_at(AdoptedProcessGridChild &child, int signal,
                                                 std::chrono::steady_clock::time_point started_at,
                                                 std::vector<pid_t> &signaled_groups,
                                                 bool already_signaled = false) {
  if (child.cleanup_started) {
    return;
  }
  if (!already_signaled) {
    signal_adopted_process_grid_child(child, signal, &signaled_groups);
  }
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
  for (ProcessGridRank &rank : ranks) {
    begin_process_grid_rank_cleanup_at(rank, signal, started_at, signaled_groups);
  }

  for (AdoptedProcessGridChild &child : adopted_children) {
    if (!refresh_adopted_process_grid_child(child)) {
      continue;
    }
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
    if (by_rank != ranks.end()) {
      return &*by_rank;
    }
  }
  if (child.pgid > 0) {
    auto by_group = std::ranges::find_if(
        ranks, [&](const ProcessGridRank &rank) { return rank.pgid == child.pgid; });
    if (by_group != ranks.end()) {
      return &*by_group;
    }
  }
  return nullptr;
}

void adopt_process_grid_children(const std::vector<ProcessGridRank> &ranks,
                                 std::vector<AdoptedProcessGridChild> &adopted_children) {
  std::error_code ec;
  const std::filesystem::directory_options options =
      std::filesystem::directory_options::skip_permission_denied;
  std::filesystem::directory_iterator it("/proc", options, ec);
  if (ec) {
    return;
  }

  const pid_t launcher_pid = getpid();
  const std::filesystem::directory_iterator end;
  for (; it != end; it.increment(ec)) {
    if (ec) {
      return;
    }

    const std::optional<ProcStat> stat = read_proc_stat(*it);
    if (!stat || stat->ppid != launcher_pid) {
      continue;
    }
    if (std::ranges::any_of(ranks, [&](const ProcessGridRank &rank) {
          return rank.leader_running && rank.pid == stat->pid;
        })) {
      continue;
    }
    if (std::ranges::any_of(adopted_children, [&](const AdoptedProcessGridChild &child) {
          return child.running && child.pid == stat->pid;
        })) {
      continue;
    }

    AdoptedProcessGridChild child{.pid = stat->pid,
                                  .pgid = stat->pgid,
                                  .global_rank = read_process_grid_rank_from_environ(stat->pid)};
    adopted_children.push_back(child);
  }
}

bool process_grid_rank_success_drain_pending(const ProcessGridRank &rank,
                                             std::chrono::steady_clock::time_point now) {
  return !rank.leader_running && !rank.cleanup_started && rank.exit_code == 0 &&
         rank.leader_finished_at &&
         now - *rank.leader_finished_at < kProcessGridSuccessfulRankDrain;
}

bool process_grid_success_drain_in_progress(const std::vector<ProcessGridRank> &ranks) {
  const auto now = std::chrono::steady_clock::now();
  return std::ranges::any_of(ranks, [&](const ProcessGridRank &rank) {
    return process_grid_rank_success_drain_pending(rank, now);
  });
}

void warn_process_grid_success_drain_expired(ProcessGridRank &rank) {
  if (rank.success_drain_warning_reported || rank.leader_running || rank.exit_code != 0 ||
      !rank.leader_finished_at) {
    return;
  }

  rank.success_drain_warning_reported = true;
  std::cerr << std::format(
      "rocjitsu: rank {} still has helper processes after {}s successful-exit drain; "
      "terminating remaining helpers\n",
      rank.global_rank,
      std::chrono::duration_cast<std::chrono::seconds>(kProcessGridSuccessfulRankDrain).count());
}

void start_finished_rank_cleanup(std::vector<ProcessGridRank> &ranks,
                                 std::vector<pid_t> &signaled_groups) {
  const auto now = std::chrono::steady_clock::now();
  for (ProcessGridRank &rank : ranks) {
    if (rank.leader_running || !rank.group_present || rank.cleanup_started) {
      continue;
    }
    if (process_grid_rank_success_drain_pending(rank, now)) {
      continue;
    }
    warn_process_grid_success_drain_expired(rank);
    begin_process_grid_rank_cleanup(rank, SIGTERM, signaled_groups);
  }
}

void start_adopted_process_grid_child_cleanup(
    std::vector<ProcessGridRank> &ranks, std::vector<AdoptedProcessGridChild> &adopted_children,
    bool terminating, int termination_signal,
    std::optional<std::chrono::steady_clock::time_point> termination_started_at,
    std::vector<pid_t> &signaled_groups) {
  const bool any_rank_leader_running = std::ranges::any_of(ranks, &ProcessGridRank::leader_running);
  const auto now = std::chrono::steady_clock::now();
  for (AdoptedProcessGridChild &child : adopted_children) {
    if (!child.running || child.cleanup_started) {
      continue;
    }
    if (!refresh_adopted_process_grid_child(child)) {
      continue;
    }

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
      if (process_grid_rank_success_drain_pending(*owner, now)) {
        continue;
      }
      if (!owner->cleanup_started) {
        warn_process_grid_success_drain_expired(*owner);
        begin_process_grid_rank_cleanup(*owner, SIGTERM, signaled_groups);
      }
      const bool already_signaled = process_grid_group_was_signaled(signaled_groups, child.pgid) ||
                                    (child.pgid > 0 && child.pgid == owner->pgid);
      begin_adopted_process_grid_child_cleanup_at(child, SIGTERM, owner->cleanup_started_at,
                                                  signaled_groups, already_signaled);
      continue;
    }

    if (owner == nullptr && !any_rank_leader_running &&
        !process_grid_success_drain_in_progress(ranks)) {
      begin_adopted_process_grid_child_cleanup(child, SIGTERM, signaled_groups);
    }
  }
}

void escalate_process_grid_cleanup(std::vector<ProcessGridRank> &ranks,
                                   std::vector<AdoptedProcessGridChild> &adopted_children) {
  const auto now = std::chrono::steady_clock::now();
  for (ProcessGridRank &rank : ranks) {
    if (!rank.cleanup_started || rank.cleanup_escalated || !rank.group_present) {
      continue;
    }
    if (now - rank.cleanup_started_at < kProcessGridTerminateGrace) {
      continue;
    }
    signal_process_grid_rank(rank, SIGKILL);
    rank.cleanup_escalated = true;
  }
  for (AdoptedProcessGridChild &child : adopted_children) {
    if (!child.cleanup_started || child.cleanup_escalated || !child.running) {
      continue;
    }
    if (now - child.cleanup_started_at < kProcessGridTerminateGrace) {
      continue;
    }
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
        if (adopted != adopted_children.end()) {
          adopted->running = false;
        }
        continue;
      }
      found->leader_running = false;
      const int child_exit = child_status_to_exit_code(status);
      found->leader_finished_at = std::chrono::steady_clock::now();
      found->exit_code = child_exit;
      if (child_exit != 0 && exit_code == 0) {
        report_process_grid_rank_failure(*found, status);
        exit_code = child_exit;
        start_shutdown = true;
      }
      continue;
    }
    if (done == 0) {
      return start_shutdown;
    }
    if (errno == EINTR) {
      continue;
    }
    if (errno == ECHILD) {
      if (std::ranges::any_of(ranks, &ProcessGridRank::leader_running)) {
        std::cerr << "rocjitsu: lost process-grid child status while ranks were still tracked\n";
        if (exit_code == 0) {
          exit_code = 1;
        }
        for (ProcessGridRank &rank : ranks) {
          rank.leader_running = false;
        }
        return true;
      }
      for (AdoptedProcessGridChild &child : adopted_children) {
        child.running = false;
      }
      return start_shutdown;
    }
    std::cerr << std::format("rocjitsu: waitpid failed: {}\n", strerror(errno));
    if (exit_code == 0) {
      exit_code = 1;
    }
    return true;
  }
}

int wait_for_process_grid(std::vector<ProcessGridRank> ranks, const sigset_t &control_signals,
                          int &handled_signal, std::vector<pid_t> signaled_groups = {},
                          int initial_exit_code = 0, int initial_shutdown_signal = 0,
                          bool initial_shutdown_is_cancellation = false) {
  int exit_code = initial_exit_code;
  bool terminating = false;
  int termination_signal = SIGTERM;
  std::optional<std::chrono::steady_clock::time_point> termination_started_at;
  std::vector<AdoptedProcessGridChild> adopted_children;
  auto begin_termination = [&](int signal) {
    if (terminating) {
      return;
    }
    const auto started_at = std::chrono::steady_clock::now();
    termination_signal = signal;
    termination_started_at = started_at;
    begin_process_grid_termination(ranks, adopted_children, signal, started_at, signaled_groups);
    terminating = true;
    refresh_process_grid_groups(ranks);
  };
  if (initial_shutdown_signal != 0) {
    if (initial_shutdown_is_cancellation) {
      handled_signal = initial_shutdown_signal;
    }
    begin_termination(initial_shutdown_signal);
  }

  for (;;) {
    if (reap_process_grid_children(ranks, adopted_children, exit_code)) {
      begin_termination(SIGTERM);
    }

    start_finished_rank_cleanup(ranks, signaled_groups);
    adopt_process_grid_children(ranks, adopted_children);
    start_adopted_process_grid_child_cleanup(ranks, adopted_children, terminating,
                                             termination_signal, termination_started_at,
                                             signaled_groups);
    refresh_process_grid_groups(ranks);
    escalate_process_grid_cleanup(ranks, adopted_children);
    refresh_process_grid_groups(ranks);
    if (!process_grid_has_live_work(ranks, adopted_children)) {
      break;
    }

    const int timeout_ms = process_grid_cleanup_in_progress(ranks, adopted_children) ||
                                   process_grid_success_drain_in_progress(ranks)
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
      if (exit_code == 0) {
        exit_code = 128 + signal;
      }
      handled_signal = signal;
      begin_termination(signal);
    } else if (signal < 0 && errno != EAGAIN && errno != EINTR) {
      std::cerr << std::format("rocjitsu: sigtimedwait failed: {}\n", strerror(errno));
      if (exit_code == 0) {
        exit_code = 1;
      }
      begin_termination(SIGTERM);
    }
  }

  return exit_code;
}

bool configure_process_grid_stdin(bool inherit_stdin) {
  if (inherit_stdin) {
    return true;
  }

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

int run_process_grid_supervisor(char *const app_argv[], LaunchEnvironment &environment,
                                const ProcessGridOptions &grid, uint16_t head_port,
                                const sigset_t &rank_signal_mask,
                                const struct sigaction &rank_sigchld_action) {
  if (!procfs_matches_process_namespace()) {
    std::cerr << "rocjitsu: process grid requires /proc from the current PID namespace\n";
    return 1;
  }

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
    if (changed_subreaper) {
      prctl(PR_SET_CHILD_SUBREAPER, 0);
    }
    return 1;
  }

  auto restore_launcher_state = [&]() {
    sigprocmask(SIG_SETMASK, &supervisor_previous_signals, nullptr);
    if (changed_subreaper) {
      prctl(PR_SET_CHILD_SUBREAPER, 0);
    }
  };
  int handled_signal = 0;
  auto finish_supervisor = [&](int exit_code) {
    restore_launcher_state();
    if (handled_signal != 0) {
      reraise_process_grid_signal(handled_signal);
    }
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
        if (getppid() != launcher_pid) {
          _exit(128 + SIGTERM);
        }
        if (setpgid(0, 0) != 0) {
          std::cerr << std::format("rocjitsu: setpgid failed: {}\n", strerror(errno));
          _exit(127);
        }
        sigprocmask(SIG_SETMASK, &rank_signal_mask, nullptr);
        if (!configure_process_grid_stdin(inherit_stdin)) {
          _exit(127);
        }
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
                            .global_rank = node_rank * grid.nproc_per_node + local_rank,
                            .leader_finished_at = std::nullopt});
        const int exit_code =
            wait_for_process_grid(std::move(children), control_signals, handled_signal,
                                  std::move(signaled_groups), 1, SIGTERM);
        return finish_supervisor(exit_code);
      }
      children.push_back(
          ProcessGridRank{.pid = child,
                          .pgid = child,
                          .global_rank = node_rank * grid.nproc_per_node + local_rank,
                          .leader_finished_at = std::nullopt});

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
        const int exit_code = wait_for_process_grid(std::move(children), control_signals,
                                                    handled_signal, std::move(signaled_groups),
                                                    128 + pending_signal, pending_signal, true);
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

} // namespace

int launch_process_grid(char *const app_argv[], LaunchEnvironment &environment,
                        const ProcessGridOptions &grid, uint16_t head_port) {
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
    if (reset_sigchld) {
      sigaction(SIGCHLD, &previous_sigchld, nullptr);
    }
    return 1;
  }

  auto restore_launcher_state = [&]() {
    sigprocmask(SIG_SETMASK, &previous_signals, nullptr);
    if (reset_sigchld) {
      sigaction(SIGCHLD, &previous_sigchld, nullptr);
    }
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
    if (setpgid(0, 0) != 0) {
      std::cerr << std::format("rocjitsu: setpgid failed: {}\n", strerror(errno));
      _exit(127);
    }
    if (prctl(PR_SET_PDEATHSIG, SIGTERM) != 0) {
      std::cerr << std::format("rocjitsu: prctl(PR_SET_PDEATHSIG) failed: {}\n", strerror(errno));
      _exit(127);
    }
    if (getppid() != launcher_pid) {
      _exit(128 + SIGTERM);
    }
    const int exit_code = run_process_grid_supervisor(app_argv, environment, grid, head_port,
                                                      previous_signals, previous_sigchld);
    _exit(exit_code);
  }

  const int setpgid_result = setpgid(supervisor, supervisor);
  if (setpgid_result != 0 && errno != EACCES && errno != ESRCH) {
    std::cerr << std::format("rocjitsu: setpgid failed: {}\n", strerror(errno));
    kill(supervisor, SIGTERM);
    waitpid(supervisor, nullptr, 0);
    restore_launcher_state();
    return 1;
  }

  int exit_code = 1;
  int forwarded_shutdown_signal = 0;
  int reraise_signal = 0;
  for (;;) {
    int status = 0;
    const pid_t done = waitpid(supervisor, &status, WNOHANG);
    if (done == supervisor) {
      if (WIFSIGNALED(status)) {
        reraise_signal = WTERMSIG(status);
      }
      exit_code = child_status_to_exit_code(status);
      break;
    }
    if (done < 0) {
      if (errno == EINTR) {
        continue;
      }
      std::cerr << std::format("rocjitsu: waitpid failed: {}\n", strerror(errno));
      break;
    }

    const timespec timeout{.tv_sec = 0, .tv_nsec = kProcessGridCleanupPollTimeoutMs * 1'000'000L};
    const int signal = sigtimedwait(&control_signals, nullptr, &timeout);
    if (signal == SIGCHLD) {
      continue;
    }
    if (signal == SIGINT || signal == SIGTERM || signal == SIGUSR1 || signal == SIGUSR2) {
      if ((signal == SIGINT || signal == SIGTERM) && forwarded_shutdown_signal == 0) {
        forwarded_shutdown_signal = signal;
      }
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
      exit_code == 128 + forwarded_shutdown_signal) {
    reraise_signal = forwarded_shutdown_signal;
  }
  if (reraise_signal != 0) {
    reraise_process_grid_signal(reraise_signal);
  }
  return exit_code;
}

} // namespace rocjitsu::launcher
