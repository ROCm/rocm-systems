/*
Copyright (c) 2026 - present Advanced Micro Devices, Inc. All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
*/

#include "rdc_modules/rdc_rocp/RdcRocpHelperClient.h"

#include <fcntl.h>
#include <signal.h>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstring>
#include <system_error>
#include <thread>
#include <utility>

#include "amd_smi/amdsmi.h"
#include "rdc_lib/RdcLogger.h"
#include "rdc_lib/impl/SmiUtils.h"
#include "rdc_modules/rdc_rocp/RdcRocpProtocol.h"

extern char** environ;

namespace amd {
namespace rdc {

namespace {

namespace ipc = rocp_ipc;
using Clock = std::chrono::steady_clock;

// Stopped helpers of the process that a kill did not end, as one that waits in a GPU driver that
// does not answer: a new helper would only wait there too.
std::atomic<uint32_t> g_unended_helpers{0};

// Moves a descriptor above `lowest`, close-on-exec, and closes the original; the same descriptor
// when it is above already. -1 with errno set when it cannot.
int move_above(int fd, int lowest) {
  if (fd > lowest) {
    return fd;
  }
  const int moved = fcntl(fd, F_DUPFD_CLOEXEC, lowest + 1);
  const int error = errno;
  close(fd);
  errno = error;
  return moved;
}

// Waits for a stopped helper to exit, kills it if it has not after `grace`, and reaps it. One that
// the kill does not end within another `grace`, as when it waits in the GPU driver, is reaped
// when it ends, on a thread of its own. A process that ignores SIGCHLD, or reaps every child
// itself, makes waitpid() fail with ECHILD once the helper is gone: it is then not killed, as its
// pid may be another process's by then.
void reap(pid_t pid, std::chrono::milliseconds grace) {
  Clock::time_point deadline = Clock::now() + grace;
  bool killed = false;
  for (;;) {
    int status = 0;
    const pid_t reaped = waitpid(pid, &status, WNOHANG);
    if (reaped == pid) {
      if (WIFSIGNALED(status) && !killed) {
        // SIGTERM: the service of the process stops, which also stops its helper.
        RDC_LOG(WTERMSIG(status) == SIGTERM ? RDC_DEBUG : RDC_ERROR,
                "The profiler helper " << pid << " ended with signal " << WTERMSIG(status));
      }
      return;
    }
    if (reaped < 0 && errno != EINTR) {
      return;
    }
    if (reaped == 0 && Clock::now() >= deadline) {
      if (killed) {
        RDC_LOG(RDC_ERROR, "The profiler helper " << pid << " does not end after a kill");
        ++g_unended_helpers;
        try {
          std::thread([pid] {
            int status = 0;
            while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {
            }
            --g_unended_helpers;
          }).detach();
        } catch (...) {
          // It stays counted: another helper could get stuck in the driver the same way.
          RDC_LOG(RDC_ERROR, "No thread can wait for the profiler helper "
                                 << pid << ", which stays unreaped: no profiler helper starts "
                                 << "again until this program restarts");
        }
        return;
      }
      RDC_LOG(RDC_ERROR, "The profiler helper " << pid << " did not exit when stopped: killing it");
      kill(pid, SIGKILL);
      killed = true;
      deadline = Clock::now() + grace;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
}

// The profiler agent of each RDC GPU index: the agent with the GPU's KFD id. A partition instance
// is also found by its encoded entity index (gS.P), which the telemetry may use.
std::map<uint32_t, uint32_t> map_gpus_to_agents(const std::vector<uint64_t>& gpu_ids) {
  std::map<uint32_t, uint32_t> agent_of_gpu;
  std::shared_ptr<const GpuHandleTable> table = get_flat_gpu_table();
  const GpuHandleTable& flat_table = *table;
  for (uint32_t flat_idx = 0; flat_idx < flat_table.size(); flat_idx++) {
    if (!flat_table[flat_idx].available) {
      continue;  // a GPU AMD SMI cannot identify has no profiler agent
    }
    amdsmi_kfd_info_t kfd_info = {};
    const amdsmi_status_t status = amdsmi_get_gpu_kfd_info(flat_table[flat_idx].handle, &kfd_info);
    if (status != AMDSMI_STATUS_SUCCESS) {
      RDC_LOG(RDC_ERROR, "Failed to get KFD info for flat GPU "
                             << flat_idx << " (socket " << flat_table[flat_idx].socket_index
                             << ", proc " << flat_table[flat_idx].proc_index << "): " << status);
      continue;
    }
    for (uint32_t agent = 0; agent < gpu_ids.size(); agent++) {
      if (gpu_ids[agent] != kfd_info.kfd_id) {
        continue;
      }
      RDC_LOG(RDC_DEBUG, "Flat[" << flat_idx << "] <-> Profiler[" << agent << "] = KFD_ID["
                                 << kfd_info.kfd_id << "]");
      agent_of_gpu.insert({flat_idx, agent});
      rdc_entity_info_t part_info{};
      part_info.device_index = flat_table[flat_idx].socket_index;
      part_info.instance_index = flat_table[flat_idx].proc_index;
      part_info.entity_role = RDC_DEVICE_ROLE_PARTITION_INSTANCE;
      agent_of_gpu.insert({rdc_get_entity_index_from_info(part_info), agent});
      break;
    }
  }
  return agent_of_gpu;
}

}  // namespace

RdcRocpHelperClient::RdcRocpHelperClient(std::string helper, std::string device, Timeouts timeouts)
    : helper_path_(std::move(helper)),
      device_path_(std::move(device)),
      timeouts_(timeouts),
      owner_(getpid()) {}

RdcRocpHelperClient::~RdcRocpHelperClient() { stop(); }

void RdcRocpHelperClient::stop() {
  if (getpid() != owner_) {
    return;  // a child that the process forked without exec: the helper is the parent's
  }
  {
    std::lock_guard<std::mutex> lock(mutex_);
    ended_ = true;
    watchers_ = 0;
    stop_locked();
  }
  {
    // A read in flight ends at once: its helper's socket is shut down.
    std::lock_guard<std::mutex> reading(read_mutex_);
    finish_stopped(true);
  }
  // The helpers that a read or the last unwatch stopped before are reaped on threads of their own.
  std::unique_lock<std::mutex> lock(mutex_);
  reaped_.wait(lock, [this] { return reaping_ == 0; });
}

void RdcRocpHelperClient::add_watcher() {
  if (getpid() != owner_) {
    return;
  }
  std::lock_guard<std::mutex> lock(mutex_);
  if (ended_) {
    return;
  }
  ++watchers_;
  if (helper_ == nullptr && (failure_ == RDC_ST_OK || Clock::now() >= retry_at_)) {
    spawn_locked();
  }
}

void RdcRocpHelperClient::remove_watcher() {
  if (getpid() != owner_) {
    return;
  }
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (watchers_ == 0 || --watchers_ > 0) {
      return;
    }
    stop_locked();
    // The next watch starts afresh, whatever failed in this one.
    failure_ = RDC_ST_OK;
    backoff_ = std::chrono::milliseconds(0);
  }
  finish_stopped_unless_reading();
}

void RdcRocpHelperClient::delay_next_start_locked() {
  backoff_ = std::min(std::max(timeouts_.retry, backoff_ * 2), timeouts_.retry_max);
  retry_at_ = Clock::now() + backoff_;
}

void RdcRocpHelperClient::spawn_locked() {
  const auto start_failed = [this](const std::string& what, int error) {
    RDC_LOG(RDC_ERROR, "The profiler helper " << helper_path_ << " cannot start: " << what << ": "
                                              << strerror(error));
    failure_ = RDC_ST_FAIL_LOAD_MODULE;
    delay_next_start_locked();
  };
  if (g_unended_helpers > 0) {
    start_failed("an earlier helper did not end after a kill", EBUSY);
    return;
  }
  int sockets[2] = {-1, -1};
  if (socketpair(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0, sockets) != 0) {
    start_failed("socketpair", errno);
    return;
  }
  // Neither end may take a standard descriptor that the process left closed, where its own
  // output would go into the socket, nor the helper's descriptor: with RHEL 8's glibc 2.28, a
  // spawn's dup2 of a descriptor onto itself leaves it close-on-exec.
  const int own_end = move_above(sockets[0], ipc::kHelperFd);
  if (own_end < 0) {
    const int error = errno;
    close(sockets[1]);
    start_failed("fcntl", error);
    return;
  }
  const int child_end = move_above(sockets[1], ipc::kHelperFd);
  if (child_end < 0) {
    const int error = errno;
    close(own_end);
    start_failed("fcntl", error);
    return;
  }
  // The helper gets default signal actions and no blocked signal, whatever the thread that starts
  // it has: a host may block or ignore signals that the helper's libraries rely on.
  sigset_t none;
  sigemptyset(&none);
  sigset_t all;
  sigfillset(&all);
  char* argv[] = {const_cast<char*>(helper_path_.c_str()), const_cast<char*>(device_path_.c_str()),
                  nullptr};
  pid_t pid = -1;
  posix_spawn_file_actions_t actions;
  int error = posix_spawn_file_actions_init(&actions);
  if (error == 0) {
    posix_spawnattr_t attributes;
    error = posix_spawnattr_init(&attributes);
    if (error == 0) {
      error = posix_spawn_file_actions_adddup2(&actions, child_end, ipc::kHelperFd);
      if (error == 0) {
        error = posix_spawn_file_actions_addopen(&actions, STDIN_FILENO, "/dev/null", O_RDONLY, 0);
      }
      if (error == 0) error = posix_spawnattr_setsigmask(&attributes, &none);
      if (error == 0) error = posix_spawnattr_setsigdefault(&attributes, &all);
      if (error == 0) {
        error =
            posix_spawnattr_setflags(&attributes, POSIX_SPAWN_SETSIGMASK | POSIX_SPAWN_SETSIGDEF);
      }
      if (error == 0) {
        error = posix_spawn(&pid, helper_path_.c_str(), &actions, &attributes, argv, environ);
      }
      posix_spawnattr_destroy(&attributes);
    }
    posix_spawn_file_actions_destroy(&actions);
  }
  close(child_end);
  if (error != 0) {
    close(own_end);
    start_failed("posix_spawn", error);
    return;
  }
  helper_ = std::make_unique<Helper>();
  helper_->pid = pid;
  helper_->fd = own_end;
  RDC_LOG(RDC_DEBUG, "Started the profiler helper " << pid);
}

void RdcRocpHelperClient::stop_locked() {
  if (helper_ == nullptr) {
    return;
  }
  RDC_LOG(RDC_DEBUG, "Stopping the profiler helper " << helper_->pid);
  shutdown(helper_->fd, SHUT_RDWR);
  stopped_.push_back(std::move(helper_));
  ++generation_;
}

void RdcRocpHelperClient::fail(uint64_t generation, rdc_status_t status, const std::string& why) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (generation != generation_ || helper_ == nullptr) {
    return;  // stopped by the last unwatch while the read was waiting on it
  }
  failure_ = status;
  delay_next_start_locked();
  RDC_LOG(RDC_ERROR, "The profiler helper "
                         << helper_->pid << " " << why << "; profiling reads fail with "
                         << rdc_status_string(status) << " for "
                         << std::chrono::duration<double>(backoff_).count() << " s");
  stop_locked();
}

void RdcRocpHelperClient::finish_stopped(bool wait) {
  std::vector<std::unique_ptr<Helper>> stopped;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    stopped.swap(stopped_);
  }
  for (auto& helper : stopped) {
    if (helper->fd >= 0) {
      close(helper->fd);
      helper->fd = -1;
    }
    if (!wait) {
      {
        std::lock_guard<std::mutex> lock(mutex_);
        ++reaping_;
      }
      try {
        std::thread([this, pid = helper->pid] {
          reap(pid, timeouts_.exit);
          std::lock_guard<std::mutex> lock(mutex_);
          --reaping_;
          reaped_.notify_all();
        }).detach();
        continue;
      } catch (...) {
        std::lock_guard<std::mutex> lock(mutex_);
        --reaping_;
        reaped_.notify_all();
      }
      // No thread could start: reaped here.
    }
    reap(helper->pid, timeouts_.exit);
  }
}

void RdcRocpHelperClient::finish_stopped_unless_reading() {
  for (;;) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (stopped_.empty()) {
        return;
      }
    }
    // A read that holds read_mutex_ calls this when it has let it go, and then sees the helpers
    // stopped meanwhile.
    std::unique_lock<std::mutex> reading(read_mutex_, std::try_to_lock);
    if (!reading.owns_lock()) {
      return;
    }
    finish_stopped(false);
  }
}

rdc_status_t RdcRocpHelperClient::await_hello(int fd, uint64_t generation) {
  std::vector<uint8_t> packet;
  const ipc::ReceiveStatus received =
      ipc::receive_packet(fd, static_cast<int>(timeouts_.start.count()), &packet);
  if (received != ipc::ReceiveStatus::kPacket) {
    fail(generation, RDC_ST_FAIL_LOAD_MODULE,
         received == ipc::ReceiveStatus::kTimeout ? "did not start in time"
                                                  : "ended before it started");
    return RDC_ST_FAIL_LOAD_MODULE;
  }
  // A bad start message, a profiler that cannot start, or one without any GPU of the module's.
  // The next helper, after the delay, can start well when the GPUs or their driver were not
  // ready; a helper of another RDC build, after an update, fails each time until rdcd restarts.
  ipc::Hello hello;
  if (!ipc::decode(packet, &hello)) {
    fail(generation, RDC_ST_FAIL_LOAD_MODULE, "sent a bad start message");
    return RDC_ST_FAIL_LOAD_MODULE;
  }
  if (hello.status != RDC_ST_OK) {
    fail(generation, hello.status, "could not start the profiler");
    return hello.status;
  }
  const std::map<uint32_t, uint32_t> agent_of_gpu = map_gpus_to_agents(hello.gpu_ids);
  if (agent_of_gpu.empty()) {
    fail(generation, RDC_ST_FAIL_LOAD_MODULE, "has no profiler agent for any GPU");
    return RDC_ST_FAIL_LOAD_MODULE;
  }
  std::lock_guard<std::mutex> lock(mutex_);
  if (generation != generation_ || helper_ == nullptr) {
    return RDC_ST_UNKNOWN_ERROR;  // stopped meanwhile
  }
  helper_->started = true;
  agent_of_gpu_ = agent_of_gpu;
  return RDC_ST_OK;
}

bool RdcRocpHelperClient::read(uint32_t gpu_index, const std::vector<rdc_field_t>& fields,
                               std::vector<rdc_field_value_data>* values,
                               std::vector<rdc_field_type_t>* types,
                               std::vector<rdc_status_t>* statuses) {
  if (getpid() != owner_) {
    return false;
  }
  values->assign(fields.size(), rdc_field_value_data{});
  types->assign(fields.size(), DOUBLE);
  statuses->assign(fields.size(), RDC_ST_UNKNOWN_ERROR);
  bool answered = false;
  {
    std::lock_guard<std::mutex> reading(read_mutex_);
    answered = read_locked(gpu_index, fields, values, types, statuses);
  }
  // The helpers stopped meanwhile, by this read or by the last unwatch.
  finish_stopped_unless_reading();
  return answered;
}

bool RdcRocpHelperClient::read_locked(uint32_t gpu_index, const std::vector<rdc_field_t>& fields,
                                      std::vector<rdc_field_value_data>* values,
                                      std::vector<rdc_field_type_t>* types,
                                      std::vector<rdc_status_t>* statuses) {
  int fd = -1;
  uint64_t generation = 0;
  bool started = false;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (watchers_ == 0) {
      return false;
    }
    if (helper_ == nullptr) {
      if (failure_ != RDC_ST_OK && Clock::now() < retry_at_) {
        statuses->assign(fields.size(), failure_);
        return true;
      }
      spawn_locked();
      if (helper_ == nullptr) {
        statuses->assign(fields.size(), failure_);
        return true;
      }
    }
    fd = helper_->fd;
    generation = generation_;
    started = helper_->started;
  }

  const auto failed = [&](rdc_status_t status) {
    statuses->assign(fields.size(), status);
    return true;
  };

  if (!started) {
    const rdc_status_t status = await_hello(fd, generation);
    if (status != RDC_ST_OK) {
      return failed(status);
    }
  }
  uint32_t agent = 0;
  bool mapped = false;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto found = agent_of_gpu_.find(gpu_index);
    if (found != agent_of_gpu_.end()) {
      agent = found->second;
      mapped = true;
    }
  }
  if (!mapped) {
    RDC_LOG(RDC_ERROR, "gpu_index=" << gpu_index << " has no profiler agent");
    return failed(RDC_ST_BAD_PARAMETER);
  }
  if (fields.size() > ipc::kMaxFields) {
    return failed(RDC_ST_MAX_LIMIT);
  }

  ipc::Sample request;
  request.agent_index = agent;
  request.fields.assign(fields.begin(), fields.end());
  std::vector<uint8_t> packet;
  ipc::SampleReply reply;
  if (!ipc::send_packet(fd, ipc::encode(request))) {
    fail(generation, RDC_ST_UNKNOWN_ERROR, "cannot take a read");
    return failed(RDC_ST_UNKNOWN_ERROR);
  }
  const ipc::ReceiveStatus received =
      ipc::receive_packet(fd, static_cast<int>(timeouts_.reply.count()), &packet);
  if (received != ipc::ReceiveStatus::kPacket) {
    fail(generation, RDC_ST_UNKNOWN_ERROR,
         received == ipc::ReceiveStatus::kTimeout ? "did not answer a read in time"
                                                  : "ended during a read");
    return failed(RDC_ST_UNKNOWN_ERROR);
  }
  bool matches = ipc::decode(packet, &reply) && reply.results.size() == fields.size();
  for (size_t i = 0; matches && i < fields.size(); ++i) {
    matches = reply.results[i].field_id == static_cast<uint32_t>(fields[i]);
  }
  if (!matches) {
    fail(generation, RDC_ST_UNKNOWN_ERROR, "answered a read with a bad message");
    return failed(RDC_ST_UNKNOWN_ERROR);
  }
  for (size_t i = 0; i < fields.size(); ++i) {
    const ipc::FieldResult& result = reply.results[i];
    (*statuses)[i] = static_cast<rdc_status_t>(result.status);
    (*types)[i] = static_cast<rdc_field_type_t>(result.type);
    if (result.type == INTEGER) {
      (*values)[i].l_int = result.value.l_int;
    } else {
      (*values)[i].dbl = result.value.dbl;
    }
  }
  std::lock_guard<std::mutex> lock(mutex_);
  if (generation == generation_) {
    failure_ = RDC_ST_OK;
    backoff_ = std::chrono::milliseconds(0);
  }
  return true;
}

pid_t RdcRocpHelperClient::helper_pid() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return helper_ != nullptr ? helper_->pid : -1;
}

}  // namespace rdc
}  // namespace amd
