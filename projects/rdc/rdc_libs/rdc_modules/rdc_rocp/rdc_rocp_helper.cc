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

// rdc_rocp_helper: the process in which RDC's profiler module (librdc_rocp.so) runs the profiler.
// A process that has opened the GPUs' compute driver keeps them, and with them the GPU partition
// mode, until it exits; so rdcd, or a process that embeds RDC, does not profile itself: the
// module starts this program while profiling fields are watched and stops it when none is.
// The module passes one end of a socket pair as file descriptor 3 (RdcRocpProtocol.h), and the
// GPUs' compute driver as the argument; the program serves the module's reads on the socket until
// the module shuts it down, then exits.

#include <dirent.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <linux/capability.h>
#include <poll.h>
#include <rocprofiler-sdk/registration.h>
#include <rocprofiler-sdk/rocprofiler.h>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

#include "rdc/rdc.h"
#include "rdc_lib/RdcLogger.h"
#include "rdc_modules/rdc_rocp/RdcRocpBase.h"
#include "rdc_modules/rdc_rocp/RdcRocpProtocol.h"

// close_range(), from Linux 5.9, is 436 on x86-64, aarch64 and ppc64le: a build there against older
// kernel headers still calls it, and a kernel without it answers ENOSYS. Elsewhere, without the
// headers' number, the helper lists /proc/self/fd.
#if !defined(SYS_close_range) && \
    (defined(__x86_64__) || defined(__aarch64__) || defined(__powerpc64__))
#define SYS_close_range 436
#endif

// RdcRocpCounterSampler.cc: the profiler's registration with rocprofiler-sdk.
extern "C" rocprofiler_tool_configure_result_t* rocprofiler_configure(uint32_t version,
                                                                      const char* runtime_version,
                                                                      uint32_t priority,
                                                                      rocprofiler_client_id_t* id);

namespace {

namespace ipc = amd::rdc::rocp_ipc;

// Opens /dev/null on any of the standard descriptors that the parent left closed, so that a
// file the profiler opens never becomes the program's standard output or error.
void open_standard_fds() {
  for (int fd = 0; fd <= 2; ++fd) {
    if (fcntl(fd, F_GETFD) == -1 && errno == EBADF) {
      const int null_fd = open("/dev/null", O_RDWR);
      if (null_fd >= 0 && null_fd != fd) {
        dup2(null_fd, fd);
        close(null_fd);
      }
    }
  }
}

// Closes the descriptors above the socket that the parent did not mark close-on-exec (an
// embedding process's files and sockets, for example): the program must hold none of them.
// False when it cannot: no close_range() (Linux before 5.9) and no whole listing of
// /proc/self/fd.
bool close_inherited_fds() {
#ifdef SYS_close_range
  if (syscall(SYS_close_range, ipc::kHelperFd + 1, ~0U, 0) == 0) {
    return true;
  }
#endif
  DIR* dir = opendir("/proc/self/fd");
  if (dir == nullptr) {
    return false;
  }
  std::vector<int> open_fds;
  const int dir_fd = dirfd(dir);
  errno = 0;
  while (const dirent* entry = readdir(dir)) {
    char* end = nullptr;
    const long fd = strtol(entry->d_name, &end, 10);
    if (end != entry->d_name && *end == '\0' && fd > ipc::kHelperFd && fd != dir_fd) {
      open_fds.push_back(static_cast<int>(fd));
    }
    errno = 0;
  }
  // readdir() sets errno when it fails, and leaves it as it was at the end of the listing.
  const bool listed = errno == 0;
  closedir(dir);
  if (!listed) {
    return false;
  }
  for (const int fd : open_fds) {
    close(fd);
  }
  return true;
}

// A profiler call that never returns must not keep the GPUs once the module is gone, as when the
// program that started this one is killed: a thread of its own ends this program when the
// module's end of the socket closes, or is shut down, which is how the module stops it. False
// when that thread cannot start; when it cannot watch the socket, it ends the program.
bool end_with_the_module() {
  try {
    std::thread([] {
      pollfd module = {ipc::kHelperFd, POLLRDHUP, 0};
      int ready = 0;
      while ((ready = poll(&module, 1, -1)) < 0 && errno == EINTR) {
      }
      if (ready <= 0) {
        RDC_LOG(RDC_ERROR, "The profiler helper cannot watch its socket: " << strerror(errno));
      }
      _exit(ready > 0 ? 0 : 1);
    }).detach();
    return true;
  } catch (const std::exception& e) {
    RDC_LOG(RDC_ERROR, "The profiler helper cannot watch its socket: " << e.what());
    return false;
  }
}

// The profiler's environment, set in this process only, before hsa_init(). False when
// rocprofiler-sdk's metrics definitions cannot be found.
bool prepare_environment() {
  // HSA_TOOLS_LIB, which rocprofiler-v1 needed (librocprofiler64.so.1), makes HSA load that
  // library next to rocprofiler-sdk, which breaks the SDK.
  unsetenv("HSA_TOOLS_LIB");
  // On-demand queues: the profiler makes a queue only while it counts, so that no persistent queue
  // oversubscribes the run list.
  setenv("ROCPROFILER_ONDEMAND_QUEUE", "1", 0);

  if (getenv("ROCPROFILER_METRICS_PATH") != nullptr) {
    RDC_LOG(RDC_DEBUG, "Using ROCPROFILER_METRICS_PATH from environment variable");
    return true;
  }
  std::vector<std::filesystem::path> candidates;
  // Next to rocprofiler-sdk: <prefix>/lib/librocprofiler-sdk.so -> <prefix>/share/rocprofiler-sdk.
  // canonical() resolves links, so that a library found through a link in another directory
  // gives its own prefix.
  Dl_info info = {};
  void* symbol = dlsym(RTLD_DEFAULT, "rocprofiler_is_initialized");
  if (symbol != nullptr && dladdr(symbol, &info) != 0 && info.dli_fname != nullptr) {
    std::error_code ec;
    const auto lib = std::filesystem::canonical(info.dli_fname, ec);
    if (!ec) {
      candidates.push_back(lib.parent_path().parent_path() / "share/rocprofiler-sdk");
    }
  }
  // Next to this program: <prefix>/libexec/rdc/rdc_rocp_helper -> <prefix>/share/rocprofiler-sdk.
  std::error_code ec;
  const auto self = std::filesystem::canonical("/proc/self/exe", ec);
  if (!ec) {
    candidates.push_back(self.parent_path().parent_path().parent_path() / "share/rocprofiler-sdk");
  }
  for (const auto& path : candidates) {
    if (std::filesystem::exists(path, ec)) {
      RDC_LOG(RDC_DEBUG, "rocprofiler metrics are available at " << path);
      setenv("ROCPROFILER_METRICS_PATH", path.c_str(), 0);
      return true;
    }
  }
  RDC_LOG(RDC_ERROR,
          "rocprofiler metrics are not available. Could not locate rocprofiler-sdk share "
          "directory. Make sure rocprofiler-sdk is properly installed or set "
          "ROCPROFILER_METRICS_PATH manually.");
  return false;
}

// A root rdcd keeps CAP_DAC_OVERRIDE out of its effective set until it changes a setting
// (rdc_server_main.cc), but a program that it starts gets all of root's capabilities back at its
// exec. The profiler needs none of that: dropped before the profiler starts any other thread.
// Through the system calls, so that the helper needs no capability library on its library path.
bool drop_dac_override() {
  __user_cap_header_struct header = {_LINUX_CAPABILITY_VERSION_3, 0};
  __user_cap_data_struct data[_LINUX_CAPABILITY_U32S_3] = {};
  if (syscall(SYS_capget, &header, data) != 0) {
    return false;
  }
  __user_cap_data_struct& word = data[CAP_TO_INDEX(CAP_DAC_OVERRIDE)];
  const uint32_t dac_override = CAP_TO_MASK(CAP_DAC_OVERRIDE);
  if (((word.effective | word.permitted | word.inheritable) & dac_override) == 0) {
    return true;  // nothing to drop, as under an rdcd that is not root: no capset() to be refused
  }
  word.effective &= ~dac_override;
  word.permitted &= ~dac_override;
  word.inheritable &= ~dac_override;
  return syscall(SYS_capset, &header, data) == 0;
}

// Starts the profiler and says how that went, with the KFD id of each of its GPU agents.
ipc::Hello start(amd::rdc::RdcRocpBase& profiler, const char* device) {
  ipc::Hello hello;
  if (!drop_dac_override()) {
    RDC_LOG(RDC_ERROR, "The profiler helper cannot drop CAP_DAC_OVERRIDE: " << strerror(errno));
    hello.status = RDC_ST_FAIL_LOAD_MODULE;
    return hello;
  }
  // After the drop, so that this thread does not keep the capability either.
  if (!end_with_the_module()) {
    hello.status = RDC_ST_FAIL_LOAD_MODULE;
    return hello;
  }
  // rocprofiler-sdk ends the process when it cannot open the compute driver: its permissions, a
  // device cgroup or a security module can refuse it.
  const int driver = open(device, O_RDWR | O_CLOEXEC | O_NOCTTY);
  if (driver < 0) {
    RDC_LOG(RDC_ERROR, "The profiler helper cannot open " << device << ": " << strerror(errno));
    hello.status = RDC_ST_FAIL_LOAD_MODULE;
    return hello;
  }
  close(driver);
  if (!prepare_environment()) {
    hello.status = RDC_ST_FAIL_LOAD_MODULE;
    return hello;
  }
  const rocprofiler_status_t configured = rocprofiler_force_configure(&rocprofiler_configure);
  if (configured != ROCPROFILER_STATUS_SUCCESS) {
    RDC_LOG(RDC_ERROR, "The profiler cannot register with rocprofiler-sdk: "
                           << rocprofiler_get_status_string(configured));
    hello.status = RDC_ST_FAIL_LOAD_MODULE;
    return hello;
  }
  hello.status = profiler.init_rocp_if_not();
  if (hello.status != RDC_ST_OK) {
    return hello;
  }
  const auto& agents = profiler.get_agents();
  if (agents.size() > ipc::kMaxAgents) {
    RDC_LOG(RDC_ERROR,
            "The profiler has " << agents.size() << " GPU agents, more than " << ipc::kMaxAgents);
    hello.status = RDC_ST_MAX_LIMIT;
    return hello;
  }
  for (const auto& agent : agents) {
    hello.gpu_ids.push_back(agent.gpu_id);
  }
  return hello;
}

ipc::SampleReply sample(amd::rdc::RdcRocpBase& profiler, const ipc::Sample& request) {
  std::vector<rdc_field_t> fields;
  fields.reserve(request.fields.size());
  for (const uint32_t field : request.fields) {
    fields.push_back(static_cast<rdc_field_t>(field));
  }
  std::vector<rdc_field_value_data> values;
  std::vector<rdc_field_type_t> types;
  std::vector<rdc_status_t> statuses;
  // Each field gets a status: the read as a whole fails only with a status for every field.
  const rdc_status_t status =
      profiler.rocp_lookup_bulk(request.agent_index, fields, values, types, statuses);
  ipc::SampleReply reply;
  reply.results.resize(fields.size());
  for (size_t i = 0; i < fields.size(); ++i) {
    ipc::FieldResult& result = reply.results[i];
    result.field_id = fields[i];
    result.status = i < statuses.size() ? statuses[i] : status;
    result.type = i < types.size() ? types[i] : DOUBLE;
    if (result.type == INTEGER) {
      result.value.l_int = i < values.size() ? values[i].l_int : 0;
    } else {
      // The profiler gives doubles; any other type would not fit in a result.
      result.type = DOUBLE;
      result.value.dbl = i < values.size() ? values[i].dbl : 0.0;
    }
  }
  return reply;
}

}  // namespace

int main(int argc, char** argv) {
  int type = 0;
  socklen_t length = sizeof(type);
  if (getsockopt(ipc::kHelperFd, SOL_SOCKET, SO_TYPE, &type, &length) != 0 ||
      type != SOCK_SEQPACKET) {
    fprintf(stderr, "rdc_rocp_helper: RDC's profiler module starts this program.\n");
    return 2;
  }
  open_standard_fds();
  const bool closed = close_inherited_fds();
  // A module that went away fails the send of a reply, which must not kill the program first.
  signal(SIGPIPE, SIG_IGN);
  // Holds no directory of the parent's.
  if (chdir("/") != 0) {
    RDC_LOG(RDC_DEBUG, "chdir(\"/\") failed: " << strerror(errno));
  }

  amd::rdc::RdcRocpBase profiler;
  ipc::Hello hello;
  if (closed) {
    hello = start(profiler, argc > 1 ? argv[1] : "/dev/kfd");
  } else {
    RDC_LOG(RDC_ERROR, "The profiler helper cannot close the descriptors it inherited: no "
                           << "close_range() and no whole listing of /proc/self/fd");
    hello.status = RDC_ST_FAIL_LOAD_MODULE;
  }
  if (!ipc::send_packet(ipc::kHelperFd, ipc::encode(hello))) {
    // EPIPE: the module stopped the helper before it started, as when the last watch ends first.
    RDC_LOG(errno == EPIPE ? RDC_DEBUG : RDC_ERROR,
            "The profiler helper cannot answer RDC: " << strerror(errno));
  } else if (hello.status == RDC_ST_OK) {
    std::vector<uint8_t> packet;
    while (ipc::receive_packet(ipc::kHelperFd, -1, &packet) == ipc::ReceiveStatus::kPacket) {
      ipc::Sample request;
      if (!ipc::decode(packet, &request)) {
        RDC_LOG(RDC_ERROR, "The profiler helper got a request it does not know");
        break;
      }
      if (!ipc::send_packet(ipc::kHelperFd, ipc::encode(sample(profiler, request)))) {
        break;
      }
    }
  }
  // The process's end gives back the GPUs. _exit() skips the teardown of the profiler and of ROCr,
  // which the end of the process makes unnecessary.
  fflush(nullptr);
  _exit(0);
}
