// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/rj_vm.h"

#include "rocjitsu/code/amdgpu_elf.h"
#include "rocjitsu/code/kernel_descriptor_abi.h"
#include "rocjitsu/code/rj_code.h"
#include "scoped_temp.h"
#include "syscall_error_filter.h"

#include "rocjitsu/base/rj_compiler.h"
RJ_DIAGNOSTIC_PUSH
RJ_DIAGNOSTIC_IGNORE_PEDANTIC
#include "hsa/amd_hsa_queue.h"
#include "hsa/amd_hsa_signal.h"
#include "uapi/linux/kfd_ioctl.h"
RJ_DIAGNOSTIC_POP

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <barrier>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <csignal>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <poll.h>
#include <string>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

const char *vm_api_library_path() {
  const char *override_path = std::getenv("RJ_VM_API_LIBRARY_OVERRIDE");
  return override_path && override_path[0] ? override_path : RJ_VM_API_LIBRARY;
}

const char *memory_helper_path() {
  const char *override_path = std::getenv("RJ_VM_API_MEMORY_HELPER_OVERRIDE");
  return override_path && override_path[0] ? override_path : RJ_VM_API_MEMORY_HELPER;
}

struct ExitVmState {
  void *library = nullptr;
  rj_vm_t *vm = nullptr;
  decltype(&rj_vm_destroy_checked) destroy = nullptr;
};

ExitVmState exit_vm_state;

void destroy_vm_from_exit_handler() {
  if (!exit_vm_state.destroy || !exit_vm_state.vm || !exit_vm_state.library) {
    _exit(10);
  }
  if (exit_vm_state.destroy(exit_vm_state.vm) != ROCJITSU_STATUS_SUCCESS) {
    _exit(11);
  }
  if (dlclose(exit_vm_state.library) != 0) {
    _exit(12);
  }
  _exit(0);
}

template <typename Function> Function load_function(void *library, const char *name) {
  auto function = reinterpret_cast<Function>(dlsym(library, name));
  EXPECT_NE(function, nullptr) << name << ": " << dlerror();
  return function;
}

void expect_same_action(const struct sigaction &actual, const struct sigaction &expected) {
  EXPECT_EQ(actual.sa_sigaction, expected.sa_sigaction);
  EXPECT_EQ(actual.sa_flags, expected.sa_flags);
  for (int signal_number = 1; signal_number < NSIG; ++signal_number) {
    EXPECT_EQ(sigismember(&actual.sa_mask, signal_number),
              sigismember(&expected.sa_mask, signal_number));
  }
}

size_t keeper_lease_count() {
  std::ifstream mappings("/proc/self/maps");
  EXPECT_TRUE(mappings.is_open());
  size_t count = 0;
  for (std::string line; std::getline(mappings, line);) {
    // Keeper leases are inaccessible shared mappings. ENOSYS replaces the
    // named memfd with an unnamed /dev/shm inode; GPU backing remains accessible.
    if (line.find(" ---s ") != std::string::npos &&
        (line.find("/memfd:rocjitsu-owner (deleted)") != std::string::npos ||
         (line.find("/dev/shm/#") != std::string::npos && line.ends_with(" (deleted)")))) {
      ++count;
    }
  }
  EXPECT_TRUE(mappings.eof());
  return count;
}

constexpr const char *kConfig = R"({
  "config_version": 1,
  "num_threads":1,"cpu_dispatch_threads":1,
  "vm":{"arch":"cdna5","gpu":{"device":{
    "gpu_id":1250,"gfx_target_version":120500,"unique_id":1250,
    "num_sdma_engines":0,"local_mem_size":1048576,"simd_count":16,
    "num_shader_engines":1,"num_shader_arrays_per_engine":1,"num_cu_per_sh":4}}},
  "topology":{"root":{"name":"soc","type":"soc","children":[
    {"name":"vram","type":"gpu_memory"},
    {"name":"xcd0","type":"xcd","children":[
      {"name":"l2","type":"l2_cache"},
      {"name":"cp","type":"command_processor"},
      {"name":"se0","type":"shader_engine","children":[
        {"name":"cu[0:4]","type":"compute_unit"}]}]}]}}
})";

enum class Lifecycle {
  CreateDestroy,
  Paths,
  CreateQueue,
  StepBarrier,
  RunBarrier,
  StepKernel,
  RunKernel
};

enum class Teardown { Commands, DeviceClose, Destroy };

struct LifecycleEnvironment {
  // Path spelling passed to dlopen for each lifecycle.
  std::filesystem::path library_path;
  // Working directory in which the library path is resolved.
  std::filesystem::path load_working_directory;
  // Working directory selected after dlopen and before first API use.
  std::filesystem::path working_directory_after_load;
  // Expected executable serving this process's memory-keeper lease.
  std::filesystem::path expected_memory_keeper;
};

class ScopedWorkingDirectory {
public:
  testing::AssertionResult initialize() {
    std::error_code error;
    original_ = std::filesystem::current_path(error);
    if (error) {
      return testing::AssertionFailure()
             << "Failed to read the working directory: " << error.message();
    }
    return testing::AssertionSuccess();
  }

  testing::AssertionResult change(const std::filesystem::path &directory) {
    std::error_code error;
    std::filesystem::current_path(directory, error);
    if (error) {
      return testing::AssertionFailure() << "Failed to change the working directory to "
                                         << directory << ": " << error.message();
    }
    return testing::AssertionSuccess();
  }

  ~ScopedWorkingDirectory() {
    if (!original_.empty()) {
      std::error_code error;
      std::filesystem::current_path(original_, error);
      EXPECT_FALSE(error) << "Failed to restore the working directory to " << original_ << ": "
                          << error.message();
    }
  }

private:
  // Absolute directory restored when this scope ends.
  std::filesystem::path original_;
};

using KeeperProcesses = std::map<pid_t, std::filesystem::path>;

KeeperProcesses memory_keeper_processes() {
  KeeperProcesses keepers;
  const std::string owner = std::to_string(getpid());
  std::error_code iteration_error;
  for (const auto &entry : std::filesystem::directory_iterator(
           "/proc", std::filesystem::directory_options::skip_permission_denied, iteration_error)) {
    const std::string process_name = entry.path().filename().string();
    pid_t process_id = 0;
    const auto [end, parse_error] =
        std::from_chars(process_name.data(), process_name.data() + process_name.size(), process_id);
    if (parse_error != std::errc{} || end != process_name.data() + process_name.size()) {
      continue;
    }
    std::ifstream command_line(entry.path() / "cmdline", std::ios::binary);
    std::string argument;
    std::string candidate_owner;
    if (!std::getline(command_line, argument, '\0') ||
        !std::getline(command_line, candidate_owner, '\0') || candidate_owner != owner) {
      continue;
    }
    std::error_code error;
    const std::filesystem::path executable =
        std::filesystem::read_symlink(entry.path() / "exe", error);
    if (!error && executable.filename() == "rocjitsu-memory") {
      keepers.emplace(process_id, executable);
    }
  }
  EXPECT_FALSE(iteration_error) << iteration_error.message();
  return keepers;
}

void expect_new_memory_keeper_executable(const std::filesystem::path &expected,
                                         const KeeperProcesses &previous) {
  const KeeperProcesses current = memory_keeper_processes();
  std::vector<std::filesystem::path> started;
  for (const auto &[process_id, executable] : current) {
    if (!previous.contains(process_id)) {
      started.push_back(executable);
    }
  }
  ASSERT_EQ(started.size(), 1u);
  std::error_code error;
  EXPECT_TRUE(std::filesystem::equivalent(started.front(), expected, error))
      << "expected " << expected << ", got " << started.front() << ": " << error.message();
}

void exercise_origin_lifecycle(const std::filesystem::path &library_path,
                               const std::filesystem::path &expected_memory_keeper,
                               const std::function<void()> &after_load) {
  const KeeperProcesses previous_keepers = memory_keeper_processes();
  std::unique_ptr<void, int (*)(void *)> library(
      dlopen(library_path.c_str(), RTLD_NOW | RTLD_LOCAL), dlclose);
  ASSERT_NE(library, nullptr) << dlerror();
  after_load();

  const auto create =
      load_function<decltype(&rj_vm_create_from_string)>(library.get(), "rj_vm_create_from_string");
  const auto load_plugins =
      load_function<decltype(&rj_vm_load_plugins)>(library.get(), "rj_vm_load_plugins");
  const auto open_device =
      load_function<decltype(&rj_vm_device_open)>(library.get(), "rj_vm_device_open");
  const auto close_device =
      load_function<decltype(&rj_vm_device_close)>(library.get(), "rj_vm_device_close");
  const auto destroy =
      load_function<decltype(&rj_vm_destroy_checked)>(library.get(), "rj_vm_destroy_checked");
  ASSERT_FALSE(::testing::Test::HasFailure());

  rj_vm_t *raw = nullptr;
  ASSERT_EQ(create(kConfig, RJ_VM_MODE_LOCAL, &raw), ROCJITSU_STATUS_SUCCESS);
  std::unique_ptr<rj_vm_t, decltype(destroy)> vm(raw, destroy);
  constexpr const char *kPluginConfig =
      R"({"require_all_plugins":true,"plugins":{"instruction-mix":{}}})";
  ASSERT_EQ(load_plugins(vm.get(), kPluginConfig, nullptr), ROCJITSU_STATUS_SUCCESS);
  uint32_t process_id = 0;
  ASSERT_EQ(open_device(vm.get(), 0, &process_id), ROCJITSU_STATUS_SUCCESS);
  ASSERT_NO_FATAL_FAILURE(
      expect_new_memory_keeper_executable(expected_memory_keeper, previous_keepers));
  ASSERT_EQ(close_device(vm.get(), process_id), ROCJITSU_STATUS_SUCCESS);
  ASSERT_EQ(destroy(vm.get()), ROCJITSU_STATUS_SUCCESS);
  (void)vm.release();
  ASSERT_EQ(dlclose(library.release()), 0);
}

void exercise_lifecycle(Lifecycle lifecycle, Teardown teardown = Teardown::Commands,
                        LifecycleEnvironment environment = {}) {
  const bool create_queue = lifecycle != Lifecycle::CreateDestroy && lifecycle != Lifecycle::Paths;
  const bool dispatch_kernel =
      lifecycle == Lifecycle::StepKernel || lifecycle == Lifecycle::RunKernel;
  ScopedWorkingDirectory working_directory;
  if (!environment.load_working_directory.empty() ||
      !environment.working_directory_after_load.empty()) {
    ASSERT_TRUE(working_directory.initialize());
  }
  const size_t initial_leases = keeper_lease_count();
  constexpr std::array signals{SIGSEGV, SIGBUS, SIGINT, SIGTERM};
  std::array<struct sigaction, signals.size()> actions{};
  for (size_t index = 0; index < signals.size(); ++index) {
    ASSERT_EQ(sigaction(signals[index], nullptr, &actions[index]), 0);
  }
  ASSERT_EQ(dlsym(RTLD_DEFAULT, "rj_vm_create_from_string"), nullptr);
  for (unsigned cycle = 0; cycle < 2; ++cycle) {
    SCOPED_TRACE(cycle);
    const KeeperProcesses previous_keepers =
        environment.expected_memory_keeper.empty() ? KeeperProcesses{} : memory_keeper_processes();
    if (!environment.load_working_directory.empty()) {
      ASSERT_TRUE(working_directory.change(environment.load_working_directory));
    }
    const auto check_actions = [&] {
      for (size_t index = 0; index < signals.size(); ++index) {
        struct sigaction action {};
        ASSERT_EQ(sigaction(signals[index], nullptr, &action), 0);
        expect_same_action(action, actions[index]);
      }
    };
    const std::string library_path = environment.library_path.empty()
                                         ? vm_api_library_path()
                                         : environment.library_path.string();
    std::unique_ptr<void, int (*)(void *)> library(
        dlopen(library_path.c_str(), RTLD_NOW | RTLD_LOCAL), dlclose);
    ASSERT_NE(library, nullptr) << dlerror();
    if (!environment.working_directory_after_load.empty()) {
      ASSERT_TRUE(working_directory.change(environment.working_directory_after_load));
    }
    ASSERT_EQ(dlsym(RTLD_DEFAULT, "rj_vm_create_from_string"), nullptr);
    ASSERT_NO_FATAL_FAILURE(check_actions());
    const auto create = load_function<decltype(&rj_vm_create_from_string)>(
        library.get(), "rj_vm_create_from_string");
    const auto destroy =
        load_function<decltype(&rj_vm_destroy_checked)>(library.get(), "rj_vm_destroy_checked");
    const auto run = load_function<decltype(&rj_vm_run)>(library.get(), "rj_vm_run");
    const auto step = load_function<decltype(&rj_vm_step)>(library.get(), "rj_vm_step");
    const auto topology_path =
        load_function<decltype(&rj_vm_topology_path)>(library.get(), "rj_vm_topology_path");
    const auto drm_path = load_function<decltype(&rj_vm_drm_path)>(library.get(), "rj_vm_drm_path");
    const auto request_exit =
        load_function<decltype(&rj_vm_request_exit)>(library.get(), "rj_vm_request_exit");
    const auto open_device =
        load_function<decltype(&rj_vm_device_open)>(library.get(), "rj_vm_device_open");
    const auto close_device =
        load_function<decltype(&rj_vm_device_close)>(library.get(), "rj_vm_device_close");
    const auto execute =
        load_function<decltype(&rj_vm_execute_as)>(library.get(), "rj_vm_execute_as");
    const auto map_device =
        load_function<decltype(&rj_vm_device_map_as)>(library.get(), "rj_vm_device_map_as");
    const auto unmap_device =
        load_function<decltype(&rj_vm_device_unmap_as)>(library.get(), "rj_vm_device_unmap_as");
    ASSERT_FALSE(::testing::Test::HasFailure());

    struct alignas(64) Kernel {
      // The code-object ABI record consumed by the dispatch packet.
      rocjitsu::amdhsa::kernel_descriptor_t descriptor{};
      // CDNA5 store to a separately mapped VRAM allocation, followed by completion.
      std::array<uint32_t, 10> instructions{
          0xBE8400FFu, 0x200000u,                // s_mov_b32 s4, output GPU VA
          0xBE850080u,                           // s_mov_b32 s5, 0
          0x7E000280u,                           // v_mov_b32_e32 v0, 0
          0x7E020281u,                           // v_mov_b32_e32 v1, 1
          0xEE068004u, 0x00800000u, 0x00000000u, // global_store_b32 v0, v1, s[4:5]
          0xBFC10000u,                           // s_wait_storecnt 0
          0xBFB00000u,                           // s_endpgm
      };
    };
    struct alignas(4096) Storage {
      // KFD queue descriptor, including producer and consumer cursors.
      amd_queue_v2_t descriptor{};
      // Producer-owned AQL ring exposed through the same USERPTR allocation.
      alignas(64) std::array<hsa_barrier_and_packet_t, 64> ring{};
      // Host-visible completion reached through the GPU's registered mapping.
      amd_signal_t completion{};
      // Descriptor and instruction storage for the kernel lifecycle cases.
      Kernel kernel;
    } storage;
    auto &descriptor = storage.descriptor;
    auto &ring = storage.ring;
    auto &completion = storage.completion;
    auto &kernel = storage.kernel;
    for (auto &packet : ring) {
      packet.header = HSA_PACKET_TYPE_INVALID << HSA_PACKET_HEADER_TYPE;
    }
    descriptor.hsa_queue.base_address = ring.data();
    descriptor.hsa_queue.size = ring.size();
    descriptor.hsa_queue.type = HSA_QUEUE_TYPE_MULTI;
    descriptor.hsa_queue.features = HSA_QUEUE_FEATURE_KERNEL_DISPATCH;
    rj_vm_t *raw = nullptr;
    ASSERT_EQ(create(kConfig, RJ_VM_MODE_LOCAL, &raw), ROCJITSU_STATUS_SUCCESS);
    std::unique_ptr<rj_vm_t, decltype(destroy)> vm(raw, destroy);
    if (lifecycle == Lifecycle::Paths) {
      const char *path = nullptr;
      ASSERT_EQ(topology_path(vm.get(), &path), ROCJITSU_STATUS_SUCCESS);
      ASSERT_NE(path, nullptr);
      EXPECT_NE(*path, '\0');
      ASSERT_EQ(drm_path(vm.get(), &path), ROCJITSU_STATUS_SUCCESS);
      ASSERT_NE(path, nullptr);
      EXPECT_NE(*path, '\0');
    }
    uint32_t process_id = 0;
    ASSERT_EQ(open_device(vm.get(), 0, &process_id), ROCJITSU_STATUS_SUCCESS);
    ASSERT_NO_FATAL_FAILURE(check_actions());
    if (!environment.expected_memory_keeper.empty()) {
      ASSERT_NO_FATAL_FAILURE(expect_new_memory_keeper_executable(
          environment.expected_memory_keeper, previous_keepers));
    }
    const auto command = [&](uint32_t opcode, auto &arguments) {
      rj_vm_cmd_t command{};
      command.cmd = opcode;
      command.buf = &arguments;
      command.buf_size = sizeof(arguments);
      command.shared_handle = command.in_handle = command.in_mem_handle = command.in_proc_handle =
          -1;
      ASSERT_EQ(execute(vm.get(), process_id, &command), ROCJITSU_STATUS_SUCCESS);
      ASSERT_EQ(command.result, 0);
    };
    kfd_ioctl_alloc_memory_of_gpu_args allocation{};
    kfd_ioctl_create_queue_args queue{};
    if (create_queue) {
      allocation.va_addr = reinterpret_cast<uintptr_t>(&descriptor);
      allocation.mmap_offset = allocation.va_addr;
      allocation.size = sizeof(storage);
      allocation.gpu_id = 1250;
      allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_USERPTR | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                         KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE;
      ASSERT_NO_FATAL_FAILURE(command(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, allocation));
      struct {
        // KFD command header followed by its inline device list.
        kfd_ioctl_map_memory_to_gpu_args arguments{};
        // GPU receiving access to the queue descriptor.
        uint32_t gpu_id = 1250;
      } mapping;
      mapping.arguments.handle = allocation.handle;
      mapping.arguments.n_devices = 1;
      ASSERT_NO_FATAL_FAILURE(command(AMDKFD_IOC_MAP_MEMORY_TO_GPU, mapping));
      ASSERT_EQ(mapping.arguments.n_success, 1u);
      queue.ring_base_address = reinterpret_cast<uintptr_t>(ring.data());
      queue.ring_size = sizeof(ring);
      queue.read_pointer_address = reinterpret_cast<uintptr_t>(&descriptor.read_dispatch_id);
      queue.write_pointer_address = reinterpret_cast<uintptr_t>(&descriptor.write_dispatch_id);
      queue.gpu_id = allocation.gpu_id;
      queue.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
      queue.queue_percentage = 100;
      ASSERT_NO_FATAL_FAILURE(command(AMDKFD_IOC_CREATE_QUEUE, queue));
      // CDNA5 registration translates and updates this word on the command thread.
      ASSERT_NE(descriptor.caps & AMD_QUEUE_CAPS_CP_ASYNC_RECLAIM, 0u);
    }
    kfd_ioctl_alloc_memory_of_gpu_args output_allocation{};
    rj_vm_map_t output_mapping{};
    if (dispatch_kernel) {
      output_allocation.va_addr = 0x200000;
      output_allocation.size = 4096;
      output_allocation.gpu_id = 1250;
      output_allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC |
                                KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
      ASSERT_NO_FATAL_FAILURE(command(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, output_allocation));
      output_mapping.length = output_allocation.size;
      output_mapping.offset = output_allocation.mmap_offset;
      output_mapping.prot = PROT_READ | PROT_WRITE;
      output_mapping.flags = MAP_SHARED;
      ASSERT_EQ(map_device(vm.get(), process_id, &output_mapping), ROCJITSU_STATUS_SUCCESS);
      ASSERT_EQ(output_mapping.map_errno, 0);
      ASSERT_NE(output_mapping.mapped_addr, reinterpret_cast<uint64_t>(MAP_FAILED));
      *reinterpret_cast<uint32_t *>(output_mapping.mapped_addr) = 0;
      struct {
        // KFD command header followed by its inline device list.
        kfd_ioctl_map_memory_to_gpu_args arguments{};
        // GPU receiving access to the output allocation.
        uint32_t gpu_id = 1250;
      } mapping;
      mapping.arguments.handle = output_allocation.handle;
      mapping.arguments.n_devices = 1;
      ASSERT_NO_FATAL_FAILURE(command(AMDKFD_IOC_MAP_MEMORY_TO_GPU, mapping));
      ASSERT_EQ(mapping.arguments.n_success, 1u);
    }
    rj_vm_map_t doorbell{};
    const bool execute_packet = create_queue && lifecycle != Lifecycle::CreateQueue;
    completion.kind = AMD_SIGNAL_KIND_USER;
    completion.value = 1;
    auto completed = [&] {
      return std::atomic_ref<int64_t>(const_cast<int64_t &>(completion.value))
                 .load(std::memory_order_acquire) == 0;
    };
    kernel.descriptor.kernel_code_entry_byte_offset = offsetof(Kernel, instructions);
    if (execute_packet) {
      doorbell.length = 4096;
      doorbell.offset = queue.doorbell_offset & ~uint64_t{4095};
      doorbell.prot = PROT_READ | PROT_WRITE;
      doorbell.flags = MAP_SHARED;
      ASSERT_EQ(map_device(vm.get(), process_id, &doorbell), ROCJITSU_STATUS_SUCCESS);
      ASSERT_EQ(doorbell.map_errno, 0);
      ASSERT_NE(doorbell.mapped_addr, reinterpret_cast<uint64_t>(MAP_FAILED));
      uint16_t header = HSA_PACKET_TYPE_BARRIER_AND << HSA_PACKET_HEADER_TYPE;
      if (dispatch_kernel) {
        hsa_kernel_dispatch_packet_t dispatch{};
        dispatch.header = HSA_PACKET_TYPE_INVALID << HSA_PACKET_HEADER_TYPE;
        dispatch.setup = 1 << HSA_KERNEL_DISPATCH_PACKET_SETUP_DIMENSIONS;
        dispatch.workgroup_size_x = dispatch.workgroup_size_y = dispatch.workgroup_size_z = 1;
        dispatch.grid_size_x = dispatch.grid_size_y = dispatch.grid_size_z = 1;
        dispatch.kernel_object = reinterpret_cast<uint64_t>(&kernel.descriptor);
        dispatch.completion_signal.handle = reinterpret_cast<uint64_t>(&completion);
        std::memcpy(ring.data(), &dispatch, sizeof(dispatch));
        header = (HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE) |
                 (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE);
      } else {
        ring[0].completion_signal.handle = reinterpret_cast<uint64_t>(&completion);
      }
      std::atomic_ref<uint16_t>(ring[0].header).store(header, std::memory_order_release);
      std::atomic_ref<uint64_t>(const_cast<uint64_t &>(descriptor.write_dispatch_id))
          .store(1, std::memory_order_release);
      auto *doorbell_word =
          reinterpret_cast<uint64_t *>(doorbell.mapped_addr + (queue.doorbell_offset & 4095));
      std::atomic_ref<uint64_t>(*doorbell_word).store(0, std::memory_order_release);
      if (lifecycle == Lifecycle::StepBarrier || lifecycle == Lifecycle::StepKernel) {
        while (!completed()) {
          ASSERT_EQ(step(vm.get(), nullptr), ROCJITSU_STATUS_SUCCESS);
        }
      } else {
        std::jthread stopper([&](std::stop_token stop) {
          while (!stop.stop_requested() && !completed()) {
            std::this_thread::yield();
          }
          if (completed()) {
            request_exit(vm.get(), "embedding packet completed");
          }
        });
        EXPECT_EQ(run(vm.get(), nullptr), ROCJITSU_STATUS_SUCCESS);
        stopper.request_stop();
      }
      EXPECT_TRUE(completed());
      if (dispatch_kernel) {
        EXPECT_EQ(*reinterpret_cast<const uint32_t *>(output_mapping.mapped_addr), 1u);
      }
      EXPECT_EQ(
          std::atomic_ref<uint64_t>(const_cast<uint64_t &>(descriptor.read_dispatch_id)).load(),
          1u);
    } else {
      rj_status_t run_status = ROCJITSU_STATUS_ERROR;
      std::thread runner([&] { run_status = run(vm.get(), nullptr); });
      // Exit requests are latched even when they race component startup.
      request_exit(vm.get(), "embedding lifecycle complete");
      runner.join();
      EXPECT_EQ(run_status, ROCJITSU_STATUS_SUCCESS);
    }
    if (create_queue && teardown == Teardown::Commands) {
      kfd_ioctl_destroy_queue_args destroy_queue{};
      destroy_queue.queue_id = queue.queue_id;
      ASSERT_NO_FATAL_FAILURE(command(AMDKFD_IOC_DESTROY_QUEUE, destroy_queue));
      if (doorbell.length) {
        rj_vm_unmap_t unmap{doorbell.mapped_addr, doorbell.length};
        EXPECT_EQ(unmap_device(vm.get(), process_id, &unmap), ROCJITSU_STATUS_SUCCESS);
      }
      struct {
        // KFD command header followed by its inline device list.
        kfd_ioctl_unmap_memory_from_gpu_args arguments{};
        // GPU whose descriptor access is retired before freeing the backing.
        uint32_t gpu_id = 1250;
      } unmapping;
      const std::array handles{allocation.handle, output_allocation.handle};
      for (size_t index = 0; index < (dispatch_kernel ? 2u : 1u); ++index) {
        unmapping.arguments.handle = handles[index];
        unmapping.arguments.n_devices = 1;
        unmapping.arguments.n_success = 0;
        ASSERT_NO_FATAL_FAILURE(command(AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, unmapping));
        ASSERT_EQ(unmapping.arguments.n_success, 1u);
        if (index == 1) {
          rj_vm_unmap_t unmap{output_mapping.mapped_addr, output_mapping.length};
          ASSERT_EQ(unmap_device(vm.get(), process_id, &unmap), ROCJITSU_STATUS_SUCCESS);
        }
        kfd_ioctl_free_memory_of_gpu_args free_memory{};
        free_memory.handle = handles[index];
        ASSERT_NO_FATAL_FAILURE(command(AMDKFD_IOC_FREE_MEMORY_OF_GPU, free_memory));
      }
    }
    if (teardown != Teardown::Destroy) {
      EXPECT_EQ(close_device(vm.get(), process_id), ROCJITSU_STATUS_SUCCESS);
    }
    ASSERT_EQ(destroy(vm.get()), ROCJITSU_STATUS_SUCCESS);
    (void)vm.release();
    EXPECT_EQ(keeper_lease_count(), initial_leases + 1);
    ASSERT_NO_FATAL_FAILURE(check_actions());
    EXPECT_EQ(dlclose(library.release()), 0);
    EXPECT_EQ(keeper_lease_count(), initial_leases);
    std::unique_ptr<void, int (*)(void *)> retained(
        dlopen(library_path.c_str(), RTLD_NOW | RTLD_LOCAL | RTLD_NOLOAD), dlclose);
    EXPECT_EQ(retained, nullptr) << "library retained after VM and worker teardown";
    ASSERT_NO_FATAL_FAILURE(check_actions());
  }
}

TEST(VmEmbeddingApiDeathTest, UnloadsAfterStoresWithoutMemfd) {
  ASSERT_EXIT(
      {
        rocjitsu::test::set_syscall_error(SYS_memfd_create, ENOSYS);
        if (::testing::Test::HasFatalFailure()) {
          _exit(1);
        }
        exercise_lifecycle(Lifecycle::StepKernel);
        if (!::testing::Test::HasFailure()) {
          exercise_lifecycle(Lifecycle::RunKernel);
        }
        const auto *result = ::testing::UnitTest::GetInstance()->current_test_info()->result();
        for (int index = 0; index < result->total_part_count(); ++index) {
          if (const auto &failure = result->GetTestPartResult(index); failure.failed()) {
            std::fprintf(stderr, "%s\n", failure.message());
          }
        }
        _exit(::testing::Test::HasFailure() ? 1 : 0);
      },
      ::testing::ExitedWithCode(0), "");
}

// Without interposition the VM cannot see native descriptor replacements.
// Neither the bootstrap process nor an explicit device open needs an eventfd.
TEST(VmEmbeddingApi, NativeReplacementSurvivesDeviceAndVmClose) {
  std::unique_ptr<void, int (*)(void *)> library(dlopen(RJ_VM_API_LIBRARY, RTLD_NOW | RTLD_LOCAL),
                                                 dlclose);
  ASSERT_NE(library, nullptr) << dlerror();
  const auto create =
      load_function<decltype(&rj_vm_create_from_string)>(library.get(), "rj_vm_create_from_string");
  const auto open_device =
      load_function<decltype(&rj_vm_device_open)>(library.get(), "rj_vm_device_open");
  const auto close_device =
      load_function<decltype(&rj_vm_device_close)>(library.get(), "rj_vm_device_close");
  const auto destroy =
      load_function<decltype(&rj_vm_destroy_checked)>(library.get(), "rj_vm_destroy_checked");
  ASSERT_TRUE(create && open_device && close_device && destroy);

  int pipe_fds[2];
  ASSERT_EQ(pipe2(pipe_fds, O_CLOEXEC | O_NONBLOCK), 0);
  const int target = dup(pipe_fds[0]);
  ASSERT_GE(target, 0);
  ASSERT_EQ(close(target), 0);
  rj_vm_t *vm = nullptr;
  ASSERT_EQ(create(kConfig, RJ_VM_MODE_LOCAL, &vm), ROCJITSU_STATUS_SUCCESS);
  uint32_t process = 0;
  ASSERT_EQ(open_device(vm, 0, &process), ROCJITSU_STATUS_SUCCESS);
  EXPECT_EQ(fcntl(target, F_GETFD), -1);
  EXPECT_EQ(errno, EBADF);
  ASSERT_EQ(dup2(pipe_fds[1], target), target);
  EXPECT_EQ(close_device(vm, process), ROCJITSU_STATUS_SUCCESS);
  ASSERT_EQ(destroy(vm), ROCJITSU_STATUS_SUCCESS);
  ASSERT_EQ(write(target, "x", 1), 1);
  char byte;
  ASSERT_EQ(read(pipe_fds[0], &byte, 1), 1);
  EXPECT_EQ(byte, 'x');
  EXPECT_EQ(close(target), 0);
  EXPECT_EQ(close(pipe_fds[0]), 0);
  EXPECT_EQ(close(pipe_fds[1]), 0);
}

// Vacant slots must stay vacant after acquisition. Redirect an occupied
// slot on both sides of keeper receipt, including before alias capture.
TEST(VmEmbeddingApi, NativeReplacementDuringBackingReceipt) {
#ifdef SECCOMP_USER_NOTIF_FLAG_CONTINUE
  std::unique_ptr<void, int (*)(void *)> library(dlopen(RJ_VM_API_LIBRARY, RTLD_NOW | RTLD_LOCAL),
                                                 dlclose);
  ASSERT_NE(library, nullptr) << dlerror();
  const auto create =
      load_function<decltype(&rj_vm_create_from_string)>(library.get(), "rj_vm_create_from_string");
  const auto open_device =
      load_function<decltype(&rj_vm_device_open)>(library.get(), "rj_vm_device_open");
  const auto execute =
      load_function<decltype(&rj_vm_execute_as)>(library.get(), "rj_vm_execute_as");
  const auto destroy =
      load_function<decltype(&rj_vm_destroy_checked)>(library.get(), "rj_vm_destroy_checked");
  ASSERT_TRUE(create && open_device && execute && destroy);
  rj_vm_t *vm = nullptr;
  ASSERT_EQ(create(kConfig, RJ_VM_MODE_LOCAL, &vm), ROCJITSU_STATUS_SUCCESS);
  uint32_t process = 0;
  ASSERT_EQ(open_device(vm, 0, &process), ROCJITSU_STATUS_SUCCESS);
  int pipefd[2];
  ASSERT_EQ(pipe2(pipefd, O_CLOEXEC | O_NONBLOCK), 0);
  const int saved = dup(STDOUT_FILENO);
  ASSERT_GE(saved, 0);
  char directory[] = "/tmp/rj-embed-XXXXXX";
  ASSERT_NE(mkdtemp(directory), nullptr);
  const std::string path = std::string(directory) + "/pipe";
  ASSERT_EQ(mkfifo(path.c_str(), 0600), 0);
  std::ifstream waiting;
  std::barrier fifo_start(2);
  int fifo = -1;
  std::jthread reader([&] {
    waiting.open("/proc/thread-self/syscall");
    fifo_start.arrive_and_wait();
    fifo_start.arrive_and_wait();
    fifo = open(path.c_str(), O_RDONLY | O_CLOEXEC);
  });
  fifo_start.arrive_and_wait();
  int listener = -1;
  std::atomic<bool> done{false};
  std::barrier start(2);
  kfd_ioctl_alloc_memory_of_gpu_args alloc{};
  alloc.va_addr = 0x200000;
  alloc.size = 4096;
  alloc.gpu_id = 1250;
  alloc.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  rj_vm_cmd_t command{};
  command.cmd = AMDKFD_IOC_ALLOC_MEMORY_OF_GPU;
  command.buf = &alloc;
  command.buf_size = sizeof(alloc);
  command.shared_handle = command.in_handle = command.in_mem_handle = command.in_proc_handle = -1;
  std::jthread worker([&] {
    sock_filter filter[] = {BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(seccomp_data, nr)),
                            BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_recvmsg, 3, 0),
                            BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_fcntl, 0, 3),
                            BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(seccomp_data, args[1])),
                            BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, F_DUPFD_CLOEXEC, 0, 1),
                            BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_USER_NOTIF),
                            BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW)};
    sock_fprog program{static_cast<unsigned short>(std::size(filter)), filter};
    if (prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) == 0)
      listener = static_cast<int>(syscall(SYS_seccomp, SECCOMP_SET_MODE_FILTER,
                                          SECCOMP_FILTER_FLAG_NEW_LISTENER, &program));
    start.arrive_and_wait();
    start.arrive_and_wait();
    if (listener >= 0) {
      EXPECT_EQ(execute(vm, process, &command), ROCJITSU_STATUS_SUCCESS);
    }
    done.store(true);
  });
  start.arrive_and_wait();
  FILE *pending = fdopen(STDOUT_FILENO, "w");
  EXPECT_NE(pending, nullptr);
  if (pending) {
    EXPECT_EQ(setvbuf(pending, nullptr, _IOFBF, 4096), 0);
    EXPECT_GE(fputs("APP DATA", pending), 0);
  }
  EXPECT_EQ(close(STDOUT_FILENO), 0);
  EXPECT_EQ(execute(vm, process, &command), ROCJITSU_STATUS_SUCCESS);
  EXPECT_EQ(command.result, 0);
  EXPECT_NE(alloc.handle, 0u);
  EXPECT_EQ(fcntl(STDOUT_FILENO, F_GETFD), -1);
  EXPECT_EQ(errno, EBADF);
  alloc.handle = 0;
  alloc.va_addr += 4096;
  if (pending) {
    EXPECT_EQ(fclose(pending), EOF);
    EXPECT_EQ(errno, EBADF);
  }
  fifo_start.arrive_and_wait();
  bool blocked = false;
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  do {
    waiting.clear();
    waiting.seekg(0);
    long number = -1;
    if ((waiting >> number) && number == SYS_openat) {
      blocked = true;
      break;
    }
    std::this_thread::yield();
  } while (std::chrono::steady_clock::now() < deadline);
  EXPECT_TRUE(blocked);
  EXPECT_EQ(execute(vm, process, &command), ROCJITSU_STATUS_SUCCESS);
  EXPECT_EQ(command.result, 0);
  EXPECT_NE(alloc.handle, 0u);
  alloc.handle = 0;
  alloc.va_addr += 4096;
  const int peer = open(path.c_str(), O_RDWR | O_NONBLOCK);
  reader.join();
  EXPECT_EQ(fifo, STDOUT_FILENO);
  EXPECT_EQ(close(fifo), 0);
  EXPECT_EQ(close(peer), 0);
  EXPECT_EQ(unlink(path.c_str()), 0);
  EXPECT_EQ(rmdir(directory), 0);
  EXPECT_EQ(dup2(saved, STDOUT_FILENO), STDOUT_FILENO);
  start.arrive_and_wait();
  bool redirected = false;
  bool received = false;
  while (listener >= 0 && !done.load()) {
    pollfd ready{listener, POLLIN, 0};
    if (poll(&ready, 1, 20) <= 0 || !(ready.revents & POLLIN))
      continue;
    seccomp_notif request{};
    if (ioctl(listener, SECCOMP_IOCTL_NOTIF_RECV, &request) != 0)
      continue;
    if (request.data.nr == SYS_recvmsg) {
      EXPECT_EQ(dup2(saved, STDOUT_FILENO), STDOUT_FILENO);
      received = true;
    } else if (received && request.data.args[2] >= 4096) {
      EXPECT_GT(request.data.args[0], static_cast<unsigned>(STDERR_FILENO));
      EXPECT_EQ(dup2(pipefd[1], STDOUT_FILENO), STDOUT_FILENO);
      redirected = true;
    }
    seccomp_notif_resp response{};
    response.id = request.id;
    response.flags = SECCOMP_USER_NOTIF_FLAG_CONTINUE;
    EXPECT_EQ(ioctl(listener, SECCOMP_IOCTL_NOTIF_SEND, &response), 0);
  }
  worker.join();
  EXPECT_EQ(destroy(vm), ROCJITSU_STATUS_SUCCESS);
  if (listener >= 0) {
    EXPECT_EQ(close(listener), 0);
    EXPECT_EQ(command.result, 0);
    EXPECT_TRUE(redirected);
    EXPECT_EQ(write(STDOUT_FILENO, "r", 1), 1);
    char byte = 0;
    EXPECT_EQ(read(pipefd[0], &byte, 1), 1);
    EXPECT_EQ(byte, 'r');
  }
  EXPECT_EQ(dup2(saved, STDOUT_FILENO), STDOUT_FILENO);
  EXPECT_EQ(close(saved), 0);
  EXPECT_EQ(close(pipefd[0]), 0);
  EXPECT_EQ(close(pipefd[1]), 0);
  if (listener < 0)
    GTEST_SKIP() << "seccomp notifications unavailable";
#else
  GTEST_SKIP() << "seccomp notifications unavailable";
#endif
}

TEST(VmEmbeddingApiDeathTest, RetainsPluginThroughEarlierExitHandler) {
  ASSERT_EXIT(
      {
        if (std::atexit(destroy_vm_from_exit_handler) != 0) {
          _exit(1);
        }
        void *library = dlopen(vm_api_library_path(), RTLD_NOW | RTLD_LOCAL);
        if (!library) {
          _exit(2);
        }
        auto create = reinterpret_cast<decltype(&rj_vm_create_from_string)>(
            dlsym(library, "rj_vm_create_from_string"));
        auto load_plugins =
            reinterpret_cast<decltype(&rj_vm_load_plugins)>(dlsym(library, "rj_vm_load_plugins"));
        auto destroy = reinterpret_cast<decltype(&rj_vm_destroy_checked)>(
            dlsym(library, "rj_vm_destroy_checked"));
        if (!create || !load_plugins || !destroy) {
          _exit(3);
        }
        rj_vm_t *vm = nullptr;
        if (create(kConfig, RJ_VM_MODE_LOCAL, &vm) != ROCJITSU_STATUS_SUCCESS) {
          _exit(4);
        }
        constexpr const char *plugin_config =
            R"({"require_all_plugins":true,"plugins":{"instruction-mix":{}}})";
        const std::string plugin_directory =
            std::filesystem::path(RJ_VM_API_PLUGIN_LIBRARY).parent_path().string();
        if (load_plugins(vm, plugin_config, plugin_directory.c_str()) != ROCJITSU_STATUS_SUCCESS) {
          _exit(5);
        }
        exit_vm_state.library = library;
        exit_vm_state.vm = vm;
        exit_vm_state.destroy = destroy;
        std::exit(6);
      },
      ::testing::ExitedWithCode(0), "");
}

TEST(VmEmbeddingApi, ConcurrentLocalCreationAndSharedMappingInitializeLibc) {
  const size_t initial_leases = keeper_lease_count();
  for (unsigned cycle = 0; cycle < 2; ++cycle) {
    SCOPED_TRACE(cycle);
    std::unique_ptr<void, int (*)(void *)> library(
        dlopen(vm_api_library_path(), RTLD_NOW | RTLD_LOCAL), dlclose);
    ASSERT_NE(library, nullptr) << dlerror();
    const auto create = load_function<decltype(&rj_vm_create_from_string)>(
        library.get(), "rj_vm_create_from_string");
    const auto destroy =
        load_function<decltype(&rj_vm_destroy_checked)>(library.get(), "rj_vm_destroy_checked");
    const auto map_shared =
        load_function<decltype(&rj_vm_map_shared_mem)>(library.get(), "rj_vm_map_shared_mem");
    ASSERT_FALSE(::testing::Test::HasFailure());
    std::unique_ptr<FILE, int (*)(FILE *)> backing(std::tmpfile(), std::fclose);
    ASSERT_NE(backing, nullptr);
    const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    ASSERT_EQ(ftruncate(fileno(backing.get()), page), 0);
    std::array<rj_vm_t *, 2> vms{};
    std::array<rj_status_t, 2> statuses{};
    std::array<std::jthread, 2> creators;
    std::atomic<size_t> created{0};
    std::barrier start(static_cast<std::ptrdiff_t>(creators.size() + 1));
    std::jthread mapper([&] {
      start.arrive_and_wait();
      do {
        rj_vm_map_t mapping{};
        mapping.length = page;
        mapping.prot = PROT_READ | PROT_WRITE;
        mapping.flags = MAP_SHARED;
        // Borrowed mappings need no VM, so this can be the library's first use.
        ASSERT_EQ(map_shared(fileno(backing.get()), &mapping), ROCJITSU_STATUS_SUCCESS);
        ASSERT_EQ(mapping.map_errno, 0);
        ASSERT_NE(mapping.mapped_addr, reinterpret_cast<uint64_t>(MAP_FAILED));
        *reinterpret_cast<uint32_t *>(mapping.mapped_addr) = 0x12345678;
        EXPECT_EQ(munmap(reinterpret_cast<void *>(mapping.mapped_addr), page), 0);
      } while (created.load(std::memory_order_acquire) != creators.size());
    });
    for (size_t index = 0; index < creators.size(); ++index) {
      creators[index] = std::jthread([&, index] {
        start.arrive_and_wait();
        statuses[index] = create(kConfig, RJ_VM_MODE_LOCAL, &vms[index]);
        created.fetch_add(1, std::memory_order_release);
      });
    }
    for (auto &creator : creators) {
      creator.join();
    }
    mapper.join();
    uint32_t stored = 0;
    EXPECT_EQ(pread(fileno(backing.get()), &stored, sizeof(stored), 0), sizeof(stored));
    EXPECT_EQ(stored, 0x12345678u);
    bool destroyed = true;
    for (size_t index = 0; index < vms.size(); ++index) {
      EXPECT_EQ(statuses[index], ROCJITSU_STATUS_SUCCESS);
      EXPECT_NE(vms[index], nullptr);
      if (vms[index]) {
        const auto status = destroy(vms[index]);
        EXPECT_EQ(status, ROCJITSU_STATUS_SUCCESS);
        destroyed &= status == ROCJITSU_STATUS_SUCCESS;
      }
    }
    // A failed checked destroy retains the VM; its code must remain mapped.
    if (!destroyed) {
      (void)library.release();
      return;
    }
    EXPECT_EQ(dlclose(library.release()), 0);
    EXPECT_EQ(keeper_lease_count(), initial_leases);
    std::unique_ptr<void, int (*)(void *)> retained(
        dlopen(vm_api_library_path(), RTLD_NOW | RTLD_LOCAL | RTLD_NOLOAD), dlclose);
    EXPECT_EQ(retained, nullptr);
  }
}

TEST(VmEmbeddingApi, LeavesLibcEntryPointsInTheirHostLibraries) {
  std::unique_ptr<void, int (*)(void *)> library(
      dlopen(vm_api_library_path(), RTLD_NOW | RTLD_LOCAL), dlclose);
  ASSERT_NE(library, nullptr) << dlerror();
  Dl_info simulator{};
  ASSERT_NE(dladdr(dlsym(library.get(), "rj_vm_create_from_string"), &simulator), 0);
  // dlsym can also return symbols from a dependency such as libc. Only a
  // definition in the simulator itself would interpose on the host entry point.
  for (const char *name : {"open", "close", "ioctl", "mmap", "munmap"}) {
    SCOPED_TRACE(name);
    Dl_info provider{};
    ASSERT_NE(dladdr(dlsym(library.get(), name), &provider), 0);
    EXPECT_NE(provider.dli_fbase, simulator.dli_fbase);
  }
}

TEST(VmEmbeddingApi, UnloadsAfterExplicitLifecycleWithoutChangingHostActions) {
  exercise_lifecycle(Lifecycle::CreateDestroy);
}

TEST(VmEmbeddingApi, ResolvesMemoryHelperFromLoadTimeOrigin) {
  rocjitsu::test::ScopedTempDirectory load_directory;
  rocjitsu::test::ScopedTempDirectory changed_directory;
  ASSERT_TRUE(load_directory.initialize("rj-embed-load-origin-"));
  ASSERT_TRUE(changed_directory.initialize("rj-embed-changed-origin-"));

  const std::filesystem::path relative_library = "app/bin/../lib/librocjitsu_embed.so";
  const std::filesystem::path load_root = load_directory.path();
  const std::filesystem::path actual_library = load_root / "sdk/lib/librocjitsu_embed.so";
  std::error_code error;
  std::filesystem::create_directories(load_root / "sdk/bin", error);
  ASSERT_FALSE(error) << error.message();
  std::filesystem::create_directories(actual_library.parent_path(), error);
  ASSERT_FALSE(error) << error.message();
  std::filesystem::create_directories(load_root / "app", error);
  ASSERT_FALSE(error) << error.message();
  std::filesystem::create_directory_symlink("../sdk/bin", load_root / "app/bin", error);
  ASSERT_FALSE(error) << error.message();
  std::filesystem::create_symlink(std::filesystem::canonical(vm_api_library_path()), actual_library,
                                  error);
  ASSERT_FALSE(error) << error.message();

  const auto add_decoy = [&](const std::filesystem::path &root) {
    const std::filesystem::path library = (root / relative_library).lexically_normal();
    std::filesystem::create_directories(library.parent_path(), error);
    ASSERT_FALSE(error) << error.message();
    std::ofstream(library).put('\0');
    ASSERT_TRUE(std::filesystem::is_regular_file(library));
    const std::filesystem::path keeper =
        (library.parent_path() / RJ_VM_API_KEEPER_INSTALL_PATH).lexically_normal();
    std::filesystem::create_directories(keeper.parent_path(), error);
    ASSERT_FALSE(error) << error.message();
    ASSERT_TRUE(std::filesystem::copy_file(
        memory_helper_path(), keeper, std::filesystem::copy_options::overwrite_existing, error))
        << error.message();
    ASSERT_EQ(access(keeper.c_str(), X_OK), 0);
  };
  ASSERT_NO_FATAL_FAILURE(add_decoy(load_root));
  ASSERT_NO_FATAL_FAILURE(add_decoy(changed_directory.path()));

  exercise_lifecycle(Lifecycle::CreateDestroy, Teardown::Commands,
                     {.library_path = relative_library,
                      .load_working_directory = load_directory.path(),
                      .working_directory_after_load = changed_directory.path(),
                      .expected_memory_keeper = memory_helper_path()});
}

TEST(VmEmbeddingApi, PinsHelperAndPluginBeforeLoadPathSymlinkChanges) {
  rocjitsu::test::ScopedTempDirectory directory;
  ASSERT_TRUE(directory.initialize("rj-embed-symlink-origin-"));
  const std::filesystem::path root = directory.path();
  const std::filesystem::path first_prefix = root / "first";
  const std::filesystem::path second_prefix = root / "second";
  const std::filesystem::path current_prefix = root / "current";
  const std::filesystem::path library_name =
      std::filesystem::path(vm_api_library_path()).filename();
  const std::filesystem::path plugin_name =
      std::filesystem::path(RJ_VM_API_PLUGIN_LIBRARY).filename();
  std::error_code error;

  const auto populate_prefix = [&](const std::filesystem::path &prefix, const char *plugin_source) {
    const std::filesystem::path library = prefix / "lib" / library_name;
    std::filesystem::create_directories(library.parent_path(), error);
    ASSERT_FALSE(error) << error.message();
    ASSERT_TRUE(std::filesystem::copy_file(
        vm_api_library_path(), library, std::filesystem::copy_options::overwrite_existing, error))
        << error.message();
    const std::filesystem::path helper =
        (library.parent_path() / RJ_VM_API_KEEPER_INSTALL_PATH).lexically_normal();
    std::filesystem::create_directories(helper.parent_path(), error);
    ASSERT_FALSE(error) << error.message();
    ASSERT_TRUE(std::filesystem::copy_file(
        memory_helper_path(), helper, std::filesystem::copy_options::overwrite_existing, error))
        << error.message();
    ASSERT_EQ(access(helper.c_str(), X_OK), 0);
    ASSERT_TRUE(std::filesystem::copy_file(plugin_source, library.parent_path() / plugin_name,
                                           std::filesystem::copy_options::overwrite_existing,
                                           error))
        << error.message();
  };
  ASSERT_NO_FATAL_FAILURE(populate_prefix(first_prefix, RJ_VM_API_PLUGIN_LIBRARY));
  ASSERT_NO_FATAL_FAILURE(populate_prefix(second_prefix, RJ_VM_API_DECOY_PLUGIN_LIBRARY));
  std::filesystem::create_directory_symlink(first_prefix.filename(), current_prefix, error);
  ASSERT_FALSE(error) << error.message();

  const std::filesystem::path first_helper =
      (first_prefix / "lib" / RJ_VM_API_KEEPER_INSTALL_PATH).lexically_normal();
  exercise_origin_lifecycle(current_prefix / "lib" / library_name, first_helper, [&] {
    ASSERT_TRUE(std::filesystem::remove(current_prefix, error)) << error.message();
    std::filesystem::create_directory_symlink(second_prefix.filename(), current_prefix, error);
    ASSERT_FALSE(error) << error.message();
  });
}

TEST(VmEmbeddingApi, IgnoresPluginInLibraryAncestor) {
  rocjitsu::test::ScopedTempDirectory directory;
  ASSERT_TRUE(directory.initialize("rj-plugin-ancestor-"));
  const std::filesystem::path root = directory.path();
  const std::filesystem::path library = root / "private-sdk/lib/librocjitsu_embed.so";
  std::error_code error;
  std::filesystem::create_directories(library.parent_path(), error);
  ASSERT_FALSE(error) << error.message();
  ASSERT_TRUE(std::filesystem::copy_file(vm_api_library_path(), library,
                                         std::filesystem::copy_options::overwrite_existing, error))
      << error.message();
  const std::filesystem::path helper =
      (library.parent_path() / RJ_VM_API_KEEPER_INSTALL_PATH).lexically_normal();
  std::filesystem::create_directories(helper.parent_path(), error);
  ASSERT_FALSE(error) << error.message();
  ASSERT_TRUE(std::filesystem::copy_file(memory_helper_path(), helper,
                                         std::filesystem::copy_options::overwrite_existing, error))
      << error.message();
  ASSERT_EQ(access(helper.c_str(), X_OK), 0);
  const std::filesystem::path decoy =
      root / std::filesystem::path(RJ_VM_API_PLUGIN_LIBRARY).filename();
  ASSERT_TRUE(std::filesystem::copy_file(RJ_VM_API_DECOY_PLUGIN_LIBRARY, decoy,
                                         std::filesystem::copy_options::overwrite_existing, error))
      << error.message();

  std::unique_ptr<void, int (*)(void *)> loaded(dlopen(library.c_str(), RTLD_NOW | RTLD_LOCAL),
                                                dlclose);
  ASSERT_NE(loaded, nullptr) << dlerror();
  const auto create =
      load_function<decltype(&rj_vm_create_from_string)>(loaded.get(), "rj_vm_create_from_string");
  const auto load_plugins =
      load_function<decltype(&rj_vm_load_plugins)>(loaded.get(), "rj_vm_load_plugins");
  const auto destroy =
      load_function<decltype(&rj_vm_destroy_checked)>(loaded.get(), "rj_vm_destroy_checked");
  ASSERT_FALSE(::testing::Test::HasFailure());
  rj_vm_t *raw = nullptr;
  ASSERT_EQ(create(kConfig, RJ_VM_MODE_LOCAL, &raw), ROCJITSU_STATUS_SUCCESS);
  std::unique_ptr<rj_vm_t, decltype(destroy)> vm(raw, destroy);
  constexpr const char *plugin_config =
      R"({"require_all_plugins":true,"plugins":{"instruction-mix":{}}})";
  ASSERT_EQ(load_plugins(vm.get(), plugin_config, nullptr), ROCJITSU_STATUS_SUCCESS);
  ASSERT_EQ(destroy(vm.get()), ROCJITSU_STATUS_SUCCESS);
  (void)vm.release();
}

bool exercise_concurrent_plugin_loads(void *library) {
  const auto create =
      load_function<decltype(&rj_vm_create_from_string)>(library, "rj_vm_create_from_string");
  const auto load_plugins =
      load_function<decltype(&rj_vm_load_plugins)>(library, "rj_vm_load_plugins");
  const auto destroy =
      load_function<decltype(&rj_vm_destroy_checked)>(library, "rj_vm_destroy_checked");
  if (::testing::Test::HasFailure()) {
    return false;
  }

  constexpr size_t kVmCount = 16;
  using Vm = std::unique_ptr<rj_vm_t, decltype(destroy)>;
  std::vector<Vm> vms;
  vms.reserve(kVmCount);
  for (size_t index = 0; index < kVmCount; ++index) {
    rj_vm_t *raw = nullptr;
    const rj_status_t status = create(kConfig, RJ_VM_MODE_LOCAL, &raw);
    EXPECT_EQ(status, ROCJITSU_STATUS_SUCCESS);
    if (status != ROCJITSU_STATUS_SUCCESS) {
      return false;
    }
    vms.emplace_back(raw, destroy);
  }

  constexpr const char *kPluginConfig =
      R"({"require_all_plugins":true,"plugins":{"instruction-mix":{}}})";
  std::array<rj_status_t, kVmCount> statuses{};
  statuses.fill(ROCJITSU_STATUS_ERROR);
  std::array<std::jthread, kVmCount> loaders;
  std::barrier start(static_cast<std::ptrdiff_t>(kVmCount + 1));
  for (size_t index = 0; index < kVmCount; ++index) {
    loaders[index] = std::jthread([&, index] {
      start.arrive_and_wait();
      statuses[index] = load_plugins(vms[index].get(), kPluginConfig, nullptr);
    });
  }
  start.arrive_and_wait();
  for (auto &loader : loaders) {
    loader.join();
  }
  bool succeeded = true;
  for (const rj_status_t status : statuses) {
    EXPECT_EQ(status, ROCJITSU_STATUS_SUCCESS);
    succeeded &= status == ROCJITSU_STATUS_SUCCESS;
  }

  testing::internal::CaptureStderr();
  for (auto &vm : vms) {
    const rj_status_t status = destroy(vm.get());
    EXPECT_EQ(status, ROCJITSU_STATUS_SUCCESS);
    succeeded &= status == ROCJITSU_STATUS_SUCCESS;
    // Destruction is terminal; never invoke it again from the unique owner.
    (void)vm.release();
  }
  const std::string plugin_output = testing::internal::GetCapturedStderr();
  constexpr std::string_view kSummary = R"("schema":"rocjitsu.instruction_mix.v1")";
  size_t summaries = 0;
  for (size_t offset = 0; (offset = plugin_output.find(kSummary, offset)) != std::string::npos;
       offset += kSummary.size()) {
    ++summaries;
  }
  EXPECT_EQ(summaries, kVmCount) << plugin_output;
  return succeeded && summaries == kVmCount;
}

TEST(VmEmbeddingApi, ConcurrentPluginLoadsReleaseWithEmbeddingLibrary) {
  rocjitsu::test::ScopedTempDirectory load_directory;
  rocjitsu::test::ScopedTempDirectory changed_directory;
  ASSERT_TRUE(load_directory.initialize("rj-plugin-load-origin-"));
  ASSERT_TRUE(changed_directory.initialize("rj-plugin-changed-origin-"));

  const std::filesystem::path relative_library = "module/librocjitsu_embed.so";
  const std::filesystem::path load_library =
      std::filesystem::path(load_directory.path()) / relative_library;
  const std::filesystem::path changed_library =
      std::filesystem::path(changed_directory.path()) / relative_library;
  std::error_code error;
  std::filesystem::create_directories(load_library.parent_path(), error);
  ASSERT_FALSE(error) << error.message();
  std::filesystem::create_symlink(std::filesystem::canonical(vm_api_library_path()), load_library,
                                  error);
  ASSERT_FALSE(error) << error.message();
  std::filesystem::create_directories(changed_library.parent_path(), error);
  ASSERT_FALSE(error) << error.message();
  std::ofstream(changed_library).put('\0');
  ASSERT_TRUE(std::filesystem::is_regular_file(changed_library));
  const std::filesystem::path decoy_plugin =
      changed_library.parent_path() / std::filesystem::path(RJ_VM_API_PLUGIN_LIBRARY).filename();
  std::ofstream(decoy_plugin).put('\0');
  ASSERT_TRUE(std::filesystem::is_regular_file(decoy_plugin));

  ScopedWorkingDirectory working_directory;
  ASSERT_TRUE(working_directory.initialize());
  const size_t initial_leases = keeper_lease_count();
  for (unsigned cycle = 0; cycle < 2; ++cycle) {
    SCOPED_TRACE(cycle);
    ASSERT_TRUE(working_directory.change(load_directory.path()));
    std::unique_ptr<void, int (*)(void *)> library(
        dlopen(relative_library.c_str(), RTLD_NOW | RTLD_LOCAL), dlclose);
    ASSERT_NE(library, nullptr) << dlerror();
    ASSERT_TRUE(working_directory.change(changed_directory.path()));
    if (!exercise_concurrent_plugin_loads(library.get())) {
      (void)library.release();
      return;
    }
    EXPECT_EQ(dlclose(library.release()), 0);
    EXPECT_EQ(keeper_lease_count(), initial_leases);
    std::unique_ptr<void, int (*)(void *)> retained_plugin(
        dlopen(RJ_VM_API_PLUGIN_LIBRARY, RTLD_NOW | RTLD_LOCAL | RTLD_NOLOAD), dlclose);
    ASSERT_EQ(retained_plugin, nullptr) << "plugin retained after embedding library unload";
  }
}

TEST(VmPreloadApi, ConcurrentPluginLoadsRetainLibraryReferences) {
  std::unique_ptr<void, int (*)(void *)> library(
      dlopen(vm_api_library_path(), RTLD_NOW | RTLD_LOCAL), dlclose);
  ASSERT_NE(library, nullptr) << dlerror();
  ASSERT_TRUE(exercise_concurrent_plugin_loads(library.get()));

  std::unique_ptr<void, int (*)(void *)> retained_plugin(
      dlopen(RJ_VM_API_PLUGIN_LIBRARY, RTLD_NOW | RTLD_LOCAL | RTLD_NOLOAD), dlclose);
  ASSERT_NE(retained_plugin, nullptr) << "preload policy released a live plugin image";
}

TEST(VmEmbeddingApi, UnloadsAfterCommandTranslationsOnALiveHostThread) {
  exercise_lifecycle(Lifecycle::CreateQueue);
}

TEST(VmEmbeddingApi, UnloadsAfterPathQueriesOnALiveHostThread) {
  exercise_lifecycle(Lifecycle::Paths);
}

TEST(VmEmbeddingApi, UnloadsAfterSteppingABarrierOnALiveHostThread) {
  exercise_lifecycle(Lifecycle::StepBarrier);
}

TEST(VmEmbeddingApi, UnloadsAfterRunningABarrierOnALiveHostThread) {
  exercise_lifecycle(Lifecycle::RunBarrier);
}

TEST(VmEmbeddingApi, UnloadsAfterSteppingAKernelOnALiveHostThread) {
  exercise_lifecycle(Lifecycle::StepKernel);
}

TEST(VmEmbeddingApi, UnloadsAfterRunningAKernelOnALiveHostThread) {
  exercise_lifecycle(Lifecycle::RunKernel);
}

TEST(VmEmbeddingApi, UnloadsAfterDeviceCloseWithLiveResources) {
  exercise_lifecycle(Lifecycle::StepKernel, Teardown::DeviceClose);
}

TEST(VmEmbeddingApi, UnloadsAfterCheckedDestroyWithLiveResources) {
  exercise_lifecycle(Lifecycle::StepKernel, Teardown::Destroy);
}

void exercise_code_inspection(bool basic_blocks) {
  using namespace rocjitsu;
  constexpr std::array<uint32_t, 2> text_words{0xBF810000u, 0xBF800000u};
  constexpr char section_names[] = "\0.text\0.shstrtab\0";
  constexpr size_t text_offset = sizeof(Elf64_Ehdr);
  constexpr size_t names_offset = text_offset + sizeof(text_words);
  constexpr size_t sections_offset = (names_offset + sizeof(section_names) + 7) & ~size_t{7};
  std::array<Elf64_Shdr, 3> sections{};
  sections[1].sh_name = 1;
  sections[1].sh_type = SHT_PROGBITS;
  sections[1].sh_flags = SHF_ALLOC | SHF_EXECINSTR;
  sections[1].sh_offset = text_offset;
  sections[1].sh_size = sizeof(text_words);
  sections[1].sh_addralign = sizeof(uint32_t);
  sections[2].sh_name = 7;
  sections[2].sh_type = SHT_STRTAB;
  sections[2].sh_offset = names_offset;
  sections[2].sh_size = sizeof(section_names);
  sections[2].sh_addralign = 1;
  Elf64_Ehdr header{};
  std::memcpy(header.e_ident, EI_MAGIC, EI_MAGIC_SIZE);
  header.e_ident[EI_CLASS] = ELFCLASS64;
  header.e_ident[EI_DATA] = ELFDATA2LSB;
  header.e_ident[EI_VERSION] = 1;
  header.e_ident[EI_OSABI] = ELFOSABI_AMDGPU_HSA;
  header.e_type = ET_REL;
  header.e_machine = EM_AMDGPU;
  header.e_version = 1;
  header.e_flags = EF_AMDGPU_MACH_AMDGCN_GFX942;
  header.e_ehsize = sizeof(header);
  header.e_shoff = sections_offset;
  header.e_shentsize = sizeof(Elf64_Shdr);
  header.e_shnum = sections.size();
  header.e_shstrndx = 2;
  std::vector<uint8_t> image(sections_offset + sizeof(sections));
  std::memcpy(image.data(), &header, sizeof(header));
  std::memcpy(image.data() + text_offset, text_words.data(), sizeof(text_words));
  std::memcpy(image.data() + names_offset, section_names, sizeof(section_names));
  std::memcpy(image.data() + sections_offset, sections.data(), sizeof(sections));
  test::ScopedTempFile file;
  ASSERT_TRUE(file.initialize("rj-code-embedding-"));
  ASSERT_TRUE(file.write({reinterpret_cast<const char *>(image.data()), image.size()}));

  const size_t initial_leases = keeper_lease_count();
  for (unsigned cycle = 0; cycle < 2; ++cycle) {
    SCOPED_TRACE(cycle);
    std::unique_ptr<void, int (*)(void *)> library(
        dlopen(vm_api_library_path(), RTLD_NOW | RTLD_LOCAL), dlclose);
    ASSERT_NE(library, nullptr) << dlerror();
    const auto create = load_function<decltype(&rj_code_executable_create)>(
        library.get(), "rj_code_executable_create");
    const auto destroy = load_function<decltype(&rj_code_executable_destroy)>(
        library.get(), "rj_code_executable_destroy");
    const auto get_object = load_function<decltype(&rj_code_executable_get_code_object)>(
        library.get(), "rj_code_executable_get_code_object");
    const auto destroy_object =
        load_function<decltype(&rj_code_object_destroy)>(library.get(), "rj_code_object_destroy");
    const auto release_object =
        load_function<decltype(&rj_code_object_release)>(library.get(), "rj_code_object_release");
    const auto create_instructions = load_function<decltype(&rj_code_inst_list_create)>(
        library.get(), "rj_code_inst_list_create");
    const auto destroy_instructions = load_function<decltype(&rj_code_inst_list_destroy)>(
        library.get(), "rj_code_inst_list_destroy");
    const auto create_blocks = load_function<decltype(&rj_code_basic_block_list_create)>(
        library.get(), "rj_code_basic_block_list_create");
    const auto destroy_blocks = load_function<decltype(&rj_code_basic_block_list_destroy)>(
        library.get(), "rj_code_basic_block_list_destroy");
    ASSERT_FALSE(::testing::Test::HasFailure());
    rj_code_executable_t *raw_executable = nullptr;
    ASSERT_EQ(create(file.path().c_str(), &raw_executable), ROCJITSU_STATUS_SUCCESS);
    std::unique_ptr<rj_code_executable_t, decltype(destroy)> executable(raw_executable, destroy);
    rj_code_object_t *raw_object = nullptr;
    ASSERT_EQ(get_object(executable.get(), ROCJITSU_CODE_TARGET_GFX942, 0, &raw_object),
              ROCJITSU_STATUS_SUCCESS);
    const auto delete_object = [&](rj_code_object_t *object) {
      destroy_object(object);
      release_object(object);
    };
    std::unique_ptr<rj_code_object_t, decltype(delete_object)> object(raw_object, delete_object);
    executable.reset();
    if (basic_blocks) {
      rj_code_basic_block_list_t *blocks = nullptr;
      ASSERT_EQ(create_blocks(object.get(), ROCJITSU_CODE_TARGET_GFX942, &blocks),
                ROCJITSU_STATUS_SUCCESS);
      ASSERT_NE(blocks, nullptr);
      destroy_blocks(blocks);
    } else {
      rj_code_inst_list_t *instructions = nullptr;
      ASSERT_EQ(create_instructions(object.get(), ROCJITSU_CODE_TARGET_GFX942, &instructions),
                ROCJITSU_STATUS_SUCCESS);
      ASSERT_NE(instructions, nullptr);
      destroy_instructions(instructions);
    }
    object.reset();
    EXPECT_EQ(dlclose(library.release()), 0);
    EXPECT_EQ(keeper_lease_count(), initial_leases);
    std::unique_ptr<void, int (*)(void *)> retained(
        dlopen(vm_api_library_path(), RTLD_NOW | RTLD_LOCAL | RTLD_NOLOAD), dlclose);
    EXPECT_EQ(retained, nullptr) << "library retained after code inspection";
  }
}

TEST(VmEmbeddingApi, UnloadsAfterInstructionInspectionOnALiveHostThread) {
  exercise_code_inspection(false);
}

TEST(VmEmbeddingApi, UnloadsAfterBasicBlockInspectionOnALiveHostThread) {
  exercise_code_inspection(true);
}

} // namespace
