// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "config_test_util.h"
#include "rocjitsu/kmd/linux/simulated_kfd.h"
#include "rocjitsu/rocjitsu.h"
#include "rocjitsu/stats/statistics.h"
#include "rocjitsu/vm/amdgpu/command_processor.h"
#include "rocjitsu/vm/amdgpu/dispatch_entry.h"
#include "rocjitsu/vm/api.h"
#include "rocjitsu/vm/rj_vm_impl.h"
#include "rocjitsu/vm/topology_assembly.h"
#include "scoped_temp.h"

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>
#include <sstream>
#include <sys/mman.h>
#include <thread>
#include <utility>
#include <vector>

namespace {

std::string statistics_vm_config(const std::string &directory, bool enabled = true,
                                 uint32_t num_gpus = 2) {
  return std::format(R"({{
    "config_version": 1,
    "num_threads":1,"cpu_dispatch_threads":1,
    "statistics":{{"enabled":{},"output":{{"directory":"{}"}}}},
    "vm":{{"arch":"cdna3","gpu":{{"num_gpus":{},"device":{{
      "gpu_id":9420,"gfx_target_version":90042,"unique_id":9420,
      "simd_count":4,"num_shader_engines":1,"num_shader_arrays_per_engine":1,
      "num_cu_per_sh":1,"num_sdma_engines":0,"local_mem_size":1048576}}}}}},
    "topology":{{"root":{{"name":"soc","type":"soc","children":[
      {{"name":"vram","type":"gpu_memory"}},
      {{"name":"xcd0","type":"xcd","children":[
        {{"name":"l2","type":"l2_cache"}},
        {{"name":"cp","type":"command_processor"}},
        {{"name":"se0","type":"shader_engine","children":[
          {{"name":"cu0","type":"compute_unit"}}]}}]}}]}}}}
  }})",
                     enabled, directory, num_gpus);
}

TEST(StatisticsVmTest, PassiveConfigDoesNotOpenOutputAndAllGpusShareSession) {
  rocjitsu::test::ScopedTempDirectory temporary;
  ASSERT_TRUE(temporary.initialize("rocjitsu-stats-vm-"));
  const std::string directory = temporary.path() + "/output";
  const std::string json = statistics_vm_config(directory);
  rj_vm_config_t *config = nullptr;
  ASSERT_EQ(rj_vm_config_create_from_string(json.c_str(), &config), ROCJITSU_STATUS_SUCCESS);
  EXPECT_FALSE(std::filesystem::exists(directory));
  rj_vm_t *raw = nullptr;
  const rj_status_t status = rj_vm_create_from_config(config, RJ_VM_MODE_DEFAULT, &raw);
  rj_vm_config_destroy(config);
  ASSERT_EQ(status, ROCJITSU_STATUS_SUCCESS);
  std::unique_ptr<rj_vm_t, decltype(&rj_vm_destroy)> vm(raw, rj_vm_destroy);
  ASSERT_EQ(vm->vm->num_socs(), 2u);
  const auto session = vm->vm->statistics();
  ASSERT_TRUE(session);
  EXPECT_EQ(vm->vm->soc(0)->statistics(), session);
  EXPECT_EQ(vm->vm->soc(1)->statistics(), session);
  EXPECT_EQ(vm->vm->soc(0)->plugin_group().num_plugins(), 1u);
  EXPECT_EQ(vm->vm->soc(1)->plugin_group().num_plugins(), 1u);
  ASSERT_EQ(rj_vm_load_plugins(vm.get(), "{}", nullptr), ROCJITSU_STATUS_SUCCESS);
  ASSERT_EQ(rj_vm_load_plugins(vm.get(), "{}", nullptr), ROCJITSU_STATUS_SUCCESS);
  EXPECT_EQ(vm->vm->soc(0)->plugin_group().num_plugins(), 1u);
  EXPECT_EQ(vm->vm->soc(1)->plugin_group().num_plugins(), 1u);
  const std::string output_path = session->value.output_path();
  EXPECT_TRUE(std::filesystem::exists(output_path));
  ASSERT_EQ(rj_vm_run(vm.get(), nullptr), ROCJITSU_STATUS_SUCCESS);
  vm.reset();
  std::ifstream input(output_path);
  const std::string output{std::istreambuf_iterator<char>(input), {}};
  EXPECT_NE(output.find("\"schema\":\"rocjitsu.statistics.v1\""), std::string::npos);
  EXPECT_NE(output.find("\"gpu_id\":0"), std::string::npos);
  EXPECT_NE(output.find("\"gpu_id\":1"), std::string::npos);
  EXPECT_NE(output.find("cache.backing_read_attempts"), std::string::npos);
  EXPECT_NE(output.find("\"devices\":[{\"gpu_id\":0,\"resets\":"), std::string::npos);
  EXPECT_NE(output.find("{\"gpu_id\":1,\"resets\":"), std::string::npos);
  EXPECT_NE(output.find("\"record\":\"session_end\",\"complete\":true"), std::string::npos);
}

TEST(StatisticsVmTest, DisabledSessionDoesNotCreateOutput) {
  rocjitsu::test::ScopedTempDirectory temporary;
  ASSERT_TRUE(temporary.initialize("rocjitsu-stats-disabled-"));
  const std::string directory = temporary.path() + "/absent";
  const std::string json = statistics_vm_config(directory, false);
  rj_vm_t *raw = nullptr;
  ASSERT_EQ(rj_vm_create_from_string(json.c_str(), RJ_VM_MODE_DEFAULT, &raw),
            ROCJITSU_STATUS_SUCCESS);
  ASSERT_TRUE(raw);
  EXPECT_FALSE(raw->vm->statistics());
  rj_vm_destroy(raw);
  EXPECT_FALSE(std::filesystem::exists(directory));
}

TEST(StatisticsVmTest, ScopeSelectionParsesNamesBeforeOutputActivation) {
  using rocjitsu::StatisticsScopeKind;
  rocjitsu::test::ScopedTempDirectory temporary;
  ASSERT_TRUE(temporary.initialize("rocjitsu-stats-scopes-"));
  const std::string directory = temporary.path() + "/output";
  const std::string base = statistics_vm_config(directory);
  const size_t position = base.find("\"output\":{");
  ASSERT_NE(position, std::string::npos);
  const std::array<std::pair<std::string_view, std::vector<StatisticsScopeKind>>, 5> selections{{
      {"", {StatisticsScopeKind::Component, StatisticsScopeKind::Dispatch}},
      {R"("scopes":[],)", {}},
      {R"("scopes":["component"],)", {StatisticsScopeKind::Component}},
      {R"("scopes":["dispatch"],)", {StatisticsScopeKind::Dispatch}},
      {R"("scopes":["dispatch","component"],)",
       {StatisticsScopeKind::Dispatch, StatisticsScopeKind::Component}},
  }};
  for (const auto &[selection, expected] : selections) {
    SCOPED_TRACE(selection);
    std::string json = base;
    json.insert(position, selection);
    rocjitsu::config::LoadedConfig loaded;
    ASSERT_TRUE(rocjitsu::test::load_valid_config_from_string(json, loaded, 1));
    EXPECT_EQ(loaded.statistics.scopes, expected);
    EXPECT_FALSE(std::filesystem::exists(directory));
  }
  for (const std::string_view selection :
       {R"("scopes":["componnent"],)", R"("scopes":["component","unknown"],)"}) {
    SCOPED_TRACE(selection);
    std::string json = base;
    json.insert(position, selection);
    util::StringDiagnostic diagnostic;
    EXPECT_TRUE(rocjitsu::config::load_config_from_string(json, rocjitsu::kEmbeddedSchema,
                                                          diagnostic.emitter(), 1)
                    .failed());
    EXPECT_NE(diagnostic.message().find("statistics.scopes accepts component or dispatch"),
              std::string::npos);
    EXPECT_FALSE(std::filesystem::exists(directory));
  }
}

TEST(StatisticsVmTest, AttachesToTopologyWithoutCommandProcessor) {
  rocjitsu::test::ScopedTempDirectory temporary;
  ASSERT_TRUE(temporary.initialize("rocjitsu-stats-no-cp-"));
  std::string json = statistics_vm_config(temporary.path());
  const std::string cp = R"({"name":"cp","type":"command_processor"},)";
  const auto position = json.find(cp);
  ASSERT_NE(position, std::string::npos);
  json.erase(position, cp.size());
  rocjitsu::config::LoadedConfig loaded;
  ASSERT_TRUE(rocjitsu::test::load_valid_config_from_string(json, loaded));
  simdojo::Topology topology;
  util::StringDiagnostic diagnostic;
  auto assembled =
      rocjitsu::assemble_virtual_machine_topology(loaded, topology, false, diagnostic.emitter());
  ASSERT_TRUE(assembled.succeeded()) << diagnostic.message();
  auto *vm = assembled.value();
  ASSERT_TRUE(vm->statistics());
  for (uint32_t gpu = 0; gpu < vm->num_socs(); ++gpu) {
    EXPECT_FALSE(vm->soc(gpu)->xcd(0)->command_processor());
    EXPECT_EQ(vm->soc(gpu)->all_cus().front()->plugin_group().num_plugins(), 1u);
  }
}

TEST(StatisticsVmTest, InvalidFormatFailsBeforeOutputActivation) {
  rocjitsu::test::ScopedTempDirectory temporary;
  ASSERT_TRUE(temporary.initialize("rocjitsu-stats-invalid-"));
  const std::string directory = temporary.path() + "/absent";
  std::string json = statistics_vm_config(directory);
  const size_t position = json.find("\"output\":{");
  ASSERT_NE(position, std::string::npos);
  json.insert(position + std::string_view("\"output\":{").size(), "\"format\":\"invalid\",");
  rj_vm_t *raw = nullptr;
  EXPECT_EQ(rj_vm_create_from_string(json.c_str(), RJ_VM_MODE_DEFAULT, &raw),
            ROCJITSU_STATUS_INVALID_ARGUMENT);
  EXPECT_FALSE(raw);
  EXPECT_FALSE(std::filesystem::exists(directory));
}

TEST(StatisticsVmTest, DebugPausedResidentWaveMakesQuiescentRunIncomplete) {
  rocjitsu::test::ScopedTempDirectory temporary;
  ASSERT_TRUE(temporary.initialize("rocjitsu-stats-paused-"));
  const std::string json = statistics_vm_config(temporary.path());
  rj_vm_t *raw = nullptr;
  ASSERT_EQ(rj_vm_create_from_string(json.c_str(), RJ_VM_MODE_DEFAULT, &raw),
            ROCJITSU_STATUS_SUCCESS);
  std::unique_ptr<rj_vm_t, decltype(&rj_vm_destroy)> vm(raw, rj_vm_destroy);
  const std::string output_path = vm->vm->statistics()->value.output_path();
  auto *cu = vm->vm->soc(0)->all_cus().front();
  auto *wave = cu->dispatch_wf(0, 0x1000, 16, 16);
  ASSERT_TRUE(wave);
  wave->set_debug_suspended(true);
  ASSERT_TRUE(cu->has_active_wfs());
  ASSERT_FALSE(cu->has_runnable_wfs());
  ASSERT_EQ(rj_vm_run(vm.get(), nullptr), ROCJITSU_STATUS_SUCCESS);
  vm.reset();
  std::ifstream input(output_path);
  const std::string output{std::istreambuf_iterator<char>(input), {}};
  EXPECT_NE(output.find("\"record\":\"session_end\",\"complete\":false"), std::string::npos);
}

TEST(StatisticsVmTest, UnreadComputeRingsMakeQuiescentRunIncompleteWithoutChangingCheckpoint) {
  using namespace rocjitsu::amdgpu;
  for (const QueuePacketFormat format : {QueuePacketFormat::Aql, QueuePacketFormat::Pm4}) {
    SCOPED_TRACE(format == QueuePacketFormat::Aql ? "AQL" : "PM4");
    rocjitsu::test::ScopedTempDirectory temporary;
    ASSERT_TRUE(temporary.initialize("rocjitsu-stats-unread-ring-"));
    const std::string json = statistics_vm_config(temporary.path(), true, 1);
    rj_vm_t *raw = nullptr;
    ASSERT_EQ(rj_vm_create_from_string(json.c_str(), RJ_VM_MODE_DEFAULT, &raw),
              ROCJITSU_STATUS_SUCCESS);
    std::unique_ptr<rj_vm_t, decltype(&rj_vm_destroy)> vm(raw, rj_vm_destroy);
    auto *soc = vm->vm->soc(0);
    auto *cp = soc->xcd(0)->command_processor();
    auto *memory = soc->memory();
    constexpr uint64_t kRing = 0x1000;
    constexpr uint64_t kReadPointer = 0x1100;
    constexpr uint64_t kWritePointer = 0x1108;
    memory->write32(kRing, format == QueuePacketFormat::Pm4
                               ? 0x80000000u
                               : static_cast<uint32_t>(HSA_PACKET_TYPE_BARRIER_AND));
    memory->write64(kReadPointer, 0);
    memory->write64(kWritePointer, 1);
    const uint64_t registration = cp->register_queue({
        .address_space = soc->internal_address_space(),
        .queue_id = 1,
        .ring_base_va = kRing,
        .ring_size = 256,
        .read_ptr_va = kReadPointer,
        .write_ptr_va = kWritePointer,
        .last_doorbell = std::numeric_limits<uint64_t>::max(),
        .packet_format = format,
        .initial_consumer_cursor = 0,
    });
    ASSERT_NE(registration, 0u);
    cp->set_queue_debug_suspended(1, 0, true);
    if (format == QueuePacketFormat::Pm4) {
      ASSERT_EQ(cp->notify_pm4_queue_doorbell(registration, 1), QueueSubmissionStatus::Accepted);
    } else {
      cp->notify_queue_doorbell(registration, 0);
    }
    ASSERT_EQ(rj_vm_run(vm.get(), nullptr), ROCJITSU_STATUS_SUCCESS);
    ASSERT_EQ(vm->engine->last_exit().reason, simdojo::ExitReason::COMPLETED);
    EXPECT_EQ(memory->read64(kReadPointer), 0u);
    EXPECT_FALSE(cp->has_pending_aql_dispatch_work());
    EXPECT_FALSE(soc->all_cus().front()->has_active_wfs());
    const std::string checkpoint = temporary.path() + "/paused.rjc";
    EXPECT_EQ(rj_vm_save_checkpoint(vm.get(), checkpoint.c_str(), 0), ROCJITSU_STATUS_SUCCESS);

    const std::string output_path = vm->vm->statistics()->value.output_path();
    vm.reset();
    std::ifstream input(output_path);
    const std::string output{std::istreambuf_iterator<char>(input), {}};
    EXPECT_NE(output.find("\"record\":\"session_end\",\"complete\":false"), std::string::npos);
  }
}

TEST(StatisticsVmTest, KfdClosePreservesUnreadWorkBeforeCancellingQueues) {
  for (const std::string_view close_method : {"vm", "process", "queue", "drain"}) {
    for (const bool submitted : {false, true}) {
      SCOPED_TRACE(std::format("close_method={}, submitted={}", close_method, submitted));
      rocjitsu::test::ScopedTempDirectory temporary;
      ASSERT_TRUE(temporary.initialize("rocjitsu-stats-kfd-close-"));
      alignas(4096) std::array<uint32_t, 1024> ring{};
      struct alignas(4096) QueuePointers {
        uint32_t read = 0;
        uint64_t write = 0;
      } pointers;
      ring[0] = 0x80000000; // PM4 type-2 NOP; the suspended queue must not consume it.
      const std::string json = statistics_vm_config(temporary.path(), true, 1);
      rj_vm_t *raw = nullptr;
      ASSERT_EQ(rj_vm_create_from_string(json.c_str(), RJ_VM_MODE_LOCAL, &raw),
                ROCJITSU_STATUS_SUCCESS);
      std::unique_ptr<rj_vm_t, decltype(&rj_vm_destroy)> vm(raw, rj_vm_destroy);
      rocjitsu::SimulatedKfd *driver = vm->vm->driver();
      kfd_ioctl_create_queue_args queue{};
      queue.gpu_id = 9420;
      queue.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE;
      queue.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
      queue.ring_size = sizeof(ring);
      queue.read_pointer_address = reinterpret_cast<uint64_t>(&pointers.read);
      queue.write_pointer_address = reinterpret_cast<uint64_t>(&pointers.write);
      queue.queue_percentage = 100;
      ASSERT_EQ(driver->ioctl(AMDKFD_IOC_CREATE_QUEUE, &queue), 0);
      void *doorbell = driver->mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED,
                                    static_cast<off_t>(queue.doorbell_offset));
      ASSERT_NE(doorbell, MAP_FAILED);
      rocjitsu::amdgpu::CommandProcessor *cp = vm->soc->xcd(0)->command_processor();
      cp->set_queue_debug_suspended(queue.queue_id, driver->local_process_id(), true);
      if (submitted) {
        pointers.write = 1;
        std::atomic_ref<uint64_t>(*static_cast<uint64_t *>(doorbell))
            .store(1, std::memory_order_release);
      }
      EXPECT_EQ(pointers.read, 0u);
      EXPECT_EQ(cp->has_pending_statistics_work(), submitted);
      if (close_method == "drain") {
        // Destroying an idle queue must not classify the other queue's work
        // as cancelled: let that original packet retire before process close.
        kfd_ioctl_create_queue_args idle_queue = queue;
        ASSERT_EQ(driver->ioctl(AMDKFD_IOC_CREATE_QUEUE, &idle_queue), 0);
        kfd_ioctl_destroy_queue_args destroy{};
        destroy.queue_id = idle_queue.queue_id;
        ASSERT_EQ(driver->ioctl(AMDKFD_IOC_DESTROY_QUEUE, &destroy), 0);
        cp->set_queue_debug_suspended(queue.queue_id, driver->local_process_id(), false);
        rj_status_t run_status = ROCJITSU_STATUS_ERROR;
        std::thread runner([&] { run_status = rj_vm_run(vm.get(), nullptr); });
        EXPECT_TRUE(vm->engine->wait_until_started());
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (submitted &&
               std::atomic_ref<uint32_t>(pointers.read).load(std::memory_order_acquire) == 0 &&
               std::chrono::steady_clock::now() < deadline) {
          std::this_thread::yield();
        }
        rocjitsu::request_vm_shutdown(vm.get(), "statistics queue drain test");
        runner.join();
        EXPECT_EQ(run_status, ROCJITSU_STATUS_SUCCESS);
        EXPECT_EQ(pointers.read, submitted ? 1u : 0u);
      }
      // Isolate final-close accounting: no run/step check can latch the pending
      // packet before close force-cancels its KFD-owned queue.
      vm->vm->statistics()->value.mark_run_complete();
      const std::string output_path = vm->vm->statistics()->value.output_path();
      if (close_method == "process") {
        ASSERT_EQ(rj_vm_device_close(vm.get(), 0), ROCJITSU_STATUS_SUCCESS);
        EXPECT_FALSE(cp->has_registered_queues());
      }
      if (close_method == "queue") {
        kfd_ioctl_destroy_queue_args destroy{};
        destroy.queue_id = queue.queue_id;
        ASSERT_EQ(driver->ioctl(AMDKFD_IOC_DESTROY_QUEUE, &destroy), 0);
        EXPECT_FALSE(cp->has_registered_queues());
      }
      ASSERT_EQ(rj_vm_destroy_checked(vm.get()), ROCJITSU_STATUS_SUCCESS);
      (void)vm.release();
      std::ifstream input(output_path);
      const std::string output{std::istreambuf_iterator<char>(input), {}};
      EXPECT_NE(output.find(std::format("\"record\":\"session_end\",\"complete\":{}",
                                        (!submitted || close_method == "drain"))),
                std::string::npos);
    }
  }
}

TEST(StatisticsVmTest, OrderlyDaemonShutdownExportsACompleteRun) {
  rocjitsu::test::ScopedTempDirectory temporary;
  ASSERT_TRUE(temporary.initialize("rocjitsu-stats-daemon-stop-"));
  const std::string directory = temporary.path() + "/statistics";
  const std::string json = statistics_vm_config(directory, true, 1);
  const std::string socket = temporary.path() + "/daemon.sock";
  rj_daemon_t *daemon = nullptr;
  ASSERT_EQ(rj_daemon_start(json.c_str(), socket.c_str(), &daemon), ROCJITSU_STATUS_SUCCESS);
  ASSERT_EQ(rj_daemon_stop(daemon), ROCJITSU_STATUS_SUCCESS);
  size_t files = 0;
  for (const std::filesystem::directory_entry &entry :
       std::filesystem::directory_iterator(directory)) {
    std::ifstream input(entry.path());
    const std::string output{std::istreambuf_iterator<char>(input), {}};
    EXPECT_NE(output.find("\"record\":\"session_end\",\"complete\":true"), std::string::npos);
    ++files;
  }
  EXPECT_EQ(files, 1u);
}

TEST(StatisticsVmTest, DisabledSdmaQueueIsCompleteOnlyWhenNoFenceWasSubmitted) {
  using namespace rocjitsu::amdgpu;
  for (const bool host_polled : {false, true}) {
    for (const bool submitted : {false, true}) {
      SCOPED_TRACE(std::format("host_polled={}, submitted={}", host_polled, submitted));
      rocjitsu::test::ScopedTempDirectory temporary;
      ASSERT_TRUE(temporary.initialize("rocjitsu-stats-sdma-"));
      std::string json = statistics_vm_config(temporary.path(), true, 1);
      const size_t engines = json.find("\"num_sdma_engines\":0");
      ASSERT_NE(engines, std::string::npos);
      json.replace(engines, std::string_view("\"num_sdma_engines\":0").size(),
                   "\"num_sdma_engines\":1,\"num_sdma_queues_per_engine\":1");
      rj_vm_t *raw = nullptr;
      ASSERT_EQ(rj_vm_create_from_string(json.c_str(), RJ_VM_MODE_DEFAULT, &raw),
                ROCJITSU_STATUS_SUCCESS);
      // The doorbell storage must outlive VM teardown, which joins the worker.
      uint64_t doorbell = 0;
      std::unique_ptr<rj_vm_t, decltype(&rj_vm_destroy)> vm(raw, rj_vm_destroy);
      auto *soc = vm->vm->soc(0);
      auto *memory = soc->memory();
      constexpr uint64_t kRing = 0x1000;
      constexpr uint64_t kReadPointer = 0x1100;
      constexpr uint64_t kWritePointer = 0x1108;
      constexpr uint64_t kFenceTarget = 0x1200;
      const std::array<uint32_t, 4> fence{5, kFenceTarget, 0, 0x12345678};
      for (size_t index = 0; index < fence.size(); ++index) {
        memory->write32(kRing + index * sizeof(uint32_t), fence[index]);
      }
      memory->write64(kReadPointer, 0);
      memory->write64(kWritePointer, submitted ? sizeof(fence) : 0);
      memory->write32(kFenceTarget, 0);
      SdmaQueueConfig queue;
      queue.ring.address_space = soc->internal_address_space();
      queue.ring.ring_base = kRing;
      queue.ring.ring_bytes = 256;
      queue.ring.read_pointer_address = kReadPointer;
      queue.ring.initial_cursor = 0;
      queue.context.queue_id = 1;
      queue.producer_pointer_address = kWritePointer;
      queue.doorbell_base = host_polled ? &doorbell : nullptr;
      queue.host_accessible = host_polled;
      auto &scheduler = soc->sdma_queue_scheduler();
      const auto handle = scheduler.attach(queue, {});
      ASSERT_TRUE(handle);
      ASSERT_EQ(scheduler.update(handle, 0, 0, 0), QueueReconfigureStatus::Disabled);
      if (submitted) {
        if (host_polled) {
          std::atomic_ref<uint64_t>(doorbell).store(sizeof(fence), std::memory_order_release);
        } else {
          ASSERT_EQ(scheduler.notify(handle, sizeof(fence)), QueueSubmissionStatus::Accepted);
        }
      }
      ASSERT_EQ(rj_vm_run(vm.get(), nullptr), ROCJITSU_STATUS_SUCCESS);
      EXPECT_EQ(memory->read64(kReadPointer), 0u);
      EXPECT_EQ(memory->read32(kFenceTarget), 0u);
      const std::string output_path = vm->vm->statistics()->value.output_path();
      vm.reset();
      std::ifstream input(output_path);
      const std::string output{std::istreambuf_iterator<char>(input), {}};
      EXPECT_NE(output.find(std::format("\"record\":\"session_end\",\"complete\":{}", !submitted)),
                std::string::npos);
    }
  }
}

class StatisticsExitComponent final : public simdojo::Component {
public:
  StatisticsExitComponent() : Component("statistics_requested_exit") {}
  void startup() override { engine()->request_exit("statistics test requested exit", 0); }
};

TEST(StatisticsVmTest, SuccessfulRequestedExitRemainsExplicitlyIncomplete) {
  rocjitsu::test::ScopedTempDirectory temporary;
  ASSERT_TRUE(temporary.initialize("rocjitsu-stats-requested-exit-"));
  const std::string json = statistics_vm_config(temporary.path());
  rj_vm_t *raw = nullptr;
  ASSERT_EQ(rj_vm_create_from_string(json.c_str(), RJ_VM_MODE_DEFAULT, &raw),
            ROCJITSU_STATUS_SUCCESS);
  std::unique_ptr<rj_vm_t, decltype(&rj_vm_destroy)> vm(raw, rj_vm_destroy);
  const std::string output_path = vm->vm->statistics()->value.output_path();
  vm->engine->shutdown();
  vm->vm->add_child(std::make_unique<StatisticsExitComponent>());
  ASSERT_TRUE(vm->engine->topology().partition_balanced(1).succeeded());
  ASSERT_TRUE(vm->engine->create().succeeded());
  ASSERT_EQ(rj_vm_run(vm.get(), nullptr), ROCJITSU_STATUS_SUCCESS);
  EXPECT_EQ(vm->engine->last_exit().reason, simdojo::ExitReason::EXIT_REQUEST);
  vm.reset();
  std::ifstream input(output_path);
  const std::string output{std::istreambuf_iterator<char>(input), {}};
  EXPECT_NE(output.find("\"record\":\"session_end\",\"complete\":false"), std::string::npos);
}

TEST(StatisticsVmTest, DisablingSessionUnbindsEveryGpuCacheAndComputeUnit) {
  rocjitsu::test::ScopedTempDirectory temporary;
  ASSERT_TRUE(temporary.initialize("rocjitsu-stats-disable-existing-"));
  const std::string json = statistics_vm_config(temporary.path());
  rj_vm_t *raw = nullptr;
  ASSERT_EQ(rj_vm_create_from_string(json.c_str(), RJ_VM_MODE_DEFAULT, &raw),
            ROCJITSU_STATUS_SUCCESS);
  std::unique_ptr<rj_vm_t, decltype(&rj_vm_destroy)> vm(raw, rj_vm_destroy);
  const rocjitsu::StatisticsSessionHandle session = vm->vm->statistics();
  std::vector<stats::ScopeHandle> scopes;
  for (uint32_t gpu = 0; gpu < vm->vm->num_socs(); ++gpu) {
    rocjitsu::SoC *soc = vm->vm->soc(gpu);
    for (rocjitsu::amdgpu::Xcd *xcd : soc->xcds()) {
      scopes.push_back(session->value.scope(xcd->l2_cache()->full_path(), gpu));
    }
    for (rocjitsu::amdgpu::ComputeUnitCore *cu : soc->all_cus()) {
      scopes.push_back(session->value.scope(cu->full_path(), gpu));
      scopes.push_back(session->value.scope(cu->full_path() + ".l1_scalar", gpu));
      scopes.push_back(session->value.scope(cu->full_path() + ".l1_vector", gpu));
    }
  }
  const auto access = [&] {
    constexpr uint64_t kAddress = 0x1000;
    constexpr uint32_t kValue = 42;
    for (uint32_t gpu = 0; gpu < vm->vm->num_socs(); ++gpu) {
      rocjitsu::SoC *soc = vm->vm->soc(gpu);
      soc->memory()->write32(kAddress, kValue);
      for (rocjitsu::amdgpu::Xcd *xcd : soc->xcds()) {
        uint32_t observed = 0;
        ASSERT_EQ(xcd->l2_cache()->read(kAddress, reinterpret_cast<uint8_t *>(&observed),
                                        sizeof(observed)),
                  rocjitsu::amdgpu::VmAccessOutcome::Complete);
        EXPECT_EQ(observed, kValue);
      }
      for (rocjitsu::amdgpu::ComputeUnitCore *cu : soc->all_cus()) {
        uint32_t observed = 0;
        ASSERT_EQ(cu->l1_scalar().load(kAddress, 1, &observed),
                  rocjitsu::amdgpu::VmAccessOutcome::Complete);
        EXPECT_EQ(observed, kValue);
        observed = 0;
        ASSERT_EQ(cu->l1_vector().load(&kAddress, 1, sizeof(observed), 1,
                                       reinterpret_cast<uint8_t *>(&observed),
                                       rocjitsu::amdgpu::Mtype::RW, false, false, 0),
                  rocjitsu::amdgpu::VmAccessOutcome::Complete);
        EXPECT_EQ(observed, kValue);
        cu->step();
      }
    }
  };
  const auto snapshot = [&] {
    std::ostringstream output;
    for (const stats::ScopeHandle &scope : scopes) {
      scope->value.write_samples(output);
    }
    return output.str();
  };
  ASSERT_NO_FATAL_FAILURE(access());
  const std::string before_disable = snapshot();
  EXPECT_NE(before_disable.find("cache.read_requests"), std::string::npos);
  rocjitsu::StatisticsConfig disabled;
  ASSERT_TRUE(
      vm->vm->initialize_statistics(disabled, "node", simdojo::ExecMode::FUNCTIONAL).succeeded());
  EXPECT_FALSE(vm->vm->statistics());
  for (uint32_t gpu = 0; gpu < vm->vm->num_socs(); ++gpu) {
    EXPECT_FALSE(vm->vm->soc(gpu)->statistics());
  }
  ASSERT_NO_FATAL_FAILURE(access());
  EXPECT_EQ(snapshot(), before_disable);
}

TEST(StatisticsVmTest, PeerFanoutEntriesRequireUnpublishedLocalWorkToMarkIncomplete) {
  using namespace rocjitsu::amdgpu;
  enum class PeerCase {
    EmptyAndBarrier,
    PublishedShare,
    UnpublishedShare,
    FaultedEmptyShare,
  };
  constexpr std::array cases{
      std::pair{PeerCase::EmptyAndBarrier, true},
      std::pair{PeerCase::PublishedShare, true},
      std::pair{PeerCase::UnpublishedShare, false},
      std::pair{PeerCase::FaultedEmptyShare, false},
  };
  for (const bool drain_inbox : {false, true}) {
    for (const auto &[peer_case, expect_complete] : cases) {
      if (peer_case == PeerCase::PublishedShare && !drain_inbox)
        continue;
      SCOPED_TRACE(
          std::format("drain_inbox={}, case={}", drain_inbox, static_cast<int>(peer_case)));
      rocjitsu::test::ScopedTempDirectory temporary;
      ASSERT_TRUE(temporary.initialize("rocjitsu-stats-peer-fanout-"));
      std::string json = statistics_vm_config(temporary.path(), true, 1);
      const size_t xcd_pos = json.find("\"xcd0\"");
      ASSERT_NE(xcd_pos, std::string::npos);
      json.replace(xcd_pos, std::string_view("\"xcd0\"").size(), "\"xcd[0:2]\"");
      rj_vm_t *raw = nullptr;
      ASSERT_EQ(rj_vm_create_from_string(json.c_str(), RJ_VM_MODE_LOCAL, &raw),
                ROCJITSU_STATUS_SUCCESS);
      std::unique_ptr<rj_vm_t, decltype(&rj_vm_destroy)> vm(raw, rj_vm_destroy);
      ASSERT_EQ(vm->soc->num_xcds(), 2u);
      rocjitsu::SimulatedKfd *driver = vm->vm->driver();
      alignas(4096) std::array<uint8_t, 4096> ring{};
      struct alignas(64) AqlPointers {
        uint64_t read = 0;
        uint64_t write = 0;
      } pointers;
      kfd_ioctl_create_queue_args queue{};
      queue.gpu_id = 9420;
      queue.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
      queue.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
      queue.ring_size = sizeof(ring);
      queue.read_pointer_address = reinterpret_cast<uint64_t>(&pointers.read);
      queue.write_pointer_address = reinterpret_cast<uint64_t>(&pointers.write);
      queue.queue_percentage = 100;
      ASSERT_EQ(driver->ioctl(AMDKFD_IOC_CREATE_QUEUE, &queue), 0);
      const uint32_t pid = driver->local_process_id();
      CommandProcessor *peer = vm->soc->xcd(1)->command_processor();
      ASSERT_NE(peer, nullptr);
      ASSERT_FALSE(vm->soc->has_pending_statistics_work(pid, queue.queue_id));

      if (peer_case == PeerCase::EmptyAndBarrier) {
        DispatchEntry empty_kernel{};
        empty_kernel.dispatch_id = 1;
        empty_kernel.queue_id = queue.queue_id;
        empty_kernel.process_id = pid;
        empty_kernel.kind = DispatchPacketKind::Kernel;
        empty_kernel.fanout_peer = true;
        empty_kernel.total_wgs = 1;
        empty_kernel.apply_shard(XcdShard(1, 2));
        ASSERT_EQ(empty_kernel.total_wgs, 0u);
        peer->accept_fanout_shard(std::move(empty_kernel));

        DispatchEntry barrier{};
        barrier.dispatch_id = 2;
        barrier.queue_id = queue.queue_id;
        barrier.process_id = pid;
        barrier.kind = DispatchPacketKind::NonKernel;
        barrier.fanout_peer = true;
        peer->accept_fanout_shard(std::move(barrier));
      } else if (peer_case == PeerCase::PublishedShare) {
        auto grid = std::make_shared<GridCompletion>();
        grid->grid_wgs = 2;
        DispatchEntry published{};
        published.dispatch_id = 3;
        published.queue_id = queue.queue_id;
        published.process_id = pid;
        published.kind = DispatchPacketKind::Kernel;
        published.fanout_peer = true;
        published.total_wgs = 2;
        published.apply_shard(XcdShard(1, 2));
        ASSERT_EQ(published.total_wgs, 1u);
        published.dispatched_wgs = 1;
        published.completed_wgs = 1;
        published.grid_share_published = true;
        published.grid_completion = grid;
        peer->accept_fanout_shard(std::move(published));
      } else if (peer_case == PeerCase::UnpublishedShare) {
        DispatchEntry pending{};
        pending.dispatch_id = 4;
        pending.queue_id = queue.queue_id;
        pending.process_id = pid;
        pending.kind = DispatchPacketKind::Kernel;
        pending.fanout_peer = true;
        pending.total_wgs = 2;
        pending.apply_shard(XcdShard(1, 2));
        ASSERT_EQ(pending.total_wgs, 1u);
        peer->accept_fanout_shard(std::move(pending));
      } else {
        auto grid = std::make_shared<GridCompletion>();
        grid->grid_wgs = 1;
        grid->mark_faulted();
        DispatchEntry faulted{};
        faulted.dispatch_id = 5;
        faulted.queue_id = queue.queue_id;
        faulted.process_id = pid;
        faulted.kind = DispatchPacketKind::Kernel;
        faulted.fanout_peer = true;
        faulted.total_wgs = 1;
        faulted.apply_shard(XcdShard(1, 2));
        ASSERT_EQ(faulted.total_wgs, 0u);
        faulted.grid_completion = grid;
        peer->accept_fanout_shard(std::move(faulted));
      }

      if (drain_inbox)
        peer->drain_fanout_inbox_for_test();
      EXPECT_EQ(peer->has_pending_statistics_work(pid, queue.queue_id), !expect_complete);
      EXPECT_EQ(vm->soc->has_pending_statistics_work(pid, queue.queue_id), !expect_complete);

      vm->vm->statistics()->value.mark_run_complete();
      const std::string output_path = vm->vm->statistics()->value.output_path();
      kfd_ioctl_destroy_queue_args destroy{};
      destroy.queue_id = queue.queue_id;
      ASSERT_EQ(driver->ioctl(AMDKFD_IOC_DESTROY_QUEUE, &destroy), 0);
      ASSERT_EQ(rj_vm_destroy_checked(vm.get()), ROCJITSU_STATUS_SUCCESS);
      (void)vm.release();
      std::ifstream input(output_path);
      const std::string output{std::istreambuf_iterator<char>(input), {}};
      EXPECT_NE(
          output.find(std::format("\"record\":\"session_end\",\"complete\":{}", expect_complete)),
          std::string::npos);
    }
  }
}

} // namespace
