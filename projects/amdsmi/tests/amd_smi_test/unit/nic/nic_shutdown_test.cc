// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/**
 * What amdsmi_shut_down() releases on the NIC side: the debug-log sink, the NIC context, and every
 * AI-NIC socket and handle, so the next init starts from nothing. NIC discovery reads a
 * FakeNicDiscovery tree and GPU discovery a fake KFD topology, so no test needs a NIC or a GPU.
 */

#include <gtest/gtest.h>
#include <unistd.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "amd_smi/amdsmi.h"
#include "amd_smi/impl/amd_smi_socket.h"
#include "amd_smi/impl/amd_smi_system.h"
#include "amd_smi/impl/nic/amd_smi_ainic_device.h"
#include "nic_unit_fixture.h"
#include "rocm_smi/rocm_smi.h"
#include "smi_nic_log.h"
#include "test_common.h"
#include "test_fixture_utils.h"

namespace {

using amd::smi::AMDSmiAINICDevice;
using amd::smi::AMDSmiSocket;
using amd::smi::AMDSmiSystem;
using amd::smi::testing::CountedNic_t;
using amd::smi::testing::ScopedProcessorRegistration;

constexpr uint64_t kGpuAndNicFlags = AMDSMI_INIT_AMD_GPUS | AMDSMI_INIT_AMD_NICS;

// The GPU of the GPU+NIC tests. Its render node, renderD<128 + kGpuCard>, exists on no host, so
// libdrm cannot open a real GPU in its place.
constexpr uint32_t kGpuNode = 1;
constexpr uint32_t kGpuCard = 9876;
constexpr uint64_t kGpuId = 4242;

// Two AI NICs, each on a socket of its own.
const std::vector<std::string> kAiNicBdfs = {"0000:a1:00.0", "0000:c1:00.0"};

constexpr const char* kContextLeftBehind = "shut down left the NIC context behind";
constexpr const char* kSocketsLeftListed = "shut down left its sockets listed";
constexpr const char* kAiNicsNotListed =
    "NIC discovery did not list exactly WriteAiNic()'s AI NICs; are its PCI ids still Pensando's?";
constexpr const char* kWslBackendSkip =
    "/dev/dxg exists, so amdsmi_init() takes the WSL backend, which FakeGpuDiscovery does not "
    "redirect";

void discard_message(const std::string& /* message */) {}

smi_nic_ctx_t NicContext() { return AMDSmiSystem::getInstance().get_ainic_ctx(); }

// Whether shut down left sockets listed. Empties the list either way: listed sockets may already
// be freed, and the next cleanup() would free them again and crash the test binary.
bool ForgetListedSockets() {
  auto& sockets = AMDSmiSystem::getInstance().get_sockets();
  const bool listed = !sockets.empty();
  sockets.clear();
  return listed;
}

// With the WSL backend built in, amdsmi_init() takes it whenever /dev/dxg exists, and the fake GPU
// of the GPU+NIC tests goes unseen.
bool InitTakesTheWslBackend() {
#if defined(ENABLE_WSL_BACKEND)
  return access("/dev/dxg", F_OK) == 0;
#else
  return false;
#endif
}

// The API calls below print the way the other amdsmi tests do: "### api(desc)", then the status
// returned against `expected`. Each returns that status for the caller to assert on; the caller's
// file and line come from the default arguments.
amdsmi_status_t Init(uint64_t flags, amdsmi_status_t expected = AMDSMI_STATUS_SUCCESS,
                     const char* file = __builtin_FILE(), uint32_t line = __builtin_LINE()) {
  DISPLAY_AMDSMI_API("amdsmi_init", "flags=" + std::to_string(flags), IsVerbose());
  const amdsmi_status_t ret = amdsmi_init(flags);
  DISPLAY_AMDSMI_STATUS(IsVerbose(), file, line, ret, expected);
  return ret;
}

amdsmi_status_t ShutDown(amdsmi_status_t expected = AMDSMI_STATUS_SUCCESS,
                         const char* file = __builtin_FILE(), uint32_t line = __builtin_LINE()) {
  DISPLAY_AMDSMI_API("amdsmi_shut_down", "", IsVerbose());
  const amdsmi_status_t ret = amdsmi_shut_down();
  DISPLAY_AMDSMI_STATUS(IsVerbose(), file, line, ret, expected);
  return ret;
}

amdsmi_status_t GetSocketHandles(uint32_t* count, amdsmi_socket_handle* sockets,
                                 amdsmi_status_t expected = AMDSMI_STATUS_SUCCESS,
                                 const char* file = __builtin_FILE(),
                                 uint32_t line = __builtin_LINE()) {
  DISPLAY_AMDSMI_API(
      "amdsmi_get_socket_handles",
      sockets == nullptr ? "socket_handles=nullptr" : "count=" + std::to_string(*count),
      IsVerbose());
  const amdsmi_status_t ret = amdsmi_get_socket_handles(count, sockets);
  DISPLAY_AMDSMI_STATUS(IsVerbose(), file, line, ret, expected);
  return ret;
}

amdsmi_status_t GetSocketInfo(amdsmi_socket_handle socket, size_t len, char* name,
                              const char* file = __builtin_FILE(),
                              uint32_t line = __builtin_LINE()) {
  DISPLAY_AMDSMI_API("amdsmi_get_socket_info", "len=" + std::to_string(len), IsVerbose());
  const amdsmi_status_t ret = amdsmi_get_socket_info(socket, len, name);
  DISPLAY_AMDSMI_STATUS(IsVerbose(), file, line, ret, AMDSMI_STATUS_SUCCESS);
  return ret;
}

amdsmi_status_t CountAiNics(amdsmi_socket_handle socket, uint32_t* count,
                            const char* file = __builtin_FILE(), uint32_t line = __builtin_LINE()) {
  DISPLAY_AMDSMI_API("amdsmi_get_processor_handles_by_type",
                     "processor_type=AMDSMI_PROCESSOR_TYPE_AMD_NIC, processor_handles=nullptr",
                     IsVerbose());
  const amdsmi_status_t ret =
      amdsmi_get_processor_handles_by_type(socket, AMDSMI_PROCESSOR_TYPE_AMD_NIC, nullptr, count);
  DISPLAY_AMDSMI_STATUS(IsVerbose(), file, line, ret, AMDSMI_STATUS_SUCCESS);
  return ret;
}

amdsmi_status_t GetProcessorType(amdsmi_processor_handle processor, amdsmi_processor_type_t* type,
                                 amdsmi_status_t expected, const char* file = __builtin_FILE(),
                                 uint32_t line = __builtin_LINE()) {
  DISPLAY_AMDSMI_API("amdsmi_get_processor_type", "", IsVerbose());
  const amdsmi_status_t ret = amdsmi_get_processor_type(processor, type);
  DISPLAY_AMDSMI_STATUS(IsVerbose(), file, line, ret, expected);
  return ret;
}

// Each test starts from a shut down library: an earlier test that left it initialized would make
// the test meaningless, and one that left a dangling NIC context or freed sockets listed would make
// it hang or crash.
void ExpectShutDown() {
  uint32_t count = 0;
  ASSERT_EQ(GetSocketHandles(&count, nullptr, AMDSMI_STATUS_NOT_INIT), AMDSMI_STATUS_NOT_INIT)
      << "An earlier test left the library initialized.";
  ASSERT_FALSE(ForgetListedSockets()) << "An earlier test left sockets listed.";
  ASSERT_EQ(NicContext(), nullptr) << "An earlier test left a NIC context behind.";
}

struct Topology_t {
  std::vector<std::string> socket_ids;
  size_t ai_nics = 0;
};

Topology_t ReadTopology() {
  Topology_t topology;
  uint32_t count = 0;
  EXPECT_EQ(GetSocketHandles(&count, nullptr), AMDSMI_STATUS_SUCCESS);
  std::vector<amdsmi_socket_handle> sockets(count);
  EXPECT_EQ(GetSocketHandles(&count, sockets.data()), AMDSMI_STATUS_SUCCESS);
  for (uint32_t i = 0; i < count; i++) {
    char id[AMDSMI_MAX_STRING_LENGTH] = {};
    EXPECT_EQ(GetSocketInfo(sockets[i], sizeof(id), id), AMDSMI_STATUS_SUCCESS);
    topology.socket_ids.emplace_back(id);
    uint32_t nics = 0;
    EXPECT_EQ(CountAiNics(sockets[i], &nics), AMDSMI_STATUS_SUCCESS);
    topology.ai_nics += nics;
  }
  std::sort(topology.socket_ids.begin(), topology.socket_ids.end());
  return topology;
}

// An AI NIC on a socket of its own, owned by the system the way discovery leaves one. Freed here
// only while its AI NIC is alive and the system still lists the socket, so a shut down that frees
// the socket but not its AI NIC, or frees both but keeps the socket listed, fails a test by name
// instead of making this destructor free the socket again.
class SyntheticNicSocket_t {
 public:
  SyntheticNicSocket_t() : m_socket(new AMDSmiSocket("FFFF:FF:1F")) {
    m_socket->add_processor(new CountedNic_t(&m_num_destroyed));
    AMDSmiSystem::getInstance().get_sockets().push_back(m_socket);
  }
  ~SyntheticNicSocket_t() {
    auto& sockets = AMDSmiSystem::getInstance().get_sockets();
    const auto listed = std::find(sockets.begin(), sockets.end(), m_socket);
    if (m_num_destroyed != 0 || listed == sockets.end()) {
      return;
    }
    sockets.erase(listed);
    delete m_socket;
  }

  SyntheticNicSocket_t(const SyntheticNicSocket_t&) = delete;
  SyntheticNicSocket_t& operator=(const SyntheticNicSocket_t&) = delete;

  int num_destroyed() const { return m_num_destroyed; }

 private:
  int m_num_destroyed = 0;
  AMDSmiSocket* m_socket;
};

TEST_F(NicUnit, ShutdownUninstallsTheNicLogSink) {
  ASSERT_NO_FATAL_FAILURE(ExpectShutDown());
  FakeSysfsTree tree;
  const FakeNicDiscovery nics(tree, kStubGetters);
  amd::smi::nic::log::set_sink(&discard_message);
  ASSERT_EQ(Init(AMDSMI_INIT_AMD_NICS), AMDSMI_STATUS_SUCCESS);
  EXPECT_NE(NicContext(), nullptr);

  ASSERT_EQ(ShutDown(), AMDSMI_STATUS_SUCCESS);

  EXPECT_FALSE(amd::smi::nic::log::is_enabled());
  EXPECT_EQ(NicContext(), nullptr) << kContextLeftBehind;
}

// The GPU branch of the shutdown reports a failure only after the NIC branch has run, so neither
// the log sink nor the NIC context outlives it.
TEST_F(NicUnit, ShutdownUninstallsTheNicLogSinkWhenTheGpuShutdownFails) {
  if (InitTakesTheWslBackend()) {
    GTEST_SKIP() << kWslBackendSkip;
  }
  ASSERT_NO_FATAL_FAILURE(ExpectShutDown());
  FakeSysfsTree gpu_tree;
  WriteGpuNode(gpu_tree, kGpuNode, kGpuCard, kGpuId);
  FakeSysfsTree nic_tree;
  const FakeNicDiscovery nics(nic_tree, kStubGetters);
  const FakeGpuDiscovery gpus(gpu_tree);
  amd::smi::nic::log::set_sink(&discard_message);
  ASSERT_EQ(Init(kGpuAndNicFlags), AMDSMI_STATUS_SUCCESS);
  EXPECT_NE(NicContext(), nullptr);

  // Close ROCm SMI first so the library's own rsmi_shut_down() fails and the GPU branch of
  // amdsmi_shut_down() reports its error.
  EXPECT_EQ(rsmi_shut_down(), RSMI_STATUS_SUCCESS);
  EXPECT_EQ(ShutDown(AMDSMI_STATUS_NOT_INIT), AMDSMI_STATUS_NOT_INIT);

  EXPECT_FALSE(amd::smi::nic::log::is_enabled());
  EXPECT_EQ(NicContext(), nullptr) << kContextLeftBehind;
}

// A NIC-only init has no GPU or CPU teardown to free its sockets. Its shut down must still free
// every socket and AI NIC and forget their handles, or the next init lists each AI NIC again.
TEST_F(NicUnit, NicOnlyShutDownReleasesSocketsAndHandles) {
  ASSERT_NO_FATAL_FAILURE(ExpectShutDown());
  FakeSysfsTree tree;
  for (const auto& bdf : kAiNicBdfs) {
    WriteAiNic(tree, bdf);
  }
  const FakeNicDiscovery nics(tree, kStubGetters);
  ASSERT_EQ(Init(AMDSMI_INIT_AMD_NICS), AMDSMI_STATUS_SUCCESS);
  const Topology_t discovered = ReadTopology();
  EXPECT_EQ(discovered.ai_nics, kAiNicBdfs.size()) << kAiNicsNotListed;

  const SyntheticNicSocket_t synthetic;
  // A handle the test keeps alive, to check that shut down forgets it. No AI NIC the next init
  // creates can take its address, so this does not cover a handle whose address is reused.
  AMDSmiAINICDevice kept_nic(AMDSmiAINICDevice::AINICInfo{});
  const ScopedProcessorRegistration registration(&kept_nic);
  amdsmi_processor_type_t type = AMDSMI_PROCESSOR_TYPE_UNKNOWN;
  EXPECT_EQ(GetProcessorType(registration.handle(), &type, AMDSMI_STATUS_SUCCESS),
            AMDSMI_STATUS_SUCCESS);

  EXPECT_EQ(ShutDown(), AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(synthetic.num_destroyed(), 1);
  EXPECT_EQ(NicContext(), nullptr) << kContextLeftBehind;
  EXPECT_FALSE(ForgetListedSockets()) << kSocketsLeftListed;

  ASSERT_EQ(Init(AMDSMI_INIT_AMD_NICS), AMDSMI_STATUS_SUCCESS);
  const Topology_t rediscovered = ReadTopology();
  EXPECT_EQ(rediscovered.socket_ids, discovered.socket_ids);
  EXPECT_EQ(rediscovered.ai_nics, discovered.ai_nics);
  EXPECT_EQ(GetProcessorType(registration.handle(), &type, AMDSMI_STATUS_NOT_FOUND),
            AMDSMI_STATUS_NOT_FOUND);
  EXPECT_EQ(ShutDown(), AMDSMI_STATUS_SUCCESS);
  EXPECT_FALSE(ForgetListedSockets()) << kSocketsLeftListed;
}

// Every native GPU+NIC init starts with a cleanup() of the already shut down system, which must
// free nothing a second time: destroying the NIC context again is a use-after-free that ASan
// reports and a Release build hangs on, and deleting a socket again is a double free.
TEST_F(NicUnit, CleanupAfterShutDownLeavesNicContextAlone) {
  ASSERT_NO_FATAL_FAILURE(ExpectShutDown());
  FakeSysfsTree tree;
  WriteAiNic(tree, kAiNicBdfs[0]);
  const FakeNicDiscovery nics(tree, kStubGetters);
  ASSERT_EQ(Init(AMDSMI_INIT_AMD_NICS), AMDSMI_STATUS_SUCCESS);
  EXPECT_NE(NicContext(), nullptr);
  ASSERT_EQ(ShutDown(), AMDSMI_STATUS_SUCCESS);

  // Fail fast: with a dangling context, the cleanup() below is a use-after-free that hangs in a
  // Release build, and with freed sockets still listed, it is a double free.
  ASSERT_EQ(NicContext(), nullptr) << kContextLeftBehind << "; cleanup() would destroy it again";
  EXPECT_FALSE(ForgetListedSockets()) << kSocketsLeftListed << "; cleanup() would free them again";
  EXPECT_EQ(AMDSmiSystem::getInstance().cleanup(), AMDSMI_STATUS_SUCCESS);
}

// A NIC-only init that fails after creating the NIC context is never shut down, so init() must
// destroy the context itself. Discovery fails here because the tree holds one AI NIC more than the
// NIC library lists.
TEST_F(NicUnit, FailedNicOnlyInitReleasesTheNicContext) {
  ASSERT_NO_FATAL_FAILURE(ExpectShutDown());
  FakeSysfsTree tree;
  for (int bus = 0; bus <= SMI_NIC_MAX_DEVICES; bus++) {
    char bdf[sizeof("0000:00:00.0")];
    std::snprintf(bdf, sizeof(bdf), "0000:%02x:00.0", bus);
    WriteAiNic(tree, bdf);
  }
  const FakeNicDiscovery nics(tree, kStubGetters);

  const amdsmi_status_t ret = Init(AMDSMI_INIT_AMD_NICS, AMDSMI_STATUS_OUT_OF_RESOURCES);
  if (ret == AMDSMI_STATUS_SUCCESS) {
    // Keep the unexpected session out of later tests.
    EXPECT_EQ(ShutDown(), AMDSMI_STATUS_SUCCESS);
  }
  ASSERT_EQ(ret, AMDSMI_STATUS_OUT_OF_RESOURCES) << "NIC discovery took every AI NIC";
  EXPECT_EQ(NicContext(), nullptr) << "the failed init left the NIC context behind";
}

// An init whose GPU discovery fails also starts with a cleanup(), so the previous session's NIC
// context must already be gone. The init after it then works as if nothing had failed.
TEST_F(NicUnit, GpuAndNicInitAfterAFailedGpuDiscoverySucceeds) {
  if (InitTakesTheWslBackend()) {
    GTEST_SKIP() << kWslBackendSkip;
  }
  ASSERT_NO_FATAL_FAILURE(ExpectShutDown());
  FakeSysfsTree gpu_tree;
  WriteGpuNode(gpu_tree, kGpuNode, kGpuCard, kGpuId);
  FakeSysfsTree nic_tree;
  WriteAiNic(nic_tree, kAiNicBdfs[0]);
  const FakeNicDiscovery nics(nic_tree, kStubGetters);
  const FakeGpuDiscovery gpus(gpu_tree);

  ASSERT_EQ(Init(kGpuAndNicFlags), AMDSMI_STATUS_SUCCESS);
  EXPECT_NE(NicContext(), nullptr);
  ASSERT_EQ(ShutDown(), AMDSMI_STATUS_SUCCESS);
  // Fail fast: the failing init below would destroy a dangling context again and hang in Release.
  ASSERT_EQ(NicContext(), nullptr) << kContextLeftBehind;

  // GPU discovery needs every node's io_links directory, even an empty one.
  const std::string io_links = std::to_string(kGpuNode) + "/io_links";
  gpu_tree.RemoveFile(io_links + "/.keep");
  gpu_tree.RemoveFile(io_links);
  DISPLAY_AMDSMI_API("amdsmi_init", "flags=" + std::to_string(kGpuAndNicFlags), IsVerbose());
  const amdsmi_status_t failed_init = amdsmi_init(kGpuAndNicFlags);
  // ROCm SMI reports the failed discovery, or on a host without amdgpu, the missing driver.
  DISPLAY_AMDSMI_STATUS(IsVerbose(), __FILE__, __LINE__, failed_init, AMDSMI_STATUS_NOT_INIT,
                        AMDSMI_STATUS_DRIVER_NOT_LOADED);
  if (failed_init == AMDSMI_STATUS_SUCCESS) {
    // Keep the unexpected session out of later tests.
    EXPECT_EQ(ShutDown(), AMDSMI_STATUS_SUCCESS);
  }
  ASSERT_NE(failed_init, AMDSMI_STATUS_SUCCESS) << "GPU discovery did not fail";

  gpu_tree.WriteFile(io_links + "/.keep", "");
  ASSERT_EQ(Init(kGpuAndNicFlags), AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(ReadTopology().ai_nics, size_t{1});
  EXPECT_EQ(ShutDown(), AMDSMI_STATUS_SUCCESS);
}

}  // namespace
