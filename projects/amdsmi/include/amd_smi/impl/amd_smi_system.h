// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#ifndef AMD_SMI_INCLUDE_AMD_SMI_SYSTEM_H_
#define AMD_SMI_INCLUDE_AMD_SMI_SYSTEM_H_

#include <amd_smi/amdsmi.h>
#include <amd_smi/impl/amd_smi_drm.h>
#include <amd_smi/impl/amd_smi_processor.h>
#include <amd_smi/impl/amd_smi_socket.h>
#include <amd_smi/impl/nic/amd_smi_ainic_device.h>
#include <amd_smi/impl/nic/amdsmi_unified/interface/smi_nic_interface.h>

#include <cstdint>
#include <set>
#include <unordered_map>
#include <vector>

namespace amd::smi {

namespace testing {
class ScopedProcessorRegistration;
}  // namespace testing

// "/sys/devices/system" root used by get_cpu_sockets_from_numa_node().
const char* SysDevicesSystemRoot();

// Test-only hook to point SysDevicesSystemRoot() at a mock sysfs tree.
void SetSysDevicesSystemRootForTesting(const char* path);

// Singleton: Only one system in an application
class AMDSmiSystem {
 public:
  static AMDSmiSystem& getInstance();
  amdsmi_status_t init(uint64_t flags);
  amdsmi_status_t cleanup();

  std::vector<AMDSmiSocket*>& get_sockets() { return sockets_; }

  amdsmi_status_t handle_to_socket(amdsmi_socket_handle socket_handle, AMDSmiSocket** socket);

  amdsmi_status_t handle_to_processor(amdsmi_processor_handle processor_handle,
                                      AMDSmiProcessor** device);

  // Handles are IDs, never object addresses: a later session can reuse a freed address, and a
  // handle from an earlier session must not reach the object living there now.
  amdsmi_socket_handle socket_to_handle(const AMDSmiSocket* socket) const;
  amdsmi_processor_handle processor_to_handle(const AMDSmiProcessor* processor) const;

  amdsmi_status_t gpu_index_to_handle(uint32_t gpu_index,
                                      amdsmi_processor_handle* processor_handle);

  amdsmi_status_t get_cpu_family(uint32_t* cpu_family);

  amdsmi_status_t get_cpu_model(uint32_t* cpu_model);

  amdsmi_status_t get_cpu_model_name(uint32_t socket_id, std::string* model_name);

  amdsmi_status_t get_sys_cpu_cores_per_socket(uint32_t* core_num);

  amdsmi_status_t get_sys_num_of_cpu_sockets(uint32_t* sock_num);

  std::vector<uint32_t> get_cpu_sockets_from_numa_node(int32_t numa_node);

  // NIC discovery context, for the C++-only entry points that read through the
  // discovered SmiNic rather than a value copied out through the C ABI.
  smi_nic_ctx_t get_ainic_ctx() const { return ainic_ctx_; }

 private:
  friend class testing::ScopedProcessorRegistration;

  // Test seam: registers/unregisters a synthetic processor by its type. Not
  // exported from libamd_smi.so (no "amdsmi_" prefix); only the friend may call these.
  void register_processor_for_testing(AMDSmiProcessor* processor);
  void unregister_processor_for_testing(AMDSmiProcessor* processor);

  AMDSmiSystem() : init_flag_(AMDSMI_INIT_AMD_GPUS), ainic_ctx_(nullptr) {}

  /* The GPU socket id is used to identify the socket, so that the XCDs
  on the same physical device will be collected under the same socket.
  The BD part of the BDF is used as GPU socket to represent a physical device.
  */
  amdsmi_status_t get_gpu_socket_id(uint32_t index, std::string& socketid);
  amdsmi_status_t populate_amd_gpu_devices();
  amdsmi_status_t populate_amd_cpus();
  amdsmi_status_t populate_amd_ainic_devices();
  // Backing storage lookup for register/unregister_processor_for_testing().
  std::set<AMDSmiProcessor*>& set_for_type_for_testing(amdsmi_processor_type_t type);
  // Bits 63 and 55 set: no user-space pointer on x86-64 or AArch64 has both, and no index
  // reaches it. The counter never resets, so no session reuses an ID.
  static_assert(sizeof(uintptr_t) == 8, "handle IDs need 64-bit pointers");
  static constexpr uintptr_t kFirstHandle = 0xFF80000000000000;
  uintptr_t issue_handle(const void* object);
  void release_handle(const void* object);
  void issue_session_handles();
  uint64_t init_flag_;
  AMDSmiDrm drm_;
  smi_nic_ctx_t ainic_ctx_;
  std::vector<AMDSmiSocket*> sockets_;
  std::set<AMDSmiProcessor*> processors_;  // Track valid processors
  std::set<AMDSmiProcessor*> ainic_processors_;
  uintptr_t next_handle_ = kFirstHandle;
  std::unordered_map<const void*, uintptr_t> handle_by_object_;
  std::unordered_map<uintptr_t, AMDSmiSocket*> socket_by_handle_;
  std::unordered_map<uintptr_t, AMDSmiProcessor*> processor_by_handle_;
};
}  // namespace amd::smi

#endif  // AMD_SMI_INCLUDE_AMD_SMI_SYSTEM_H_
