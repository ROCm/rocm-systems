////////////////////////////////////////////////////////////////////////////////
//
// The University of Illinois/NCSA
// Open Source License (NCSA)
//
// Copyright (c) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
//
// Developed by:
//
//                 AMD Research and AMD HSA Software Development
//
//                 Advanced Micro Devices, Inc.
//
//                 www.amd.com
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to
// deal with the Software without restriction, including without limitation
// the rights to use, copy, modify, merge, publish, distribute, sublicense,
// and/or sell copies of the Software, and to permit persons to whom the
// Software is furnished to do so, subject to the following conditions:
//
//  - Redistributions of source code must retain the above copyright notice,
//    this list of conditions and the following disclaimers.
//  - Redistributions in binary form must reproduce the above copyright
//    notice, this list of conditions and the following disclaimers in
//    the documentation and/or other materials provided with the distribution.
//  - Neither the names of Advanced Micro Devices, Inc,
//    nor the names of its contributors may be used to endorse or promote
//    products derived from this Software without specific prior written
//    permission.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
// THE CONTRIBUTORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR
// OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
// ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
// DEALINGS WITH THE SOFTWARE.
//
////////////////////////////////////////////////////////////////////////////////

#include "core/inc/amd_xdna_driver.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cerrno>
#include <climits>
#include <cstddef>
#include <fstream>
#include <mutex>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <libdrm/drm.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "inc/hsa_ext_amd_aie.h"
#include "core/inc/amd_aie_elf.h"
#include "core/inc/amd_aie_section.h"
#include "core/inc/amd_memory_region.h"
#include "core/inc/runtime.h"
#include "core/inc/signal.h"
#include "core/util/memory.h"
#include "core/util/os.h"
#include "core/util/utils.h"
#include "uapi/amdxdna_accel.h"

namespace rocr {
namespace AMD {

namespace {
using DriverMemoryHandleWord = decltype(std::declval<core::DriverMemoryHandle>().handle);
}

static_assert((sizeof(DriverMemoryHandleWord) >= sizeof(uint32_t)) &&
                  (alignof(DriverMemoryHandleWord) >= alignof(uint32_t)),
              "DriverMemoryHandle cannot store a XDNA handle");

/// @brief Opcode types for commands.
///
/// This is the opcode type defined in xdna-driver (ert_cmd_opcode).
enum ert_cmd_opcode {
  /// @brief Invalid command.
  ERT_INVALID_CMD = ~0U,
  /// @brief Start a workgroup on a CU.
  ERT_START_CU = 0,
  /// @brief Command chain.
  ERT_CMD_CHAIN = 19,
  /// @brief Instruction buffer command format on NPU format.
  ERT_START_NPU = 20,
  /// @brief Instruction buffer command with preemption format on NPU.
  ERT_START_NPU_PREEMPT = 21,
  /// @brief Instruction buffer command with preemption format on NPU using ELF.
  ERT_START_NPU_PREEMPT_ELF = 22,
};

/// @brief Command state.
///
/// This is the command state struct defined in xdna-driver (ert_cmd_state).
enum ert_cmd_state {
  /// @brief Invalid state.
  ERT_CMD_STATE_INVALID,
  /// @brief Set by host before submitting a command to scheduler.
  ERT_CMD_STATE_NEW,
  /// @brief Internal scheduler state.
  ERT_CMD_STATE_QUEUED,
  /// @brief Internal scheduler state.
  ERT_CMD_STATE_RUNNING,
  /// @brief Set by scheduler when command completes.
  ERT_CMD_STATE_COMPLETED,
  /// @brief Set by scheduler if command failed.
  ERT_CMD_STATE_ERROR,
  /// @brief Set by scheduler if command abort.
  ERT_CMD_STATE_ABORT,
  /// @brief Internal scheduler state.
  ERT_CMD_STATE_SUBMITTED,
  /// @brief Set by scheduler if command timeout and reset.
  ERT_CMD_STATE_TIMEOUT,
  /// @brief Set by scheduler if command timeout and fail to reset.
  ERT_CMD_STATE_NORESPONSE,
};

/// @brief Start kernel command packet.
///
/// This is the command format defined in xdna-driver (amdxdna_cmd) and XRT ERT
/// (ert_start_kernel_cmd).
struct ert_start_kernel_cmd {
  union {
    struct {
      /// @brief Current state of a command. Should be one of the values in @ref ert_cmd_state.
      uint32_t state : 4;
      uint32_t unused : 6;
      /// @brief Extra CU masks in addition to mandatory mask. The number of extra CU masks is
      /// determined by the value of this field, and the actual masks are included in the payload
      /// after the mandatory cu_mask.
      uint32_t extra_cu_masks : 2;
      /// @brief Number of words following header for cmd data. Not include stat data. The actual
      /// number of CU masks in the payload is (1 + extra_cu_masks) based on the header fields, and
      /// the rest of the payload is data.
      uint32_t count : 11;
      /// @brief Opcode for the command. Should be one of the values in @ref ert_cmd_opcode.
      uint32_t opcode : 5;
      /// @brief Reserved. Must be 0.
      uint32_t reserved : 4;
    };
    uint32_t header;
  };
  /// @brief 1 mandatory CU mask, up to 4 optional CU masks, determined by @ref extra_cu_masks. Rest
  /// of data.
  uint32_t data[];
};

/// @brief Payload of an @ref ERT_START_NPU_PREEMPT_ELF command, placed after the CU mask.
///
/// This is the command struct defined in xdna-driver (amdxdna_cmd_preempt_data) and XRT
/// ERT (ert_npu_preempt_data).
///
/// The save and restore buffers are for preemption; a design without preemption sections leaves
/// them null, which the aie2p firmware accepts.
struct ert_npu_preempt_data {
  /// @brief Device address of the control code.
  uint64_t instruction_buffer;
  /// @brief Device address of the preemption save buffer, or 0.
  uint64_t save_buffer;
  /// @brief Device address of the preemption restore buffer, or 0.
  uint64_t restore_buffer;
  /// @brief Size of the control code in bytes.
  uint32_t instruction_buffer_size;
  /// @brief Size of the save buffer in bytes, or 0.
  uint32_t save_buffer_size;
  /// @brief Size of the restore buffer in bytes, or 0.
  uint32_t restore_buffer_size;
  /// @brief Number of dwords of properties following this structure. Reserved; must be 0.
  uint32_t instruction_prop_count;
};

/// @brief Command chain packet.
///
/// This is the command struct defined in xdna-driver (amdxdna_cmd_chain) and XRT ERT
/// (ert_cmd_chain).
struct ert_cmd_chain_data {
  /// @brief Number of commands in the chain.
  uint32_t command_count;
  /// @brief Index of last successfully submitted command in chain.
  uint32_t submit_index;
  /// @brief Index of failing command if cmd status is not completed.
  uint32_t error_index;
  /// @brief Reserved. Must be 0.
  uint32_t reserved[3];
  /// @brief BO handles of each command in the chain. The number of BO handles is determined by @ref
  /// command_count.
  uint64_t data[];
};

/// @brief Header of a user-mode queue (UMQ), at the start of the buffer passed to the hardware
/// context as its umq_bo. CERT reads the packets at @ref data_address and advances @ref read_index
/// past each one it retires.
///
/// This is the queue header struct defined in xdna-driver (host_queue_header, aie4_host_queue.h)
/// and XRT (host_queue_header).
struct host_queue_header {
  /// @brief Index of the next packet CERT will retire. Written by CERT.
  uint64_t read_index;
  /// @brief Version of the queue format.
  struct {
    uint16_t major;
    uint16_t minor;
  } version;
  /// @brief Number of packet slots. Must be a power of two.
  uint32_t capacity;
  /// @brief Reserved. Keeps @ref write_index on a different cache line from @ref read_index.
  uint64_t padding0[6];
  /// @brief Index one past the last packet ready for CERT. Written by the host.
  uint64_t write_index;
  /// @brief Reserved.
  uint64_t padding1[6];
  /// @brief Address of the first packet slot.
  uint64_t data_address;
};
static_assert(sizeof(host_queue_header) == XdnaDriver::UmqHeaderBytes());

/// @brief Version of the queue format, from HOST_QUEUE_MAJOR_VERSION / HOST_QUEUE_MINOR_VERSION in
/// xdna-driver (aie4_host_queue.h).
constexpr uint16_t HOST_QUEUE_MAJOR_VERSION = 1;
constexpr uint16_t HOST_QUEUE_MINOR_VERSION = 0;

/// @brief Common header of a UMQ packet.
///
/// This is the packet header struct defined in xdna-driver (common_header, aie4_host_queue.h) and
/// XRT (common_header).
struct common_header {
  /// @brief Packet type: 0 (vendor specific) is the only one CERT runs.
  uint8_t type;
  /// @brief Reserved.
  uint8_t reserved;
  /// @brief Packet opcode: 1 (exec_buf).
  uint8_t opcode;
  /// @brief 0 if this is the last packet of a chain, 1 if more follow.
  uint8_t chain_flag;
  /// @brief Bytes of payload after the 16-byte vendor-specific header.
  uint16_t count;
  /// @brief Whether the payload is distributed to several columns' microcontrollers.
  uint8_t distribute;
  /// @brief Whether the payload is a list of indirect entries rather than the payload itself.
  uint8_t indirect;
};

/// @brief Payload of a direct exec_buf UMQ packet: the control code CERT runs.
///
/// This is the payload struct defined in xdna-driver (exec_buf, aie4_host_queue.h) and XRT
/// (exec_buf).
struct exec_buf {
  /// @brief Low bits of the dtrace buffer's host address, or 0.
  uint32_t dtrace_buf_host_addr_low;
  /// @brief Host address of the control code.
  uint32_t dpu_control_code_host_addr_low;
  uint32_t dpu_control_code_host_addr_high;
  /// @brief Length of the argument list at args_host_addr; CERT reads 3 KiB from it whenever this
  /// is non-zero (measured).
  uint16_t args_len;
  /// @brief High bits of the dtrace buffer's host address, or 0.
  uint16_t dtrace_buf_host_addr_high;
  /// @brief Host address of the argument list, whose values APPLY_OFFSET_57 adds to buffer
  /// descriptors.
  uint32_t args_host_addr_low;
  uint32_t args_host_addr_high;
};

/// @brief A UMQ packet slot holding a direct exec_buf, which
/// hsa_amd_aie_kernel_dispatch_packet_t is laid over.
///
/// This is the packet struct defined in xdna-driver (host_queue_packet, aie4_host_queue.h) and XRT
/// (host_queue_packet), with its data area spelled out as the exec_buf it holds.
struct host_queue_packet {
  struct common_header common_header;
  /// @brief Address CERT writes the packet's return code to.
  uint64_t completion_signal;
  struct exec_buf exec_buf;
  /// @brief Rest of the 64-byte slot; not read for a direct exec_buf.
  uint8_t unused[24];
};
static_assert(sizeof(host_queue_packet) == sizeof(hsa_amd_aie_kernel_dispatch_packet_t));
static_assert(offsetof(host_queue_packet, exec_buf) +
                      offsetof(exec_buf, dpu_control_code_host_addr_low) ==
                  offsetof(hsa_amd_aie_kernel_dispatch_packet_t, kernel_object_low),
              "the control code address must replace the kernel object in place");
static_assert(offsetof(host_queue_packet, common_header) + offsetof(common_header, count) ==
                  offsetof(hsa_amd_aie_kernel_dispatch_packet_t, count),
              "the application's count must be CERT's");
static_assert(offsetof(hsa_amd_aie_kernel_dispatch_packet_t, completion_signal) >=
                  offsetof(host_queue_packet, unused),
              "the application's fields must be outside what CERT reads");

/// @brief UMQ packet opcode for an exec_buf, from host_queue_packet_opcode in xdna-driver
/// (aie4_host_queue.h).
constexpr uint8_t HOST_QUEUE_PACKET_EXEC_BUF = 1;
// The packet's 16-bit opcode is CERT's opcode byte followed by its chain_flag, so the UMQ opcode
// reads as an exec_buf that ends its chain.
static_assert(HSA_AMD_AIE_PACKET_OPCODE_UMQ == HOST_QUEUE_PACKET_EXEC_BUF);

/// @brief XDNA device type.
enum class XDNADeviceType {
  /// @brief Unknown device.
  Unknown = 0,
  /// @brief Phoenix (npu1). PDI + instruction sequence dispatch only.
  Aie2,
  /// @brief Strix / Strix Halo / Krackan (npu4/5/6). PDI + instruction sequence
  /// and full-ELF
  /// dispatch.
  Aie2p,
  /// @brief AIE4 architecture ("npu3" classic/vf parts). Dispatches through a user-mode queue
  /// (UMQ) rather than KMQ; see @ref AieUmqQueue.
  Aie4,
};

/// @brief Devnode path for XDNA devices.
static constexpr std::string_view devnodes_path = "/dev/accel";
/// @brief Sysfs path for XDNA devices.
static constexpr std::string_view sysfs_path = "/sys/class/accel";
/// @brief Devnode prefix for XDNA devices.
static constexpr std::string_view devnode_prefix = "accel";
/// @brief Maximum devnode minor number for XDNA devices.
constexpr uint32_t devnode_max_minor_num = 64;

/// @brief Used to transform an address into a device address
constexpr uint32_t DEV_ADDR_BASE = 0x04000000;
constexpr uint32_t DEV_ADDR_OFFSET_MASK = 0x02FFFFFF;

/// @brief The shim DMA's DDR aperture: a buffer descriptor holds a device address plus this, on
/// aie2p and aie4 alike (XRT's patch57/patch57_aie4 add the same get_ddr_aie_addr_offset()).
constexpr uint64_t DDR_AIE_ADDR_OFFSET = 0x80000000;

/// @brief Dwords of padding declared on a PDI + instruction sequence command's payload.
///
/// The firmware aborts a command chain whose slot carries an odd argument count below 15. The
/// driver takes that count straight from this command: amdxdna_cmd_get_payload() reports
/// (count - 1) dwords and aie2_cmdlist_fill_one_slot_cf() uses it as arg_cnt.
///
/// This padding is inside the command's own payload and is independent of
/// @ref CHAIN_SLOT_HEADER_BYTESIZE, which the driver prepends and sizes itself - the two do not
/// overlap, so accounting for both in @ref ChainSlotBytesize is not double counting.
///
/// Any odd value satisfies the parity rule, 1 is the smallest odd value and returns two dwords per
/// command to both the firmware argument budget and the chain slot.
constexpr uint32_t CMD_COUNT_SIZE_INCREASE = 1;

/// @brief Size of the driver's per-command chain buffer, from MAX_CHAIN_CMDBUF_SIZE in
/// xdna-driver (aie2_msg_priv.h). Every command in a chain has to fit in one of these.
constexpr uint32_t MAX_CHAIN_CMDBUF_SIZE = 4096;

/// @brief Size of the driver's per-command chain slot header, from cmd_chain_slot_npu in
/// xdna-driver (aie2_msg_priv.h). The slot is the header plus the command's argument dwords.
constexpr uint32_t CHAIN_SLOT_HEADER_BYTESIZE = 52;

/// @brief Largest value ert_start_kernel_cmd::count can hold; it is an 11-bit field.
constexpr uint32_t MAX_CMD_COUNT = (1u << 11) - 1;

/// @brief Required alignment of a full-ELF control code's device address.
///
/// Undocumented but established by sweeping the control code across offsets within its allocation
/// on aie2p and observing which dispatches complete. Every 16 KiB-aligned address works and every
/// other one hangs, so the runtime rejects the misaligned ones up front. The PDI has no such
/// requirement - its address is a plain 64-bit store into the control code.
constexpr uint32_t CTRL_CODE_DEV_ADDR_ALIGNMENT = 16384;

/// @brief Number of argument dwords a full-ELF command declares past its ert_npu_preempt_data.
///
/// The arguments themselves are patched into the control code, so all the command has to carry
/// is the kernel opcode, which the driver replaces with its own TXN constant. The driver does not
/// copy these dwords, but it does size its bound check from them - see @ref ChainSlotBytesize.
constexpr uint32_t ELF_CMD_ARG_DWORDS = sizeof(uint64_t) / sizeof(uint32_t);

/// @brief Default amdxdna_cu_config::cu_func when configuring a CU.
constexpr uint32_t default_cu_func = 0;

/// @brief Returns the bytes a command with @p arg_cnt argument dwords occupies in a chain.
///
/// @p arg_cnt is how many argument dwords the *driver* copies into the slot, which is not the same
/// quantity on the two dispatch shapes, and the difference is deliberate:
///
/// - PDI + instruction sequence goes through aie2_cmdlist_fill_npu_cf, which copies the command's
///   whole declared payload, so its arg_cnt is cmd->count - num_cu_masks. BuildPdiInstsCommand
///   reports exactly that.
/// - Full ELF goes through aie2_cmdlist_fill_npu_elf, which does not copy the declared payload at
///   all: it writes arg_cnt = 1 and one hardcoded TXN opcode dword, so the slot it *consumes* is a
///   fixed 56 bytes however many dwords cmd->count declares. What still scales with the declared
///   payload is the driver's bound check, which demands
///   sizeof(cmd_chain_slot_npu) + (declared payload - sizeof(amdxdna_cmd_preempt_data)) bytes of
///   chain buffer before it writes anything. BuildFullElfCommand declares
///   @ref ELF_CMD_ARG_DWORDS dwords past the preempt data, so that check asks for 60 bytes -
///   which is the binding constraint and therefore what this must model. Reporting
///   @ref ELF_CMD_ARG_DWORDS here gets exactly that.
///
/// So a full-ELF slot costs 60 bytes, not the 100 that count - 1 would suggest, and 68 of them fit
/// a 4 KiB chain. FullElfDispatchTest.ElfFullQueueDispatch is what pins this down: it submits a
/// full queue of 64 full-ELF packets under a single doorbell ring, so the runtime builds one
/// 64-command chain. At 100 bytes per slot that chain would need 6400 bytes and the driver would
/// reject it. The 68 ceiling itself is unreachable while the AIE queue holds 64 packets.
///
/// @param[in] arg_cnt argument count
constexpr uint32_t ChainSlotBytesize(uint32_t arg_cnt) {
  return CHAIN_SLOT_HEADER_BYTESIZE + arg_cnt * sizeof(uint32_t);
}

/// @brief Calls ioctl with the given request and argument, and retries if the call is interrupted
/// by a signal or if it returns EAGAIN.
///
/// @param[in] fd file descriptor
/// @param[in] request ioctl request code
/// @param[in] arg pointer to the argument for the ioctl call
/// @brief Maps the errno of a failed XDNA ioctl to an HSA status code.
static hsa_status_t xdna_errno_status(int err) {
  switch (err) {
    case EINVAL:
      return HSA_STATUS_ERROR_INVALID_ARGUMENT;
    case ENOENT:
      return HSA_STATUS_ERROR_INVALID_ALLOCATION;
    case ENOMEM:
    case ENOSPC:
      return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
    default:
      return HSA_STATUS_ERROR;
  }
}

static hsa_status_t xdna_ioctl(int fd, unsigned long request, void* arg) {
  int ret;
  do {
    ret = ioctl(fd, request, arg);
    if (ret >= 0) {
      return HSA_STATUS_SUCCESS;
    }
  } while (errno == EINTR || errno == EAGAIN);
  return xdna_errno_status(errno);
}

/// @brief BO handle information.
struct BOHandle {
  /// @brief Mapped address.
  void* vaddr = nullptr;
  /// @brief Device address the NPU sees, or 0 if it was not resolved for this BO.
  uint64_t dev_addr = 0;
  /// @brief Handle returned by xdna, or AMDXDNA_INVALID_BO_HANDLE when this holds no BO.
  uint32_t handle = AMDXDNA_INVALID_BO_HANDLE;
  /// @brief Size in bytes.
  size_t size = 0;

  constexpr bool IsValid() const { return handle != AMDXDNA_INVALID_BO_HANDLE; }
};

// ---------------------------------------------------------------------------
// Buffer object (BO) helpers
// ---------------------------------------------------------------------------

/// @brief Queries the driver's record for @p bo_handle.
///
/// Zeroes @p info before the call, so a caller only supplies the handle.
///
/// @param[in] fd driver file descriptor
/// @param[in] bo_handle BO to query
/// @param[out] info the BO's record: its device address, virtual address and mmap offset
static hsa_status_t GetBOInfo(int fd, uint32_t bo_handle, amdxdna_drm_get_bo_info* info) {
  *info = {};
  info->handle = bo_handle;
  return xdna_ioctl(fd, DRM_IOCTL_AMDXDNA_GET_BO_INFO, info);
}

/// @brief Resolves a virtual address to the BO handle, along with its allocation base and size.
///
/// @param[in] mem virtual address to resolve
/// @param[in] agent agent that owns the memory pool associated with the virtual address
/// @param[out] bo_handle pointer to store the BO handle associated with the allocation
/// @param[out] base pointer to store the base address of the allocation (optional)
/// @param[out] size pointer to store the size of the allocation (optional)
///
/// @return @c HSA_STATUS_SUCCESS on success, or an error status if the address does not belong to
/// an allocation accessible to the agent
static hsa_status_t ResolveBOHandle(void* mem, const core::Agent& agent, uint32_t* bo_handle,
                                    void** base, size_t* size) {
  void* local_base = nullptr;
  core::DriverMemoryHandle handle{};
  if (core::Runtime::runtime_singleton_->FindDriverMemoryHandle(mem, &agent, &local_base,
                                                                &handle) != HSA_STATUS_SUCCESS) {
    return HSA_STATUS_ERROR_INVALID_ALLOCATION;
  }
  if (base != nullptr) *base = local_base;
  if (size != nullptr) *size = handle.size;
  *bo_handle = static_cast<uint32_t>(handle.handle);
  return HSA_STATUS_SUCCESS;
}

/// @brief Returns true if @p vaddr lies within the device heap mapping at @p heap_base.
///
/// Dev heap BOs carve their VA out of the device heap and borrow its mapping, so DestroyBOHandle
/// must not unmap them. This lets it distinguish those from BO_SHAREs (which own an independent
/// mmap) by the VA alone, without the caller tracking mapping ownership.
///
/// @param[in] heap_base base of the device heap mapping, or nullptr if there is none
/// @param[in] vaddr virtual address to test
static bool IsDevHeapVA(const void* heap_base, const void* vaddr) {
  if (heap_base == nullptr) return false;
  const auto addr = reinterpret_cast<uintptr_t>(vaddr);
  const auto base = reinterpret_cast<uintptr_t>(heap_base);
  return (addr >= base) && ((addr - base) < XdnaDriver::GetDevHeapByteSize());
}

/// @brief Destroys @p bo_handle.
///
/// @note Unmaps the virtual address and closes the BO, even if the former fails.
///
/// @param[in] fd driver file descriptor
/// @param[in] heap_base base of the device heap mapping, which dev heap BOs borrow
/// @param[in,out] bo_handle BO handle to destroy
static hsa_status_t DestroyBOHandle(int fd, const void* heap_base, BOHandle& bo_handle) {
  if (!bo_handle.IsValid()) {
    return HSA_STATUS_SUCCESS;
  }

  hsa_status_t unmap_err = HSA_STATUS_SUCCESS;

  // Unmap only non-null BO_SHAREs, which own an independent mmap. Dev heap allocations carve
  // their VA out of the shared device heap and must leave that mapping intact; they
  // are recognized by the VA falling inside the device-heap range.
  if ((bo_handle.vaddr != nullptr) && !IsDevHeapVA(heap_base, bo_handle.vaddr)) {
    if (munmap(bo_handle.vaddr, bo_handle.size) != 0) {
      unmap_err = HSA_STATUS_ERROR;
      assert(false && "Failed to unmap BO memory.");
    } else {
      bo_handle.vaddr = nullptr;
      bo_handle.size = 0;
    }
  }

  // Close the BO.
  drm_gem_close close_bo_args = {};
  close_bo_args.handle = bo_handle.handle;
  hsa_status_t ioctl_err = xdna_ioctl(fd, DRM_IOCTL_GEM_CLOSE, &close_bo_args);
  if (ioctl_err != HSA_STATUS_SUCCESS) {
    return ioctl_err;
  }
  bo_handle.handle = AMDXDNA_INVALID_BO_HANDLE;
  bo_handle.dev_addr = 0;

  return unmap_err;
}

// ---------------------------------------------------------------------------
// Command Buffer object (BO) helpers
// ---------------------------------------------------------------------------

/// @brief Creates a command BO of @p size bytes and returns it in @p cmd_bo_handle.
///
/// @param[in] fd driver file descriptor
/// @param[in] heap_base base of the device heap mapping, used to unmap correctly on failure
/// @param[in] size size of the command BO in bytes
/// @param[out] cmd_bo_handle the created BO, mapped and ready to be written
static hsa_status_t CreateCmdBO(int fd, const void* heap_base, uint32_t size,
                                BOHandle& cmd_bo_handle) {
  amdxdna_drm_create_bo create_cmd_bo = {};
  create_cmd_bo.type = AMDXDNA_BO_CMD;
  create_cmd_bo.size = size;
  hsa_status_t err = xdna_ioctl(fd, DRM_IOCTL_AMDXDNA_CREATE_BO, &create_cmd_bo);
  if (err != HSA_STATUS_SUCCESS) {
    return err;
  }

  BOHandle tmp_cmd_bo_handle;
  tmp_cmd_bo_handle.handle = create_cmd_bo.handle;
  tmp_cmd_bo_handle.size = size;

  // Unmap and close the command BO in case of error.
  MAKE_NAMED_SCOPE_GUARD(tmp_cmd_bo_handle_guard,
                         [&] { DestroyBOHandle(fd, heap_base, tmp_cmd_bo_handle); });

  amdxdna_drm_get_bo_info cmd_bo_get_bo_info;
  err = GetBOInfo(fd, tmp_cmd_bo_handle.handle, &cmd_bo_get_bo_info);
  if (err != HSA_STATUS_SUCCESS) {
    return err;
  }

  void* mem = mmap(nullptr, tmp_cmd_bo_handle.size, PROT_READ | PROT_WRITE, MAP_SHARED, fd,
                   cmd_bo_get_bo_info.map_offset);
  if (mem == MAP_FAILED) {
    return HSA_STATUS_ERROR;
  }
  tmp_cmd_bo_handle.vaddr = mem;

  tmp_cmd_bo_handle_guard.Dismiss();

  cmd_bo_handle = tmp_cmd_bo_handle;

  return HSA_STATUS_SUCCESS;
}

/// @brief Resolves each of the packet's kernel arguments and adds its BO to @p bo_handles.
///
/// The hardware reaches argument buffers through DMA descriptors rather than fetching them, so
/// they need no device address.
///
/// @param[in] pkt packet whose kernel arguments are resolved
/// @param[in] agent agent that owns the memory pools the arguments came from
/// @param[in,out] bo_handles list each argument's BO is appended to
static hsa_status_t AddKernargBOs(const hsa_amd_aie_kernel_dispatch_packet_t* pkt,
                                  const core::Agent& agent, std::vector<uint32_t>* bo_handles) {
  if (pkt->num_kernargs == 0) return HSA_STATUS_SUCCESS;
  if (pkt->kernarg_address == nullptr) return HSA_STATUS_ERROR_INVALID_PACKET_FORMAT;

  // The packet promises 2 * num_kernargs entries, the addresses followed by their sizes.
  // num_kernargs comes straight off the packet.
  uint32_t kernarg_bo = AMDXDNA_INVALID_BO_HANDLE;
  void* kernarg_base = nullptr;
  size_t kernarg_alloc_size = 0;
  hsa_status_t bound_err =
      ResolveBOHandle(pkt->kernarg_address, agent, &kernarg_bo, &kernarg_base, &kernarg_alloc_size);
  if (bound_err != HSA_STATUS_SUCCESS) {
    return bound_err;
  }
  const size_t kernarg_offset =
      static_cast<uint8_t*>(pkt->kernarg_address) - static_cast<uint8_t*>(kernarg_base);
  const size_t kernarg_avail =
      (kernarg_offset <= kernarg_alloc_size) ? kernarg_alloc_size - kernarg_offset : 0;
  if (pkt->num_kernargs > kernarg_avail / (2 * sizeof(uint64_t))) {
    log_warning_n(10, "AIE: packet declares more kernel arguments than its buffer holds.\n");
    return HSA_STATUS_ERROR_INVALID_PACKET_FORMAT;
  }

  auto* kernarg_address = static_cast<uint64_t*>(pkt->kernarg_address);
  for (uint32_t kernarg_idx = 0; kernarg_idx < pkt->num_kernargs; ++kernarg_idx) {
    void* ptr = reinterpret_cast<void*>(kernarg_address[kernarg_idx]);
    uint32_t arg_handle = AMDXDNA_INVALID_BO_HANDLE;
    void* arg_base = nullptr;
    size_t arg_alloc_size = 0;
    const hsa_status_t err = ResolveBOHandle(ptr, agent, &arg_handle, &arg_base, &arg_alloc_size);
    if (err != HSA_STATUS_SUCCESS) {
      log_warning_n(10, "AIE: a kernel argument is not a buffer registered with the driver.\n");
      return err;
    }

    // Check the size of the arguments to avoid faults in case of incorrect values.
    const size_t arg_offset = static_cast<uint8_t*>(ptr) - static_cast<uint8_t*>(arg_base);
    const size_t arg_avail = (arg_offset <= arg_alloc_size) ? arg_alloc_size - arg_offset : 0;
    if (kernarg_address[kernarg_idx + pkt->num_kernargs] > arg_avail) {
      log_warning_n(10, "AIE: a kernel argument declares more bytes than its buffer holds.\n");
      return HSA_STATUS_ERROR_INVALID_PACKET_FORMAT;
    }

    bo_handles->push_back(arg_handle);
  }
  return HSA_STATUS_SUCCESS;
}

/// @brief PDI cache for a hardware context.
class PDICache {
 private:
  /// @brief CU mask size.
  constexpr static size_t cu_mask_size = sizeof(uint32_t) * CHAR_BIT;

 public:
  using size_type = uint32_t;

 private:
  std::array<uint32_t, cu_mask_size> entries = {};
  size_type entry_count = 0;

 public:
  /// @brief Sentinel value for entries not found.
  constexpr static size_type NotFound = cu_mask_size;

  /// @brief Returns if the cache is empty.
  constexpr bool empty() const { return entry_count == 0; }

  /// @brief Returns the size of the cache.
  constexpr size_type size() const { return entry_count; }

  /// @brief Returns the index of the BO handle if it is the cache, otherwise @ref NotFound.
  ///
  /// This function does a linear search because the mask is small (32 elements).
  constexpr size_type GetIndex(uint32_t pdi_handle) const {
    for (size_type i = 0; i < entry_count; ++i) {
      if (entries[i] == pdi_handle) {
        return i;
      }
    }
    return NotFound;
  }

  /// @brief Sets the next cache entry.
  constexpr hsa_status_t SetNext(uint32_t pdi_bo_handle, size_type& index) {
    if (entry_count == entries.size()) {
      // cache is full
      return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
    }

    index = entry_count++;
    entries[index] = pdi_bo_handle;
    return HSA_STATUS_SUCCESS;
  }

  /// @brief Drops every entry added since the cache held @p count of them.
  constexpr void Truncate(size_type count) { entry_count = count; }

  constexpr uint32_t operator[](size_type index) const { return entries[index]; }
};

/// @brief Pool of reusable command BOs to avoid create/destroy ioctl pair per command.
///
/// Entries are fixed-size and allocated once for the life of the queue; @ref AcquireCmdBO hands
/// them out round-robin. This assumes no more entries are in flight on the device at once than the
/// pool holds, which @ref XdnaDriver::CreateKernelModeQueue sizes for.
struct CmdBOPool {
  /// @brief BO size, sized to the largest single command CreateCommand can build: count is an
  /// 11-bit field (@ref MAX_CMD_COUNT), so a non-chained command can be larger than
  /// @ref MAX_CHAIN_CMDBUF_SIZE.
  static constexpr uint32_t kEntryByteSize =
      sizeof(ert_start_kernel_cmd) + MAX_CMD_COUNT * sizeof(uint32_t);
  /// @brief The pooled BOs. Allocated by @ref Initialize and valid until @ref Finalize and never
  /// resized in between, so @ref AcquireCmdBO can hand out references that stay good for the life
  /// of the queue.
  std::vector<BOHandle> entries;
  /// @brief Round-robin cursor into @ref entries.
  size_t next = 0;

  /// @brief Pre-allocates @p count entries.
  ///
  /// @param[in] fd driver file descriptor
  /// @param[in] heap_base device heap base the entries are carved from
  /// @param[in] count number of entries to allocate
  hsa_status_t Initialize(int fd, const void* heap_base, size_t count) {
    entries.reserve(count);
    for (size_t i = 0; i < count; ++i) {
      BOHandle bo_handle;
      const hsa_status_t err = CreateCmdBO(fd, heap_base, kEntryByteSize, bo_handle);
      if (err != HSA_STATUS_SUCCESS) {
        // Leave nothing half-built for the caller to clean up.
        Finalize(fd, heap_base);
        return err;
      }
      entries.push_back(bo_handle);
    }
    return HSA_STATUS_SUCCESS;
  }

  /// @brief Destroys every entry and empties the pool.
  ///
  /// @param[in] fd driver file descriptor
  /// @param[in] heap_base device heap base the entries were carved from
  hsa_status_t Finalize(int fd, const void* heap_base) {
    hsa_status_t first_err = HSA_STATUS_SUCCESS;
    for (auto& bo_handle : entries) {
      const hsa_status_t err = DestroyBOHandle(fd, heap_base, bo_handle);
      if (err != HSA_STATUS_SUCCESS && first_err == HSA_STATUS_SUCCESS) {
        first_err = err;
      }
    }
    entries.clear();
    next = 0;
    return first_err;
  }

  /// @brief Returns a pre-allocated BO.
  BOHandle& AcquireCmdBO() {
    assert(!entries.empty());
    auto idx = next % entries.size();
    assert(entries[idx].IsValid());
    ++next;
    return entries[idx];
  }
};

/// @brief Returns the kernel descriptor @p pkt names, or nullptr when it names none.
///
/// The packet carries the handle published as HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT, which is
/// a pointer to the descriptor the loader built.
///
/// @param[in] pkt packet to read the kernel object from
static const AieKernelDescriptor* PacketDescriptor(
    const hsa_amd_aie_kernel_dispatch_packet_t* pkt) {
  return reinterpret_cast<const AieKernelDescriptor*>(
      Concat<uint64_t>(pkt->kernel_object_high, pkt->kernel_object_low));
}

/// @brief Returns whether @p desc is non-null and of the descriptor version this runtime builds.
///
/// The kernel object handle is trusted like a GPU AQL kernel_object: this version check is the only
/// check made on it, and a handle that does not name a loaded descriptor is undefined behavior.
///
/// @param[in] desc descriptor to check
static bool ValidDescriptor(const AieKernelDescriptor* desc) {
  return desc != nullptr && desc->version == kAieKernelDescriptorVersion;
}

/// @brief A device buffer allocated for one dispatch, freed when the batch completes.
struct DeviceBuffer {
  /// @brief BO backing this allocation.
  BOHandle bo;
  /// @brief Byte offset of the aligned window from the BO's base.
  size_t offset = 0;

  /// @brief Host pointer to the aligned window, which is what is written.
  void* ptr() const { return static_cast<uint8_t*>(bo.vaddr) + offset; }
  /// @brief Address the NPU sees for @ref ptr, which is what is dispatched.
  uint64_t dev_addr() const { return bo.dev_addr + offset; }
};

/// @brief Creates a device BO carved from the driver's device heap.
///
/// A dev-heap BO's VA is carved from the mapping @ref XdnaDriver::EnsureDeviceHeap has made, so
/// there is no mmap here and @ref DestroyBOHandle leaves that mapping intact.
///
/// @param[in] fd driver file descriptor
/// @param[in] heap_base device heap mapping base, for the failure-path release
/// @param[in] size bytes to allocate
/// @param[out] bo BO information; left empty unless the call succeeds
static hsa_status_t CreateDevBO(int fd, const void* heap_base, size_t size, BOHandle* bo) {
  *bo = BOHandle{};
  // The heap is a fixed reservation and this path bypasses MemoryRegion's accounting, so the
  // bound it would have applied is applied here instead.
  if (size == 0 || size > XdnaDriver::GetDevHeapByteSize()) {
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }

  amdxdna_drm_create_bo create_bo_args = {};
  create_bo_args.type = AMDXDNA_BO_DEV;
  create_bo_args.size = size;
  hsa_status_t err = xdna_ioctl(fd, DRM_IOCTL_AMDXDNA_CREATE_BO, &create_bo_args);
  if (err != HSA_STATUS_SUCCESS) {
    return err;
  }

  BOHandle tmp;
  tmp.handle = create_bo_args.handle;
  tmp.size = size;
  MAKE_NAMED_SCOPE_GUARD(tmp_guard, [&] { DestroyBOHandle(fd, heap_base, tmp); });

  amdxdna_drm_get_bo_info info;
  err = GetBOInfo(fd, tmp.handle, &info);
  if (err != HSA_STATUS_SUCCESS) {
    return err;
  }
  if (info.vaddr == 0 || info.xdna_addr == AMDXDNA_INVALID_ADDR) {
    log_warning_n(10, "AIE: the device heap gave no address the NPU can fetch from.\n");
    return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
  }
  tmp.vaddr = reinterpret_cast<void*>(info.vaddr);
  tmp.dev_addr = info.xdna_addr;

  tmp_guard.Dismiss();
  *bo = tmp;
  return HSA_STATUS_SUCCESS;
}

/// @brief Allocates @p size bytes of device memory whose device address is @p align aligned.
///
/// @ref CreateDevBO takes no alignment, so this over-allocates by @p align and rounds up. The
/// rounding is done on the device address, so the result is aligned whatever the host address is.
///
/// @param[in] fd driver file descriptor
/// @param[in] heap_base device heap mapping base
/// @param[in] size bytes needed
/// @param[in] align required alignment of the device address
/// @param[out] out the allocation; left empty unless the call succeeds
static hsa_status_t AllocAlignedDeviceBuffer(int fd, const void* heap_base, size_t size,
                                             size_t align, DeviceBuffer* out) {
  *out = DeviceBuffer{};
  if (size == 0 || align == 0) {
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }

  BOHandle bo;
  const hsa_status_t err = CreateDevBO(fd, heap_base, size + align, &bo);
  if (err != HSA_STATUS_SUCCESS) {
    return err;
  }

  const uint64_t aligned_dev_addr = AlignUp(bo.dev_addr, align);
  const size_t offset = static_cast<size_t>(aligned_dev_addr - bo.dev_addr);
  if (offset + size > bo.size) {
    // Only reachable if the allocator handed back less than was asked for.
    DestroyBOHandle(fd, heap_base, bo);
    return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
  }

  out->bo = bo;
  out->offset = offset;
  return HSA_STATUS_SUCCESS;
}

/// @brief Frees every buffer in @p buffers and empties it.
///
/// @param[in] fd driver file descriptor
/// @param[in] heap_base device heap mapping base the buffers were carved from
/// @param[in,out] buffers per-dispatch buffers to release
static void FreeDeviceBuffers(int fd, const void* heap_base, std::vector<DeviceBuffer>* buffers) {
  for (auto& buffer : *buffers) {
    if (!buffer.bo.IsValid()) continue;
    const hsa_status_t err = DestroyBOHandle(fd, heap_base, buffer.bo);
    assert(err == HSA_STATUS_SUCCESS && "Failed to free a per-dispatch control-code buffer.");
    if (err != HSA_STATUS_SUCCESS) {
      log_warning_n(10, "AIE: failed to free a per-dispatch control-code buffer.\n");
    }
  }
  buffers->clear();
}

/// @brief Metadata for a Kernel Mode Queue (KMQ).
struct KmqMetadata {
  /// @brief Hardware context the queue dispatches against.
  uint32_t hw_ctx_handle = AMDXDNA_INVALID_CTX_HANDLE;
  /// @brief DRM sync object the hardware context signals command completion on.
  uint32_t syncobj_handle = 0;
  /// @brief Core tiles per column. The driver sizes a context in tiles, so N columns are requested
  /// as N times this many.
  uint32_t num_core_rows = 0;
  /// @brief Columns the current hardware context is created with.
  uint32_t num_cols = 0;
  /// @brief Device the queue dispatches to, resolved once at creation.
  XDNADeviceType device_type = XDNADeviceType::Unknown;
  /// @brief PDIs the current hardware context has compute units configured for, indexed by CU.
  PDICache pdi_cache;
  /// @brief Value of AieAgent::pdi_release_epoch() the entries in @ref pdi_cache were added under.
  uint64_t pdi_epoch = 0;
  /// @brief Dispatch kind the current hardware context was built for.
  AieKernelKind mode = AieKernelKind::Undecided;
  /// @brief Command BO pool.
  CmdBOPool cmd_bo_pool;

  /// @brief Returns the number of core tiles a hardware context with @ref num_cols columns has.
  uint32_t NumTiles() const { return num_cols * num_core_rows; }
};

/// @brief Metadata for an AIE4 user-mode queue (UMQ): the hardware context created against the
/// queue's own AQL ring, and the mapped doorbell used to notify CERT of new work.
///
/// Unlike KMQ, there is no separate ring or per-batch driver call: the queue's ring_buf_ (the same
/// HSA-visible AQL packet ring every queue already has) is handed to the device directly as the
/// hwctx's umq_bo, and submission is a single doorbell write, the same as a GPU hardware queue.
struct UmqMetadata {
  /// @brief Hardware context the queue dispatches against.
  uint32_t hw_ctx_handle = AMDXDNA_INVALID_CTX_HANDLE;
  /// @brief Doorbell register, mapped for the lifetime of the queue.
  volatile uint32_t* doorbell = nullptr;
  /// @brief Header at the start of the queue's buffer.
  host_queue_header* header = nullptr;
};

/// @brief Flushes the CPU cache for the packet's arguments.
///
/// The sizes of the arguments are after the pointers of the arguments.
///
/// @param pkt pointer to the packet
static void FlushArguments(const hsa_amd_aie_kernel_dispatch_packet_t* pkt) {
  auto* kernarg_address = static_cast<uint64_t*>(pkt->kernarg_address);
  for (uint32_t kernarg_idx = 0; kernarg_idx < pkt->num_kernargs; ++kernarg_idx) {
    void* ptr = reinterpret_cast<void*>(kernarg_address[kernarg_idx]);
    size_t size = kernarg_address[kernarg_idx + pkt->num_kernargs];
    FlushCpuCache(ptr, 0, size);
  }
}

/// @brief Completes the first @p num_pkts packets of a batch: flushes the kernels' writes to
/// CPU-visible memory and releases each packet's completion signal.
///
/// Only call this for packets that actually executed. A refused packet, or one the device never
/// reached, must not be passed here: its completion signal has to stay untouched, since firing it
/// would tell a waiter that output exists when nothing wrote any.
///
/// Used by KMQ's synchronous completion path (SubmitCmdChain), where the device is known to be
/// done by the time the submitting ioctl returns.
///
/// @param[in] queue base of the packet ring
/// @param[in] mask ring index mask (queue size - 1)
/// @param[in] first_pkt_idx ring index of the batch's first packet
/// @param[in] num_pkts how many packets from @p first_pkt_idx completed
static void RetireCompletedPackets(hsa_amd_aie_kernel_dispatch_packet_t* queue, uint64_t mask,
                                   uint64_t first_pkt_idx, uint64_t num_pkts) {
  for (uint64_t i = 0; i < num_pkts; ++i) {
    auto* pkt = queue + ((first_pkt_idx + i) & mask);

    // Flush again after execution: the kernel's writes have to be visible before the signal that
    // announces them.
    FlushArguments(pkt);

    if (pkt->completion_signal.handle != 0) {
      core::Signal* sig = core::Signal::Convert(pkt->completion_signal);
      sig->SubRelease(1);
    }
  }
}

/// @brief Folds a buffer address into a shim DMA buffer descriptor, the scheme the NPU firmware
/// defines. This *adds* to the descriptor already in place, so it must only ever be applied to a
/// pristine copy of the control code.
///
/// @param [in,out] site Pointer to the three-dword patch site inside the control code.
/// @param [in] addr Device address to fold in.
static void PatchShimDma48(uint32_t* site, uint64_t addr) {
  uint64_t base =
      ((static_cast<uint64_t>(site[2]) & 0xFFFF) << 32) | static_cast<uint64_t>(site[1]);
  base += addr + DDR_AIE_ADDR_OFFSET;
  site[1] = static_cast<uint32_t>(base & 0xFFFFFFFC);
  site[2] = (site[2] & 0xFFFF0000) | static_cast<uint32_t>(base >> 32);
}

/// @brief aie4's wider (57-bit) equivalent of PatchShimDma48, for kShimDma57Aie4 sites. Same
/// additive contract: only ever apply to a pristine copy. The 57-bit field spans site[0]'s low 25
/// bits (high part) and site[1] (low 32 bits), matching aiebu's own read57_aie4/write57_aie4
/// (src/cpp/analyzer/transform_manager.cpp); confirmed against a real aie4 dispatch that faulted
/// (IOMMU IO_PAGE_FAULT at small near-zero addresses) when this patch was skipped, matching the
/// ELF's own small placeholder offsets left unpatched.
///
/// @param [in,out] site Pointer to the two-dword (site[0], site[1]) patch site inside the control
/// code.
/// @param [in] addr Device address to fold in.
static void PatchShimDma57Aie4(uint32_t* site, uint64_t addr) {
  // The aperture is part of the descriptor encoding, not of the device address: aie4's device
  // address is the host pointer itself (hsa_amd_pointer_info's agentBaseAddress), and the
  // descriptor still needs the aperture on top. Without it the dispatch completes but its DMA
  // misses the buffer.
  const uint64_t base =
      ((static_cast<uint64_t>(site[0]) & 0x1FFFFFF) << 32) | static_cast<uint64_t>(site[1]);
  const uint64_t sum = base + addr + DDR_AIE_ADDR_OFFSET;
  site[1] = static_cast<uint32_t>(sum & 0xFFFFFFFF);
  site[0] = (site[0] & 0xFE000000) | static_cast<uint32_t>((sum >> 32) & 0x1FFFFFF);
}

/// @brief Destroys the hardware context with the given handle.
///
/// @param[in] fd driver file descriptor
/// @param[in] hw_ctx_handle handle of the hardware context to destroy
static hsa_status_t DestroyHwCtx(int fd, uint32_t hw_ctx_handle) {
  assert(hw_ctx_handle != AMDXDNA_INVALID_CTX_HANDLE);

  amdxdna_drm_destroy_hwctx args = {};
  args.handle = hw_ctx_handle;
  return xdna_ioctl(fd, DRM_IOCTL_AMDXDNA_DESTROY_HWCTX, &args);
}

/// @brief Creates and configures a hardware context for the KMQ, and updates the KMQ metadata.
///
/// The context is given a CU configuration only if the KMQ has PDIs to configure it with. A
/// full-ELF queue never does: the driver rejects a second CONFIG_CU on the same context, so a CU
/// configuration set now could not be undone later.
///
/// @param[in] fd driver file descriptor
/// @param[in,out] kmq_metadata KMQ metadata supplying the column count and core rows, and updated
/// with the hardware context handle and syncobj handle
static hsa_status_t CreateHwCtx(int fd, KmqMetadata* kmq_metadata) {
  // Create QoS information; we don't leverage any external Qos hints.
  amdxdna_qos_info qos_info = {};
  qos_info.user_start_col = USER_START_COL_NOT_REQUESTED;

  // Create the new hardware context.
  amdxdna_drm_create_hwctx create_hwctx_args = {};
  create_hwctx_args.qos_p = reinterpret_cast<uintptr_t>(&qos_info);
  create_hwctx_args.max_opc = 0x800;
  create_hwctx_args.num_tiles = kmq_metadata->NumTiles();
  hsa_status_t err = xdna_ioctl(fd, DRM_IOCTL_AMDXDNA_CREATE_HWCTX, &create_hwctx_args);
  if (err != HSA_STATUS_SUCCESS) {
    assert(false && "Failed to create hardware context for KMQ");
    return err;
  }

  // Destroys the context unless it comes out of this function fully configured.
  MAKE_NAMED_SCOPE_GUARD(hw_ctx_guard, [&] {
    if (DestroyHwCtx(fd, create_hwctx_args.handle) != HSA_STATUS_SUCCESS) {
      // The caller is already returning the error that brought us here, so this can only be
      // reported: a context that failed to tear down stays allocated in the driver, and without
      // this nothing anywhere records that it was stranded.
      log_warning_n(10, "AIE: failed to destroy a hardware context after a failed setup.\n");
    }
  });

  if (!kmq_metadata->pdi_cache.empty()) {
    // Create hardware context configuration. The parameter ends in a cu_configs[] array, so it is
    // built in a byte buffer sized to hold the array too.
    const size_t num_cus = kmq_metadata->pdi_cache.size();
    const size_t config_cu_param_size =
        sizeof(amdxdna_hwctx_param_config_cu) + num_cus * sizeof(amdxdna_cu_config);
    std::vector<std::byte> config_cu_param_buf(config_cu_param_size);
    auto* xdna_config_cu_param =
        reinterpret_cast<amdxdna_hwctx_param_config_cu*>(config_cu_param_buf.data());

    xdna_config_cu_param->num_cus = static_cast<uint16_t>(num_cus);
    for (size_t i = 0; i < num_cus; i++) {
      xdna_config_cu_param->cu_configs[i].cu_bo = kmq_metadata->pdi_cache[i];
      xdna_config_cu_param->cu_configs[i].cu_func = default_cu_func;
    }

    // Configure the new hardware context.
    amdxdna_drm_config_hwctx config_hw_ctx_args = {};
    config_hw_ctx_args.handle = create_hwctx_args.handle;
    config_hw_ctx_args.param_type = DRM_AMDXDNA_HWCTX_CONFIG_CU;
    config_hw_ctx_args.param_val = reinterpret_cast<uint64_t>(xdna_config_cu_param);
    config_hw_ctx_args.param_val_size = static_cast<uint32_t>(config_cu_param_size);
    err = xdna_ioctl(fd, DRM_IOCTL_AMDXDNA_CONFIG_HWCTX, &config_hw_ctx_args);
    if (err != HSA_STATUS_SUCCESS) {
      assert(false && "Failed to configure hardware context for KMQ");
      return err;
    }
  }

  hw_ctx_guard.Dismiss();

  kmq_metadata->hw_ctx_handle = create_hwctx_args.handle;
  kmq_metadata->syncobj_handle = create_hwctx_args.syncobj_handle;

  return HSA_STATUS_SUCCESS;
}

/// @brief Submits a command for execution.
///
/// @param[in] fd driver file descriptor
/// @param[in] cmd_bo_handle BO handle of the command to execute
/// @param[in] bo_handles handles associated with the command
/// @param[in] hw_ctx_handle hardware context handle
/// @param[out] seq_out sequence number of the command
static hsa_status_t SubmitCommand(int fd, uint32_t cmd_bo_handle,
                                  const std::vector<uint32_t>& bo_handles, uint32_t hw_ctx_handle,
                                  uint64_t& seq_out) {
  assert(hw_ctx_handle != AMDXDNA_INVALID_CTX_HANDLE);

  amdxdna_drm_exec_cmd exec_cmd = {};
  exec_cmd.hwctx = hw_ctx_handle;
  exec_cmd.type = AMDXDNA_CMD_SUBMIT_EXEC_BUF;
  exec_cmd.cmd_handles = cmd_bo_handle;
  exec_cmd.args = reinterpret_cast<uint64_t>(bo_handles.data());
  exec_cmd.cmd_count = 1;
  exec_cmd.arg_count = static_cast<uint32_t>(bo_handles.size());
  hsa_status_t err = xdna_ioctl(fd, DRM_IOCTL_AMDXDNA_EXEC_CMD, &exec_cmd);
  if (err != HSA_STATUS_SUCCESS) {
    return err;
  }

  seq_out = exec_cmd.seq;
  return HSA_STATUS_SUCCESS;
}

/// @brief Waits for a command to finish.
///
/// @param[in] fd driver file descriptor
/// @param[in] cmd command to wait for
/// @param[in] hw_ctx_handle hardware context handle
/// @param[in] syncobj_handle DRM syncobj handle for timeline wait
/// @param[in] seq sequence number of the command
static hsa_status_t WaitCommand(int fd, ert_start_kernel_cmd* cmd, uint32_t hw_ctx_handle,
                                uint32_t syncobj_handle, uint64_t seq) {
  assert(hw_ctx_handle != AMDXDNA_INVALID_CTX_HANDLE);

  // Check command status before waiting to avoid unnecessary ioctl if the command has already
  // completed.
  auto& cmd_ref = *static_cast<volatile ert_start_kernel_cmd*>(cmd);
  switch (cmd_ref.state) {
    case ERT_CMD_STATE_NEW:
    case ERT_CMD_STATE_QUEUED:
    case ERT_CMD_STATE_RUNNING:
      // Command is still in progress, need to wait.
      break;
    case ERT_CMD_STATE_COMPLETED:
      // Command has completed, no need to wait.
      return HSA_STATUS_SUCCESS;
    default:
      // Command is in an error state.
      return HSA_STATUS_ERROR;
  }

  hsa_status_t err = HSA_STATUS_SUCCESS;
  // Prefer DRM syncobj timeline wait when available.
  if (syncobj_handle != 0) {
    drm_syncobj_timeline_wait timeline_wait = {};
    timeline_wait.handles = reinterpret_cast<uintptr_t>(&syncobj_handle);
    timeline_wait.points = reinterpret_cast<uintptr_t>(&seq);
    timeline_wait.count_handles = 1;
    timeline_wait.timeout_nsec = INT64_MAX;
    timeline_wait.flags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL | DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT;
    err = xdna_ioctl(fd, DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &timeline_wait);
  } else {
    // Fallback: XDNA-specific wait.
    amdxdna_drm_wait_cmd wait_cmd = {};
    wait_cmd.hwctx = hw_ctx_handle;
    wait_cmd.timeout = 0;  // no timeout, wait until the command finishes
    wait_cmd.seq = seq;
    err = xdna_ioctl(fd, DRM_IOCTL_AMDXDNA_WAIT_CMD, &wait_cmd);
  }
  if (err != HSA_STATUS_SUCCESS) {
    return err;
  }

  // Check if command failed.
  if (cmd_ref.state != ERT_CMD_STATE_COMPLETED) {
    return HSA_STATUS_ERROR;
  }
  return HSA_STATUS_SUCCESS;
}

/// @brief Blocks until CERT has retired the UMQ command at index @p seq, the only one in flight.
///
/// @p seq is the same absolute write-index convention CERT's own read_index/write_index already
/// use; CERT retiring the command at @p seq means its read_index becomes greater than @p seq, not
/// equal to it (see this ioctl's own kernel-side check_cmd_done()). The wait has no timeout. The
/// driver reports EAGAIN when the hardware context has no completion to wait on because it is
/// being recovered from a disconnect or reset, and reports it at once rather than blocking, so
/// this backs off for a second before retrying, as XRT does; xdna_ioctl would retry in a tight
/// loop and spin a core for as long as the recovery takes.
///
/// @param[in] fd driver file descriptor
/// @param[in] queue_metadata this queue's UMQ metadata, as created by CreateUserModeQueue
/// @param[in] seq absolute index of the command to wait for
/// @retval HSA_STATUS_SUCCESS CERT retired the command
/// @retval (other) the driver failed the wait
static hsa_status_t WaitUmqCmd(int fd, void* queue_metadata, uint64_t seq) {
  const auto* umq_metadata = static_cast<const UmqMetadata*>(queue_metadata);

  amdxdna_drm_wait_cmd args{};
  args.hwctx = umq_metadata->hw_ctx_handle;
  args.timeout = 0;
  args.seq = seq;

  while (true) {
    // CERT may already have retired it, in which case the ioctl is skipped. With only this
    // command in flight, seq + 1 is the one value read_index can hold once it has: CERT does not
    // update the 64-bit field atomically, but a torn read mixes the halves of seq and seq + 1 and
    // so can never equal seq + 1 itself, only fall back to the ioctl.
    if (atomic::Load(&umq_metadata->header->read_index, std::memory_order_acquire) == seq + 1) {
      return HSA_STATUS_SUCCESS;
    }
    if (ioctl(fd, DRM_IOCTL_AMDXDNA_WAIT_CMD, &args) == 0) {
      return HSA_STATUS_SUCCESS;
    }
    if (errno == EAGAIN) {
      os::Sleep(1000);
    } else if (errno != EINTR) {
      return xdna_errno_status(errno);
    }
  }
}

/// @brief Creates a command BO with @p declared_dwords of payload and fills in its header.
///
/// @p declared_dwords is what the command reports in its count field, and the driver reads that
/// straight back: amdxdna_cmd_get_payload() hands the chain fill path (declared_dwords - 1) dwords
/// starting at data[1], and the fill path memcpy()s all of them into the chain slot. So the whole
/// declared payload is allocated and zeroed here, including any padding a caller declares but does
/// not write otherwise the driver copies uninitialised memory to the device.
///
/// @param[in,out] kmq_metadata KMQ metadata supplying the command BO pool
/// @param[in] declared_dwords payload dwords the command reports in its count field
/// @param[in] opcode command opcode, one of the values in @ref ert_cmd_opcode
/// @param[in] cu_mask value for data[0]. The driver derives a CU index from it with ffs() - 1 and
/// rejects a command with no bit set, even on the paths that then ignore the index.
/// @param[out] cmd_bo the command BO, drawn from @p kmq_metadata's command BO pool.
/// @param[out] cmd the mapped command, header filled in and payload zeroed.
static hsa_status_t CreateCommand(KmqMetadata* kmq_metadata, uint32_t declared_dwords,
                                  uint32_t opcode, uint32_t cu_mask, BOHandle* cmd_bo,
                                  ert_start_kernel_cmd** cmd) {
  // size_t, not uint32_t: the expression is computed in 64 bits, and narrowing it here would make
  // the bound below depend on declared_dwords never being large enough to wrap.
  const size_t cmd_bytesize = sizeof(ert_start_kernel_cmd) + declared_dwords * sizeof(uint32_t);
  // count is an 11-bit field: a larger value wraps, under-sizing the chain slot the driver derives
  // from it and overflowing the chain buffer. Checked separately from the pool bound below, which
  // only coincides with it at the pool's current entry size.
  if (declared_dwords > MAX_CMD_COUNT) {
    return HSA_STATUS_ERROR_INVALID_PACKET_FORMAT;
  }
  // Pool entries are fixed-size; a command that does not fit cannot be pooled.
  if (cmd_bytesize > CmdBOPool::kEntryByteSize) {
    return HSA_STATUS_ERROR_INVALID_PACKET_FORMAT;
  }
  *cmd_bo = kmq_metadata->cmd_bo_pool.AcquireCmdBO();

  auto* new_cmd = static_cast<ert_start_kernel_cmd*>(cmd_bo->vaddr);
  memset(new_cmd, 0, cmd_bytesize);
  new_cmd->state = ERT_CMD_STATE_NEW;
  new_cmd->extra_cu_masks = 0;
  new_cmd->count = declared_dwords;
  new_cmd->opcode = opcode;
  new_cmd->data[0] = cu_mask;

  *cmd = new_cmd;
  return HSA_STATUS_SUCCESS;
}

XdnaDriver::XdnaDriver(std::string devnode_name)
    : core::Driver(core::DriverType::XDNA, std::move(devnode_name)) {}

hsa_status_t XdnaDriver::DiscoverDriver(std::unique_ptr<core::Driver>& driver) {
  for (uint32_t i = 0; i < devnode_max_minor_num; ++i) {
    auto tmp_driver = std::make_unique<XdnaDriver>(std::string(devnode_prefix) + std::to_string(i));
    if (tmp_driver->Open() == HSA_STATUS_SUCCESS) {
      // Recognize the device from sysfs alone. Discovery runs in every process that initializes
      // the runtime, most of which never use the NPU, and an idle NPU is runtime suspended. A
      // DRM_IOCTL_AMDXDNA_GET_INFO can resume it, and a resume is slow (over 100 ms where it
      // was measured), so nothing is asked of the device until an AIE agent is actually used.
      if (tmp_driver->IsSupportedDevice()) {
        // XdnaDriver supports only one XDNA device, so the first supported one is used.
        driver = std::move(tmp_driver);
        return HSA_STATUS_SUCCESS;
      } else {
        tmp_driver->Close();
      }
    }
  }

  return HSA_STATUS_ERROR;
}

uint64_t XdnaDriver::GetDevHeapByteSize() { return dev_heap_size; }

hsa_status_t XdnaDriver::Init() {
  // Whether there is a dev heap depends only on the device type; AieAgent needs to know when it
  // builds its region list. The heap itself is created on first use, see EnsureDeviceHeap().
  has_dev_heap_ = !UsesUserModeQueue();
  return HSA_STATUS_SUCCESS;
}

hsa_status_t XdnaDriver::ShutDown() {
  hsa_status_t heap_err;
  {
    std::lock_guard<std::mutex> guard(dev_heap_lock_);
    heap_err = FreeDeviceHeap();
  }
  const hsa_status_t close_err = Close();
  return (heap_err != HSA_STATUS_SUCCESS) ? heap_err : close_err;
}

hsa_status_t XdnaDriver::QueryKernelModeDriver(core::DriverQuery query) {
  switch (query) {
    case core::DriverQuery::GET_DRIVER_VERSION:
      return QueryDriverVersion();
    default:
      return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }
}

/// @brief Reads the PCI device ID from the sysfs device directory @p sysfs_device_path.
///
/// @param[in] sysfs_device_path sysfs directory holding the device's attributes
/// @param[out] device_id PCI device ID read from that directory
static hsa_status_t ReadDeviceId(const std::string& sysfs_device_path, uint16_t* device_id) {
  const std::string device_id_file = sysfs_device_path + "/device";

  // Device ID is in hex, with a "0x" prefix.
  std::ifstream is(device_id_file);
  if (!is.good() || !(is >> std::hex >> *device_id)) {
    return HSA_STATUS_ERROR;
  }
  return HSA_STATUS_SUCCESS;
}

/// @brief PCI vendor ID of AMD, the vendor of every device this driver supports.
static constexpr uint16_t kAmdPciVendorId = 0x1022;

/// @brief Reads the PCI vendor ID from the sysfs device directory @p sysfs_device_path.
///
/// @param[in] sysfs_device_path sysfs directory holding the device's attributes
/// @param[out] vendor_id PCI vendor ID read from that directory
static hsa_status_t ReadVendorId(const std::string& sysfs_device_path, uint16_t* vendor_id) {
  const std::string vendor_id_file = sysfs_device_path + "/vendor";

  // Vendor ID is in hex, with a "0x" prefix.
  std::ifstream is(vendor_id_file);
  if (!is.good() || !(is >> std::hex >> *vendor_id)) {
    return HSA_STATUS_ERROR;
  }
  return HSA_STATUS_SUCCESS;
}

/// @brief Maps a PCI device ID to its device type, or @ref XDNADeviceType::Unknown if this
/// runtime does not support it.
///
/// @param[in] device_id PCI device ID to map
static XDNADeviceType DeviceTypeOf(uint16_t device_id) {
  switch (device_id) {
    case 0x1502:
      return XDNADeviceType::Aie2;  // Phoenix (npu1, aie2)
    case 0x17f0:
      return XDNADeviceType::Aie2p;  // Strix / Strix Halo / Krackan (npu4/5/6, aie2p)
    case 0x1b0a:
    case 0x1b0c:
      return XDNADeviceType::Aie4;  // "npu3" classic (0x1b0a) / vf (0x1b0c), aie4
    case 0x17f1:
    case 0x17f3:
      // 0x17f1/0x17f3 (classic/vf) are reused across the "npu3" (rev 0x10) and npu9/10/11 (revs
      // 0x13/0x14/0x15) parts; all of them are aie4. 0x17f2 (pf) is left unmapped, same as
      // 0x1b0b: it is a management-only function, not a compute agent.
      return XDNADeviceType::Aie4;
    default:
      return XDNADeviceType::Unknown;
  }
}

/// @brief Reads the kernel driver's queue submission mode from the sysfs device directory
/// @p sysfs_device_path.
///
/// This is the same "device_type" sysfs attribute the amdxdna kernel driver exposes and the
/// xdna-driver userspace shim keys its own KMQ/UMQ device selection on.
///
/// @param[in] sysfs_device_path sysfs directory holding the device's attributes
/// @param[out] device_type one of the AMDXDNA_DEV_TYPE_* values read from that directory
static hsa_status_t ReadDeviceType(const std::string& sysfs_device_path, int* device_type) {
  const std::string device_type_file = sysfs_device_path + "/device_type";

  // device_type is decimal, unlike the hex-formatted "device" (PCI device ID) file.
  std::ifstream is(device_type_file);
  if (!is.good() || !(is >> *device_type)) {
    return HSA_STATUS_ERROR;
  }
  return HSA_STATUS_SUCCESS;
}

bool XdnaDriver::IsSupportedDevice() const {
  const std::string sysfs_device_path = std::string(sysfs_path) + "/" + devnode_name_ + "/device";

  // Accel device nodes belong to other vendors' drivers too, and a PCI device ID is unique only
  // within its vendor, so the vendor is checked as well as the device.
  uint16_t vendor_id = 0;
  if (ReadVendorId(sysfs_device_path, &vendor_id) != HSA_STATUS_SUCCESS ||
      vendor_id != kAmdPciVendorId) {
    return false;
  }

  uint16_t device_id = 0;
  if (ReadDeviceId(sysfs_device_path, &device_id) != HSA_STATUS_SUCCESS) {
    return false;
  }
  return DeviceTypeOf(device_id) != XDNADeviceType::Unknown;
}

hsa_status_t XdnaDriver::GetAieGeometry(uint16_t device_id, uint32_t* num_arrays,
                                        uint32_t* num_cus_per_array) const {
  amdxdna_drm_query_aie_metadata aie_metadata = {};
  amdxdna_drm_get_info get_info_args = {};
  get_info_args.param = DRM_AMDXDNA_QUERY_AIE_METADATA;
  get_info_args.buffer_size = sizeof(aie_metadata);
  get_info_args.buffer = reinterpret_cast<uintptr_t>(&aie_metadata);

  hsa_status_t err = xdna_ioctl(fd_, DRM_IOCTL_AMDXDNA_GET_INFO, &get_info_args);
  if (err != HSA_STATUS_SUCCESS) {
    return err;
  }

  switch (DeviceTypeOf(device_id)) {
    case XDNADeviceType::Aie2:
      // Only target N-1 columns as that is the number of shim DMAs in NPU1 devices.
      *num_arrays = aie_metadata.cols - 1;
      break;
    case XDNADeviceType::Aie2p:
    case XDNADeviceType::Aie4:
      *num_arrays = aie_metadata.cols;
      break;
    default:
      assert(false && "Unsupported XDNA device.");
      return HSA_STATUS_ERROR;
  }
  // An AIE column is the array; its core tiles are the compute units in it.
  *num_cus_per_array = aie_metadata.core.row_count;
  return HSA_STATUS_SUCCESS;
}

hsa_status_t XdnaDriver::Open() {
  const std::string devnode_path = std::string(devnodes_path) + "/" + devnode_name_;
  fd_ = open(devnode_path.c_str(), O_RDWR | O_CLOEXEC);
  if (fd_ < 0) {
    return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
  }
  return HSA_STATUS_SUCCESS;
}

hsa_status_t XdnaDriver::Close() {
  int ret(0);
  if (fd_ > 0) {
    ret = close(fd_);
    fd_ = -1;
  }
  if (ret) {
    return HSA_STATUS_ERROR;
  }
  return HSA_STATUS_SUCCESS;
}

hsa_status_t XdnaDriver::GetSystemProperties(HsaSystemProperties& sys_props) const {
  sys_props.NumNodes = 1;
  return HSA_STATUS_SUCCESS;
}

hsa_status_t XdnaDriver::GetNodeProperties(HsaNodeProperties& node_props, uint32_t node_id) const {
  // Everything here comes from sysfs, which can be read without resuming the device. The array
  // geometry (NumArrays, NumCUPerArray, NumNeuralCores) needs a query that can resume it, so it
  // is not set here; AieAgent::GetGeometry fetches it through GetAieGeometry() when first asked.
  const std::string sysfs_device_path = std::string(sysfs_path) + "/" + devnode_name_ + "/device";

  uint16_t device_id = 0;
  hsa_status_t err = ReadDeviceId(sysfs_device_path, &device_id);
  if (err != HSA_STATUS_SUCCESS) {
    assert(false && "Failed to read the XDNA device ID from sysfs.");
    return err;
  }
  // Record it on the node: it is what identifies the device to anything holding the agent, and
  // the dispatch path derives the device type from it rather than re-reading sysfs.
  node_props.DeviceId = device_id;

  // Fill in node properties that depend on device type.
  std::fill_n(node_props.AMDName, HSA_PUBLIC_NAME_SIZE, 0);
  std::string_view name;
  switch (DeviceTypeOf(device_id)) {
    case XDNADeviceType::Aie2:
      name = "aie2";
      break;
    case XDNADeviceType::Aie2p:
      name = "aie2p";
      break;
    case XDNADeviceType::Aie4:
      name = "aie4";
      break;
    default:
      assert(false && "Unsupported XDNA device.");
      return HSA_STATUS_ERROR;
  }
  assert(name.size() < HSA_PUBLIC_NAME_SIZE);
  std::copy(name.begin(), name.end(), node_props.AMDName);

  // Read device name from sysfs.
  {
    const std::string device_name_file = sysfs_device_path + "/vbnv";
    std::ifstream is(device_name_file);
    if (!is.good()) {
      assert(false && "Device file name not found in sysfs.");
      return HSA_STATUS_ERROR;
    }
    std::array<char, HSA_PUBLIC_NAME_SIZE> device_name = {};
    if (!is.getline(device_name.data(), device_name.size() - 1)) {
      assert(false && "Failed to read device name from sysfs.");
      return HSA_STATUS_ERROR;
    }
    // Convert device name from ASCII to UTF-16 for MarketingName.
    std::copy(device_name.begin(), device_name.end(), node_props.MarketingName);
  }

  /// @todo XDNA driver currently only supports single-node AIE
  /// devices over PCIe. Update this once we can get topology
  /// information dynamically from the sysfs.
  node_props.NumIOLinks = 0;

  return HSA_STATUS_SUCCESS;
}

hsa_status_t XdnaDriver::GetEdgeProperties(std::vector<HsaIoLinkProperties>& io_link_props,
                                           uint32_t node_id) const {
  return HSA_STATUS_SUCCESS;
}

hsa_status_t XdnaDriver::GetMemoryProperties(uint32_t node_id,
                                             std::vector<HsaMemoryProperties>& mem_props) const {
  return HSA_STATUS_SUCCESS;
}

hsa_status_t XdnaDriver::GetCacheProperties(uint32_t node_id, uint32_t processor_id,
                                            std::vector<HsaCacheProperties>& cache_props) const {
  // AIE currently has no caches.
  return HSA_STATUS_ERROR_INVALID_CACHE;
}

hsa_status_t XdnaDriver::AllocateMemory(const core::MemoryRegion& mem_region,
                                        core::MemoryRegion::AllocateFlags alloc_flags, size_t size,
                                        uint32_t node_id, core::DriverMemoryHandle* handle) {
  const MemoryRegion& m_region = static_cast<const MemoryRegion&>(mem_region);

  if (!m_region.IsSystem()) {
    return HSA_STATUS_ERROR_INVALID_REGION;
  }

  amdxdna_drm_create_bo create_bo_args = {};
  create_bo_args.size = size;
  const bool use_bo_share = !m_region.IsDeviceSVM();
  if (use_bo_share) {
    create_bo_args.type = AMDXDNA_BO_SHARE;
  } else {
    create_bo_args.type = AMDXDNA_BO_DEV;
    // BO_DEV allocations are carved out of the dev heap.
    const hsa_status_t heap_err = EnsureDeviceHeap();
    if (heap_err != HSA_STATUS_SUCCESS) {
      return heap_err;
    }
  }

  hsa_status_t err = xdna_ioctl(fd_, DRM_IOCTL_AMDXDNA_CREATE_BO, &create_bo_args);
  if (err != HSA_STATUS_SUCCESS) {
    return err;
  }

  BOHandle bo_handle;
  bo_handle.handle = create_bo_args.handle;
  bo_handle.size = size;

  // Close the BO in case of error.
  MAKE_NAMED_SCOPE_GUARD(bo_guard, [&] { DestroyBOHandle(fd_, dev_heap_vaddr, bo_handle); });

  amdxdna_drm_get_bo_info get_bo_info_args;
  err = GetBOInfo(fd_, create_bo_args.handle, &get_bo_info_args);
  if (err != HSA_STATUS_SUCCESS) {
    return err;
  }

  if (use_bo_share) {
    if (alloc_flags & core::MemoryRegion::AllocateMemoryOnly) {
      bo_handle.vaddr = nullptr;
    } else {
      bo_handle.vaddr =
          mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, get_bo_info_args.map_offset);
      if (bo_handle.vaddr == MAP_FAILED) {
        // bo_guard must not try to unmap MAP_FAILED.
        bo_handle.vaddr = nullptr;
        return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
      }
    }
  } else {
    /// This is dev heap and is already mapped: EnsureDeviceHeap() ran above.
    bo_handle.vaddr = reinterpret_cast<void*>(get_bo_info_args.vaddr);
  }

  bo_guard.Dismiss();

  // The handle word is the driver-native BO id. vaddr is the allocation's real VA (the VA for dev
  // heap BOs, the mmap'd VA for share BOs). It is nullptr only for AllocateMemoryOnly SHARE BOs.
  // FreeMemory decides whether to unmap by the VA itself (dev heap range vs. an owned mmap), so no
  // ownership flag is carried. Export-only fields stay at defaults.
  handle->handle = bo_handle.handle;
  handle->vaddr = bo_handle.vaddr;
  handle->size = size;
  handle->owner = this;
  handle->owns_allocation = true;

  return HSA_STATUS_SUCCESS;
}

hsa_status_t XdnaDriver::FreeMemory(const core::DriverMemoryHandle& handle) {
  if (handle.handle == AMDXDNA_INVALID_BO_HANDLE) {
    return HSA_STATUS_ERROR_INVALID_ALLOCATION;
  }

  BOHandle bo_handle;
  bo_handle.handle = static_cast<uint32_t>(handle.handle);
  bo_handle.size = handle.size;
  bo_handle.vaddr = handle.vaddr;

  return DestroyBOHandle(fd_, dev_heap_vaddr, bo_handle);
}

hsa_status_t XdnaDriver::QueryPointerInfo(const void* /*ptr*/, const core::MemoryRegion* region,
                                          core::MemoryRegion::AllocateFlags alloc_flags,
                                          const core::DriverMemoryHandle* handle,
                                          HsaPointerInfo* info) const {
  if (region == nullptr || handle == nullptr || handle->vaddr == nullptr) {
    return HSA_STATUS_ERROR_INVALID_ALLOCATION;
  }

  amdxdna_drm_get_bo_info bo_info;
  const hsa_status_t err = GetBOInfo(fd_, static_cast<uint32_t>(handle->handle), &bo_info);
  if (err != HSA_STATUS_SUCCESS) {
    return err;
  }

  HsaMemFlags mem_flags = static_cast<const MemoryRegion*>(region)->mem_flags();
  mem_flags.ui32.ExecuteAccess = !!(alloc_flags & core::MemoryRegion::AllocateExecutable);
  mem_flags.ui32.Contiguous = !!(alloc_flags & core::MemoryRegion::AllocateContiguous);
  mem_flags.ui32.NonPaged = !!(alloc_flags & core::MemoryRegion::AllocateNonPaged);

  *info = {};
  info->Type = HSA_POINTER_ALLOCATED;
  info->Node = region->owner()->node_id();
  info->MemFlags = mem_flags;
  info->CPUAddress = handle->vaddr;
  // A BO with no device address is reached through the host page tables, at its host address.
  info->GPUAddress = (bo_info.xdna_addr != AMDXDNA_INVALID_ADDR)
      ? bo_info.xdna_addr
      : reinterpret_cast<uint64_t>(handle->vaddr);
  info->SizeInBytes = handle->size;
  // Only the owning agent can access the BO.
  info->NMappedNodes = 1;
  info->MappedNodes = &info->Node;
  return HSA_STATUS_SUCCESS;
}

hsa_status_t XdnaDriver::CreateQueue(uint32_t node_id, HSA_QUEUE_TYPE type, uint32_t queue_pct,
                                     HSA::hsa_amd_queue_priority_internal_t priority,
                                     uint32_t sdma_engine_id, void* queue_addr,
                                     uint64_t queue_size_bytes, uint64_t queue_metadata_size_bytes,
                                     HsaEvent* event, HsaQueueResource& queue_resource) const {
  // Driver doesn't support user-mode queues.
  return static_cast<hsa_status_t>(HSA_STATUS_ERROR_NOT_SUPPORTED);
}

hsa_status_t XdnaDriver::UpdateQueue(HSA_QUEUEID queue_id, uint32_t queue_pct,
                                     HSA::hsa_amd_queue_priority_internal_t priority,
                                     void* queue_addr, uint64_t queue_size, HsaEvent* event) const {
  // Driver doesn't support queue updates.
  return HSA_STATUS_ERROR_INVALID_QUEUE;
}

hsa_status_t XdnaDriver::DestroyQueue(HSA_QUEUEID queue_id) const {
  // Driver doesn't support user-mode queues.
  return static_cast<hsa_status_t>(HSA_STATUS_ERROR_NOT_SUPPORTED);
}

hsa_status_t XdnaDriver::CreateKernelModeQueue(size_t queue_size, uint32_t num_cols,
                                               uint32_t num_core_rows, uint16_t device_id,
                                               void** queue_metadata) const {
  // A queue with no packet slots would give the pool no entries, and an empty pool cannot hand
  // one out.
  if (queue_size == 0) {
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }

  // The kernel driver requires the client's dev heap to exist before it creates a hardware
  // context, and the command BO pool below allocates from it.
  hsa_status_t err = EnsureDeviceHeap();
  if (err != HSA_STATUS_SUCCESS) {
    return err;
  }

  auto kmq_metadata = std::make_unique<KmqMetadata>();
  kmq_metadata->num_cols = num_cols;
  kmq_metadata->num_core_rows = num_core_rows;
  kmq_metadata->device_type = DeviceTypeOf(device_id);
  err = CreateHwCtx(fd_, kmq_metadata.get());
  if (err != HSA_STATUS_SUCCESS) {
    return err;
  }
  // Destroys the hardware context if pool pre-allocation fails; dismissed once the queue is fully
  // constructed. Initialize cleans up its own entries, so there is no partial pool to unwind here.
  MAKE_NAMED_SCOPE_GUARD(kmq_metadata_guard, [&] {
    if (DestroyHwCtx(fd_, kmq_metadata->hw_ctx_handle) != HSA_STATUS_SUCCESS) {
      log_warning_n(10,
                    "AIE: failed to destroy a hardware context while unwinding queue "
                    "creation.\n");
    }
  });

  // A full queue needs one entry per packet plus one for the chain wrapper; the pool is sized to
  // twice the queue so a batch never laps itself.
  err = kmq_metadata->cmd_bo_pool.Initialize(fd_, dev_heap_vaddr, 2 * queue_size);
  if (err != HSA_STATUS_SUCCESS) {
    return err;
  }

  kmq_metadata_guard.Dismiss();
  *queue_metadata = kmq_metadata.release();
  return HSA_STATUS_SUCCESS;
}

hsa_status_t XdnaDriver::DestroyKernelModeQueue(void* queue_metadata) const {
  if (queue_metadata == nullptr) {
    return HSA_STATUS_ERROR_INVALID_QUEUE;
  }

  // Take ownership first: the caller drops its pointer either way, so a bail-out below would leak
  // the metadata and its command BOs. A queue whose context creation failed has no context to
  // destroy, but still has a pool.
  std::unique_ptr<KmqMetadata> kmq_metadata;
  kmq_metadata.reset(static_cast<KmqMetadata*>(queue_metadata));

  // Keeps the first failure to report after the hardware context has still been given a chance to
  // tear down.
  const hsa_status_t first_err = kmq_metadata->cmd_bo_pool.Finalize(fd_, dev_heap_vaddr);

  // Destroy hardware context associated with the queue.
  if (kmq_metadata->hw_ctx_handle != AMDXDNA_INVALID_CTX_HANDLE) {
    const hsa_status_t err = DestroyHwCtx(fd_, kmq_metadata->hw_ctx_handle);
    if (err != HSA_STATUS_SUCCESS) {
      return err;
    }
    kmq_metadata->hw_ctx_handle = AMDXDNA_INVALID_CTX_HANDLE;
    kmq_metadata->syncobj_handle = 0;
  }

  return first_err;
}

bool XdnaDriver::UsesUserModeQueue() const {
  const std::string sysfs_device_path = std::string(sysfs_path) + "/" + devnode_name_ + "/device";
  int device_type = AMDXDNA_DEV_TYPE_KMQ;
  if (ReadDeviceType(sysfs_device_path, &device_type) != HSA_STATUS_SUCCESS) {
    assert(false && "Failed to read the XDNA device_type from sysfs.");
    return false;
  }
  return device_type == AMDXDNA_DEV_TYPE_UMQ;
}

hsa_status_t XdnaDriver::CreateUserModeQueue(void* ring_buf, const core::Agent& agent,
                                             uint32_t num_cols, uint32_t num_core_rows,
                                             void** queue_metadata,
                                             volatile uint32_t** doorbell) const {
  // Unlike KMQ, UMQ has no separate ring: the queue's own HSA-visible AQL packet ring (ring_buf,
  // same allocation every AIE queue already has) is handed to the device directly as the hwctx's
  // umq_bo. CERT reads packets out of it in place, the same way a GPU hardware queue's ring is
  // read directly by the command processor.
  uint32_t ring_bo_handle = 0;
  hsa_status_t err = ResolveBOHandle(ring_buf, agent, &ring_bo_handle, nullptr, nullptr);
  if (err != HSA_STATUS_SUCCESS) {
    return err;
  }

  // CERT reads its read/write indices and the packet ring's address from the header opening the
  // buffer. Under PASID/SVA the device walks the submitting process's own page tables, so the
  // address CERT dereferences is this process's own -- no separate device-address translation,
  // unlike a blob placed into the CODE_AGENT segment (e.g.
  // AieKernelDescriptor::static_ctrl_code_dev_addr).
  auto* header = static_cast<host_queue_header*>(ring_buf);
  header->version.major = HOST_QUEUE_MAJOR_VERSION;
  header->version.minor = HOST_QUEUE_MINOR_VERSION;
  header->capacity = UmqMaxCmds();
  header->data_address =
      reinterpret_cast<uint64_t>(static_cast<uint8_t*>(ring_buf) + sizeof(host_queue_header));

  amdxdna_qos_info qos_info = {};
  qos_info.user_start_col = USER_START_COL_NOT_REQUESTED;

  amdxdna_drm_create_hwctx create_hwctx_args = {};
  create_hwctx_args.qos_p = reinterpret_cast<uintptr_t>(&qos_info);
  create_hwctx_args.umq_bo = ring_bo_handle;
  create_hwctx_args.max_opc = 0x800;
  create_hwctx_args.num_tiles = num_cols * num_core_rows;
  err = xdna_ioctl(fd_, DRM_IOCTL_AMDXDNA_CREATE_HWCTX, &create_hwctx_args);
  if (err != HSA_STATUS_SUCCESS) {
    // This call always supplies a nonzero num_tiles and a valid umq_bo handle, ruling out every
    // other EINVAL the driver's hwctx-create path can return. What is left is its umq_bo size
    // check, which fails this way when kernel-mode submission needs a driver-owned packet ring
    // this (user-mode-sized) umq_bo does not have.
    if (err == HSA_STATUS_ERROR_INVALID_ARGUMENT) {
      log_warning_n(10,
                    "AIE: failed to create a hardware context for a UMQ queue (errno=%d: %s). "
                    "This usually means the device is in kernel-mode submission; AIE4 user-mode "
                    "dispatch needs the device's kernel_mode_submission debugfs setting at 0.\n",
                    errno, strerror(errno));
    } else {
      log_warning_n(10, "AIE: failed to create a hardware context for a UMQ queue (errno=%d: %s).\n",
                    errno, strerror(errno));
    }
    return err;
  }
  MAKE_NAMED_SCOPE_GUARD(hwctx_guard, [&] {
    if (DestroyHwCtx(fd_, create_hwctx_args.handle) != HSA_STATUS_SUCCESS) {
      log_warning_n(10, "AIE: failed to destroy a hardware context after a failed UMQ setup.\n");
    }
  });

  volatile uint32_t* doorbell_ptr = nullptr;
  if (create_hwctx_args.umq_doorbell != AMDXDNA_INVALID_DOORBELL_OFFSET) {
    void* mem = mmap(nullptr, sizeof(uint32_t), PROT_WRITE, MAP_SHARED, fd_,
                     create_hwctx_args.umq_doorbell);
    if (mem == MAP_FAILED) {
      return HSA_STATUS_ERROR;
    }
    doorbell_ptr = reinterpret_cast<volatile uint32_t*>(mem);
  }

  auto umq_metadata = std::make_unique<UmqMetadata>();
  umq_metadata->hw_ctx_handle = create_hwctx_args.handle;
  umq_metadata->doorbell = doorbell_ptr;
  umq_metadata->header = header;

  hwctx_guard.Dismiss();
  *queue_metadata = umq_metadata.release();
  *doorbell = doorbell_ptr;
  return HSA_STATUS_SUCCESS;
}

hsa_status_t XdnaDriver::DestroyUserModeQueue(void* queue_metadata) const {
  if (queue_metadata == nullptr) {
    return HSA_STATUS_ERROR_INVALID_QUEUE;
  }

  std::unique_ptr<UmqMetadata> umq_metadata;
  umq_metadata.reset(static_cast<UmqMetadata*>(queue_metadata));

  if (umq_metadata->doorbell != nullptr) {
    munmap(const_cast<uint32_t*>(umq_metadata->doorbell), sizeof(uint32_t));
    umq_metadata->doorbell = nullptr;
  }

  hsa_status_t err = HSA_STATUS_SUCCESS;
  if (umq_metadata->hw_ctx_handle != AMDXDNA_INVALID_CTX_HANDLE) {
    err = DestroyHwCtx(fd_, umq_metadata->hw_ctx_handle);
    umq_metadata->hw_ctx_handle = AMDXDNA_INVALID_CTX_HANDLE;
  }
  return err;
}

/// @brief Prepares a UMQ packet for CERT to execute.
///
/// hsa_amd_aie_kernel_dispatch_packet_t is laid over CERT's own struct host_queue_packet /
/// exec_buf: its reserved fields are the ones CERT reads, and the application's fields sit where
/// CERT does not look. This fills in CERT's fields. kernel_object is the one field both use: the
/// application writes a host AieKernelDescriptor* (the same handle KMQ dispatch resolves it as)
/// where CERT reads the control code's address (exec_buf's dpu_control_code_host_addr_low/high).
/// CERT does not patch argument addresses into that control code itself (confirmed on real
/// hardware: it faults on the IOMMU at the ELF's small placeholder offsets if nothing else patches
/// them first), so this allocates a fresh per-dispatch copy of the packet's kernel's pristine
/// control code, folds that dispatch's kernarg addresses into it (exactly like
/// @ref SubmitCmdChain's full-ELF path does for aie2p), and overwrites kernel_object with the
/// copy's address -- never the shared pristine one.
///
/// Unlike @ref SubmitCmdChain, this never touches the device: there is no per-batch driver call
/// for UMQ, so the caller still owns publishing the new write index and ringing the doorbell.
///
/// The opcode, the reserved fields CERT reads and the kernel arguments are the application's to
/// get right, and are not checked here.
///
/// @param[in,out] pkt the packet, in the queue's ring; reserved2 and kernel_object_low/high are
/// modified
/// @param[in] agent agent that owns the queue
/// @param[out] ctrl_copy_out the per-dispatch control-code copy's address, on success; the
/// caller's to free once CERT is confirmed done with this packet
/// @retval HSA_STATUS_ERROR_INVALID_PACKET_FORMAT the packet's kernel_object names no loaded
/// kernel
/// @retval HSA_STATUS_ERROR_OUT_OF_RESOURCES the per-dispatch control-code copy could not be
/// allocated
static hsa_status_t TranslateUmqPacket(hsa_amd_aie_kernel_dispatch_packet_t& pkt,
                                       const core::Agent& agent, void** ctrl_copy_out) {
  // Alignment for a per-dispatch control-code copy; no hardware requirement is known to need more
  // than this (also used for the kernel's one static pristine copy; see executable.cpp).
  constexpr size_t kCtrlCodeCopyAlign = 64;

  const auto& aie_agent = static_cast<const AieAgent&>(agent);

  const uint64_t kernel_object =
      (static_cast<uint64_t>(pkt.kernel_object_high) << 32) | pkt.kernel_object_low;
  const auto* desc = reinterpret_cast<const AieKernelDescriptor*>(kernel_object);

  // Unlike the rest of this packet, kernel_object is not trusted blindly: a packet built by
  // hand (or a confused caller) can carry one that names nothing the loader ever published, and
  // dereferencing it would be undefined behavior rather than a clean, reportable failure. Mirrors
  // the KMQ dispatch path's own ValidDescriptor check, including its error code: KMQ's
  // ValidateBatchPacket reports an unresolvable kernel object as a malformed packet, not a bad
  // code object, since from the queue's point of view that's what it is.
  if (!ValidDescriptor(desc)) {
    return HSA_STATUS_ERROR_INVALID_PACKET_FORMAT;
  }

  void* ctrl_copy = aie_agent.system_allocator()(desc->static_ctrl_code_size, kCtrlCodeCopyAlign,
                                                 core::MemoryRegion::AllocateNoFlags);
  if (ctrl_copy == nullptr) {
    return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
  }
  std::memcpy(ctrl_copy, reinterpret_cast<const void*>(desc->static_ctrl_code_dev_addr),
              desc->static_ctrl_code_size);

  const auto* kernarg_address = static_cast<const uint64_t*>(pkt.kernarg_address);
  for (uint32_t arg = 0; arg < desc->arg_sites.size(); ++arg) {
    for (const aie_elf::PatchSite& site : desc->arg_sites[arg]) {
      PatchShimDma57Aie4(
          reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(ctrl_copy) + site.offset),
          kernarg_address[arg] + site.addend);
    }
  }

  // CERT's own fields, the only ones the runtime fills in here. The rest already hold what CERT
  // expects, as the application must leave them: the header and opcode (type 0, opcode EXEC_BUF,
  // chain_flag LAST_CMD -- every packet is its own chain; the header's barrier/fence-scope bits
  // land in CERT's reserved byte, which it ignores), count (the exec_buf's size), and zero for the
  // remaining reserved fields -- notably no argument list, as with XRT, since arguments are patched
  // into the control code above instead. A non-zero args_len would make CERT read 3 KiB from
  // args_host_addr (stalling rather than failing the packet on an unmapped page there) and add its
  // values to the argument buffer descriptors (APPLY_OFFSET_57).
  //
  // CERT writes the packet's return code -- a 32-bit store (measured) -- to completion_signal's own
  // address: an ert_cmd_state in its low 4 bits, COMPLETED or, for a failure, ERROR with the error
  // code above it. SubmitUmqPackets reads this back once read_index passes the packet.
  auto& cert = reinterpret_cast<host_queue_packet&>(pkt);
  cert.completion_signal = reinterpret_cast<uint64_t>(&cert.completion_signal);
  const uint64_t ctrl_code_addr = reinterpret_cast<uint64_t>(ctrl_copy);
  cert.exec_buf.dpu_control_code_host_addr_low = static_cast<uint32_t>(ctrl_code_addr & 0xFFFFFFFF);
  cert.exec_buf.dpu_control_code_host_addr_high = static_cast<uint32_t>(ctrl_code_addr >> 32);

  *ctrl_copy_out = ctrl_copy;
  return HSA_STATUS_SUCCESS;
}

hsa_status_t XdnaDriver::SubmitUmqPackets(hsa_amd_aie_kernel_dispatch_packet_t* ring,
                                          uint32_t ring_capacity, void* queue_metadata,
                                          volatile uint32_t* doorbell, uint64_t first_pkt_idx,
                                          uint64_t num_pkts, const core::Agent& agent,
                                          uint64_t* num_completed) const {
  *num_completed = 0;

  const auto& aie_agent = static_cast<const AieAgent&>(agent);
  host_queue_header* header = static_cast<UmqMetadata*>(queue_metadata)->header;

  // Frees whatever copies are still non-null on any return, from either loop below: a translate
  // failure leaves copies only for the packets translated so far; once the doorbell is rung, every
  // packet is handed to CERT, so a wait failure leaves copies for every later packet too (already
  // rung but not yet reached). Never dismissed -- each entry is nulled as it is freed in the wait
  // loop, so running the guard again on a normal return is a no-op.
  std::vector<void*> ctrl_copies(num_pkts);
  MAKE_NAMED_SCOPE_GUARD(ctrl_copies_guard, [&] {
    for (void* ctrl_copy : ctrl_copies) {
      if (ctrl_copy != nullptr) {
        aie_agent.system_deallocator()(ctrl_copy);
      }
    }
  });

  // CERT does not act on write_index until the doorbell is rung below, so nothing reaches it yet.
  // Each packet gets its own control-code copy, since concurrent dispatches of the same kernel must
  // not share one.
  for (uint64_t i = 0; i < num_pkts; ++i) {
    const uint64_t idx = first_pkt_idx + i;
    hsa_amd_aie_kernel_dispatch_packet_t& pkt = ring[idx % ring_capacity];

    const hsa_status_t translate_err = TranslateUmqPacket(pkt, agent, &ctrl_copies[i]);
    if (translate_err != HSA_STATUS_SUCCESS) {
      return translate_err;
    }
  }

  // CERT's own write_index is a monotonic count of readied packets, i.e., one past the last one in
  // this batch. Nothing reads write_index until the doorbell is rung below, so one store with the
  // batch's final value does the same job as storing it once per packet. Each packet is its own
  // singleton chain, so chain_flag stays 0, which the application's opcode already leaves it at
  // (see HOST_QUEUE_PACKET_EXEC_BUF).
  atomic::Store(&header->write_index, first_pkt_idx + num_pkts, std::memory_order_release);
  store_fence();
  // Hardware doorbell supports AQL semantics, the same as a GPU queue: the value rung is the
  // index of the last readied packet, not a count, so one ring covers the whole batch.
  *doorbell = static_cast<uint32_t>(first_pkt_idx + num_pkts - 1);

  for (uint64_t i = 0; i < num_pkts; ++i) {
    const uint64_t idx = first_pkt_idx + i;
    hsa_amd_aie_kernel_dispatch_packet_t& pkt = ring[idx % ring_capacity];

    // Block until CERT actually retires this packet -- submission is synchronous on the calling
    // thread here, same as KMQ's per-batch ioctl (which blocks inside the kernel driver instead of
    // here, but the caller-visible contract is identical). A failed wait stops the batch the same
    // way a rejected packet does.
    const hsa_status_t wait_err = WaitUmqCmd(fd_, queue_metadata, idx);
    // Freed here either way: CERT may still be running the packet against this copy if the wait
    // itself failed, but that only happens on a real driver/hardware error (not the EAGAIN/EINTR
    // retries inside it), which already leaves the queue unusable, so this is freed rather than
    // leaked.
    aie_agent.system_deallocator()(ctrl_copies[i]);
    ctrl_copies[i] = nullptr;
    if (wait_err != HSA_STATUS_SUCCESS) {
      return wait_err;
    }
    // Retired is not the same as succeeded: a failed packet is retired too, so its return code
    // decides. A failed packet is not retired here, so its completion signal is never decremented.
    const auto& cert = reinterpret_cast<const host_queue_packet&>(pkt);
    const uint32_t return_code =
        *reinterpret_cast<const volatile uint32_t*>(&cert.completion_signal);
    if ((return_code & 0xF) != ERT_CMD_STATE_COMPLETED) {
      return HSA_STATUS_ERROR;
    }
    // Release the completion signal directly.
    if (pkt.completion_signal.handle != 0) {
      core::Signal::Convert(pkt.completion_signal)->SubRelease(1);
    }
    *num_completed = i + 1;
  }

  return HSA_STATUS_SUCCESS;
}

hsa_status_t XdnaDriver::SetQueueCUMask(HSA_QUEUEID queue_id, uint32_t cu_mask_count,
                                        uint32_t* queue_cu_mask) const {
  // AIE doesn't support queue CU masks.
  return HSA_STATUS_ERROR_INVALID_QUEUE;
}

hsa_status_t XdnaDriver::AllocQueueGWS(HSA_QUEUEID queue_id, uint32_t num_gws,
                                       uint32_t* first_gws) const {
  // AIE doesn't support GWS.
  return HSA_STATUS_ERROR_INVALID_QUEUE;
}

hsa_status_t XdnaDriver::ExportMemoryHandle(const core::Agent& agent,
                                            const core::DriverMemoryHandle& handle,
                                            core::ShareType type, void* export_handle) {
  (void)agent;
  if (export_handle == nullptr) return HSA_STATUS_ERROR_INVALID_ARGUMENT;

  switch (type) {
    case core::ShareType::DMABUF_FD: {
      if (handle.handle == AMDXDNA_INVALID_BO_HANDLE) {
        return HSA_STATUS_ERROR_INVALID_ALLOCATION;
      }

      drm_prime_handle export_params = {};
      export_params.handle = handle.handle;
      export_params.flags = DRM_RDWR;
      export_params.fd = -1;
      hsa_status_t err = xdna_ioctl(fd_, DRM_IOCTL_PRIME_HANDLE_TO_FD, &export_params);
      if (err != HSA_STATUS_SUCCESS) {
        return err;
      }

      *static_cast<int*>(export_handle) = export_params.fd;
      return HSA_STATUS_SUCCESS;
    }
    case core::ShareType::FABRIC_HANDLE:
      return HSA_STATUS_ERROR;
    default:
      return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }
}

hsa_status_t XdnaDriver::ImportMemoryHandle(const core::Agent& agent,
                                            core::DriverMemoryHandle* handle, core::ShareType type,
                                            void* import_handle, void* mem) {
  (void)agent;
  (void)mem;
  if (handle == nullptr || import_handle == nullptr) return HSA_STATUS_ERROR_INVALID_ARGUMENT;

  switch (type) {
    case core::ShareType::DMABUF_FD: {
      const auto* source = static_cast<const core::DriverMemoryHandle*>(import_handle);

      const int dmabuf_fd = source->dmabuf_fd;

      drm_prime_handle import_params = {};
      import_params.handle = AMDXDNA_INVALID_BO_HANDLE;
      import_params.fd = dmabuf_fd;
      hsa_status_t err = xdna_ioctl(fd_, DRM_IOCTL_PRIME_FD_TO_HANDLE, &import_params);
      if (err != HSA_STATUS_SUCCESS) {
        return err;
      }

      *handle = core::DriverMemoryHandle{import_params.handle};
      handle->owner = this;

      // A drm_file holds at most one GEM handle per object, so importing an allocation this
      // driver already owns hands back the owner's own handle instead of creating one, and
      // releasing that in DestroyMemoryHandle would destroy the allocation.
      handle->owns_allocation = (source->owner != this) ||
          (source->handle != static_cast<uint64_t>(import_params.handle));

      // Establish the size from the dma-buf.
      struct stat dmabuf_stat = {};
      if (fstat(dmabuf_fd, &dmabuf_stat) != 0) {
        const hsa_status_t rollback_err = DestroyMemoryHandle(handle);
        assert(rollback_err == HSA_STATUS_SUCCESS && "Failed to release the imported BO.");
        (void)rollback_err;
        return HSA_STATUS_ERROR_INVALID_ALLOCATION;
      }
      handle->size = static_cast<size_t>(dmabuf_stat.st_size);

      return HSA_STATUS_SUCCESS;
    }
    case core::ShareType::FABRIC_HANDLE:
      return HSA_STATUS_ERROR;
    default:
      return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }
}

hsa_status_t XdnaDriver::Map(const core::DriverMemoryHandle& handle, void* mem, size_t offset,
                             size_t size, hsa_access_permission_t perms, uint32_t node_id) {
  (void)node_id;
  // Get fd associated with the handle.
  drm_prime_handle params = {};
  params.handle = handle.handle;
  params.fd = -1;
  hsa_status_t err = xdna_ioctl(fd_, DRM_IOCTL_PRIME_HANDLE_TO_FD, &params);
  if (err != HSA_STATUS_SUCCESS) {
    return err;
  }

  // Change permissions.
  void* mapped_ptr =
      mmap(mem, size, PermissionsToMmapFlags(perms), MAP_FIXED | MAP_SHARED, params.fd, offset);
  close(params.fd);
  if (mapped_ptr == MAP_FAILED) {
    return HSA_STATUS_ERROR;
  }

  return HSA_STATUS_SUCCESS;
}

hsa_status_t XdnaDriver::Unmap(const core::DriverMemoryHandle& handle, void* mem, size_t offset,
                               size_t size, uint32_t node_id) {
  (void)node_id;
  // Map placed the BO at a VA the caller reserved, and the NPU shares the host's page tables, so
  // that mapping is also every other agent's view of the range. Put the range back to a bare
  // reservation instead of unmapping it: a hole would let an unrelated mmap claim the range before
  // hsa_amd_vmem_address_free releases it.
  if (!os::UncommitMemory(mem, size)) {
    return HSA_STATUS_ERROR;
  }

  return HSA_STATUS_SUCCESS;
}

hsa_status_t XdnaDriver::CreateShareableHandle(core::DriverMemoryHandle* handle,
                                               const core::Agent& agent, uint64_t* offset) {
  (void)agent;

  // On input, handle is the allocation handle whose native id is the BO handle (see
  // AllocateMemory).
  const auto bo_handle = static_cast<uint32_t>(handle->handle);
  if (bo_handle == AMDXDNA_INVALID_BO_HANDLE) {
    return HSA_STATUS_ERROR_INVALID_ALLOCATION;
  }

  // Get offset.
  amdxdna_drm_get_bo_info get_bo_info_args;
  hsa_status_t err = GetBOInfo(fd_, bo_handle, &get_bo_info_args);
  if (err != HSA_STATUS_SUCCESS) {
    return err;
  }

  // Get fd associated with the handle.
  drm_prime_handle params = {};
  params.handle = bo_handle;
  params.flags = DRM_RDWR;
  params.fd = -1;
  err = xdna_ioctl(fd_, DRM_IOCTL_PRIME_HANDLE_TO_FD, &params);
  if (err != HSA_STATUS_SUCCESS) {
    return err;
  }

  // handle->handle and handle->size carry over from allocation
  handle->dmabuf_fd = params.fd;
  handle->mmap_offset = get_bo_info_args.map_offset;

  *offset = 0;

  return HSA_STATUS_SUCCESS;
}

hsa_status_t XdnaDriver::DestroyMemoryHandle(core::DriverMemoryHandle* handle) {
  // Attempt every release even if an earlier one fails, and clear the handle either way: a
  // handle left holding an fd that was already closed would close it a second time, by which
  // point the descriptor may name something else entirely.
  hsa_status_t err = HSA_STATUS_SUCCESS;

  // Close the dmabuf_fd.
  if (handle->dmabuf_fd >= 0 && close(handle->dmabuf_fd) != 0) {
    err = HSA_STATUS_ERROR;
  }

  // Close the BO handle, unless there is none or it is borrowed from the handle that owns it,
  // which ImportMemoryHandle decided when it created this one.
  if (handle->owns_allocation &&
      static_cast<uint32_t>(handle->handle) != AMDXDNA_INVALID_BO_HANDLE) {
    drm_gem_close close_params = {};
    close_params.handle = handle->handle;
    hsa_status_t ioctl_err = xdna_ioctl(fd_, DRM_IOCTL_GEM_CLOSE, &close_params);
    if (ioctl_err != HSA_STATUS_SUCCESS) {
      err = ioctl_err;
    }
  }
  *handle = {};

  return err;
}

hsa_status_t XdnaDriver::QueryDriverVersion() {
  amdxdna_drm_query_aie_version aie_version = {};
  amdxdna_drm_get_info args{DRM_AMDXDNA_QUERY_AIE_VERSION, sizeof(aie_version),
                            reinterpret_cast<uintptr_t>(&aie_version)};

  hsa_status_t err = xdna_ioctl(fd_, DRM_IOCTL_AMDXDNA_GET_INFO, &args);
  if (err != HSA_STATUS_SUCCESS) {
    return err;
  }

  version_.KernelInterfaceMajorVersion = aie_version.major;
  version_.KernelInterfaceMinorVersion = aie_version.minor;

  return HSA_STATUS_SUCCESS;
}

hsa_status_t XdnaDriver::EnsureDeviceHeap() const {
  std::lock_guard<std::mutex> guard(dev_heap_lock_);
  if (dev_heap_ready_) {
    return HSA_STATUS_SUCCESS;
  }
  const hsa_status_t err = InitDeviceHeap();
  if (err == HSA_STATUS_SUCCESS) {
    dev_heap_ready_ = true;
  }
  return err;
}

hsa_status_t XdnaDriver::InitDeviceHeap() const {
  // UMQ (AIE4) devices have no dev heap (see HasDevHeap); leave dev_heap_bo/dev_heap_vaddr unset.
  if (!has_dev_heap_) {
    return HSA_STATUS_SUCCESS;
  }

  amdxdna_drm_create_bo create_bo_args = {};
  create_bo_args.size = dev_heap_size;
  create_bo_args.type = AMDXDNA_BO_DEV_HEAP;
  hsa_status_t err = xdna_ioctl(fd_, DRM_IOCTL_AMDXDNA_CREATE_BO, &create_bo_args);
  if (err != HSA_STATUS_SUCCESS) {
    return err;
  }
  dev_heap_bo = create_bo_args.handle;

  // Unmap memory and close the dev heap BO in case of error.
  MAKE_NAMED_SCOPE_GUARD(dev_heap_guard, [&] { FreeDeviceHeap(); });

  amdxdna_drm_get_bo_info get_bo_info_args;
  err = GetBOInfo(fd_, dev_heap_bo, &get_bo_info_args);
  if (err != HSA_STATUS_SUCCESS) {
    return err;
  }

  // ReserveMemory over-allocates, aligns, and trims the slack, leaving exactly one
  // dev_heap_size mapping to own.
  void* heap = os::ReserveMemory(nullptr, dev_heap_size, dev_heap_alignment, os::MEM_PROT_NONE);
  if (heap == nullptr) {
    return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
  }

  if (!os::MapMemory(heap, dev_heap_size, os::MEM_PROT_RW, fd_, get_bo_info_args.map_offset)) {
    os::ReleaseMemory(heap, dev_heap_size);
    return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
  }
  dev_heap_vaddr = heap;

  dev_heap_guard.Dismiss();

  return HSA_STATUS_SUCCESS;
}

hsa_status_t XdnaDriver::FreeDeviceHeap() const {
  dev_heap_ready_ = false;
  if (dev_heap_bo == AMDXDNA_INVALID_BO_HANDLE) {
    return HSA_STATUS_SUCCESS;
  }

  // Unmap dev heap.
  hsa_status_t munmap_err = HSA_STATUS_SUCCESS;
  if (dev_heap_vaddr != nullptr && !os::ReleaseMemory(dev_heap_vaddr, dev_heap_size)) {
    munmap_err = HSA_STATUS_ERROR;
    assert(false && "Failed to unmap device heap BO.");
  }

  // dev_heap_vaddr is deliberately left set: DestroyBOHandle uses IsDevHeapVA() to
  // recognize dev heap allocations that carve their VA out of the heap and must not be
  // unmapped. Clearing it here would make a dev heap freed after teardown munmap a VA
  // range that has since been recycled. InitDeviceHeap() overwrites it on re-init.

  // Close the BO.
  drm_gem_close close_bo_args = {};
  close_bo_args.handle = dev_heap_bo;
  hsa_status_t ioctl_err = xdna_ioctl(fd_, DRM_IOCTL_GEM_CLOSE, &close_bo_args);
  assert(ioctl_err == HSA_STATUS_SUCCESS && "Failed to destroy device heap BO handle.");
  if (ioctl_err != HSA_STATUS_SUCCESS) {
    return ioctl_err;
  }

  dev_heap_bo = AMDXDNA_INVALID_BO_HANDLE;

  return munmap_err;
}

/// @brief Builds an ERT_START_CU command for a PDI + instruction sequence packet.
///
/// The instruction sequence and the PDI come from the packet's kernel descriptor, where the
/// loader placed them; the packet carries only the handle and the arguments. Both blobs are
/// immutable and were flushed from the CPU cache at load, so neither is flushed here.
///
/// @param[in] pkt packet to build the command from
/// @param[in] desc the packet's kernel descriptor, already validated by the caller as a PDI +
/// instruction sequence kernel
/// @param[in] agent agent that owns the queue
/// @param[in,out] kmq_metadata KMQ metadata supplying the command BO pool and the PDI cache
/// @param[in,out] bo_handles list the packet's BOs are appended to
/// @param[out] reconfigure set when the packet introduced a PDI the hardware context lacks
/// @param[out] cmd_bo the command BO, drawn from @p kmq_metadata's command BO pool.
/// @param[out] arg_cnt number of argument dwords the driver will see, which determines how many of
/// these commands fit in one chain.
static hsa_status_t BuildPdiInstsCommand(const hsa_amd_aie_kernel_dispatch_packet_t* pkt,
                                         const AieKernelDescriptor& desc, const core::Agent& agent,
                                         KmqMetadata* kmq_metadata,
                                         std::vector<uint32_t>* bo_handles, bool* reconfigure,
                                         BOHandle* cmd_bo, uint32_t* arg_cnt) {
  // Determine if the PDI is cached, if not it will be added to the PDI cache and the hardware
  // context will be reconfigured.
  auto cached_pdi_index = kmq_metadata->pdi_cache.GetIndex(desc.pdi_bo_handle);
  if (cached_pdi_index == PDICache::NotFound) {
    const hsa_status_t cache_err =
        kmq_metadata->pdi_cache.SetNext(desc.pdi_bo_handle, cached_pdi_index);
    if (cache_err != HSA_STATUS_SUCCESS) {
      log_warning_n(10, "AIE: no free compute unit for a new PDI; a queue can hold at most 32.\n");
      return cache_err;
    }
    *reconfigure = true;
  }

  void* insts_addr = desc.insts_bo_va;
  bo_handles->push_back(desc.insts_bo_handle);

  hsa_status_t err = AddKernargBOs(pkt, agent, bo_handles);
  if (err != HSA_STATUS_SUCCESS) {
    return err;
  }

  const uint32_t cmd_dwords = (1 +  // CU mask
                               2 +  // txn opcode
                               3 +  // instruction sequence (address lo/hi + size)
                               2 * pkt->num_kernargs);  // arguments (address lo/hi)
  ert_start_kernel_cmd* cmd = nullptr;
  err = CreateCommand(kmq_metadata, cmd_dwords + CMD_COUNT_SIZE_INCREASE, ERT_START_CU,
                      1u << cached_pdi_index, cmd_bo, &cmd);
  if (err != HSA_STATUS_SUCCESS) {
    return err;
  }

  cmd->data[1] = 0x3;  // txn opcode
  cmd->data[2] = 0x0;  // txn opcode
  cmd->data[3] = (DEV_ADDR_BASE |
                  (reinterpret_cast<uintptr_t>(insts_addr) &
                   DEV_ADDR_OFFSET_MASK));              // instruction sequence address (lo)
  cmd->data[4] = 0x0;                                   // instruction sequence address (hi)
  cmd->data[5] = (desc.insts_size / sizeof(uint32_t));  // instruction sequence dword count
  // On this path the hardware patches the arguments into the instruction sequence itself, so
  // their addresses go in the command's register map.
  const auto* kernarg_address = static_cast<const uint64_t*>(pkt->kernarg_address);
  for (uint32_t kernarg_idx = 0; kernarg_idx < pkt->num_kernargs; ++kernarg_idx) {
    const auto kernarg = kernarg_address[kernarg_idx];
    cmd->data[6 + 2 * kernarg_idx] = (kernarg & 0xFFFFFFFF);  // argument address (lo)
    cmd->data[6 + 2 * kernarg_idx + 1] = (kernarg >> 32);     // argument address (hi)
  }

  // The driver reads count - 1 - extra_cu_masks dwords of payload into the chain slot.
  *arg_cnt = cmd->count - 1;
  return HSA_STATUS_SUCCESS;
}

/// @brief Builds an ERT_START_NPU_PREEMPT_ELF command for a full-ELF packet.
///
/// Copies the kernel's control code into a fresh device buffer, patches this dispatch's argument
/// addresses into the copy, and points the command at it. Every packet needs its
/// own copy: @ref PatchShimDma48 adds to the buffer descriptor already in place, so
/// patching a shared buffer would accumulate, and two packets of one kernel with different
/// arguments would both run with whichever was patched last.
///
/// The loader has already written the PDI addresses into the control code; the PDI BOs are still
/// listed so the driver keeps them resident for the dispatch.
///
/// @param[in] fd driver file descriptor
/// @param[in] heap_base device heap mapping base, for the control-code allocation
/// @param[in] pkt packet to build the command from
/// @param[in] desc the packet's kernel descriptor, already validated by the caller as a full-ELF
/// kernel
/// @param[in] agent agent that owns the queue
/// @param[in,out] kmq_metadata KMQ metadata supplying the command BO pool
/// @param[in,out] bo_handles list the packet's BOs are appended to
/// @param[in,out] ctrl_buffers per-submission list this dispatch's control-code buffer is
/// appended to; the caller frees them once the batch is done with them
/// @param[out] cmd_bo the command BO, drawn from @p kmq_metadata's command BO pool.
/// @param[out] arg_cnt number of argument dwords the driver will see.
static hsa_status_t BuildFullElfCommand(int fd, const void* heap_base,
                                        const hsa_amd_aie_kernel_dispatch_packet_t* pkt,
                                        const AieKernelDescriptor& desc, const core::Agent& agent,
                                        KmqMetadata* kmq_metadata,
                                        std::vector<uint32_t>* bo_handles,
                                        std::vector<DeviceBuffer>* ctrl_buffers, BOHandle* cmd_bo,
                                        uint32_t* arg_cnt) {
  // The arguments are patched into the control code rather than passed to the hardware, so
  // nothing downstream would notice a short list: the dispatch would run with the ELF's
  // placeholder addresses.
  if (pkt->num_kernargs != desc.arg_sites.size()) {
    log_warning_n(10, "AIE: the packet's kernarg count does not match the kernel's.\n");
    return HSA_STATUS_ERROR_INVALID_PACKET_FORMAT;
  }

  // This path only ever runs through a KMQ hardware context, which aie4 (UMQ-only) never creates;
  // the loader has already refused to load a kernel here whose control code is not the single
  // ctrltext buffer this function's PatchShimDma48 patches (aie4's multi-page, ctrldata-bearing
  // shape is patched a different way entirely, by TranslateUmqPacket's PatchShimDma57Aie4).
  const std::vector<uint8_t>& ctrl_code = desc.pages[0].ctrltext;

  // Resolves the argument BOs and bounds-checks the kernarg buffer, which the patch loop below
  // relies on. The argument BOs are not part of the command but must stay resident for the
  // dispatch.
  hsa_status_t err = AddKernargBOs(pkt, agent, bo_handles);
  if (err != HSA_STATUS_SUCCESS) {
    return err;
  }

  // Measured on aie2p: the dispatch only completes when the control code's device address is
  // 16 KiB aligned, which is what CTRL_CODE_DEV_ADDR_ALIGNMENT asks of the allocation.
  DeviceBuffer ctrl;
  err = AllocAlignedDeviceBuffer(fd, heap_base, ctrl_code.size(), CTRL_CODE_DEV_ADDR_ALIGNMENT,
                                 &ctrl);
  if (err != HSA_STATUS_SUCCESS) {
    return err;
  }
  // Recorded before anything else can fail, so the caller's cleanup owns it from here on.
  ctrl_buffers->push_back(ctrl);

  // Always start from the descriptor's control code, since the argument patches are additive. The
  // loader has already written the PDI addresses into it.
  std::memcpy(ctrl.ptr(), ctrl_code.data(), ctrl_code.size());

  const auto* kernarg_address = static_cast<const uint64_t*>(pkt->kernarg_address);
  for (size_t arg = 0; arg < desc.arg_sites.size(); ++arg) {
    for (const aie_elf::PatchSite& site : desc.arg_sites[arg]) {
      PatchShimDma48(reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(ctrl.ptr()) + site.offset),
                     kernarg_address[arg] + site.addend);
    }
  }
  FlushCpuCache(ctrl.ptr(), 0, ctrl_code.size());

  bo_handles->push_back(ctrl.bo.handle);
  // The PDIs are reached only through the addresses written into the control code above, so the
  // command still has to list them for the driver to keep them resident. The loader refuses a
  // full-ELF kernel that loads no PDI, so there is always at least one.
  bo_handles->insert(bo_handles->end(), desc.pdi_bo_handles.begin(), desc.pdi_bo_handles.end());
  // External variables are also reached only through the control code. The host writes them
  // between dispatches, so they are flushed like the arguments.
  for (const auto& var : desc.external_variables) {
    FlushCpuCache(var.va, 0, var.size);
    bo_handles->push_back(var.bo_handle);
  }

  const uint32_t cmd_dwords = 1 +  // CU mask
      sizeof(ert_npu_preempt_data) / sizeof(uint32_t) + ELF_CMD_ARG_DWORDS;
  ert_start_kernel_cmd* cmd = nullptr;
  // The ELF fill path ignores the CU mask, but the driver still derives a CU index from it before
  // dispatching and rejects the command if no bit is set.
  err = CreateCommand(kmq_metadata, cmd_dwords, ERT_START_NPU_PREEMPT_ELF, 0x1, cmd_bo, &cmd);
  if (err != HSA_STATUS_SUCCESS) {
    return err;
  }

  // The payload starts after the CU mask, which is data[0]; that puts it at byte offset 8 in a
  // page-aligned command BO, so the 64-bit fields below are aligned.
  auto* npu = reinterpret_cast<ert_npu_preempt_data*>(&cmd->data[1]);
  npu->instruction_buffer = ctrl.dev_addr();
  npu->instruction_buffer_size = static_cast<uint32_t>(ctrl_code.size());
  // The save and restore buffers and the property count are left zero. This design has no
  // preemption sections, and aie2p firmware accepts null preemption buffers.
  //
  // A zeroed 64-bit kernel opcode follows. The driver never copies it - it writes its own TXN
  // constant into the chain slot instead - so there is nothing for this code to fill in, but the
  // space has to be there because the driver sizes its chain-buffer bound check from it.

  // Not cmd->count - 1, which is what the PDI + instruction sequence path reports. The ELF fill
  // path writes a fixed-size slot and does not copy the declared payload, so the slot does not
  // grow with the ert_npu_preempt_data above. See ChainSlotBytesize.
  *arg_cnt = ELF_CMD_ARG_DWORDS;
  return HSA_STATUS_SUCCESS;
}

/// @brief Returns a name for an @ref ert_cmd_state value, for diagnostics.
///
/// @param[in] state command state to name
static const char* ErtStateName(uint32_t state) {
  switch (state) {
    case ERT_CMD_STATE_INVALID:
      return "invalid";
    case ERT_CMD_STATE_NEW:
      return "new";
    case ERT_CMD_STATE_QUEUED:
      return "queued";
    case ERT_CMD_STATE_RUNNING:
      return "running";
    case ERT_CMD_STATE_COMPLETED:
      return "completed";
    case ERT_CMD_STATE_ERROR:
      return "error";
    case ERT_CMD_STATE_ABORT:
      return "abort";
    case ERT_CMD_STATE_SUBMITTED:
      return "submitted";
    case ERT_CMD_STATE_TIMEOUT:
      return "timeout";
    case ERT_CMD_STATE_NORESPONSE:
      return "no response";
    default:
      return "unrecognised";
  }
}

/// @brief Reports which command in a failed chain went wrong.
///
/// The firmware records how far it got in the chain itself. Without this a failed chain is only
/// a status code: the caller cannot tell whether the first command was malformed, whether the chain
/// was too long, or whether one dispatch in the middle timed out.
///
/// @param[in] chain_cmd the chain command itself, read through volatile because the firmware
/// writes it while the host is blocked
/// @param[in] error_index the device's failing-command index, already read from the chain payload
/// @param[in] submit_index the device's last-submitted-command index
/// @param[in] cmd_bos the commands the chain named, indexed by the device's error index
/// @param[in] num_commands number of commands in @p cmd_bos
static void LogChainFailure(const volatile ert_start_kernel_cmd* chain_cmd, uint32_t error_index,
                            uint32_t submit_index, const BOHandle* cmd_bos, size_t num_commands) {
  // error_index comes from the device, so it is only trustworthy as an index once it has been
  // checked against the chain this code built. Both indices stay zero if the firmware failed
  // before it got as far as recording them, so they are reported as its claim, not as fact.
  // The firmware updates the chain command's state but not each sub-command's, so a
  // sub-command that never ran still reads 'new'.
  const char* failed_state = "unavailable";
  if (error_index < num_commands) {
    failed_state = ErtStateName(
        static_cast<volatile ert_start_kernel_cmd*>(cmd_bos[error_index].vaddr)->state);
  }

  log_warning_n(10,
                "AIE command chain of %zu failed: chain state '%s', device reports last submitted "
                "command %u and failing command %u (state '%s').\n",
                num_commands, ErtStateName(chain_cmd->state), submit_index, error_index,
                failed_state);
}

/// @brief Submits @p num_commands commands as one chain (or directly, if there is only one) and
/// waits for them to complete.
///
/// @param[in] fd driver file descriptor
/// @param[in] cmd_bos commands to submit
/// @param[in] num_commands number of commands in @p cmd_bos. Must be greater than 0.
/// @param[in] bo_handles BOs the commands reference, which the driver keeps resident
/// @param[in,out] kmq_metadata KMQ metadata supplying the hardware context, syncobj and, for a
/// chain, the command BO pool the wrapper is drawn from
/// @param[out] num_completed how many of @p cmd_bos ran to completion. @p num_commands on success.
/// On failure this is how far the device got: the caller owes those commands' packets their
/// completion signals, and owes the rest nothing, because they never executed. Only a chain can
/// report a partial count -- a lone command either completed or did not.
static hsa_status_t SubmitAndWaitChain(int fd, const BOHandle* cmd_bos, size_t num_commands,
                                       const std::vector<uint32_t>& bo_handles,
                                       KmqMetadata* kmq_metadata, size_t* num_completed) {
  *num_completed = 0;

  // A lone command is submitted directly; several are wrapped in one ERT_CMD_CHAIN command that
  // names them all. Either way one BO is submitted and waited on, and chain_cmd records which of
  // the two shapes it is so a failure can be reported against the right layout.
  const BOHandle* submit_bo = &cmd_bos[0];
  ert_start_kernel_cmd* chain_cmd = nullptr;

  if (num_commands > 1) {
    const size_t cmd_chain_data_bytesize = num_commands * sizeof(uint64_t);
    const size_t cmd_data_bytesize = sizeof(ert_cmd_chain_data) + cmd_chain_data_bytesize;
    const size_t cmd_bytesize = sizeof(ert_start_kernel_cmd) + cmd_data_bytesize;
    // MAX_CHAIN_CMDBUF_SIZE is the driver's real chain-buffer ceiling; it is smaller than
    // CmdBOPool::kEntryByteSize (which is sized for the largest non-chained command), so it, not
    // the pool entry size, is the bound to enforce here.
    if (cmd_bytesize > MAX_CHAIN_CMDBUF_SIZE) {
      assert(false && "Command chain BO does not fit in a pooled entry.");
      return HSA_STATUS_ERROR_INVALID_PACKET_FORMAT;
    }
    BOHandle& cmd_bo_handle = kmq_metadata->cmd_bo_pool.AcquireCmdBO();

    chain_cmd = static_cast<ert_start_kernel_cmd*>(cmd_bo_handle.vaddr);
    memset(chain_cmd, 0, cmd_bytesize);
    chain_cmd->state = ERT_CMD_STATE_NEW;
    chain_cmd->count = static_cast<uint32_t>(cmd_data_bytesize / sizeof(uint32_t));
    chain_cmd->opcode = ERT_CMD_CHAIN;
    auto* cmd_chain = reinterpret_cast<ert_cmd_chain_data*>(chain_cmd->data);
    cmd_chain->command_count = static_cast<uint32_t>(num_commands);
    for (size_t i = 0; i < num_commands; i++) {
      cmd_chain->data[i] = cmd_bos[i].handle;
    }
    submit_bo = &cmd_bo_handle;
  }

  uint64_t seq = 0;
  hsa_status_t status =
      SubmitCommand(fd, submit_bo->handle, bo_handles, kmq_metadata->hw_ctx_handle, seq);
  if (status != HSA_STATUS_SUCCESS) {
    log_warning_n(10, "AIE: failed to submit a command to the device.\n");
    return status;
  }

  status = WaitCommand(fd, static_cast<ert_start_kernel_cmd*>(submit_bo->vaddr),
                       kmq_metadata->hw_ctx_handle, kmq_metadata->syncobj_handle, seq);
  if (status != HSA_STATUS_SUCCESS) {
    // Re-read through volatile: the firmware writes these while the wait above is blocked.
    if (chain_cmd != nullptr) {
      auto* chain = reinterpret_cast<volatile ert_cmd_chain_data*>(chain_cmd->data);
      // Read once: these are device-written, and the count below has to agree with what is logged.
      const uint32_t error_index = chain->error_index;
      const uint32_t submit_index = chain->submit_index;
      LogChainFailure(static_cast<volatile ert_start_kernel_cmd*>(submit_bo->vaddr), error_index,
                      submit_index, cmd_bos, num_commands);
      // The firmware runs a chain in order and stops at error_index, so everything below that
      // index completed. Treated as a count only when the device's own index is in range; zero
      // means either the first command failed or the firmware never got as far as recording an
      // index, and those are indistinguishable. Both resolve to "assume nothing completed",
      // which is the safe direction: a signal withheld from a packet that did run is a hang the
      // error callback still reports, while a signal fired for a packet that did not run hands
      // the application uninitialised output as if it were a result.
      if (error_index > 0 && error_index < num_commands) {
        *num_completed = error_index;
      }
    } else {
      log_warning_n(
          10, "AIE command failed: state '%s'.\n",
          ErtStateName(static_cast<volatile ert_start_kernel_cmd*>(submit_bo->vaddr)->state));
    }

    return status;
  }

  *num_completed = num_commands;
  return HSA_STATUS_SUCCESS;
}

/// @brief Destroys the queue's current hardware context, if any, and creates a fresh one with
/// @p num_cols columns from @p kmq_metadata's present configuration (mode, PDI cache).
///
/// The caller decides whether a rebuild is needed and prepares @p kmq_metadata for it, e.g. by
/// truncating the PDI cache for a full-ELF context.
///
/// @note This is safe because command chains are synchronous: nothing is in flight on the context
/// when it is destroyed. An asynchronous model would need to define how a context is torn down
/// while work is running on it.
///
/// @param[in] fd driver file descriptor
/// @param[in,out] kmq_metadata KMQ metadata to rebuild the hardware context for. Its column count
/// is @p num_cols only if the rebuild succeeds.
/// @param[in] num_cols columns to give the new hardware context
static hsa_status_t RebuildHwContext(int fd, KmqMetadata* kmq_metadata, uint32_t num_cols) {
  if (kmq_metadata->hw_ctx_handle != AMDXDNA_INVALID_CTX_HANDLE) {
    const hsa_status_t err = DestroyHwCtx(fd, kmq_metadata->hw_ctx_handle);
    if (err != HSA_STATUS_SUCCESS) {
      assert(false && "Failed to destroy hardware context for queue.");
      return err;
    }
    kmq_metadata->hw_ctx_handle = AMDXDNA_INVALID_CTX_HANDLE;
    kmq_metadata->syncobj_handle = 0;
  }

  // CreateHwCtx sizes the context from the metadata, so the count goes in first. A failure
  // restores the old count, so that one failed grow does not make every later batch in this mode
  // request the larger context again.
  const uint32_t prev_num_cols = kmq_metadata->num_cols;
  kmq_metadata->num_cols = num_cols;
  const hsa_status_t err = CreateHwCtx(fd, kmq_metadata);
  if (err != HSA_STATUS_SUCCESS) {
    kmq_metadata->num_cols = prev_num_cols;
    assert(false && "Failed to configure hardware context for queue.");
    return err;
  }
  return HSA_STATUS_SUCCESS;
}

/// @brief Submits already-built commands, split into chains the driver's 4 KiB chain buffer can
/// hold, and retires whatever executed.
///
/// Shared by both dispatch kinds, once the batch's commands are built and its hardware context is
/// ready.
///
/// @param[in] fd driver file descriptor
/// @param[in,out] cmd_bo_handles commands to submit, one per packet in submission order
/// @param[in] cmd_arg_cnts argument dword count per command, parallel to @p cmd_bo_handles
/// @param[in,out] bo_handles BOs the commands reference; deduplicated in place before submission
/// @param[in,out] kmq_metadata KMQ metadata supplying the hardware context and syncobj
/// @param[in] queue base of the packet ring
/// @param[in] mask ring index mask (queue size - 1)
/// @param[in] first_pkt_idx ring index of the batch's first packet
/// @param[in] num_pkts number of packets in the batch
/// @param[out] num_completed how many packets executed and had their completion signals released
static hsa_status_t SubmitBatchInChunks(int fd, std::vector<BOHandle>* cmd_bo_handles,
                                        const std::vector<uint32_t>& cmd_arg_cnts,
                                        std::vector<uint32_t>* bo_handles,
                                        KmqMetadata* kmq_metadata,
                                        hsa_amd_aie_kernel_dispatch_packet_t* queue, uint64_t mask,
                                        uint64_t first_pkt_idx, uint64_t num_pkts,
                                        uint64_t* num_completed) {
  // Remove duplicate BOs, since the driver reports an error if the same BO is provided multiple
  // times.
  std::sort(bo_handles->begin(), bo_handles->end());
  bo_handles->erase(std::unique(bo_handles->begin(), bo_handles->end()), bo_handles->end());

  // Flush cache for the arguments.
  for (uint64_t i = 0; i < num_pkts; ++i) {
    const auto pkt_idx = (first_pkt_idx + i) & mask;
    auto* pkt = queue + pkt_idx;
    FlushArguments(pkt);
  }

  // Split into chains the driver's 4 KiB chain buffer can hold. The driver rejects an oversized
  // chain outright, so the split has to happen here; the commands are independent, so submitting
  // them as several chains back to back is equivalent to one long chain.
  size_t chunk_start = 0;
  while (chunk_start < cmd_bo_handles->size()) {
    // Every command in a chain shares one buffer, so take commands until the next one would not
    // fit.
    size_t chunk_len = 0;
    uint32_t chunk_bytesize = 0;
    for (size_t i = chunk_start; i < cmd_bo_handles->size(); ++i) {
      const uint32_t slot_bytesize = ChainSlotBytesize(cmd_arg_cnts[i]);
      if (chunk_bytesize + slot_bytesize > MAX_CHAIN_CMDBUF_SIZE) break;
      chunk_bytesize += slot_bytesize;
      ++chunk_len;
    }
    if (chunk_len == 0) {
      // This command does not fit in a chain buffer on its own. Submit it by itself anyway:
      // SubmitAndWaitChain sends a lone command directly, with no chain wrapper, so the 4 KiB
      // chain buffer is not involved and the budget above does not apply to it.
      chunk_len = 1;
    }

    size_t chunk_completed = 0;
    const hsa_status_t status = SubmitAndWaitChain(fd, &(*cmd_bo_handles)[chunk_start], chunk_len,
                                                   *bo_handles, kmq_metadata, &chunk_completed);
    if (status != HSA_STATUS_SUCCESS) {
      // Commands map one-to-one onto packets in submission order, so everything before this chunk
      // ran, plus however far into it the device got. Those packets executed and wrote their
      // output; retiring them here is what keeps a waiter on an earlier packet of a partially
      // failed batch from blocking forever. The rest never ran and get nothing.
      *num_completed = chunk_start + chunk_completed;
      RetireCompletedPackets(queue, mask, first_pkt_idx, *num_completed);
      return status;
    }

    chunk_start += chunk_len;
  }

  *num_completed = num_pkts;
  RetireCompletedPackets(queue, mask, first_pkt_idx, num_pkts);

  return HSA_STATUS_SUCCESS;
}

/// @brief Returns how many columns the hardware context needs to run a batch.
///
/// Within one mode the context never shrinks, since the PDIs earlier batches cached stay
/// configured on it and still have to fit. A mode switch drops them, so it starts from the batch
/// alone.
///
/// @param[in] kmq_metadata KMQ metadata holding the current context's column count
/// @param[in] mode_changed whether the batch switches the queue to the other dispatch kind
/// @param[in] batch_num_cols the most columns any kernel in the batch declares
static uint32_t RequiredNumCols(const KmqMetadata& kmq_metadata, bool mode_changed,
                                uint32_t batch_num_cols) {
  return std::max(mode_changed ? 0u : kmq_metadata.num_cols, batch_num_cols);
}

/// @brief Checks that @p pkt is a KMQ packet whose kernel descriptor is valid and of kind @p mode.
///
/// @param[in] pkt packet to validate
/// @param[in] mode kind the batch has committed to; @p pkt must name a kernel object of this kind
/// @param[out] desc @p pkt's kernel descriptor, set on success
static hsa_status_t ValidateBatchPacket(const hsa_amd_aie_kernel_dispatch_packet_t* pkt,
                                        AieKernelKind mode, const AieKernelDescriptor** desc) {
  // The first packet fixed the batch's mode and the rest must agree. Checking here rather than in
  // a separate pass walks the ring once; a refusal discards whatever the earlier packets built.
  if (static_cast<hsa_amd_aie_packet_opcode_t>(pkt->opcode) != HSA_AMD_AIE_PACKET_OPCODE_KMQ) {
    return HSA_STATUS_ERROR_INVALID_PACKET_FORMAT;
  }
  // Resolved once here and handed to the builder, which trusts it.
  const AieKernelDescriptor* pkt_desc = PacketDescriptor(pkt);
  if (!ValidDescriptor(pkt_desc) || pkt_desc->kind != mode) {
    log_warning_n(10,
                  "AIE batch cannot mix full-ELF and PDI dispatches; submit each mode as its "
                  "own batch.\n");
    return HSA_STATUS_ERROR_INVALID_PACKET_FORMAT;
  }
  *desc = pkt_desc;
  return HSA_STATUS_SUCCESS;
}

/// @brief Builds and submits a batch of full-ELF packets. See @ref XdnaDriver::SubmitCmdChain.
///
/// @param[in] fd driver file descriptor
/// @param[in] dev_heap_vaddr base of the mapped device heap, for control-code buffer allocation
/// @param[in] queue base of the packet ring
/// @param[in] mask ring index mask (queue size - 1)
/// @param[in] first_pkt_idx ring index of the batch's first packet
/// @param[in] num_pkts number of packets in the batch
/// @param[in] agent agent that owns the queue
/// @param[in,out] kmq_metadata KMQ metadata; updated if the hardware context is rebuilt
/// @param[out] num_completed how many packets executed and had their completion signals released
static hsa_status_t SubmitFullElfChain(int fd, void* dev_heap_vaddr,
                                       hsa_amd_aie_kernel_dispatch_packet_t* queue, uint64_t mask,
                                       uint64_t first_pkt_idx, uint64_t num_pkts,
                                       const core::Agent& agent, KmqMetadata* kmq_metadata,
                                       uint64_t* num_completed) {
  // Full ELF is an aie2p feature. Only checked when a context is about to be built for it; a
  // queue that already has a full-ELF context passed this check then.
  const bool mode_changed = (kmq_metadata->mode != AieKernelKind::FullElf);
  const bool no_context = (kmq_metadata->hw_ctx_handle == AMDXDNA_INVALID_CTX_HANDLE);
  if ((mode_changed || no_context) && kmq_metadata->device_type != XDNADeviceType::Aie2p) {
    return HSA_STATUS_ERROR_INVALID_PACKET_FORMAT;
  }

  // Control-code buffers this batch's packets are dispatched from, one per packet. They must
  // outlive the dispatch, so they are freed when this function returns, after the chain has
  // completed or on an early return.
  std::vector<DeviceBuffer> ctrl_buffers;
  ctrl_buffers.reserve(num_pkts);
  MAKE_SCOPE_GUARD([&] { FreeDeviceBuffers(fd, dev_heap_vaddr, &ctrl_buffers); });

  // BOs per packet: the control code, each PDI (usually one), one per kernarg and one per external
  // variable. Five per packet covers a two-argument kernel with a scratchpad; this is a capacity
  // hint, not a bound.
  std::vector<uint32_t> bo_handles;
  bo_handles.reserve(num_pkts * 5);

  // Commands to be submitted, and how many argument dwords each occupies in a chain slot.
  std::vector<BOHandle> cmd_bo_handles;
  std::vector<uint32_t> cmd_arg_cnts;
  cmd_bo_handles.reserve(num_pkts);
  cmd_arg_cnts.reserve(num_pkts);

  // The most columns any packet's kernel declares; the context has to have at least that many.
  uint32_t batch_num_cols = 0;

  for (uint64_t i = 0; i < num_pkts; ++i) {
    auto* pkt = queue + ((first_pkt_idx + i) & mask);

    const AieKernelDescriptor* desc = nullptr;
    hsa_status_t err = ValidateBatchPacket(pkt, AieKernelKind::FullElf, &desc);
    if (err != HSA_STATUS_SUCCESS) return err;
    batch_num_cols = std::max(batch_num_cols, desc->num_cols);

    BOHandle cmd_bo_handle;
    uint32_t arg_cnt = 0;
    err = BuildFullElfCommand(fd, dev_heap_vaddr, pkt, *desc, agent, kmq_metadata, &bo_handles,
                              &ctrl_buffers, &cmd_bo_handle, &arg_cnt);
    if (err != HSA_STATUS_SUCCESS) return err;

    cmd_bo_handles.push_back(cmd_bo_handle);
    cmd_arg_cnts.push_back(arg_cnt);
  }

  // Rebuild the hardware context when the dispatch mode changed, the context has fewer columns
  // than a kernel in the batch needs, or the queue has no context. Undecided counts as a mode
  // change, so a queue's first batch always rebuilds.
  const uint32_t num_cols = RequiredNumCols(*kmq_metadata, mode_changed, batch_num_cols);
  if (mode_changed || no_context || num_cols > kmq_metadata->num_cols) {
    // A full-ELF context must carry no CU configuration, and CreateHwCtx derives that from the
    // PDI cache, so the cache is dropped before the rebuild. A later PDI + instruction sequence
    // batch finds it empty and re-adds each PDI, which restores the CU configuration.
    kmq_metadata->pdi_cache.Truncate(0);
    const hsa_status_t err = RebuildHwContext(fd, kmq_metadata, num_cols);
    if (err != HSA_STATUS_SUCCESS) return err;
  }

  // Every packet was accepted, so the queue is committed to this mode.
  kmq_metadata->mode = AieKernelKind::FullElf;

  return SubmitBatchInChunks(fd, &cmd_bo_handles, cmd_arg_cnts, &bo_handles, kmq_metadata, queue,
                             mask, first_pkt_idx, num_pkts, num_completed);
}

/// @brief Builds and submits a batch of PDI + instruction-sequence packets. See
/// @ref XdnaDriver::SubmitCmdChain.
///
/// @param[in] fd driver file descriptor
/// @param[in] queue base of the packet ring
/// @param[in] mask ring index mask (queue size - 1)
/// @param[in] first_pkt_idx ring index of the batch's first packet
/// @param[in] num_pkts number of packets in the batch
/// @param[in] agent agent that owns the queue
/// @param[in,out] kmq_metadata KMQ metadata; updated if the hardware context is rebuilt
/// @param[out] num_completed how many packets executed and had their completion signals released
static hsa_status_t SubmitPdiInstsChain(int fd, hsa_amd_aie_kernel_dispatch_packet_t* queue,
                                        uint64_t mask, uint64_t first_pkt_idx, uint64_t num_pkts,
                                        const core::Agent& agent, KmqMetadata* kmq_metadata,
                                        uint64_t* num_completed) {
  // BOs per packet: the instruction sequence and one per kernarg; the PDI is reached through the
  // CU configuration instead. Four per packet covers three arguments; this is a capacity hint,
  // not a bound.
  std::vector<uint32_t> bo_handles;
  bo_handles.reserve(num_pkts * 4);

  // Commands to be submitted, and how many argument dwords each occupies in a chain slot.
  std::vector<BOHandle> cmd_bo_handles;
  std::vector<uint32_t> cmd_arg_cnts;
  cmd_bo_handles.reserve(num_pkts);
  cmd_arg_cnts.reserve(num_pkts);

  // Flag to reconfigure the hardware context because of a new PDI.
  bool reconfigure_queue = false;
  // The most columns any packet's kernel declares; the context has to have at least that many.
  uint32_t batch_num_cols = 0;

  // A code object destroyed since the cache was filled may have freed BOs it names, whose handles
  // the driver can since have given to other buffers: one could then be taken for a cached PDI, or
  // configured into the rebuilt context. Start the cache over, so every PDI in the batch is added
  // afresh and the context is rebuilt from those alone, which are alive while their packets are.
  const uint64_t pdi_epoch = static_cast<const AieAgent&>(agent).PdiReleaseEpoch();
  if (kmq_metadata->pdi_epoch != pdi_epoch) {
    kmq_metadata->pdi_cache.Truncate(0);
    kmq_metadata->pdi_epoch = pdi_epoch;
  }

  // Building a command adds its PDI to the cache, but the hardware context is only reconfigured
  // to match once every packet has been built. If the batch fails in between, those entries would
  // claim compute units the context was never given, and the next submission would find them
  // cached, skip the reconfigure, and dispatch against a context that cannot run them. Roll them
  // back unless the cache and the context end up agreeing.
  const auto pdi_cache_watermark = kmq_metadata->pdi_cache.size();
  MAKE_NAMED_SCOPE_GUARD(pdi_cache_guard,
                         [&] { kmq_metadata->pdi_cache.Truncate(pdi_cache_watermark); });

  for (uint64_t i = 0; i < num_pkts; ++i) {
    auto* pkt = queue + ((first_pkt_idx + i) & mask);

    const AieKernelDescriptor* desc = nullptr;
    hsa_status_t err = ValidateBatchPacket(pkt, AieKernelKind::PdiInsts, &desc);
    if (err != HSA_STATUS_SUCCESS) return err;
    batch_num_cols = std::max(batch_num_cols, desc->num_cols);

    BOHandle cmd_bo_handle;
    uint32_t arg_cnt = 0;
    err = BuildPdiInstsCommand(pkt, *desc, agent, kmq_metadata, &bo_handles, &reconfigure_queue,
                               &cmd_bo_handle, &arg_cnt);
    if (err != HSA_STATUS_SUCCESS) return err;

    cmd_bo_handles.push_back(cmd_bo_handle);
    cmd_arg_cnts.push_back(arg_cnt);
  }

  // Rebuild the hardware context when the dispatch mode changed, a new PDI needs a compute unit,
  // the context has fewer columns than a kernel in the batch needs, or the queue has no context.
  const bool mode_changed = (kmq_metadata->mode != AieKernelKind::PdiInsts);
  const bool no_context = (kmq_metadata->hw_ctx_handle == AMDXDNA_INVALID_CTX_HANDLE);
  const uint32_t num_cols = RequiredNumCols(*kmq_metadata, mode_changed, batch_num_cols);
  if (mode_changed || reconfigure_queue || no_context || num_cols > kmq_metadata->num_cols) {
    const hsa_status_t err = RebuildHwContext(fd, kmq_metadata, num_cols);
    if (err != HSA_STATUS_SUCCESS) return err;
  }

  // Every packet was accepted, so the queue is committed to this mode.
  kmq_metadata->mode = AieKernelKind::PdiInsts;
  pdi_cache_guard.Dismiss();

  return SubmitBatchInChunks(fd, &cmd_bo_handles, cmd_arg_cnts, &bo_handles, kmq_metadata, queue,
                             mask, first_pkt_idx, num_pkts, num_completed);
}

hsa_status_t XdnaDriver::SubmitCmdChain(hsa_queue_t& q, void* queue_metadata,
                                        uint64_t first_pkt_idx, uint64_t num_pkts,
                                        const core::Agent& agent, uint64_t* num_completed) {
  auto kmq_metadata = static_cast<KmqMetadata*>(queue_metadata);

  // Every early return below refuses the batch before anything is submitted, so each leaves this
  // at zero.
  *num_completed = 0;

  auto* queue = static_cast<hsa_amd_aie_kernel_dispatch_packet_t*>(q.base_address);
  const uint64_t mask = q.size - 1;

  // Nothing to submit.
  if (num_pkts == 0) return HSA_STATUS_SUCCESS;

  // The first packet fixes the mode for the whole batch, and each mode's build loop checks that
  // the rest agree. A mixed batch is rejected rather than split: grouping dispatches by mode is
  // the caller's job. The two modes need incompatible hardware contexts (PDI + instruction
  // sequence needs a CU configuration, full ELF must have none, and a context's CU configuration
  // cannot be changed once set), so a later batch of the other mode rebuilds the context.
  const AieKernelDescriptor* first_desc = PacketDescriptor(&queue[first_pkt_idx & mask]);
  const AieKernelKind mode =
      ValidDescriptor(first_desc) ? first_desc->kind : AieKernelKind::Undecided;

  switch (mode) {
    case AieKernelKind::FullElf:
      return SubmitFullElfChain(fd_, dev_heap_vaddr, queue, mask, first_pkt_idx, num_pkts, agent,
                                kmq_metadata, num_completed);
    case AieKernelKind::PdiInsts:
      return SubmitPdiInstsChain(fd_, queue, mask, first_pkt_idx, num_pkts, agent, kmq_metadata,
                                 num_completed);
    default:
      log_warning_n(10, "AIE: the packet does not name a kernel object.\n");
      return HSA_STATUS_ERROR_INVALID_PACKET_FORMAT;
  }
}

hsa_status_t XdnaDriver::SPMAcquire(uint32_t preferred_node_id) const {
  // AIE does not support streaming performance monitor.
  return HSA_STATUS_ERROR_INVALID_AGENT;
}

hsa_status_t XdnaDriver::SPMRelease(uint32_t preferred_node_id) const {
  // AIE does not support streaming performance monitor.
  return HSA_STATUS_ERROR_INVALID_AGENT;
}

hsa_status_t XdnaDriver::SPMSetDestBuffer(uint32_t preferred_node_id, uint32_t size_bytes,
                                          uint32_t* timeout, uint32_t* size_copied,
                                          void* dest_mem_addr, bool* is_spm_data_loss) const {
  // AIE does not support streaming performance monitor.
  return HSA_STATUS_ERROR_INVALID_AGENT;
}

hsa_status_t XdnaDriver::IsModelEnabled(bool* enable) const {
  // AIE does not support a driver model.
  *enable = false;
  return HSA_STATUS_SUCCESS;
}

hsa_status_t XdnaDriver::SetTrapHandler(uint32_t node_id, const void* base, uint64_t base_size,
                                        const void* buffer_base, uint64_t buffer_base_size) const {
  return HSA_STATUS_ERROR;
}

hsa_status_t XdnaDriver::AllocateScratchMemory(uint32_t node_id, uint64_t size, void** mem) const {
  return HSA_STATUS_ERROR;
}

hsa_status_t XdnaDriver::GetDeviceHandle(uint32_t node_id, void** device_handle) const {
  return HSA_STATUS_ERROR;
}

hsa_status_t XdnaDriver::GetDeviceFd(uint32_t node_id, int* fd) const {
  *fd = fd_;
  return HSA_STATUS_SUCCESS;
}

hsa_status_t XdnaDriver::GetClockCounters(uint32_t node_id, HsaClockCounters* clock_counter) const {
  return HSA_STATUS_ERROR;
}


hsa_status_t XdnaDriver::GetTileConfig(uint32_t node_id, HsaGpuTileConfig* config) const {
  return HSA_STATUS_ERROR;
}

hsa_status_t XdnaDriver::GetWallclockFrequency(uint32_t node_id, uint64_t* frequency) const {
  return HSA_STATUS_ERROR;
}

hsa_status_t XdnaDriver::AvailableMemory(uint32_t node_id, uint64_t* available_size) const {
  return HSA_STATUS_ERROR;
}

hsa_status_t XdnaDriver::RegisterMemory(void* ptr, uint64_t size, HsaMemFlags mem_flags) const {
  return HSA_STATUS_ERROR;
}

hsa_status_t XdnaDriver::DeregisterMemory(void* ptr) const { return HSA_STATUS_ERROR; }

hsa_status_t XdnaDriver::MakeMemoryResident(const void* mem, size_t size, uint64_t* alternate_va,
                                            const HsaMemFlags* mem_flags, uint32_t num_nodes,
                                            const uint32_t* nodes) const {
  return HSA_STATUS_ERROR;
}

hsa_status_t XdnaDriver::GetQueueSaveAreaInfo(HSA_QUEUEID queue_id, void** address,
                                              size_t* size) const {
  return HSA_STATUS_ERROR;
}

hsa_status_t XdnaDriver::MakeMemoryUnresident(const void* mem) const { return HSA_STATUS_ERROR; }

hsa_status_t XdnaDriver::CheckAcceleratorReadiness(core::Agent& agent, bool* ready) const {
  (void)agent;
  (void)ready;
  return HSA_STATUS_ERROR;
}

}  // namespace AMD
}  // namespace rocr
