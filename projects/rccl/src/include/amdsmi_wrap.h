// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.

#ifndef AMDSMI_WRAP_H_
#define AMDSMI_WRAP_H_

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <type_traits>
#include <utility>
#include <vector>

#include "nccl.h"
#include "device.h"

/*************************************************************************
 * UALoE Fabric Support
 *
 * The following types and functions provide support for AMD's UALoE
 * scale-up fabric technology.
 *
 * AMDSMI_DIRECT is set when <amd_smi/amdsmi.h> is present (pre-UALoE compat
 * types are skipped to avoid duplicate symbols).
 *
 * AMDSMI_FABRIC_DIRECT is set by CMake when the installed amdsmi headers
 * expose amdsmi_get_gpu_fabric_info (UALoE API present).
 * When 0, the compat types below are compiled.
 ************************************************************************/

#if __has_include(<amd_smi/amdsmi.h>)
#define AMDSMI_DIRECT 1
#include <amd_smi/amdsmi.h>
#else
#define AMDSMI_DIRECT 0
  // amdsmi.h not in include path: fabric API cannot be used directly either,
  // regardless of what the CMake probe detected.
#undef AMDSMI_FABRIC_DIRECT
#define AMDSMI_FABRIC_DIRECT 0
#endif

#ifndef AMDSMI_FABRIC_DIRECT
#define AMDSMI_FABRIC_DIRECT 0
#endif

// CMake's AMDSMI_FABRIC_API probe can be cached from a machine whose amd_smi.h
// had UALoE types, then reused against a ROCm tree that only has the pre-UALoE
// header (host unit tests and hipify TUs still get -DAMDSMI_FABRIC_DIRECT).
// Classic UALoE headers define AMDSMI_FABRIC_MAX_LOCAL_GPUS. ROCm 7.14 can
// already declare fabric telemetry enumerators without that macro. If CMake
// detected those enumerators (AMDSMI_HEADER_HAS_FABRIC_TELEMETRY), keep the
// system types. If CMake already set AMDSMI_FABRIC_DIRECT, do not force it
// off just because MAX_LOCAL_GPUS is missing. Only emit wrap compat types when
// fabric is not enabled.
#if AMDSMI_DIRECT && defined(AMDSMI_HEADER_HAS_FABRIC_TELEMETRY)
#undef AMDSMI_FABRIC_DIRECT
#define AMDSMI_FABRIC_DIRECT 1
#elif AMDSMI_DIRECT && !defined(AMDSMI_FABRIC_MAX_LOCAL_GPUS) && !AMDSMI_FABRIC_DIRECT
#undef AMDSMI_FABRIC_DIRECT
#define AMDSMI_FABRIC_DIRECT 0
#endif

#if !AMDSMI_DIRECT
/*************************************************************************
 * Pre-UALoE AMDSMI Definitions
 ************************************************************************/
typedef enum {
  AMDSMI_FW_ID_SMU = 1,                   /**< System Management Unit (power management,
clock control, thermal monitoring, etc...) */
  AMDSMI_FW_ID_FIRST = AMDSMI_FW_ID_SMU,
  AMDSMI_FW_ID_CP_CE,                     //!< Compute Processor - Command_Engine (fetch, decode, dispatch)
  AMDSMI_FW_ID_CP_PFP,                    //!< Compute Processor - Pixel Front End Processor (pixelating process)
  AMDSMI_FW_ID_CP_ME,                     //!< Compute Processor - Micro Engine (specialize processing)
  AMDSMI_FW_ID_CP_MEC_JT1, //!< Compute Processor - Micro Engine Controler Job Table 1 (queues, scheduling)
  AMDSMI_FW_ID_CP_MEC_JT2, //!< Compute Processor - Micro Engine Controler Job Table 2 (queues, scheduling)
  AMDSMI_FW_ID_CP_MEC1, //!< Compute Processor - Micro Engine Controler 1 (scheduling, managing resources)
  AMDSMI_FW_ID_CP_MEC2, //!< Compute Processor - Micro Engine Controler 2 (scheduling, managing resources)
  AMDSMI_FW_ID_RLC, //!< Rasterizer and L2 Cache (rasterization processs)
  AMDSMI_FW_ID_SDMA0, //!< System Direct Memory Access 0 (high speed data transfers)
  AMDSMI_FW_ID_SDMA1, //!< System Direct Memory Access 1 (high speed data transfers)
  AMDSMI_FW_ID_SDMA2, //!< System Direct Memory Access 2 (high speed data transfers)
  AMDSMI_FW_ID_SDMA3, //!< System Direct Memory Access 3 (high speed data transfers)
  AMDSMI_FW_ID_SDMA4, //!< System Direct Memory Access 4 (high speed data transfers)
  AMDSMI_FW_ID_SDMA5, //!< System Direct Memory Access 5 (high speed data transfers)
  AMDSMI_FW_ID_SDMA6, //!< System Direct Memory Access 6 (high speed data transfers)
  AMDSMI_FW_ID_SDMA7, //!< System Direct Memory Access 7 (high speed data transfers)
  AMDSMI_FW_ID_VCN, //!< Video Core Next (encoding and decoding)
  AMDSMI_FW_ID_UVD, //!< Unified Video Decoder (decode specific video formats)
  AMDSMI_FW_ID_VCE, //!< Video Coding Engine (Encoding video)
  AMDSMI_FW_ID_ISP, //!< Image Signal Processor (processing raw image data from sensors)
  AMDSMI_FW_ID_DMCU_ERAM, //!< Digital Micro Controller Unit - Embedded RAM (memory used by DMU)
  AMDSMI_FW_ID_DMCU_ISR, //!< Digital Micro Controller Unit - Interrupt Service Routine (interrupt handlers)
  AMDSMI_FW_ID_RLC_RESTORE_LIST_GPM_MEM, //!< Rasterizier and L2 Cache Restore List Graphics Processor Memory
  AMDSMI_FW_ID_RLC_RESTORE_LIST_SRM_MEM, //!< Rasterizier and L2 Cache Restore List System RAM Memory
  AMDSMI_FW_ID_RLC_RESTORE_LIST_CNTL, //!< Rasterizier and L2 Cache Restore List Control
  AMDSMI_FW_ID_RLC_V, //!< Rasterizier and L2 Cache Virtual memory
  AMDSMI_FW_ID_MMSCH, //!< Multi-Media Shader Hardware Scheduler
  AMDSMI_FW_ID_PSP_SYSDRV, //!< Platform Security Processor System Driver
  AMDSMI_FW_ID_PSP_SOSDRV, //!< Platform Security Processor Secure Operating System Driver
  AMDSMI_FW_ID_PSP_TOC, //!< Platform Security Processor Table of Contents
  AMDSMI_FW_ID_PSP_KEYDB, //!< Platform Security Processor Table of Contents
  AMDSMI_FW_ID_DFC, //!< Data Fabric Controler (bandwidth and coherency)
  AMDSMI_FW_ID_PSP_SPL, //!< Platform Security Processor Secure Program Loader
  AMDSMI_FW_ID_DRV_CAP, //!< Driver Capabilities (capabilities, features)
  AMDSMI_FW_ID_MC, //!< Memory Contoller (RAM and VRAM)
  AMDSMI_FW_ID_PSP_BL, //!< Platform Security Processor Bootloader (initial firmware)
  AMDSMI_FW_ID_CP_PM4, //!< Compute Processor Packet Processor 4 (processing command packets)
  AMDSMI_FW_ID_RLC_P, //!< Rasterizier and L2 Cache Partition
  AMDSMI_FW_ID_SEC_POLICY_STAGE2, //!< Security Policy Stage 2 (security features)
  AMDSMI_FW_ID_REG_ACCESS_WHITELIST, //!< Register Access Whitelist (Prevent unathorizied access)
  AMDSMI_FW_ID_IMU_DRAM, //!< Input/Output Memory Management Unit - Dynamic RAM
  AMDSMI_FW_ID_IMU_IRAM, //!< Input/Output Memory Management Unit - Instruction RAM
  AMDSMI_FW_ID_SDMA_TH0, //!< System Direct Memory Access - Thread Handler 0
  AMDSMI_FW_ID_SDMA_TH1, //!< System Direct Memory Access - Thread Handler 1
  AMDSMI_FW_ID_CP_MES, //!< Compute Processor - Micro Engine Scheduler
  AMDSMI_FW_ID_MES_KIQ, //!< Micro Engine Scheduler - Kernel Indirect Queue
  AMDSMI_FW_ID_MES_STACK, //!< Micro Engine Scheduler - Stack
  AMDSMI_FW_ID_MES_THREAD1, //!< Micro Engine Scheduler - Thread 1
  AMDSMI_FW_ID_MES_THREAD1_STACK, //!< Micro Engine Scheduler - Thread 1 Stack
  AMDSMI_FW_ID_RLX6, //!< Hardware Block RLX6
  AMDSMI_FW_ID_RLX6_DRAM_BOOT, //!< Hardware Block RLX6 - Dynamic Ram Boot
  AMDSMI_FW_ID_RS64_ME, //!< Hardware Block RS64 - Micro Engine
  AMDSMI_FW_ID_RS64_ME_P0_DATA, //!< Hardware Block RS64 - Micro Engine Partition 0 Data
  AMDSMI_FW_ID_RS64_ME_P1_DATA, //!< Hardware Block RS64 - Micro Engine Partition 1 Data
  AMDSMI_FW_ID_RS64_PFP, //!< Hardware Block RS64 - Pixel Front End Processor
  AMDSMI_FW_ID_RS64_PFP_P0_DATA, //!< Hardware Block RS64 - Pixel Front End Processor Partition 0 Data
  AMDSMI_FW_ID_RS64_PFP_P1_DATA, //!< Hardware Block RS64 - Pixel Front End Processor Partition 1 Data
  AMDSMI_FW_ID_RS64_MEC, //!< Hardware Block RS64 - Micro Engine Controller
  AMDSMI_FW_ID_RS64_MEC_P0_DATA, //!< Hardware Block RS64 - Micro Engine Controller Partition 0 Data
  AMDSMI_FW_ID_RS64_MEC_P1_DATA, //!< Hardware Block RS64 - Micro Engine Controller Partition 1 Data
  AMDSMI_FW_ID_RS64_MEC_P2_DATA, //!< Hardware Block RS64 - Micro Engine Controller Partition 2 Data
  AMDSMI_FW_ID_RS64_MEC_P3_DATA, //!< Hardware Block RS64 - Micro Engine Controller Partition 3 Data
  AMDSMI_FW_ID_PPTABLE, //!< Power Policy Table (power management policies)
  AMDSMI_FW_ID_PSP_SOC, //!< Platform Security Processor - System On a Chip
  AMDSMI_FW_ID_PSP_DBG, //!< Platform Security Processor - Debug
  AMDSMI_FW_ID_PSP_INTF, //!< Platform Security Processor - Interface
  AMDSMI_FW_ID_RLX6_CORE1, //!< Hardware Block RLX6 - Core 1
  AMDSMI_FW_ID_RLX6_DRAM_BOOT_CORE1, //!< Hardware Block RLX6 Core 1 - Dynamic RAM Boot
  AMDSMI_FW_ID_RLCV_LX7, //!< Hardware Block RLCV - Subsystem LX7
  AMDSMI_FW_ID_RLC_SAVE_RESTORE_LIST, //!< Rasterizier and L2 Cache - Save Restore List
  AMDSMI_FW_ID_ASD, //!< Asynchronous Shader Dispatcher
  AMDSMI_FW_ID_TA_RAS, //!< Trusted Applications - Reliablity Availability and Serviceability
  AMDSMI_FW_ID_TA_XGMI, //!< Trusted Applications - Reliablity XGMI
  AMDSMI_FW_ID_RLC_SRLG, //!< Rasterizier and L2 Cache - Shared Resource Local Group
  AMDSMI_FW_ID_RLC_SRLS, //!< Rasterizier and L2 Cache - Shared Resource Local Segment
  AMDSMI_FW_ID_PM, //!< Power Management Firmware
  AMDSMI_FW_ID_DMCU, //!< Display Micro-Controller Unit
  AMDSMI_FW_ID_PLDM_BUNDLE, //!< Platform Level Data Model Firmware Bundle
  AMDSMI_FW_ID__MAX
} amdsmi_fw_block_t;

typedef union {
  struct bdf_ {
    uint64_t function_number:3;
    uint64_t device_number:5;
    uint64_t bus_number:8;
    uint64_t domain_number:48;
  } bdf;
  struct {
    uint64_t function_number:3;
    uint64_t device_number:5;
    uint64_t bus_number:8;
    uint64_t domain_number:48;
  };
  uint64_t as_uint;
} amdsmi_bdf_t;

typedef struct {
  uint8_t num_fw_info;
  struct fw_info_list_ {
    amdsmi_fw_block_t fw_id;
    uint64_t fw_version;
    uint64_t reserved[2];
  } fw_info_list[AMDSMI_FW_ID__MAX];
  uint32_t reserved[7];
} amdsmi_fw_info_t;

typedef enum {
  AMDSMI_STATUS_SUCCESS = 0, //!< Call succeeded
  // Library usage errors
  AMDSMI_STATUS_INVAL = 1, //!< Invalid parameters
  AMDSMI_STATUS_NOT_SUPPORTED = 2, //!< Command not supported
  AMDSMI_STATUS_NOT_YET_IMPLEMENTED = 3, //!< Not implemented yet
  AMDSMI_STATUS_FAIL_LOAD_MODULE = 4, //!< Fail to load lib
  AMDSMI_STATUS_FAIL_LOAD_SYMBOL = 5, //!< Fail to load symbol
  AMDSMI_STATUS_DRM_ERROR = 6, //!< Error when call libdrm
  AMDSMI_STATUS_API_FAILED = 7, //!< API call failed
  AMDSMI_STATUS_TIMEOUT = 8, //!< Timeout in API call
  AMDSMI_STATUS_RETRY = 9, //!< Retry operation
  AMDSMI_STATUS_NO_PERM = 10, //!< Permission Denied
  AMDSMI_STATUS_INTERRUPT = 11, //!< An interrupt occurred during execution of function
  AMDSMI_STATUS_IO = 12, //!< I/O Error
  AMDSMI_STATUS_ADDRESS_FAULT = 13, //!< Bad address
  AMDSMI_STATUS_FILE_ERROR = 14, //!< Problem accessing a file
  AMDSMI_STATUS_OUT_OF_RESOURCES = 15, //!< Not enough memory
  AMDSMI_STATUS_INTERNAL_EXCEPTION = 16, //!< An internal exception was caught
  AMDSMI_STATUS_INPUT_OUT_OF_BOUNDS = 17, //!< The provided input is out of allowable or safe range
  AMDSMI_STATUS_INIT_ERROR = 18, //!< An error occurred when initializing internal data structures
  AMDSMI_STATUS_REFCOUNT_OVERFLOW = 19, //!< An internal reference counter exceeded INT32_MAX
  AMDSMI_STATUS_DIRECTORY_NOT_FOUND = 20, //!< Error when a directory is not found, maps to ENOTDIR
  // Processor related errors
  AMDSMI_STATUS_BUSY = 30, //!< Processor busy
  AMDSMI_STATUS_NOT_FOUND = 31, //!< Processor Not found
  AMDSMI_STATUS_NOT_INIT = 32, //!< Processor not initialized
  AMDSMI_STATUS_NO_SLOT = 33, //!< No more free slot
  AMDSMI_STATUS_DRIVER_NOT_LOADED = 34, //!< Processor driver not loaded
  // Data and size errors
  AMDSMI_STATUS_MORE_DATA = 39, //!< There is more data than the buffer size the user passed
  AMDSMI_STATUS_NO_DATA = 40, //!< No data was found for a given input
  AMDSMI_STATUS_INSUFFICIENT_SIZE = 41, //!< Not enough resources were available for the operation
  AMDSMI_STATUS_UNEXPECTED_SIZE = 42, //!< An unexpected amount of data was read
  AMDSMI_STATUS_UNEXPECTED_DATA = 43, //!< The data read or provided to function is not what was expected
  // esmi errors
  AMDSMI_STATUS_NON_AMD_CPU = 44, //!< System has different cpu than AMD
  AMDSMI_STATUS_NO_ENERGY_DRV = 45, //!< Energy driver not found
  AMDSMI_STATUS_NO_MSR_DRV = 46, //!< MSR driver not found
  AMDSMI_STATUS_NO_HSMP_DRV = 47, //!< HSMP driver not found
  AMDSMI_STATUS_NO_HSMP_SUP = 48, //!< HSMP not supported
  AMDSMI_STATUS_NO_HSMP_MSG_SUP = 49, //!< HSMP message/feature not supported
  AMDSMI_STATUS_HSMP_TIMEOUT = 50, //!< HSMP message timed out
  AMDSMI_STATUS_NO_DRV = 51, //!< No Energy and HSMP driver present
  AMDSMI_STATUS_FILE_NOT_FOUND = 52, //!< file or directory not found
  AMDSMI_STATUS_ARG_PTR_NULL = 53, //!< Parsed argument is invalid
  AMDSMI_STATUS_AMDGPU_RESTART_ERR = 54, //!< AMDGPU restart failed
  AMDSMI_STATUS_SETTING_UNAVAILABLE = 55, //!< Setting is not available
  AMDSMI_STATUS_CORRUPTED_EEPROM = 56, //!< EEPROM is corrupted
  // General errors
  AMDSMI_STATUS_MAP_ERROR = 0xFFFFFFFE, //!< The internal library error did not map to a status code
  AMDSMI_STATUS_UNKNOWN_ERROR = 0xFFFFFFFF //!< An unknown error occurred
} amdsmi_status_t;

#define AMDSMI_MAX_STRING_LENGTH 256 //!< Maximum length for string buffers

typedef void* amdsmi_processor_handle;
typedef void* amdsmi_socket_handle;
typedef struct {
  uint32_t drm_render; //!< the render node under /sys/class/drm/renderD*
  uint32_t drm_card; //!< the graphic card device under /sys/class/drm/card*
  uint32_t hsa_id; //!< the HSA enumeration ID
  uint32_t hip_id; //!< the HIP enumeration ID
  char hip_uuid[AMDSMI_MAX_STRING_LENGTH]; //!< the HIP unique identifer
} amdsmi_enumeration_info_t;

typedef enum {
  AMDSMI_PROCESSOR_TYPE_UNKNOWN = 0, //!< Unknown processor type
  AMDSMI_PROCESSOR_TYPE_AMD_GPU, //!< AMD Graphics processor type
  AMDSMI_PROCESSOR_TYPE_AMD_CPU, //!< AMD CPU processor type, a physical component that holds the CPU
  AMDSMI_PROCESSOR_TYPE_NON_AMD_GPU, //!< Non-AMD Graphics processor type
  AMDSMI_PROCESSOR_TYPE_NON_AMD_CPU, //!< Non-AMD CPU processor type
  AMDSMI_PROCESSOR_TYPE_AMD_CPU_CORE, //!< AMD CPU-Core processor type, individual processing units within the CPU
  AMDSMI_PROCESSOR_TYPE_AMD_APU, //!< AMD Accelerated processor type, GPU and CPU on a single die
  AMDSMI_PROCESSOR_TYPE_AMD_NIC //!< AMD Network Interface Card processor type
} processor_type_t;

typedef enum {
  AMDSMI_LINK_TYPE_INTERNAL = 0, //!< Internal Link Type, within chip
  AMDSMI_LINK_TYPE_PCIE = 1, //!< Peripheral Component Interconnect Express Link Type
  AMDSMI_LINK_TYPE_XGMI = 2, //!< GPU Memory Interconnect (multi GPU communication)
  AMDSMI_LINK_TYPE_NOT_APPLICABLE = 3, //!< Not Applicable Link Type
  AMDSMI_LINK_TYPE_UNKNOWN = 4 //!< Unknown Link Type
} amdsmi_link_type_t;

typedef struct {
  uint32_t major; //!< Major version
  uint32_t minor; //!< Minor version
  uint32_t release; //!< Patch, build or stepping version
  const char* build; //!< Full Build version string
} amdsmi_version_t;

typedef enum {
  AMDSMI_INIT_ALL_PROCESSORS = 0xFFFFFFFF, //!< Initialize all processors
  AMDSMI_INIT_AMD_CPUS = (1 << 0), //!< Initialize AMD CPUS
  AMDSMI_INIT_AMD_GPUS = (1 << 1), //!< Initialize AMD GPUS
  AMDSMI_INIT_NON_AMD_CPUS = (1 << 2), //!< Initialize Non-AMD CPUS
  AMDSMI_INIT_NON_AMD_GPUS = (1 << 3), //!< Initialize Non-AMD GPUS
  AMDSMI_INIT_AMD_APUS = (AMDSMI_INIT_AMD_CPUS | AMDSMI_INIT_AMD_GPUS),
  //!< Initialize AMD CPUS and GPUS (Default option)
  AMDSMI_INIT_AMD_NICS = (1 << 4) //!< Initialize NICs
} amdsmi_init_flags_t;

amdsmi_status_t amdsmi_init(uint64_t init_flags);
amdsmi_status_t amdsmi_status_code_to_string(amdsmi_status_t status, const char** status_string);
amdsmi_status_t amdsmi_get_socket_handles(uint32_t* socket_count, amdsmi_socket_handle* socket_handles);
amdsmi_status_t amdsmi_get_processor_handles(amdsmi_socket_handle socket_handle, uint32_t* processor_count,
                                             amdsmi_processor_handle* processor_handles);
amdsmi_status_t amdsmi_get_processor_type(amdsmi_processor_handle processor_handle, processor_type_t* processor_type);

amdsmi_status_t amdsmi_get_gpu_enumeration_info(amdsmi_processor_handle processor_handle,
                                                amdsmi_enumeration_info_t* info);

amdsmi_status_t amdsmi_get_gpu_bdf_id(amdsmi_processor_handle processor_handle, uint64_t* bdfid);

amdsmi_status_t amdsmi_get_processor_handle_from_bdf(amdsmi_bdf_t bdf, amdsmi_processor_handle* processor_handle);

amdsmi_status_t amdsmi_topo_get_link_type(amdsmi_processor_handle processor_handle_src,
                                          amdsmi_processor_handle processor_handle_dst, uint64_t* hops,
                                          amdsmi_link_type_t* type);
amdsmi_status_t amdsmi_topo_get_link_weight(amdsmi_processor_handle processor_handle_src,
                                            amdsmi_processor_handle processor_handle_dst, uint64_t* weight);
amdsmi_status_t amdsmi_get_minmax_bandwidth_between_processors(amdsmi_processor_handle processor_handle_src,
                                                               amdsmi_processor_handle processor_handle_dst,
                                                               uint64_t* min_bandwidth, uint64_t* max_bandwidth);

#endif // !AMDSMI_DIRECT

#if !AMDSMI_FABRIC_DIRECT
/*****************************************************************************/
/** @defgroup rcclFabricCompat Fabric Compatibility Types
 *  Compatibility types for UALoE fabric support when amdsmi fabric API
 *  is not yet available amdsmi headers.
 *  @{
 */

/**
 * @brief Fabric telemetry categories
 */
typedef enum {
  AMDSMI_FABRIC_TELEMETRY_CATEGORY_UNKNOWN = 0xFFFFFFFF,
  AMDSMI_FABRIC_TELEMETRY_CATEGORY_UALOE = 0, //!< UALOE telemetry
  AMDSMI_FABRIC_TELEMETRY_CATEGORY_SWITCH = 1, //!< Switch telemetry
  AMDSMI_FABRIC_TELEMETRY_CATEGORY_CRYPTO = 2, //!< Crypto telemetry
  AMDSMI_FABRIC_TELEMETRY_CATEGORY_PFC = 3, //!< PFC telemetry
  AMDSMI_FABRIC_TELEMETRY_CATEGORY_NETPORT = 4, //!< Network Port telemetry
  AMDSMI_FABRIC_TELEMETRY_CATEGORY_DERIVED_UALOE = 5, //!< Derived UALOE telemetry
  AMDSMI_FABRIC_TELEMETRY_CATEGORY_DERIVED_NETPORT = 6, //!< Derived Network Port telemetry
  AMDSMI_FABRIC_TELEMETRY_CATEGORY_MAX = 7 //!< Maximum number of categories
} amdsmi_fabric_telemetry_category_t;

/**
 * @brief Fabric telemetry category bitmask constructor
 */
#define AMDSMI_FABRIC_TELEMETRY_CATEGORY_MASK(cat) (1U << AMDSMI_FABRIC_TELEMETRY_CATEGORY_##cat)

/**
 * @brief Fabric telemetry item structure
 */
typedef struct {
  uint64_t id; //!< Identifier of the telemetry item
  uint64_t value; //!< Value of the telemetry item
} amdsmi_fabric_telemetry_item_t;

/**
 * @brief Fabric textual label structure
 */
typedef struct {
  char text[32]; //!< Textual label content
} amdsmi_fabric_label_t;

/**
 * @brief Fabric telemetry instance structure
 */
typedef struct {
  amdsmi_fabric_label_t name; //!< Name for this instance
  unsigned logical_idx; //!< Logical index for this instance
  unsigned item_count; //!< Number of telemetry items in the set
  amdsmi_fabric_telemetry_item_t* items; //!< Pointer to array of telemetry items
} amdsmi_fabric_telemetry_instance_t;

/**
 * @brief Fabric telemetry dataset structure
 */
typedef struct {
  amdsmi_fabric_telemetry_category_t category; //!< Telemetry category
  uint64_t generation_count; //!< Sequence number incremented each time telemetry is written
  struct timespec timestamp; //!< UTC timestamp seconds since epoch
  unsigned instance_count; //!< Number of instances for this category
  amdsmi_fabric_telemetry_instance_t* instances; //!< Pointer to array of telemetry instances
} amdsmi_fabric_telemetry_dataset_t;

/**
 * @brief Fabric telemetry structure
 */
typedef struct {
  amdsmi_fabric_telemetry_dataset_t* datasets[AMDSMI_FABRIC_TELEMETRY_CATEGORY_MAX];
} amdsmi_fabric_telemetry_t;

#define AMDSMI_FABRIC_ACTIVE_ACCELERATORS_BITMAP_SIZE 32
#define AMDSMI_FABRIC_MAX_LOCAL_GPUS 16

/**
 * @brief Fabric type
 */
typedef enum {
  AMDSMI_FABRIC_TYPE_UALOE,
  AMDSMI_FABRIC_TYPE_UALINK,
  AMDSMI_FABRIC_TYPE_UNKNOWN,
  AMDSMI_FABRIC_TYPE_UALLINK = AMDSMI_FABRIC_TYPE_UALINK //!< Deprecated, use AMDSMI_FABRIC_TYPE_UALINK instead
} amdsmi_fabric_type_t;

/**
 * @brief Fabric NPA address mode
 */
typedef enum {
  AMDSMI_FABRIC_NPA_ADDRESS_MODE_SOURCE_ALIASING,
  AMDSMI_FABRIC_NPA_ADDRESS_MODE_SOURCE_IDENTIFICATION,
  AMDSMI_FABRIC_NPA_ADDRESS_MODE_UNKNOWN
} amdsmi_fabric_npa_address_mode_t;

/**
 * @brief Fabric accelerator vPoD state
 */
typedef enum {
  AMDSMI_FABRIC_ACCELERATOR_VPOD_STATE_UNCONFIGURED,
  AMDSMI_FABRIC_ACCELERATOR_VPOD_STATE_CONFIGURED,
  AMDSMI_FABRIC_ACCELERATOR_VPOD_STATE_READY,
  AMDSMI_FABRIC_ACCELERATOR_VPOD_STATE_ACTIVE,
  AMDSMI_FABRIC_ACCELERATOR_VPOD_STATE_ERROR,
  AMDSMI_FABRIC_ACCELERATOR_VPOD_STATE_UNKNOWN
} amdsmi_fabric_accelerator_vpod_state_t;

/**
 * @brief Fabric device configuration information (version 1)
 */
typedef struct {
  uint32_t accelerator_id; //!< Accelerator identifier (range 0 to 1023)
  amdsmi_fabric_type_t fabric_type; //!< UALOE or UALLINK
  uint32_t bandwidth; //!< Station bandwidth share in Mb/s (see amdsmiFabricDeviceInfo::bandwidth)
  uint32_t latency; //!< Latency in nanoseconds
  uint8_t ppod_id[16]; //!< Physical PoD Identifier (128-bit UUID)
  uint32_t ppod_size; //!< Physical PoD size
  uint32_t vpod_id; //!< Virtual PoD Identifier
  uint32_t vpod_size; //!< Virtual PoD size
  uint32_t vpod_active_accelerators[AMDSMI_FABRIC_ACTIVE_ACCELERATORS_BITMAP_SIZE];
  uint32_t local_accelerators[AMDSMI_FABRIC_MAX_LOCAL_GPUS]; //!< Local Accelerator IDs
  amdsmi_fabric_npa_address_mode_t addr_mode; //!< Source aliasing or identification mode
  amdsmi_fabric_accelerator_vpod_state_t accel_state; //!< Accelerator vPoD State
} amdsmi_fabric_info_v1_t;

/**
 * @brief Fabric device information structure
 */
typedef struct {
  amdsmi_bdf_t bdf; //!< BDF of the Fabric device
  uint32_t fabric_version;
  union fabric_info_ {
    amdsmi_fabric_info_v1_t v1;
  } fabric_info;
  uint32_t reserved[15];
} amdsmi_fabric_info_t;

/*************************************************************************
 * UALoE Fabric Functions
 ************************************************************************/

/**
 *  @brief Get Fabric device information
 *
 *  @ingroup tagFabric
 *
 *  @platform{gpu_bm_linux} @platform{host}
 *
 *  @details This function retrieves Fabric device information for the specified
 *  processor handle, including the BDF (Bus, Device, Function) identifier.
 *
 *  @param[in] processor_handle - Handle for the target processor
 *
 *  @param[out] info - Pointer to Fabric information structure to be populated.
 *  Must be allocated by user.
 *
 *  @return ::amdsmi_status_t | ::AMDSMI_STATUS_SUCCESS on success, non-zero on fail
 */
amdsmi_status_t amdsmi_get_gpu_fabric_info(amdsmi_processor_handle processor_handle, amdsmi_fabric_info_t* info);

/**
 *  @brief Get string name for a telemetry item ID
 *
 *  @ingroup tagFabric
 *
 *  @platform{gpu_bm_linux} @platform{host}
 *
 *  @details Given a telemetry item ID @p telem_id, this function writes a pointer
 *  to a human-readable name for the specified telemetry item through @p telem_name.
 *  The returned string is statically allocated and should not be freed by the caller.
 *
 *  @param[in] telem_id The telemetry item ID for which the name is requested
 *
 *  @param[out] telem_name Receives a pointer to the telemetry item name string,
 *  or "UNKNOWN" if the category or telemetry ID is not recognized
 *
 *  @return ::amdsmi_status_t | ::AMDSMI_STATUS_SUCCESS on success, non-zero on fail
 */
amdsmi_status_t amdsmi_fabric_telem_id_to_string(uint64_t telem_id, const char** telem_name);

/** @} End rcclFabricCompat */
#endif // !AMDSMI_FABRIC_DIRECT

/*************************************************************************
 * Fabric ABI guard
 *
 * amdsmi_get_gpu_fabric_info() is reached through dlopen, so it writes this
 * struct using the shipped library's layout, not ours. If our declaration is
 * smaller the library writes past the end of the caller's object, and any
 * shift moves the fields we read. Neither shows up as a compiler diagnostic,
 * so recognize the two shipped layouts here: a mismatch must be a deliberate
 * update, not a silent memory bug. Some pre-release ROCm 7.14 snapshots used
 * AMDSMI_FABRIC_MAX_LOCAL_GPUS=8, while final ROCm 7.14 and ROCm 7.15 use 16
 * without changing the amd_smi major.
 ************************************************************************/
constexpr size_t kAmdSmiFabricInfo8GpuSize = 288;
constexpr size_t kAmdSmiFabricInfo16GpuSize = 320;
constexpr size_t kAmdSmiFabricState8GpuOffset = 208;
constexpr size_t kAmdSmiFabricState16GpuOffset = 240;

constexpr size_t kAmdSmiFabricV1PayloadEnd = 256;
constexpr size_t kAmdSmiFabricV1PayloadBegin = kAmdSmiFabricV1PayloadEnd - 244;
constexpr size_t kAmdSmiFabricReserved8GpuEnd = 284;
constexpr size_t kAmdSmiFabricReserved16GpuEnd = 316;
constexpr bool kAmdSmiFabricHeaderIsExtended = sizeof(amdsmi_fabric_info_t) > kAmdSmiFabricInfo16GpuSize;

// Compat types (AMDSMI_FABRIC_DIRECT=0) declare amdsmi_fabric_info_v1_t here and
// can assert the full v1 field layout. Installed amd_smi.h can expose
// amdsmi_fabric_info_t without v1 (ROCm 7.14 telemetry headers); naming v1_t
// there is a compile error. amdsmi_wrap.cc still needs amdSmiFabricLayoutIs8Gpu
// on the DIRECT=1 path, so classify from the outer struct size instead.
#if !AMDSMI_FABRIC_DIRECT
constexpr bool amdSmiFabricLayoutIs8Gpu =
  sizeof(amdsmi_fabric_info_v1_t) == 212 && sizeof(amdsmi_fabric_info_t) == kAmdSmiFabricInfo8GpuSize &&
  offsetof(amdsmi_fabric_info_v1_t, addr_mode) == kAmdSmiFabricState8GpuOffset - sizeof(uint32_t) &&
  offsetof(amdsmi_fabric_info_v1_t, accel_state) == kAmdSmiFabricState8GpuOffset &&
  offsetof(amdsmi_fabric_info_t, reserved) == 224;

constexpr bool amdSmiFabricV1WindowIsAt16GpuOffsets =
  sizeof(amdsmi_fabric_info_v1_t) == 244 &&
  offsetof(amdsmi_fabric_info_v1_t, addr_mode) == kAmdSmiFabricState16GpuOffset - sizeof(uint32_t) &&
  offsetof(amdsmi_fabric_info_v1_t, accel_state) == kAmdSmiFabricState16GpuOffset;

constexpr bool amdSmiFabricLayoutIs16Gpu =
  amdSmiFabricV1WindowIsAt16GpuOffsets && sizeof(amdsmi_fabric_info_t) == kAmdSmiFabricInfo16GpuSize &&
  offsetof(amdsmi_fabric_info_t, reserved) == kAmdSmiFabricV1PayloadEnd;

constexpr bool amdSmiFabricLayoutIsExtendedUnion =
  amdSmiFabricV1WindowIsAt16GpuOffsets && kAmdSmiFabricHeaderIsExtended &&
  offsetof(amdsmi_fabric_info_t, reserved) >= kAmdSmiFabricV1PayloadEnd;

static_assert(amdSmiFabricLayoutIs8Gpu || amdSmiFabricLayoutIs16Gpu || amdSmiFabricLayoutIsExtendedUnion,
              "unsupported amdsmi fabric layout");
#else
constexpr bool amdSmiFabricLayoutIs8Gpu = sizeof(amdsmi_fabric_info_t) == kAmdSmiFabricInfo8GpuSize;
constexpr bool amdSmiFabricLayoutIs16Gpu = sizeof(amdsmi_fabric_info_t) == kAmdSmiFabricInfo16GpuSize;
constexpr bool amdSmiFabricLayoutIsExtendedUnion = kAmdSmiFabricHeaderIsExtended;
static_assert(amdSmiFabricLayoutIs8Gpu || amdSmiFabricLayoutIs16Gpu || amdSmiFabricLayoutIsExtendedUnion,
              "unsupported amdsmi fabric layout");
#endif

/*************************************************************************
 * AMD SMI Fabric Info Cache
 *
 * Similar to ncclNvmlDeviceInfo for NVML, this structure caches fabric
 * information per device for quick access during topology discovery.
 ************************************************************************/

#define AMDSMI_FABRIC_INFO_VERSION_1 1
#define AMDSMI_FABRIC_INFO_CURRENT_VERSION AMDSMI_FABRIC_INFO_VERSION_1

// Sentinel amd_smi leaves in numeric fabric fields it could not source from sysfs
constexpr uint32_t kAmdSmiFabricVersionUnreported = 0xFFFFFFFFu;

// amd_smi never populates amdsmi_fabric_info_t's version field, so an unreported value
// has to be read as v1 rather than as a reason to discard an otherwise valid payload.
// A version the library does claim, but that we cannot interpret, is still refused.
inline bool amdSmiFabricVersionUsable(uint32_t version) {
  return version == kAmdSmiFabricVersionUnreported || version == AMDSMI_FABRIC_INFO_CURRENT_VERSION;
}

// Fabric is usable only over a link type we drive, and only once the accelerator has
// reached a state where its vPoD can carry traffic.
//
// AMDSMI_FABRIC_TYPE_UALLINK is deprecated in favour of the correctly spelled
// AMDSMI_FABRIC_TYPE_UALINK, but only the former exists in amd_smi before 27.0 and
// the latter is an alias for it after, so the old name is the one that compiles
// against every header we support.
inline bool amdSmiFabricStateUsable(amdsmi_fabric_type_t type, amdsmi_fabric_accelerator_vpod_state_t state) {
  return (type == AMDSMI_FABRIC_TYPE_UALOE || type == AMDSMI_FABRIC_TYPE_UALLINK) &&
         (state == AMDSMI_FABRIC_ACCELERATOR_VPOD_STATE_ACTIVE || state == AMDSMI_FABRIC_ACCELERATOR_VPOD_STATE_READY);
}

/*************************************************************************
 * amdsmi_fabric_info_t layout compatibility
 *
 * amd_smi 27.0 flattened this struct. The version moved from a nested
 * fabric_info.version to a top-level fabric_version, and the payload from
 * fabric_info.fabric_version.v1 to fabric_info.v1 -- note that fabric_version
 * names different things either side of the change. The version and payload
 * offsets did not move (bytes 8 and 12), so the shape change itself is only a
 * source-level rename; the ABI guard above handles payload capacity separately.
 *
 * Detect the shape rather than test a version macro, so a header that carries
 * the change under any version still resolves correctly. Only the flattened
 * layout has a top-level integral fabric_version; in the nested layout that name
 * exists solely inside fabric_info, as a union.
 ************************************************************************/
template <typename T, typename = void>
struct amdSmiFabricInfoIsFlat : std::false_type {};

template <typename T>
struct amdSmiFabricInfoIsFlat<T, std::void_t<decltype(std::declval<const T&>().fabric_version)>>
  : std::is_integral<std::decay_t<decltype(std::declval<const T&>().fabric_version)>> {};

// Templates so that if constexpr discards the branch that does not compile against
// the header in use; in a non-template function both branches are type-checked.
template <typename FabricInfoT>
inline uint32_t amdSmiFabricInfoVersion(const FabricInfoT& info) {
  if constexpr (amdSmiFabricInfoIsFlat<FabricInfoT>::value) {
    return info.fabric_version;
  } else {
    return info.fabric_info.version;
  }
}

template <typename FabricInfoT>
inline auto amdSmiFabricInfoV1(const FabricInfoT& info) {
  if constexpr (amdSmiFabricInfoIsFlat<FabricInfoT>::value) {
    return &info.fabric_info.v1;
  } else {
    return &info.fabric_info.fabric_version.v1;
  }
}

// amd_smi 26.x used both supported payload sizes under the same SONAME. Use a
// maximum-sized canary buffer so either runtime can write safely, then identify
// how much it wrote. Both implementations value-initialize a local struct and
// assign the complete object, making the final 32 bytes zero only for the
// 16-GPU runtime.
constexpr unsigned char kAmdSmiFabricBufferCanary = 0xA5;

// Must cover the declared struct: amdSmiFabricInfoBufferAsInfo casts the array to amdsmi_fabric_info_t*.
// No slack past that, so on a non-extended header the detector's top window is empty and sees no over-write.
constexpr size_t kAmdSmiFabricInfoBufferSize =
  kAmdSmiFabricHeaderIsExtended ? sizeof(amdsmi_fabric_info_t) : kAmdSmiFabricInfo16GpuSize;

struct alignas(amdsmi_fabric_info_t) amdSmiFabricInfoBuffer {
  unsigned char bytes[kAmdSmiFabricInfoBufferSize];
};

enum class amdSmiFabricRuntimeLayout {
  EightGpu,
  SixteenGpu,
  ExtendedUnion,
  Unknown,
};

// Zero the request header so it matches the per-device call; the payload stays canary by design.
inline void amdSmiPrepareFabricInfoBuffer(amdSmiFabricInfoBuffer& buffer) {
  memset(buffer.bytes, kAmdSmiFabricBufferCanary, sizeof(buffer.bytes));
  memset(buffer.bytes, 0, kAmdSmiFabricV1PayloadBegin);
}

inline amdsmi_fabric_info_t* amdSmiFabricInfoBufferAsInfo(amdSmiFabricInfoBuffer& buffer) {
  return reinterpret_cast<amdsmi_fabric_info_t*>(buffer.bytes);
}

inline bool amdSmiFabricWindowAllCanary(const amdSmiFabricInfoBuffer& buffer, size_t begin, size_t end) {
  for (size_t i = begin; i < end; ++i) {
    if (buffer.bytes[i] != kAmdSmiFabricBufferCanary) {
      return false;
    }
  }
  return true;
}

inline bool amdSmiFabricWindowNoCanary(const amdSmiFabricInfoBuffer& buffer, size_t begin, size_t end) {
  for (size_t i = begin; i < end; ++i) {
    if (buffer.bytes[i] == kAmdSmiFabricBufferCanary) {
      return false;
    }
  }
  return true;
}

static_assert(kAmdSmiFabricV1PayloadBegin < kAmdSmiFabricV1PayloadEnd &&
                kAmdSmiFabricV1PayloadEnd < kAmdSmiFabricReserved8GpuEnd &&
                kAmdSmiFabricReserved8GpuEnd < kAmdSmiFabricInfo8GpuSize &&
                kAmdSmiFabricInfo8GpuSize < kAmdSmiFabricReserved16GpuEnd &&
                kAmdSmiFabricReserved16GpuEnd < kAmdSmiFabricInfo16GpuSize &&
                kAmdSmiFabricInfo16GpuSize <= kAmdSmiFabricInfoBufferSize,
              "fabric probe windows are out of order");

// Write extents: 256 = 27.x field-wise, 288 = 8-GPU whole-object, 320 = 16-GPU whole-object.
// Confirmation reads only the reserved windows, which every writer zero-fills. The v1 payload is
// live data that can legitimately hold a 0xA5 byte, so it is only tested for having been touched.
inline amdSmiFabricRuntimeLayout amdSmiDetectFabricRuntimeLayout(const amdSmiFabricInfoBuffer& buffer) {
  const bool wroteV1 =
    !amdSmiFabricWindowAllCanary(buffer, kAmdSmiFabricV1PayloadBegin, kAmdSmiFabricV1PayloadEnd);
  const bool wrote8GpuTail =
    amdSmiFabricWindowNoCanary(buffer, kAmdSmiFabricV1PayloadEnd, kAmdSmiFabricReserved8GpuEnd);
  const bool wrote16GpuTail =
    amdSmiFabricWindowNoCanary(buffer, kAmdSmiFabricInfo8GpuSize, kAmdSmiFabricReserved16GpuEnd);
  const bool nothingBeyond16Gpu =
    amdSmiFabricWindowAllCanary(buffer, kAmdSmiFabricInfo16GpuSize, kAmdSmiFabricInfoBufferSize);

  if (wroteV1 && amdSmiFabricWindowAllCanary(buffer, kAmdSmiFabricV1PayloadEnd, kAmdSmiFabricInfo8GpuSize)) {
    return amdSmiFabricRuntimeLayout::ExtendedUnion;
  }
  if (wroteV1 && wrote8GpuTail &&
      amdSmiFabricWindowAllCanary(buffer, kAmdSmiFabricInfo8GpuSize, kAmdSmiFabricInfo16GpuSize)) {
    return amdSmiFabricRuntimeLayout::EightGpu;
  }
  if (wroteV1 && wrote8GpuTail && wrote16GpuTail && nothingBeyond16Gpu) {
    return amdSmiFabricRuntimeLayout::SixteenGpu;
  }
  return amdSmiFabricRuntimeLayout::Unknown;
}

// amd_smi 27.0 also changed amdsmi_fabric_telem_id_to_string from returning the name
// to writing it through an out-parameter. The two are not call-compatible and we reach
// it through dlopen, so the choice has to follow the version the loaded runtime
// reports. An unknown version must assume the out-parameter form: calling a 27+
// implementation the old way leaves it writing through an uninitialized pointer,
// whereas calling an older one the new way merely leaves the name unwritten.
constexpr uint32_t kAmdSmiLibVersionUnknown = 0;
constexpr uint32_t kAmdSmiTelemOutParamMajor = 27;

inline bool amdSmiTelemIdUsesOutParam(uint32_t libMajor) {
  return libMajor == kAmdSmiLibVersionUnknown || libMajor >= kAmdSmiTelemOutParamMajor;
}

struct amdsmiFabricDeviceInfo {
  bool fabricSupported; //!< Whether UALoE fabric is available
  amdsmi_fabric_type_t fabricType; //!< Fabric type (UALOE or UALLINK)
  amdsmi_fabric_accelerator_vpod_state_t state; //!< Accelerator vPOD state
  uint32_t acceleratorId; //!< Accelerator ID in fabric
  uint32_t bandwidth; //!< Bandwidth in MB/s (amd-smi documents Mb/s, but the value is MB/s)
  uint32_t latency; //!< Latency in nanoseconds
  uint8_t clusterUuid[16]; //!< Physical POD ID (128-bit UUID)
  uint32_t ppodSize; //!< Physical POD size
  uint32_t cliqueId; //!< Virtual POD ID
  uint32_t vpodSize; //!< Virtual POD size
};

constexpr float kAmdSmiFabricMBpsPerGBps = 1000.0f;

inline const char* amdSmiFabricStateName(amdsmi_fabric_accelerator_vpod_state_t state) {
  switch (state) {
  case AMDSMI_FABRIC_ACCELERATOR_VPOD_STATE_UNCONFIGURED:
    return "UNCONFIGURED";
  case AMDSMI_FABRIC_ACCELERATOR_VPOD_STATE_CONFIGURED:
    return "CONFIGURED";
  case AMDSMI_FABRIC_ACCELERATOR_VPOD_STATE_READY:
    return "READY";
  case AMDSMI_FABRIC_ACCELERATOR_VPOD_STATE_ACTIVE:
    return "ACTIVE";
  case AMDSMI_FABRIC_ACCELERATOR_VPOD_STATE_ERROR:
    return "ERROR";
  default:
    return "UNKNOWN";
  }
}

/**
 * @brief Describe a GPU's fabric state for appending to a HIP failure message
 *
 * Compares the state cached at init with a read taken after the failure, so a
 * vPoD that dropped out of ACTIVE, lost bandwidth (a drained or down port), or
 * was reassigned shows up next to the HIP error rather than only in AFM logs.
 *
 * @param[in] atInit State cached by amd_smi_ensureFabricInitialized()
 * @param[in] now State read after the failure, or nullptr if that read failed
 * @param[in] busId PCI bus ID of the failing GPU, for the message
 * @param[out] note Receives the text, starting with a space, or "" when the GPU
 *             was not on the fabric at init and is not on it now
 * @param[in] len Size of note
 */
inline void amdSmiFabricFormatErrorNote(const amdsmiFabricDeviceInfo& atInit, const amdsmiFabricDeviceInfo* now,
                                        const char* busId, char* note, size_t len) {
  if (len == 0) return;
  note[0] = '\0';
  if (now == nullptr) {
    if (atInit.fabricSupported) {
      snprintf(note, len, " [fabric %s: state read failed after the error, was %s at init; check AFM/IFoE and dmesg]",
               busId, amdSmiFabricStateName(atInit.state));
    }
    return;
  }
  if (!atInit.fabricSupported && !now->fabricSupported && atInit.state == now->state) return;
  const bool changed = atInit.fabricSupported != now->fabricSupported || atInit.state != now->state ||
                       atInit.bandwidth != now->bandwidth || atInit.cliqueId != now->cliqueId ||
                       atInit.vpodSize != now->vpodSize;
  if (changed) {
    snprintf(note, len,
             " [fabric %s changed since init: state %s->%s, bw %.1f->%.1f GB/s, vPoD %u size %u->%u size %u; "
             "check AFM/IFoE and dmesg]",
             busId, amdSmiFabricStateName(atInit.state), amdSmiFabricStateName(now->state),
             atInit.bandwidth / kAmdSmiFabricMBpsPerGBps, now->bandwidth / kAmdSmiFabricMBpsPerGBps, atInit.cliqueId,
             atInit.vpodSize, now->cliqueId, now->vpodSize);
  } else {
    snprintf(note, len, " [fabric %s: state %s, bw %.1f GB/s, vPoD %u size %u, unchanged since init]", busId,
             amdSmiFabricStateName(now->state), now->bandwidth / kAmdSmiFabricMBpsPerGBps, now->cliqueId,
             now->vpodSize);
  }
}

// Sized to match NCCL_MAX_LOCAL_RANKS so every local GPU can cache fabric info.
constexpr int amdsmiFabricMaxDevices = NCCL_MAX_LOCAL_RANKS;
extern int amdsmiFabricDeviceCount;
extern struct amdsmiFabricDeviceInfo amdsmiFabricDevices[amdsmiFabricMaxDevices];

/*************************************************************************
 * Existing AMD SMI Wrapper Functions
 ************************************************************************/

ncclResult_t amd_smi_init();
ncclResult_t amd_smi_shutdown();
ncclResult_t amd_smi_getNumDevice(uint32_t* num_devs);
ncclResult_t amd_smi_getDevicePciBusIdString(uint32_t deviceIndex, char* pciBusId, size_t len);
ncclResult_t amd_smi_getDeviceIndexByPciBusId(const char* pciBusId, uint32_t* deviceIndex);
ncclResult_t amd_smi_getLinkInfo(int srcDev, int dstDev, amdsmi_link_type_t* type, int* hops, int* count);
ncclResult_t amd_smi_getFirmwareVersion(uint32_t deviceIndex, uint64_t* fwVersion);
/*************************************************************************
 * UALoE Fabric Wrapper Functions
 *
 * These functions wrap the AMD SMI fabric APIs, following the pattern
 * established by nvmlwrap.h for NVML. They provide:
 * - Graceful fallback when fabric is not supported
 * - Error conversion to ncclResult_t
 * - Thread-safe access to fabric information
 ************************************************************************/

/**
 * @brief Ensure fabric subsystem is initialized and info is cached
 *
 * Similar to ncclNvmlEnsureInitialized() for NVML. Initializes the fabric
 * subsystem and caches fabric info for all devices. Thread-safe.
 *
 * @return ncclResult_t ncclSuccess on success
 */
ncclResult_t amd_smi_ensureFabricInitialized();

/**
 * @brief Check if UALoE fabric is supported and active on the system
 *
 * @param[in] deviceIndex GPU device index
 * @param[out] supported Set to true if UALoE fabric is available and active
 * @return ncclResult_t ncclSuccess on success
 */
ncclResult_t amd_smi_isFabricSupported(uint32_t deviceIndex, bool* supported);

/**
 * @brief Get cached fabric device info
 *
 * Returns cached fabric information for quick access during topology discovery.
 * Must call amd_smi_ensureFabricInitialized() first.
 *
 * @param[in] deviceIndex GPU device index
 * @param[out] info Pointer to fabric device info structure
 * @return ncclResult_t ncclSuccess on success
 */
ncclResult_t amd_smi_getFabricDeviceInfo(uint32_t deviceIndex, struct amdsmiFabricDeviceInfo* info);

/**
 * @brief Category mask selecting every telemetry category amd_smi defines
 *
 * UALOE, Switch, Crypto, PFC, NetPort and the two derived sets occupy a dense
 * 0..MAX-1 range, so the full mask is derived from the enum rather than OR-ing
 * the names. That keeps it correct if a category is added, and avoids depending
 * on AMDSMI_FABRIC_TELEMETRY_CATEGORY_MASK(), which only the compat block above
 * is guaranteed to define.
 */
constexpr uint32_t kAmdSmiFabricTelemetryAllCategories = (1u << AMDSMI_FABRIC_TELEMETRY_CATEGORY_MAX) - 1u;

/*************************************************************************
 * Fabric telemetry sample reduction
 *
 * Everything below turns one raw telemetry sample into a reportable summary. It
 * is deliberately free of amd_smi calls, locks and logging so the part of the
 * feature that is easy to get wrong -- cumulative-counter differencing, baseline
 * invalidation, generation-count staleness -- can be exercised without a fabric.
 * The session plumbing in amdsmi_wrap.cc supplies the samples and does the logging.
 ************************************************************************/

// Floor on the sampling period. One sample reads every counter of every category
// of every device (~12k values per GPU) over the IFoE config character device, so
// an unbounded period would let a diagnostic aid disturb the fabric it measures.
constexpr int64_t kAmdSmiFabricTelemetryMinIntervalMs = 100;

// Ceiling on the sampling period. steady_clock counts nanoseconds in a signed 64-bit
// count, so a period past about 9.2e12 ms overflows the deadline wait_for() computes
// from it; the wait then expires immediately and the sampler spins, reading the fabric
// flat out while holding its locks. An hour is already past the point of usefulness --
// the closing report covers the whole run, so a period longer than the process merely
// removes the periodic reports -- and leaves six orders of magnitude of headroom.
constexpr int64_t kAmdSmiFabricTelemetryMaxIntervalMs = 3600000;

// Counters reported per category per sample. A category holds up to a few thousand
// counters and an active fabric moves hundreds of them per interval, so a report
// carries only the largest movers.
constexpr int kAmdSmiFabricTelemetryTopMovers = 3;

constexpr size_t kAmdSmiFabricTelemetryLabelSize = sizeof(amdsmi_fabric_label_t::text);

/**
 * @brief Clamp a requested sampling period to one that is safe to use
 *
 * @param[in] requestedMs Period as configured
 * @return The period to sample at, or 0 if telemetry should stay off
 */
inline int64_t amdSmiFabricTelemetryResolveIntervalMs(int64_t requestedMs) {
  if (requestedMs <= 0) return 0;
  if (requestedMs < kAmdSmiFabricTelemetryMinIntervalMs) return kAmdSmiFabricTelemetryMinIntervalMs;
  return requestedMs > kAmdSmiFabricTelemetryMaxIntervalMs ? kAmdSmiFabricTelemetryMaxIntervalMs : requestedMs;
}

inline const char* amdSmiFabricTelemetryCategoryName(unsigned category) {
  switch (category) {
  case AMDSMI_FABRIC_TELEMETRY_CATEGORY_UALOE: return "UALOE";
  case AMDSMI_FABRIC_TELEMETRY_CATEGORY_SWITCH: return "Switch";
  case AMDSMI_FABRIC_TELEMETRY_CATEGORY_CRYPTO: return "Crypto";
  case AMDSMI_FABRIC_TELEMETRY_CATEGORY_PFC: return "PFC";
  case AMDSMI_FABRIC_TELEMETRY_CATEGORY_NETPORT: return "NetPort";
  case AMDSMI_FABRIC_TELEMETRY_CATEGORY_DERIVED_UALOE: return "DerivedUALOE";
  case AMDSMI_FABRIC_TELEMETRY_CATEGORY_DERIVED_NETPORT: return "DerivedNetPort";
  default: return "Unknown";
  }
}

struct amdsmiFabricTelemetryMover {
  const char* name; //!< Counter name, owned by the name lookup (statically allocated by amd_smi)
  char instance[kAmdSmiFabricTelemetryLabelSize + 1]; //!< Owning instance, NUL-terminated
  uint64_t delta;                                     //!< Increase since the previous sample
};

// amd_smi instance labels are a fixed char array that need not be NUL-terminated,
// so they cannot be handed to anything that expects a C string as-is.
inline void amdSmiFabricTelemetryCopyLabel(char (&dst)[kAmdSmiFabricTelemetryLabelSize + 1], const char* src) {
  memcpy(dst, src, kAmdSmiFabricTelemetryLabelSize);
  dst[kAmdSmiFabricTelemetryLabelSize] = '\0';
}

// Keep the `capacity` largest deltas, largest first.
inline void amdSmiFabricTelemetryRecordMover(amdsmiFabricTelemetryMover* top, int capacity,
                                             const amdsmiFabricTelemetryMover& candidate) {
  if (top[capacity - 1].delta >= candidate.delta) return;
  top[capacity - 1] = candidate;
  for (int slot = capacity - 1; slot > 0 && top[slot - 1].delta < top[slot].delta; slot--) {
    std::swap(top[slot - 1], top[slot]);
  }
}

/**
 * @brief Identity of the instance a counter belongs to
 *
 * Folds the category, the instance's logical index and its label into one value, so
 * a baseline slot can be checked against the counter now occupying it. The instance
 * has to be part of this: two instances of the same kind carry identical item IDs, so
 * an ID alone would not tell netport6 from netport7. The logical index is included
 * because the label is not guaranteed to be populated, and an unset one is the same
 * empty string for every instance in the category.
 *
 * @param[in] category Category the instance belongs to
 * @param[in] logicalIdx Instance's logical index within the category
 * @param[in] instanceName Instance label, which need not be NUL terminated
 * @return Hash of the three, for use with amdSmiFabricTelemetryItemKey()
 */
inline uint64_t amdSmiFabricTelemetryInstanceKey(unsigned category, unsigned logicalIdx,
                                                 const char* instanceName) {
  uint64_t hash = 14695981039346656037ull ^ category; // FNV-1a basis
  hash = (hash ^ logicalIdx) * 1099511628211ull;
  for (size_t i = 0; i < kAmdSmiFabricTelemetryLabelSize && instanceName[i] != '\0'; i++) {
    hash = (hash ^ (unsigned char)instanceName[i]) * 1099511628211ull;
  }
  return hash;
}

/**
 * @brief Identity of one counter within a sample
 *
 * @param[in] instanceKey Result of amdSmiFabricTelemetryInstanceKey()
 * @param[in] telemId Counter ID within that instance
 * @return Hash identifying the counter
 */
inline uint64_t amdSmiFabricTelemetryItemKey(uint64_t instanceKey, uint64_t telemId) {
  return (instanceKey ^ telemId) * 1099511628211ull;
}

/**
 * @brief Running per-device reference point that samples are compared against
 *
 * `values` holds the previous sample flattened in category/instance/item traversal
 * order, which keeps the per-tick cost to a walk rather than a per-counter map
 * lookup. A flat index is only a valid counter identity while the sample keeps its
 * shape, so `keys` records which counter each slot describes. Comparing it catches
 * any reshuffle, including ones that leave the total count unchanged and so would
 * be invisible to a size check: a category losing an item while another gains one,
 * or instances being reordered.
 */
struct amdsmiFabricTelemetryBaseline {
  std::vector<uint64_t> values;
  std::vector<uint64_t> keys; //!< amdSmiFabricTelemetryItemKey() of the counter in each slot
  uint64_t generation[AMDSMI_FABRIC_TELEMETRY_CATEGORY_MAX];
  bool established; //!< False until a full sample has been recorded to compare against
};

/**
 * @brief What one category contributed to a sample
 */
struct amdsmiFabricTelemetryCategoryReport {
  unsigned category;
  uint64_t generation;
  int itemCount;    //!< Counters present across every instance of the category
  int changedCount; //!< Counters that increased since the previous sample
  int moverCount;   //!< Valid entries in `movers`
  bool stale;       //!< Generation count did not advance, so the firmware published nothing new
  amdsmiFabricTelemetryMover movers[kAmdSmiFabricTelemetryTopMovers];
};

using amdsmiFabricTelemetryNameFn = const char* (*)(uint64_t telemId);

/**
 * @brief Compare a sample against the baseline and summarize what moved
 *
 * Counters are cumulative since firmware boot, so the reportable quantity is the
 * difference between samples. The first call after a start, or after the sample
 * layout changes, only records values and reports no deltas.
 *
 * @param[in] telemetry Sample to reduce
 * @param[in,out] baseline Reference point, advanced to this sample on return
 * @param[in] nameFn Resolves a counter ID to a name; must not return nullptr
 * @param[out] reports One entry per category present, so it must have room for
 * AMDSMI_FABRIC_TELEMETRY_CATEGORY_MAX entries
 * @return Number of entries written to `reports`
 */
inline int amdSmiFabricTelemetryDiff(const amdsmi_fabric_telemetry_t* telemetry,
                                     amdsmiFabricTelemetryBaseline* baseline,
                                     amdsmiFabricTelemetryNameFn nameFn,
                                     amdsmiFabricTelemetryCategoryReport* reports) {
  const bool rebaseline = !baseline->established;
  const size_t previousCount = baseline->values.size();
  size_t flat = 0;
  int reportCount = 0;
  bool reshuffled = false;

  for (unsigned cat = 0; cat < AMDSMI_FABRIC_TELEMETRY_CATEGORY_MAX; cat++) {
    const amdsmi_fabric_telemetry_dataset_t* dataset = telemetry->datasets[cat];
    if (dataset == nullptr) continue;

    // The firmware republishes a whole dataset under a new generation count, so an
    // unchanged count means there is nothing new to report. The values are still
    // walked, because skipping them would misalign every later category's flat index.
    const bool stale = !rebaseline && dataset->generation_count == baseline->generation[cat];
    baseline->generation[cat] = dataset->generation_count;

    amdsmiFabricTelemetryCategoryReport* report = &reports[reportCount++];
    *report = {};
    report->category = cat;
    report->generation = dataset->generation_count;
    report->stale = stale;

    for (unsigned i = 0; dataset->instances != nullptr && i < dataset->instance_count; i++) {
      const amdsmi_fabric_telemetry_instance_t* inst = &dataset->instances[i];
      if (inst->items == nullptr) continue;
      const uint64_t instanceKey = amdSmiFabricTelemetryInstanceKey(cat, inst->logical_idx, inst->name.text);

      for (unsigned k = 0; k < inst->item_count; k++) {
        const uint64_t value = inst->items[k].value;
        const uint64_t key = amdSmiFabricTelemetryItemKey(instanceKey, inst->items[k].id);
        report->itemCount++;

        if (flat >= baseline->values.size()) {
          baseline->values.push_back(value);
          baseline->keys.push_back(key);
          flat++;
          continue;
        }
        // This slot now describes a different counter, so its recorded value belongs
        // to an unrelated one. Noted rather than acted on here; the whole baseline is
        // discarded below, which is simpler than reasoning about a partial shift.
        if (baseline->keys[flat] != key) reshuffled = true;
        baseline->keys[flat] = key;
        const uint64_t prev = baseline->values[flat];
        baseline->values[flat] = value;
        flat++;

        // A value that went backwards means the firmware restarted; treat it as a new
        // reference point rather than reporting a huge wrapped delta.
        if (stale || rebaseline || value <= prev) continue;

        report->changedCount++;
        amdsmiFabricTelemetryMover mover = {nameFn(inst->items[k].id), {}, value - prev};
        amdSmiFabricTelemetryCopyLabel(mover.instance, inst->name.text);
        amdSmiFabricTelemetryRecordMover(report->movers, kAmdSmiFabricTelemetryTopMovers, mover);
        if (report->moverCount < kAmdSmiFabricTelemetryTopMovers) report->moverCount++;
      }
    }
  }

  // Trim entries describing counters the sample no longer carries. Growth already
  // appended, so this only ever shrinks.
  baseline->values.resize(flat);
  baseline->keys.resize(flat);

  // Any change in shape shifts flat indices, so the deltas computed above compared
  // unrelated counters. Both halves are needed: the key check catches reshuffles
  // within the walked slots, and the count check catches a sample that grew or shrank
  // past them. The count comes from before this walk, since the walk itself appends.
  // A rebaseline walk is exempt: it reported nothing to begin with, and the vectors
  // now hold the sample exactly, so it becomes the new reference point.
  if (!rebaseline && (reshuffled || flat != previousCount)) {
    baseline->established = false;
    for (int r = 0; r < reportCount; r++) {
      reports[r].changedCount = 0;
      reports[r].moverCount = 0;
    }
  } else {
    baseline->established = true;
  }
  return reportCount;
}

/**
 * @brief Add a device to the process-wide fabric telemetry session
 *
 * A no-op unless RCCL_FABRIC_TELEMETRY_ENABLE is set. Adding the first device
 * starts the sampler thread, which logs what moved every
 * RCCL_FABRIC_TELEMETRY_INTERVAL_MS.
 *
 * Only the devices passed here are sampled, so a process reports on the GPUs it
 * actually uses rather than on every GPU in the node. Without that, each rank of
 * an n-GPU job would sample all n devices and emit n duplicate log streams.
 *
 * The telemetry allocation is per device and reference counted, not per
 * communicator: several communicators (and every split) can share a device.
 *
 * Always returns ncclSuccess: telemetry is diagnostic, so being unable to collect
 * it disables the feature instead of failing communicator creation.
 *
 * @param[in] deviceIndex amd_smi device index to sample, as returned by
 * amd_smi_getDeviceIndexByPciBusId()
 * @param[in] commHash hash of the calling communicator, tagged onto this device's
 * report lines so they can be correlated with the rest of its init logging
 * @param[in] rank the caller's rank within that communicator, tagged on alongside
 * the hash because the device index alone does not say which rank owns the GPU.
 * The counters are per device, so a device shared by several communicators keeps
 * the identity of whichever opened it.
 * @param[out] acquired Set to true if a reference was taken, meaning the caller
 * owes a matching amd_smi_fabricTelemetryRelease() for the same device. False if
 * telemetry is off or this device cannot supply it, in which case no release is
 * needed.
 * @return ncclResult_t ncclSuccess
 */
ncclResult_t amd_smi_fabricTelemetryAcquire(uint32_t deviceIndex, uint64_t commHash, int rank, bool* acquired);

/**
 * @brief Drop a reference taken by amd_smi_fabricTelemetryAcquire()
 *
 * A device's last reference logs a closing report and frees its telemetry storage;
 * the session's last device stops the sampler thread. Must only be called with a
 * device index whose acquire set *acquired.
 *
 * The closing report covers the whole time the device was sampled rather than just
 * the last period, so a run too short for the firmware to publish more than one
 * generation still produces output where the periodic ticks found nothing new.
 *
 * @param[in] deviceIndex the index passed to the matching acquire
 * @return ncclResult_t ncclSuccess
 */
ncclResult_t amd_smi_fabricTelemetryRelease(uint32_t deviceIndex);

/**
 * @brief Allocate storage for fabric telemetry data
 *
 * @param[in] deviceIndex GPU device index
 * @param[in] categoryMask Bitmask of telemetry categories
 * @param[out] telemetry Pointer to allocated telemetry structure
 * @return ncclResult_t ncclSuccess on success
 */
ncclResult_t amd_smi_allocFabricTelemetry(uint32_t deviceIndex, uint32_t categoryMask,
                                          amdsmi_fabric_telemetry_t** telemetry);

/**
 * @brief Get fabric telemetry data
 *
 * @param[in] deviceIndex GPU device index
 * @param[in,out] telemetry Pre-allocated telemetry structure to populate
 * @return ncclResult_t ncclSuccess on success
 */
ncclResult_t amd_smi_getFabricTelemetryData(uint32_t deviceIndex, amdsmi_fabric_telemetry_t* telemetry);

/**
 * @brief Free fabric telemetry storage
 *
 * @param[in] deviceIndex GPU device index
 * @param[in] telemetry Telemetry structure to free
 * @return ncclResult_t ncclSuccess on success
 */
ncclResult_t amd_smi_freeFabricTelemetry(uint32_t deviceIndex, amdsmi_fabric_telemetry_t* telemetry);

/**
 * @brief Get string name for a telemetry item ID
 *
 * @param[in] telemId Telemetry item ID
 * @return const char* String name or "UNKNOWN"
 */
const char* amd_smi_fabricTelemIdToString(uint64_t telemId);

/**
 * @brief Get fabric bandwidth for XGMI speed calculations
 *
 * Returns the fabric-reported bandwidth if UALoE is available,
 * otherwise returns 0 to indicate fallback to arch-based defaults.
 *
 * @param[in] deviceIndex GPU device index
 * @param[out] bandwidthMBps Bandwidth in MB/s (0 if fabric not available)
 * @return ncclResult_t ncclSuccess on success
 */
ncclResult_t amd_smi_getFabricBandwidth(uint32_t deviceIndex, uint32_t* bandwidthMBps);

/*************************************************************************
 * RAS Diagnostics Queries
 *
 * Used by src/ras/diagnostics_gpu.cc. They load amd_smi on first use,
 * independent of RCCL_USE_AMD_SMI_LIB, take busIdToInt64() bus IDs, and
 * return ncclSystemError when a value is unavailable.
 ************************************************************************/

struct amdsmiDiagEccCounts {
  uint64_t correctable; //!< Accumulated correctable errors
  uint64_t uncorrectable; //!< Accumulated uncorrectable errors
  uint64_t deferred; //!< Accumulated deferred errors (detected, not corrected)
};

struct amdsmiDiagXgmiLinks {
  int nLinks; //!< Links reported up or down; disabled links are not counted
  int nDown; //!< Links reported down
};

/**
 * @brief Load amd_smi up front; the queries otherwise load it on first use
 */
ncclResult_t amd_smi_diagInit();

/**
 * @brief Number of AMD GPUs on the node, independent of HIP_VISIBLE_DEVICES
 */
ncclResult_t amd_smi_diagGpuCount(uint32_t* count);

/**
 * @brief Market name of the GPU, e.g. "AMD Instinct MI355X"
 */
ncclResult_t amd_smi_diagGpuModel(int64_t busId, char* model, size_t len);

/**
 * @brief Version of the amdgpu kernel driver that serves the GPU, e.g. "6.19.14.31400000"
 */
ncclResult_t amd_smi_diagDriverVersion(int64_t busId, char* version, size_t len);

/**
 * @brief Accumulated ECC error counts of the GPU, summed over all memory blocks
 */
ncclResult_t amd_smi_diagEccCounts(int64_t busId, struct amdsmiDiagEccCounts* counts);

/**
 * @brief Number of XGMI links of the GPU and how many of them are down
 */
ncclResult_t amd_smi_diagXgmiLinks(int64_t busId, struct amdsmiDiagXgmiLinks* links);
#endif // AMDSMI_WRAP_H_
