/*
 * Copyright Advanced Micro Devices, Inc.
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef __SMI_NIC_INTERFACE_H__
#define __SMI_NIC_INTERFACE_H__

#ifdef __cplusplus
extern "C" {
#endif

#include <linux/ethtool.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define SMI_NIC_MAX_STRING_LENGTH 256
#define SMI_NIC_MAX_DEVICES 64
#define SMI_NIC_MAX_STATISTICS 256
#define SMI_NIC_MAX_PORTS 32
#define SMI_NIC_MAX_RDMA_DEV 32
#define SMI_NIC_MAX_FW_VERSIONS 64
#define SMI_NIC_MAX_SENSORS 128
#define SMI_NIC_REPORTER_NAME_LENGTH 64

/**
 * @brief NIC Link Types for topology
 */
typedef enum {
  SMI_NIC_LINK_TYPE_UNKNOWN,  //!< Unknown link type
  SMI_NIC_LINK_TYPE_PCIE,     //!< Same PCIe switch
  SMI_NIC_LINK_TYPE_NUMA,     //!< Same NUMA node, different PCIe switch
  SMI_NIC_LINK_TYPE_XNUMA     //!< Different NUMA nodes
} smi_nic_link_type_t;

typedef enum {
  SMI_NIC_STATUS_SUCCESS = 0,           //!< API completed successfully
  SMI_NIC_STATUS_ERROR = 1,             //!< Generic error
  SMI_NIC_STATUS_WRONG_PARAM = 2,       //!< Wrong parameter provided
  SMI_NIC_STATUS_NOT_FOUND = 3,         //!< NIC not found
  SMI_NIC_STATUS_NO_RESOURCE = 4,       //!< Memory allocation failed
  SMI_NIC_STATUS_NOT_SUPPORTED = 5,     //!< API not supported
  SMI_NIC_STATUS_NOT_INIT = 6,          //!< Not initialized
  SMI_NIC_STATUS_NO_DATA = 7,           //!< Requested data not found
  SMI_NIC_STATUS_DRIVER_NOT_LOADED = 8  //!< Required driver not loaded
} smi_nic_status_t;

/**
 * @brief Firmware version types from devlink
 */
typedef enum {
  SMI_NIC_FW_VERSION_TYPE_FIXED,    //!< Fixed (hardware) firmware version
  SMI_NIC_FW_VERSION_TYPE_RUNNING,  //!< Currently running firmware version
  SMI_NIC_FW_VERSION_TYPE_STORED    //!< Stored (pending) firmware version
} smi_nic_fw_version_type_t;

/**
 * @struct smi_nic_fw_version_t
 * @brief A single firmware version entry
 */
typedef struct {
  smi_nic_fw_version_type_t type;
  char name[SMI_NIC_MAX_STRING_LENGTH];
  char version[SMI_NIC_MAX_STRING_LENGTH];
} smi_nic_fw_version_t;

/**
 * @struct smi_nic_fw_info_t
 * @brief Firmware version information from devlink
 */
typedef struct {
  uint32_t count;
  smi_nic_fw_version_t versions[SMI_NIC_MAX_FW_VERSIONS];
} smi_nic_fw_info_t;

/**
 * @brief NIC vendors
 */
typedef enum {
  SMI_NIC_VENDOR_UNKNOWN,  //!< Unknown NIC vendor
  SMI_NIC_VENDOR_AMD,      //!< AMD NIC vendor
  SMI_NIC_VENDOR_BROADCOM  //!< Broadcom NIC vendor
} smi_nic_vendor_t;

/**
 * @brief Kinds of NIC
 *
 * The values are those of amdsmi_nic_type_t and must stay in sync with it.
 */
typedef enum {
  SMI_NIC_KIND_UNKNOWN = 0,  //!< Unknown kind
  SMI_NIC_KIND_AINIC = 1,    //!< AMD Pensando AINIC
  SMI_NIC_KIND_UALOE = 2,    //!< UALoE accelerator-fabric endpoint (the ifoe driver)
  SMI_NIC_KIND_OTHER = 3     //!< Any other vendor
} smi_nic_kind_t;

/**
 * @struct smi_nic_discovery_t
 * @brief Structure about discovered NIC devices
 *
 * Contains information about detected network interface cards, including their count
 * and details for each device such as PCI BDF, vendor and kind.
 *
 * @var smi_nic_discovery_t::count
 * Number of NIC devices discovered
 * @var smi_nic_discovery_t::devices
 * Array containing details for each discovered NIC device
 */
typedef struct {
  uint32_t count;
  struct {
    char bdf[SMI_NIC_MAX_STRING_LENGTH];  //!< PCI BDF
    smi_nic_vendor_t vendor;              //!< NIC vendor
    smi_nic_kind_t kind;                  //!< NIC kind
  } devices[SMI_NIC_MAX_DEVICES];
} smi_nic_discovery_t;

/**
 * @brief Opaque handle for thread-safe NIC context
 *
 * This handle represents a thread-safe NIC context.
 * Multiple contexts can be created and used concurrently from different threads.
 */
typedef struct smi_nic_ctx* smi_nic_ctx_t;

/**
 * @struct smi_nic_stat_t
 * @brief Structure representing a single statistic name-value pair
 *
 * Contains a statistic name and its corresponding 64-bit value.
 */
typedef struct {
  char name[SMI_NIC_MAX_STRING_LENGTH];
  uint64_t value;
} smi_nic_stat_t;

/**
 * @struct smi_nic_stat_info_t
 * @brief Structure containing an array of statistics
 *
 * Contains the count and array of statistic name-value pairs.
 */
typedef struct {
  uint32_t count;
  smi_nic_stat_t stats[SMI_NIC_MAX_STATISTICS];
} smi_nic_stat_info_t;

/**
 * @struct smi_nic_driver_info_t
 * @brief Structure containing NIC driver information
 *
 * Contains driver name and version information.
 */
typedef struct {
  char name[SMI_NIC_MAX_STRING_LENGTH];
  char version[SMI_NIC_MAX_STRING_LENGTH];
} smi_nic_driver_info_t;

/**
 * @struct smi_nic_asic_info_t
 * @brief Structure containing NIC ASIC information
 *
 * Contains ASIC information including vendor IDs, device IDs,
 * MAC address, product details, and serial number, etc.
 */
typedef struct {
  uint16_t vendor_id;
  uint16_t subvendor_id;
  uint16_t device_id;
  uint16_t subsystem_id;
  uint8_t revision;
  char permanent_address[SMI_NIC_MAX_STRING_LENGTH];
  char product_name[SMI_NIC_MAX_STRING_LENGTH];
  char part_number[SMI_NIC_MAX_STRING_LENGTH];
  char serial_number[SMI_NIC_MAX_STRING_LENGTH];
  char vendor_name[SMI_NIC_MAX_STRING_LENGTH];
} smi_nic_asic_info_t;

/**
 * @struct smi_nic_bus_info_t
 * @brief Structure containing NIC bus/PCIe information
 *
 * Contains PCIe bus information including width, speed, interface version, and slot type.
 */
typedef struct {
  uint64_t bdf;
  uint8_t max_pcie_width;
  uint32_t max_pcie_speed;
  char pcie_interface_version[SMI_NIC_MAX_STRING_LENGTH];
  char slot_type[SMI_NIC_MAX_STRING_LENGTH];
} smi_nic_bus_info_t;

/**
 * @struct smi_nic_numa_info_t
 * @brief Structure containing NIC NUMA information
 *
 * Contains NUMA node and CPU affinity information.
 */
typedef struct {
  uint8_t node;
  char affinity[SMI_NIC_MAX_STRING_LENGTH];
} smi_nic_numa_info_t;

/**
 * @struct smi_nic_port_t
 * @brief Structure containing information for a single NIC port
 *
 * Contains information about a single network port.
 */
typedef struct {
  uint64_t bdf;
  uint32_t port_num;
  char type[SMI_NIC_MAX_STRING_LENGTH];
  char flavour[SMI_NIC_MAX_STRING_LENGTH];
  char netdev[SMI_NIC_MAX_STRING_LENGTH];
  uint8_t ifindex;
  char mac_address[SMI_NIC_MAX_STRING_LENGTH];
  uint8_t carrier;
  uint16_t mtu;
  char link_state[SMI_NIC_MAX_STRING_LENGTH];
  uint32_t link_speed;
  uint32_t active_fec;
  char autoneg[SMI_NIC_MAX_STRING_LENGTH];
  char pause_autoneg[SMI_NIC_MAX_STRING_LENGTH];
  char pause_rx[SMI_NIC_MAX_STRING_LENGTH];
  char pause_tx[SMI_NIC_MAX_STRING_LENGTH];
} smi_nic_port_t;

/**
 * @struct smi_nic_port_info_t
 * @brief Structure containing information for all NIC ports
 *
 * Contains the count and array of port information.
 */
typedef struct {
  uint32_t num_ports;
  smi_nic_port_t ports[SMI_NIC_MAX_PORTS];
} smi_nic_port_info_t;

/**
 * @struct smi_nic_rdma_port_info_t
 * @brief Structure containing information for a single RDMA port
 */
typedef struct {
  char netdev[SMI_NIC_MAX_STRING_LENGTH];
  char state[SMI_NIC_MAX_STRING_LENGTH];
  uint8_t rdma_port;
  uint16_t max_mtu;
  uint16_t active_mtu;
} smi_nic_rdma_port_info_t;

/**
 * @struct smi_nic_rdma_dev_info_t
 * @brief Structure containing information for a single RDMA device
 */
typedef struct {
  char rdma_dev[SMI_NIC_MAX_STRING_LENGTH];
  char node_guid[SMI_NIC_MAX_STRING_LENGTH];
  char node_type[SMI_NIC_MAX_STRING_LENGTH];
  char sys_image_guid[SMI_NIC_MAX_STRING_LENGTH];
  char fw_ver[SMI_NIC_MAX_STRING_LENGTH];
  uint8_t num_rdma_ports;
  smi_nic_rdma_port_info_t rdma_port_info[SMI_NIC_MAX_PORTS];
} smi_nic_rdma_dev_info_t;

/**
 * @struct smi_nic_rdma_devices_info_t
 * @brief Structure containing information for all RDMA devices
 */
typedef struct {
  uint8_t num_rdma_dev;
  smi_nic_rdma_dev_info_t rdma_dev_info[SMI_NIC_MAX_RDMA_DEV];
} smi_nic_rdma_devices_info_t;

/**
 * @struct smi_nic_health_t
 * @brief Health of the NIC's devlink reporter.
 */
typedef struct {
  uint8_t state;        /**< an amdsmi_nic_health_state_t value, 0 when unknown */
  uint32_t error_count; /**< UINT32_MAX when not exposed */
  char reporter[SMI_NIC_REPORTER_NAME_LENGTH]; /**< devlink reporter name, NUL-terminated; "" if
                                                  none */
} smi_nic_health_t;

/**
 * @struct smi_nic_port_split_t
 * @brief Port splitting; UINT8_MAX when unknown.
 */
typedef struct {
  uint8_t splittable;
  uint8_t split_count;
} smi_nic_port_split_t;

/**
 * @struct smi_nic_telemetry_t
 * @brief All live telemetry in one read. A metric the NIC does not expose holds its reserved value.
 */
typedef struct {
  smi_nic_health_t health;
  smi_nic_port_split_t port_split;
} smi_nic_telemetry_t;

/**
 * @struct smi_nic_sensor_t
 * @brief One hwmon attribute; category, attribute and unit carry the amdsmi enumerator values
 * (amdsmi_nic_sensor_category_t, amdsmi_nic_sensor_name_t, amdsmi_nic_sensor_unit_t).
 */
typedef struct {
  uint32_t category;
  uint32_t attribute;
  uint32_t unit;
  uint32_t channel;
  uint32_t instance;
  char label[SMI_NIC_MAX_STRING_LENGTH]; /**< driver label, "" when none */
  int64_t value;                         /**< raw hwmon integer in the unit */
} smi_nic_sensor_t;

/**
 * @struct smi_nic_sensor_info_t
 * @brief hwmon sensor attributes of a NIC
 *
 * @var smi_nic_sensor_info_t::count Number of valid entries in sensors
 */
typedef struct {
  uint32_t count;
  smi_nic_sensor_t sensors[SMI_NIC_MAX_SENSORS];
} smi_nic_sensor_info_t;

/**
 * @brief Which tier of vendor statistics to return
 *
 * SMI_NIC_STAT_SCOPE_EXTENDED is a superset of SMI_NIC_STAT_SCOPE_DEFAULT.
 */
typedef enum {
  SMI_NIC_STAT_SCOPE_DEFAULT = 0,
  SMI_NIC_STAT_SCOPE_EXTENDED = 1
} smi_nic_stat_scope_t;

/**
 * @brief Create a new thread-safe NIC context
 *
 * Creates a new context handle. Each context maintains its own state and
 * can be used concurrently from different threads.
 *
 * @param[out] ctx Pointer to store the created context handle
 *
 * @return ::SMI_NIC_STATUS_SUCCESS if context created successfully
 * @return ::SMI_NIC_STATUS_WRONG_PARAM if ctx is NULL
 * @return ::SMI_NIC_STATUS_NO_RESOURCE if memory allocation failed
 *
 * @note This function is thread-safe
 * @note The context must be destroyed with smi_nic_destroy_context()
 *
 */
smi_nic_status_t smi_nic_create_context(smi_nic_ctx_t* ctx);

/**
 * @brief Destroy a NIC context and free its resources
 *
 * Destroys the specified context and frees all associated resources.
 *
 * @param[in] ctx Context handle to destroy
 *
 * @return ::SMI_NIC_STATUS_SUCCESS if context destroyed successfully
 * @return ::SMI_NIC_STATUS_WRONG_PARAM if ctx is NULL
 *
 * @note This function is thread-safe
 * @note Do not use the context handle after calling this function
 */
smi_nic_status_t smi_nic_destroy_context(smi_nic_ctx_t ctx);

/**
 * @brief Check if the NIC driver is loaded for a specific vendor.
 *
 * This function checks if the NIC driver is loaded for the specified vendor.
 * It can be called without a context to perform a general driver availability check.
 *
 * @param vendor NIC vendor to check (e.g., SMI_NIC_VENDOR_AMD)
 * @return ::SMI_NIC_STATUS_SUCCESS if driver is loaded
 * @return ::SMI_NIC_STATUS_DRIVER_NOT_LOADED if driver is not loaded
 * @return ::SMI_NIC_STATUS_WRONG_PARAM if vendor is wrong
 *
 * @note This function is thread-safe
 */
smi_nic_status_t smi_nic_driver_loaded(smi_nic_vendor_t vendor);

/**
 * @brief Discover available NICs and their BDFs.
 *
 * Discovers all available network interface cards.
 *
 * @param ctx Context handle
 * @param discovery Pointer to structure that will be filled with discovered NIC info.
 * @return ::smi_nic_status_t | ::SMI_NIC_STATUS_SUCCESS on success, non-zero on fail
 *
 * @note This function is thread-safe when using separate contexts
 * @note Maximum of SMI_NIC_MAX_DEVICES devices can be discovered
 */
smi_nic_status_t smi_discover_nics(smi_nic_ctx_t ctx, smi_nic_discovery_t* discovery);

/**
 * @brief Retrieve NIC driver information.
 *
 * @param ctx Context handle
 * @param device BDF of the network device.
 * @param info Pointer to smi_nic_driver_info_t structure to be filled.
 * @return ::smi_nic_status_t | ::SMI_NIC_STATUS_SUCCESS on success, non-zero on fail
 */
smi_nic_status_t smi_get_nic_driver_info(smi_nic_ctx_t ctx, uint64_t device,
                                         smi_nic_driver_info_t* info);

/**
 * @brief Retrieve NIC ASIC information.
 *
 * This function retrieves ASIC related information, including
 * vendor IDs, device IDs, revision, MAC address, and product information.
 *
 * @param ctx Context handle
 * @param device BDF of the network device.
 * @param info Pointer to smi_nic_asic_info_t structure to be filled.
 * @return ::smi_nic_status_t | ::SMI_NIC_STATUS_SUCCESS on success, non-zero on fail
 */
smi_nic_status_t smi_get_nic_asic_info(smi_nic_ctx_t ctx, uint64_t device,
                                       smi_nic_asic_info_t* info);

/**
 * @brief Retrieve NIC bus/PCIe information.
 *
 * This function retrieves bus related information, including
 * PCIe width, speed, interface version, and slot type.
 *
 * @param ctx Context handle
 * @param device BDF of the network device.
 * @param info Pointer to smi_nic_bus_info_t structure to be filled.
 * @return ::smi_nic_status_t | ::SMI_NIC_STATUS_SUCCESS on success, non-zero on fail
 */
smi_nic_status_t smi_get_nic_bus_info(smi_nic_ctx_t ctx, uint64_t device, smi_nic_bus_info_t* info);

/**
 * @brief Retrieve NIC NUMA information.
 *
 * This function retrieves NUMA node and CPU affinity information.
 *
 * @param ctx Context handle
 * @param device BDF of the network device.
 * @param info Pointer to smi_nic_numa_info_t structure to be filled.
 * @return ::smi_nic_status_t | ::SMI_NIC_STATUS_SUCCESS on success, non-zero on fail
 */
smi_nic_status_t smi_get_nic_numa_info(smi_nic_ctx_t ctx, uint64_t device,
                                       smi_nic_numa_info_t* info);

/**
 * @brief Retrieve NIC port information for all ports.
 *
 * This function retrieves information for all ports on the NIC, including
 * interface names, BDFs, link status, speeds, pause settings, etc.
 *
 * @param ctx Context handle
 * @param device BDF of the network device.
 * @param info Pointer to smi_nic_port_info_t structure to be filled.
 * @return ::smi_nic_status_t | ::SMI_NIC_STATUS_SUCCESS on success, non-zero on fail
 */
smi_nic_status_t smi_get_nic_port_info(smi_nic_ctx_t ctx, uint64_t device,
                                       smi_nic_port_info_t* info);

/**
 * @brief Retrieve RDMA device information for a NIC.
 *
 * @param ctx Context handle
 * @param device BDF of the NIC device
 * @param info Pointer to structure that will be filled with RDMA device info
 * @return ::smi_nic_status_t | ::SMI_NIC_STATUS_SUCCESS on success, non-zero on fail
 *
 * @note This function aggregates all RDMA/InfiniBand devices across all ports
 * @note Port MTUs are queried live through libibverbs, which opens and closes the
 *       RDMA device once per RDMA port while the context lock is held
 * @note Returns SMI_NIC_STATUS_DRIVER_NOT_LOADED if no RDMA driver found on any port
 * @note Returns SMI_NIC_STATUS_NO_DATA if no RDMA devices found
 * @return ::smi_nic_status_t | ::SMI_NIC_STATUS_SUCCESS on success, non-zero on fail
 */
smi_nic_status_t smi_get_nic_rdma_dev_info(smi_nic_ctx_t ctx, uint64_t device,
                                           smi_nic_rdma_devices_info_t* info);

/**
 * @brief Resolve a NIC-wide RDMA port index to the indices the RDMA statistics functions take.
 *
 * rdma_port_index is the zero-based position in the order smi_get_nic_rdma_dev_info()
 * lists ports: all ports of rdma_dev_info[0], then all ports of rdma_dev_info[1],
 * and so on. It is not the rdma_port number.
 *
 * @param ctx Context handle
 * @param device BDF of the NIC device
 * @param rdma_port_index NIC-wide RDMA port index (0-based)
 * @param port_index Resolved index of the NIC port (0-based)
 * @param ib_index Resolved index of the InfiniBand device on that NIC port (0-based)
 * @param ib_port_index Resolved index of the port on that InfiniBand device (0-based)
 * @return ::smi_nic_status_t | ::SMI_NIC_STATUS_SUCCESS on success.
 *         ::SMI_NIC_STATUS_NOT_FOUND if rdma_port_index is past the last RDMA port.
 *         When the NIC has no RDMA devices, the same status as smi_get_nic_rdma_dev_info().
 */
smi_nic_status_t smi_get_nic_rdma_port_location(smi_nic_ctx_t ctx, uint64_t device,
                                                uint32_t rdma_port_index, uint32_t* port_index,
                                                uint32_t* ib_index, uint32_t* ib_port_index);

/**
 * @brief Get the count of available standard port statistics for a specified NIC port.
 *
 * @param ctx Context handle
 * @param device BDF of the network device.
 * @param port_index Index of the NIC port (0-based).
 * @param count Pointer to uint32_t to store the number of available statistics.
 * @return ::smi_nic_status_t | ::SMI_NIC_STATUS_SUCCESS on success, non-zero on failure.
 */
smi_nic_status_t smi_get_nic_port_statistics_count(smi_nic_ctx_t ctx, uint64_t device,
                                                   uint32_t port_index, uint32_t* count);

/**
 * @brief Retrieve standard port statistics list for a specified NIC port.
 *
 * @param ctx Context handle
 * @param device BDF of the network device.
 * @param port_index Index of the NIC port (0-based).
 * @param stats Pointer to smi_nic_stat_info_t structure to be filled.
 * @return ::smi_nic_status_t | ::SMI_NIC_STATUS_SUCCESS on success, non-zero on failure.
 */
smi_nic_status_t smi_get_nic_port_statistics_list(smi_nic_ctx_t ctx, uint64_t device,
                                                  uint32_t port_index, smi_nic_stat_info_t* stats);

/**
 * @brief Get the count of available vendor statistics for a specified NIC port.
 *
 * @param ctx Context handle
 * @param device BDF of the network device.
 * @param port_index Index of the NIC port (0-based).
 * @param count Pointer to uint32_t to store the number of available statistics.
 * @return ::smi_nic_status_t | ::SMI_NIC_STATUS_SUCCESS on success, non-zero on failure.
 */
smi_nic_status_t smi_get_nic_vendor_statistics_count(smi_nic_ctx_t ctx, uint64_t device,
                                                     uint32_t port_index, uint32_t* count);

/**
 * @brief Retrieve vendor statistics list for a specified NIC port.
 *
 * @param ctx Context handle
 * @param device BDF of the network device.
 * @param port_index Index of the NIC port (0-based).
 * @param stats Pointer to smi_nic_stat_info_t structure to be filled.
 * @return ::smi_nic_status_t | ::SMI_NIC_STATUS_SUCCESS on success, non-zero on failure.
 */
smi_nic_status_t smi_get_nic_vendor_statistics_list(smi_nic_ctx_t ctx, uint64_t device,
                                                    uint32_t port_index,
                                                    smi_nic_stat_info_t* stats);

/**
 * @brief Get the count of available RDMA hardware counters for a specified InfiniBand port.
 *
 * @param ctx Context handle
 * @param device BDF of the network device.
 * @param port_index Index of the NIC port (0-based).
 * @param ib_index Index of the InfiniBand device (0-based).
 * @param ib_port_index Index of the port on that InfiniBand device (0-based).
 * @param count Pointer to uint32_t to store the number of available counters.
 * @return ::smi_nic_status_t | ::SMI_NIC_STATUS_SUCCESS on success, non-zero on failure.
 *
 * @note The count is a hint. Counters are re-read on every call, so a following
 *       smi_get_nic_rdma_port_statistics_list() can return a different number of
 *       entries. Use stats->count from the list call. The list never writes more
 *       than SMI_NIC_MAX_STATISTICS entries.
 */
smi_nic_status_t smi_get_nic_rdma_port_statistics_count(smi_nic_ctx_t ctx, uint64_t device,
                                                        uint32_t port_index, uint32_t ib_index,
                                                        uint32_t ib_port_index, uint32_t* count);

/**
 * @brief Retrieve RDMA hardware counters list for a specified InfiniBand port.
 *
 * @param ctx Context handle
 * @param device BDF of the network device.
 * @param port_index Index of the NIC port (0-based).
 * @param ib_index Index of the InfiniBand device (0-based).
 * @param ib_port_index Index of the port on that InfiniBand device (0-based).
 * @param stats Pointer to smi_nic_stat_info_t structure to be filled.
 *              On success, stats->count is the number of entries written.
 * @return ::smi_nic_status_t | ::SMI_NIC_STATUS_SUCCESS on success, non-zero on failure.
 */
smi_nic_status_t smi_get_nic_rdma_port_statistics_list(smi_nic_ctx_t ctx, uint64_t device,
                                                       uint32_t port_index, uint32_t ib_index,
                                                       uint32_t ib_port_index,
                                                       smi_nic_stat_info_t* stats);

/**
 * @brief Retrieve NIC firmware version information via devlink.
 *
 * Returns firmware versions (fixed, running, stored) reported by devlink.
 *
 * @param ctx Context handle
 * @param device BDF of the network device.
 * @param info Pointer to smi_nic_fw_info_t structure to be filled.
 * @return ::smi_nic_status_t | ::SMI_NIC_STATUS_SUCCESS on success, non-zero on fail
 */
smi_nic_status_t smi_get_nic_fw_info(smi_nic_ctx_t ctx, uint64_t device, smi_nic_fw_info_t* info);

/**
 * @brief Get link type between GPU and NIC based on PCIe topology
 *
 * Determines the link type by checking:
 * 1. PCIe topology (same switch = PCIE)
 * 2. NUMA nodes (same NUMA = NUMA, different NUMA = XNUMA)
 *
 * @param[in] ctx NIC Context handle
 * @param[in] device_src NIC device BDF as uint64_t for which to query
 * @param[in] device_dst Device BDF as uint64_t for which to query
 * @param[out] type Pointer to store the link topology type
 *
 * @return SMI_NIC_STATUS_SUCCESS on success, error code otherwise
 */
smi_nic_status_t smi_topo_get_nic_link_type(smi_nic_ctx_t ctx, uint64_t device_src,
                                            uint64_t device_dst, smi_nic_link_type_t* type);

/**
 * @brief Get the kind of a NIC (a value of the amdsmi_nic_type_t enumeration).
 *
 * @param ctx Context returned by ::smi_nic_create_context.
 * @param device Packed BDF, in the ::amdsmi_bdf_t as_uint encoding.
 * @param kind Filled on success; unmodified otherwise.
 * @return ::smi_nic_status_t | ::SMI_NIC_STATUS_SUCCESS on success, non-zero on failure.
 */
smi_nic_status_t smi_get_nic_kind(smi_nic_ctx_t ctx, uint64_t device, uint8_t* kind);

/**
 * @brief Get the capability bitmask of a NIC (amdsmi_nic_capability_bits_t bits).
 *
 * @param ctx Context returned by ::smi_nic_create_context.
 * @param device Packed BDF, in the ::amdsmi_bdf_t as_uint encoding.
 * @param capability Filled on success; unmodified otherwise.
 * @return ::smi_nic_status_t | ::SMI_NIC_STATUS_SUCCESS on success, non-zero on failure.
 */
smi_nic_status_t smi_get_nic_capability(smi_nic_ctx_t ctx, uint64_t device, uint32_t* capability);

/**
 * @brief Retrieve the full interface index of one NIC port.
 *
 * smi_nic_port_t holds the index in one byte; this returns the whole value.
 *
 * @param ctx Context handle
 * @param device BDF of the network device.
 * @param port_index Index of the NIC port (0-based), as in the statistics calls.
 * @param ifindex Pointer to uint32_t to store the interface index; 0 when unavailable.
 * @return ::smi_nic_status_t | ::SMI_NIC_STATUS_SUCCESS on success, ::SMI_NIC_STATUS_NOT_FOUND
 * when @p port_index is past the last port, non-zero on other failure.
 */
smi_nic_status_t smi_get_nic_port_ifindex(smi_nic_ctx_t ctx, uint64_t device, uint32_t port_index,
                                          uint32_t* ifindex);

/**
 * @brief Read the live telemetry of a NIC.
 *
 * Reads through the discovered NIC, with its vendor subclass and its ports, so devlink and hwmon
 * are addressed at the port function rather than the bridge the handle names.
 *
 * @param ctx Context returned by ::smi_nic_create_context.
 * @param device Packed BDF, in the ::amdsmi_bdf_t as_uint encoding.
 * @param telemetry Filled on success; unmodified otherwise.
 * @return ::smi_nic_status_t | ::SMI_NIC_STATUS_SUCCESS on success, non-zero on failure.
 */
smi_nic_status_t smi_get_nic_telemetry(smi_nic_ctx_t ctx, uint64_t device,
                                       smi_nic_telemetry_t* telemetry);

/**
 * @brief Read every hwmon sensor attribute of a NIC.
 *
 * A NIC with no hwmon node yields an empty list, not an error. More than SMI_NIC_MAX_SENSORS
 * attributes keep the first SMI_NIC_MAX_SENSORS and still succeed; ::SMI_NIC_STATUS_NO_RESOURCE
 * means an allocation failed.
 *
 * @param ctx Context returned by ::smi_nic_create_context.
 * @param device Packed BDF, in the ::amdsmi_bdf_t as_uint encoding.
 * @param info Filled on success.
 * @return ::smi_nic_status_t | ::SMI_NIC_STATUS_SUCCESS on success, non-zero on failure.
 */
smi_nic_status_t smi_get_nic_hwmon_sensors(smi_nic_ctx_t ctx, uint64_t device,
                                           smi_nic_sensor_info_t* info);

/**
 * @brief Get the count of vendor statistics of a NIC port in the given tier.
 *
 * Same as ::smi_get_nic_vendor_statistics_count, which reads the full (extended) set.
 *
 * @param ctx Context returned by ::smi_nic_create_context.
 * @param device Packed BDF, in the ::amdsmi_bdf_t as_uint encoding.
 * @param port_index Index of the NIC port (0-based).
 * @param count Number of statistics available.
 * @param scope The statistics tier.
 * @return ::smi_nic_status_t | ::SMI_NIC_STATUS_SUCCESS on success, non-zero on failure.
 */
smi_nic_status_t smi_get_nic_vendor_statistics_count_with_scope(smi_nic_ctx_t ctx, uint64_t device,
                                                                uint32_t port_index,
                                                                uint32_t* count,
                                                                smi_nic_stat_scope_t scope);

/**
 * @brief Retrieve the vendor statistics of a NIC port in the given tier.
 *
 * Same as ::smi_get_nic_vendor_statistics_list, which reads the full (extended) set.
 *
 * @param ctx Context returned by ::smi_nic_create_context.
 * @param device Packed BDF, in the ::amdsmi_bdf_t as_uint encoding.
 * @param port_index Index of the NIC port (0-based).
 * @param stats Filled on success.
 * @param scope The statistics tier.
 * @return ::smi_nic_status_t | ::SMI_NIC_STATUS_SUCCESS on success, non-zero on failure.
 */
smi_nic_status_t smi_get_nic_vendor_statistics_list_with_scope(smi_nic_ctx_t ctx, uint64_t device,
                                                               uint32_t port_index,
                                                               smi_nic_stat_info_t* stats,
                                                               smi_nic_stat_scope_t scope);

/**
 * @brief Move the RDMA MTU probe from NIC discovery to the first MTU read.
 *
 * The probe forks once per RDMA port. Call it before ::smi_nic_create_context; it applies to every
 * context created afterwards in the process. The default, probing at discovery, is what the shared
 * ::smi_get_nic_rdma_dev_info relies on.
 */
void smi_nic_defer_rdma_mtu(bool is_deferred);

/** Whether ::smi_nic_defer_rdma_mtu is in effect. */
bool smi_nic_is_rdma_mtu_deferred();

/**
 * @brief ::smi_get_nic_rdma_dev_info without the MTU: every port reports max_mtu and active_mtu as
 * UINT16_MAX, because probing the MTU forks per port. ::smi_get_nic_rdma_mtu fills them later.
 */
smi_nic_status_t smi_get_nic_rdma_dev_info_without_mtu(smi_nic_ctx_t ctx, uint64_t device,
                                                       smi_nic_rdma_devices_info_t* info);

/**
 * @brief Fill the MTU of every RDMA port in @p info, which
 * ::smi_get_nic_rdma_dev_info_without_mtu filled.
 *
 * The probe runs without the context lock.
 *
 * @param ctx Context returned by ::smi_nic_create_context.
 * @param device Packed BDF, in the ::amdsmi_bdf_t as_uint encoding.
 * @param info In: the RDMA info of @p device. Out: max_mtu and active_mtu of each port, UINT16_MAX
 * when unknown.
 * @return ::smi_nic_status_t | ::SMI_NIC_STATUS_SUCCESS on success, non-zero on failure.
 */
smi_nic_status_t smi_get_nic_rdma_mtu(smi_nic_ctx_t ctx, uint64_t device,
                                      smi_nic_rdma_devices_info_t* info);

#ifdef __cplusplus
}
#endif

#ifdef __cplusplus
/** Defers the RDMA MTU probe for its lifetime and restores the previous setting after. */
class ScopedRdmaMtuDeferral_t {
 public:
  ScopedRdmaMtuDeferral_t() : m_was_deferred(smi_nic_is_rdma_mtu_deferred()) {
    smi_nic_defer_rdma_mtu(true);
  }
  ~ScopedRdmaMtuDeferral_t() { smi_nic_defer_rdma_mtu(m_was_deferred); }
  ScopedRdmaMtuDeferral_t(const ScopedRdmaMtuDeferral_t&) = delete;
  ScopedRdmaMtuDeferral_t& operator=(const ScopedRdmaMtuDeferral_t&) = delete;

 private:
  bool m_was_deferred;
};
#endif

#endif  // __SMI_NIC_INTERFACE_H__
