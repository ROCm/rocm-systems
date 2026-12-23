/*
 * Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 */

#ifndef IFOE_UAPI_H
#define IFOE_UAPI_H

#include <linux/const.h>
#include <linux/if_ether.h>
#include <linux/ioctl.h>
#ifdef __KERNEL__
#include <linux/time_types.h>
#endif
#include <linux/types.h>

#define CFG_LABEL_SIZE 32
#define CFG_REVISION_SIZE 16
#define CFG_PCI_ADDR_MAX_LEN 32

#define CFG_STATION_LABEL_FMT "ifoe%u"
#define CFG_NETPORT_LABEL_FMT "netport%u"
#define CFG_PHY_LABEL_FMT "phy%u"

#define CFG_NETPORT_LOGICAL_IDX(station_idx, nps, netport_rel_idx) \
  ((station_idx) * (nps) + (netport_rel_idx))

#define CFG_PHY_LOGICAL_IDX(station_idx, lps, lane_rel_idx) ((station_idx) * (lps) + (lane_rel_idx))

struct cfg_label {
  char text[CFG_LABEL_SIZE];
};

struct cfg_version {
  __u32 major;
  __u32 minor;
  __u32 patch;
};

struct cfg_revision {
  __u8 id[CFG_REVISION_SIZE];
};

struct cfg_version_cmd {
  struct cfg_version fw_version;
  struct cfg_version telemetry_version;
  struct cfg_revision fw_revision;
};

#define CFG_GET_VERSION _IOR(CFG_IOC_MAGIC, 0x1, struct cfg_version_cmd)

#define CFG_IFOE_MAX_SUPPORTED_ACCELERATORS 1024
#define CFG_IFOE_MAX_PATHS_PER_STATION 4

struct cfg_capabilities {
  __u32 num_configured_stations;
  __u32 max_accelerators;
  __u32 num_netports_per_station;
  __u32 num_paths_per_station;
};

#define CFG_GET_CAPABILITIES _IOR(CFG_IOC_MAGIC, 0x2, struct cfg_capabilities)

struct cfg_station_desc {
  struct cfg_label label;
  __u32 logical_id;
  __u32 physical_id;
};

struct cfg_station_list {
  struct cfg_station_desc* list;
  int count;
};

#define CFG_GET_STATION_LIST _IOWR(CFG_IOC_MAGIC, 0x3, struct cfg_station_list)

#define CFG_SET_IDENTITY _IOW(CFG_IOC_MAGIC, 0x4, __u32)

struct cfg_accelerator_config {
  /**
   * The size of the following bitmasks in bytes
   *
   * Should be a multiple of the size of one bitmask element (u32).
   */
  __u32 bitmask_size;
  __u32* active_accelerator_bitmask;
  __u32* local_accelerator_bitmask;
};

#define CFG_SET_ACCELERATOR_CONFIG _IOW(CFG_IOC_MAGIC, 0x5, struct cfg_accelerator_config)

enum cfg_ifoe_virt_mode { CFG_IFOE_VIRT_MODE_VIRTUALIZED, CFG_IFOE_VIRT_MODE_BARE_METAL };

enum cfg_ifoe_encap_type {
  CFG_IFOE_ENCAP_TYPE_ETHERNET,
  CFG_IFOE_ENCAP_TYPE_TF1,
  CFG_IFOE_ENCAP_TYPE_IP
};

enum cfg_ifoe_failover_mode {
  CFG_IFOE_FAILOVER_DISABLED,
  CFG_IFOE_FAILOVER_ENABLED,
  CFG_IFOE_FAILOVER_INFINITE_RETRY
};

enum cfg_ifoe_loopback_mode {
  CFG_IFOE_LOOPBACK_OFF,
  CFG_IFOE_LOOPBACK_IFOE,
  CFG_IFOE_LOOPBACK_IFOE_PRE_MAC
};

enum cfg_ifoe_provider_activation_mode {
  CFG_IFOE_PROVIDER_ACTIVATION_INVALID,
  CFG_IFOE_PROVIDER_ACTIVATION_AUTO,
  CFG_IFOE_PROVIDER_ACTIVATION_DELEGATED
};

/*
 * The driver also accepts the layout before num_vcs,
 * CFG_IFOE_CONFIG_SIZE_VER0 bytes long, which released userspace sends; it
 * then uses two VCs. A larger struct is accepted if every byte beyond struct
 * cfg_ifoe_config is 0, and fails with -E2BIG otherwise.
 */
struct cfg_ifoe_config {
  enum cfg_ifoe_virt_mode v_mode;
  enum cfg_ifoe_encap_type e_type;
  enum cfg_ifoe_failover_mode f_mode;
  enum cfg_ifoe_loopback_mode loopback_mode;
  __u32 num_vcs;
};

#define CFG_SET_IFOE_CONFIG _IOW(CFG_IOC_MAGIC, 0x6, struct cfg_ifoe_config)
/* Size of struct cfg_ifoe_config before num_vcs */
#define CFG_IFOE_CONFIG_SIZE_VER0 16

enum cfg_config_phase {
  CFG_CONFIG_PHASE_SYSTEM,
  CFG_CONFIG_PHASE_PROVIDER,
  CFG_CONFIG_PHASE_TENANT,
  CFG_CONFIG_PHASE_SHOWTIME,
  CFG_CONFIG_PHASE_DIAGNOSTICS
};

#define CFG_NEXT_CONFIG_PHASE _IOR(CFG_IOC_MAGIC, 0x7, enum cfg_config_phase)

#define CFG_GET_CURRENT_CONFIG_PHASE _IOR(CFG_IOC_MAGIC, 0x8, enum cfg_config_phase)

/* Transmit state machine of Ultra Ethernet Specification 1.0.3 section 5.1.5 */
enum cfg_llr_tx_state {
  CFG_LLR_TX_OFF = 0,
  CFG_LLR_TX_INIT = 1,
  CFG_LLR_TX_ADVANCE = 2,
  CFG_LLR_TX_REPLAY = 3,
  CFG_LLR_TX_FLUSH = 4,
};

/* ACK/NACK transmit state machine of Ultra Ethernet Specification 1.0.3
 * section 5.1.6
 */
enum cfg_llr_rx_state {
  CFG_LLR_RX_OFF = 0,
  CFG_LLR_RX_SEND_ACKS = 1,
  CFG_LLR_RX_SEND_NACK = 2,
};

enum cfg_network_addr_type {
  CFG_NETWORK_ADDR_TYPE_MAC = (1 << 0),
  CFG_NETWORK_ADDR_TYPE_IP = (1 << 1),
  CFG_NETWORK_ADDR_TYPE_MAC_IP = CFG_NETWORK_ADDR_TYPE_MAC | CFG_NETWORK_ADDR_TYPE_IP,
};

struct cfg_ifoe_accelerator_addr_map {
  __u32 accelerator_id;
  __u8 mac_addr[ETH_ALEN];
  __u32 ip_addr;
};

/* Enum defining the different categories of telemetry */
enum cfg_telemetry_category {
  CFG_TELEMETRY_CATEGORY_IFOE,
  CFG_TELEMETRY_CATEGORY_SWITCH,
  CFG_TELEMETRY_CATEGORY_CRYPTO,
  CFG_TELEMETRY_CATEGORY_PFC,
  CFG_TELEMETRY_CATEGORY_NETPORT,
  CFG_TELEMETRY_CATEGORY_DERIVED_IFOE,
  CFG_TELEMETRY_CATEGORY_DERIVED_NETPORT,
  CFG_TELEMETRY_CATEGORY_DEBUG,
  CFG_TELEMETRY_CATEGORY_PHY,
  CFG_TELEMETRY_CATEGORY_MAX
};

struct cfg_telemetry_item {
  __u64 id;
  __u64 value;
};

#define CFG_TELEMETRY_MAX_ITEMS 167
struct cfg_telemetry_instance {
  struct cfg_label name;
  __u32 logical_id;
  __u32 item_count;
  struct cfg_telemetry_item* items;
};

/* Maximum of 144 instances (36 stations × 4 netports each) */
#define CFG_TELEMETRY_MAX_INSTANCES 144
struct cfg_telemetry_dataset {
  enum cfg_telemetry_category category;
  __u64 generation_count;
#ifdef __KERNEL__
  struct __kernel_timespec timestamp;
#else
  struct timespec timestamp;
#endif
  __u32 instance_count;
  struct cfg_telemetry_instance* instances;
};

// TODO how to specify number of categories? rw ioctl?
struct cfg_telemetry {
  struct cfg_telemetry_dataset* datasets;
  int dev_id;
};

#define CFG_GET_TELEMETRY _IOR(CFG_IOC_MAGIC, 0x9, struct cfg_telemetry)

struct cfg_set_telemetry {
  unsigned int category_mask;
  int dev_id;
};

#define CFG_SET_TELEMETRY _IOW(CFG_IOC_MAGIC, 0xA, struct cfg_set_telemetry)

#define CFG_FREE_TELEMETRY _IOW(CFG_IOC_MAGIC, 0xB, int)

#define CFG_TELEM_SNAPSHOT_MAGIC 0x49465453U
#define CFG_TELEM_SNAPSHOT_LAYOUT_MAJOR 1U
#define CFG_TELEM_SNAPSHOT_LAYOUT_MINOR 0U
#define CFG_TELEM_SNAPSHOT_MAX_SIZE (64U * 1024U * 1024U)

/* Offsets and sizes are in bytes; fields use native host byte order. */
struct cfg_telem_snapshot_hdr {
  __u64 gen_count;
  __u32 const_offset;
  __u32 const_size;
  __u32 dyn_offset;
  __u32 dyn_size;
  __u32 magic;
  __u16 layout_major;
  __u16 layout_minor;
  __u16 header_len;
  __u16 flags;
  __u32 total_len;
  __u32 reserved[6];
};

#define CFG_L2PING_MAX_PINGS 255
#define CFG_L2PING_MAX_VCS 4

/**
 * struct cfg_l2ping_config - L2 ping test configuration and response
 * @dev_id: Device ID
 * @specify_accelerator: Target specific accelerator if true
 * @specify_netport: Target specific network port if true
 * @include_ifoe_req: Include IFoE Request traffic in test
 * @include_ifoe_resp: Include IFoE Response traffic in test
 * @include_non_ifoe: Include non-IFoE traffic in test
 * @accelerator_id: Target accelerator ID (if specify_accelerator is true)
 * @netport_idx: Target network port index (if specify_netport is true)
 * @num_pings: Number of pings to perform on each path (1-255), and for
 *             IFoE traffic on each VC; 0 selects the firmware default
 * @num_accelerators: [OUT] Number of accelerators in results
 * @num_netports: [OUT] Number of netports in results
 * @handle: [OUT] Handle for this ping request
 *
 * Input fields (dev_id through num_pings) are provided by
 * userspace to configure the ping test.
 * Output fields (num_accelerators, num_netports, handle) are populated
 * by the driver with information needed to allocate result buffers.
 * Each netport has one result per VC, and the number of VCs is known only
 * once the test is complete: CFG_IFOE_L2PING_UPDATE reports it then.
 *
 * The L2 ping ioctls fail with -ENODEV while the device is wedged. A
 * function-level reset (FLR), unbind or removal of the device ends its L2
 * ping session; CFG_RESET does not.
 */
struct cfg_l2ping_config {
  int dev_id;
  __u8 specify_accelerator;
  __u8 specify_netport;
  __u8 include_ifoe_req;
  __u8 include_ifoe_resp;
  __u8 include_non_ifoe;
  __u32 accelerator_id;
  __u32 netport_idx;
  __u32 num_pings;
  __u32 num_accelerators;
  __u32 num_netports;
  __u32 handle;
};

#define CFG_IFOE_L2PING_CONFIG _IOWR(CFG_IOC_MAGIC, 0xD, struct cfg_l2ping_config)

/**
 * struct cfg_l2ping_start - Start L2 ping test
 * @dev_id: Device ID
 * @handle: Handle from CFG_IFOE_L2PING_CONFIG identifying the ping request
 *
 * This ioctl starts the L2 ping test that was previously configured with
 * CFG_IFOE_L2PING_CONFIG.
 *
 * It fails with -EINVAL, and keeps the session, if @handle is not the one
 * that CFG_IFOE_L2PING_CONFIG returned.
 *
 * If it fails, the driver may keep the session, because firmware may still
 * write to its results buffer. Userspace must then end the session with
 * CFG_IFOE_L2PING_FINI.
 */
struct cfg_l2ping_start {
  int dev_id;
  __u32 handle;
};

#define CFG_IFOE_L2PING_START _IOW(CFG_IOC_MAGIC, 0xE, struct cfg_l2ping_start)

/* Bits of cfg_l2ping_netport_result.flags. An INVALID bit is set when the
 * matching failure count holds no result and must be ignored, for example
 * because that traffic was not included in the test, the netport is not
 * bonded or, for non-IFoE traffic, the VC is not 0. Bits 4:3 hold the VC.
 */
#define CFG_L2PING_NETPORT_REQ_INVALID _BITUL(0)
#define CFG_L2PING_NETPORT_RESP_INVALID _BITUL(1)
#define CFG_L2PING_NETPORT_NON_IFOE_INVALID _BITUL(2)
#define CFG_L2PING_NETPORT_VC_SHIFT 3
#define CFG_L2PING_NETPORT_VC_MASK (_BITUL(3) | _BITUL(4))

/**
 * struct cfg_l2ping_netport_result - L2 ping result for one VC of a netport
 * @req_failures: Count of ping failures on IFoE Request PFC channel
 * @resp_failures: Count of ping failures on IFoE Response PFC channel
 * @non_ifoe_failures: Count of ping failures on non-IFoE traffic PFC channel
 * @flags: Result flags and VC (see CFG_L2PING_NETPORT_*)
 *
 * A failure count is 0, and must be ignored, if its INVALID flag is set.
 */
struct cfg_l2ping_netport_result {
  __u8 req_failures;
  __u8 resp_failures;
  __u8 non_ifoe_failures;
  __u8 flags;
};

/**
 * struct cfg_l2ping_accel_result - L2 ping result for an accelerator
 * @id: Accelerator ID
 * @netports: Pointer to array of netport results
 *
 * @netports holds num_netports * num_vcs entries, netport-major: the result
 * for netport j and VC v is at index j * num_vcs + v.
 */
struct cfg_l2ping_accel_result {
  __u32 id;
  struct cfg_l2ping_netport_result* netports;
};

/**
 * struct cfg_l2ping_update - Update L2 ping test status and results
 * @dev_id: Device ID
 * @handle: Handle from CFG_IFOE_L2PING_CONFIG identifying the ping request
 * @num_accelerators: [IN] Capacity of the @accels array; written back only
 *                    in query mode
 * @num_netports: [IN] Netport capacity of each netports array; written back
 *                only in query mode
 * @accels: Pointer to array of accelerator results
 * @complete: [OUT] Test completion flag
 * @progress: [OUT] Current progress counter
 * @total: [OUT] Total progress value
 * @num_vcs: [IN] Per-netport capacity of each netports array; written back
 *           only in query mode (num_accelerators, num_netports and num_vcs
 *           all 0)
 * @reserved: Must be 0
 *
 * This ioctl retrieves the current status and results of the L2 ping test.
 * The driver populates the results arrays and progress fields.
 *
 * When num_accelerators, num_netports and num_vcs are all set to 0 on
 * entry, the driver will return the actual number of accelerators,
 * netports and VCs from the device without copying result data. This
 * allows userspace to query the required buffer sizes before allocating
 * memory for results. The driver reads the results only once the test is
 * complete, so until @complete is set the dimensions are left at 0.
 * Before START, UPDATE fails with -EIO.
 *
 * Otherwise the driver copies the results once the test is complete. If
 * the dimensions of the completed test differ from these capacities, it
 * copies only the results that fit and leaves the other entries unchanged.
 *
 * The driver also accepts the layout that this ioctl had before per-VC
 * results, CFG_L2PING_UPDATE_SIZE_VER0 bytes long on 64-bit, which released
 * userspace sends, for tests with one VC per netport. A larger struct is
 * accepted if every byte beyond struct cfg_l2ping_update is 0, and fails
 * with -E2BIG otherwise.
 */
struct cfg_l2ping_update {
  int dev_id;
  __u32 handle;
  __u32 num_accelerators;
  __u32 num_netports;
  struct cfg_l2ping_accel_result* accels;
  __u8 complete;
  __u32 progress;
  __u32 total;
  __u32 num_vcs;
  __u32 reserved;
};

#define CFG_IFOE_L2PING_UPDATE _IOWR(CFG_IOC_MAGIC, 0xF, struct cfg_l2ping_update)
/* Size of struct cfg_l2ping_update on 64-bit before per-VC results */
#define CFG_L2PING_UPDATE_SIZE_VER0 40

/**
 * struct cfg_l2ping_fini - Finalize L2 ping test
 * @dev_id: Device ID
 * @handle: Handle from CFG_IFOE_L2PING_CONFIG identifying the ping request
 *
 * This ioctl finalizes the L2 ping test, releasing any resources
 * allocated by the driver for this ping request.
 *
 * It fails, and keeps the session, while firmware cannot confirm that it
 * no longer writes to the results buffer, for example outside SHOWTIME or
 * after an MCDI timeout. CFG_IFOE_L2PING_CONFIG fails with -EBUSY until
 * FINI succeeds, or until an FLR, unbind or removal of the device ends the
 * session.
 */
struct cfg_l2ping_fini {
  int dev_id;
  __u32 handle;
};

#define CFG_IFOE_L2PING_FINI _IOW(CFG_IOC_MAGIC, 0x10, struct cfg_l2ping_fini)

/**
 * struct cfg_connect_cmd - Command structure for CFG_CONNECT ioctl
 * @pci_addr: PCI address string input by userspace to identify the device
 * @dev_id: Device ID output by the driver after successful connection
 *
 * Userspace fills in the pci_addr field with the PCI address of the IFoE
 * device it wants to connect to. The driver processes this command, attempts
 * to connect to the specified device, and if successful, fills in the dev_id
 * field with a unique identifier for that device which will be used in
 * subsequent ioctl commands to refer to this device.
 */
struct cfg_connect_cmd {
  char pci_addr[CFG_PCI_ADDR_MAX_LEN]; /* input */
  int dev_id;                          /* output */
};

#define CFG_CONNECT _IOWR(CFG_IOC_MAGIC, 0x11, struct cfg_connect_cmd)

#define CFG_RESET _IO(CFG_IOC_MAGIC, 0xC)

#define CFG_IOC_MAGIC '#'

#define CFG_FAMILY_NAME "ifoe-cfg"
#define CFG_MC_GRP_NAME "ifoe-cfg-mcgrp"

/*
 * Userspace <-> driver interface version, covering the Netlink and ioctl
 * definitions in this header. Change both copies of this header (ifoe-drv
 * and ualoe_access_lib) together.
 *
 * While the major is 0 (development) there is no compatibility guarantee:
 * bump CFG_UAPI_MINOR for any wire-visible change, including incompatible
 * ones such as removing or changing a command, attribute, event, struct,
 * enum value or semantic. Once a major is frozen, bump the minor only for
 * compatible additions; removing or changing anything existing is
 * incompatible and needs a new major or a new versioned operation. Removed
 * numbers are never reused. Comment-only and implementation-only changes do
 * not bump it.
 *
 * This is independent of UALOE_LIB_VERSION (ualoe_lib public C API), of the
 * FW and FW-protocol versions and of the telemetry mmap layout version.
 *
 * Only Netlink clients exchange the version (CFG_CMD_GET_UAPI_INFO and
 * CFG_CMD_CONNECT); the ioctl CFG_CONNECT does not. On Netlink, major 0 has
 * no compatibility guarantee: a major mismatch is rejected with
 * EPROTONOSUPPORT; a minor mismatch selects the lower minor and is reported
 * as a diagnostic only. Unversioned legacy clients are accepted.
 */
#define CFG_UAPI_MAJOR 0U
#define CFG_UAPI_MINOR 9U

/**
 * DOC: IFoE Config Driver-Userspace Event Interface
 *
 * The configuration driver can generate events to notify user space of
 * configuration phase changes. These events are sent via a netlink to a
 * userspace process that has joined the multicast group "ifoe-cfg-mcgrp".
 *
 * CFG_EVT_CMD_PHASE_EVENT:
 * - CFG_EVT_ATTR_DEV_ID: Device identifier
 * - CFG_EVT_ATTR_TS: Timestamp of the event
 * - CFG_EVT_ATTR_PHASE_EVENT: New configuration phase
 *
 * CFG_EVT_CMD_IFOE_LINK_EVENT:
 * - CFG_EVT_ATTR_DEV_ID: Device identifier
 * - CFG_EVT_ATTR_TS: Timestamp of the event
 * - CFG_EVT_ATTR_LABEL: Name of the IFoE link
 * - CFG_EVT_ATTR_LOGICAL_IDX: Logical index of the link
 * - CFG_EVT_ATTR_LINK_DOWN: Whether the link is down
 * - CFG_EVT_ATTR_DX_ISOLATED: Whether the device is isolated
 * - CFG_EVT_ATTR_NETPORT_COUNT: Number of netports attached to the link
 * - CFG_EVT_ATTR_NETPORT0..3: Per-netport link information (nested)
 *
 * CFG_EVT_CMD_NETPORT_LINK_EVENT:
 * - CFG_EVT_ATTR_DEV_ID: Device identifier
 * - CFG_EVT_ATTR_TS: Timestamp of the event
 * - CFG_EVT_ATTR_LABEL: Name of the netport
 * - CFG_EVT_ATTR_LOGICAL_IDX: Logical index of the netport
 * - CFG_EVT_ATTR_LINK_DOWN: Whether the netport link is down
 *
 * CFG_EVT_CMD_TELEMETRY_READY_EVENT:
 * - CFG_EVT_ATTR_DEV_ID: Device identifier
 * - CFG_EVT_ATTR_TS: Timestamp of the event
 * - CFG_EVT_ATTR_GEN_COUNT: Telemetry generation count
 *
 * CFG_EVT_CMD_SCALEUP_OP_COMPLETE_EVENT:
 * - CFG_EVT_ATTR_DEV_ID: Device identifier
 * - CFG_EVT_ATTR_TS: Timestamp of the event
 * - CFG_EVT_ATTR_SCALEUP_CMD_CODE: Originating scale-up SET command code
 *   (enum cfg_scaleup_cmd_code)
 * - CFG_EVT_ATTR_SCALEUP_CMD_RC: Completion status as a POSIX errno
 *
 *   A scale-up SET whose reply sets CFG_ATTR_SCALEUP_OP_IN_PROGRESS posts
 *   exactly one of these events. It may arrive before the SET reply, so the
 *   caller must join this multicast group before issuing the SET, treat a
 *   completion seen before the reply as that op's result, and discard any
 *   completion left from a prior scale-up SET before issuing a new one.
 *
 * CFG_EVT_CMD_EVENTS_LOST_EVENT:
 * - CFG_EVT_ATTR_DEV_ID: Device identifier
 * - CFG_EVT_ATTR_TS: Timestamp of the event
 *
 *   The device dropped events and will not resend them. Any state tracked
 *   from earlier events may be stale and should be read again.
 */

enum {
  CFG_EVT_CMD_PHASE_EVENT = 1,
  CFG_EVT_CMD_IFOE_LINK_EVENT,
  CFG_EVT_CMD_NETPORT_LINK_EVENT,
  CFG_EVT_CMD_TELEMETRY_READY_EVENT,
  CFG_EVT_CMD_SCALEUP_OP_COMPLETE_EVENT,
  CFG_EVT_CMD_EVENTS_LOST_EVENT,
  __CFG_EVT_CMD_MAX
};
#define CFG_EVT_CMD_MAX (__CFG_EVT_CMD_MAX - 1)

enum {
  CFG_EVT_ATTR_TS = 1,
  CFG_EVT_ATTR_PHASE_EVENT,
  CFG_EVT_ATTR_LABEL,
  CFG_EVT_ATTR_LOGICAL_IDX,
  CFG_EVT_ATTR_LINK_DOWN,
  CFG_EVT_ATTR_DX_ISOLATED,
  CFG_EVT_ATTR_NETPORT_COUNT,
  CFG_EVT_ATTR_NETPORT0,
  CFG_EVT_ATTR_NETPORT1,
  CFG_EVT_ATTR_NETPORT2,
  CFG_EVT_ATTR_NETPORT3,
  CFG_EVT_ATTR_DEV_ID,
  CFG_EVT_ATTR_GEN_COUNT,
  CFG_EVT_ATTR_SCALEUP_CMD_CODE,
  CFG_EVT_ATTR_SCALEUP_CMD_RC,
  __CFG_EVT_ATTR_MAX
};
#define CFG_EVT_ATTR_MAX (__CFG_EVT_ATTR_MAX - 1)

/* Scale-up SET command codes carried in CFG_EVT_ATTR_SCALEUP_CMD_CODE. Values
 * match the firmware MCDI opcodes so the driver relays the code without a
 * lookup table; consumers correlate a completion using these instead of
 * referencing the MCDI headers.
 */
enum cfg_scaleup_cmd_code {
  CFG_SCALEUP_CMD_SET_FABRIC_CONFIG = 0xcd,
  CFG_SCALEUP_CMD_SET_FABRIC_VPOD_CONFIG = 0xce,
  CFG_SCALEUP_CMD_SET_FABRIC_STATION_INFO = 0xcf,
};

enum { CFG_EVT_ATTR_TS_SECS = 1, CFG_EVT_ATTR_TS_NSECS, __CFG_EVT_ATTR_TS_MAX };
#define CFG_EVT_ATTR_TS_MAX (__CFG_EVT_ATTR_TS_MAX - 1)

enum {
  CFG_EVT_ATTR_NETPORT_LOGICAL_IDX = 1,
  CFG_EVT_ATTR_NETPORT_FAULT,
  CFG_EVT_ATTR_NETPORT_STREAMS_FAILOVER,
  CFG_EVT_ATTR_NETPORT_STREAMS_PAUSED,
  __CFG_EVT_ATTR_NETPORT_MAX
};
#define CFG_EVT_ATTR_NETPORT_MAX (__CFG_EVT_ATTR_NETPORT_MAX - 1)

/**
 * DOC: IFoE Config Userspace-Driver Command Interface
 *
 * The configuration driver exposes a set of commands via a netlink
 * interface for userspace processes to query and modify the IFoE
 * configuration.
 */
enum {
  CFG_CMD_CONNECT = 1,
  CFG_CMD_GET_VERSION,
  CFG_CMD_GET_IFOE_CONFIG,
  CFG_CMD_SET_ACCELERATOR_ID,
  CFG_CMD_SET_ACCELERATOR_CONFIG,
  CFG_CMD_SET_IFOE_CONFIG,
  CFG_CMD_GET_CAPABILITIES,
  CFG_CMD_GET_CURRENT_CONFIG_PHASE,
  CFG_CMD_SET_CONFIG_PHASE,
  CFG_CMD_SET_ENABLED_ACCELERATOR,
  CFG_CMD_RESET,
  CFG_CMD_GET_STATION_LIST,
  CFG_CMD_GET_NETPORT_LIST,
  CFG_CMD_STATION_CTRL,
  CFG_CMD_STATION_GET_STATE,
  CFG_CMD_NETPORT_CTRL,
  CFG_CMD_NETPORT_GET_STATE,
  CFG_CMD_NETPORT_SET_ADDR,
  CFG_CMD_NETPORT_SET_ACCELERATOR_ADDR_MAP,
  CFG_CMD_NETPORT_GET_PROPERTIES,
  CFG_CMD_SET_PATH_PORT_MAP,
  CFG_CMD_GET_PATH_PORT_MAP,
  CFG_CMD_IFOE_CONFIG_CRYPTO,
  CFG_CMD_IFOE_SET_TX_CRYPTO_KEY,
  CFG_CMD_IFOE_DISABLE_RX_CRYPTO_KEY,
  CFG_CMD_IFOE_SET_RX_CRYPTO_KEY,
  CFG_CMD_NETPORT_CONFIG_LINK_AUTO,
  CFG_CMD_NETPORT_CONFIG_LINK_MANUAL,
  CFG_CMD_NETPORT_GET_ACCELERATOR_ADDR_MAP,
  CFG_CMD_IFCP_GET_NETPORT_STATE,
  CFG_CMD_IFCP_GET_NETPORT_STATS,
  CFG_CMD_DIAG_CONFIG_PMA_LANE,
  CFG_CMD_DIAG_CONFIG_PRBS_TX,
  CFG_CMD_DIAG_CONFIG_PRBS_RX,
  CFG_CMD_DIAG_GET_PRBS_RESULTS,
  CFG_CMD_GET_SCALEUP_FABRIC_CONFIG,
  CFG_CMD_GET_SCALEUP_FABRIC_VPOD_CONFIG,
  CFG_CMD_GET_SCALEUP_FABRIC_STATION_INFO,
  CFG_CMD_GET_GPU_IDENTITY,
  CFG_CMD_GET_TELEMETRY_CATEGORY_MASK,
  CFG_CMD_SET_SCALEUP_FABRIC_CONFIG,
  CFG_CMD_SET_SCALEUP_FABRIC_VPOD_CONFIG,
  CFG_CMD_SET_SCALEUP_FABRIC_STATION_INFO,
  CFG_CMD_DIAG_PMA_RESYNC,
  CFG_CMD_SET_ACTIVE_ACCELERATOR,
  CFG_CMD_SET_TELEMETRY,
  CFG_CMD_L2PING_CONFIG,
  CFG_CMD_L2PING_START,
  CFG_CMD_L2PING_UPDATE,
  CFG_CMD_L2PING_GET_RESULTS,
  CFG_CMD_L2PING_FINI,
  CFG_CMD_GET_UAPI_INFO,
  CFG_CMD_GET_PRIVILEGE_MASK,
  CFG_CMD_GET_NET_QOS,
  CFG_CMD_NETPORT_GET_LLR,
  CFG_CMD_SET_LLR_STATIONS,
  CFG_CMD_GET_LLR_STATIONS,
  __CFG_CMD_MAX
};
#define CFG_CMD_MAX (__CFG_CMD_MAX - 1)

enum {
  CFG_ATTR_IFOE_CONFIG = 1,
  CFG_ATTR_DEV_ID,
  CFG_ATTR_PCI_ADDR,
  CFG_ATTR_ACCEL_CONFIG,
  CFG_ATTR_ACCELERATOR_ID,
  CFG_ATTR_CAPABILITIES,
  CFG_ATTR_FW_VERSION,
  CFG_ATTR_TELEMETRY_VERSION,
  CFG_ATTR_CONFIG_PHASE,
  CFG_ATTR_DESC_COUNT,
  CFG_ATTR_BANDWIDTH,
  CFG_ATTR_STATION_LABEL,
  CFG_ATTR_STATION_LOGICAL_IDX,
  CFG_ATTR_STATION_PHYSICAL_IDX,
  CFG_ATTR_STATION_STATE,
  CFG_ATTR_STATION_LINK_DOWN,
  CFG_ATTR_STATION_DX_ISOLATED,
  CFG_ATTR_NETPORT_COUNT,
  CFG_ATTR_NETPORT_LABEL,
  CFG_ATTR_NETPORT_LOGICAL_IDX,
  CFG_ATTR_NETPORT_REL_IDX,
  CFG_ATTR_NETPORT_STATE,
  CFG_ATTR_NETPORT_AUTONEG_ENABLED,
  CFG_ATTR_NETPORT_PARALLEL_DETECT_ENABLED,
  CFG_ATTR_NETPORT_LINK_FLAGS,
  CFG_ATTR_NETPORT_LINK_TECHNOLOGY,
  CFG_ATTR_NETPORT_FEC_MODE,
  CFG_ATTR_NETPORT_LOOPBACK_MODE,
  CFG_ATTR_NETPORT_IFOE_ADDR_TYPE,
  CFG_ATTR_NETPORT_IFOE_MAC_ADDR,
  CFG_ATTR_NETPORT_IFOE_IP_ADDR,
  CFG_ATTR_NETPORT_PERM_ADDR,
  CFG_ATTR_NETPORT_ACCELERATOR_ADDR_MAP,
  CFG_ATTR_NETPORT_ETH_TECH_MASK,
  CFG_ATTR_NETPORT_NUM_LANES,
  CFG_ATTR_NETPORT_MAX_FRAME_LEN,
  CFG_ATTR_ENABLED_ACCEL,
  CFG_ATTR_ENABLED_ACCEL_SIZE,
  CFG_ATTR_REENABLE_STREAMS,
  CFG_ATTR_PATH_TO_PORT_MAP,
  CFG_ATTR_CRYPTO_MODE,
  CFG_ATTR_CRYPTO_KEY,
  CFG_ATTR_CRYPTO_KEY_LEN,
  CFG_ATTR_CRYPTO_KEY_ID,
  CFG_ATTR_NETPORT0,
  CFG_ATTR_NETPORT1,
  CFG_ATTR_NETPORT2,
  CFG_ATTR_NETPORT3,
  CFG_ATTR_CATEGORY_MASK,
  CFG_ATTR_TELEMETRY_ENABLE,
  /* IFCP per-netport state attributes (response of CFG_CMD_IFCP_GET_NETPORT_STATE) */
  CFG_ATTR_IFCP_LOCAL_PORT_ID,
  CFG_ATTR_IFCP_LOCAL_LINK_UP,
  CFG_ATTR_IFCP_LOCAL_IN_ERROR,
  CFG_ATTR_IFCP_LOCAL_LL_UP,
  CFG_ATTR_IFCP_LOCAL_MAC_ADDR,
  CFG_ATTR_IFCP_PEER_DEVICE_ID,
  CFG_ATTR_IFCP_PEER_PORT_ID,
  CFG_ATTR_IFCP_PEER_ENABLED,
  CFG_ATTR_IFCP_PEER_IN_ERROR,
  CFG_ATTR_IFCP_PEER_ENCRYPT_MODE,
  CFG_ATTR_IFCP_PEER_MAC_ADDR,
  CFG_ATTR_IFCP_PEER_MTU,
  /* IFCP per-netport stats attributes (response of CFG_CMD_IFCP_GET_NETPORT_STATS) */
  CFG_ATTR_IFCP_STATS_RX_COUNT,
  CFG_ATTR_IFCP_STATS_TX_COUNT,
  CFG_ATTR_IFCP_STATS_TX_ERRORS,
  CFG_ATTR_IFCP_STATS_RX_DROPPED,
  CFG_ATTR_LANE_IDX,
  CFG_ATTR_ENABLE,
  CFG_ATTR_PMA_RATE,
  CFG_ATTR_TX_POLARITY,
  CFG_ATTR_RX_POLARITY,
  CFG_ATTR_PRBS_PATTERN,
  CFG_ATTR_USER_PATTERN,
  CFG_ATTR_RESYNC,
  CFG_ATTR_PRBS_RESULTS,
  /* Scale-up fabric config (response of CFG_CMD_GET_SCALEUP_FABRIC_CONFIG) */
  CFG_ATTR_SCALEUP_PHYSICAL_POD_ID,
  CFG_ATTR_SCALEUP_PHYSICAL_POD_SIZE,
  CFG_ATTR_SCALEUP_LOCAL_ACCELERATORS,
  /* Scale-up fabric vpod config (response of CFG_CMD_GET_SCALEUP_FABRIC_VPOD_CONFIG) */
  CFG_ATTR_SCALEUP_VIRTUAL_POD_ID,
  CFG_ATTR_SCALEUP_NPA_ADDRESS_MODE,
  CFG_ATTR_NETPORT_TOTAL_COUNT,
  /* Scale-up fabric station info (response of CFG_CMD_GET_SCALEUP_FABRIC_STATION_INFO) */
  CFG_ATTR_SCALEUP_STATION_COUNT,
  CFG_ATTR_SCALEUP_STATION_BANDWIDTH,
  CFG_ATTR_GPU_PHYS_ID,
  CFG_ATTR_GPU_NUM_GPUS,
  CFG_ATTR_GPU_TRAY_TYPE,
  CFG_ATTR_GPU_OAM_ID,
  CFG_ATTR_NETPORT_OUT_OF_SERVICE,
  CFG_ATTR_FW_REVISION,
  /* SET reply flag: non-zero means firmware started a background op that
   * will post one CFG_EVT_CMD_SCALEUP_OP_COMPLETE_EVENT (see the event
   * interface DOC above for the delivery/ordering contract).
   */
  CFG_ATTR_SCALEUP_OP_IN_PROGRESS,
  CFG_ATTR_PMA_RESYNC_STATUS,
  CFG_ATTR_BUILD_NAME,
  CFG_ATTR_FW_PROTOCOL_VERSION,
  CFG_ATTR_L2PING_HANDLE,
  CFG_ATTR_L2PING_SPEC,
  CFG_ATTR_L2PING_COMPLETE,
  CFG_ATTR_L2PING_PROGRESS,
  CFG_ATTR_L2PING_TOTAL,
  CFG_ATTR_L2PING_NUM_ACCELERATORS,
  CFG_ATTR_L2PING_NUM_NETPORTS,
  CFG_ATTR_L2PING_NUM_VCS,
  CFG_ATTR_L2PING_START_ACCELERATOR,
  CFG_ATTR_L2PING_MAX_ACCELERATORS,
  CFG_ATTR_L2PING_MAX_REPLY_BYTES,
  CFG_ATTR_L2PING_RETURNED_ACCELERATORS,
  CFG_ATTR_L2PING_ACCELERATORS,
  CFG_ATTR_PHY_FW_VERSION,
  CFG_ATTR_CLIENT_UAPI_MAJOR,
  CFG_ATTR_CLIENT_UAPI_MINOR,
  CFG_ATTR_DRIVER_UAPI_MAJOR,
  CFG_ATTR_DRIVER_UAPI_MINOR,
  CFG_ATTR_SELECTED_UAPI_MAJOR,
  CFG_ATTR_SELECTED_UAPI_MINOR,
  CFG_ATTR_PRBS_TX_INJECT_ERRORS,
  CFG_ATTR_PRIVILEGE_MASK,
  CFG_ATTR_NET_QOS,
  CFG_ATTR_LLR_MODE_LOCAL,
  CFG_ATTR_LLR_MODE_REMOTE,
  CFG_ATTR_LLR_TX_STATE,
  CFG_ATTR_LLR_RX_STATE,
  CFG_ATTR_LLR_STATION_MASK,
  __CFG_ATTR_MAX
};
#define CFG_ATTR_MAX (__CFG_ATTR_MAX - 1)

enum {
  CFG_ATTR_PRBS_RESULTS_VALID = 1,
  CFG_ATTR_PRBS_RESULTS_RXEQ_SUCCESS,
  CFG_ATTR_PRBS_RESULTS_CDR_LOCK,
  CFG_ATTR_PRBS_RESULTS_PATTERN_LOCK,
  CFG_ATTR_PRBS_RESULTS_OVERFLOW,
  CFG_ATTR_PRBS_RESULTS_ELAPSED_US,
  CFG_ATTR_PRBS_RESULTS_ERROR_COUNT,
  CFG_ATTR_PRBS_RESULTS_RESYNC_IN_PROGRESS,
  __CFG_ATTR_PRBS_RESULTS_MAX
};
#define CFG_ATTR_PRBS_RESULTS_MAX (__CFG_ATTR_PRBS_RESULTS_MAX - 1)

enum {
  CFG_ATTR_PMA_RESYNC_IN_PROGRESS = 1,
  CFG_ATTR_PMA_RESYNC_SIGNAL_DETECT_PRESENT,
  CFG_ATTR_PMA_RESYNC_SIGNAL_DETECT,
  CFG_ATTR_PMA_RESYNC_CDR_LOCK_PRESENT,
  CFG_ATTR_PMA_RESYNC_CDR_LOCK,
  __CFG_ATTR_PMA_RESYNC_MAX
};

#define CFG_ATTR_PMA_RESYNC_MAX (__CFG_ATTR_PMA_RESYNC_MAX - 1)

enum {
  CFG_ATTR_NETPORT_STATE_IDX = 1,
  CFG_ATTR_NETPORT_STATE_FAULT,
  CFG_ATTR_NETPORT_STATE_STREAMS_FAILOVER,
  CFG_ATTR_NETPORT_STATE_STREAMS_PAUSED,
  __CFG_ATTR_NETPORT_STATE_MAX
};
#define CFG_ATTR_NETPORT_STATE_MAX (__CFG_ATTR_NETPORT_STATE_MAX - 1)

enum {
  CFG_ATTR_IFOE_CONFIG_FLAGS = 1,
  CFG_ATTR_IFOE_CONFIG_ACCEL_ID,
  CFG_ATTR_IFOE_CONFIG_CURR_PHASE,
  CFG_ATTR_IFOE_CONFIG_VIRT_MODE,
  CFG_ATTR_IFOE_CONFIG_ENCAP_MODE,
  CFG_ATTR_IFOE_CONFIG_FAILOVER_MODE,
  CFG_ATTR_IFOE_CONFIG_CRYPTO_MODE,
  CFG_ATTR_IFOE_CONFIG_ENABLED_ACCEL,
  CFG_ATTR_IFOE_CONFIG_LOOPBACK_MODE,
  CFG_ATTR_IFOE_CONFIG_NUM_VCS,
  CFG_ATTR_IFOE_CONFIG_PROVIDER_ACTIVATION_MODE,
  CFG_ATTR_IFOE_CONFIG_USE_DSCP,
  CFG_ATTR_IFOE_CONFIG_TPID,
  CFG_ATTR_IFOE_CONFIG_VLAN_ID,
  __CFG_ATTR_IFOE_CONFIG_MAX
};
#define CFG_ATTR_IFOE_CONFIG_MAX (__CFG_ATTR_IFOE_CONFIG_MAX - 1)

enum {
  CFG_ATTR_ACCEL_CONFIG_BITMASK_SIZE = 1,
  CFG_ATTR_ACCEL_CONFIG_ACTIVE_BITMASK,
  CFG_ATTR_ACCEL_CONFIG_LOCAL_BITMASK,
  __CFG_ATTR_ACCEL_CONFIG_MAX
};
#define CFG_ATTR_ACCEL_CONFIG_MAX (__CFG_ATTR_ACCEL_CONFIG_MAX - 1)

enum {
  CFG_ATTR_CAPS_IFOE_STATION_COUNT = 1,
  CFG_ATTR_CAPS_ACCELERATOR_COUNT,
  CFG_ATTR_CAPS_NETPORTS_PER_STATION,
  CFG_ATTR_CAPS_PATHS_PER_STATION,
  CFG_ATTR_CAPS_SERDES_LANES_PER_STATION,
  /* Device-wide telemetry categories from MC_CMD_IFOE_GET_CAPABILITIES,
   * the same on PF and VF. CFG_ATTR_CATEGORY_MASK has the categories
   * a function can use.
   */
  CFG_ATTR_CAPS_TELEMETRY_CATEGORY_MASK,
  __CFG_ATTR_CAPABILITIES_MAX
};
#define CFG_ATTR_CAPABILITIES_MAX (__CFG_ATTR_CAPABILITIES_MAX - 1)

/**
 * DOC: IFoE L2-ping Netlink Interface
 *
 * L2 ping is a host-administrator diagnostic. All commands below require
 * administrative permission and operate on the single L2-ping session of the
 * device identified by CFG_ATTR_DEV_ID. A successful CONFIG returns a handle;
 * every later command must provide that handle. A second CONFIG fails while a
 * session exists. The client must issue FINI when done; closing its Netlink
 * socket does not end the session.
 *
 * CFG_CMD_L2PING_CONFIG:
 * - Request: CFG_ATTR_DEV_ID and CFG_ATTR_L2PING_SPEC (nested)
 * - Reply: CFG_ATTR_L2PING_HANDLE
 *
 * CFG_ATTR_L2PING_SPEC contains the traffic-selection flags, optional target
 * accelerator and netport, and CFG_ATTR_L2PING_SPEC_NUM_PINGS. The target IDs
 * are used only when their corresponding SPECIFY attribute is non-zero.
 *
 * CFG_CMD_L2PING_START:
 * - Request: CFG_ATTR_DEV_ID and CFG_ATTR_L2PING_HANDLE
 *
 * CFG_CMD_L2PING_UPDATE:
 * - Request: CFG_ATTR_DEV_ID and CFG_ATTR_L2PING_HANDLE
 * - Reply: CFG_ATTR_L2PING_HANDLE, CFG_ATTR_L2PING_COMPLETE,
 *   CFG_ATTR_L2PING_PROGRESS and CFG_ATTR_L2PING_TOTAL
 * - A complete reply also contains CFG_ATTR_L2PING_NUM_ACCELERATORS,
 *   CFG_ATTR_L2PING_NUM_NETPORTS and CFG_ATTR_L2PING_NUM_VCS
 *
 * CFG_CMD_L2PING_GET_RESULTS:
 * - Request: CFG_ATTR_DEV_ID, CFG_ATTR_L2PING_HANDLE,
 *   CFG_ATTR_L2PING_START_ACCELERATOR,
 *   CFG_ATTR_L2PING_MAX_ACCELERATORS and CFG_ATTR_L2PING_MAX_REPLY_BYTES
 * - Reply: the handle, start accelerator, result dimensions,
 *   CFG_ATTR_L2PING_RETURNED_ACCELERATORS and
 *   CFG_ATTR_L2PING_ACCELERATORS (nested)
 *
 * GET_RESULTS returns -EAGAIN until UPDATE reports completion.
 * CFG_ATTR_L2PING_MAX_REPLY_BYTES must be at least 512.
 *
 * Each entry of CFG_ATTR_L2PING_ACCELERATORS contains
 * a CFG_ATTR_L2PING_ACCEL_ENTRY nest with CFG_ATTR_L2PING_ACCEL_ID and
 * CFG_ATTR_L2PING_ACCEL_VALUES. The values are an array of struct
 * cfg_l2ping_nl_result in netport-major, VC-minor order. To
 * retrieve the next page, add CFG_ATTR_L2PING_RETURNED_ACCELERATORS to the
 * current start accelerator. Continue until that value reaches
 * CFG_ATTR_L2PING_NUM_ACCELERATORS. MAX_REPLY_BYTES lets the client limit a
 * reply, while the driver may return fewer accelerators to fit the Netlink
 * message.
 *
 * CFG_CMD_L2PING_FINI:
 * - Request: CFG_ATTR_DEV_ID and CFG_ATTR_L2PING_HANDLE
 *
 * FINI stops a running test if necessary and releases its resources. If
 * firmware cannot confirm that it has stopped writing the DMA results buffer,
 * FINI fails and the session remains allocated for a later retry or device
 * recovery.
 */
enum {
  CFG_ATTR_L2PING_SPEC_SPECIFY_ACCELERATOR = 1,
  CFG_ATTR_L2PING_SPEC_SPECIFY_NETPORT,
  CFG_ATTR_L2PING_SPEC_INCLUDE_IFOE_REQ,
  CFG_ATTR_L2PING_SPEC_INCLUDE_IFOE_RESP,
  CFG_ATTR_L2PING_SPEC_INCLUDE_NON_IFOE,
  CFG_ATTR_L2PING_SPEC_ACCELERATOR_ID,
  CFG_ATTR_L2PING_SPEC_NETPORT_IDX,
  CFG_ATTR_L2PING_SPEC_NUM_PINGS,
  __CFG_ATTR_L2PING_SPEC_MAX
};

#define CFG_ATTR_L2PING_SPEC_MAX (__CFG_ATTR_L2PING_SPEC_MAX - 1)

enum { CFG_ATTR_L2PING_ACCEL_ENTRY = 1, __CFG_ATTR_L2PING_ACCELS_MAX };

#define CFG_ATTR_L2PING_ACCELS_MAX (__CFG_ATTR_L2PING_ACCELS_MAX - 1)

enum { CFG_ATTR_L2PING_ACCEL_ID = 1, CFG_ATTR_L2PING_ACCEL_VALUES, __CFG_ATTR_L2PING_ACCEL_MAX };

#define CFG_ATTR_L2PING_ACCEL_MAX (__CFG_ATTR_L2PING_ACCEL_MAX - 1)

/**
 * struct cfg_l2ping_nl_result - Result for one netport and VC
 * @req_failures: IFoE Request ping failures
 * @resp_failures: IFoE Response ping failures
 * @non_ifoe_failures: Non-IFoE ping failures
 * @flags: Result validity and VC, using CFG_L2PING_NETPORT_* bits
 */
struct cfg_l2ping_nl_result {
  __u8 req_failures;
  __u8 resp_failures;
  __u8 non_ifoe_failures;
  __u8 flags;
};

enum {
  CFG_ATTR_VERSION_MAJOR = 1,
  CFG_ATTR_VERSION_MINOR,
  CFG_ATTR_VERSION_PATCH,
  CFG_ATTR_VERSION_TWEAK,
  __CFG_ATTR_VERSION_MAX
};

#define CFG_ATTR_VERSION_MAX (__CFG_ATTR_VERSION_MAX - 1)

/**
 * DOC: IFoE Network QoS Netlink Interface
 *
 * The VLAN, DSCP and PFC settings of each IFoE traffic class in use. The
 * firmware takes them from the BIOS APCB tokens or uses its defaults. The
 * settings that every class shares are in CFG_ATTR_IFOE_CONFIG.
 *
 * CFG_CMD_GET_NET_QOS:
 * - Request: CFG_ATTR_DEV_ID
 * - Reply: CFG_ATTR_NET_QOS (nested)
 * - Fails with -EOPNOTSUPP when the firmware does not support it
 *
 * CFG_ATTR_NET_QOS_CLASSES has one CFG_ATTR_NET_QOS_CLASS_ENTRY nest per class
 * in use. Userspace skips class IDs and attributes it does not know.
 */
enum cfg_net_qos_class_id {
  CFG_NET_QOS_VC0_REQ,
  CFG_NET_QOS_VC0_RSP,
  CFG_NET_QOS_NON_IFOE,
  CFG_NET_QOS_VC1_REQ,
  CFG_NET_QOS_VC1_RSP,
};

enum { CFG_ATTR_NET_QOS_CLASSES = 1, __CFG_ATTR_NET_QOS_MAX };

#define CFG_ATTR_NET_QOS_MAX (__CFG_ATTR_NET_QOS_MAX - 1)

enum { CFG_ATTR_NET_QOS_CLASS_ENTRY = 1, __CFG_ATTR_NET_QOS_CLASSES_MAX };

#define CFG_ATTR_NET_QOS_CLASSES_MAX (__CFG_ATTR_NET_QOS_CLASSES_MAX - 1)

enum {
  CFG_ATTR_NET_QOS_CLASS_ID = 1,
  CFG_ATTR_NET_QOS_CLASS_PCP,
  CFG_ATTR_NET_QOS_CLASS_DEI,
  CFG_ATTR_NET_QOS_CLASS_VLAN_TAG,
  CFG_ATTR_NET_QOS_CLASS_DSCP,
  CFG_ATTR_NET_QOS_CLASS_PFC_PRIO,
  CFG_ATTR_NET_QOS_CLASS_PFC_ENABLE,
  __CFG_ATTR_NET_QOS_CLASS_MAX
};

#define CFG_ATTR_NET_QOS_CLASS_MAX (__CFG_ATTR_NET_QOS_CLASS_MAX - 1)

#endif /* IFOE_UAPI_H */
