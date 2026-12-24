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
#ifndef UALOE_LIB_H
#define UALOE_LIB_H

#include <stdbool.h>
#include <stdint.h>
#include <time.h>

#include "ifoe_telemetry_hostapp.h"
#include "ualoe_mcdi_defs.h"

/**
 * Infinity Fabric over Ethernet (IFoE) provides Scale-Up network connectivity
 * within AMD GPU clusters. AMD GPU chipsets contain multiple instances of the
 * IFoE datapath and GPU remote memory transations are hashed to spread traffic
 * the different instances of IFoE to maximize bandwidth. Within each IFoE
 * datapath,there is an IFoE Station which handles the encapsulation of
 * Infinity Fabric into ethernet frames and also a series of Ethernet Network
 * Ports. Traffic is spread between Network Ports within each IFoE Station
 * using another hashing algorithm.
 *
 * @section IFoE Configuration Phases
 *
 * Configuration of the IFoE datapath takes place in phases where traffic flow
 * is only enabled after the completion of the configuration. The following
 * phases are defined:
 *   - System. Pre-OS configuration info from BIOS/APCP tokens
 *   - Provider. IFoE Datapath configuration carried out by the datacentre provider
 *   - Tenant. IFoE datapath configuration carried out by the datacentre tenant
 *   - Showtime. IFoE datapath active, GPU traffic flowing
 *   - Diagnostics. IFoE datapath not operational. Used to support diagnostics
 *       operations such as PRBS testing.
 *
 * Configuration phase transitions follow a restricted state transition
 * diagram:
 *
 *               /----------------------\
 *               v  |         |         |
 *   System -> Provider -> Tenant -> Showtime
 *                ^          ^ |        |
 *                |          \----------/
 *                v
 *           Diagnostics
 *
 * Clients transition between phases via a call to ualoe_next_config_phase()
 * or a call to ualoe_reset(), which will reset back to the Provider or Tenant
 * configuration phase, depending on the role of the client.
 * Additionally a diagnostics mode is supported to allow offline diagnostics
 * tests to be carried out e.g. Network Port PRBS. A PF FLR or ualoe_reset()
 * will reset back to the Provider configuration phase.
 *
 * System
 * ------
 * After the UALoE firmware boots, it will enter this phase waiting for the
 * UALoE station and network configuration. This configuration is provided by the
 * SoC before the host OS boots to allow IFoE to bring up and train the Network
 * Ports and therefore the host driver should not expect to ever see IFoE in
 * this state.
 *
 * Provider
 * --------
 * After the System configuration completes the firmware is in this state
 * waiting for the Provider to configure the IFoE datapath. This configuration
 * is provided from the AI Fabric Manager via the host kernel driver.
 * Configuration that the Provider should perform via the PF...
 *   ualoe_set_identity()
 *   ualoe_set_accelerator_config() or ualoe_set_active_accelerators()
 *   ualoe_set_ifoe_config()
 *   ifoe_netport_set_accelerator_addr_map()
 *   ifoe_netport_set_addr()
 *
 * Tenant
 * ------
 * After the core Provider configuration is complete, the firmware enters this
 * state waiting to receive the Tenant configuration. Configuration that the
 * Tenant should perform via the VF in virtualized mode or via the PF in Bare
 * Metal mode...
 *   ualoe_config_crypto()
 *   ualoe_enable_accelerators()
 *
 * Showtime
 * --------
 * Configuration is complete and the UALoE datapath is active.
 *
 * Diagnostics
 * -----------
 * Offline diagnostics mode
 *
 * @section IFoE Client Roles
 *
 * IFoE can be deployed in different configurations depending on whether
 * virtualization is being used and whether the customer is managing IFoE
 * through the PCI interface or via the IFoE network itself. To support
 * this API introduces the concept of Roles. The following Roles are
 * defined:
 *   - Provider. Role of datacentre provider. A client with this Role is
 *       responsible for configuration of the IFoE datapath including the
 *       local accelerator ID, the set of accelerators active within the
 *       GPU cluster, the MAC address tables etc.
 *   - Tenant. Role of datacentre tenant. A client with this Role is
 *       responsible for configuration of datapath encryption, validation
 *       of the configuration put in place by the Provider and carrying
 *       out the final step of enabling the IFoE datapath for traffic
 *       flow.
 * IFoE client (PCI PF and VF) typically have different roles depending on
 * the way the GPU cluster is being managed. For example:
 *   - In a virtualized environment where cluster management is over PCI,
 *     the PF has the role of Provider and the VF has the role of Tenant.
 *   - In a bare-metal environment where cluster management is over PCI,
 *     the PF has the roles of Provider and Tenant.
 *   - Where cluster management is in-band over the IFoE network, no
 *     PCI client will have the Provider role and the Tenant role may be
 *     the PF or VF depending on the whether virtualization is in use.
 *
 * @section IFoE Station Administration
 *
 * IFoE Stations have the following administrative states defined:
 *   - Disabled. IFoE datapath in reset / low-power state
 *   - Stopped. IFoE datapath not in use for IFoE traffic
 *   - Active. Configured and usable for IFoE traffic
 *
 * The state of an IFoE Station can only be changed administratively during
 * the Provider phase by clients who have the role of datacentre Provider.
 *
 * @section Network Port Administration
 *
 * Network ports have the following administrative states defined:
 *   - Enabled. Port is enabled and link may be up depending on the link
 *       partner and link settings
 *   - Link Disabled. Nework Port in idle state, powered on but with the
 *       link administratively down
 *   - Power Off. Link is down and network port hardware is in lower power state
 *
 * Network port states can be changed in any configuration phase (with the
 * exception of System) by clients who have the role of datacentre Provider.
 *
 * @section Default States
 *
 * After the pre-OS phase, where the set of configured IFoE stations and the
 * network port mode is configured via APCB tokens and the configuration phase
 * transitions to Provider, the default states are:
 *   - All configured IFoE Stations: Active
 *   - All configured Network Ports: Enabled
 *
 * @section IFoE Configuration Phase Transitions
 *
 * The following table shows how IFoE Config Phase transitions affect IFoE
 * station and Netport state. In the table below, changes only apply to those
 * instances that are configured during the boot / pre-OS phase. Stations and
 * associated Network Ports not enabled for the platform will remain disabled
 * and powered down at all times and are not visible to the user via the API below.
 *
 * -----------------------------------------------------------------------------------
 * | Config Phase | Config Phase | Station State | Netport State |       Notes       |
 * |     From     |      To      |     Effect    |    Effect     |                   |
 * |---------------------------------------------------------------------------------|
 * | System       | Provider     | -> Active     | -> Enabled    | Only happens once |
 * |              |              |               |               | on system boot    |
 * |---------------------------------------------------------------------------------|
 * | Provider     | Tenant       | no change     | no change     |                   |
 * |---------------------------------------------------------------------------------|
 * | Tenant       | Showtime     | no change     | no change     |                   |
 * |---------------------------------------------------------------------------------|
 * | Provider,    | Provider     | -> Active     | no change     | Provider config   |
 * | Tenant,      |              |               |               | reset             |
 * | Showtime,    |              |               |               |                   |
 * | Dignostics   |              |               |               |                   |
 * |---------------------------------------------------------------------------------|
 * | Tenant,      | Tenant       | no change     | no change     | Tenant config     |
 * | Showtime     |              |               |               | reset             |
 * |---------------------------------------------------------------------------------|
 * | Provider     | Diagnostics  | no change     | no change     |                   |
 * -----------------------------------------------------------------------------------
 *
 * @section PCI Function Level Reset (FLR)
 *
 * FLR operations are equivalent to IFOE Configuration Reset operations i.e. the
 * behaviour depends on the Role of the PCI function. For example in a virtualized
 * scenario where the PF has the role of Provider and the VF has the role of Tenant:
 *   - PF FLR is equivalent to a Provider Configuration Reset
 *   - VF FLR is equivalent to a Tenant Configuration Reset
 * In the case where a client has both Provider and Tenant roles, a configuration
 * reset or FLR will perform an Provider Configuration Reset.
 *
 * @section IFoE Station State Changes
 *
 * The state of individual IFoE stations can only be changed in the Provider
 * configuration phase by a client with the Provider role.
 *
 * IFoE Station State change events are sent in the following scenarios
 *   - Network Port state change i.e. one of the network ports used by the IFoE
 *     station is administratively enabled/disabled or the link status changes
 *   - The IFoE administrative state changes i.e. the station is enabled or
 *     disabled
 *   - There is a fault with an IFoE datastream i.e. one of the streams failed
 *     over (or was paused if failover was not possible)
 *   - There is a fault causing the IFoE datapath to go into DX isolation
 *     (disconnection from SDP switch).
 *
 * @section Network Port State Changes
 *
 * The state of Network Ports can be changed in any configuration phase
 * (except the System pre-OS phase). Only clients with Provider role are
 * permitted to change the state. Note that disabling a Network Port during
 * showtime while GPU traffic is flowing is dangerous and could result in a
 * GPU remote memory access timing out.
 *
 * Network Port state change events are sent in the following scenarios:
 *   - Network Port administrative state change i.e. a network port is
 *     disabled or powered off or
 *   - The link status of a network port changes i.e. a network cable is
 *     unplugged or a link comes up.
 */

/** UALoE library source compatibility version. This is incremented
 * whenever a definition is added, removed or changed such that a
 * client might need to guard its use with a compile-time check.
 * It is independent of CFG_UAPI_MAJOR/MINOR in cbl_cfg/uapi.h, which
 * versions the wire protocol between this library and the driver.
 */
#define UALOE_LIB_VERSION_MAJOR 0
#define UALOE_LIB_VERSION_MINOR 17
#define UALOE_LIB_VERSION_PATCH 0

/* ----------------- */
/* Types and Defines */
/* ----------------- */

/** Handle of an UALoE driver instance */
typedef int ualoe_handle_t;

/** Size of an IFoE textual label */
#define UALOE_LABEL_SIZE (32)

/** Size of a firmware revision identifier */
#define UALOE_REVISION_SIZE (16)

/** Size of a firmware build name string */
#define UALOE_BUILD_NAME_SIZE (64)

/** Maximum number of Network Ports per IFoE Station */
#define UALOE_MAX_NETPORTS_PER_IFOE_STATION (4)

/** Size of the Link Level Retry station bitmap, in 32-bit words */
#define UALOE_LLR_STATIONS_WORDS (32)

/** Defines size of a crypto key */
#define UALOE_CRYPTO_KEY_SIZE (8)

/** Size of a MAC address */
#define UALOE_MAC_ADDRESS_SIZE (6)

/** Maximum number of pings supported per path for the L2Ping mechanism */
#define UALOE_L2PING_MAX_PINGS (255)

/** Maximum number of virtual channels (VCs) per network port in L2Ping
 * results */
#define UALOE_L2PING_MAX_VCS (4)

/** Enum defining the different Configuration Phases for IFoE */
typedef enum ualoe_config_phase {
  UALOE_CONFIG_PHASE_SYSTEM,
  UALOE_CONFIG_PHASE_PROVIDER,
  UALOE_CONFIG_PHASE_TENANT,
  UALOE_CONFIG_PHASE_SHOWTIME,
  UALOE_CONFIG_PHASE_DIAGNOSTICS
} ualoe_config_phase_e;

/** For the client there are 2 roles defined: Provider and Tenant.
 * The Provider is responsible for configuring the IFoE datapath, including
 * setting the set of the accelerators in the vpod, which of these is local
 * and configuring various global settings. The Tenant is responsible for
 * configuring encryption (if required), validating the Provider configuration,
 * enabling communications with remote accelerators and transitioning the
 * datapath to showtime.
 *
 * ifoe_virt_mode_e defines the virtualization mode in which IFoE is operating.
 * This controls whether IFoE is operating with a host hypervisor (PF) and
 * guest (VM) or in baremetal mode using the PF only.
 * In virtualized mode, the PF has the role of Provider and VF has the role of
 * Tenant. In bare-metal mode, the PF has both the role of Provider and Tenant
 * and the VF is not used.
 */
typedef enum ifoe_virt_mode {
  IFOE_VIRT_MODE_VIRTUALIZED,
  IFOE_VIRT_MODE_BARE_METAL
} ifoe_virt_mode_e;

/** Enum defining the encapsulation mode that will be used for IFoE traffic */
typedef enum ifoe_encap_type {
  IFOE_ENCAP_TYPE_ETHERNET,
  IFOE_ENCAP_TYPE_TF1,
  IFOE_ENCAP_TYPE_IP
} ifoe_encap_type_e;

/** Enum defining the failover mode that should be used
 *
 * When failover is disabled and a retransmission timeout occurs for an IFoE
 * stream, the stream will be paused and the caller notified. It is the
 * responsibility of the client to take action before the failed memory
 * transaction times out.
 *
 * When infinite retry is selected, the retransmission timeout is disabled. A
 * stream whose packets are not acknowledged keeps retransmitting indefinitely
 * on its current Network Port until it succeeds or the Provider remaps it with
 * ifoe_set_path_to_port_map(). It is neither failed over nor paused; the
 * streams_failover and streams_paused counts are not changed and no event is
 * sent.
 *
 * When failover is enabled and a retransmission timeout occurs for an IFoE
 * stream, the firmware looks at the other paths of the same IFoE Station to
 * the same remote accelerator.
 *
 * Each path (per accelerator, per station) has a current port and a default
 * port:
 *   - When traffic starts, a path's default port is the port it is initially
 *     mapped to.
 *   - ifoe_set_path_to_port_map() moves the path to the requested port and
 *     makes that port its new default port. It also clears the path's
 *     failover/paused counts.
 *   - An automatic failover moves the path to another port but does not
 *     change its default port.
 *
 * When a path fails on its current port, FW chooses where to send it:
 *   1. Failover: FW picks another port that is currently carrying traffic for
 *      the same accelerator. If more than one qualifies, it picks the least
 *      loaded.
 *        - A port carrying no traffic for that accelerator is never chosen,
 *          even if its link is up.
 *        - Earlier failovers on a port do not exclude it.
 *        - The streams_failover counter of the path's default port is
 *          incremented.
 *   2. Fallback: if no such port exists, the path returns to its default port
 *      and retries there.
 *        - This happens even if the default port has failed before or
 *          currently carries no traffic. FW does not check the port's health
 *          first.
 *        - The streams_paused counter of the path's default port is
 *          incremented. If the path had already failed over, the
 *          streams_failover counter of that port is decremented.
 *
 * Notes:
 *   - FW handles each path's failure separately, one at a time. When several
 *     paths fail together, the result can depend on the order. A path that
 *     falls back to its default port carries traffic there again, which makes
 *     that port a failover target for paths that fail after it.
 *
 * Examples:
 * Start: paths A and B on port 0 (default port 0), paths C and D on port 1
 * (default port 1).
 *   - Case 1: ifoe_set_path_to_port_map() moves C and D to port 0: all four
 *     paths have default port 0. If port 0 then fails, nothing is running on
 *     port 1, so every path falls back to port 0 and retries there
 *     (streams_paused).
 *   - Case 2: port 1 fails: C and D fail over to port 0 but keep default port 1
 *     (streams_failover). If port 0 then fails:
 *        - C and D fall back to port 1 (streams_paused).
 *        - A and B fall back to port 0 (streams_paused), unless C or D is
 *          already running on port 1 when they fail. In that case they fail
 *          over to port 1 (streams_failover).
 *
 * A remapped stream may move again after a subsequent retransmission timeout.
 * Its default Network Port changes only when the Provider changes the mapping.
 * The expected workflow with failover enabled is:
 *   1. On UALOE_EVENT_IFOE_LINK_CHANGE, call ifoe_station_get_state() to read
 *      the per Network Port streams_failover and streams_paused counts.
 *   2. Use ifoe_get_path_to_port_map() to see which Network Port each path
 *      is currently mapped to, including paths moved by a failover.
 *   3. When the fault is resolved, or to use different Network Ports, the
 *      Provider calls ifoe_set_path_to_port_map() in the Showtime phase. This
 *      moves the affected streams to the requested Network Ports and clears
 *      their streams_failover and streams_paused counts.
 */
typedef enum ifoe_failover_mode {
  IFOE_FAILOVER_DISABLED,
  IFOE_FAILOVER_ENABLED,
  IFOE_FAILOVER_INFINITE_RETRY
} ifoe_failover_mode_e;

/** Enum defining the loopback modes for IFoE */
typedef enum ifoe_loopback_mode {
  IFOE_LOOPBACK_OFF,
  IFOE_LOOPBACK_IFOE,
  IFOE_LOOPBACK_IFOE_PRE_MAC
} ifoe_loopback_mode_e;

/** Enum defining the provider activation mode, which determines the
 * privileges assigned to the Provider. The firmware default is AUTO and the
 * mode is kept across a PF reset. */
typedef enum ifoe_provider_activation_mode {
  /** Not a mode. Reported by firmware that does not support the mode. */
  IFOE_PROVIDER_ACTIVATION_INVALID,
  /** The Provider drives the device all the way to Showtime. This is the
   * existing behaviour. */
  IFOE_PROVIDER_ACTIVATION_AUTO,
  /** The Provider drives the device only up to the Tenant phase, delegates
   * further provisioning to the Tenant and holds only the Provider
   * privilege. */
  IFOE_PROVIDER_ACTIVATION_DELEGATED
} ifoe_provider_activation_mode_e;

/** Enum defining the encryption mode to be used for UALoE traffic */
typedef enum ualoe_crypto_mode {
  UALOE_CRYPTO_MODE_OFF,
  UALOE_CRYPTO_MODE_AES_GCM_256
} ualoe_crypto_mode_e;

/** Enum defining the IFCP peer encryption policy as reported in IFCP Discovery.
 * This describes the peer's capability/preference, not the local datapath mode.
 */
typedef enum ualoe_ifcp_peer_encrypt_policy {
  UALOE_IFCP_PEER_ENCRYPT_POLICY_NOT_CAPABLE = 0,
  UALOE_IFCP_PEER_ENCRYPT_POLICY_DESIRED = 1,
  UALOE_IFCP_PEER_ENCRYPT_POLICY_MANDATORY = 2,
} ualoe_ifcp_peer_encrypt_policy_e;

/** Enum used to specify the encryption key ID used for UALoE traffic */
typedef enum ualoe_crypto_key_id {
  UALOE_CRYPTO_KEY_ID_0,
  UALOE_CRYPTO_KEY_ID_1
} ualoe_crypto_key_id_e;

/** Enum defining the state of an IFoE Station */
typedef enum ifoe_station_state {
  /** In this state an IFoE station is disabled and the datapath hardware
   * logic placed into reset */
  IFOE_STATION_DISABLED,
  /** In this state, the IFoE station is in a state where the datapath is not
   * not active and traffic originating from both SDP and the network will be
   * dropped. */
  IFOE_STATION_STOPPED,
  /** In this state, the IFoE datapath is enabled with traffic flow enabled
   * in both directions */
  IFOE_STATION_ACTIVE
} ifoe_station_state_e;

/** Enum defining the state of a Network Port */
typedef enum ifoe_netport_state {
  /** In this state the network port is disabled and powered off */
  IFOE_NETPORT_POWEROFF,
  /** In this state, the Network Port is in an idle state, powered on
   * but not being used for IFoE traffic flow */
  IFOE_NETPORT_IDLE,
  /** In this state, the network port is enabled for IFoE traffic */
  IFOE_NETPORT_ENABLED
} ifoe_netport_state_e;

/** Structure defining an UALoE version (major.minor.patch.tweak). */
typedef struct ualoe_version_s {
  uint32_t major;
  uint32_t minor;
  uint32_t patch;
  uint32_t tweak;
  uint8_t revision[UALOE_REVISION_SIZE];
  char build_name[UALOE_BUILD_NAME_SIZE];
  uint32_t fw_protocol_version;
} ualoe_version_t;

/** Structure defining a version (major.minor.patch.tweak) */
typedef struct ualoe_version_ext_s {
  uint32_t major;
  uint32_t minor;
  uint32_t patch;
  uint32_t tweak;
} ualoe_version_ext_t;

/** ualoe_module_version_t.present: the versions that were reported */
#define UALOE_MODULE_VERSION_HAS_LIB (1U << 0)
#define UALOE_MODULE_VERSION_HAS_FW (1U << 1)
#define UALOE_MODULE_VERSION_HAS_FW_REVISION (1U << 2)
#define UALOE_MODULE_VERSION_HAS_FW_BUILD_NAME (1U << 3)
#define UALOE_MODULE_VERSION_HAS_FW_PROTOCOL_VERSION (1U << 4)
#define UALOE_MODULE_VERSION_HAS_TELEMETRY (1U << 5)
#define UALOE_MODULE_VERSION_HAS_PHY_FW (1U << 6)

/** Versions of the UALoE library and of the device firmware */
typedef struct ualoe_module_version_s {
  /** Bitmask of UALOE_MODULE_VERSION_HAS_* for the versions reported */
  uint32_t present;
  /** UALoE library version */
  ualoe_version_ext_t lib_version;
  /** Firmware version */
  ualoe_version_ext_t fw_version;
  /** Firmware git revision */
  uint8_t fw_revision[UALOE_REVISION_SIZE];
  /** Firmware build name */
  char fw_build_name[UALOE_BUILD_NAME_SIZE];
  /** Firmware protocol version */
  uint32_t fw_protocol_version;
  /** Telemetry version */
  ualoe_version_ext_t telemetry_version;
  /** PHY firmware version */
  ualoe_version_ext_t phy_fw_version;
} ualoe_module_version_t;

/** Structure defining a textual label. Labels must be null terminated */
typedef struct ualoe_label_s {
  char text[UALOE_LABEL_SIZE];
} ualoe_label_t;

/** Structure defining UALoE device capabilities */
typedef struct ualoe_capabilities_s {
  /** Number of IFoE Stations configured for use */
  unsigned num_configured_stations;
  /** Number of accelerators supported by the device */
  unsigned max_accelerators;
  /** Number of Network Ports per configured IFoE station. Note that this gives
   * the maximum number of network ports. Certain GPU cluster configurations
   * have some IFoE stations with fewer functional network ports.
   */
  unsigned num_netports_per_station;
  /** Number of IFoE paths per configured IFoE station. Note that this gives
   * the maximum number of paths available. Where an IFoE station has a reduced
   * number of functional network ports, the number of paths will also be
   * reduced and will equal the number of ports.
   */
  unsigned num_paths_per_station;
  /** Number of SerDes lanes per configured IFoE station. This is the number of
   * network port SerDes lanes associated with a single IFoE station i.e. the
   * number of lanes per network port multiplied by num_netports_per_station.
   * A value of 0 indicates that it has not been reported by lower layers.
   */
  unsigned num_serdes_lanes_per_station;
  /** Bitmask of telemetry categories supported by the firmware (see
   * UALOE_TELEMETRY_CATEGORY_MASK). Not all of them may be available to this
   * client, see ualoe_telemetry_get_category_mask(). A value of 0 indicates
   * that it has not been reported by lower layers.
   */
  unsigned telemetry_categories;
} ualoe_capabilities_t;

/** Structure to hold an encryption/decryption key */
typedef struct ualoe_crypto_key_s {
  uint32_t key[UALOE_CRYPTO_KEY_SIZE];
} ualoe_crypto_key_t;

/** Flags indicating items that have been configured by a client (as opposed
 * to being at the firmware default)
 */
#define IFOE_ACCELERATOR_ID_CONFIGURED (1 << 0)
#define IFOE_VIRT_MODE_CONFIGURED (1 << 2)
#define IFOE_ENCAP_MODE_CONFIGURED (1 << 3)
#define IFOE_FAILOVER_MODE_CONFIGURED (1 << 4)
#define IFOE_CRYPTO_MODE_CONFIGURED (1 << 5)
#define IFOE_LOOPBACK_MODE_CONFIGURED (1 << 6)
#define IFOE_ACTIVE_ACCELERATORS_CONFIGURED (1 << 7)
#define IFOE_LOCAL_ACCELERATORS_CONFIGURED (1 << 8)
#define IFOE_ENABLED_ACCELERATORS_CONFIGURED (1 << 9)
#define IFOE_NUM_VCS_CONFIGURED (1 << 10)

/** Structure defining the global IFoE configuration */
typedef struct ifoe_config_s {
  /** Status flags indicating what has been configured by a client. If clear,
   * this means that the configuration is currently the firmware default. Note
   * that if an item has been configured by a client, whether this was by the
   * Provider or by the Tenant, the flag will be set even if the configuration
   * item matches the firmware default. */
  unsigned configured_flags;
  /** The GPU accelerator ID of the GPU connected to this IFoE system. The
   * firmware default when unconfigured and/or following a PF FLR is 0. */
  unsigned accelerator_id;
  /** Current IFoE configuration phase. When unconfigured and/or following
   * a PF FLR, this will be UALOE_CONFIG_PHASE_PROVIDER. */
  ualoe_config_phase_e current_phase;
  /** Virtualization mode. When unconfigured and/or following a PF FLR,
   * this will be IFOE_VIRT_MODE_VIRTUALIZED. */
  ifoe_virt_mode_e virt_mode;
  /** Encapsulation mode. When unconfigured and/or following a PF FLR, this
   * will be IFOE_ENCAP_TYPE_ETHERNET. */
  ifoe_encap_type_e encap_mode;
  /** Failover mode. When unconfigured and/or following a PF FLR, this will
   * be IFOE_FAILOVER_ENABLED. */
  ifoe_failover_mode_e failover_mode;
  /** Encryption mode. When unconfigured and/or following a PF FLR, this
   * will be UALOE_CRYPTO_MODE_OFF. */
  ualoe_crypto_mode_e crypto_mode;
  /** Loopback mode */
  ifoe_loopback_mode_e loopback_mode;
} ifoe_config_t;

/** ualoe_ifoe_cfg_t.present: the items given or reported */
#define UALOE_IFOE_CFG_HAS_VIRT_MODE (1U << 0)
#define UALOE_IFOE_CFG_HAS_ENCAP_TYPE (1U << 1)
#define UALOE_IFOE_CFG_HAS_FAILOVER_MODE (1U << 2)
#define UALOE_IFOE_CFG_HAS_LOOPBACK_MODE (1U << 3)
#define UALOE_IFOE_CFG_HAS_NUM_VCS (1U << 4)
#define UALOE_IFOE_CFG_HAS_ACTIVATION_MODE (1U << 5)
#define UALOE_IFOE_CFG_HAS_CONFIGURED_FLAGS (1U << 6)
#define UALOE_IFOE_CFG_HAS_ACCELERATOR_ID (1U << 7)
#define UALOE_IFOE_CFG_HAS_CURRENT_PHASE (1U << 8)
#define UALOE_IFOE_CFG_HAS_CRYPTO_MODE (1U << 9)
#define UALOE_IFOE_CFG_HAS_USE_DSCP (1U << 10)
#define UALOE_IFOE_CFG_HAS_TPID (1U << 11)
#define UALOE_IFOE_CFG_HAS_VLAN_ID (1U << 12)

/** IFoE configuration for ualoe_set_ifoe_config_v3() and
 * ualoe_get_ifoe_config_v2(). Items are as in ifoe_config_t and
 * ualoe_set_ifoe_config_v2(); an item is valid only if its bit is set in
 * present. */
typedef struct ualoe_ifoe_cfg_s {
  /** Bitmask of UALOE_IFOE_CFG_HAS_* for the items given or reported */
  uint32_t present;
  /** Virtualization mode */
  ifoe_virt_mode_e virt_mode;
  /** Encapsulation type */
  ifoe_encap_type_e encap_type;
  /** Failover mode */
  ifoe_failover_mode_e failover_mode;
  /** Loopback mode */
  ifoe_loopback_mode_e loopback_mode;
  /** Number of IFoE v2 virtual channels (1 or 2) */
  unsigned num_vcs;
  /** Provider activation mode (AUTO or DELEGATED) */
  ifoe_provider_activation_mode_e activation_mode;
  /** Get only. IFOE_*_CONFIGURED flags of the items configured by a client */
  unsigned configured_flags;
  /** Get only. ID of the GPU accelerator connected to this IFoE system */
  unsigned accelerator_id;
  /** Get only. Current IFoE configuration phase */
  ualoe_config_phase_e current_phase;
  /** Get only. Encryption mode */
  ualoe_crypto_mode_e crypto_mode;
  /** Get only. Every IFoE traffic class classifies received IPv4 traffic by
   * DSCP rather than by PCP */
  bool use_dscp;
  /** Get only. VLAN tag protocol identifier that every IFoE traffic class
   * uses */
  uint16_t tpid;
  /** Get only. VLAN ID that every IFoE traffic class uses, 0-4095 */
  uint16_t vlan_id;
} ualoe_ifoe_cfg_t;

/** Structure defining an IFoE Station descriptor */
typedef struct ifoe_station_desc_s {
  /** Label of IFoE station */
  ualoe_label_t name;
  /** Logical index of the IFoE Station within the device. Logical indices are
   * numbered sequentially from zero. */
  unsigned logical_idx;
  /** Physical index of the IFoE Station within the device */
  unsigned physical_idx;
} ifoe_station_desc_t;

/** Structure defining the state of an IFoE Station
 *
 * The set of IFoE Stations is configured in the BIOS and will be set before
 * IFoE transitions to the Provider configuration phase. The initial state of
 * each IFoE Station at the start of the Provider phase is as follows:
 *   .state = IFOE_STATION_ACTIVE
 *   .dx_isolated = FALSE
 *   .netports[].streams_failover = 0
 *   .netports[].streams_paused = 0
 * The value of other fields depends on the station instance and the state of
 * the underlying network ports.
 */
typedef struct ifoe_station_state_s {
  /** IFoE Station state */
  ifoe_station_state_e state;
  /** An IFoE Station Logical Link represents the network link provided by the
   * set of underlying physical network ports. This boolean indicates that the
   * logical link is down. It will only be true if _all_ the underlying network
   * ports are down and traffic flow to the ethernet network is not possible. */
  bool link_down;
  /** Boolean indicating that that datapath interface between IFoE and data
   * fabric is isolated i.e. no data flow is disabled in both directions. */
  bool dx_isolated;
  /** Bandwidth of the IFoE logical link in Gbits/s. If the logical link
   * is degraded due to an issue with one of the underlying Network Ports,
   * this bandwidth will be reduced. */
  unsigned bandwidth;
  /** Logical index of the IFoE Station within the device. Logical indices are
   * numbered sequentially from zero. */
  unsigned logical_idx;
  /** Physical index of the IFoE Station within the device */
  unsigned physical_idx;
  /** Number of Network Ports configured for the IFoE station. Note that this
   * will be greater than 0. */
  unsigned netport_count;
  /** Array of Network Port information */
  struct {
    /** Logical index of the network port */
    unsigned logical_idx;
    /** When true, indicates that there is a fault on the network port. */
    bool fault;
    /** Number of streams whose default port is this Network Port and that are
     * currently remapped to another Network Port after a retransmission
     * timeout. Cleared when ifoe_set_path_to_port_map() sets the mapping for
     * the stream. Counter is only active when failover is enabled. */
    unsigned streams_failover;
    /** Number of streams whose default port is this Network Port and that hit
     * a retransmission timeout without being failed over. With failover
     * disabled the stream is paused. With failover enabled this happens when
     * no other Network Port was available; the stream is restarted on its
     * default Network Port and keeps retransmitting. Cleared when
     * ifoe_set_path_to_port_map() sets the mapping for the stream. Not used
     * with IFOE_FAILOVER_INFINITE_RETRY. */
    unsigned streams_paused;
  } netports[UALOE_MAX_NETPORTS_PER_IFOE_STATION];
} ifoe_station_state_t;

/** Structure defining Network Port properties */
typedef struct ualoe_netport_properties_s {
  /** Bitmask of ethernet technologies supported (see UALOE_ETH_TECH_MASK) */
  __uint128_t eth_tech_mask;
  /** Bitmask of FEC modes supported (see UALOE_FEC_MODE_MASK) */
  uint32_t fec_modes;
  /** Number of serdes lanes used in the configured port mode */
  unsigned num_lanes;
  /** Bitmask of loopback modes supported (see UALOE_NETPORT_LOOPBACK_MASK) */
  uint64_t loopback_modes;
  /** Maximum frame length supported */
  unsigned max_frame_len;
} ualoe_netport_properties_t;

/** Structure defining an Network Port descriptor */
typedef struct ifoe_netport_desc_s {
  /** Label of Network Port */
  ualoe_label_t name;
  /** Logical index of the Network Port */
  unsigned logical_idx;
  /** IFoE Station that Network Port is part of */
  ualoe_label_t station_name;
  /** Logical index of the IFoE Station */
  unsigned station_idx;
  /** Station-relative index for this Network Port. Within each IFoE station
   * Network Ports are numbered sequentially from zero. */
  unsigned station_rel_netport_idx;
  /** Netport is unusable */
  bool out_of_service;
} ifoe_netport_desc_t;

/** Structure containing the state of a Network Port
 *
 * The set of Network Ports is configured in the BIOS based on the port mode
 * and the number of configured IFoE stations and will be set before IFoE
 * transitions to the Provider configuration phase. The initial state of each
 * Network Port after boot is as follows:
 *   .state = IFOE_NETPORT_ENABLED
 *   .autoneg_enabled = TRUE
 *   .parallel_detect_enabled = TRUE
 *   .loopback_mode = UALOE_NETPORT_LOOPBACK_NONE
 * The value of other fields depends on the network port link status and
 * the link technology and FEC mode negotiated with the link partner.
 */
typedef struct ifoe_netport_state_s {
  /** Network Port state */
  ifoe_netport_state_e state;
  /** Boolean indicating whether Auto-Negotiation is enabled */
  bool autoneg_enabled;
  /** Boolean indicating whether Parallel-Detect is enabled */
  bool parallel_detect_enabled;
  /** Network Port link status flags. For the definition of the flags, refer
   * to the defines UALOE_NETPORT_STATUS_FLAG_* in ualoe_mcdi_defs.h. */
  uint64_t link_flags;
  /** Configured link technology */
  ualoe_eth_tech_e link_technology;
  /** FEC mode in use */
  ualoe_fec_mode_e fec_mode;
  /** Loopback mode */
  ualoe_netport_loopback_mode_e loopback_mode;
  /** MAC address configured for IFoE traffic */
  uint8_t ifoe_mac_addr[UALOE_MAC_ADDRESS_SIZE];
  /** Permanent MAC address assigned to this Network Port. This can be used for
   * non-IFoE traffic. */
  uint8_t permanent_mac_addr[UALOE_MAC_ADDRESS_SIZE];
} ifoe_netport_state_t;

/** Enum defining the Link Level Retry transmit states, as in Ultra Ethernet
 * Specification 1.0.3 section 5.1.5 */
typedef enum ualoe_llr_tx_state_e {
  UALOE_LLR_TX_OFF = 0,
  UALOE_LLR_TX_INIT = 1,
  UALOE_LLR_TX_ADVANCE = 2,
  UALOE_LLR_TX_REPLAY = 3,
  UALOE_LLR_TX_FLUSH = 4,
} ualoe_llr_tx_state_e;

/** Enum defining the Link Level Retry receive states, as in Ultra Ethernet
 * Specification 1.0.3 section 5.1.6 */
typedef enum ualoe_llr_rx_state_e {
  UALOE_LLR_RX_OFF = 0,
  UALOE_LLR_RX_SEND_ACKS = 1,
  UALOE_LLR_RX_SEND_NACK = 2,
} ualoe_llr_rx_state_e;

/** Structure containing the Link Level Retry state of a Network Port
 *
 * Link Level Retry is enabled per IFoE Station, so every Network Port of a
 * station reports the same modes. The transmit and receive states are per
 * Network Port.
 */
typedef struct ualoe_llr_state_s {
  /** Link Level Retry is enabled for received frames */
  bool mode_local;
  /** Link Level Retry is enabled for transmitted frames */
  bool mode_remote;
  /** Transmit state, a ualoe_llr_tx_state_e value */
  uint8_t tx_state;
  /** Receive state, a ualoe_llr_rx_state_e value */
  uint8_t rx_state;
} ualoe_llr_state_t;

/** Structure containing the IFCP per-netport state.
 *
 * The peer_* fields below (peer_device_id, peer_port_id, peer_enabled,
 * peer_in_error, peer_encrypt_policy, peer_mac_addr, peer_mtu) are only
 * valid when the local link is up (i.e. local_link_up == true). When
 * local_link_up is false the peer fields are not populated by firmware
 * and should be considered invalid.
 */
typedef struct ifoe_ifcp_netport_state_s {
  /** Local IFCP port id (logical netport index used in IFCP Discovery) */
  uint32_t local_port_id;
  /** Local physical link is up. This value is derived from the Network Port
   * state (see ifoe_netport_state_t) — the IFCP layer reports the link as up
   * only when the underlying netport reports the link as up. */
  bool local_link_up;
  /** Local IFCP port reports an error */
  bool local_in_error;
  /** Local IFCP link-level (LL) protocol is up. Only meaningful when
   * local_link_up is true: the LL protocol cannot come up while the
   * underlying physical link is down. */
  bool local_ll_up;
  /** Source MAC used in IFCP packets transmitted on this port. This is the
   * same MAC address as ifoe_netport_state_t::ifoe_mac_addr — the IFCP layer
   * uses the IFoE source MAC configured via ifoe_netport_set_addr() as the
   * source address for IFCP discovery and link-level traffic. */
  uint8_t local_mac_addr[UALOE_MAC_ADDRESS_SIZE];
  /** Peer device identity received in IFCP Discovery.
   * Only valid when local_link_up is true. */
  uint64_t peer_device_id;
  /** Peer port id received in IFCP Discovery.
   * Only valid when local_link_up is true. */
  uint32_t peer_port_id;
  /** Peer reports port enabled in IFCP Discovery.
   * Only valid when local_link_up is true. */
  bool peer_enabled;
  /** Peer reports an error in IFCP Discovery.
   * Only valid when local_link_up is true. */
  bool peer_in_error;
  /** Peer encryption policy reported in IFCP Discovery.
   * Only valid when local_link_up is true. */
  ualoe_ifcp_peer_encrypt_policy_e peer_encrypt_policy;
  /** Peer port MAC address received in IFCP Discovery. This is the MAC
   * address of the switch port that is directly connected to this netport.
   * Only valid when local_link_up is true. */
  uint8_t peer_mac_addr[UALOE_MAC_ADDRESS_SIZE];
  /** Peer port maximum MTU received in IFCP Discovery.
   * Only valid when local_link_up is true. */
  uint32_t peer_mtu;
} ifoe_ifcp_netport_state_t;

/** Structure containing IFCP per-netport packet statistics. */
typedef struct ifoe_ifcp_netport_stats_s {
  /** Number of IFCP packets received on this port */
  uint64_t rx_count;
  /** Number of IFCP packets transmitted on this port */
  uint64_t tx_count;
  /** Number of IFCP packet transmit errors */
  uint64_t tx_errors;
  /** Number of received IFCP packets dropped */
  uint64_t rx_dropped;
} ifoe_ifcp_netport_stats_t;

/** Size in bytes of the scale-up fabric physical pod identity. */
#define UALOE_SCALEUP_FABRIC_POD_ID_SIZE 16
/** Maximum number of local accelerators in ualoe_scaleup_fabric_config_t.
 * Matches the MCDI2 protocol maximum (MAXNUM_MCDI2) the driver emits.
 */
#define UALOE_SCALEUP_FABRIC_MAX_LOCAL_ACCELERATORS 250

/** Structure containing GPU scale-up fabric pod parameters. */
typedef struct ualoe_scaleup_fabric_config_s {
  /** Identity of the scale-up fabric pod to which this device belongs */
  uint8_t physical_pod_id[UALOE_SCALEUP_FABRIC_POD_ID_SIZE];
  /** Maximum number of accelerators in the scale-up fabric pod */
  uint32_t physical_pod_size;
  /** Number of valid entries in local_accelerators */
  uint32_t num_local_accelerators;
  /** Accelerator IDs that are local to the host on which this device resides */
  uint32_t local_accelerators[UALOE_SCALEUP_FABRIC_MAX_LOCAL_ACCELERATORS];
} ualoe_scaleup_fabric_config_t;

/** Structure containing GPU scale-up fabric virtual pod parameters. */
typedef struct ualoe_scaleup_fabric_vpod_config_s {
  /** Identity of the virtual pod to which this device belongs */
  uint32_t virtual_pod_id;
  /** GPU Network physical addressing mode */
  uint32_t npa_address_mode;
} ualoe_scaleup_fabric_vpod_config_t;

/** Maximum number of stations in ualoe_scaleup_fabric_station_info_t.
 * Matches the MCDI2 protocol maximum (MAXNUM_MCDI2) the driver emits.
 */
#define UALOE_SCALEUP_FABRIC_MAX_STATIONS 1016

/** Structure containing GPU scale-up fabric station info. */
typedef struct ualoe_scaleup_fabric_station_info_s {
  /** Number of valid entries in station_bandwidth */
  uint32_t num_stations;
  /** Scale-up fabric bandwidth of each station in Gbit/s, indexed by station
   * logical index (0 .. num_stations-1). */
  uint8_t station_bandwidth[UALOE_SCALEUP_FABRIC_MAX_STATIONS];
} ualoe_scaleup_fabric_station_info_t;

/** Structure containing GPU identity parameters. */
typedef struct ualoe_gpu_identity_s {
  /** Physical ID of the GPU */
  uint32_t phys_id;
  /** Number of GPUs in the compute tray */
  uint32_t num_gpus;
  /** Compute tray type */
  ualoe_compute_tray_type_e tray_type;
  /** Per-tray logical ID of the GPU */
  uint32_t oam_id;
} ualoe_gpu_identity_t;

/** IFoE traffic classes of the network QoS */
typedef enum {
  /** IFoE requests on virtual channel 0 */
  UALOE_NET_QOS_VC0_REQ = 0,
  /** IFoE responses on virtual channel 0 */
  UALOE_NET_QOS_VC0_RSP = 1,
  /** Non-IFoE traffic */
  UALOE_NET_QOS_NON_IFOE = 2,
  /** IFoE requests on virtual channel 1 */
  UALOE_NET_QOS_VC1_REQ = 3,
  /** IFoE responses on virtual channel 1 */
  UALOE_NET_QOS_VC1_RSP = 4,
} ualoe_net_qos_class_e;

/** Maximum number of classes in ualoe_net_qos_t */
#define UALOE_NET_QOS_MAX_CLASSES 16

/** Network QoS settings of one IFoE traffic class */
typedef struct ualoe_net_qos_class_s {
  /** Class the settings are for. A newer driver or firmware can report a class
   * that this library has no name for. */
  ualoe_net_qos_class_e class_id;
  /** VLAN priority code point, 0-7 */
  uint8_t pcp;
  /** VLAN drop eligible indicator */
  bool dei;
  /** Send the class with a VLAN tag */
  bool vlan_tag;
  /** IPv4 differentiated services code point, 0-63 */
  uint8_t dscp;
  /** Priority flow control (PFC) priority, 0-7 */
  uint8_t pfc_prio;
  /** Use PFC for the class */
  bool pfc_enable;
} ualoe_net_qos_class_t;

/** IFoE network QoS configuration */
typedef struct ualoe_net_qos_s {
  /** Number of entries in classes, one for each class in use */
  unsigned num_classes;
  /** Settings of the classes in use, in the order the driver reports them */
  ualoe_net_qos_class_t classes[UALOE_NET_QOS_MAX_CLASSES];
} ualoe_net_qos_t;

/** Enum defining the type of used network address */
typedef enum ifoe_network_addr_type {
  IFOE_NETWORK_ADDR_TYPE_MAC,
  IFOE_NETWORK_ADDR_TYPE_IP,
  IFOE_NETWORK_ADDR_TYPE_MAC_IP,
} ifoe_network_addr_type_e;

/** Structure defining a mapping from accelerator ID to destination address */
typedef struct ifoe_accelerator_addr_map_s {
  /** Accelerator ID */
  unsigned accelerator_id;
  /** MAC address */
  uint8_t mac_addr[UALOE_MAC_ADDRESS_SIZE];
  /** IP address (in host byte order) */
  uint32_t ip_addr;
} ifoe_accelerator_addr_map_t;

/** Enum defining the different categories of telemetry */
typedef enum ualoe_telemetry_category {
  UALOE_TELEMETRY_CATEGORY_IFOE,
  UALOE_TELEMETRY_CATEGORY_SWITCH,
  UALOE_TELEMETRY_CATEGORY_CRYPTO,
  UALOE_TELEMETRY_CATEGORY_PFC,
  UALOE_TELEMETRY_CATEGORY_NETPORT,
  UALOE_TELEMETRY_CATEGORY_DERIVED_IFOE,
  UALOE_TELEMETRY_CATEGORY_DERIVED_NETPORT,
  UALOE_TELEMETRY_CATEGORY_IFOE_DEBUG,
  UALOE_TELEMETRY_CATEGORY_PHY,
  UALOE_TELEMETRY_CATEGORY_MAX
} ualoe_telemetry_category_e;

/** Define used to construct a bitmask for selected Telemetry categories */
#define UALOE_TELEMETRY_CATEGORY_MASK(cat) (1U << UALOE_TELEMETRY_CATEGORY_##cat)

/** Definition of an item of telemetry */
typedef struct ualoe_telemetry_item_s {
  /** Identifier of the telemetry item */
  uint64_t id;
  /** Value of the telemetry item */
  uint64_t value;
} ualoe_telemetry_item_t;

/** Collection of telemetry data items for an instance of a cateogory of telemetry */
typedef struct ualoe_telemetry_instance_s {
  /** Name for this instance */
  ualoe_label_t name;
  /** Logical index for this instance */
  unsigned logical_idx;
  /** Number of telemetry items in the set */
  unsigned item_count;
  /** Set of telemetry items */
  ualoe_telemetry_item_t* items;
} ualoe_telemetry_instance_t;

/** Definition of a Telemetry dataset. This contains the all telemetry for one
 * category.
 */
typedef struct ualoe_telemetry_dataset_s {
  /** Telemetry category */
  ualoe_telemetry_category_e category;
  /** Sequence number incremented each time that the telemetry data is written */
  uint64_t generation_count;
  /** Timestamp at which the telemetry was captured. This is the IFoE firmware
   * up-time, not a time of day */
  struct timespec timestamp;
  /** Number of instances of telemetry data for this category */
  unsigned instance_count;
  /** Array of instances of data */
  ualoe_telemetry_instance_t* instances;
} ualoe_telemetry_dataset_t;

/** Top level structure defining the telemetry data for IFoE. Telemetry data
 * is organised into datasets, one for each category of telemetry. This allows
 * a subset of the overall telemetry to be delivered to a client, according to
 * what the client requests and also what is permitted- the Tenant is only
 * allowed to receive the derived telemetry for IFoE Stations and Network
 * Ports. In the top level telemetry data structure, ualoe_telemetry_t, the
 * 'datasets' array is indexed by ualoe_telemetry_category_e. Where a category
 * is not available or has not been requested by the client, the array entry
 * will be Null.
 *
 * For each category, the data is organized into a dataset contains data for
 * each instance of the hardware. Instances are either per-IFoE station or
 * per-network ports, depending on the category of telemetry.
 * Each dataset includes:
 *   - A generation count which is incremented each time that the dataset is
 *     updated
 *   - A timestamp of when the dataset was last updated
 *   - The number of instances in the dataset
 *   - An array of pointers to the data for each instance
 * Each instance includes:
 *   - The textual label of the instance (this will match the equivalent sysfs name),
 *   - The logical index of the instance (either the IFoE Station or Network Port)
 *   - An array of telemetry items consisting of a unique ID and the current value
 *
 * The telemetry IDs are defined in YML which is then used to generate the header
 * file ifoe_telemetry.h provided in the same directory as this API.
 *
 * Almost all telemetry items are counters. The only exceptions are the items:
 *   IFOE_TELEM_ID_IFOE_LOGICAL_LINK_STATUS
 *   IFOE_TELEM_ID_NETPORT_LINK_STATUS
 * in the datasets for derived telemetry for IFoE Stations and Network Ports.
 * These two items are sets of flags defining the status. Refer to
 *   IFOE_TELEM_LINK_STATUS_*
 *   IFOE_TELEM_NETPORT_STATUS_*
 * for the definitions of the individual flags.
 */
typedef struct ualoe_telemetry_s {
  /** Dataset for each category of telemetry */
  ualoe_telemetry_dataset_t* datasets[UALOE_TELEMETRY_CATEGORY_MAX];
} ualoe_telemetry_t;

/** CPER severity levels */
typedef enum ualoe_cper_severity {
  /** Non-fatal uncorrected error */
  UALOE_CPER_SEV_NON_FATAL_UNCORRECTED = 0,
  /** Fatal error */
  UALOE_CPER_SEV_FATAL = 1,
  /** Non-fatal corrected error */
  UALOE_CPER_SEV_NON_FATAL_CORRECTED = 2,
  /** Number of valid severity levels */
  UALOE_CPER_SEV_NUM = 3,
} ualoe_cper_severity_e;

/** Construct a severity bitmask for ualoe_get_ifoe_cper_entries() */
#define UALOE_CPER_SEV_MASK(sev) (1U << (sev))

/** CPER (Common Platform Error Record) entry header for IFoE. Each CPER record
 * in the cper_data buffer returned by ualoe_get_ifoe_cper_entries() begins with
 * this header. The record_length field gives the total size of the record
 * including this header, which allows the buffer to be walked entry by entry.
 *
 * Alignment: Each record in cper_data is aligned to alignof(ualoe_cper_hdr_t).
 * The driver pads record_length to a multiple of this alignment so that
 * successive headers are always correctly aligned when the caller provides a
 * suitably aligned cper_data buffer (e.g. allocated via malloc).
 */
typedef struct ualoe_cper_hdr_s {
  /** UTC timestamp at which the error was recorded */
  struct timespec timestamp;
  /** Severity level of this CPER entry (one of ualoe_cper_severity_e) */
  ualoe_cper_severity_e severity;
  /** Total length of this CPER record in bytes, including this header */
  uint32_t record_length;
} ualoe_cper_hdr_t;

/** Type for an L2Ping handle. */
typedef unsigned ualoe_ping_handle_t;

/** Structure defining the specification for a L2 ping network connectivity
 * test. At least one traffic type must be included. */
typedef struct ualoe_ping_spec_s {
  /** When indicates that the network ping check should be carried out on the
   * specified accelerator */
  bool specify_accelerator;
  /** When indicates that the network ping check should be carried out on the
   * specified Network Port */
  bool specify_netport;
  /** Include IFoE Request traffic in the ping test */
  bool include_ifoe_req;
  /** Include IFoE Response traffic in the ping test */
  bool include_ifoe_resp;
  /** Include non-IFoE traffic in the ping test */
  bool include_non_ifoe;
  /** Accelerator ID to target if specify_accelerator is true */
  unsigned accelerator_id;
  /** Network Port to target if specify_netport is true */
  unsigned netport_idx;
  /** Number of pings to perform on each path, and for IFoE traffic on each VC
   * (1 to UALOE_L2PING_MAX_PINGS) */
  unsigned num_pings;
} ualoe_ping_spec_t;

/** Flags in ualoe_ping_netport_result_t.flags. An INVALID flag is set when the
 * matching failure count holds no result and must be ignored, for example
 * because that traffic was not included in the test, the network port is not
 * bonded or, for non-IFoE traffic, the VC is not 0. */
#define UALOE_PING_NETPORT_REQ_INVALID (1U << 0)
#define UALOE_PING_NETPORT_RESP_INVALID (1U << 1)
#define UALOE_PING_NETPORT_NON_IFOE_INVALID (1U << 2)

/** Bits 4:3 of ualoe_ping_netport_result_t.flags hold the VC the result
 * applies to; UALOE_PING_NETPORT_VC() extracts it. */
#define UALOE_PING_NETPORT_VC_SHIFT (3)
#define UALOE_PING_NETPORT_VC_MASK (0x3U << UALOE_PING_NETPORT_VC_SHIFT)
#define UALOE_PING_NETPORT_VC(flags) \
  (((unsigned)(flags) & UALOE_PING_NETPORT_VC_MASK) >> UALOE_PING_NETPORT_VC_SHIFT)

/** Structure holding the ping results for one VC of a specific accelerator
 * and netport. */
typedef struct ualoe_ping_netport_results_s {
  /** Count of ping failures on the IFoE Request PFC channel of the VC. A value
   * of 0 indicates all pings completed successfully, unless
   * UALOE_PING_NETPORT_REQ_INVALID is set: then the count holds no result and
   * must be ignored. */
  uint8_t req_failures;
  /** Count of ping failures on the IFoE Response PFC channel of the VC. A
   * value of 0 indicates all pings completed successfully, unless
   * UALOE_PING_NETPORT_RESP_INVALID is set: then the count holds no result and
   * must be ignored. */
  uint8_t resp_failures;
  /** Count of non-IFoE failures on the non-IFoE traffic PFC channel. Non-IFoE
   * traffic has no VC, so this is only valid for VC 0. A value of 0 indicates
   * all pings completed successfully, unless
   * UALOE_PING_NETPORT_NON_IFOE_INVALID is set: then the count holds no result
   * and must be ignored. */
  uint8_t non_ifoe_failures;
  /** Result flags and VC (see UALOE_PING_NETPORT_*). */
  uint8_t flags;
} ualoe_ping_netport_result_t;

/** Structure holding a set of ping results for a specific accelerator. This
 * includes the ping results for all network paths to the accelerator. */
typedef struct ualoe_ping_accel_result_s {
  /** Accelerator ID */
  unsigned id;
  /** Array of num_netports * num_vcs network port results, netport-major: the
   * result for network port j and VC v is at index j * num_vcs + v. Network
   * ports are in logical network port index order or, if a specific network
   * port was specified for the ping test, only that network port is present. */
  ualoe_ping_netport_result_t* netports;
} ualoe_ping_accel_result_t;

/** Context for a L2Ping test. */
typedef struct ualoe_ping_s {
  /** Opaque handle for the ping test */
  ualoe_ping_handle_t handle;
  /** Specification of the test */
  ualoe_ping_spec_t spec;
  /** Indicates that the test is complete */
  bool test_complete;
  /** Indication of progress. This field counts up to 'total' */
  unsigned progress;
  /** Indication of progress. The field 'progress' will count up to this value. */
  unsigned total;
  /** Number of accelerators included in the ping test. This provides the size
   * of the accels array, so it is 0 until ualoe_l2ping_update() reads the
   * results of the completed test. */
  unsigned num_accelerators;
  /** Number of netports included in the ping test. 0 until
   * ualoe_l2ping_update() finds the test complete. */
  unsigned num_netports;
  /** Number of results per netport, one per network virtual channel (VC), from
   * 1 to UALOE_L2PING_MAX_VCS. 0 until ualoe_l2ping_update() finds the test
   * complete. Each ualoe_ping_netport_result_t array holds
   * num_netports * num_vcs results. */
  unsigned num_vcs;
  /** Array of results for each accelerator included in the test. If a specific
   * accelerator was defined in the test spec, this will be an array of 1
   * entry. NULL until ualoe_l2ping_update() reads the results of the
   * completed test. */
  ualoe_ping_accel_result_t* accels;
} ualoe_ping_t;

/** Enumeration defining the different UALoE events */
typedef enum {
  /** Notification that a Network Port link state has changed */
  UALOE_EVENT_NETPORT_LINK_CHANGE,
  /** Notification that a IFoE Logical Link state has changed */
  UALOE_EVENT_IFOE_LINK_CHANGE,
  /** Notification that the configuration phase of UALoE has changed */
  UALOE_EVENT_CONFIG_PHASE_CHANGE,
  /** Notification that the current L2 ping test is complete */
  UALOE_EVENT_L2PING_COMPLETE,
  /** Notification that a new telemetry snapshot is ready. TELEMETRY_READY
   * events are only expected when telemetry is allocated. */
  UALOE_EVENT_TELEMETRY_READY,
  /** Notification that events for this device were lost and will not be
   * resent. State learned from earlier events may be stale; read it again.
   * Carries no event-specific data. */
  UALOE_EVENT_EVENTS_LOST,
} ualoe_event_id_e;

/** Structure defining an UALoE event. This is passed to the caller
 * when an event occurs.
 */
typedef struct ualoe_event_s {
  /** ID of the event that occurred */
  ualoe_event_id_e id;
  /** UTC time for the event */
  struct timespec timestamp;

  /** Union containing event-specific data */
  union {
    /** Data associated with the event UALOE_EVENT_NETPORT_LINK_CHANGE */
    struct {
      /* Label of Network Port that changed link state */
      ualoe_label_t name;
      /** Network Port logical index */
      unsigned logical_idx;
      /* Boolean indicating if link is up or down */
      bool link_down;
    } netport_link_change;

    /** Data associated with the event UALOE_EVENT_IFOE_LINK_CHANGE */
    struct {
      /** IFoE Station name */
      ualoe_label_t name;
      /** IFoE Station logical index */
      unsigned logical_idx;
      /** Boolean indicating that the IFoE Logical Link is down */
      bool link_down;
      /** Boolean indicating that that datapath interface between IFoE and data
       * fabric is isolated i.e. no data flow is disabled in both directions. */
      bool dx_isolated;
      /** Number of Network Port structures populated */
      unsigned netport_count;
      /** Array of Network Port information */
      struct {
        /** Logical index of the network port */
        unsigned logical_idx;
        /** When true, indicates that there is a fault on the network port. */
        bool fault;
        /** Same as ifoe_station_state_t netports[].streams_failover */
        unsigned streams_failover;
        /** Same as ifoe_station_state_t netports[].streams_paused */
        unsigned streams_paused;
      } netports[UALOE_MAX_NETPORTS_PER_IFOE_STATION];
    } ifoe_link_change;

    /** Data associated with the event UALOE_EVENT_CONFIG_PHASE_CHANGE */
    struct {
      /** New configuration phase */
      ualoe_config_phase_e phase;
    } config_phase_change;

    /** Data associated with the event UALOE_EVENT_L2PING_COMPLETE */
    struct {
      /** Handle associated with the ping test */
      ualoe_ping_handle_t handle;
    } l2ping_complete;

    /** Data associated with the event UALOE_EVENT_TELEMETRY_READY */
    struct {
      /** Telemetry generation count */
      uint64_t generation_count;
    } telemetry_ready;
  } u;
} ualoe_event_t;

/* ------------------- */
/* Function Prototypes */
/* ------------------- */

/**
 * @brief Open a connection to an UALoE driver. The UALoE device exposes
 * a driver instance for each PCI function (one PF and one VF),
 * identified by PCI address.
 *
 * @note This library is statically linked to the application. Multiple
 * clients can connect simultaneously as each has it's own copy of the
 * library code and data.
 *
 * @param pci_addr PCI Address of the UALoE device
 * @param handle Handle to be used for subsequent configuration calls
 * @return 0 on success. EPROTONOSUPPORT if the driver's UAPI major is
 * incompatible with this library; otherwise errno on failure.
 */
int ualoe_open(const char* pci_addr, ualoe_handle_t* handle);

/**
 * @brief Close a connection to an UALoE driver.
 *
 * @param handle Handle of the UAoE driver
 * @return 0 on success. errno on failure.
 */
int ualoe_close(ualoe_handle_t handle);

/**
 * @brief Get the UALoE firmware and telemetry versions
 * This command is permitted in all configuration phases.
 *
 * @param handle UALoE driver handle
 * @param lib_version Pointer to structure for the UALoE library version
 * @param fw_version Pointer to structure for FW version
 * @param telemetry_version Pointer to structure for Telemetry version
 * @return 0 on success. errno on failure.
 */
int ualoe_get_version(ualoe_handle_t handle, ualoe_version_t* lib_version,
                      ualoe_version_t* fw_version, ualoe_version_t* telemetry_version);

/**
 * @brief Get the UALoE library, firmware, telemetry and PHY firmware
 * versions.
 * This command is permitted in all configuration phases.
 *
 * @param handle UALoE driver handle
 * @param versions Pointer to structure for the versions
 * @return 0 on success. errno on failure.
 */
int ualoe_get_version_v2(ualoe_handle_t handle, ualoe_module_version_t* versions);

/**
 * @brief Reset the UALoE datapath and configuration. The behaviour of this
 * operation depends on whether the driver instance is associated with the PF
 * or the VF of IFoE.
 * For the PF, this operation will disable the IFoE datapath, reset all
 * stations and return the configuration phase back to the Provider phase. The
 * network ports will remain up and the VF will remain enabled but the crypto
 * keys will be disabled and erased. After a reset, the configuration will be
 * returned to the firmware defaults with the set of active and local
 * accelerators empty. For detail of the defaults for other configuration
 * items, refer to the definition of ifoe_config_t.
 * For the VF, this operation will disable communications with remote GPUs and
 * clear the set of enabled accelerators, clear the crypto keys, disable
 * encryption and return the configuration phase back to Tenant phase.
 * Telemetry collection is not affected by this configuration reset. Storage
 * returned by ualoe_telemetry_alloc() remains valid and may be passed to
 * ualoe_telemetry_get() or ualoe_telemetry_free() after the reset completes.
 * This is a blocking call and will only return when complete.
 *
 * @param handle UALoE driver handle
 * @return 0 on success. errno on failure.
 */
int ualoe_reset(ualoe_handle_t handle);

/**
 * @brief Get the capabilities of this UALoE device. This returns information
 * about the hardware configuration of the device including number of stations,
 * netports per station etc.
 * This command is permitted in all configuration phases.
 *
 * @param handle UALoE driver handle
 * @param capabilities Pointer to capabilities structure to be populated
 * @return 0 on success. errno on failure.
 */
int ualoe_get_capabilities(ualoe_handle_t handle, ualoe_capabilities_t* capabilities);

/**
 * @brief Set an UALoE instance's identity, specifically the ID for the local
 * accelerator.
 * This command is only permitted in the Provider configuration phase.
 *
 * @note This command is not required long-term as this information will be
 * retrieved through a different mechanism.
 *
 * @param handle IFoE driver handle
 * @param accelerator_id The GPU accelerator ID of the GPU connected to this
 * UALoE device
 * @return 0 on success. errno on failure.
 */
int ualoe_set_identity(ualoe_handle_t handle, unsigned accelerator_id);

/**
 * @brief Configure the Accelerator IDs for use in the VPod. The caller should
 * provide one bitmask of the active accelerators in the VPod and a second
 * bitmask that indicates which of these accelerators are local to the host
 * (this applies to any other GPUs that are part of the VPod and also attached
 * to this host processor). For each bit in the bitmask, the bit number
 * corresponds to the accelerator ID.
 * The set of local accelerators must be subset of the active accelerators,
 * noting that a configuration where all accelerators are local is valid.
 * This command is only permitted in the Provider configuration phase.
 *
 * @note Firmware that supports ualoe_set_scaleup_fabric_config() programs the
 * local accelerators from it; use ualoe_set_active_accelerators() to change
 * the active accelerators without overwriting them.
 *
 * @param handle UALoE driver handle
 * @param bitmask_size Size of the supplied bitmasks in bytes
 * @param active_accelerator_bitmask Bitmask of the active Accelerators in
 * the VPod
 * @param local_accelerator_bitmask Bitmask of the Accelerators local to the device
 * @return 0 on success. errno on failure.
 */
int ualoe_set_accelerator_config(ualoe_handle_t handle, unsigned bitmask_size,
                                 uint32_t active_accelerator_bitmask[],
                                 uint32_t local_accelerator_bitmask[]);

/**
 * @brief Configure the active Accelerator IDs for use in the VPod, leaving
 * the local accelerators unchanged. For each bit in the bitmask, the bit
 * number corresponds to the accelerator ID. The local and enabled
 * accelerators are not re-validated against the new active set.
 * This command is only permitted in the Provider configuration phase.
 *
 * @param handle UALoE driver handle
 * @param bitmask_size Size of the supplied bitmask in bytes
 * @param active_accelerator_bitmask Bitmask of the active Accelerators in
 * the VPod
 * @return 0 on success. EOPNOTSUPP if the driver does not support this command
 * or the library was built without netlink support. errno on failure.
 */
int ualoe_set_active_accelerators(ualoe_handle_t handle, unsigned bitmask_size,
                                  uint32_t active_accelerator_bitmask[]);

/**
 * @brief Set various IFoE configuration options. These are global settings
 * that apply to all IFoE Stations / Network Ports in the device.
 * This command is only permitted in the Provider configuration phase and
 * if attempted in any other phase, will fail with EBUSY.
 *
 * @param handle UALoE driver handle
 * @param virt_mode Configures IFoE is operating in virtualized or bare-metal mode
 * @param encap_type Specifies the network encapsulation that IFoE traffic will use
 * @param failover_mode Failover mode (see ifoe_failover_mode_e)
 * @param loopback_mode Network port loopback mode
 */
int ualoe_set_ifoe_config(ualoe_handle_t handle, ifoe_virt_mode_e virt_mode,
                          ifoe_encap_type_e encap_type, ifoe_failover_mode_e failover_mode,
                          ifoe_loopback_mode_e loopback_mode);

/**
 * @brief Set the IFoE configuration options, as ualoe_set_ifoe_config(), and
 * the number of IFoE v2 virtual channels.
 *
 * ualoe_set_ifoe_config() does not give the number of virtual channels. A
 * driver that supports it then uses two, so a later ualoe_set_ifoe_config()
 * changes a one-VC configuration back to two VCs.
 *
 * Compatibility depends on the backend:
 * - Netlink (the default build): ualoe_set_ifoe_config() also works with
 *   drivers that do not support the number of virtual channels, and this
 *   function fails with EINVAL on them.
 * - ioctl (UALOE_NETLINK=n): both functions send the structure that includes
 *   the number of virtual channels, so both need a driver that supports it.
 *
 * @param handle UALoE driver handle
 * @param virt_mode Configures IFoE is operating in virtualized or bare-metal mode
 * @param encap_type Specifies the network encapsulation that IFoE traffic will use
 * @param failover_mode Failover mode (see ifoe_failover_mode_e)
 * @param loopback_mode Network port loopback mode
 * @param num_vcs Number of virtual channels (1 or 2)
 * @return 0 on success. EINVAL if num_vcs is not 1 or 2, or (netlink) if the
 * driver does not support the number of virtual channels. errno on failure.
 */
int ualoe_set_ifoe_config_v2(ualoe_handle_t handle, ifoe_virt_mode_e virt_mode,
                             ifoe_encap_type_e encap_type, ifoe_failover_mode_e failover_mode,
                             ifoe_loopback_mode_e loopback_mode, unsigned num_vcs);

/**
 * @brief Set the IFoE configuration options given in a structure, as
 * ualoe_set_ifoe_config_v2(), and also the provider activation mode.
 *
 * virt_mode, encap_type, failover_mode and loopback_mode are required.
 * num_vcs and activation_mode are optional and sent only if given, so drivers
 * that do not support them fail with EINVAL only when they are given. The
 * ioctl build (UALOE_NETLINK=n) cannot carry the mode and fails with
 * EOPNOTSUPP when it is given.
 *
 * @param handle UALoE driver handle
 * @param cfg Configuration; cfg->present gives the items to set
 * @return 0 on success. EINVAL if cfg is NULL, a required item is missing, a
 * get-only item is given or a value is invalid, or (netlink) if the driver
 * does not support a given item. EOPNOTSUPP as described above. errno on
 * failure.
 */
int ualoe_set_ifoe_config_v3(ualoe_handle_t handle, const ualoe_ifoe_cfg_t* cfg);

/**
 * @brief Get the IFoE configuration. The returned structure includes flags
 * indicating which items have been configured by the client, and consequently
 * which items have not been configured and are the firmware defaults.
 * This command is permitted in all phases.
 *
 * @param handle UALoE driver handle
 * @param config Pointer to structure where configuration should be written
 * @param bitmask_size Size of the supplied bitmasks in bytes
 * @param active_accelerator_bitmask Bitmask of the active Accelerators in
 * the VPod
 * @param local_accelerator_bitmask Bitmask of the Accelerators local to the device
 * @param enabled_accelerator_bitmask Bitmask of the Accelerators enabled for
 * communication
 */
int ualoe_get_ifoe_config(ualoe_handle_t handle, ifoe_config_t* config, unsigned bitmask_size,
                          uint32_t active_accelerator_bitmask[],
                          uint32_t local_accelerator_bitmask[],
                          uint32_t enabled_accelerator_bitmask[]);

/**
 * @brief Get the number of IFoE v2 virtual channels. The configured_flags of
 * ualoe_get_ifoe_config() include IFOE_NUM_VCS_CONFIGURED if a client set it.
 * This command is permitted in all phases.
 *
 * @param handle UALoE driver handle
 * @param num_vcs Pointer to where the number of virtual channels is written
 * @return 0 on success. EOPNOTSUPP if the driver does not report the number of
 * virtual channels or the library was built without netlink support. errno on
 * failure.
 */
int ualoe_get_ifoe_num_vcs(ualoe_handle_t handle, unsigned* num_vcs);

/**
 * @brief Get the IFoE configuration, as ualoe_get_ifoe_config(), and also the
 * number of IFoE v2 virtual channels, the provider activation mode and the
 * network settings that every IFoE traffic class shares.
 * This command is permitted in all phases.
 *
 * @param handle UALoE driver handle
 * @param cfg Pointer to structure where configuration should be written.
 * cfg->present gives the items reported. UALOE_IFOE_CFG_HAS_NUM_VCS,
 * UALOE_IFOE_CFG_HAS_ACTIVATION_MODE, UALOE_IFOE_CFG_HAS_USE_DSCP,
 * UALOE_IFOE_CFG_HAS_TPID and UALOE_IFOE_CFG_HAS_VLAN_ID are clear if the
 * driver or the firmware does not support them.
 * @param bitmask_size Size of the supplied bitmasks in bytes
 * @param active_accelerator_bitmask Bitmask of the active Accelerators in
 * the VPod
 * @param local_accelerator_bitmask Bitmask of the Accelerators local to the device
 * @param enabled_accelerator_bitmask Bitmask of the Accelerators enabled for
 * communication
 * @return 0 on success. EOPNOTSUPP if the library was built without netlink
 * support. EPROTO if the driver reports an unknown mode. errno on failure.
 */
int ualoe_get_ifoe_config_v2(ualoe_handle_t handle, ualoe_ifoe_cfg_t* cfg, unsigned bitmask_size,
                             uint32_t active_accelerator_bitmask[],
                             uint32_t local_accelerator_bitmask[],
                             uint32_t enabled_accelerator_bitmask[]);

/**
 * @brief Transition to the next configuration phase. The caller must specify
 * the next phase to avoid accidentally transitioning to the wrong phase. If
 * the firmware does not accept the transition from the current phase, the
 * request will fail with ERANGE. See the UALoE configuration phases definition
 * above for the transitions it accepts.
 * This function can be used to return from the current to an earlier
 * configuration phase. Transitioning backwards resets the configuration to
 * what it was when the earlier phase was entered, so a transition back to the
 * Provider phase on the PF, or to the Tenant phase on the VF, is equivalent to
 * ualoe_reset().
 * Provider and Tenant can also transition to themselves, which resets the
 * configuration made in that phase. Showtime can transition to itself, which
 * resets the datapath and keeps the configuration.
 * A transition to or from the Provider phase requires
 * UALOE_PRIVILEGE_PROVIDER. Otherwise a transition from the Tenant phase, or
 * from the Showtime phase to the Tenant or Showtime phase, requires
 * UALOE_PRIVILEGE_TENANT (see ualoe_get_privilege_mask()).
 *
 * @param handle UALoE driver handle
 * @param next_phase Configuration phase to transition to
 * @return 0 on success. ERANGE if the firmware does not accept the transition.
 *         EPERM if the caller does not hold the required privilege. errno on
 *         other failure
 */
int ualoe_next_config_phase(ualoe_handle_t handle, ualoe_config_phase_e next_phase);

/**
 * @brief Get the current configuration phase
 * This command is permitted in all configuration phases.
 *
 * @param handle UALoE driver handle
 * @param phase Pointer to location to return current configuration phase
 * @return 0 on success. errno on failure
 */
int ualoe_get_current_config_phase(ualoe_handle_t handle, ualoe_config_phase_e* phase);

/**
 * @brief Configure the set of accelerator IDs that should be enabled for
 * communication with this accelerator. Specified as a bitmask. This
 * operation is carried out by the tenant and confirms that the tenant has
 * validated that the remote accelerators are trusted, has programmed
 * encryption keys, if necessary, and is ready to enable the reception
 * of traffic. The set of enabled accelerators must be a subset of
 * the configured active accelerators. Note that the local accelerator ID
 * is implicitly active whether or not specified in the set.
 * This command is only permitted in the Tenant configuration phase and
 * if attempted in any other phase, will fail with EBUSY.
 *
 * @param handle UALoE driver handle
 * @param bitmask_size Size of the supplied bitmask in bytes
 * @param enabled_accelerator_bitmask Bitmask of the enabled Accelerators
 * in the VPod
 * @return 0 on success. errno on failure
 */
int ualoe_enable_accelerators(ualoe_handle_t handle, unsigned bitmask_size,
                              uint32_t enabled_accelerator_bitmask[]);

/**
 * @brief Configure the encryption mode for the UALoE datapath. This operation
 * is carried out by the tenant in virtualization mode. In bare-metal mode
 * mode the provider will carry out this operation but may do so only after
 * completing the Provider configuration and transitioning to the tenant
 * configuration phase. Encrpytion can be disabled or enabled with one of
 * the encryption modes supported by the datapath.
 * This command is only permitted in the Tenant configuration phase and if
 * attempted in any other phase, will fail with EBUSY.
 *
 * @param handle UALoE driver handle
 * @param mode Encryption mode to be used
 * @return 0 on success. errno on failure
 */
int ualoe_config_crypto(ualoe_handle_t handle, ualoe_crypto_mode_e mode);

/**
 * @brief Set the encryption key for UALoE TX / egress datapath. This command
 * is permitted when encryption is enabled and when UALoE is in the Tenant
 * configuration or Showtime phase. If attempted in any other phase, the
 * command will fail with EBUSY. If attempted when encryption is disabled
 * the command will fail with ENODEV.
 *
 * @param handle UALoE driver handle
 * @param key_id Key ID to be used for TX encryption
 * @param key Crypto key to be programmed
 * @return 0 on success. errno on failure
 */
int ualoe_set_tx_crypto_key(ualoe_handle_t handle, ualoe_crypto_key_id_e key_id,
                            ualoe_crypto_key_t* key);

/**
 * @brief Disables the specified key for RX decryption. For the UALoE receive
 * datapath, two keys on the RX datapath to allow the key rotation. This
 * function disables one key ID such that the associated key can no longer
 * be used to decrypt packets.
 * This command is permitted when encryption is enabled and when UALoE is in
 * the Tenant configuration or Showtime phase. If attempted in any other
 * phase, the command will fail with EBUSY. If attempted when encryption is
 * disabled the command will fail with ENODEV.
 *
 * @param handle UALoE driver handle
 * @param key_id Key ID to be used for TX encryption
 * @return 0 on success. errno on failure
 */
int ualoe_disable_rx_crypto_key(ualoe_handle_t handle, ualoe_crypto_key_id_e key_id);

/**
 * @brief Set and enable an encryption key for UALoE RX / ingress datapath.
 * IFoE supports two keys on the RX datapath identified by a key ID. This
 * allows the keys to be rotated without interruption to traffic flow.
 * This command is permitted when encryption is enabled and when IFoE is
 * in the Tenant configuration or showtime phase. If attempted in any other
 * phase, the command will fail with EBUSY. If attempted when encryption is
 * disabled the command will fail with ENODEV.
 *
 * @param handle UALoE driver handle
 * @param key_id Key ID to be used for RX decryption
 * @param key Crypto key to be programmed
 * @return 0 on success. errno on failure
 */
int ualoe_set_rx_crypto_key(ualoe_handle_t handle, ualoe_crypto_key_id_e key_id,
                            ualoe_crypto_key_t* key);

/**
 * @brief Get a set of descriptors for the IFoE Stations in this device. Each
 * descriptor contain information about the station including a textual label
 * and physical and logical indices.
 * This command is permitted in the Provider, Tenant, Showtime and Diagnostics
 * phases.
 *
 * @param handle UALoE driver handle
 * @param desc_count Number of entries in descriptor array provided by the
 * caller. This should match the number of configured IFoE stations- refer to
 * ualoe_get_capabilities().
 * @param descs Array of descriptors. This memory should be allocated by the
 * caller and will be populated by this function.
 * @return 0 on success. errno on failure
 */
int ifoe_get_station_list(ualoe_handle_t handle, unsigned desc_count, ifoe_station_desc_t descs[]);

/**
 * @brief Function to control an IFoE station. This can be used to
 * administratively enable and disable the station as well as placing it
 * in a stopped/drain state.
 * This command is only permitted in the Provider configuration phase.
 *
 * @param handle UALoE driver handle
 * @param station_idx Logical index of IFoE station
 * @param state The state to set the IFoE station into
 * @return 0 on success. errno on failure
 */
int ifoe_station_ctrl(ualoe_handle_t handle, unsigned station_idx, ifoe_station_state_e state);

/**
 * @brief Function to get information about the state of an IFoE Station.
 * This command is permitted in the Provider, Tenant, Showtime and Diagnostics
 * phases.
 *
 * @param handle UALoE driver handle
 * @param station_idx Logical index of IFoE station
 * @param state Pointer to structure to store the station state
 * @return 0 on success. errno on failure
 */
int ifoe_station_get_state(ualoe_handle_t handle, unsigned station_idx,
                           ifoe_station_state_t* state);

/**
 * @brief Set the Path to Port mapping for the IFoE datapath. This can be done
 * globally, per IFoE Station and per Accelerator ID, depending on the selected
 * flags.
 * This operation is only permitted for clients with the Provider role and is
 * only permitted in the Showtime phase.
 *
 * @param handle UALoE driver handle
 * @param specify_station Boolean indicating if the mapping should be set for a
 * specific IFoE Station. Note that support to set the path to port map for all
 * stations is not supportable so this field must always be set to true.
 * @param specify_accelerator Boolean indicating if the mapping should be set
 * for a specific Accelerator.
 * @param reenable_streams Currently ignored by the firmware. Streams affected
 * by this mapping request are always re-enabled.
 * @param station_idx Logical index of IFoE station
 * @param accelerator_id Accelerator ID
 * @param path_count Number of entries in map array provided by the
 * caller. This must be equal to the number of network ports connected to the
 * specified IFoE station as reported by ifoe_station_get_state().
 * @param map Array of Network Port logical indices, indexed by the IFoE Path.
 * @return 0 on success. errno on failure
 */
int ifoe_set_path_to_port_map(ualoe_handle_t handle, bool specify_station, bool specify_accelerator,
                              bool reenable_streams, unsigned station_idx, unsigned accelerator_id,
                              unsigned path_count, unsigned map[]);

/**
 * @brief Get the Path to Port mapping for a specified IFoE Station and
 * Accelerator.
 * This operation is permitted for all clients, but only in the Showtime
 * phase.
 *
 * @param handle UALoE driver handle
 * @param station_idx Logical index of IFoE station
 * @param accelerator_id Accelerator ID
 * @param path_count Number of entries in map array provided by the
 * caller. This must be equal to the number of network ports connected to the
 * specified IFoE station as reported by ifoe_station_get_state().
 * @param map Array of Network Port logical indices, indexed by IFoE Path.
 * @return 0 on success. errno on failure
 */
int ifoe_get_path_to_port_map(ualoe_handle_t handle, unsigned station_idx, unsigned accelerator_id,
                              unsigned path_count, unsigned map[]);

/**
 * @brief Get the Network Port properties. Note that the port properties
 * are common to all IFoE network ports and are fixed for a given port
 * mode.
 * This command is permitted in all configuration phases.
 *
 * @param handle UALoE driver handle
 * @param properties Pointer to location to write port properties
 * @return 0 on success. errno on failure
 */
int ifoe_get_netport_properties(ualoe_handle_t handle, ualoe_netport_properties_t* properties);

/**
 * @brief Get a set of descriptors for the Network Ports associated with the
 * IFoE device. Each descriptor contain information about a network port i.e.
 * the IFoE station that it belongs to and its station-relative index.
 * This command is permitted in the Provider, Tenant, Showtime and Diagnostics
 * phases.
 *
 * @param handle UALoE driver handle
 * @param desc_count Number of entries in descriptor array provided by the
 * caller. This should match the number of configured network ports otherwise
 * the call will fail. For most platforms this is the number of stations
 * multiplied by the max ports per station (see ualoe_get_capabilities()).
 * However, this is not true for all platforms and therefore a version 2 of
 * the API is defined below which is more user friendly.
 * @param descs Array of descriptors. This memory should be allocated by the
 * caller and will be populated by this function.
 * @return 0 on success. errno on failure
 */
int ifoe_get_netport_list(ualoe_handle_t handle, unsigned desc_count, ifoe_netport_desc_t descs[]);

/**
 * @brief Get a set of descriptors for the Network Ports associated with the
 * IFoE device. Each descriptor contains information about a network port i.e.
 * the IFoE station that it belongs to and its station-relative index. This
 * is version 2 of the function which is modified to support a product variant
 * where the number of network ports is reduced for some IFoE stations.
 * This command is permitted in the Provider, Tenant, Showtime and Diagnostics
 * phases.
 *
 * @param handle UALoE driver handle
 * @param desc_count Pointer to variable specifying the number of entries in
 * the descriptor array descs[]. This should be large enough to hold the
 * maximum number of the Network Ports (refer to ualoe_get_capabilities())
 * otherwise the function will fail with ENOSPC. As a result of the call
 * desc_count will be updated with total number of configured network ports.
 * This also provides the number of descriptors populated.
 * @param descs Array of descriptors. This memory should be allocated by the
 * caller and will be populated by this function.
 * @return 0 on success. errno on failure
 */
int ifoe_get_netport_list_v2(ualoe_handle_t handle, unsigned* desc_count,
                             ifoe_netport_desc_t descs[]);

/**
 * @brief Function to control a Network Port. This can be used to disable a
 * Network Port and remove it as a part of the logical link of the associated
 * IFoE Station.
 * This command is permitted in the Provider, Tenant, Showtime and Diagnostics
 * phases. This operation is only permitted for clients with the Provider role.
 *
 * @param handle UALoE driver handle
 * @param netport_idx Logical index of the Network Port
 * @param state The state to set the Network Port into
 * @return 0 on success. errno on failure
 */
int ifoe_netport_ctrl(ualoe_handle_t handle, unsigned netport_idx, ifoe_netport_state_e state);

/**
 * @brief Function to configure a Network Port link to use Auto-Negotiation.
 * The caller should supply the set of ethernet technologies supported in
 * as well as the requested FEC mode, noting that a weaker FEC mode may be
 * negotiated depending on the link parter's capabilities. With AN enabled,
 * parallel detect can used in which case the local link will attempt to
 * determine the link configuration being used by the partner.
 * This command is permitted in the Provider, Tenant, Showtime and Diagnostics
 * phases. This operation is only permitted for clients with the Provider role.
 *
 * @param handle UALoE driver handle
 * @param netport_idx Logical index of the Network Port
 * @param parallel_detect_enable Enable Parallel Detect
 * @param advertised_eth_techs Bitmask of supported ethernet technologies
 * @param requested_fec_mode Requested FEC mode to use
 * @return 0 on success. errno on failure
 */
int ifoe_netport_config_link_auto(ualoe_handle_t handle, unsigned netport_idx,
                                  bool parallel_detect_enable, __uint128_t advertised_eth_techs,
                                  ualoe_fec_mode_e requested_fec_mode);

/**
 * @brief Function to configure a Network Port link with Auto-Negotiation
 * disabled and a fixed link configuration. The caller should specify the
 * ethernet technology, FEC mode and the loopback mode (can be none).
 * This command is permitted in the Provider, Tenant, Showtime and Diagnostics
 * phases. This operation is only permitted for clients with the Provider role.
 *
 * @param handle UALoE driver handle
 * @param netport_idx Logical index of the Network Port
 * @param eth_tech Ethernet technology to configure
 * @param fec_mode FEC mode to use
 * @param loopback_mode Loopback mode
 * @return 0 on success. errno on failure
 */
int ifoe_netport_config_link_manual(ualoe_handle_t handle, unsigned netport_idx,
                                    ualoe_eth_tech_e eth_tech, ualoe_fec_mode_e fec_mode,
                                    ualoe_netport_loopback_mode_e loopback_mode);

/**
 * @brief Function to configure the MAC and/or IP addresses to use
 * for IFoE traffic.
 * This command is only permitted in the Provider configuration phase.
 *
 * @param handle UALoE driver handle
 * @param netport_idx Logical index of the Network Port
 * @param addr_type The type of network address to use for IFoE traffic
 * @param mac_addr The MAC address to use for IFoE traffic
 * @param ip_addr The IP address to use for IFoE traffic (in host byte order)
 * @return 0 on success. errno on failure
 *
 * @note addr_type selects which addresses are used and must match the port's
 * configured encapsulation mode:
 * - IFOE_NETWORK_ADDR_TYPE_MAC uses mac_addr only, and requires
 *   IFOE_ENCAP_TYPE_ETHERNET;
 * - IFOE_NETWORK_ADDR_TYPE_IP uses ip_addr only, and requires
 *   IFOE_ENCAP_TYPE_TF1;
 * - IFOE_NETWORK_ADDR_TYPE_MAC_IP uses both mac_addr and ip_addr, and requires
 *   IFOE_ENCAP_TYPE_IP.
 *
 * The command fails with EINVAL when:
 * - addr_type is not compatible with the currently configured encapsulation
 *   mode;
 * - a required mac_addr is NULL or all zeros;
 * - a required ip_addr is 0.
 */
int ifoe_netport_set_addr(ualoe_handle_t handle, unsigned netport_idx,
                          ifoe_network_addr_type_e addr_type, uint8_t mac_addr[], uint32_t ip_addr);

/**
 * @brief Function to set the Accelerator to destination MAC address mapping
 * for a Network Port.
 * This command is only permitted in the Provider configuration phase.
 *
 * @note To be discussed, should this be provided as a more global mapping i.e.
 * a struct containing netport, accelerator ID, dest mac address?
 *
 * @param handle UALoE driver handle
 * @param netport_idx Logical index of the Network Port
 * @param map_addr_type The type of network address in map array
 * @param map_count Number of mapping entries provided
 * @param map Array of accelerator to address mappings
 *
 * @note All details about the use of the address type and its values from
 * ifoe_netport_set_addr apply to this function and the address values used
 * in ifoe_accelerator_addr_map_t.
 */
int ifoe_netport_set_accelerator_addr_map(ualoe_handle_t handle, unsigned netport_idx,
                                          ifoe_network_addr_type_e map_addr_type,
                                          unsigned map_count, ifoe_accelerator_addr_map_t map[]);

/**
 * @brief Function to get the Accelerator to destination address mapping for a
 * Network Port.
 * This command is permitted in the Provider, Tenant and Showtime configuration
 * phases.
 *
 * @param handle UALoE driver handle
 * @param netport_idx Logical index of the Network Port
 * @param map_count Number of mapping entries provided
 * @param map Array of accelerator to address mappings to be populated
 */
int ifoe_netport_get_accelerator_addr_map(ualoe_handle_t handle, unsigned netport_idx,
                                          unsigned map_count, ifoe_accelerator_addr_map_t map[]);

/**
 * @brief Function to get IFoE-specific state of a Network Port.
 * This command is permitted in the Provider, Tenant, Showtime and Diagnostics
 * phases.
 *
 * @param handle UALoE driver handle
 * @param netport_idx Logical index of the Network Port
 * @param state Pointer to structure to store the station state
 * @return 0 on success. errno on failure
 */
int ifoe_netport_get_state(ualoe_handle_t handle, unsigned netport_idx,
                           ifoe_netport_state_t* state);

/**
 * @brief Function to get the Link Level Retry state of a Network Port.
 * This command is permitted in the Provider, Tenant, Showtime and Diagnostics
 * phases.
 *
 * @param handle UALoE driver handle
 * @param netport_idx Logical index of the Network Port
 * @param state Pointer to structure to store the Link Level Retry state
 * @return 0 on success. EOPNOTSUPP if the driver or the firmware does not
 * support it, or the library was built without netlink support. errno on
 * failure.
 */
int ifoe_netport_get_llr(ualoe_handle_t handle, unsigned netport_idx, ualoe_llr_state_t* state);

/**
 * @brief Function to set the IFoE Stations that have Link Level Retry enabled.
 * Link Level Retry is enabled in both directions on every Network Port of each
 * station whose bit is set, and disabled on every other station. Station N is
 * bit N % 32 of word N / 32.
 * This command is permitted in the Provider phase.
 *
 * @param handle UALoE driver handle
 * @param stations Bitmap of logical station indices
 * @param stations_len Number of words in the bitmap, at most
 * UALOE_LLR_STATIONS_WORDS
 * @return 0 on success. EOPNOTSUPP if the driver or the firmware does not
 * support it, or the library was built without netlink support. errno on
 * failure.
 */
int ifoe_set_llr_stations(ualoe_handle_t handle, const uint32_t* stations, size_t stations_len);

/**
 * @brief Function to get the IFoE Stations that have Link Level Retry enabled.
 * This command is permitted in the Provider, Tenant, Showtime and Diagnostics
 * phases.
 *
 * @param handle UALoE driver handle
 * @param stations Array to store the bitmap, in the format of
 * ifoe_set_llr_stations()
 * @param stations_len Number of words in the array, at least
 * UALOE_LLR_STATIONS_WORDS
 * @return 0 on success. EMSGSIZE if the array is too short for the bitmap.
 * EOPNOTSUPP if the driver or the firmware does not support it, or the library
 * was built without netlink support. errno on failure.
 */
int ifoe_get_llr_stations(ualoe_handle_t handle, uint32_t* stations, size_t stations_len);

/**
 * @brief Function to get the IFCP per-netport state for the specified network
 * port, returning the local and peer IFCP state.
 * This command is permitted in the Provider, Tenant, Showtime and
 * Diagnostics phases, and is accessible to both the PF (Provider) and the
 * VF (Tenant).
 *
 * @param handle UALoE driver handle
 * @param netport_idx Logical index of the Network Port
 * @param state Pointer to structure to store the IFCP per-port state
 * @return 0 on success. errno on failure
 */
int ifoe_ifcp_netport_get_state(ualoe_handle_t handle, unsigned netport_idx,
                                ifoe_ifcp_netport_state_t* state);

/**
 * @brief Function to get the IFCP per-netport packet statistics for the
 * specified network port, returning the IFCP packet RX/TX counters and
 * error/drop counters.
 * This command is permitted in the Provider, Tenant, Showtime and
 * Diagnostics phases, and is accessible to both the PF (Provider) and the
 * VF (Tenant).
 *
 * @param handle UALoE driver handle
 * @param netport_idx Logical index of the Network Port
 * @param stats Pointer to structure to store the IFCP per-port statistics
 * @return 0 on success. errno on failure
 */
int ifoe_ifcp_netport_get_stats(ualoe_handle_t handle, unsigned netport_idx,
                                ifoe_ifcp_netport_stats_t* stats);

/**
 * @brief Get the GPU scale-up fabric parameters for this device.
 *
 * @param handle UALoE driver handle
 * @param config Pointer to structure to store the scale-up fabric config
 * @return 0 on success. errno on failure
 */
int ualoe_get_scaleup_fabric_config(ualoe_handle_t handle, ualoe_scaleup_fabric_config_t* config);

/**
 * @brief Get the GPU scale-up fabric virtual pod parameters for this device.
 *
 * @param handle UALoE driver handle
 * @param config Pointer to structure to store the scale-up fabric vpod config
 * @return 0 on success. errno on failure
 */
int ualoe_get_scaleup_fabric_vpod_config(ualoe_handle_t handle,
                                         ualoe_scaleup_fabric_vpod_config_t* config);

/**
 * @brief Get the GPU scale-up fabric station info for this device.
 *
 * @param handle UALoE driver handle
 * @param info Pointer to structure to store the scale-up fabric station info
 * @return 0 on success. errno on failure
 */
int ualoe_get_scaleup_fabric_station_info(ualoe_handle_t handle,
                                          ualoe_scaleup_fabric_station_info_t* info);

/**
 * @brief Set the GPU scale-up fabric parameters for this device.
 *
 * Programs the physical pod identity, the pod size and the list of
 * accelerators local to this host. Blocks until programming completes,
 * up to a 9 second timeout covering the whole call.
 *
 * @param handle UALoE driver handle
 * @param config Pointer to the scale-up fabric config to program
 * @return 0 on success, ETIMEDOUT if the budget expires - either while
 *         waiting to serialize against another scale-up SET, in which case
 *         no request was issued and a retry is safe, or after the request
 *         was accepted and firmware did not complete in time, in which case
 *         a retry may overlap the operation still in flight - the firmware
 *         errno if it rejects the request, or errno for a transport or
 *         setup failure
 */
int ualoe_set_scaleup_fabric_config(ualoe_handle_t handle,
                                    const ualoe_scaleup_fabric_config_t* config);

/**
 * @brief Set the GPU scale-up fabric virtual pod parameters for this device.
 *
 * Programs the virtual pod identity and the GPU network physical
 * addressing mode. Blocks until programming completes, up to a 9 second
 * timeout covering the whole call.
 *
 * @param handle UALoE driver handle
 * @param config Pointer to the scale-up fabric vpod config to program
 * @return 0 on success, ETIMEDOUT if the budget expires - either while
 *         waiting to serialize against another scale-up SET, in which case
 *         no request was issued and a retry is safe, or after the request
 *         was accepted and firmware did not complete in time, in which case
 *         a retry may overlap the operation still in flight - the firmware
 *         errno if it rejects the request, or errno for a transport or
 *         setup failure
 */
int ualoe_set_scaleup_fabric_vpod_config(ualoe_handle_t handle,
                                         const ualoe_scaleup_fabric_vpod_config_t* config);

/**
 * @brief Set the GPU scale-up fabric station info for this device.
 *
 * Programs the station count and the per-station scale-up bandwidth,
 * indexed by station logical index. Blocks until programming completes,
 * up to a 9 second timeout covering the whole call.
 *
 * @param handle UALoE driver handle
 * @param info Pointer to the scale-up fabric station info to program
 * @return 0 on success, ETIMEDOUT if the budget expires - either while
 *         waiting to serialize against another scale-up SET, in which case
 *         no request was issued and a retry is safe, or after the request
 *         was accepted and firmware did not complete in time, in which case
 *         a retry may overlap the operation still in flight - the firmware
 *         errno if it rejects the request, or errno for a transport or
 *         setup failure
 */
int ualoe_set_scaleup_fabric_station_info(ualoe_handle_t handle,
                                          const ualoe_scaleup_fabric_station_info_t* info);

/**
 * @brief Get the GPU identity for this device.
 *
 * Returns the physical ID, number of GPUs, tray type and OAM ID
 * of the GPU to which this device is attached.
 * This command is permitted in the Provider, Tenant, Showtime and
 * Diagnostics phases, and is accessible to both the PF (Provider) and the
 * VF (Tenant).
 *
 * @param handle UALoE driver handle
 * @param identity Pointer to structure to store the GPU identity
 * @return 0 on success. errno on failure
 */
int ualoe_get_gpu_identity(ualoe_handle_t handle, ualoe_gpu_identity_t* identity);

/**
 * @brief Get the privilege mask of this client.
 *
 * @param handle UALoE driver handle
 * @param mask Pointer to store the mask of ualoe_privilege_e values
 * @return 0 on success. errno on failure
 */
int ualoe_get_privilege_mask(ualoe_handle_t handle, uint32_t* mask);

/**
 * @brief Get the IFoE network QoS in use: the VLAN tag, PCP, DEI, IPv4 DSCP
 * and priority flow control settings of each traffic class. The firmware
 * takes them from the BIOS network settings (APCB tokens) or its defaults.
 * There is one entry for each class in use: for example, there are no VC1
 * entries when IFoE runs one virtual channel. ualoe_get_ifoe_config_v2() gives
 * the settings that every class shares.
 * This command is permitted in all phases.
 *
 * @param handle UALoE driver handle
 * @param qos Pointer to where the configuration is written
 * @return 0 on success. EOPNOTSUPP if the driver or the firmware does not
 * support it, or the library was built without netlink support. ERANGE if the
 * driver reports more than UALOE_NET_QOS_MAX_CLASSES classes. errno on
 * failure.
 */
int ualoe_get_net_qos(ualoe_handle_t handle, ualoe_net_qos_t* qos);

/**
 * @brief Allocate storage for Telemetry. This is called specify a set of
 * telemetry categories for which telemetry should be retrieved and the call
 * will allocate the required storage for the telemetry. The allocated
 * storage can then be reused each time that the caller wants to get an
 * updated snapshot of the data.
 * This functionality can be used by both the Provider and Tenant but the
 * tenant is restricted in the categories that it can receive to the
 * DERIVED_IFOE and DERIVED_NETPORT categories.
 * This command is permitted in Provider, Tenant, Showtime and Diagnostics
 * phases.
 *
 * @param handle UALoE driver handle
 * @param category_mask Bitmask of the Telemetry categories required,
 * constructed using UALOE_telemetry_CATEGORY_MASK(cat)
 * @param telemetry Returned telemetry structure
 * @return 0 on success. EPROTONOSUPPORT if the telemetry mmap layout is
 * incompatible with this library; otherwise errno on failure.
 *
 * @note Telemetry storage allocated by this function remains valid across
 * calls to ualoe_reset() and must still be released using
 * ualoe_telemetry_free().
 */
int ualoe_telemetry_alloc(ualoe_handle_t handle, unsigned category_mask,
                          ualoe_telemetry_t** telemetry);

/**
 * @brief Get a copy of the latest telemetry data snapshot
 * This command is permitted in Provider, Tenant, Showtime and Diagnostics
 * phases.
 *
 * @param handle UALoE driver handle
 * @param telemetry Storage for telemetry pre-allocated using
 * ualoe_telemetry_alloc()
 * @return 0 on success. EPROTONOSUPPORT if the telemetry mmap layout is
 * incompatible with this library; otherwise errno on failure.
 */
int ualoe_telemetry_get(ualoe_handle_t handle, ualoe_telemetry_t* telemetry);

/**
 * @brief Free the storage allocated for the telemetry data
 * This command is permitted in Provider, Tenant, Showtime and Diagnostics
 * phases.
 *
 * @param handle UALoE driver handle
 * @param telemetry Telemetry data to be freed
 * @return 0 on success. errno on failure
 */
int ualoe_telemetry_free(ualoe_handle_t handle, ualoe_telemetry_t* telemetry);

/**
 * @brief Query the telemetry categories available
 * This command is permitted in Provider, Tenant, Showtime and Diagnostics
 * phases.
 *
 * @param handle UALoE driver handle
 * @param category_mask Pointer to receive the supported category bitmask
 * @return 0 on success. errno on failure
 */
int ualoe_telemetry_get_category_mask(ualoe_handle_t handle, unsigned* category_mask);

/**
 * @brief Configure an L2 Ping test, allocate the context for the test and start
 * the test. The test will take some time and continue in the background. When
 * the test is complete, the notification UALOE_EVENT_L2PING_COMPLETE will be
 * sent. ualoe_l2ping_update() can be called during the ping test to get an
 * update on progress and to retrieve the full results at the end of the test.
 * ualoe_l2ping_fini() must be called at the end of the test to free the
 * allocated resources.
 * This command is only permitted in the Showtime phase.
 *
 * @param handle UALoE driver handle
 * @param spec Specification for the ping test
 * @param ping Pointer to the ping context which will be allocated for the test
 * @return 0 on success. errno on failure, in which case *ping is NULL.
 * EINVAL if no traffic type is included in spec. If the
 * test was configured but could not be started, it is finished before this
 * returns. If finishing it fails as well, which is logged, the driver keeps
 * the test and refuses to configure another one with EBUSY until it is
 * finished, or until an FLR, unbind or removal of the device ends it.
 */
int ualoe_l2ping_start(ualoe_handle_t handle, ualoe_ping_spec_t* spec, ualoe_ping_t** ping);

/**
 * @brief Update the ping context with the status and progress. If the ping
 * test is complete the context will be marked as such and the full results
 * populated. The first update that finds the test complete sets num_netports
 * and num_vcs and allocates the results, so that each accels[i].netports array
 * holds num_netports * num_vcs results. If the results hold no accelerator
 * or no netport, num_accelerators is 0 and accels is NULL.
 * This command is only permitted in the Showtime phase.
 *
 * @param handle UALoE driver handle
 * @param ping Pointer to the context for the ping currently in progress
 * @return 0 on success. errno on failure: ENOMEM if the results cannot be
 * allocated, or EPROTO if a later update reports dimensions other than those
 * the results were allocated with. If that happens, or reading the completed
 * results fails, the results are freed and num_accelerators is 0; if the
 * status query itself fails, the context is unchanged. In every case the
 * context must still be passed to ualoe_l2ping_fini().
 */
int ualoe_l2ping_update(ualoe_handle_t handle, ualoe_ping_t* ping);

/**
 * @brief Stop the current ping test if not already finished and free the
 * resources allocated for the test.
 * This command is only permitted in the Showtime phase.
 *
 * @param handle UALoE driver handle
 * @param ping Pointer to the ping context to be freed
 * @return 0 on success, after which the context is freed. errno on failure,
 * in which case the context is not freed. If the driver could not finish the
 * test, it keeps it and refuses to configure another one with EBUSY until
 * ualoe_l2ping_fini() succeeds or a function-level reset (FLR), unbind or
 * removal of the device ends the test. EINVAL is the exception: it means that
 * the driver has no test with the handle of the context any more, for example
 * after such an FLR, and the context is then freed too, as no call can use it
 * again. ENOENT means that handle is not an open UALoE handle.
 */
int ualoe_l2ping_fini(ualoe_handle_t handle, ualoe_ping_t* ping);

/**
 * @brief Prototype of callback function to notify the client that
 * an event has occurred
 *
 * @param user_context Context supplied by the user when the callback
 * was subscribed to
 * @param handle UALoE driver handle
 * @param event Strcture containing the event
 */
typedef void (*ualoe_event_callback_t)(void* user_context, ualoe_handle_t handle,
                                       ualoe_event_t event);

/**
 * @brief Register a callback to be notified of UALoE events
 * This command is permitted in all configuration phases.
 *
 * @param handle UALoE driver handle
 * @param callback Callback function
 * @param user_context Context that will be passed back in callbacks
 * @return 0 on success. errno on failure
 */
int ualoe_register_event_callback(ualoe_handle_t handle, ualoe_event_callback_t callback,
                                  void* user_context);

/** Functions for diagnostics operations */

/** Structure used to hold PRBS test results */
typedef struct ualoe_prbs_results {
  /** Indicates whether the PRBS results are valid */
  bool valid;
  /** Indicates that the requested RX EQ operation was successful */
  bool rxeq_success;
  /** Indicates whether CDR is locked */
  bool cdr_lock;
  /** Indicates that the specified PRBS pattern is detected. If false,
   * indicates that there has been no detection of the pattern. */
  bool pattern_lock;
  /** Indicates that the error count has overflowed since the previous
   * time that the results were retrieved. */
  bool overflow;
  /** Indicates that an RX EQ resync is still running on the lane. While this
   * is set, rxeq_success has not yet reached a verdict and must not be read
   * as a failure. */
  bool resync_in_progress;
  /** Interval since the last call to collect the results (or since PRBS
   * RX was enabled if this is the first call to retrieve results) */
  struct timespec interval;
  /** Number of bit errors detected */
  uint64_t error_count;
} ualoe_prbs_results_t;

/**
 * @brief Configure a network port PMA differential lane in preparation for
 * PRBS (pseudo-randon binary sequence) testing.
 * This operation can only be performed in Diagnostics mode.
 *
 * @param handle UALoE driver handle
 * @param netport_idx Logical index of the Network Port
 * @param lane_idx Netport relative index of the serdes lane to configure
 * @param enable Controls if PMA lane should be enabled or powered down
 * @param pma_rate Specifies the PMA rate
 * @param loopback_mode Specifies loopback mode
 * @param tx_polarity Specifies polarity of TX lane
 * @param rx_polarity Specifies polarity of RX lane
 * @return 0 on success. errno on failure
 */
int ualoe_diag_config_pma_lane(ualoe_handle_t handle, unsigned netport_idx, unsigned lane_idx,
                               bool enable, ualoe_pma_rate_e pma_rate,
                               ualoe_netport_loopback_mode_e loopback_mode,
                               ualoe_pma_polarity_e tx_polarity, ualoe_pma_polarity_e rx_polarity);

/**
 * @brief Configure PRBS TX on a network port serdes lane. This operation will
 * configure the PMA to start transmitting the selected PRBS sequence. Before
 * enabling PRBS, the lane should be configured using the function
 * ualoe_diag_config_pma_lane(). To stop PRBS, the function can be called
 * again with enable false, whereby the PMA will be reconfigured to the
 * normal state where it processes transitions from the PCS.
 * This operation can only be performed in Diagnostics mode.
 *
 * @param handle UALoE driver handle
 * @param netport_idx Logical index of the Network Port
 * @param lane_idx Netport relative index of the serdes lane to configure
 * @param enable Boolean indicating whether to enable/disable PRBS
 * @param pattern PRBS pattern to emit
 * @param user_pattern User supplied pattern if pattern is set to user defined
 * @param inject_errors When true, request TX error injection
 * @return 0 on success. errno on failure
 */
int ualoe_diag_config_prbs_tx(ualoe_handle_t handle, unsigned netport_idx, unsigned lane_idx,
                              bool enable, ualoe_prbs_pattern_e pattern, __uint128_t user_pattern,
                              bool inject_errors);

/**
 * @brief Start PRBS RX on a network port serdes lane. This operation will
 * configure the PMA to listen for the specified PRBS sequence. Before enabling
 * PRBS, the lane should be configured using the function
 * ualoe_diag_config_pma_lane(). When enabling PRBS RX, a preliminary RX
 * equalization using the resync flag. After enabling PRBS, IFoE will continue
 * to collect results until PRBS is disabled by a subsequent call with enable
 * set to false. While running, results can be fetched using the function
 * ualoe_diag_get_prbs_results().
 * This operation can only be performed in Diagnostics mode.
 *
 * @param handle UALoE driver handle
 * @param netport_idx Logical index of the Network Port
 * @param lane_idx Netport relative index of the serdes lane to configure
 * @param enable Boolean indicating whether to enable/disable PRBS
 * @param resync If true, perform an RX equalization operation on the lane
 * before starting PRBS RX.
 * @param pattern PRBS pattern to emit
 * @param user_pattern User supplied pattern if pattern is set to user defined
 * @return 0 on success. errno on failure
 */
int ualoe_diag_config_prbs_rx(ualoe_handle_t handle, unsigned netport_idx, unsigned lane_idx,
                              bool enable, bool resync, ualoe_prbs_pattern_e pattern,
                              __uint128_t user_pattern);

/**
 * @brief When PRBS RX is enabled, this operation gets a snapshot of the
 * results. Note that taking a snapshot of the results will clear the
 * counters in the firmware to minimize the possibility of overflow.
 * Therefore, if cumulative results are required this is the responsibility
 * of the client.
 * This operation can only be performed in Diagnostics mode.
 *
 * @param handle UALoE driver handle
 * @param netport_idx Logical index of the Network Port
 * @param lane_idx Netport relative index of the serdes lane to configure
 * @param results Pointer to structure where results will be written.
 * @return 0 on success. errno on failure
 */
int ualoe_diag_get_prbs_results(ualoe_handle_t handle, unsigned netport_idx, unsigned lane_idx,
                                ualoe_prbs_results_t* results);

/** Structure used to hold the status of a network port PMA resync */
typedef struct ualoe_pma_resync_status {
  /** Indicates that a resync is still running on the lane. While true, the
   * signal_detect and cdr_lock values are not yet meaningful. The
   * signal_detect_present and cdr_lock_present flags stay valid throughout,
   * so a caller may read them while polling. */
  bool in_progress;
  /** Indicates that firmware reports the signal detect state on this
   * platform. When false, signal_detect carries no information. */
  bool signal_detect_present;
  /** Indicates that a receive signal is detected on the lane. Only meaningful
   * once in_progress is clear and signal_detect_present is set. */
  bool signal_detect;
  /** Indicates that firmware reports the CDR lock state on this platform.
   * When false, cdr_lock carries no information. */
  bool cdr_lock_present;
  /** Indicates whether CDR is locked. Only meaningful once in_progress is
   * clear and cdr_lock_present is set. */
  bool cdr_lock;
} ualoe_pma_resync_status_t;

/**
 * @brief Resync (re-adapt) the RX equalization of a network port serdes lane.
 * Firmware takes several seconds to complete a resync, so the operation is
 * asynchronous and this function never blocks for its duration. Call once with
 * start true to begin a resync, then call repeatedly with start false to poll
 * until in_progress is false, at which point the status reports the result.
 * Calling again with start true while a resync is running is treated as a new
 * request and fails with EAGAIN; it is not a poll.
 * This operation can only be performed in Diagnostics mode.
 *
 * @param handle UALoE driver handle
 * @param netport_idx Logical index of the Network Port
 * @param lane_idx Netport relative index of the serdes lane to resync
 * @param start If true, request a new resync. If false, poll for the result of
 * an outstanding resync.
 * @param status Pointer to structure where the status will be written.
 * @return 0 on success. EAGAIN if the PHY is busy or a resync is already
 * running. ENOTSUP if the platform cannot resync the PMA. EINVAL if status is
 * NULL. EOPNOTSUPP if the library was built without netlink support; note that
 * ENOTSUP and EOPNOTSUPP share a value on Linux, so the two cases are told
 * apart by build configuration rather than by return code. errno on failure
 */
int ualoe_diag_pma_resync(ualoe_handle_t handle, unsigned netport_idx, unsigned lane_idx,
                          bool start, ualoe_pma_resync_status_t* status);

/**
 * @brief Retrieve CPER entries cached in the IFoE driver.
 *
 * The user passes pre-allocated buffers to hold the raw CPER data and an array
 * of pointers to hold parsed CPER headers. The library fills cper_data with
 * raw records matching severity_mask and fills cper_hdrs with pointers into
 * cper_data, one per record. A cursor is returned for paginated retrieval.
 *
 * If all available entries fit in the supplied buffers the function returns 0
 * and cursor is set to 0. If more entries remain (buf_size or entry_count was
 * the limiting factor), the function returns ENOBUFS and cursor is set to a
 * non-zero value; the caller should call the function again with that cursor
 * to retrieve subsequent entries. If the buffers are too small to hold even a
 * single entry, the function returns ENOSPC.
 *
 * A call using a non-zero cursor may return entry_count == 0 if the driver
 * cache contains no further entries matching severity_mask; in that case 0 is
 * returned so the caller knows iteration is complete.
 *
 * @param handle UALoE driver handle
 * @param severity_mask Bitmask of CPER severity levels to retrieve
 * @param cper_data Caller-allocated buffer to receive raw CPER records. Must be
 *                  aligned to at least alignof(ualoe_cper_hdr_t) (satisfied by
 *                  malloc). Records are padded so that each header is naturally
 *                  aligned within the buffer
 * @param buf_size On input, size of cper_data in bytes; on return, number of
 *                 bytes written to cper_data
 * @param cper_hdrs Array of pointers to ualoe_cper_hdr_t. The caller must
 *                  allocate the array of pointers. The library fills the array
 *                  with pointers to the parsed headers within cper_data. Each
 *                  pointer is guaranteed to be correctly aligned
 * @param entry_count On input, length of the cper_hdrs array; on return, number
 *                    of entries written
 * @param cursor On input, cursor from the previous call (0 for the first call);
 *               on return, cursor for the next call (0 means no more data)
 * @return 0 on success. ENOBUFS if more entries are available (call again with
 *         the returned cursor). ENOSPC if the buffers are too small for one
 *         entry. EOPNOTSUPP if not supported. errno on other failure
 */
int ualoe_get_ifoe_cper_entries(ualoe_handle_t handle, uint32_t severity_mask, char* cper_data,
                                uint64_t* buf_size, ualoe_cper_hdr_t** cper_hdrs,
                                uint64_t* entry_count, uint64_t* cursor);

#endif  // UALOE_LIB_H
