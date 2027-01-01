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

#include "ualoe_cdev.h"

#include <cbl_cfg/uapi.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/queue.h>
#include <sys/stat.h>
#include <unistd.h>

#include "telemetry_dataset.h"
#include "ualoe_cb.h"
#include "ualoe_lib.h"
#include "ualoe_log.h"
#include "ualoe_telem.h"

struct ualoe_cdev_handle {
  int fd;
  int dev_id;
  bool telem_allocated;
  bool require_versioned_snapshot;
  unsigned category_mask;
  size_t snap_size;
  LIST_ENTRY(ualoe_cdev_handle) lentry;
};

LIST_HEAD(cdev_handles, ualoe_cdev_handle);
static struct cdev_handles open_cdev_handles = LIST_HEAD_INITIALIZER(cdev_handles);
static pthread_mutex_t cdev_handle_lock = PTHREAD_MUTEX_INITIALIZER;

static int ualoe_cdev_connect(int fd, const char* pci_addr, int* dev_id) {
  struct cfg_connect_cmd cmd = {0};
  int rc;

  strncpy(cmd.pci_addr, pci_addr, sizeof(cmd.pci_addr) - 1);
  cmd.pci_addr[sizeof(cmd.pci_addr) - 1] = '\0';
  rc = ioctl(fd, CFG_CONNECT, &cmd);
  if (rc == -1) return errno;
  *dev_id = cmd.dev_id;
  return 0;
}

static int ualoe_cdev_find_handle(ualoe_handle_t handle, struct ualoe_cdev_handle** cdev_handle) {
  struct ualoe_cdev_handle* iter;

  *cdev_handle = NULL;
  pthread_mutex_lock(&cdev_handle_lock);
  LIST_FOREACH(iter, &open_cdev_handles, lentry) {
    if (iter->fd == handle) {
      *cdev_handle = iter;
      break;
    }
  }
  pthread_mutex_unlock(&cdev_handle_lock);

  return *cdev_handle ? 0 : ENOENT;
}

/* Validate that cfg_l2ping_netport_result and ualoe_ping_netport_result_t
 * have the same memory layout so we can cast between them */
_Static_assert(sizeof(struct cfg_l2ping_netport_result) == sizeof(ualoe_ping_netport_result_t),
               "cfg_l2ping_netport_result and ualoe_ping_netport_result_t "
               "must have the same size");
_Static_assert(offsetof(struct cfg_l2ping_netport_result, req_failures) ==
                   offsetof(ualoe_ping_netport_result_t, req_failures),
               "req_failures field offset mismatch");
_Static_assert(offsetof(struct cfg_l2ping_netport_result, resp_failures) ==
                   offsetof(ualoe_ping_netport_result_t, resp_failures),
               "resp_failures field offset mismatch");
_Static_assert(offsetof(struct cfg_l2ping_netport_result, non_ifoe_failures) ==
                   offsetof(ualoe_ping_netport_result_t, non_ifoe_failures),
               "non_ifoe_failures field offset mismatch");
_Static_assert(offsetof(struct cfg_l2ping_netport_result, flags) ==
                   offsetof(ualoe_ping_netport_result_t, flags),
               "flags field offset mismatch");
_Static_assert(CFG_L2PING_NETPORT_REQ_INVALID == UALOE_PING_NETPORT_REQ_INVALID,
               "REQ_INVALID flag value mismatch between kernel UAPI and "
               "library headers");
_Static_assert(CFG_L2PING_NETPORT_RESP_INVALID == UALOE_PING_NETPORT_RESP_INVALID,
               "RESP_INVALID flag value mismatch between kernel UAPI and "
               "library headers");
_Static_assert(CFG_L2PING_NETPORT_NON_IFOE_INVALID == UALOE_PING_NETPORT_NON_IFOE_INVALID,
               "NON_IFOE_INVALID flag value mismatch between kernel UAPI and "
               "library headers");
_Static_assert(CFG_L2PING_NETPORT_VC_SHIFT == UALOE_PING_NETPORT_VC_SHIFT,
               "VC shift mismatch between kernel UAPI and library headers");
_Static_assert(CFG_L2PING_NETPORT_VC_MASK == UALOE_PING_NETPORT_VC_MASK,
               "VC mask mismatch between kernel UAPI and library headers");

/* Validate that cfg_l2ping_accel_result and ualoe_ping_accel_result_t
 * have the same memory layout so we can cast between them */
_Static_assert(sizeof(struct cfg_l2ping_accel_result) == sizeof(ualoe_ping_accel_result_t),
               "cfg_l2ping_accel_result and ualoe_ping_accel_result_t "
               "must have the same size");
_Static_assert(offsetof(struct cfg_l2ping_accel_result, id) ==
                   offsetof(ualoe_ping_accel_result_t, id),
               "id field offset mismatch");
_Static_assert(offsetof(struct cfg_l2ping_accel_result, netports) ==
                   offsetof(ualoe_ping_accel_result_t, netports),
               "netports field offset mismatch");

_Static_assert(UALOE_L2PING_MAX_PINGS == CFG_L2PING_MAX_PINGS,
               "L2 ping count limit mismatch between kernel UAPI and library "
               "headers");
_Static_assert(UALOE_L2PING_MAX_VCS == CFG_L2PING_MAX_VCS,
               "L2 ping VC limit mismatch between kernel UAPI and library "
               "headers");

/* The L2 ping ioctl numbers encode these sizes, so a uapi.h that does not
 * match the driver's fails here rather than with EINVAL at run time */
_Static_assert(sizeof(struct cfg_l2ping_config) == 36,
               "cfg_l2ping_config size mismatch with the driver");
#ifdef __LP64__
_Static_assert(sizeof(struct cfg_l2ping_update) == 48,
               "cfg_l2ping_update size mismatch with the driver");
#endif

/**
 * ualoe_cdev_find_any - Find any cbl-cfg misc device path
 *
 * Scans /sys/class/misc/ for the first entry matching "cbl-cfg-*" and
 * returns its /dev path. This device is used temporarily to issue a
 * CFG_CONNECT ioctl and discover the dev_id for a given PCI address.
 *
 * On success, *cdev_name points into a thread-local static buffer that is
 * valid until the next call to this function on the same thread.
 *
 * Returns ENODEV if sysfs is unavailable or no matching device is found.
 */
static int ualoe_cdev_find_any(char** cdev_name) {
  static __thread char devpath[PATH_MAX];
  struct dirent* ent;
  DIR* dir;

  dir = opendir("/sys/class/misc");
  if (!dir) return ENODEV;

  while ((ent = readdir(dir)) != NULL) {
    if (strncmp(ent->d_name, "cbl-cfg-", 8) != 0) continue;

    snprintf(devpath, sizeof(devpath), "/dev/%s", ent->d_name);
    closedir(dir);
    *cdev_name = devpath;
    return 0;
  }
  closedir(dir);
  return ENODEV;
}

int ualoe_cdev_open(const char* pci_addr, ualoe_handle_t* handle) {
  struct ualoe_cdev_handle* cdev_handle;
  int ctrl_fd, dev_id = 0, rc;
  char devpath[PATH_MAX];
  char* ctrl_cdev;

  cdev_handle = calloc(1, sizeof(*cdev_handle));
  if (!cdev_handle) return ENOMEM;

  /* Open any cbl-cfg cdev to issue CFG_CONNECT and discover dev_id */
  rc = ualoe_cdev_find_any(&ctrl_cdev);
  if (rc) {
    free(cdev_handle);
    return ENODEV;
  }

  ctrl_fd = open(ctrl_cdev, O_RDWR);
  if (ctrl_fd == -1) {
    free(cdev_handle);
    return errno;
  }

  rc = ualoe_cdev_connect(ctrl_fd, pci_addr, &dev_id);
  close(ctrl_fd);
  if (rc) {
    free(cdev_handle);
    return rc;
  }

  snprintf(devpath, sizeof(devpath), "/dev/cbl-cfg-ifoe.cfg.%d", dev_id);

  rc = open(devpath, O_RDWR);
  if (rc == -1) {
    free(cdev_handle);
    return errno;
  }
  cdev_handle->fd = rc;

  rc = ualoe_cdev_connect(cdev_handle->fd, pci_addr, &cdev_handle->dev_id);
  if (rc) {
    close(cdev_handle->fd);
    free(cdev_handle);
    return rc;
  }

  pthread_mutex_lock(&cdev_handle_lock);
  LIST_INSERT_HEAD(&open_cdev_handles, cdev_handle, lentry);
  pthread_mutex_unlock(&cdev_handle_lock);

  *handle = cdev_handle->fd;
  return 0;
}

int ualoe_cdev_open_by_id(int dev_id, ualoe_handle_t* handle) {
  struct ualoe_cdev_handle* cdev_handle;
  char devpath[PATH_MAX];
  struct stat st;
  int fd;
  int len;
  int rc;

  if (dev_id < 0 || !handle) return EINVAL;
  len = snprintf(devpath, sizeof(devpath), "/dev/cbl-cfg-ifoe.cfg.%d", dev_id);
  if (len < 0 || (size_t)len >= sizeof(devpath)) return ENAMETOOLONG;

  fd = open(devpath, O_RDWR | O_CLOEXEC);
  if (fd < 0) return errno;
  if (fstat(fd, &st)) {
    rc = errno;
    close(fd);
    return rc;
  }
  if (!S_ISCHR(st.st_mode)) {
    ualoe_log_error("Telemetry device %s is not a character device\n", devpath);
    close(fd);
    return ENODEV;
  }

  cdev_handle = calloc(1, sizeof(*cdev_handle));
  if (!cdev_handle) {
    close(fd);
    return ENOMEM;
  }
  cdev_handle->fd = fd;
  cdev_handle->dev_id = dev_id;
  cdev_handle->require_versioned_snapshot = true;
  pthread_mutex_lock(&cdev_handle_lock);
  LIST_INSERT_HEAD(&open_cdev_handles, cdev_handle, lentry);
  pthread_mutex_unlock(&cdev_handle_lock);
  *handle = fd;
  return 0;
}

int ualoe_cdev_close(ualoe_handle_t handle) {
  struct ualoe_cdev_handle* cdev_handle;
  int rc;

  rc = ualoe_cdev_find_handle(handle, &cdev_handle);
  if (!rc) {
    pthread_mutex_lock(&cdev_handle_lock);
    LIST_REMOVE(cdev_handle, lentry);
    pthread_mutex_unlock(&cdev_handle_lock);
    free(cdev_handle);
  }

  ualoe_cb_fini(handle);

  if (close(handle)) return errno;

  return 0;
}

int ualoe_cdev_reset(ualoe_handle_t handle) {
  int rc;

  rc = ioctl(handle, CFG_RESET);
  if (rc == -1) return errno;

  return 0;
}

int ualoe_cdev_get_version(ualoe_handle_t handle, ualoe_version_t* lib_version,
                           ualoe_version_t* fw_version, ualoe_version_t* telemetry_version) {
  struct cfg_version_cmd cmd = {0};
  int rc;

  rc = ioctl(handle, CFG_GET_VERSION, &cmd);
  if (rc == -1) return errno;

  /* struct cfg_version_cmd is the frozen ioctl ABI; newer fields (tweak,
   * build_name, fw_protocol_version) are only available via netlink.
   */
  if (lib_version != NULL) {
    memset(lib_version, 0, sizeof(*lib_version));
    lib_version->major = UALOE_LIB_VERSION_MAJOR;
    lib_version->minor = UALOE_LIB_VERSION_MINOR;
    lib_version->patch = UALOE_LIB_VERSION_PATCH;
  }
  if (fw_version != NULL) {
    memset(fw_version, 0, sizeof(*fw_version));
    fw_version->major = cmd.fw_version.major;
    fw_version->minor = cmd.fw_version.minor;
    fw_version->patch = cmd.fw_version.patch;
    memcpy(fw_version->revision, cmd.fw_revision.id,
           sizeof(fw_version->revision) < sizeof(cmd.fw_revision.id) ? sizeof(fw_version->revision)
                                                                     : sizeof(cmd.fw_revision.id));
  }
  if (telemetry_version != NULL) {
    memset(telemetry_version, 0, sizeof(*telemetry_version));
    telemetry_version->major = cmd.telemetry_version.major;
    telemetry_version->minor = cmd.telemetry_version.minor;
    telemetry_version->patch = cmd.telemetry_version.patch;
  }

  return 0;
}

int ualoe_cdev_get_capabilities(ualoe_handle_t handle, ualoe_capabilities_t* capabilities) {
  struct cfg_capabilities cfg_capabilities;
  int rc;

  rc = ioctl(handle, CFG_GET_CAPABILITIES, &cfg_capabilities);
  if (rc == -1) return errno;

  capabilities->num_configured_stations = cfg_capabilities.num_configured_stations;
  capabilities->max_accelerators = cfg_capabilities.max_accelerators;
  capabilities->num_netports_per_station = cfg_capabilities.num_netports_per_station;
  capabilities->num_paths_per_station = cfg_capabilities.num_paths_per_station;
  /* cfg_capabilities does not contain serdes_lanes_per_station */
  capabilities->num_serdes_lanes_per_station = 0;
  /* cfg_capabilities does not contain telemetry_categories */
  capabilities->telemetry_categories = 0;
  return 0;
}

int ualoe_cdev_set_identity(ualoe_handle_t handle, unsigned accelerator_id) {
  int rc;

  rc = ioctl(handle, CFG_SET_IDENTITY, &accelerator_id);
  if (rc == -1) return errno;

  return 0;
}

int ualoe_cdev_set_accelerator_config(ualoe_handle_t handle, unsigned bitmask_size,
                                      uint32_t active_accelerator_bitmask[],
                                      uint32_t local_accelerator_bitmask[]) {
  struct cfg_accelerator_config accel_config;
  int rc;

  accel_config.bitmask_size = bitmask_size;

  accel_config.active_accelerator_bitmask = malloc(bitmask_size);
  if (!accel_config.active_accelerator_bitmask) return errno;

  accel_config.local_accelerator_bitmask = malloc(bitmask_size);
  if (!accel_config.local_accelerator_bitmask) {
    rc = errno;
    goto free_active_accel;
  }

  memcpy(accel_config.active_accelerator_bitmask, active_accelerator_bitmask, bitmask_size);
  memcpy(accel_config.local_accelerator_bitmask, local_accelerator_bitmask, bitmask_size);

  rc = ioctl(handle, CFG_SET_ACCELERATOR_CONFIG, &accel_config);
  if (rc == -1)
    rc = errno;
  else
    rc = 0;

  free(accel_config.local_accelerator_bitmask);
free_active_accel:
  free(accel_config.active_accelerator_bitmask);
  return rc;
}

int ualoe_cdev_set_ifoe_config(ualoe_handle_t handle, ifoe_virt_mode_e virt_mode,
                               ifoe_encap_type_e encap_type, ifoe_failover_mode_e failover_mode,
                               ifoe_loopback_mode_e loopback_mode, unsigned num_vcs) {
  struct cfg_ifoe_config config;
  int rc;

  config.v_mode = virt_mode;
  config.e_type = encap_type;
  config.f_mode = failover_mode;
  config.loopback_mode = loopback_mode;
  /* The ioctl always carries the field: unspecified means two VCs */
  config.num_vcs = num_vcs ? num_vcs : 2;

  rc = ioctl(handle, CFG_SET_IFOE_CONFIG, &config);
  if (rc == -1) return errno;

  return 0;
}

int ualoe_cdev_next_config_phase(ualoe_handle_t handle, ualoe_config_phase_e next_phase) {
  enum cfg_config_phase n_phase;
  int rc;

  n_phase = next_phase;
  rc = ioctl(handle, CFG_NEXT_CONFIG_PHASE, &n_phase);
  if (rc == -1) return errno;

  return 0;
}

int ualoe_cdev_get_current_config_phase(ualoe_handle_t handle, ualoe_config_phase_e* phase) {
  enum cfg_config_phase curr_phase;
  int rc;

  rc = ioctl(handle, CFG_GET_CURRENT_CONFIG_PHASE, &curr_phase);
  if (rc == -1) return errno;

  *phase = curr_phase;
  return 0;
}

int ualoe_cdev_enable_accelerators(ualoe_handle_t handle, unsigned bitmask_size,
                                   uint32_t enable_accelerator_bitmask[]) {
  return EOPNOTSUPP;
}

int ualoe_cdev_config_crypto(ualoe_handle_t handle, ualoe_crypto_mode_e mode) { return EOPNOTSUPP; }

int ualoe_cdev_set_tx_crypto_key(ualoe_handle_t handle, ualoe_crypto_key_id_e key_id,
                                 ualoe_crypto_key_t* key) {
  return EOPNOTSUPP;
}

int ualoe_cdev_disable_rx_crypto_key(ualoe_handle_t handle, ualoe_crypto_key_id_e key_id) {
  return EOPNOTSUPP;
}

int ualoe_cdev_set_rx_crypto_key(ualoe_handle_t handle, ualoe_crypto_key_id_e key_id,
                                 ualoe_crypto_key_t* key) {
  return EOPNOTSUPP;
}

int ifoe_cdev_get_station_list(ualoe_handle_t handle, unsigned desc_count,
                               ifoe_station_desc_t descs[]) {
  struct cfg_station_list station_list;
  int i, rc;

  station_list.count = desc_count;
  station_list.list = malloc(sizeof(struct cfg_station_desc) * desc_count);
  if (!station_list.list) return ENOMEM;

  rc = ioctl(handle, CFG_GET_STATION_LIST, &station_list);
  if (rc == -1) {
    rc = errno;
    goto out;
  }

  for (i = 0; i < desc_count; i++) {
    descs[i].logical_idx = station_list.list[i].logical_id;
    descs[i].physical_idx = station_list.list[i].physical_id;
    strncpy(descs[i].name.text, station_list.list[i].label.text, UALOE_LABEL_SIZE - 1);
    descs[i].name.text[UALOE_LABEL_SIZE - 1] = '\0';
  }

  rc = 0;
out:
  free(station_list.list);
  return rc;
}

int ifoe_cdev_station_ctrl(ualoe_handle_t handle, unsigned station_idx,
                           ifoe_station_state_e state) {
  return EOPNOTSUPP;
}

int ifoe_cdev_station_get_state(ualoe_handle_t handle, unsigned station_idx,
                                ifoe_station_state_t* state) {
  return EOPNOTSUPP;
}

int ifoe_cdev_set_path_to_port_map(ualoe_handle_t handle, bool specify_station,
                                   bool specify_accelerator, bool reenable_streams,
                                   unsigned station_idx, unsigned accelerator_id,
                                   unsigned path_count, unsigned map[]) {
  return EOPNOTSUPP;
}

int ifoe_cdev_get_path_to_port_map(ualoe_handle_t handle, unsigned station_idx,
                                   unsigned accelerator_id, unsigned path_count, unsigned map[]) {
  return EOPNOTSUPP;
}

int ifoe_cdev_get_netport_list(ualoe_handle_t handle, unsigned desc_count,
                               ifoe_netport_desc_t descs[]) {
  return EOPNOTSUPP;
}

int ifoe_cdev_netport_ctrl(ualoe_handle_t handle, unsigned netport_idx,
                           ifoe_netport_state_e state) {
  return EOPNOTSUPP;
}

int ifoe_cdev_netport_set_addr(ualoe_handle_t handle, unsigned netport_idx,
                               ifoe_network_addr_type_e addr_type, uint8_t mac_addr[],
                               uint32_t ip_addr) {
  return EOPNOTSUPP;
}

int ifoe_cdev_netport_set_accelerator_addr_map(ualoe_handle_t handle, unsigned netport_idx,
                                               ifoe_network_addr_type_e map_addr_type,
                                               unsigned map_count,
                                               ifoe_accelerator_addr_map_t map[]) {
  return EOPNOTSUPP;
}

int ifoe_cdev_netport_get_state(ualoe_handle_t handle, unsigned netport_idx,
                                ifoe_netport_state_t* state) {
  return EOPNOTSUPP;
}

_Static_assert((int)UALOE_TELEMETRY_CATEGORY_MAX >= (int)TELEMETRY_SRC_CATEGORY_COUNT,
               "UALOE_TELEMETRY_CATEGORY_MAX must be >= TELEMETRY_SRC_CATEGORY_COUNT");

static int ualoe_cdev_telemetry_alloc_dsets(ualoe_telemetry_t** telemetry, unsigned category_mask) {
  ualoe_telemetry_dataset_t* dset;
  int i, rc;

  *telemetry = calloc(1, sizeof(ualoe_telemetry_t));
  if (!*telemetry) return ENOMEM;

  for (i = 0; i < UALOE_TELEMETRY_CATEGORY_MAX; i++) {
    /* Skip categories not requested in category_mask */
    if (!((1U << i) & category_mask)) {
      /* Leave dataset pointer NULL for filtered categories */
      (*telemetry)->datasets[i] = NULL;
      continue;
    }

    dset = calloc(1, sizeof(*dset) + sizeof(dset->instances[0]) * CFG_TELEMETRY_MAX_INSTANCES);
    if (!dset) {
      rc = ENOMEM;
      goto free_dsets;
    }
    dset->instances = (ualoe_telemetry_instance_t*)&dset[1];

    (*telemetry)->datasets[i] = dset;
  }

  return 0;

free_dsets:
  for (i = 0; i < UALOE_TELEMETRY_CATEGORY_MAX; i++) free((*telemetry)->datasets[i]);
  free(*telemetry);
  /* clear the out-parameter so callers that key cleanup off a non-NULL
   * telemetry pointer (e.g. `if (telemetry != NULL) ualoe_telemetry_free()`)
   * do not invoke free on this just-freed allocation and walk freed memory.
   */
  *telemetry = NULL;
  return rc;
}

static int ualoe_cdev_telemetry_probe(ualoe_handle_t handle, bool require_versioned, size_t* size) {
  size_t valid_len;
  long page_size;
  void* probe;
  int rc;

  page_size = ualoe_get_page_size();
  if (page_size <= 0) return EIO;
  probe = mmap(NULL, page_size, PROT_READ, MAP_SHARED, handle, 0);
  if (probe == MAP_FAILED) return errno;

  rc = ualoe_telem_snapshot_validate(probe, page_size, require_versioned, false, &valid_len);
  munmap(probe, page_size);
  if (rc) {
    if (rc == EPROTONOSUPPORT)
      ualoe_log_error(
          "Telemetry mmap layout is incompatible with "
          "this library\n");
    else
      ualoe_log_error("Telemetry mmap snapshot header is invalid\n");
    return rc;
  }

  /* PAGE_ALIGN: round up to page boundary */
  if (!valid_len || valid_len > SIZE_MAX - ((size_t)page_size - 1)) {
    ualoe_log_error("mmap probe: snapshot size is invalid\n");
    return EIO;
  }
  *size = (valid_len + page_size - 1) & ~(page_size - 1);

  return 0;
}

int ualoe_cdev_telemetry_alloc_validate(unsigned category_mask, ualoe_telemetry_t** telemetry) {
  if (category_mask == 0 || category_mask >= (1U << UALOE_TELEMETRY_CATEGORY_MAX)) {
    ualoe_log_error("%s: category_mask (0x%x) outside valid range [1, 0x%x]\n", __func__,
                    category_mask, (1U << UALOE_TELEMETRY_CATEGORY_MAX) - 1);
    return EINVAL;
  }
  if (telemetry == NULL) {
    ualoe_log_error("%s: telemetry parameter is NULL\n", __func__);
    return EINVAL;
  }
  return 0;
}

int ualoe_cdev_telemetry_alloc(ualoe_handle_t handle, unsigned category_mask,
                               ualoe_telemetry_t** telemetry) {
  struct ualoe_cdev_handle* cdev_handle;
  struct cfg_set_telemetry cfg_set_tele;
  int rc;

  rc = ualoe_cdev_telemetry_alloc_validate(category_mask, telemetry);
  if (rc) return rc;
  rc = ualoe_cdev_find_handle(handle, &cdev_handle);
  if (rc) return rc;
  if (cdev_handle->telem_allocated) return EBUSY;

  cfg_set_tele.dev_id = cdev_handle->dev_id;
  cfg_set_tele.category_mask = category_mask;
  rc = ioctl(handle, CFG_SET_TELEMETRY, &cfg_set_tele);
  if (rc == -1) return errno;
  return ualoe_cdev_telemetry_alloc_mmap(handle, category_mask, telemetry);
}

int ualoe_cdev_telemetry_alloc_mmap(ualoe_handle_t handle, unsigned category_mask,
                                    ualoe_telemetry_t** telemetry) {
  struct ualoe_cdev_handle* cdev_handle;
  size_t snap_size = 0;
  int rc;

  rc = ualoe_cdev_telemetry_alloc_validate(category_mask, telemetry);
  if (rc) return rc;
  rc = ualoe_cdev_find_handle(handle, &cdev_handle);
  if (rc) return rc;

  *telemetry = NULL;

  if (cdev_handle->telem_allocated) return EBUSY;

  rc = ualoe_cdev_telemetry_probe(handle, cdev_handle->require_versioned_snapshot, &snap_size);
  if (rc) return rc;

  rc = ualoe_cdev_telemetry_alloc_dsets(telemetry, category_mask);
  if (rc) return rc;

  cdev_handle->snap_size = snap_size;
  cdev_handle->category_mask = category_mask;
  cdev_handle->telem_allocated = true;
  return 0;
}

static int ualoe_cdev_telemetry_mmap_get(ualoe_handle_t handle, ualoe_telemetry_t* telemetry,
                                         struct ualoe_cdev_handle* cdev_handle) {
  size_t next_size;
  void* buf;
  int attempt;
  int rc;

  for (attempt = 0; attempt < 3; attempt++) {
    size_t mapped_size = cdev_handle->snap_size;

    buf = mmap(NULL, mapped_size, PROT_READ, MAP_SHARED, handle, 0);
    if (buf == MAP_FAILED) {
      if (errno != EINVAL) return errno;
    } else {
      rc = ualoe_telem_parse(buf, mapped_size, cdev_handle->category_mask,
                             cdev_handle->require_versioned_snapshot, telemetry);
      munmap(buf, mapped_size);
      return rc;
    }

    /* The snapshot may have changed size since the probe. */
    rc = ualoe_cdev_telemetry_probe(handle, cdev_handle->require_versioned_snapshot, &next_size);
    if (rc) return rc;
    if (next_size == mapped_size) return EINVAL;
    cdev_handle->snap_size = next_size;
  }
  return EAGAIN;
}

int ualoe_cdev_telemetry_get(ualoe_handle_t handle, ualoe_telemetry_t* telemetry) {
  struct ualoe_cdev_handle* cdev_handle;
  int rc;

  rc = ualoe_cdev_find_handle(handle, &cdev_handle);
  if (rc) return rc;

  if (telemetry == NULL) {
    ualoe_log_error("%s: telemetry cannot be NULL\n", __func__);
    return EINVAL;
  }

  if (!cdev_handle->telem_allocated) return EINVAL;

  return ualoe_cdev_telemetry_mmap_get(handle, telemetry, cdev_handle);
}

int ualoe_cdev_telemetry_free(ualoe_handle_t handle, ualoe_telemetry_t* telemetry) {
  struct ualoe_cdev_handle* cdev_handle;
  int rc;
  int i, j;

  rc = ualoe_cdev_find_handle(handle, &cdev_handle);
  if (rc) return rc;

  if (telemetry == NULL) {
    ualoe_log_error("%s: telemetry cannot be NULL\n", __func__);
    return EINVAL;
  }

  if (!cdev_handle->telem_allocated) return EINVAL;

  for (i = UALOE_TELEMETRY_CATEGORY_MAX - 1; i >= 0; i--) {
    /* Skip NULL datasets (filtered categories) */
    if (telemetry->datasets[i] == NULL) continue;

    for (j = CFG_TELEMETRY_MAX_INSTANCES - 1; j >= 0; j--)
      free(telemetry->datasets[i]->instances[j].items);
    free(telemetry->datasets[i]);
  }
  free(telemetry);

  cdev_handle->telem_allocated = false;

  return 0;
}

bool ualoe_cdev_is_telem_allocated(ualoe_handle_t handle) {
  struct ualoe_cdev_handle* cdev_handle;

  if (ualoe_cdev_find_handle(handle, &cdev_handle)) return false;
  return cdev_handle->telem_allocated;
}

/* Free the results of a ping test, leaving the context with none */
static void ualoe_cdev_l2ping_free_results(ualoe_ping_t* ping) {
  unsigned i;

  if (ping->accels) {
    for (i = 0; i < ping->num_accelerators; i++) free(ping->accels[i].netports);
    free(ping->accels);
  }
  ping->accels = NULL;
  ping->num_accelerators = 0;
}

/* Finish a configured ping test that will not be used, so that the driver
 * releases it and can configure another one. If that fails, the driver keeps
 * the test and refuses to configure another one with EBUSY, so report it. */
static void ualoe_cdev_l2ping_abandon(ualoe_handle_t handle, int dev_id, unsigned ping_handle) {
  struct cfg_l2ping_fini cfg_fini = {.dev_id = dev_id, .handle = ping_handle};
  int err;

  if (ioctl(handle, CFG_IFOE_L2PING_FINI, &cfg_fini) == 0) return;

  /* EINVAL means that the driver had already released the test */
  err = errno;
  if (err != EINVAL)
    ualoe_log_error(
        "Failed to finish L2 ping test %u that could not be "
        "started, err %d (%s): the device keeps it\n",
        ping_handle, err, strerror(err));
}

int ualoe_cdev_l2ping_start(ualoe_handle_t handle, ualoe_ping_spec_t* spec, ualoe_ping_t** ping) {
  struct ualoe_cdev_handle* cdev_handle;
  struct cfg_l2ping_config cfg_config = {0};
  struct cfg_l2ping_start cfg_start;
  int rc;

  rc = ualoe_cdev_find_handle(handle, &cdev_handle);
  if (rc) return rc;

  *ping = NULL;

  /* Populate ioctl structure with spec fields */
  cfg_config.dev_id = cdev_handle->dev_id;
  cfg_config.specify_accelerator = spec->specify_accelerator ? 1 : 0;
  cfg_config.specify_netport = spec->specify_netport ? 1 : 0;
  cfg_config.include_ifoe_req = spec->include_ifoe_req ? 1 : 0;
  cfg_config.include_ifoe_resp = spec->include_ifoe_resp ? 1 : 0;
  cfg_config.include_non_ifoe = spec->include_non_ifoe ? 1 : 0;
  cfg_config.accelerator_id = spec->accelerator_id;
  cfg_config.netport_idx = spec->netport_idx;
  cfg_config.num_pings = spec->num_pings;

  /* Call driver to configure ping and get allocation info */
  rc = ioctl(handle, CFG_IFOE_L2PING_CONFIG, &cfg_config);
  if (rc == -1) return errno;

  /* Allocate ping context structure */
  *ping = calloc(1, sizeof(ualoe_ping_t));
  if (!*ping) {
    rc = ENOMEM;
    goto err_fini;
  }

  /* Copy spec into context */
  memcpy(&(*ping)->spec, spec, sizeof(ualoe_ping_spec_t));

  /* Initialize progress fields */
  (*ping)->test_complete = false;
  (*ping)->progress = 0;
  (*ping)->total = 0;

  /* Store the handle. ualoe_l2ping_update() sizes the results from the
   * driver once the test is complete. */
  (*ping)->handle = cfg_config.handle;

  /* Start the ping test */
  cfg_start.dev_id = cdev_handle->dev_id;
  cfg_start.handle = (*ping)->handle;

  rc = ioctl(handle, CFG_IFOE_L2PING_START, &cfg_start);
  if (rc == -1) {
    rc = errno;
    goto err_free_ping;
  }

  return 0;

err_free_ping:
  free(*ping);
  *ping = NULL;
err_fini:
  ualoe_cdev_l2ping_abandon(handle, cdev_handle->dev_id, cfg_config.handle);
  return rc;
}

int ualoe_cdev_l2ping_update(ualoe_handle_t handle, ualoe_ping_t* ping) {
  struct ualoe_cdev_handle* cdev_handle;
  struct cfg_l2ping_update cfg_update = {0};
  unsigned i;
  int rc;

  rc = ualoe_cdev_find_handle(handle, &cdev_handle);
  if (rc) return rc;

  /* Query the progress and, once known, the dimensions of the results. All
   * the dimensions must be 0 for a query, and reserved must be 0. */
  cfg_update.dev_id = cdev_handle->dev_id;
  cfg_update.handle = ping->handle;

  rc = ioctl(handle, CFG_IFOE_L2PING_UPDATE, &cfg_update);
  if (rc == -1) return errno;

  /* Update progress fields */
  ping->test_complete = cfg_update.complete ? true : false;
  ping->progress = cfg_update.progress;
  ping->total = cfg_update.total;

  /* The results can only be read once the test is complete */
  if (!cfg_update.complete) return 0;

  if (!ping->accels) {
    /* Size the results from the query of the completed test. Keep the
     * number of netports and VCs even if there are no results to read,
     * for example because no accelerator took part in the test, while
     * num_accelerators stays the size of accels. */
    ping->num_netports = cfg_update.num_netports;
    ping->num_vcs = cfg_update.num_vcs;
    if (!cfg_update.num_accelerators || !cfg_update.num_netports || !cfg_update.num_vcs) return 0;

    ping->accels = calloc(cfg_update.num_accelerators, sizeof(ualoe_ping_accel_result_t));
    if (!ping->accels) return ENOMEM;
    ping->num_accelerators = cfg_update.num_accelerators;

    for (i = 0; i < ping->num_accelerators; i++) {
      ping->accels[i].netports =
          calloc(ping->num_netports, ping->num_vcs * sizeof(ualoe_ping_netport_result_t));
      if (!ping->accels[i].netports) {
        rc = ENOMEM;
        goto err_free_results;
      }
    }
  } else if (cfg_update.num_accelerators != ping->num_accelerators ||
             cfg_update.num_netports != ping->num_netports || cfg_update.num_vcs != ping->num_vcs) {
    /* The results do not have the dimensions they were allocated with */
    rc = EPROTO;
    goto err_free_results;
  }

  /* Read the results, with the dimensions of the arrays as the capacity */
  cfg_update.num_accelerators = ping->num_accelerators;
  cfg_update.num_netports = ping->num_netports;
  cfg_update.num_vcs = ping->num_vcs;
  /* Safe cast - validated by _Static_assert at compile time */
  cfg_update.accels = (struct cfg_l2ping_accel_result*)ping->accels;

  rc = ioctl(handle, CFG_IFOE_L2PING_UPDATE, &cfg_update);
  if (rc == -1) {
    rc = errno;
    goto err_free_results;
  }

  return 0;

err_free_results:
  ualoe_cdev_l2ping_free_results(ping);
  return rc;
}

int ualoe_cdev_l2ping_fini(ualoe_handle_t handle, ualoe_ping_t* ping) {
  struct ualoe_cdev_handle* cdev_handle;
  struct cfg_l2ping_fini cfg_fini;
  int rc;

  rc = ualoe_cdev_find_handle(handle, &cdev_handle);
  if (rc) return rc;

  /* Call driver to finalize ping test */
  cfg_fini.dev_id = cdev_handle->dev_id;
  cfg_fini.handle = ping->handle;

  rc = ioctl(handle, CFG_IFOE_L2PING_FINI, &cfg_fini) == -1 ? errno : 0;
  /* EINVAL: the driver has no test with this handle any more */
  if (rc && rc != EINVAL) return rc;

  /* Free allocated memory, which may never have been allocated */
  ualoe_cdev_l2ping_free_results(ping);
  free(ping);

  return rc;
}

int ualoe_cdev_register_event_callback(ualoe_handle_t handle, ualoe_event_callback_t callback,
                                       void* user_context) {
  struct ualoe_cdev_handle* cdev_handle;
  int rc;

  rc = ualoe_cdev_find_handle(handle, &cdev_handle);
  if (rc) return rc;
  return ualoe_cb_init(handle, cdev_handle->dev_id, handle, callback, user_context);
}
