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

#include "ualoe_cb.h"

#include <cbl_cfg/uapi.h>
#include <errno.h>
#include <netlink/genl/ctrl.h>
#include <netlink/genl/family.h>
#include <netlink/genl/genl.h>
#include <netlink/netlink.h>
#include <netlink/socket.h>
#include <poll.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <sys/eventfd.h>
#include <sys/queue.h>
#include <time.h>
#include <unistd.h>

#include "ualoe_cdev.h"
#include "ualoe_log.h"

#define UALOE_CB_NL_RCVBUF_SIZE (1024 * 1024)

struct cfg_cb_ctx {
  struct nl_sock* sk;
  ualoe_event_callback_t callback;
  ualoe_handle_t handle;
  ualoe_handle_t cdev_fd;
  int dev_id;
  void* user_context;
  uint32_t seq;
  LIST_ENTRY(cfg_cb_ctx) lentry;
  pthread_t tid;
  int shutdown_fd;
};

LIST_HEAD(cb_threads, cfg_cb_ctx);
static struct cb_threads registered_cbs = LIST_HEAD_INITIALIZER(cb_threads);
static pthread_mutex_t cb_lock = PTHREAD_MUTEX_INITIALIZER;

/* non-const: older libnl3 (e.g. Debian 10) omits const on nla_parse_nested() policy arg */
static struct nla_policy cfg_timestamp_policy[] = {
    [CFG_EVT_ATTR_TS_SECS] = {.type = NLA_U64},
    [CFG_EVT_ATTR_TS_NSECS] = {.type = NLA_U64},
};

static struct nla_policy cfg_phase_event_policy[CFG_EVT_ATTR_MAX + 1] = {
    [CFG_EVT_ATTR_TS] = {.type = NLA_NESTED},
    [CFG_EVT_ATTR_PHASE_EVENT] = {.type = NLA_U64},
    [CFG_EVT_ATTR_DEV_ID] = {.type = NLA_S32},
};

static struct nla_policy cfg_ifoe_link_event_policy[CFG_EVT_ATTR_MAX + 1] = {
    [CFG_EVT_ATTR_TS] = {.type = NLA_NESTED},
    [CFG_EVT_ATTR_LABEL] = {.type = NLA_STRING, .maxlen = UALOE_LABEL_SIZE},
    [CFG_EVT_ATTR_LOGICAL_IDX] = {.type = NLA_U32},
    [CFG_EVT_ATTR_LINK_DOWN] = {.type = NLA_U8},
    [CFG_EVT_ATTR_DX_ISOLATED] = {.type = NLA_U8},
    [CFG_EVT_ATTR_NETPORT_COUNT] = {.type = NLA_U32},
    [CFG_EVT_ATTR_NETPORT0] = {.type = NLA_NESTED},
    [CFG_EVT_ATTR_NETPORT1] = {.type = NLA_NESTED},
    [CFG_EVT_ATTR_NETPORT2] = {.type = NLA_NESTED},
    [CFG_EVT_ATTR_NETPORT3] = {.type = NLA_NESTED},
    [CFG_EVT_ATTR_DEV_ID] = {.type = NLA_S32},
};

static struct nla_policy cfg_netport_policy[] = {
    [CFG_EVT_ATTR_NETPORT_LOGICAL_IDX] = {.type = NLA_U32},
    [CFG_EVT_ATTR_NETPORT_FAULT] = {.type = NLA_U8},
    [CFG_EVT_ATTR_NETPORT_STREAMS_FAILOVER] = {.type = NLA_U32},
    [CFG_EVT_ATTR_NETPORT_STREAMS_PAUSED] = {.type = NLA_U32},
};

static struct nla_policy cfg_netport_link_event_policy[CFG_EVT_ATTR_MAX + 1] = {
    [CFG_EVT_ATTR_TS] = {.type = NLA_NESTED},
    [CFG_EVT_ATTR_LABEL] = {.type = NLA_STRING, .maxlen = UALOE_LABEL_SIZE},
    [CFG_EVT_ATTR_LOGICAL_IDX] = {.type = NLA_U32},
    [CFG_EVT_ATTR_LINK_DOWN] = {.type = NLA_U8},
    [CFG_EVT_ATTR_DEV_ID] = {.type = NLA_S32},
};

static struct nla_policy cfg_telemetry_ready_event_policy[CFG_EVT_ATTR_MAX + 1] = {
    [CFG_EVT_ATTR_TS] = {.type = NLA_NESTED},
    [CFG_EVT_ATTR_DEV_ID] = {.type = NLA_S32},
    [CFG_EVT_ATTR_GEN_COUNT] = {.type = NLA_U64},
};

static struct nla_policy cfg_scaleup_op_complete_event_policy[CFG_EVT_ATTR_MAX + 1] = {
    [CFG_EVT_ATTR_TS] = {.type = NLA_NESTED},
    [CFG_EVT_ATTR_DEV_ID] = {.type = NLA_S32},
    [CFG_EVT_ATTR_SCALEUP_CMD_CODE] = {.type = NLA_U16},
    [CFG_EVT_ATTR_SCALEUP_CMD_RC] = {.type = NLA_U16},
};

static struct nla_policy cfg_events_lost_event_policy[CFG_EVT_ATTR_MAX + 1] = {
    [CFG_EVT_ATTR_TS] = {.type = NLA_NESTED},
    [CFG_EVT_ATTR_DEV_ID] = {.type = NLA_S32},
};

static int ualoe_cb_parse_ts(struct nlattr* attr, struct timespec* ts) {
  struct nlattr* attrs[CFG_EVT_ATTR_TS_MAX + 1];
  int rc;

  rc = nla_parse_nested(attrs, CFG_EVT_ATTR_TS_MAX, attr, cfg_timestamp_policy);
  if (rc) return rc;

  if (!attrs[CFG_EVT_ATTR_TS_SECS] || !attrs[CFG_EVT_ATTR_TS_NSECS]) {
    ualoe_log_error("Invalid TS attribute\n");
    return EINVAL;
  }

  ts->tv_sec = nla_get_u64(attrs[CFG_EVT_ATTR_TS_SECS]);
  ts->tv_nsec = nla_get_u64(attrs[CFG_EVT_ATTR_TS_NSECS]);

  return 0;
}

static int ualoe_cb_process_phase_event(struct nl_msg* msg, void* arg) {
  /* Callers must never hold cb_lock */
  struct nlattr* attrs[CFG_EVT_ATTR_MAX + 1];
  struct nlmsghdr* nlh = nlmsg_hdr(msg);
  struct genlmsghdr* genlh = nlmsg_data(nlh);
  struct cfg_cb_ctx* cb_ctx = arg;
  ualoe_event_t event;
  int dev_id;
  int rc;

  rc = nla_parse(attrs, CFG_EVT_ATTR_MAX, genlmsg_attrdata(genlh, 0), genlmsg_attrlen(genlh, 0),
                 cfg_phase_event_policy);
  if (rc) return NL_OK;

  if (!attrs[CFG_EVT_ATTR_DEV_ID]) {
    ualoe_log_error("No DEV_ID attribute found in phase event\n");
    return NL_OK;
  }

  dev_id = nla_get_s32(attrs[CFG_EVT_ATTR_DEV_ID]);
  if (dev_id != cb_ctx->dev_id) {
    return NL_OK;
  }

  if (!attrs[CFG_EVT_ATTR_TS]) {
    ualoe_log_error("No TS attribute found in phase event\n");
    return NL_OK;
  }

  if (!attrs[CFG_EVT_ATTR_PHASE_EVENT]) {
    ualoe_log_error("No phase change event attribute found\n");
    return NL_OK;
  }

  event.id = UALOE_EVENT_CONFIG_PHASE_CHANGE;
  event.u.config_phase_change.phase = nla_get_u64(attrs[CFG_EVT_ATTR_PHASE_EVENT]);

  rc = ualoe_cb_parse_ts(attrs[CFG_EVT_ATTR_TS], &event.timestamp);
  if (rc) return NL_OK;

  if (cb_ctx->callback) cb_ctx->callback(cb_ctx->user_context, cb_ctx->handle, event);

  return NL_OK;
}

static int ualoe_cb_parse_netport(struct nlattr* attr, int attrtype, ualoe_event_t* event,
                                  unsigned int idx) {
  struct nlattr* nested_attrs[CFG_EVT_ATTR_NETPORT_MAX + 1];
  int rc;

  rc = nla_parse_nested(nested_attrs, attrtype, attr, cfg_netport_policy);
  if (rc) return rc;

  if (!nested_attrs[CFG_EVT_ATTR_NETPORT_LOGICAL_IDX] ||
      !nested_attrs[CFG_EVT_ATTR_NETPORT_FAULT] ||
      !nested_attrs[CFG_EVT_ATTR_NETPORT_STREAMS_FAILOVER] ||
      !nested_attrs[CFG_EVT_ATTR_NETPORT_STREAMS_PAUSED]) {
    ualoe_log_error("Missing mandatory attributes in netport \n");
    return EINVAL;
  }

  event->u.ifoe_link_change.netports[idx].logical_idx =
      nla_get_u32(nested_attrs[CFG_EVT_ATTR_NETPORT_LOGICAL_IDX]);
  event->u.ifoe_link_change.netports[idx].fault =
      nla_get_u8(nested_attrs[CFG_EVT_ATTR_NETPORT_FAULT]) ? true : false;
  event->u.ifoe_link_change.netports[idx].streams_failover =
      nla_get_u32(nested_attrs[CFG_EVT_ATTR_NETPORT_STREAMS_FAILOVER]);
  event->u.ifoe_link_change.netports[idx].streams_paused =
      nla_get_u32(nested_attrs[CFG_EVT_ATTR_NETPORT_STREAMS_PAUSED]);

  return 0;
}

static int ualoe_cb_parse_ifoe_link_event(struct nlattr** attrs, ualoe_event_t* event) {
  int netport_attr, rc;

  if (!attrs[CFG_EVT_ATTR_LABEL] || !attrs[CFG_EVT_ATTR_LOGICAL_IDX] ||
      !attrs[CFG_EVT_ATTR_LINK_DOWN] || !attrs[CFG_EVT_ATTR_DX_ISOLATED] ||
      !attrs[CFG_EVT_ATTR_NETPORT_COUNT]) {
    ualoe_log_error("Missing mandatory attributes in IFoE link event\n");
    return EINVAL;
  }

  nla_strlcpy(event->u.ifoe_link_change.name.text, attrs[CFG_EVT_ATTR_LABEL], UALOE_LABEL_SIZE);
  event->u.ifoe_link_change.logical_idx = nla_get_u32(attrs[CFG_EVT_ATTR_LOGICAL_IDX]);
  event->u.ifoe_link_change.link_down = nla_get_u8(attrs[CFG_EVT_ATTR_LINK_DOWN]) ? true : false;
  event->u.ifoe_link_change.dx_isolated =
      nla_get_u8(attrs[CFG_EVT_ATTR_DX_ISOLATED]) ? true : false;
  event->u.ifoe_link_change.netport_count = nla_get_u32(attrs[CFG_EVT_ATTR_NETPORT_COUNT]);

  if (event->u.ifoe_link_change.netport_count > UALOE_MAX_NETPORTS_PER_IFOE_STATION) {
    ualoe_log_error("Invalid netport count %u in IFoE link event\n",
                    event->u.ifoe_link_change.netport_count);
    return EINVAL;
  }

  for (uint32_t i = 0; i < event->u.ifoe_link_change.netport_count; i++) {
    switch (i) {
      case 0:
        netport_attr = CFG_EVT_ATTR_NETPORT0;
        break;
      case 1:
        netport_attr = CFG_EVT_ATTR_NETPORT1;
        break;
      case 2:
        netport_attr = CFG_EVT_ATTR_NETPORT2;
        break;
      case 3:
        netport_attr = CFG_EVT_ATTR_NETPORT3;
        break;
      default:
        ualoe_log_error("Unexpected netport index %u in IFoE link event\n", i);
        return EINVAL;
    }

    rc = ualoe_cb_parse_netport(attrs[netport_attr], CFG_EVT_ATTR_NETPORT_MAX, event, i);
    if (rc) return rc;
  }
  return 0;
}

static int ualoe_cb_process_ifoe_link_event(struct nl_msg* msg, void* arg) {
  struct nlattr* attrs[CFG_EVT_ATTR_MAX + 1];
  struct nlmsghdr* nlh = nlmsg_hdr(msg);
  struct genlmsghdr* genlh = nlmsg_data(nlh);
  struct cfg_cb_ctx* cb_ctx = arg;
  ualoe_event_t event;
  int dev_id;
  int rc;

  rc = nla_parse(attrs, CFG_EVT_ATTR_MAX, genlmsg_attrdata(genlh, 0), genlmsg_attrlen(genlh, 0),
                 cfg_ifoe_link_event_policy);
  if (rc) return NL_OK;

  if (!attrs[CFG_EVT_ATTR_DEV_ID]) {
    ualoe_log_error("No DEV_ID attribute found in IFoE link event\n");
    return NL_OK;
  }

  dev_id = nla_get_s32(attrs[CFG_EVT_ATTR_DEV_ID]);
  if (dev_id != cb_ctx->dev_id) {
    return NL_OK;
  }

  if (!attrs[CFG_EVT_ATTR_TS]) {
    ualoe_log_error("No TS attribute found in IFoE link event\n");
    return NL_OK;
  }

  event.id = UALOE_EVENT_IFOE_LINK_CHANGE;
  rc = ualoe_cb_parse_ts(attrs[CFG_EVT_ATTR_TS], &event.timestamp);
  if (rc) return NL_OK;

  rc = ualoe_cb_parse_ifoe_link_event(attrs, &event);
  if (rc) return NL_OK;

  if (cb_ctx->callback) cb_ctx->callback(cb_ctx->user_context, cb_ctx->handle, event);

  return NL_OK;
}

static int ualoe_cb_process_netport_link_event(struct nl_msg* msg, void* arg) {
  struct nlattr* attrs[CFG_EVT_ATTR_MAX + 1];
  struct nlmsghdr* nlh = nlmsg_hdr(msg);
  struct genlmsghdr* genlh = nlmsg_data(nlh);
  struct cfg_cb_ctx* cb_ctx = arg;
  ualoe_event_t event;
  int dev_id;
  int rc;

  rc = nla_parse(attrs, CFG_EVT_ATTR_MAX, genlmsg_attrdata(genlh, 0), genlmsg_attrlen(genlh, 0),
                 cfg_netport_link_event_policy);
  if (rc) return NL_OK;

  if (!attrs[CFG_EVT_ATTR_DEV_ID]) {
    ualoe_log_error("No DEV_ID attribute found in netport link event\n");
    return NL_OK;
  }

  dev_id = nla_get_s32(attrs[CFG_EVT_ATTR_DEV_ID]);
  if (dev_id != cb_ctx->dev_id) {
    return NL_OK;
  }

  if (!attrs[CFG_EVT_ATTR_TS] || !attrs[CFG_EVT_ATTR_LABEL] || !attrs[CFG_EVT_ATTR_LOGICAL_IDX] ||
      !attrs[CFG_EVT_ATTR_LINK_DOWN]) {
    ualoe_log_error("Missing attribute in netport link change event\n");
    return NL_OK;
  }

  event.id = UALOE_EVENT_NETPORT_LINK_CHANGE;

  rc = ualoe_cb_parse_ts(attrs[CFG_EVT_ATTR_TS], &event.timestamp);
  if (rc) return NL_OK;

  nla_strlcpy(event.u.netport_link_change.name.text, attrs[CFG_EVT_ATTR_LABEL], UALOE_LABEL_SIZE);
  event.u.netport_link_change.logical_idx = nla_get_u32(attrs[CFG_EVT_ATTR_LOGICAL_IDX]);
  event.u.netport_link_change.link_down = nla_get_u8(attrs[CFG_EVT_ATTR_LINK_DOWN]) ? true : false;

  if (cb_ctx->callback) cb_ctx->callback(cb_ctx->user_context, cb_ctx->handle, event);
  return NL_OK;
}

static int ualoe_cb_process_telemetry_ready_event(struct nl_msg* msg, void* arg) {
  struct nlattr* attrs[CFG_EVT_ATTR_MAX + 1];
  struct nlmsghdr* nlh = nlmsg_hdr(msg);
  struct genlmsghdr* genlh = nlmsg_data(nlh);
  struct cfg_cb_ctx* cb_ctx = arg;
  ualoe_event_t event;
  int dev_id, rc;

  rc = nla_parse(attrs, CFG_EVT_ATTR_MAX, genlmsg_attrdata(genlh, 0), genlmsg_attrlen(genlh, 0),
                 cfg_telemetry_ready_event_policy);
  if (rc) return NL_OK;

  if (!attrs[CFG_EVT_ATTR_DEV_ID]) {
    ualoe_log_error("No DEV_ID attribute found in telemetry ready event\n");
    return NL_OK;
  }

  dev_id = nla_get_s32(attrs[CFG_EVT_ATTR_DEV_ID]);
  if (dev_id != cb_ctx->dev_id) {
    return NL_OK;
  }

  if (!ualoe_cdev_is_telem_allocated(cb_ctx->cdev_fd)) return NL_OK;

  if (!attrs[CFG_EVT_ATTR_TS] || !attrs[CFG_EVT_ATTR_GEN_COUNT]) {
    ualoe_log_error("Missing attribute in telemetry ready event\n");
    return NL_OK;
  }

  event.id = UALOE_EVENT_TELEMETRY_READY;

  rc = ualoe_cb_parse_ts(attrs[CFG_EVT_ATTR_TS], &event.timestamp);
  if (rc) return NL_OK;

  event.u.telemetry_ready.generation_count = nla_get_u64(attrs[CFG_EVT_ATTR_GEN_COUNT]);

  if (cb_ctx->callback) cb_ctx->callback(cb_ctx->user_context, cb_ctx->handle, event);
  return NL_OK;
}

static int ualoe_cb_process_events_lost_event(struct nl_msg* msg, void* arg) {
  struct nlattr* attrs[CFG_EVT_ATTR_MAX + 1];
  struct nlmsghdr* nlh = nlmsg_hdr(msg);
  struct genlmsghdr* genlh = nlmsg_data(nlh);
  struct cfg_cb_ctx* cb_ctx = arg;
  ualoe_event_t event = {.id = UALOE_EVENT_EVENTS_LOST};
  int rc;

  rc = nla_parse(attrs, CFG_EVT_ATTR_MAX, genlmsg_attrdata(genlh, 0), genlmsg_attrlen(genlh, 0),
                 cfg_events_lost_event_policy);
  if (rc) return NL_OK;

  if (!attrs[CFG_EVT_ATTR_DEV_ID]) {
    ualoe_log_error("No DEV_ID attribute found in events lost event\n");
    return NL_OK;
  }

  if (nla_get_s32(attrs[CFG_EVT_ATTR_DEV_ID]) != cb_ctx->dev_id) return NL_OK;

  if (!attrs[CFG_EVT_ATTR_TS]) {
    ualoe_log_error("No TS attribute found in events lost event\n");
    return NL_OK;
  }

  rc = ualoe_cb_parse_ts(attrs[CFG_EVT_ATTR_TS], &event.timestamp);
  if (rc) return NL_OK;

  if (cb_ctx->callback) cb_ctx->callback(cb_ctx->user_context, cb_ctx->handle, event);
  return NL_OK;
}

static int ualoe_cb_process_event(struct nl_msg* msg, void* arg) {
  struct nlmsghdr* nlh = nlmsg_hdr(msg);
  struct genlmsghdr* genlh = nlmsg_data(nlh);

  switch (genlh->cmd) {
    case CFG_EVT_CMD_PHASE_EVENT:
      return ualoe_cb_process_phase_event(msg, arg);
    case CFG_EVT_CMD_IFOE_LINK_EVENT:
      return ualoe_cb_process_ifoe_link_event(msg, arg);
    case CFG_EVT_CMD_NETPORT_LINK_EVENT:
      return ualoe_cb_process_netport_link_event(msg, arg);
    case CFG_EVT_CMD_TELEMETRY_READY_EVENT:
      return ualoe_cb_process_telemetry_ready_event(msg, arg);
    case CFG_EVT_CMD_EVENTS_LOST_EVENT:
      return ualoe_cb_process_events_lost_event(msg, arg);
    default:
      return NL_SKIP;
  }
}

static int ualoe_cb_open_mcast_socket(struct nl_sock** skp) {
  struct nl_sock* sk;
  int mcast_grp, rc;

  sk = nl_socket_alloc();
  if (!sk) return ENOMEM;

  rc = genl_connect(sk);
  if (rc < 0) {
    rc = EIO;
    goto free_sock;
  }

  /* Increase receive buffer to avoid drops during event bursts */
  rc = nl_socket_set_buffer_size(sk, UALOE_CB_NL_RCVBUF_SIZE, 0);
  if (rc < 0) ualoe_log_error("Failed to set NL rx buffer size: %d\n", rc);

  /* Disable sequence checks for async multicast messages. */
  nl_socket_disable_seq_check(sk);

  mcast_grp = genl_ctrl_resolve_grp(sk, CFG_FAMILY_NAME, CFG_MC_GRP_NAME);
  if (mcast_grp < 0) {
    rc = EIO;
    goto close_sock;
  }

  rc = nl_socket_add_membership(sk, mcast_grp);
  if (rc < 0) {
    rc = EIO;
    goto close_sock;
  }

  *skp = sk;
  return 0;

close_sock:
  nl_close(sk);
free_sock:
  nl_socket_free(sk);
  return rc;
}

/* Blocks on a single CFG_EVT_CMD_* multicast until match() accepts a
 * message or the timeout elapses; match() extracts any payload into ctx.
 */
struct ualoe_waiter {
  struct nl_sock* sk;
  uint8_t cmd;
  struct nla_policy* policy;
  bool (*match)(struct nlattr** attrs, void* ctx);
  void* ctx;
  bool done;
};

static int ualoe_cb_waiter_recv(struct nl_msg* msg, void* arg) {
  struct nlattr* attrs[CFG_EVT_ATTR_MAX + 1];
  struct nlmsghdr* nlh = nlmsg_hdr(msg);
  struct genlmsghdr* genlh = nlmsg_data(nlh);
  struct ualoe_waiter* w = arg;

  if (genlh->cmd != w->cmd) return NL_OK;

  if (nla_parse(attrs, CFG_EVT_ATTR_MAX, genlmsg_attrdata(genlh, 0), genlmsg_attrlen(genlh, 0),
                w->policy))
    return NL_OK;

  if (!w->match(attrs, w->ctx)) return NL_OK;

  w->done = true;
  return NL_STOP;
}

static int ualoe_cb_wait_begin(uint8_t cmd, struct nla_policy* policy,
                               bool (*match)(struct nlattr**, void*), void* ctx,
                               struct ualoe_waiter** out) {
  struct ualoe_waiter* w;
  int rc;

  w = calloc(1, sizeof(*w));
  if (!w) return ENOMEM;

  w->cmd = cmd;
  w->policy = policy;
  w->match = match;
  w->ctx = ctx;

  rc = ualoe_cb_open_mcast_socket(&w->sk);
  if (rc) goto free_waiter;

  rc = nl_socket_modify_cb(w->sk, NL_CB_VALID, NL_CB_CUSTOM, ualoe_cb_waiter_recv, w);
  if (rc) {
    rc = EIO;
    goto close_sock;
  }

  *out = w;
  return 0;

close_sock:
  nl_close(w->sk);
  nl_socket_free(w->sk);
free_waiter:
  free(w);
  return rc;
}

static int ualoe_cb_wait(struct ualoe_waiter* w, int timeout_ms) {
  struct timespec deadline, now;
  struct pollfd fd;

  clock_gettime(CLOCK_MONOTONIC, &deadline);
  deadline.tv_sec += timeout_ms / 1000;
  deadline.tv_nsec += (timeout_ms % 1000) * 1000000L;
  if (deadline.tv_nsec >= 1000000000L) {
    deadline.tv_nsec -= 1000000000L;
    deadline.tv_sec++;
  }

  fd.fd = nl_socket_get_fd(w->sk);
  fd.events = POLLIN;

  while (!w->done) {
    int remaining_ms, rc;

    clock_gettime(CLOCK_MONOTONIC, &now);
    remaining_ms =
        (deadline.tv_sec - now.tv_sec) * 1000 + (deadline.tv_nsec - now.tv_nsec) / 1000000L;
    if (remaining_ms <= 0) return ETIMEDOUT;

    rc = poll(&fd, 1, remaining_ms);
    if (rc < 0) {
      if (errno == EINTR) continue;
      return errno;
    }
    if (rc == 0) return ETIMEDOUT;
    if (fd.revents & (POLLERR | POLLHUP | POLLNVAL)) return EIO;
    if (fd.revents & POLLIN) {
      int nlrc = nl_recvmsgs_default(w->sk);

      if (nlrc < 0) {
        ualoe_log_error("waiter recv failed: %d\n", nlrc);
        return EIO;
      }
    }
  }

  return 0;
}

static void ualoe_cb_waiter_free(struct ualoe_waiter* w) {
  if (!w) return;
  nl_close(w->sk);
  nl_socket_free(w->sk);
  free(w);
}

struct ualoe_scaleup_waiter {
  struct ualoe_waiter* w;
  int dev_id;
  uint16_t cmd_code;
  uint16_t fw_rc;
};

static bool ualoe_cb_scaleup_match(struct nlattr** attrs, void* ctx) {
  struct ualoe_scaleup_waiter* sw = ctx;

  if (!attrs[CFG_EVT_ATTR_DEV_ID] || !attrs[CFG_EVT_ATTR_SCALEUP_CMD_CODE] ||
      !attrs[CFG_EVT_ATTR_SCALEUP_CMD_RC]) {
    ualoe_log_error("scaleup op-complete event missing attributes\n");
    return false;
  }

  if (nla_get_s32(attrs[CFG_EVT_ATTR_DEV_ID]) != sw->dev_id ||
      nla_get_u16(attrs[CFG_EVT_ATTR_SCALEUP_CMD_CODE]) != sw->cmd_code)
    return false;

  sw->fw_rc = nla_get_u16(attrs[CFG_EVT_ATTR_SCALEUP_CMD_RC]);
  return true;
}

int ualoe_cb_scaleup_wait_begin(int dev_id, uint16_t cmd_code, struct ualoe_scaleup_waiter** out) {
  struct ualoe_scaleup_waiter* sw;
  int rc;

  sw = calloc(1, sizeof(*sw));
  if (!sw) return ENOMEM;

  sw->dev_id = dev_id;
  sw->cmd_code = cmd_code;

  rc =
      ualoe_cb_wait_begin(CFG_EVT_CMD_SCALEUP_OP_COMPLETE_EVENT,
                          cfg_scaleup_op_complete_event_policy, ualoe_cb_scaleup_match, sw, &sw->w);
  if (rc) {
    free(sw);
    return rc;
  }

  *out = sw;
  return 0;
}

int ualoe_cb_scaleup_wait(struct ualoe_scaleup_waiter* sw, int timeout_ms, uint16_t* fw_rc) {
  int rc = ualoe_cb_wait(sw->w, timeout_ms);

  if (rc) return rc;

  if (fw_rc) *fw_rc = sw->fw_rc;
  return 0;
}

void ualoe_cb_scaleup_wait_end(struct ualoe_scaleup_waiter* sw) {
  if (!sw) return;
  ualoe_cb_waiter_free(sw->w);
  free(sw);
}

#define EVENT_POLLER_BACKOFF_INIT_MS 10
#define EVENT_POLLER_BACKOFF_MAX_MS 1000

static void* ualoe_cb_event_poller(void* arg) {
  /* Callers must never hold cb_lock */
  struct cfg_cb_ctx* cb_ctx = arg;
  struct pollfd fds[2];
  int backoff_ms = 0;
  int rc;

  fds[0].fd = nl_socket_get_fd(cb_ctx->sk);
  fds[0].events = POLLIN;
  fds[1].fd = cb_ctx->shutdown_fd;
  fds[1].events = POLLIN;

  while (1) {
    rc = poll(fds, 2, -1);
    if (rc < 0) break;

    /* Check if shutdown was requested */
    if (fds[1].revents & POLLIN) break;

    /* Check for error conditions on netlink socket */
    if (fds[0].revents & (POLLERR | POLLHUP | POLLNVAL)) break;

    /* Data available on netlink socket, process it */
    if (fds[0].revents & POLLIN) {
      rc = nl_recvmsgs_default(cb_ctx->sk);
      if (rc < 0) {
        ualoe_log_error("nl_recvmsgs_default failed: %d\n", rc);
        /*
         * Transient errors (e.g. NLE_NOMEM during event
         * bursts) should not kill the poller -- the socket
         * is still valid, so keep polling.  Use exponential
         * backoff to avoid spinning if the error persists.
         */
        if (backoff_ms == 0)
          backoff_ms = EVENT_POLLER_BACKOFF_INIT_MS;
        else if (backoff_ms < EVENT_POLLER_BACKOFF_MAX_MS)
          backoff_ms *= 2;

        /* Sleep but remain responsive to shutdown */
        rc = poll(&fds[1], 1, backoff_ms);
        if (rc > 0 && (fds[1].revents & POLLIN)) break;
        continue;
      }
      /* Successful receive -- reset backoff */
      backoff_ms = 0;
    }
  }

  return NULL;
}

static void ualoe_cb_ctx_init(struct cfg_cb_ctx* cb_ctx, ualoe_handle_t handle, int dev_id,
                              ualoe_handle_t cdev_fd, ualoe_event_callback_t callback,
                              void* user_context) {
  cb_ctx->seq = 0;
  cb_ctx->dev_id = dev_id;
  cb_ctx->callback = callback;
  cb_ctx->handle = handle;
  cb_ctx->cdev_fd = cdev_fd;
  cb_ctx->user_context = user_context;
  cb_ctx->tid = 0;
  cb_ctx->shutdown_fd = -1;
}

int ualoe_cb_init(ualoe_handle_t handle, int dev_id, ualoe_handle_t cdev_fd,
                  ualoe_event_callback_t callback, void* user_context) {
  struct cfg_cb_ctx *cb_ctx, *iter;
  pthread_t tid;
  int rc;

  cb_ctx = malloc(sizeof(*cb_ctx));
  if (!cb_ctx) return ENOMEM;

  ualoe_cb_ctx_init(cb_ctx, handle, dev_id, cdev_fd, callback, user_context);

  cb_ctx->shutdown_fd = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
  if (cb_ctx->shutdown_fd < 0) {
    rc = errno;
    goto free_cb_ctx;
  }

  rc = ualoe_cb_open_mcast_socket(&cb_ctx->sk);
  if (rc) goto close_eventfd;

  rc = nl_socket_modify_cb(cb_ctx->sk, NL_CB_VALID, NL_CB_CUSTOM, ualoe_cb_process_event, cb_ctx);
  if (rc) {
    rc = EIO;
    goto close_sock;
  }

  pthread_mutex_lock(&cb_lock);
  LIST_FOREACH(iter, &registered_cbs, lentry) {
    if (iter->handle == handle) {
      rc = EALREADY;
      pthread_mutex_unlock(&cb_lock);
      goto close_sock;
    }
  }

  LIST_INSERT_HEAD(&registered_cbs, cb_ctx, lentry);
  pthread_mutex_unlock(&cb_lock);

  if (pthread_create(&tid, NULL, ualoe_cb_event_poller, cb_ctx)) {
    rc = errno;
    pthread_mutex_lock(&cb_lock);
    LIST_REMOVE(cb_ctx, lentry);
    pthread_mutex_unlock(&cb_lock);
    goto close_sock;
  }

  cb_ctx->tid = tid;

  return 0;

close_sock:
  nl_close(cb_ctx->sk);
  nl_socket_free(cb_ctx->sk);
close_eventfd:
  close(cb_ctx->shutdown_fd);
free_cb_ctx:
  free(cb_ctx);
  return rc;
}

static void ualoe_cb_unreg(struct cfg_cb_ctx* cb_ctx) {
  /* Callers must hold cb_lock */
  void* res;
  int rc;

  if (!cb_ctx) return;

  /*
   * Write to eventfd to signal the thread to exit gracefully.
   * The thread is blocked on poll() waiting for either netlink events
   * or shutdown signal, and will exit cleanly without interrupting
   * nl_recv() mid-allocation.
   */
  if (eventfd_write(cb_ctx->shutdown_fd, 1) < 0)
    ualoe_log_error("Failed to write to shutdown eventfd: %d\n", errno);

  rc = pthread_join(cb_ctx->tid, &res);
  if (rc)
    ualoe_log_error("Failed to join cb thread rc=%d\n", rc);
  else if (res != NULL)
    ualoe_log_error("Handle %d's cb thread exited abnormally\n", cb_ctx->handle);

  LIST_REMOVE(cb_ctx, lentry);
  nl_close(cb_ctx->sk);
  nl_socket_free(cb_ctx->sk);
  close(cb_ctx->shutdown_fd);
  free(cb_ctx);
}

void ualoe_cb_fini(ualoe_handle_t handle) {
  struct cfg_cb_ctx* cb_ctx;

  pthread_mutex_lock(&cb_lock);
  LIST_FOREACH(cb_ctx, &registered_cbs, lentry) {
    if (cb_ctx->handle == handle) {
      ualoe_cb_unreg(cb_ctx);
      break;
    }
  }
  pthread_mutex_unlock(&cb_lock);
}
