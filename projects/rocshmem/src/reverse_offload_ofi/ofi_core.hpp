/*
 * Copyright (c) 2013-2017 Intel Corporation. All rights reserved.
 * Copyright (c) 2016 Cisco Systems, Inc. All rights reserved.
 * (C) Copyright 2020 Hewlett Packard Enterprise Development LP
 * Copyright (c) 2022 DataDirect Networks, Inc. All rights reserved.
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * This software is available to you under a choice of one of two
 * licenses.  You may choose to be licensed under the terms of the GNU
 * General Public License (GPL) Version 2, available from the file
 * COPYING in the main directory of this source tree, or the
 * BSD license below:
 *
 *     Redistribution and use in source and binary forms, with or
 *     without modification, are permitted provided that the following
 *     conditions are met:
 *
 *      - Redistributions of source code must retain the above
 *        copyright notice, this list of conditions and the following
 *        disclaimer.
 *
 *      - Redistributions in binary form must reproduce the above
 *        copyright notice, this list of conditions and the following
 *        disclaimer in the documentation and/or other materials
 *        provided with the distribution.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
 * EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
 * NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS
 * BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN
 * ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
 * CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 * Internal replication of libfabric (OFI) types sufficient to compile the
 * RO_OFI backend without the libfabric headers installed.  Struct layouts
 * match libfabric 2.7 exactly so that dlopen of libfabric.so.1 at runtime
 * works without ABI mismatch.
 *
 * The five real exported symbols (fi_getinfo, fi_freeinfo, fi_dupinfo,
 * fi_fabric, fi_strerror) are NOT declared here; they live as function
 * pointers in OFIWrapper (ofi_wrapper.hpp).  Every other fi_* call used
 * in the backend is a static inline dispatching through the ops tables
 * embedded in the fid structs, so no additional dlsym is needed.
 */

#ifndef LIBRARY_SRC_REVERSE_OFFLOAD_OFI_OFI_CORE_HPP_
#define LIBRARY_SRC_REVERSE_OFFLOAD_OFI_OFI_CORE_HPP_

#include <stdint.h>
#include <stddef.h>
#include <sys/types.h>
#include <sys/uio.h>
#include <errno.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * fi_errno.h subset
 * ========================================================================= */

#define FI_SUCCESS       0
#define FI_EAGAIN        EAGAIN
#define FI_ENOSYS        ENOSYS
#define FI_EOPNOTSUPP    EOPNOTSUPP
#define FI_EINVAL        EINVAL
#define FI_ENOMEM        ENOMEM
#define FI_ENODATA       ENODATA

#define FI_ERRNO_OFFSET  256
enum {
  FI_EOTHER        = 256,
  FI_ETOOSMALL     = 257,
  FI_EOPBADSTATE   = 258,
  FI_EAVAIL        = 259,
  FI_EBADFLAGS     = 260,
  FI_ENOEQ         = 261,
  FI_EDOMAIN       = 262,
  FI_ENOCQ         = 263,
  FI_ECRC          = 264,
  FI_ETRUNC        = 265,
  FI_ENOKEY        = 266,
  FI_ENOAV         = 267,
  FI_EOVERRUN      = 268,
  FI_ENORX         = 269,
  FI_ENOMR         = 270,
  FI_EFIREWALLADDR = 271,
  FI_ERRNO_MAX
};

/* =========================================================================
 * fabric.h: version, flags, typedefs, enums, structs
 * ========================================================================= */

#define FI_MAJOR_VERSION 2
#define FI_MINOR_VERSION 7
#define FI_VERSION(major, minor) (((major) << 16) | (minor))
#define FI_MAJOR(version)        ((version) >> 16)
#define FI_MINOR(version)        ((version)&0xFFFF)

/* Capability / flag bits */
#define FI_MSG           (1ULL << 1)
#define FI_RMA           (1ULL << 2)
#define FI_TAGGED        (1ULL << 3)
#define FI_ATOMIC        (1ULL << 4)
#define FI_ATOMICS       FI_ATOMIC
#define FI_READ          (1ULL << 8)
#define FI_WRITE         (1ULL << 9)
#define FI_RECV          (1ULL << 10)
#define FI_SEND          (1ULL << 11)
#define FI_TRANSMIT      FI_SEND
#define FI_REMOTE_READ   (1ULL << 12)
#define FI_REMOTE_WRITE  (1ULL << 13)
#define FI_MULTI_RECV    (1ULL << 16)
#define FI_COMPLETION    (1ULL << 24)
#define FI_INJECT        (1ULL << 25)
#define FI_HMEM          (1ULL << 47)

/* fi_bind flags */
#define FI_SELECTIVE_COMPLETION (1ULL << 59)

/* MR mode flags */
#define FI_MR_LOCAL      (1 << 2)
#define FI_MR_VIRT_ADDR  (1 << 4)
#define FI_MR_ALLOCATED  (1 << 5)
#define FI_MR_PROV_KEY   (1 << 6)
#define FI_MR_ENDPOINT   (1 << 9)
#define FI_MR_HMEM       (1 << 10)

/* Domain-level flags */
#define FI_MR_DMABUF     (1ULL << 40)

/* FI_CHECK_OP: safe dispatch through an ops table */
#define FI_CHECK_OP(ops, opstype, op) \
  ((ops) && ((ops)->size > offsetof(opstype, op)) && (ops)->op)

typedef uint64_t fi_addr_t;

#define FI_ADDR_UNSPEC    ((uint64_t)-1)
#define FI_ADDR_NOTAVAIL  ((uint64_t)-1)
#define FI_KEY_NOTAVAIL   ((uint64_t)-1)
#define FI_SHARED_CONTEXT SIZE_MAX

enum fi_av_type { FI_AV_UNSPEC, FI_AV_MAP, FI_AV_TABLE };

enum fi_progress {
  FI_PROGRESS_UNSPEC,
  FI_PROGRESS_AUTO,
  FI_PROGRESS_MANUAL,
  FI_PROGRESS_CONTROL_UNIFIED,
};

enum fi_threading {
  FI_THREAD_UNSPEC,
  FI_THREAD_SAFE,
  FI_THREAD_FID,
  FI_THREAD_DOMAIN,
  FI_THREAD_COMPLETION,
  FI_THREAD_ENDPOINT,
};

enum fi_resource_mgmt { FI_RM_UNSPEC, FI_RM_DISABLED, FI_RM_ENABLED };

enum fi_ep_type { FI_EP_UNSPEC, FI_EP_MSG, FI_EP_DGRAM, FI_EP_RDM };

/* fi_ops: base ops table every fid_* exposes */
struct fi_ops {
  size_t size;
  int (*close)(struct fid* fid);
  int (*bind)(struct fid* fid, struct fid* bfid, uint64_t flags);
  int (*control)(struct fid* fid, int command, void* arg);
  int (*ops_open)(struct fid* fid, const char* name, uint64_t flags, void** ops, void* context);
  int (*tostr)(const struct fid* fid, char* buf, size_t len);
  int (*ops_set)(struct fid* fid, const char* name, uint64_t flags, void* ops, void* context);
};

/* All fabric interface descriptors start with this */
struct fid {
  size_t     fclass;
  void*      context;
  struct fi_ops* ops;
};

typedef struct fid* fid_t;

/* fi_context: opaque per-operation cookie (must be first member of OFIRequest) */
struct fi_context {
  void* internal[4];
};

struct fi_context2 {
  void* internal[8];
};

/* fi_tx_attr */
struct fi_tx_attr {
  uint64_t caps;
  uint64_t mode;
  uint64_t op_flags;
  uint64_t msg_order;
  uint64_t comp_order;
  size_t   inject_size;
  size_t   size;
  size_t   iov_limit;
  size_t   rma_iov_limit;
  uint32_t tclass;
};

/* fi_rx_attr */
struct fi_rx_attr {
  uint64_t caps;
  uint64_t mode;
  uint64_t op_flags;
  uint64_t msg_order;
  uint64_t comp_order;
  size_t   total_buffered_recv;
  size_t   size;
  size_t   iov_limit;
};

struct fid_xpu_ctx; /* opaque, only needed as pointer */

/* fi_ep_attr */
struct fi_ep_attr {
  enum fi_ep_type type;
  uint32_t        protocol;
  uint32_t        protocol_version;
  size_t          max_msg_size;
  size_t          msg_prefix_size;
  size_t          max_order_raw_size;
  size_t          max_order_war_size;
  size_t          max_order_waw_size;
  uint64_t        mem_tag_format;
  size_t          tx_ctx_cnt;
  size_t          rx_ctx_cnt;
  size_t          auth_key_size;
  uint8_t*        auth_key;
  struct fid_xpu_ctx* xpu_ctx;
};

/* fi_domain_attr */
struct fid_domain;
struct fi_domain_attr {
  struct fid_domain*  domain;
  char*               name;
  enum fi_threading   threading;
  enum fi_progress    control_progress;
  union {
    enum fi_progress data_progress;
    enum fi_progress progress;
  };
  enum fi_resource_mgmt resource_mgmt;
  enum fi_av_type       av_type;
  int                   mr_mode;
  size_t                mr_key_size;
  size_t                cq_data_size;
  size_t                cq_cnt;
  size_t                ep_cnt;
  size_t                tx_ctx_cnt;
  size_t                rx_ctx_cnt;
  size_t                max_ep_tx_ctx;
  size_t                max_ep_rx_ctx;
  size_t                max_ep_stx_ctx;
  size_t                max_ep_srx_ctx;
  size_t                cntr_cnt;
  size_t                mr_iov_limit;
  uint64_t              caps;
  uint64_t              mode;
  uint8_t*              auth_key;
  size_t                auth_key_size;
  size_t                max_err_data;
  size_t                mr_cnt;
  uint32_t              tclass;
  size_t                max_ep_auth_key;
  uint32_t              max_group_id;
  uint64_t              max_cntr_value;
  uint64_t              max_err_cntr_value;
  size_t                max_xpu_ctx_cnt;
};

struct fid_fabric;
struct fid_nic;

/* fi_fabric_attr */
struct fi_fabric_attr {
  struct fid_fabric* fabric;
  char*              name;
  char*              prov_name;
  uint32_t           prov_version;
  uint32_t           api_version;
};

/* fi_info */
struct fi_info {
  struct fi_info*       next;
  uint64_t              caps;
  uint64_t              mode;
  uint32_t              addr_format;
  size_t                src_addrlen;
  size_t                dest_addrlen;
  void*                 src_addr;
  void*                 dest_addr;
  fid_t                 handle;
  struct fi_tx_attr*    tx_attr;
  struct fi_rx_attr*    rx_attr;
  struct fi_ep_attr*    ep_attr;
  struct fi_domain_attr* domain_attr;
  struct fi_fabric_attr* fabric_attr;
  struct fid_nic*       nic;
};

/* fi_ops_fabric */
struct fid_eq;
struct fid_wait;
struct fid_pep;
struct fi_eq_attr;
struct fi_wait_attr;

struct fi_ops_fabric {
  size_t size;
  int (*domain)(struct fid_fabric* fabric, struct fi_info* info, struct fid_domain** dom,
                void* context);
  int (*passive_ep)(struct fid_fabric* fabric, struct fi_info* info, struct fid_pep** pep,
                    void* context);
  int (*eq_open)(struct fid_fabric* fabric, struct fi_eq_attr* attr, struct fid_eq** eq,
                 void* context);
  int (*wait_open)(struct fid_fabric* fabric, struct fi_wait_attr* attr, struct fid_wait** waitset);
  int (*trywait)(struct fid_fabric* fabric, struct fid** fids, int count);
  int (*domain2)(struct fid_fabric* fabric, struct fi_info* info, struct fid_domain** dom,
                 uint64_t flags, void* context);
};

struct fid_fabric {
  struct fid           fid;
  struct fi_ops_fabric* ops;
  uint32_t             api_version;
};

/* control commands */
enum {
  FI_GETFIDFLAG  = 0,
  FI_SETFIDFLAG,
  FI_GETOPSFLAG,
  FI_SETOPSFLAG,
  FI_ALIAS,
  FI_GETWAIT,
  FI_ENABLE,
  FI_BACKLOG,
  FI_GET_RAW_MR,
  FI_MAP_RAW_MR,
  FI_UNMAP_KEY,
  FI_QUEUE_WORK,
  FI_CANCEL_WORK,
  FI_FLUSH_WORK,
  FI_REFRESH,
  FI_DUP,
  FI_GETWAITOBJ,
  FI_GET_VAL,
  FI_SET_VAL,
  FI_EXPORT_FID,
  FI_GET_FD,
  FI_GET_MR_XPU_DESC,
};

static inline int fi_close(struct fid* fid) { return fid->ops->close(fid); }

static inline int fi_control(struct fid* fid, int command, void* arg) {
  return fid->ops->control(fid, command, arg);
}

/* =========================================================================
 * fi_domain.h subset: AV, MR, domain types
 * ========================================================================= */

struct fi_av_attr {
  enum fi_av_type type;
  int             rx_ctx_bits;
  size_t          count;
  size_t          ep_per_node;
  const char*     name;
  void*           map_addr;
  uint64_t        flags;
};

struct fid_av_set;
struct fi_av_set_attr;

struct fi_ops_av {
  size_t size;
  int (*insert)(struct fid_av* av, const void* addr, size_t count, fi_addr_t* fi_addr,
                uint64_t flags, void* context);
  int (*insertsvc)(struct fid_av* av, const char* node, const char* service,
                   fi_addr_t* fi_addr, uint64_t flags, void* context);
  int (*insertsym)(struct fid_av* av, const char* node, size_t nodecnt, const char* service,
                   size_t svccnt, fi_addr_t* fi_addr, uint64_t flags, void* context);
  int (*remove)(struct fid_av* av, fi_addr_t* fi_addr, size_t count, uint64_t flags);
  int (*lookup)(struct fid_av* av, fi_addr_t fi_addr, void* addr, size_t* addrlen);
  const char* (*straddr)(struct fid_av* av, const void* addr, char* buf, size_t* len);
  int (*av_set)(struct fid_av* av, struct fi_av_set_attr* attr, struct fid_av_set** av_set,
                void* context);
  int (*insert_auth_key)(struct fid_av* av, const void* auth_key, size_t auth_key_size,
                         fi_addr_t* fi_addr, uint64_t flags);
  int (*lookup_auth_key)(struct fid_av* av, fi_addr_t fi_addr, void* auth_key,
                         size_t* auth_key_size);
  int (*set_user_id)(struct fid_av* av, fi_addr_t fi_addr, fi_addr_t user_id, uint64_t flags);
  int (*lookup2)(struct fid_av* av, fi_addr_t fi_addr, void* buf, size_t* len, uint64_t flags,
                 struct fid_xpu_ctx* ctx);
};

struct fid_av {
  struct fid       fid;
  struct fi_ops_av* ops;
};

struct fid_mr {
  struct fid  fid;
  void*       mem_desc;
  uint64_t    key;
};

enum fi_hmem_iface {
  FI_HMEM_SYSTEM = 0,
  FI_HMEM_CUDA,
  FI_HMEM_ROCR,
  FI_HMEM_ZE,
  FI_HMEM_NEURON,
  FI_HMEM_SYNAPSEAI,
};

struct fi_mr_dmabuf {
  int      fd;
  uint64_t offset;
  size_t   len;
  void*    base_addr;
};

struct fi_mr_attr {
  union {
    const struct iovec*       mr_iov;
    const struct fi_mr_dmabuf* dmabuf;
  };
  size_t            iov_count;
  uint64_t          access;
  uint64_t          offset;
  uint64_t          requested_key;
  void*             context;
  size_t            auth_key_size;
  uint8_t*          auth_key;
  enum fi_hmem_iface iface;
  union {
    uint64_t reserved;
    int      cuda;
    int      ze;
    int      neuron;
    int      synapseai;
    int      rocr;
  } device;
  void*          hmem_data;
  size_t         page_size;
  const struct fid_mr* base_mr;
  size_t         sub_mr_cnt;
};

struct fi_mr_modify {
  uint64_t         flags;
  struct fi_mr_attr attr;
};

struct fi_mr_raw_attr {
  uint64_t  flags;
  uint64_t* base_addr;
  uint8_t*  raw_key;
  size_t*   key_size;
};

struct fi_mr_map_raw {
  uint64_t  flags;
  uint64_t  base_addr;
  uint8_t*  raw_key;
  size_t    key_size;
  uint64_t* key;
};

#define FI_COLLECTIVE_OFFSET 256

enum fi_datatype {
  FI_INT8,
  FI_UINT8,
  FI_INT16,
  FI_UINT16,
  FI_INT32,
  FI_UINT32,
  FI_INT64,
  FI_UINT64,
  FI_FLOAT,
  FI_DOUBLE,
  FI_FLOAT_COMPLEX,
  FI_DOUBLE_COMPLEX,
  FI_LONG_DOUBLE,
  FI_LONG_DOUBLE_COMPLEX,
  FI_INT128,
  FI_UINT128,
  FI_FLOAT16,
  FI_BFLOAT16,
  FI_FLOAT8_E4M3,
  FI_FLOAT8_E5M2,
  FI_VOID = FI_COLLECTIVE_OFFSET,
};

enum fi_op {
  FI_MIN,
  FI_MAX,
  FI_SUM,
  FI_PROD,
  FI_LOR,
  FI_LAND,
  FI_BOR,
  FI_BAND,
  FI_LXOR,
  FI_BXOR,
  FI_ATOMIC_READ,
  FI_ATOMIC_WRITE,
  FI_CSWAP,
  FI_CSWAP_NE,
  FI_CSWAP_LE,
  FI_CSWAP_LT,
  FI_CSWAP_GE,
  FI_CSWAP_GT,
  FI_MSWAP,
  FI_DIFF,
  FI_NOOP = FI_COLLECTIVE_OFFSET,
};

struct fi_ops_mr {
  size_t size;
  int (*reg)(struct fid* fid, const void* buf, size_t len, uint64_t access, uint64_t offset,
             uint64_t requested_key, uint64_t flags, struct fid_mr** mr, void* context);
  int (*regv)(struct fid* fid, const struct iovec* iov, size_t count, uint64_t access,
              uint64_t offset, uint64_t requested_key, uint64_t flags, struct fid_mr** mr,
              void* context);
  int (*regattr)(struct fid* fid, const struct fi_mr_attr* attr, uint64_t flags,
                 struct fid_mr** mr);
};

struct fi_atomic_attr;
struct fi_cq_attr;
struct fi_cntr_attr;
struct fi_collective_attr;
struct fi_xpu_attr;
struct fid_cntr;
struct fid_poll;
struct fi_poll_attr;
enum fi_collective_op {
  FI_BARRIER,
  FI_BROADCAST,
  FI_ALLTOALL,
  FI_ALLREDUCE,
  FI_ALLGATHER,
  FI_REDUCE_SCATTER,
  FI_REDUCE,
  FI_SCATTER,
  FI_GATHER,
};

struct fi_ops_domain {
  size_t size;
  int (*av_open)(struct fid_domain* domain, struct fi_av_attr* attr, struct fid_av** av,
                 void* context);
  int (*cq_open)(struct fid_domain* domain, struct fi_cq_attr* attr, struct fid_cq** cq,
                 void* context);
  int (*endpoint)(struct fid_domain* domain, struct fi_info* info, struct fid_ep** ep,
                  void* context);
  int (*scalable_ep)(struct fid_domain* domain, struct fi_info* info, struct fid_ep** sep,
                     void* context);
  int (*cntr_open)(struct fid_domain* domain, struct fi_cntr_attr* attr, struct fid_cntr** cntr,
                   void* context);
  int (*poll_open)(struct fid_domain* domain, struct fi_poll_attr* attr, struct fid_poll** pollset);
  int (*stx_ctx)(struct fid_domain* domain, struct fi_tx_attr* attr, struct fid_stx** stx,
                 void* context);
  int (*srx_ctx)(struct fid_domain* domain, struct fi_rx_attr* attr, struct fid_ep** rx_ep,
                 void* context);
  int (*query_atomic)(struct fid_domain* domain, enum fi_datatype datatype, enum fi_op op,
                      struct fi_atomic_attr* attr, uint64_t flags);
  int (*query_collective)(struct fid_domain* domain, enum fi_collective_op coll,
                          struct fi_collective_attr* attr, uint64_t flags);
  int (*endpoint2)(struct fid_domain* domain, struct fi_info* info, struct fid_ep** ep,
                   uint64_t flags, void* context);
  int (*xpu_ctx)(struct fid_domain* domain, struct fi_xpu_attr* attr, struct fid_xpu_ctx** ctx,
                 void* context);
};

struct fid_domain {
  struct fid          fid;
  struct fi_ops_domain* ops;
  struct fi_ops_mr*   mr;
};

/* Domain ops static inlines */
static inline int fi_domain(struct fid_fabric* fabric, struct fi_info* info,
                             struct fid_domain** domain, void* context) {
  return fabric->ops->domain(fabric, info, domain, context);
}

static inline int fi_av_open(struct fid_domain* domain, struct fi_av_attr* attr,
                              struct fid_av** av, void* context) {
  return domain->ops->av_open(domain, attr, av, context);
}

static inline int fi_cq_open(struct fid_domain* domain, struct fi_cq_attr* attr,
                              struct fid_cq** cq, void* context) {
  return domain->ops->cq_open(domain, attr, cq, context);
}

static inline int fi_endpoint(struct fid_domain* domain, struct fi_info* info,
                               struct fid_ep** ep, void* context) {
  return domain->ops->endpoint(domain, info, ep, context);
}

static inline int fi_mr_reg(struct fid_domain* domain, const void* buf, size_t len,
                             uint64_t acs, uint64_t offset, uint64_t requested_key,
                             uint64_t flags, struct fid_mr** mr, void* context) {
  return domain->mr->reg(&domain->fid, buf, len, acs, offset, requested_key, flags, mr, context);
}

static inline int fi_mr_regattr(struct fid_domain* domain, const struct fi_mr_attr* attr,
                                 uint64_t flags, struct fid_mr** mr) {
  return domain->mr->regattr(&domain->fid, attr, flags, mr);
}

static inline void* fi_mr_desc(struct fid_mr* mr) { return mr->mem_desc; }

static inline uint64_t fi_mr_key(struct fid_mr* mr) { return mr->key; }

static inline int fi_mr_bind(struct fid_mr* mr, struct fid* bfid, uint64_t flags) {
  return mr->fid.ops->bind(&mr->fid, bfid, flags);
}

static inline int fi_mr_enable(struct fid_mr* mr) {
  return mr->fid.ops->control(&mr->fid, FI_ENABLE, (void*)0);
}

static inline int fi_av_insert(struct fid_av* av, const void* addr, size_t count,
                                fi_addr_t* fi_addr, uint64_t flags, void* context) {
  return av->ops->insert(av, addr, count, fi_addr, flags, context);
}

/* =========================================================================
 * fi_eq.h subset: wait objects, CQ types
 * ========================================================================= */

enum fi_wait_obj {
  FI_WAIT_NONE,
  FI_WAIT_UNSPEC,
  FI_WAIT_SET,
  FI_WAIT_FD,
  FI_WAIT_MUTEX_COND,
  FI_WAIT_YIELD,
  FI_WAIT_POLLFD,
};

enum fi_cq_format {
  FI_CQ_FORMAT_UNSPEC,
  FI_CQ_FORMAT_CONTEXT,
  FI_CQ_FORMAT_MSG,
  FI_CQ_FORMAT_DATA,
  FI_CQ_FORMAT_TAGGED,
};

struct fi_cq_entry {
  void* op_context;
};

struct fi_cq_msg_entry {
  void*    op_context;
  uint64_t flags;
  size_t   len;
};

struct fi_cq_data_entry {
  void*    op_context;
  uint64_t flags;
  size_t   len;
  void*    buf;
  uint64_t data;
};

struct fi_cq_tagged_entry {
  void*    op_context;
  uint64_t flags;
  size_t   len;
  void*    buf;
  uint64_t data;
  uint64_t tag;
};

struct fi_cq_err_entry {
  void*     op_context;
  uint64_t  flags;
  size_t    len;
  void*     buf;
  uint64_t  data;
  uint64_t  tag;
  size_t    olen;
  int       err;
  int       prov_errno;
  void*     err_data;
  size_t    err_data_size;
  fi_addr_t src_addr;
};

enum fi_cq_wait_cond { FI_CQ_COND_NONE, FI_CQ_COND_THRESHOLD };

struct fid_xpu_cq;

struct fi_cq_attr {
  size_t              size;
  uint64_t            flags;
  enum fi_cq_format   format;
  enum fi_wait_obj    wait_obj;
  int                 signaling_vector;
  enum fi_cq_wait_cond wait_cond;
  struct fid_wait*    wait_set;
  struct fid_xpu_ctx* xpu_ctx;
};

struct fi_ops_cq {
  size_t size;
  ssize_t (*read)(struct fid_cq* cq, void* buf, size_t count);
  ssize_t (*readfrom)(struct fid_cq* cq, void* buf, size_t count, fi_addr_t* src_addr);
  ssize_t (*readerr)(struct fid_cq* cq, struct fi_cq_err_entry* buf, uint64_t flags);
  ssize_t (*sread)(struct fid_cq* cq, void* buf, size_t count, const void* cond, int timeout);
  ssize_t (*sreadfrom)(struct fid_cq* cq, void* buf, size_t count, fi_addr_t* src_addr,
                       const void* cond, int timeout);
  int (*signal)(struct fid_cq* cq);
  const char* (*strerror)(struct fid_cq* cq, int prov_errno, const void* err_data, char* buf,
                           size_t len);
  int (*export_xpu)(struct fid_cq* cq, uint64_t flags, struct fid_xpu_cq* xpu_cq);
};

struct fid_cq {
  struct fid       fid;
  struct fi_ops_cq* ops;
};

static inline ssize_t fi_cq_read(struct fid_cq* cq, void* buf, size_t count) {
  return cq->ops->read(cq, buf, count);
}

static inline ssize_t fi_cq_readerr(struct fid_cq* cq, struct fi_cq_err_entry* buf,
                                     uint64_t flags) {
  if (buf)
    buf->src_addr = FI_ADDR_NOTAVAIL;
  return cq->ops->readerr(cq, buf, flags);
}

/* =========================================================================
 * fi_endpoint.h subset
 * ========================================================================= */

enum {
  FI_OPT_ENDPOINT = 0
};
enum {
  FI_OPT_MIN_MULTI_RECV = 0,
  FI_OPT_CM_DATA_SIZE,
  FI_OPT_BUFFERED_MIN,
  FI_OPT_BUFFERED_LIMIT,
  FI_OPT_SEND_BUF_SIZE,
  FI_OPT_RECV_BUF_SIZE,
  FI_OPT_TX_SIZE,
  FI_OPT_RX_SIZE,
  FI_OPT_FI_HMEM_P2P,
  FI_OPT_XPU_TRIGGER,
  FI_OPT_CUDA_API_PERMITTED,
  FI_OPT_SHARED_MEMORY_PERMITTED,
  FI_OPT_MAX_MSG_SIZE,
  FI_OPT_MAX_TAGGED_SIZE,
  FI_OPT_MAX_RMA_SIZE,
  FI_OPT_MAX_ATOMIC_SIZE,
  FI_OPT_INJECT_MSG_SIZE,
  FI_OPT_INJECT_TAGGED_SIZE,
  FI_OPT_INJECT_RMA_SIZE,
  FI_OPT_INJECT_ATOMIC_SIZE,
  FI_OPT_FIREWALL_ADDR,
};
enum {
  FI_HMEM_P2P_ENABLED   = 0,
  FI_HMEM_P2P_REQUIRED,
  FI_HMEM_P2P_PREFERRED,
  FI_HMEM_P2P_DISABLED,
};

struct fi_msg {
  const struct iovec* msg_iov;
  void**              desc;
  size_t              iov_count;
  fi_addr_t           addr;
  void*               context;
  uint64_t            data;
};

struct fi_ops_ep {
  size_t size;
  ssize_t (*cancel)(fid_t fid, void* context);
  int (*getopt)(fid_t fid, int level, int optname, void* optval, size_t* optlen);
  int (*setopt)(fid_t fid, int level, int optname, const void* optval, size_t optlen);
  int (*tx_ctx)(struct fid_ep* sep, int index, struct fi_tx_attr* attr, struct fid_ep** tx_ep,
                void* context);
  int (*rx_ctx)(struct fid_ep* sep, int index, struct fi_rx_attr* attr, struct fid_ep** rx_ep,
                void* context);
  ssize_t (*rx_size_left)(struct fid_ep* ep);
  ssize_t (*tx_size_left)(struct fid_ep* ep);
  int (*export_xpu)(struct fid_ep* ep, uint64_t flags, struct fid_xpu_ep* xpu_ep);
};

struct fi_ops_msg {
  size_t size;
  ssize_t (*recv)(struct fid_ep* ep, void* buf, size_t len, void* desc, fi_addr_t src_addr,
                  void* context);
  ssize_t (*recvv)(struct fid_ep* ep, const struct iovec* iov, void** desc, size_t count,
                   fi_addr_t src_addr, void* context);
  ssize_t (*recvmsg)(struct fid_ep* ep, const struct fi_msg* msg, uint64_t flags);
  ssize_t (*send)(struct fid_ep* ep, const void* buf, size_t len, void* desc,
                  fi_addr_t dest_addr, void* context);
  ssize_t (*sendv)(struct fid_ep* ep, const struct iovec* iov, void** desc, size_t count,
                   fi_addr_t dest_addr, void* context);
  ssize_t (*sendmsg)(struct fid_ep* ep, const struct fi_msg* msg, uint64_t flags);
  ssize_t (*inject)(struct fid_ep* ep, const void* buf, size_t len, fi_addr_t dest_addr);
  ssize_t (*senddata)(struct fid_ep* ep, const void* buf, size_t len, void* desc, uint64_t data,
                      fi_addr_t dest_addr, void* context);
  ssize_t (*injectdata)(struct fid_ep* ep, const void* buf, size_t len, uint64_t data,
                        fi_addr_t dest_addr);
};

/* =========================================================================
 * fi_rma.h subset
 * ========================================================================= */

struct fi_rma_iov {
  uint64_t addr;
  size_t   len;
  uint64_t key;
};

struct fi_rma_ioc {
  uint64_t addr;
  size_t   count;
  uint64_t key;
};

struct fi_msg_rma {
  const struct iovec*       msg_iov;
  void**                    desc;
  size_t                    iov_count;
  fi_addr_t                 addr;
  const struct fi_rma_iov*  rma_iov;
  size_t                    rma_iov_count;
  void*                     context;
  uint64_t                  data;
};

struct fi_ops_rma {
  size_t size;
  ssize_t (*read)(struct fid_ep* ep, void* buf, size_t len, void* desc, fi_addr_t src_addr,
                  uint64_t addr, uint64_t key, void* context);
  ssize_t (*readv)(struct fid_ep* ep, const struct iovec* iov, void** desc, size_t count,
                   fi_addr_t src_addr, uint64_t addr, uint64_t key, void* context);
  ssize_t (*readmsg)(struct fid_ep* ep, const struct fi_msg_rma* msg, uint64_t flags);
  ssize_t (*write)(struct fid_ep* ep, const void* buf, size_t len, void* desc,
                   fi_addr_t dest_addr, uint64_t addr, uint64_t key, void* context);
  ssize_t (*writev)(struct fid_ep* ep, const struct iovec* iov, void** desc, size_t count,
                    fi_addr_t dest_addr, uint64_t addr, uint64_t key, void* context);
  ssize_t (*writemsg)(struct fid_ep* ep, const struct fi_msg_rma* msg, uint64_t flags);
  ssize_t (*inject)(struct fid_ep* ep, const void* buf, size_t len, fi_addr_t dest_addr,
                    uint64_t addr, uint64_t key);
  ssize_t (*writedata)(struct fid_ep* ep, const void* buf, size_t len, void* desc, uint64_t data,
                       fi_addr_t dest_addr, uint64_t addr, uint64_t key, void* context);
  ssize_t (*injectdata)(struct fid_ep* ep, const void* buf, size_t len, uint64_t data,
                        fi_addr_t dest_addr, uint64_t addr, uint64_t key);
};

/* =========================================================================
 * fi_tagged.h subset
 * ========================================================================= */

struct fi_msg_tagged {
  const struct iovec* msg_iov;
  void**              desc;
  size_t              iov_count;
  fi_addr_t           addr;
  uint64_t            tag;
  uint64_t            ignore;
  void*               context;
  uint64_t            data;
};

struct fi_ops_tagged {
  size_t size;
  ssize_t (*recv)(struct fid_ep* ep, void* buf, size_t len, void* desc, fi_addr_t src_addr,
                  uint64_t tag, uint64_t ignore, void* context);
  ssize_t (*recvv)(struct fid_ep* ep, const struct iovec* iov, void** desc, size_t count,
                   fi_addr_t src_addr, uint64_t tag, uint64_t ignore, void* context);
  ssize_t (*recvmsg)(struct fid_ep* ep, const struct fi_msg_tagged* msg, uint64_t flags);
  ssize_t (*send)(struct fid_ep* ep, const void* buf, size_t len, void* desc,
                  fi_addr_t dest_addr, uint64_t tag, void* context);
  ssize_t (*sendv)(struct fid_ep* ep, const struct iovec* iov, void** desc, size_t count,
                   fi_addr_t dest_addr, uint64_t tag, void* context);
  ssize_t (*sendmsg)(struct fid_ep* ep, const struct fi_msg_tagged* msg, uint64_t flags);
  ssize_t (*inject)(struct fid_ep* ep, const void* buf, size_t len, fi_addr_t dest_addr,
                    uint64_t tag);
  ssize_t (*senddata)(struct fid_ep* ep, const void* buf, size_t len, void* desc, uint64_t data,
                      fi_addr_t dest_addr, uint64_t tag, void* context);
  ssize_t (*injectdata)(struct fid_ep* ep, const void* buf, size_t len, uint64_t data,
                        fi_addr_t dest_addr, uint64_t tag);
};

/* =========================================================================
 * fi_atomic.h subset
 * ========================================================================= */

struct fi_ioc {
  void*  addr;
  size_t count;
};

struct fi_atomic_attr {
  size_t count;
  size_t size;
};

struct fi_msg_atomic {
  const struct fi_ioc*    msg_iov;
  void**                  desc;
  size_t                  iov_count;
  fi_addr_t               addr;
  const struct fi_rma_ioc* rma_iov;
  size_t                  rma_iov_count;
  enum fi_datatype        datatype;
  enum fi_op              op;
  void*                   context;
  uint64_t                data;
};

struct fi_ops_atomic {
  size_t size;
  ssize_t (*write)(struct fid_ep* ep, const void* buf, size_t count, void* desc,
                   fi_addr_t dest_addr, uint64_t addr, uint64_t key, enum fi_datatype datatype,
                   enum fi_op op, void* context);
  ssize_t (*writev)(struct fid_ep* ep, const struct fi_ioc* iov, void** desc, size_t count,
                    fi_addr_t dest_addr, uint64_t addr, uint64_t key, enum fi_datatype datatype,
                    enum fi_op op, void* context);
  ssize_t (*writemsg)(struct fid_ep* ep, const struct fi_msg_atomic* msg, uint64_t flags);
  ssize_t (*inject)(struct fid_ep* ep, const void* buf, size_t count, fi_addr_t dest_addr,
                    uint64_t addr, uint64_t key, enum fi_datatype datatype, enum fi_op op);
  ssize_t (*readwrite)(struct fid_ep* ep, const void* buf, size_t count, void* desc,
                       void* result, void* result_desc, fi_addr_t dest_addr, uint64_t addr,
                       uint64_t key, enum fi_datatype datatype, enum fi_op op, void* context);
  ssize_t (*readwritev)(struct fid_ep* ep, const struct fi_ioc* iov, void** desc, size_t count,
                        struct fi_ioc* resultv, void** result_desc, size_t result_count,
                        fi_addr_t dest_addr, uint64_t addr, uint64_t key,
                        enum fi_datatype datatype, enum fi_op op, void* context);
  ssize_t (*readwritemsg)(struct fid_ep* ep, const struct fi_msg_atomic* msg,
                          struct fi_ioc* resultv, void** result_desc, size_t result_count,
                          uint64_t flags);
  ssize_t (*compwrite)(struct fid_ep* ep, const void* buf, size_t count, void* desc,
                       const void* compare, void* compare_desc, void* result, void* result_desc,
                       fi_addr_t dest_addr, uint64_t addr, uint64_t key,
                       enum fi_datatype datatype, enum fi_op op, void* context);
  ssize_t (*compwritev)(struct fid_ep* ep, const struct fi_ioc* iov, void** desc, size_t count,
                        const struct fi_ioc* comparev, void** compare_desc, size_t compare_count,
                        struct fi_ioc* resultv, void** result_desc, size_t result_count,
                        fi_addr_t dest_addr, uint64_t addr, uint64_t key,
                        enum fi_datatype datatype, enum fi_op op, void* context);
  ssize_t (*compwritemsg)(struct fid_ep* ep, const struct fi_msg_atomic* msg,
                          const struct fi_ioc* comparev, void** compare_desc,
                          size_t compare_count, struct fi_ioc* resultv, void** result_desc,
                          size_t result_count, uint64_t flags);
  int (*writevalid)(struct fid_ep* ep, enum fi_datatype datatype, enum fi_op op, size_t* count);
  int (*readwritevalid)(struct fid_ep* ep, enum fi_datatype datatype, enum fi_op op, size_t* count);
  int (*compwritevalid)(struct fid_ep* ep, enum fi_datatype datatype, enum fi_op op, size_t* count);
};

/* =========================================================================
 * fi_cm.h subset
 * ========================================================================= */

struct fi_ops_cm {
  size_t size;
  int (*setname)(fid_t fid, void* addr, size_t addrlen);
  int (*getname)(fid_t fid, void* addr, size_t* addrlen);
  int (*getpeer)(struct fid_ep* ep, void* addr, size_t* addrlen);
  int (*connect)(struct fid_ep* ep, const void* addr, const void* param, size_t paramlen);
  int (*listen)(struct fid_pep* pep);
  int (*accept)(struct fid_ep* ep, const void* param, size_t paramlen);
  int (*reject)(struct fid_pep* pep, fid_t handle, const void* param, size_t paramlen);
  int (*shutdown)(struct fid_ep* ep, uint64_t flags);
  int (*join)(struct fid_ep* ep, const void* addr, uint64_t flags, struct fid_mc** mc,
              void* context);
};

struct fid_mc {
  struct fid fid;
  fi_addr_t  fi_addr;
};

/* =========================================================================
 * fid_ep: the central endpoint struct (must come after all ops structs)
 * ========================================================================= */

struct fi_ops_collective; /* opaque */
struct fid_xpu_ep;

struct fid_ep {
  struct fid               fid;
  struct fi_ops_ep*        ops;
  struct fi_ops_cm*        cm;
  struct fi_ops_msg*       msg;
  struct fi_ops_rma*       rma;
  struct fi_ops_tagged*    tagged;
  struct fi_ops_atomic*    atomic;
  struct fi_ops_collective* collective;
};

struct fid_pep {
  struct fid        fid;
  struct fi_ops_ep* ops;
  struct fi_ops_cm* cm;
};

struct fid_stx {
  struct fid        fid;
  struct fi_ops_ep* ops;
};

/* =========================================================================
 * fi_endpoint.h static inlines (after fid_ep is defined)
 * ========================================================================= */

static inline int fi_ep_bind(struct fid_ep* ep, struct fid* bfid, uint64_t flags) {
  return ep->fid.ops->bind(&ep->fid, bfid, flags);
}

static inline int fi_enable(struct fid_ep* ep) {
  return ep->fid.ops->control(&ep->fid, FI_ENABLE, (void*)0);
}

static inline int fi_setopt(fid_t fid, int level, int optname, const void* optval, size_t optlen) {
  struct fid_ep* ep = (struct fid_ep*)fid;
  return ep->ops->setopt(fid, level, optname, optval, optlen);
}

static inline int fi_getname(fid_t fid, void* addr, size_t* addrlen) {
  struct fid_ep* ep = (struct fid_ep*)fid;
  return ep->cm->getname(fid, addr, addrlen);
}

/* =========================================================================
 * fi_rma.h static inlines (after fid_ep is defined)
 * ========================================================================= */

static inline ssize_t fi_read(struct fid_ep* ep, void* buf, size_t len, void* desc,
                               fi_addr_t src_addr, uint64_t addr, uint64_t key, void* context) {
  return ep->rma->read(ep, buf, len, desc, src_addr, addr, key, context);
}

static inline ssize_t fi_write(struct fid_ep* ep, const void* buf, size_t len, void* desc,
                                fi_addr_t dest_addr, uint64_t addr, uint64_t key, void* context) {
  return ep->rma->write(ep, buf, len, desc, dest_addr, addr, key, context);
}

static inline ssize_t fi_inject_write(struct fid_ep* ep, const void* buf, size_t len,
                                       fi_addr_t dest_addr, uint64_t addr, uint64_t key) {
  return ep->rma->inject(ep, buf, len, dest_addr, addr, key);
}

/* =========================================================================
 * fi_tagged.h static inlines (after fid_ep is defined)
 * ========================================================================= */

static inline ssize_t fi_tsend(struct fid_ep* ep, const void* buf, size_t len, void* desc,
                                fi_addr_t dest_addr, uint64_t tag, void* context) {
  return ep->tagged->send(ep, buf, len, desc, dest_addr, tag, context);
}

static inline ssize_t fi_trecv(struct fid_ep* ep, void* buf, size_t len, void* desc,
                                fi_addr_t src_addr, uint64_t tag, uint64_t ignore, void* context) {
  return ep->tagged->recv(ep, buf, len, desc, src_addr, tag, ignore, context);
}

/* =========================================================================
 * fi_atomic.h static inlines (after fid_ep is defined)
 * ========================================================================= */

static inline ssize_t fi_fetch_atomic(struct fid_ep* ep, const void* buf, size_t count,
                                       void* desc, void* result, void* result_desc,
                                       fi_addr_t dest_addr, uint64_t addr, uint64_t key,
                                       enum fi_datatype datatype, enum fi_op op, void* context) {
  return ep->atomic->readwrite(ep, buf, count, desc, result, result_desc, dest_addr, addr, key,
                               datatype, op, context);
}

static inline ssize_t fi_compare_atomic(struct fid_ep* ep, const void* buf, size_t count,
                                         void* desc, const void* compare, void* compare_desc,
                                         void* result, void* result_desc, fi_addr_t dest_addr,
                                         uint64_t addr, uint64_t key, enum fi_datatype datatype,
                                         enum fi_op op, void* context) {
  return ep->atomic->compwrite(ep, buf, count, desc, compare, compare_desc, result, result_desc,
                               dest_addr, addr, key, datatype, op, context);
}

#ifdef __cplusplus
}
#endif

#endif /* LIBRARY_SRC_REVERSE_OFFLOAD_OFI_OFI_CORE_HPP_ */
