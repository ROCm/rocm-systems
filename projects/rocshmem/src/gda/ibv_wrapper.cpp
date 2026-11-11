/******************************************************************************
 * Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to
 * deal in the Software without restriction, including without limitation the
 * rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
 * sell copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 *****************************************************************************/

#include "ibv_wrapper.hpp"
#include "envvar.hpp"
#include "log.hpp"
#include "util.hpp"
#include "memory/default_allocator.hpp"

#include "rocshmem/rocshmem.hpp"
#include <dlfcn.h>
#include <sys/utsname.h>
#include <cstring>
#include <unistd.h> // close(fd)

namespace rocshmem {

IBVWrapper ibv;

IBVWrapper::IBVWrapper() {
  int err;

  ibv_handle = dlopen("libibverbs.so.1", RTLD_NOW);
  if (!ibv_handle) {
    LOG_WARN("Could not open libibverbs. Disabled.");
    return;
  }

  err = init_function_table();
  if (err != ROCSHMEM_SUCCESS) {
    LOG_WARN("Could not construct InfiniBand Verbs function table. Disabled.");
    return;
  }

  init_dmabuf_support_flag();

  is_initialized = true;
}

IBVWrapper::~IBVWrapper() {
  is_initialized = false;
  if (ibv_handle != nullptr) {
    dlclose(ibv_handle);
  }
}

/* Returns 1 if the running kernel version is >= major.minor, 0 otherwise,
 * or -1 if the version cannot be determined. */
static int kernel_version_at_least(int major, int minor) {
  struct utsname u;
  int kmajor, kminor;

  if (uname(&u) == -1) {
    return -1;
  }
  if (sscanf(u.release, "%d.%d", &kmajor, &kminor) != 2) {
    return -1;
  }
  return (kmajor > major) || ((kmajor == major) && (kminor >= minor));
}

/* Scan fp for two substrings; an empty needle matches immediately (skip). */
static int file_contains_dmabuf_support(FILE *fp, const char *needle1,
                                        const char *needle2) {
  int found1 = (needle1[0] == '\0') ? 1 : 0;
  int found2 = (needle2[0] == '\0') ? 1 : 0;
  char buf[256];

  while (fgets(buf, sizeof(buf), fp) != NULL) {
    if (!found1 && strstr(buf, needle1) != NULL) {
      found1 = 1;
    }
    if (!found2 && strstr(buf, needle2) != NULL) {
      found2 = 1;
    }
    if (found1 && found2) {
      return 1;
    }
  }
  return 0;
}

static FILE *load_kernel_config_file(const char *release) {
  const char *fmts[] = {
      "/boot/config-%s",
      "/usr/src/linux-%s/.config",
      "/usr/lib/modules/%s/config",
      "/usr/lib/kernel/config-%s",
      "/usr/src/linux-headers-%s/.config",
      "/lib/modules/%s/build/.config",
      "/usr/lib/ostree-boot/config-%s",
  };
  char path[256];
  FILE *fp;

  for (size_t i = 0; i < sizeof(fmts) / sizeof(fmts[0]); ++i) {
    snprintf(path, sizeof(path), fmts[i], release);
    fp = fopen(path, "r");
    if (fp != NULL) {
      LOG_TRACE("reading kernel config from %s", path);
      return fp;
    }
    LOG_TRACE("could not open kernel conf file %s", path);
  }
  return NULL;
}

static int kernel_config_supports_dmabuf(const char *release) {
  /* CONFIG_DMABUF_MOVE_NOTIFY was removed in kernel 6.19 (always implicitly
   * enabled). Pass "" so strstr() matches immediately, skipping that check. */
  const char *opt1 = (kernel_version_at_least(6, 19) == 1)
                         ? "" : "CONFIG_DMABUF_MOVE_NOTIFY=y";
  const char *opt2 = "CONFIG_PCI_P2PDMA=y";
  FILE *fp;
  int supported;

  fp = load_kernel_config_file(release);
  if (fp == NULL) {
    return 0;
  }
  supported = file_contains_dmabuf_support(fp, opt1, opt2);
  fclose(fp);
  return supported;
}

static int kernel_symbols_support_dmabuf() {
  /* dma_buf_move_notify is always present from kernel 6.19 onwards. */
  const char *sym1 = (kernel_version_at_least(6, 19) == 1)
                         ? "" : "dma_buf_move_notify";
  const char *sym2 = "pci_p2pdma";
  FILE *fp;
  int supported;

  fp = fopen("/proc/kallsyms", "r");
  if (fp == NULL) {
    LOG_TRACE("no /proc/kallsyms file found");
    return 0;
  }
  supported = file_contains_dmabuf_support(fp, sym1, sym2);
  fclose(fp);
  return supported;
}

void IBVWrapper::init_dmabuf_support_flag() {
  struct utsname u;

  if (false == envvar::gda::enable_dmabuf) {
    dmabuf_is_supported = 0;
    return;
  }

  if (ibv.reg_dmabuf_mr == NULL) {
    LOG_TRACE("ibv_reg_dmabuf_mr not present in verbs library");
    dmabuf_is_supported = 0;
    return;
  }

  if (uname(&u) == -1) {
    LOG_TRACE("could not get kernel name");
    dmabuf_is_supported = 0;
    return;
  }

  if (kernel_config_supports_dmabuf(u.release)) {
    dmabuf_is_supported = 1;
    return;
  }

  LOG_TRACE("no kernel conf file found or no dmabuf support found, "
            "trying /proc/kallsyms fallback");
  dmabuf_is_supported = kernel_symbols_support_dmabuf();
}

int IBVWrapper::is_dmabuf_supported() {
  return dmabuf_is_supported;
}

int IBVWrapper::init_function_table() {
  DLSYM_HELPER(ibv, ibv_, ibv_handle, get_device_list);
  DLSYM_HELPER(ibv, ibv_, ibv_handle, free_device_list);
  DLSYM_HELPER(ibv, ibv_, ibv_handle, open_device);
  DLSYM_HELPER(ibv, ibv_, ibv_handle, close_device);
  DLSYM_HELPER(ibv, ibv_, ibv_handle, get_device_name);
  DLSYM_HELPER(ibv, ibv_, ibv_handle, query_device);
  DLSYM_HELPER(ibv, ibv_, ibv_handle, query_port);
  DLSYM_HELPER(ibv, ibv_, ibv_handle, query_gid);
  DLSYM_HELPER(ibv, _ibv_, ibv_handle, query_gid_table); // This is not a typo
  DLSYM_HELPER(ibv, ibv_, ibv_handle, alloc_pd);
  DLSYM_HELPER(ibv, ibv_, ibv_handle, dealloc_pd);
  DLSYM_HELPER(ibv, ibv_, ibv_handle, reg_mr);
  DLSYM_OPT_HELPER(ibv, ibv_, ibv_handle, reg_dmabuf_mr);
  DLSYM_HELPER(ibv, ibv_, ibv_handle, reg_mr_iova2);
  DLSYM_HELPER(ibv, ibv_, ibv_handle, dereg_mr);
  DLSYM_HELPER(ibv, ibv_, ibv_handle, destroy_cq);
  DLSYM_HELPER(ibv, ibv_, ibv_handle, create_qp);
  DLSYM_HELPER(ibv, ibv_, ibv_handle, modify_qp);
  DLSYM_HELPER(ibv, ibv_, ibv_handle, destroy_qp);
  DLSYM_HELPER(ibv, ibv_, ibv_handle, create_ah);
  DLSYM_HELPER(ibv, ibv_, ibv_handle, destroy_ah);
  return ROCSHMEM_SUCCESS;
}

struct ibv_device** IBVWrapper::get_device_list(int *num_devices) {
  return ibv.get_device_list(num_devices);
}

void IBVWrapper::free_device_list(struct ibv_device **list) {
  ibv.free_device_list(list);
}

struct ibv_context* IBVWrapper::open_device(struct ibv_device *device) {
  return ibv.open_device(device);

}

int IBVWrapper::close_device(struct ibv_context *context) {
  return ibv.close_device(context);
}

const char* IBVWrapper::get_device_name(struct ibv_device *device) {
  return ibv.get_device_name(device);
}

int IBVWrapper::query_device(struct ibv_context *context, struct ibv_device_attr *device_attr) {
  return ibv.query_device(context, device_attr);
}

int IBVWrapper::query_port(struct ibv_context* context, uint8_t port_num,
                           struct ibv_port_attr* port_attr) {
  // Passthrough function for ibv_query_port macro in verbs.h
  struct verbs_context *vctx = verbs_get_ctx_op(context, query_port);

  if (!vctx) {
    int rc;

    memset(port_attr, 0, sizeof(*port_attr));

    rc = ibv.query_port(context, port_num, port_attr);
    return rc;
  }

  return vctx->query_port(context, port_num, port_attr, sizeof(*port_attr));
}

ssize_t IBVWrapper::query_gid_table(struct ibv_context *context,
                                    struct ibv_gid_entry *entries,
                                    size_t max_entries, uint32_t flags) {
  // Passthrough function for ibv_query_gid_table macro in verbs.h
  return ibv.query_gid_table(context, entries, max_entries, flags, sizeof(*entries));
}

int IBVWrapper::query_gid(struct ibv_context *context, uint8_t port_num, int index,
                          union ibv_gid *gid) {
  return ibv.query_gid(context, port_num, index, gid);
}

struct ibv_pd* IBVWrapper::alloc_pd(struct ibv_context *context) {
  return ibv.alloc_pd(context);
}

struct ibv_pd * IBVWrapper::alloc_parent_domain(struct ibv_context *context,
                                                struct ibv_parent_domain_init_attr *attr) {
  // Passthrough function for ibv_alloc_parent_domain macro in verbs.h
  return ibv_alloc_parent_domain(context, attr);
}

int IBVWrapper::dealloc_pd(struct ibv_pd *pd) {
  return ibv.dealloc_pd(pd);
}

struct ibv_mr* IBVWrapper::reg_mr(struct ibv_pd* pd, void* addr, size_t length, int access, HIPAllocator *allocator) {
  hipPointerAttribute_t attr;
  bool is_device_ptr = false;

  CHECK_HIP(hipPointerGetAttributes(&attr, addr));

  is_device_ptr = attr.type == hipMemoryTypeDevice;

  if (is_dmabuf_supported() && is_device_ptr) {
    struct ibv_mr *mr;
    uint64_t offset = 0;
    int fd = 0;

    LOG_TRACE("Using ibv_reg_dmabuf_mr()");

    // Use provided allocator or fall back to default allocator
    HIPAllocator* alloc = (allocator != nullptr) ? allocator : get_default_allocator();
    hipError_t err = alloc->GetDmabufHandle(addr, length, &fd, &offset);
    if (err != hipSuccess) {
      LOG_ERROR("Failed to get dmabuf handle: %s", hipGetErrorString(err));
      return nullptr;
    }

    mr = ibv.reg_dmabuf_mr(pd, offset, length, (uint64_t) addr, fd, access);

    dmabuf_fd_map[(uintptr_t) mr] = fd;

    return mr;
  } else {
    LOG_TRACE("Using ibv_reg_mr(%p, %zd)", addr, length);

    // Passthrough function for ibv_reg_mr macro in verbs.h
    int is_access_const = __builtin_constant_p(((int)(access) & IBV_ACCESS_OPTIONAL_RANGE) == 0);

    if (is_access_const && (access & IBV_ACCESS_OPTIONAL_RANGE) == 0)
      return ibv.reg_mr(pd, addr, length, (int)access);
    else
      return ibv.reg_mr_iova2(pd, addr, length, (uintptr_t)addr, access);
  }
}

struct ibv_mr* IBVWrapper::reg_mr_iova2(struct ibv_pd *pd, void *addr, size_t length, uint64_t iova, int access) {
  return ibv.reg_mr_iova2(pd, addr, length, iova, access);
}

struct ibv_mr* IBVWrapper::reg_dmabuf_mr(struct ibv_pd *pd, uint64_t offset, size_t length, uint64_t iova, int fd, int access) {
  return ibv.reg_dmabuf_mr(pd, offset, length, iova, fd, access);
}

int IBVWrapper::dereg_mr(struct ibv_mr *mr) {
  auto it = dmabuf_fd_map.find((uintptr_t) mr);
  if (it != dmabuf_fd_map.end()) {
    close(it->second);
    dmabuf_fd_map.erase(it);
  }
  return ibv.dereg_mr(mr);
}

struct ibv_cq_ex *IBVWrapper::create_cq_ex(struct ibv_context *context,
                                           struct ibv_cq_init_attr_ex *cq_attr) {
  // Passthrough function for ibv_create_cq_ex macro in verbs.h
  return ibv_create_cq_ex(context, cq_attr);
}

struct ibv_cq* IBVWrapper::cq_ex_to_cq(struct ibv_cq_ex *cq) {
  // Passthrough function for ibv_create_cq_ex macro in verbs.h
  return ibv_cq_ex_to_cq(cq);
}

int IBVWrapper::destroy_cq(struct ibv_cq *cq) {
  return ibv.destroy_cq(cq);
}

struct ibv_qp * IBVWrapper::create_qp_ex(struct ibv_context *context,
                                         struct ibv_qp_init_attr_ex *qp_init_attr_ex) {
  // Passthrough function for ibv_create_qp_ex macro in verbs.h
  struct verbs_context *vctx;
  uint32_t mask = qp_init_attr_ex->comp_mask;

  if (mask == IBV_QP_INIT_ATTR_PD)
    return ibv.create_qp(qp_init_attr_ex->pd, (struct ibv_qp_init_attr *)qp_init_attr_ex);

  vctx = verbs_get_ctx_op(context, create_qp_ex);
  if (!vctx) {
    errno = EOPNOTSUPP;
    return NULL;
  }
  return vctx->create_qp_ex(context, qp_init_attr_ex);
}

int IBVWrapper::modify_qp(struct ibv_qp *qp, struct ibv_qp_attr *attr, int attr_mask) {
  return ibv.modify_qp(qp, attr, attr_mask);
}

int IBVWrapper::destroy_qp(struct ibv_qp *qp) {
  return ibv.destroy_qp(qp);
}

uint16_t IBVWrapper::flow_label_to_udp_sport(uint32_t fl) {
  // Passthrough function for ibv_flow_label_to_udp_sport inline function in verbs.h
  return ibv_flow_label_to_udp_sport(fl);
}

struct ibv_ah* IBVWrapper::create_ah(struct ibv_pd *pd, struct ibv_ah_attr *attr) {
  return ibv.create_ah(pd, attr);
}

int IBVWrapper::destroy_ah(struct ibv_ah *ah) {
  return ibv.destroy_ah(ah);
}

} // namespace rocshmem
