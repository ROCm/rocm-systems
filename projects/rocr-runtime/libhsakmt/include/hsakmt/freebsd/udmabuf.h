/* SPDX-License-Identifier: GPL-2.0 WITH Linux-syscall-note
 *
 * Derived from Linux kernel:
 * include/uapi/linux/udmabuf.h
 * Upstream version/commit: <fbb0de795078190a9834b3409e4b009cfb18a6d4>
 *
 * Modified by Advanced Micro Devices, Inc. on < 2025-July-18>
 * - Changed the include guard for thunk integration.
 *
 * FreeBSD copy of include/hsakmt/linux/udmabuf.h: identical layout, with the
 * __u32/__u64 types and _IOW() taken from the vendored drm.h (which pulls in
 * <sys/ioccom.h>) instead of Linux UAPI headers.  Keep it in sync.
 */
#ifndef _THUNK_UDMABUF_H
#define _THUNK_UDMABUF_H

#include "hsakmt/drm/drm.h"

#define UDMABUF_FLAGS_CLOEXEC   0x01

struct udmabuf_create {
        __u32 memfd;
        __u32 flags;
        __u64 offset;
        __u64 size;
};

struct udmabuf_create_item {
        __u32 memfd;
        __u32 __pad;
        __u64 offset;
        __u64 size;
};

struct udmabuf_create_list {
        __u32 flags;
        __u32 count;
        struct udmabuf_create_item list[];
};

#define UDMABUF_CREATE       _IOW('u', 0x42, struct udmabuf_create)
#define UDMABUF_CREATE_LIST  _IOW('u', 0x43, struct udmabuf_create_list)

#endif /* _THUNK_UDMABUF_H */
