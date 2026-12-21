// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <linux/fs.h>
#include <sys/ioctl.h>

// Linux 6.11 added this ioctl. Use the published prefix of its UAPI when
// compiling against older headers; older running kernels use the maps parser.
#ifndef PROCMAP_QUERY
struct procmap_query {
  uint64_t size, query_flags, query_addr;
  uint64_t vma_start, vma_end, vma_flags, vma_page_size, vma_offset, inode;
  uint32_t dev_major, dev_minor, vma_name_size, build_id_size;
  uint64_t vma_name_addr, build_id_addr;
};
#define PROCMAP_QUERY _IOWR('f', 17, struct procmap_query)
constexpr uint64_t PROCMAP_QUERY_VMA_READABLE = 1;
constexpr uint64_t PROCMAP_QUERY_VMA_WRITABLE = 2;
constexpr uint64_t PROCMAP_QUERY_VMA_EXECUTABLE = 4;
constexpr uint64_t PROCMAP_QUERY_VMA_SHARED = 8;
constexpr uint64_t PROCMAP_QUERY_COVERING_OR_NEXT_VMA = 16;
#endif
