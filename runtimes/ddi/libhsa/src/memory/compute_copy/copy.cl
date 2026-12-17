// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Use full vector accesses only when both pointers have the required
// alignment. Keep the extent and all strided indices wide for large copies.
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void copy_bytes(__global uchar* destination,
                         __global const uchar* source, ulong size, uint stride) {
  ulong first = (ulong)__builtin_amdgcn_workgroup_id_x() * 64
      + __builtin_amdgcn_workitem_id_x();
  if ((((ulong)destination | (ulong)source) & 15) == 0) {
    __global uint4* dst = (__global uint4*)destination;
    __global const uint4* src = (__global const uint4*)source;
    ulong vectors = size / sizeof(uint4);
    for (ulong index = first; index < vectors; index += stride)
      dst[index] = src[index];

    if (first < size % sizeof(uint4)) {
      ulong tail = vectors * sizeof(uint4) + first;
      destination[tail] = source[tail];
    }
    return;
  }
  for (ulong index = first; index < size; index += stride)
    destination[index] = source[index];
}

__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void fill_words(__global uint* destination, uint value, ulong count, uint stride) {
  ulong first = (ulong)__builtin_amdgcn_workgroup_id_x() * 64
      + __builtin_amdgcn_workitem_id_x();
  for (ulong index = first; index < count; index += stride)
    destination[index] = value;
}
