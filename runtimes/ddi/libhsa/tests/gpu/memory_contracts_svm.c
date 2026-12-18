// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Check SVM range visibility before acceptance, while dependency-blocked,
// and after retirement. Only touch bytes after the runtime commits them.
#include "memory_contracts.h"
#include <unistd.h>

typedef hsa_amd_svm_attribute_pair_t pair;

static uint64_t get(void *ptr, size_t size, hsa_amd_svm_attribute_t tag) {
  pair result = {tag, UINT64_MAX};
  CHECK(hsa_amd_svm_attributes_get(ptr, size, &result, 1));
  REQUIRE(result.attribute == tag);
  return result.value;
}

static void rejected_policy(void *ptr, size_t size) {
  pair duplicate[] = {
      {HSA_AMD_SVM_ATTRIB_PREFERRED_LOCATION, host.agent.handle},
      {HSA_AMD_SVM_ATTRIB_PREFERRED_LOCATION, device.agent.handle}};
  EXPECT(hsa_amd_svm_attributes_set(ptr, size, duplicate, COUNT(duplicate)),
         HSA_STATUS_ERROR_INCOMPATIBLE_ARGUMENTS);
  pair conflict[] = {{HSA_AMD_SVM_ATTRIB_AGENT_ACCESSIBLE, device.agent.handle},
                     {HSA_AMD_SVM_ATTRIB_AGENT_NO_ACCESS, device.agent.handle}};
  EXPECT(hsa_amd_svm_attributes_set(ptr, size, conflict, COUNT(conflict)),
         HSA_STATUS_ERROR_INCOMPATIBLE_ARGUMENTS);
  pair invalid = {HSA_AMD_SVM_ATTRIB_GLOBAL_FLAG,
                  HSA_AMD_SVM_GLOBAL_FLAG_INDETERMINATE};
  EXPECT(hsa_amd_svm_attributes_set(ptr, size, &invalid, 1),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  invalid = (pair){HSA_AMD_SVM_ATTRIB_PREFETCH_LOCATION, device.agent.handle};
  EXPECT(hsa_amd_svm_attributes_set(ptr, size, &invalid, 1),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  invalid = (pair){HSA_AMD_SVM_ATTRIB_AGENT_ACCESSIBLE, 0};
  EXPECT(hsa_amd_svm_attributes_set(ptr, size, &invalid, 1),
         HSA_STATUS_ERROR_INVALID_AGENT);
  EXPECT(hsa_amd_svm_attributes_set(ptr, 0, NULL, 0),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  EXPECT(hsa_amd_svm_attributes_get(ptr, size, NULL, 1),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  invalid = (pair){HSA_AMD_SVM_ATTRIB_AGENT_ACCESSIBLE, device.agent.handle};
  EXPECT(hsa_amd_svm_attributes_get(ptr, size, &invalid, 1),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  REQUIRE(describe(ptr).type == HSA_EXT_POINTER_TYPE_RESERVED_ADDR);
}

static void policy(unsigned char *ptr, size_t page) {
  pair choices[] = {
      {HSA_AMD_SVM_ATTRIB_GLOBAL_FLAG, HSA_AMD_SVM_GLOBAL_FLAG_FINE_GRAINED},
      {HSA_AMD_SVM_ATTRIB_PREFERRED_LOCATION, device.agent.handle},
      {HSA_AMD_SVM_ATTRIB_MIGRATION_GRANULARITY, 0},
      {HSA_AMD_SVM_ATTRIB_AGENT_ACCESSIBLE, host.agent.handle},
      {HSA_AMD_SVM_ATTRIB_AGENT_ACCESSIBLE_IN_PLACE, device.agent.handle},
      {HSA_AMD_SVM_ATTRIB_READ_ONLY, 0},
      {HSA_AMD_SVM_ATTRIB_HIVE_LOCAL, 0},
      {HSA_AMD_SVM_ATTRIB_READ_MOSTLY, 0},
      {HSA_AMD_SVM_ATTRIB_GPU_EXEC, 0}};
  CHECK(hsa_amd_svm_attributes_set(ptr + 1, page - 2, choices, COUNT(choices)));
  hsa_amd_pointer_info_t first = describe(ptr + page - 1);
  REQUIRE(first.type == HSA_EXT_POINTER_TYPE_SVM);
  REQUIRE(first.hostBaseAddress == ptr && first.sizeInBytes == page);
  REQUIRE(describe(ptr + page).type == HSA_EXT_POINTER_TYPE_RESERVED_ADDR);
  ptr[0] = 0x3c;

  pair results[] = {{HSA_AMD_SVM_ATTRIB_GLOBAL_FLAG, UINT64_MAX},
                    {HSA_AMD_SVM_ATTRIB_PREFERRED_LOCATION, UINT64_MAX},
                    {HSA_AMD_SVM_ATTRIB_MIGRATION_GRANULARITY, UINT64_MAX},
                    {HSA_AMD_SVM_ATTRIB_ACCESS_QUERY, host.agent.handle},
                    {HSA_AMD_SVM_ATTRIB_ACCESS_QUERY, device.agent.handle},
                    {HSA_AMD_SVM_ATTRIB_READ_ONLY, UINT64_MAX},
                    {HSA_AMD_SVM_ATTRIB_HIVE_LOCAL, UINT64_MAX},
                    {HSA_AMD_SVM_ATTRIB_READ_MOSTLY, UINT64_MAX},
                    {HSA_AMD_SVM_ATTRIB_GPU_EXEC, UINT64_MAX}};
  CHECK(hsa_amd_svm_attributes_get(ptr, page, results, COUNT(results)));
  for (size_t i = 0; i < COUNT(results); i++) {
    REQUIRE(results[i].attribute == choices[i].attribute);
    REQUIRE(results[i].value == choices[i].value);
  }

  // A bad final input must leave earlier output fields untouched.
  pair invalid[] = {{HSA_AMD_SVM_ATTRIB_GLOBAL_FLAG, UINT64_MAX},
                    {HSA_AMD_SVM_ATTRIB_ACCESS_QUERY, 0}};
  EXPECT(hsa_amd_svm_attributes_get(ptr, page, invalid, COUNT(invalid)),
         HSA_STATUS_ERROR_INVALID_AGENT);
  REQUIRE(invalid[0].value == UINT64_MAX);
  REQUIRE(invalid[1].attribute == HSA_AMD_SVM_ATTRIB_ACCESS_QUERY);

  pair other[] = {
      {HSA_AMD_SVM_ATTRIB_GLOBAL_FLAG, HSA_AMD_SVM_GLOBAL_FLAG_COARSE_GRAINED},
      {HSA_AMD_SVM_ATTRIB_PREFERRED_LOCATION, host.agent.handle}};
  CHECK(hsa_amd_svm_attributes_set(ptr + 2 * page, page, other, COUNT(other)));
  REQUIRE(describe(ptr + page).type == HSA_EXT_POINTER_TYPE_RESERVED_ADDR);
  CHECK(hsa_amd_svm_attributes_set(ptr + page, page, other, COUNT(other)));
  REQUIRE(describe(ptr + page).sizeInBytes == 3 * page);
  REQUIRE(get(ptr, 3 * page, HSA_AMD_SVM_ATTRIB_GLOBAL_FLAG) ==
          HSA_AMD_SVM_GLOBAL_FLAG_INDETERMINATE);
  REQUIRE(get(ptr, 3 * page, HSA_AMD_SVM_ATTRIB_PREFERRED_LOCATION) == 0);
  REQUIRE(get(ptr + page, page, HSA_AMD_SVM_ATTRIB_GLOBAL_FLAG) ==
          HSA_AMD_SVM_GLOBAL_FLAG_COARSE_GRAINED);
  REQUIRE(get(ptr, page, HSA_AMD_SVM_ATTRIB_PREFETCH_LOCATION) == 0);

  // Change policy on a committed page without issuing device work while
  // access is denied. The first page keeps its independent preference.
  pair deny[] = {{HSA_AMD_SVM_ATTRIB_PREFERRED_LOCATION, 0},
                 {HSA_AMD_SVM_ATTRIB_AGENT_NO_ACCESS, device.agent.handle}};
  CHECK(hsa_amd_svm_attributes_set(ptr + page, page, deny, COUNT(deny)));
  pair query = {HSA_AMD_SVM_ATTRIB_ACCESS_QUERY, device.agent.handle};
  CHECK(hsa_amd_svm_attributes_get(ptr + page, page, &query, 1));
  REQUIRE(query.attribute == HSA_AMD_SVM_ATTRIB_AGENT_NO_ACCESS);
  REQUIRE(get(ptr + page, page, HSA_AMD_SVM_ATTRIB_PREFERRED_LOCATION) == 0);
  REQUIRE(get(ptr, page, HSA_AMD_SVM_ATTRIB_PREFERRED_LOCATION) ==
          device.agent.handle);
  pair restore = {HSA_AMD_SVM_ATTRIB_AGENT_ACCESSIBLE_IN_PLACE,
                  device.agent.handle};
  CHECK(hsa_amd_svm_attributes_set(ptr + page, page, &restore, 1));
  query = (pair){HSA_AMD_SVM_ATTRIB_ACCESS_QUERY, device.agent.handle};
  CHECK(hsa_amd_svm_attributes_get(ptr + page, page, &query, 1));
  REQUIRE(query.attribute == restore.attribute);
  REQUIRE(ptr[0] == 0x3c);
}

static void prefetch(unsigned char *ptr, size_t page) {
  hsa_signal_t gate = signal_with_value(1), done = signal_with_value(1);
  EXPECT(hsa_amd_svm_prefetch_async(ptr, page, (hsa_agent_t){0}, 0, NULL, done),
         HSA_STATUS_ERROR_INVALID_AGENT);
  EXPECT(hsa_amd_svm_prefetch_async(ptr, page, host.agent, 1, NULL, done),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  hsa_status_t status =
      hsa_amd_svm_prefetch_async(ptr, page, host.agent, 1, &gate, done);
  if ((unsigned)status == HSA_STATUS_ERROR_NOT_SUPPORTED) {
    puts("Driver does not support checked SVM migration");
    REQUIRE(hsa_signal_load_scacquire(done) == 1);
  } else {
    CHECK(status);
    REQUIRE(hsa_signal_load_scacquire(done) == 1);
    REQUIRE(get(ptr, page, HSA_AMD_SVM_ATTRIB_PREFETCH_LOCATION) ==
            host.agent.handle);
    EXPECT(hsa_amd_vmem_address_free(ptr, 4 * page),
           HSA_STATUS_ERROR_OUT_OF_RESOURCES);
    pair preferred = {HSA_AMD_SVM_ATTRIB_PREFERRED_LOCATION, host.agent.handle};
    CHECK(hsa_amd_svm_attributes_set(ptr, page, &preferred, 1));
    EXPECT(hsa_amd_svm_attributes_set(ptr + 3 * page, page, &preferred, 1),
           HSA_STATUS_ERROR_OUT_OF_RESOURCES);
    REQUIRE(describe(ptr + 3 * page).type ==
            HSA_EXT_POINTER_TYPE_RESERVED_ADDR);
    hsa_signal_store_screlease(gate, 0);
    join(done);
    REQUIRE(get(ptr, page, HSA_AMD_SVM_ATTRIB_PREFETCH_LOCATION) ==
            host.agent.handle);
    REQUIRE(ptr[0] == 0x3c);
    puts("Checked SVM migration retired after its dependency");
  }
  CHECK(hsa_signal_destroy(done));
  CHECK(hsa_signal_destroy(gate));
}

static void discard(unsigned char *ptr, size_t page) {
  bool xnack;
  CHECK(hsa_system_get_info(HSA_AMD_SYSTEM_INFO_XNACK_ENABLED, &xnack));
  void *ranges[] = {ptr + page, ptr + 3 * page};
  size_t sizes[] = {page, page};
  hsa_agent_t destinations[] = {device.agent, device.agent};
  hsa_signal_t gate = signal_with_value(1), done = signal_with_value(1);
  hsa_status_t status =
      hsa_amd_svm_discard_batch_async(ranges, sizes, 2, 1, &gate, done);
  if (!xnack) {
    EXPECT(status, HSA_STATUS_ERROR_XNACK_DISABLED);
    EXPECT(hsa_amd_svm_discard_and_prefetch_batch_async(
               ranges, sizes, 2, destinations, 2, 0, NULL, done),
           HSA_STATUS_ERROR_XNACK_DISABLED);
    REQUIRE(hsa_signal_load_scacquire(done) == 1);
    puts("XNACK disabled, discard rejected");
  } else {
    CHECK(status);
    REQUIRE(hsa_signal_load_scacquire(done) == 1);
    EXPECT(hsa_amd_vmem_address_free(ptr, 4 * page),
           HSA_STATUS_ERROR_OUT_OF_RESOURCES);
    hsa_signal_store_screlease(gate, 0);
    join(done);
    REQUIRE(describe(ptr + 3 * page).type == HSA_EXT_POINTER_TYPE_SVM);
    hsa_signal_store_screlease(done, 1);
    EXPECT(hsa_amd_svm_discard_and_prefetch_batch_async(
               ranges, sizes, 2, destinations, 1, 0, NULL, done),
           HSA_STATUS_ERROR_INVALID_ARGUMENT);
    EXPECT(hsa_amd_svm_discard_and_prefetch_batch_async(
               ranges, sizes, 1, &host.agent, 1, 0, NULL, done),
           HSA_STATUS_ERROR_INVALID_AGENT);
    CHECK(hsa_amd_svm_discard_and_prefetch_batch_async(
        ranges, sizes, 2, destinations, 2, 0, NULL, done));
    join(done);
    REQUIRE(ptr[0] == 0x3c);
    puts("Both discard batches completed");
  }
  CHECK(hsa_signal_destroy(done));
  CHECK(hsa_signal_destroy(gate));
}

// Two adjacent mappings and a committed SVM page share a reservation.
// A request ending halfway through the second mapping must leave both intact.
static void mixed_backing(size_t page) {
  void *base;
  CHECK(hsa_amd_vmem_address_reserve(&base, 5 * page, 0,
                                     HSA_AMD_VMEM_ADDRESS_NO_REGISTER));
  unsigned char *ptr = base;
  unsigned char *tail = ptr + 4 * page;
  pair preferred = {HSA_AMD_SVM_ATTRIB_PREFERRED_LOCATION, host.agent.handle};
  CHECK(hsa_amd_svm_attributes_set(tail, page, &preferred, 1));
  *tail = 0xd5;
  hsa_amd_vmem_alloc_handle_t handle;
  CHECK(hsa_amd_vmem_handle_create(host.pool, 4 * page, MEMORY_TYPE_NONE, 0,
                                   &handle));
  EXPECT(hsa_amd_vmem_map(tail, page, 0, handle, 0),
         HSA_STATUS_ERROR_INVALID_ALLOCATION);
  CHECK(hsa_amd_vmem_map(ptr, 2 * page, 0, handle, 0));
  CHECK(hsa_amd_vmem_map(ptr + 2 * page, 2 * page, 2 * page, handle, 0));
  CHECK(hsa_amd_vmem_handle_release(handle));

  hsa_access_permission_t grant = HSA_ACCESS_PERMISSION_EX;
  EXPECT(hsa_amd_vmem_get_access(ptr, &grant, host.agent),
         HSA_STATUS_ERROR_INVALID_ALLOCATION);
  REQUIRE(grant == HSA_ACCESS_PERMISSION_EX);
  hsa_amd_memory_access_desc_t access = {HSA_ACCESS_PERMISSION_RW, host.agent};
  CHECK(hsa_amd_vmem_set_access(ptr, 4 * page, &access, 1));
  ptr[0] = 0x1a;
  ptr[4 * page - 1] = 0x2b;
  access.permissions = HSA_ACCESS_PERMISSION_NONE;
  EXPECT(hsa_amd_vmem_set_access(ptr, 3 * page, &access, 1),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  EXPECT(hsa_amd_vmem_unmap(ptr, 3 * page), HSA_STATUS_ERROR_INVALID_ARGUMENT);
  EXPECT(hsa_amd_vmem_address_free(ptr, 4 * page),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  for (size_t i = 0; i < 4; ++i) {
    CHECK(hsa_amd_vmem_get_access(ptr + i * page, &grant, host.agent));
    REQUIRE(grant == HSA_ACCESS_PERMISSION_RW);
    REQUIRE(describe(ptr + i * page).type == HSA_EXT_POINTER_TYPE_HSA_VMEM);
  }
  REQUIRE(ptr[0] == 0x1a && ptr[4 * page - 1] == 0x2b && *tail == 0xd5);
  CHECK(hsa_amd_vmem_unmap(ptr, 4 * page));
  REQUIRE(describe(ptr).type == HSA_EXT_POINTER_TYPE_RESERVED_ADDR);
  REQUIRE(describe(tail).type == HSA_EXT_POINTER_TYPE_SVM);
  CHECK(hsa_amd_svm_attributes_set(ptr, 4 * page, &preferred, 1));
  hsa_amd_pointer_info_t info = describe(tail);
  REQUIRE(info.hostBaseAddress == ptr && info.sizeInBytes == 5 * page);
  REQUIRE(*tail == 0xd5);
  CHECK(hsa_amd_vmem_address_free(ptr, 5 * page));
}

int main(void) {
  start();
  long size = sysconf(_SC_PAGESIZE);
  REQUIRE(size > 0);
  size_t page = (size_t)size;
  mixed_backing(page);
  void *base = NULL;
  CHECK(hsa_amd_vmem_address_reserve_align(&base, 4 * page, 0, 2 * page,
                                           HSA_AMD_VMEM_ADDRESS_NO_REGISTER));
  REQUIRE((uintptr_t)base % (2 * page) == 0);
  rejected_policy(base, page);
  policy(base, page);
  prefetch(base, page);
  discard(base, page);
  CHECK(hsa_amd_vmem_address_free(base, 4 * page));
  CHECK(hsa_shut_down());
  puts("SVM policy, reservation ownership and completion checks passed");
  return 0;
}
