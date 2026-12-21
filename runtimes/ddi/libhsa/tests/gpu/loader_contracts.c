// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Loader 1.04, legacy code objects and owned versus borrowed executable
// storage.
#define _POSIX_C_SOURCE 200809L
#include "memory_contracts.h"
#include <elf.h>
#include <hsa/hsa_ven_amd_loader.h>
#include <inttypes.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define INFO(attr, out)                                                        \
  CHECK(api.hsa_ven_amd_loader_loaded_code_object_get_info(                    \
      loaded, HSA_VEN_AMD_LOADER_LOADED_CODE_OBJECT_INFO_##attr, (out)))

static hsa_ven_amd_loader_1_04_pfn_t api;
static hsa_agent_t gpu;

struct visit {
  hsa_executable_t owner;
  hsa_loaded_code_object_t object;
  unsigned count;
};

static hsa_status_t visit_object(hsa_executable_t owner,
                                 hsa_loaded_code_object_t loaded, void *data) {
  struct visit *visit = data;
  hsa_executable_t reported;
  INFO(EXECUTABLE, &reported);
  REQUIRE(owner.handle == visit->owner.handle &&
          reported.handle == owner.handle);
  REQUIRE(loaded.handle == visit->object.handle);
  ++visit->count;
  return HSA_STATUS_INFO_BREAK;
}

static hsa_status_t visit_executable(hsa_executable_t owner, void *data) {
  struct visit *visit = data;
  REQUIRE(visit && owner.handle == visit->owner.handle);
  REQUIRE(api.hsa_ven_amd_loader_executable_iterate_loaded_code_objects(
              owner, visit_object, visit) == HSA_STATUS_INFO_BREAK);
  return HSA_STATUS_SUCCESS;
}

static size_t segment_count(void) {
  size_t count = 0;
  CHECK(api.hsa_ven_amd_loader_query_segment_descriptors(NULL, &count));
  return count;
}

// The checked-in fixture has an identity-mapped descriptor segment and
// a writable zero-filled tail. Check both before using them as oracles.
static void check_segments(const unsigned char *elf, size_t bytes, size_t span,
                           size_t descriptor) {
  Elf64_Ehdr header;
  REQUIRE(bytes >= sizeof(header));
  memcpy(&header, elf, sizeof(header));
  REQUIRE(header.e_phentsize == sizeof(Elf64_Phdr) && header.e_phoff <= bytes);
  REQUIRE(header.e_phnum <= (bytes - header.e_phoff) / sizeof(Elf64_Phdr));
  bool found = false, writable = false;
  REQUIRE(span >= 64 && descriptor <= bytes && bytes - descriptor >= 64);
  for (unsigned i = 0; i < header.e_phnum; ++i) {
    Elf64_Phdr segment;
    memcpy(&segment, elf + header.e_phoff + i * sizeof(segment),
           sizeof(segment));
    if (segment.p_type != PT_LOAD)
      continue;
    REQUIRE(segment.p_vaddr <= span &&
            segment.p_memsz <= span - segment.p_vaddr);
    REQUIRE(segment.p_filesz <= segment.p_memsz);
    if (segment.p_offset == segment.p_vaddr && descriptor >= segment.p_vaddr &&
        descriptor + 64 <= segment.p_vaddr + segment.p_filesz)
      found = true;
    if ((segment.p_flags & PF_W) && segment.p_vaddr + segment.p_memsz == span &&
        segment.p_memsz - segment.p_filesz >= 64)
      writable = true;
  }
  REQUIRE(found && writable);
}

// With automatic agents, a loader-owned address is resolved through the
// host mapping. The return copy must observe the first copy's published
// bytes, even though both operations were submitted before the source changed.
static void copy_host_tail(void *tail) {
  unsigned char source[64] = {0}, result[64] = {0};
  hsa_agent_t automatic = {0};
  hsa_signal_t gate = signal_with_value(1);
  hsa_signal_t written = signal_with_value(1);
  hsa_signal_t read_back = signal_with_value(1);
  CHECK(hsa_amd_profiling_async_copy_enable(true));
  CHECK(hsa_amd_memory_async_copy(tail, automatic, source, automatic,
                                  sizeof(source), 1, &gate, written));
  CHECK(hsa_amd_memory_async_copy(result, automatic, tail, automatic,
                                  sizeof(result), 1, &written, read_back));
  REQUIRE(hsa_signal_load_scacquire(written) == 1);
  REQUIRE(hsa_signal_load_scacquire(read_back) == 1);
  for (size_t i = 0; i < sizeof(source); ++i)
    source[i] = (unsigned char)(i + 1);
  hsa_signal_store_screlease(gate, 0);
  join(written);
  join(read_back);
  REQUIRE(!memcmp(source, result, sizeof(source)));
  hsa_amd_profiling_async_copy_time_t write_time, read_time;
  CHECK(hsa_amd_profiling_get_async_copy_time(written, &write_time));
  CHECK(hsa_amd_profiling_get_async_copy_time(read_back, &read_time));
  REQUIRE(write_time.end && write_time.start <= write_time.end);
  REQUIRE(read_time.end && read_time.start <= read_time.end);
  CHECK(hsa_amd_profiling_async_copy_enable(false));
  CHECK(hsa_signal_destroy(read_back));
  CHECK(hsa_signal_destroy(written));
  CHECK(hsa_signal_destroy(gate));
}

// Exercise copies between a loader mapping and GPU-only storage in both
// directions. Keep the executable alive until both completions are observed.
static void copy_tail(void *tail, hsa_amd_memory_pool_t pool) {
  size_t size;
  CHECK(hsa_amd_memory_pool_get_info(
      pool, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_GRANULE, &size));
  REQUIRE(size >= 64);
  void *local;
  hsa_amd_vmem_alloc_handle_t handle;
  CHECK(hsa_amd_vmem_address_reserve(&local, size, 0, 0));
  CHECK(hsa_amd_vmem_handle_create(pool, size, MEMORY_TYPE_PINNED, 0, &handle));
  CHECK(hsa_amd_vmem_map(local, size, 0, handle, 0));
  CHECK(hsa_amd_vmem_handle_release(handle));
  hsa_amd_memory_access_desc_t access = {HSA_ACCESS_PERMISSION_RW, gpu};
  CHECK(hsa_amd_vmem_set_access(local, size, &access, 1));
  unsigned char source[64], result[64], zero[64] = {0};
  for (size_t i = 0; i < sizeof(source); ++i)
    source[i] = (unsigned char)(3 * i + 1);
  CHECK(hsa_memory_copy(result, tail, sizeof(result)));
  REQUIRE(!memcmp(result, zero, sizeof(result)));
  CHECK(hsa_memory_copy(tail, source, sizeof(source)));
  CHECK(hsa_memory_copy(local, tail, sizeof(source)));
  CHECK(hsa_memory_copy(tail, zero, sizeof(zero)));
  CHECK(hsa_memory_copy(tail, local, sizeof(source)));
  CHECK(hsa_memory_copy(result, tail, sizeof(result)));
  REQUIRE(!memcmp(result, source, sizeof(result)));

  hsa_signal_t gate, done;
  hsa_agent_t automatic = {0};
  CHECK(hsa_signal_create(1, 0, NULL, &gate));
  CHECK(hsa_signal_create(1, 0, NULL, &done));
  CHECK(hsa_amd_memory_async_copy(local, gpu, tail, automatic, sizeof(source),
                                  1, &gate, done));
  // The source must be read after its dependency is satisfied.
  source[7] ^= 0xff;
  CHECK(hsa_memory_copy(tail, source, sizeof(source)));
  hsa_signal_store_screlease(gate, 0);
  join(done);
  CHECK(hsa_memory_copy(tail, zero, sizeof(zero)));
  hsa_signal_store_screlease(done, 1);
  CHECK(hsa_amd_memory_async_copy(tail, automatic, local, gpu, sizeof(source),
                                  0, NULL, done));
  join(done);
  CHECK(hsa_memory_copy(result, tail, sizeof(result)));
  REQUIRE(!memcmp(result, source, sizeof(result)));
  copy_host_tail(tail);
  CHECK(hsa_memory_copy(tail, zero, sizeof(zero)));
  CHECK(hsa_signal_destroy(done));
  CHECK(hsa_signal_destroy(gate));
  CHECK(hsa_amd_vmem_unmap(local, size));
  CHECK(hsa_amd_vmem_address_free(local, size));
}

static uint64_t check_image(struct visit *visit, const unsigned char *elf,
                            size_t file_size, size_t span) {
  hsa_loaded_code_object_t loaded = visit->object;
  uint32_t kind, storage, length;
  hsa_agent_t agent;
  uint64_t source, source_size, base, size;
  int64_t delta;
  INFO(KIND, &kind);
  REQUIRE(kind == HSA_VEN_AMD_LOADER_LOADED_CODE_OBJECT_KIND_AGENT);
  INFO(AGENT, &agent);
  REQUIRE(agent.handle == gpu.handle);
  INFO(CODE_OBJECT_STORAGE_TYPE, &storage);
  REQUIRE(storage == HSA_VEN_AMD_LOADER_CODE_OBJECT_STORAGE_TYPE_MEMORY);
  INFO(CODE_OBJECT_STORAGE_MEMORY_BASE, &source);
  INFO(CODE_OBJECT_STORAGE_MEMORY_SIZE, &source_size);
  REQUIRE(source && source_size == file_size);
  REQUIRE(!memcmp((const void *)(uintptr_t)source, elf, file_size));
  INFO(LOAD_BASE, &base);
  INFO(LOAD_DELTA, &delta);
  INFO(LOAD_SIZE, &size);
  REQUIRE(base && delta >= 0 && (uint64_t)delta == base && size == span);

  // This provider names the retained ELF snapshot in its memory URI.
  char expected[128], uri[128];
  int n = snprintf(expected, sizeof(expected),
                   "memory://%ld#offset=0x%" PRIx64 "&size=%zu", (long)getpid(),
                   source, file_size);
  INFO(URI_LENGTH, &length);
  REQUIRE(n > 0 && (size_t)n < sizeof(uri) && length == (uint32_t)n);
  memset(uri, 0xa5, sizeof(uri));
  INFO(URI, uri);
  REQUIRE(!memcmp(uri, expected, length + 1));

  // The provider combines this object's three PT_LOAD entries into one span.
  size_t count = segment_count();
  REQUIRE(count == 1);
  hsa_ven_amd_loader_segment_descriptor_t extra[2];
  size_t too_many = COUNT(extra);
  EXPECT(api.hsa_ven_amd_loader_query_segment_descriptors(extra, &too_many),
         HSA_STATUS_ERROR_INCOMPATIBLE_ARGUMENTS);
  hsa_ven_amd_loader_segment_descriptor_t segment;
  CHECK(api.hsa_ven_amd_loader_query_segment_descriptors(&segment, &count));
  REQUIRE(count == 1 && segment.executable.handle == visit->owner.handle);
  REQUIRE(segment.agent.handle == gpu.handle &&
          segment.code_object_storage_type == storage);
  REQUIRE((uintptr_t)segment.code_object_storage_base == source);
  REQUIRE(segment.code_object_storage_size == file_size &&
          !segment.code_object_storage_offset);
  REQUIRE((uintptr_t)segment.segment_base == base &&
          segment.segment_size == size);

  hsa_executable_symbol_t symbol;
  uint64_t kernel;
  CHECK(hsa_executable_get_symbol_by_name(visit->owner, "image_read_bytes.kd",
                                          &gpu, &symbol));
  CHECK(hsa_executable_symbol_get_info(
      symbol, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT, &kernel));
  REQUIRE(kernel >= base && kernel - base < span);
  check_segments(elf, file_size, span, kernel - base);
  const void *device = (const void *)(uintptr_t)kernel, *host;
  hsa_executable_t owner;
  CHECK(api.hsa_ven_amd_loader_query_executable(device, &owner));
  REQUIRE(owner.handle == visit->owner.handle);
  CHECK(api.hsa_ven_amd_loader_query_host_address(device, &host));
  REQUIRE(host && !memcmp(host, elf + (kernel - base), 64));
  return base;
}

static void exercise(hsa_code_object_reader_t reader, const unsigned char *elf,
                     size_t bytes, size_t span, void *destination,
                     hsa_amd_memory_pool_t pool) {
  hsa_profile_t profile;
  struct visit visit = {0};
  CHECK(hsa_agent_get_info(gpu, HSA_AGENT_INFO_PROFILE, &profile));
  CHECK(hsa_executable_create_alt(profile, HSA_DEFAULT_FLOAT_ROUNDING_MODE_NEAR,
                                  NULL, &visit.owner));
  if (destination) {
    // Each rejected load leaves the executable empty and available for retry.
    EXPECT(
        api.hsa_ven_amd_loader_executable_load_agent_code_object_at_address(
            (hsa_executable_t){0}, gpu, reader, NULL, destination, span, NULL),
        HSA_STATUS_ERROR_INVALID_EXECUTABLE);
    EXPECT(api.hsa_ven_amd_loader_executable_load_agent_code_object_at_address(
               visit.owner, host.agent, reader, NULL, destination, span, NULL),
           HSA_STATUS_ERROR_INVALID_AGENT);
    EXPECT(api.hsa_ven_amd_loader_executable_load_agent_code_object_at_address(
               visit.owner, gpu, (hsa_code_object_reader_t){0}, NULL,
               destination, span, NULL),
           HSA_STATUS_ERROR_INVALID_CODE_OBJECT_READER);
    EXPECT(api.hsa_ven_amd_loader_executable_load_agent_code_object_at_address(
               visit.owner, gpu, reader, NULL, destination, span - 1, NULL),
           HSA_STATUS_ERROR_INVALID_ARGUMENT);
    EXPECT(api.hsa_ven_amd_loader_executable_load_agent_code_object_at_address(
               visit.owner, gpu, reader, NULL, (unsigned char *)destination + 1,
               span, NULL),
           HSA_STATUS_ERROR_INVALID_ARGUMENT);
    REQUIRE(segment_count() == 0);
    CHECK(api.hsa_ven_amd_loader_executable_load_agent_code_object_at_address(
        visit.owner, gpu, reader, NULL, destination, span, &visit.object));
  } else {
    CHECK(hsa_executable_load_agent_code_object(visit.owner, gpu, reader, NULL,
                                                &visit.object));
  }
  CHECK(hsa_executable_freeze(visit.owner, NULL));
  if (destination)
    EXPECT(api.hsa_ven_amd_loader_executable_load_agent_code_object_at_address(
               visit.owner, gpu, reader, NULL, destination, span, NULL),
           HSA_STATUS_ERROR_FROZEN_EXECUTABLE);
  CHECK(api.hsa_ven_amd_loader_iterate_executables(visit_executable, &visit));
  REQUIRE(visit.count == 1);
  uint64_t key = check_image(&visit, elf, bytes, span);
  if (destination)
    REQUIRE(key == (uintptr_t)destination);
  copy_tail((void *)(uintptr_t)(key + span - 64), pool);
  CHECK(hsa_executable_destroy(visit.owner));

  // An address with no owner is a valid lookup key. Never dereference a
  // retired loader mapping or call through a released handle.
  hsa_executable_t absent;
  REQUIRE(api.hsa_ven_amd_loader_query_executable((const void *)(uintptr_t)key,
                                                  &absent) ==
          HSA_STATUS_ERROR_INVALID_ARGUMENT);
  REQUIRE(segment_count() == 0);
  CHECK(api.hsa_ven_amd_loader_iterate_executables(visit_executable, NULL));
}

static void check_allocation(void *address, size_t span) {
  hsa_amd_pointer_info_t info = {.size = sizeof(info)};
  CHECK(hsa_amd_pointer_info(address, &info, NULL, NULL, NULL));
  REQUIRE(info.type == HSA_EXT_POINTER_TYPE_HSA && info.size >= sizeof(info));
  REQUIRE(info.agentOwner.handle == gpu.handle && info.sizeInBytes >= span);
  REQUIRE(info.agentBaseAddress == address && info.hostBaseAddress == address);
  REQUIRE(info.alloc_flags & HSA_AMD_POINTER_INFO_ALLOC_FLAG_EXECUTABLE);
  REQUIRE(info.alloc_flags & HSA_AMD_POINTER_INFO_ALLOC_FLAG_HOST_ACCESS);
  REQUIRE(!(info.alloc_flags & HSA_AMD_POINTER_INFO_ALLOC_FLAG_READONLY));
}

// A query for the same kernel through the old code object API and the
// executable API must agree on the storage required for a dispatch.
struct requirements {
  uint32_t size, alignment, group, private_size, convention;
  bool dynamic;
};

static struct requirements code_kernel(hsa_code_object_t object,
                                       const char *name) {
  hsa_code_symbol_t symbol, qualified;
  CHECK(hsa_code_object_get_symbol(object, name, &symbol));
  CHECK(hsa_code_object_get_symbol_from_name(object, NULL, name, &qualified));
  REQUIRE(symbol.handle == qualified.handle);
#define CODE(attr, value)                                                      \
  CHECK(hsa_code_symbol_get_info(symbol, HSA_CODE_SYMBOL_INFO_##attr, value))
  hsa_symbol_kind_t kind;
  hsa_symbol_linkage_t linkage;
  bool defined;
  uint32_t length, module, width;
  CODE(TYPE, &kind);
  CODE(LINKAGE, &linkage);
  CODE(IS_DEFINITION, &defined);
  REQUIRE(kind == HSA_SYMBOL_KIND_KERNEL &&
          linkage == HSA_SYMBOL_LINKAGE_PROGRAM && defined);
  CODE(NAME_LENGTH, &length);
  CODE(MODULE_NAME_LENGTH, &module);
  char text[128];
  REQUIRE(length == strlen(name) && length < sizeof(text) && !module);
  text[length] = '!';
  CODE(NAME, text);
  REQUIRE(!memcmp(text, name, length) && text[length] == '!');
  CODE(KERNEL_WAVEFRONT_SIZE, &width);
  REQUIRE(width == 32 || width == 64);
  struct requirements result;
  CODE(KERNEL_KERNARG_SEGMENT_SIZE, &result.size);
  CODE(KERNEL_KERNARG_SEGMENT_ALIGNMENT, &result.alignment);
  CODE(KERNEL_GROUP_SEGMENT_SIZE, &result.group);
  CODE(KERNEL_PRIVATE_SEGMENT_SIZE, &result.private_size);
  CODE(KERNEL_CALL_CONVENTION, &result.convention);
  CODE(KERNEL_DYNAMIC_CALLSTACK, &result.dynamic);
  REQUIRE(result.size && result.size % 16 == 0 && result.alignment);
  return result;
#undef CODE
}

struct kernels {
  hsa_code_object_t object;
  uint64_t handles[2];
  unsigned found, checked;
};

static hsa_status_t check_symbol(hsa_executable_t executable,
                                 hsa_executable_symbol_t symbol, void *data) {
  struct kernels *kernels = data;
#define EXEC(attr, value)                                                      \
  CHECK(hsa_executable_symbol_get_info(                                        \
      symbol, HSA_EXECUTABLE_SYMBOL_INFO_##attr, value))
  hsa_symbol_kind_t kind;
  EXEC(TYPE, &kind);
  if (kind != HSA_SYMBOL_KIND_KERNEL)
    return HSA_STATUS_SUCCESS;
  char text[128];
  uint32_t length, module;
  EXEC(NAME_LENGTH, &length);
  EXEC(MODULE_NAME_LENGTH, &module);
  REQUIRE(!module && length && length < sizeof(text));
  text[length] = '!';
  EXEC(NAME, text);
  REQUIRE(text[length] == '!');
  text[length] = 0;
  hsa_agent_t agent;
  EXEC(AGENT, &agent);
  REQUIRE(agent.handle == gpu.handle);
  hsa_symbol_linkage_t linkage;
  bool defined;
  EXEC(LINKAGE, &linkage);
  EXEC(IS_DEFINITION, &defined);
  REQUIRE(linkage == HSA_SYMBOL_LINKAGE_PROGRAM && defined);
  hsa_executable_symbol_t found;
  CHECK(hsa_executable_get_symbol(executable, NULL, text, gpu, 0, &found));
  REQUIRE(found.handle == symbol.handle);
  unsigned index = symbol.handle == kernels->handles[0] ? 0 : 1;
  REQUIRE(symbol.handle == kernels->handles[index]);
  REQUIRE(!(kernels->checked & (1u << index)));
  kernels->checked |= 1u << index;
  struct requirements expected = code_kernel(kernels->object, text), actual;
  EXEC(KERNEL_KERNARG_SEGMENT_SIZE, &actual.size);
  EXEC(KERNEL_KERNARG_SEGMENT_ALIGNMENT, &actual.alignment);
  EXEC(KERNEL_GROUP_SEGMENT_SIZE, &actual.group);
  EXEC(KERNEL_PRIVATE_SEGMENT_SIZE, &actual.private_size);
  EXEC(KERNEL_CALL_CONVENTION, &actual.convention);
  EXEC(KERNEL_DYNAMIC_CALLSTACK, &actual.dynamic);
  REQUIRE(expected.size == actual.size &&
          expected.alignment == actual.alignment);
  REQUIRE(expected.group == actual.group &&
          expected.private_size == actual.private_size);
  REQUIRE(expected.convention == actual.convention &&
          expected.dynamic == actual.dynamic);
  return HSA_STATUS_SUCCESS;
#undef EXEC
}

static hsa_status_t record_kernel(hsa_executable_t owner, hsa_agent_t agent,
                                  hsa_executable_symbol_t symbol, void *data) {
  (void)owner;
  REQUIRE(agent.handle == gpu.handle);
  hsa_symbol_kind_t kind;
  CHECK(hsa_executable_symbol_get_info(symbol, HSA_EXECUTABLE_SYMBOL_INFO_TYPE,
                                       &kind));
  if (kind == HSA_SYMBOL_KIND_KERNEL) {
    struct kernels *kernels = data;
    REQUIRE(kernels->found < 2 && symbol.handle);
    kernels->handles[kernels->found++] = symbol.handle;
  }
  return HSA_STATUS_SUCCESS;
}

static hsa_status_t stop_at_symbol(hsa_code_object_t object,
                                   hsa_code_symbol_t symbol, void *arg) {
  (void)arg;
  REQUIRE(object.handle && symbol.handle);
  return HSA_STATUS_INFO_BREAK;
}

static hsa_status_t allocate_bytes(size_t bytes, hsa_callback_data_t data,
                                   void **out) {
  if (!data.handle)
    return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
  REQUIRE(bytes == data.handle);
  *out = malloc(bytes);
  return *out ? HSA_STATUS_SUCCESS : HSA_STATUS_ERROR_OUT_OF_RESOURCES;
}

static void check_legacy(unsigned char *elf, size_t bytes) {
  hsa_code_object_t object;
  CHECK(hsa_code_object_deserialize(elf, bytes, NULL, &object));
  size_t size;
  void *snapshot;
  EXPECT(hsa_code_object_serialize(object, NULL, (hsa_callback_data_t){0}, NULL,
                                   &snapshot, &size),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  EXPECT(hsa_code_object_serialize(object, allocate_bytes,
                                   (hsa_callback_data_t){0}, NULL, NULL, &size),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  REQUIRE(hsa_code_object_serialize(
              object, allocate_bytes, (hsa_callback_data_t){0}, NULL, &snapshot,
              &size) == HSA_STATUS_ERROR_OUT_OF_RESOURCES);
  CHECK(hsa_code_object_serialize(object, allocate_bytes,
                                  (hsa_callback_data_t){bytes}, NULL, &snapshot,
                                  &size));
  REQUIRE(size == bytes && !memcmp(snapshot, elf, size));
  free(snapshot);
  hsa_profile_t profile;
  hsa_machine_model_t model;
  hsa_default_float_rounding_mode_t rounding;
  hsa_code_object_type_t type;
  hsa_isa_t isa;
  char version[64];
  CHECK(
      hsa_code_object_get_info(object, HSA_CODE_OBJECT_INFO_VERSION, version));
  CHECK(hsa_code_object_get_info(object, HSA_CODE_OBJECT_INFO_TYPE, &type));
  // Modern AMDGPU objects carry no legacy HSAIL profile. Use the agent profile.
  REQUIRE(hsa_code_object_get_info(object, HSA_CODE_OBJECT_INFO_PROFILE,
                                   &profile) ==
          HSA_STATUS_ERROR_INVALID_CODE_OBJECT);
  CHECK(hsa_agent_get_info(gpu, HSA_AGENT_INFO_PROFILE, &profile));
  CHECK(hsa_code_object_get_info(object, HSA_CODE_OBJECT_INFO_MACHINE_MODEL,
                                 &model));
  CHECK(hsa_code_object_get_info(
      object, HSA_CODE_OBJECT_INFO_DEFAULT_FLOAT_ROUNDING_MODE, &rounding));
  CHECK(hsa_code_object_get_info(object, HSA_CODE_OBJECT_INFO_ISA, &isa));
  REQUIRE(version[0] && memchr(version, 0, sizeof(version)));
  REQUIRE(type == HSA_CODE_OBJECT_TYPE_PROGRAM && profile == HSA_PROFILE_BASE);
  REQUIRE(model == HSA_MACHINE_MODEL_LARGE && isa.handle);
  REQUIRE(rounding == HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT ||
          rounding == HSA_DEFAULT_FLOAT_ROUNDING_MODE_NEAR);
  REQUIRE(hsa_code_object_iterate_symbols(object, stop_at_symbol, NULL) ==
          HSA_STATUS_INFO_BREAK);
  hsa_code_symbol_t missing;
  REQUIRE(hsa_code_object_get_symbol(object, "absent.kd", &missing) ==
          HSA_STATUS_ERROR_INVALID_SYMBOL_NAME);
  hsa_executable_t executable;
  CHECK(hsa_executable_create(profile, HSA_EXECUTABLE_STATE_UNFROZEN, NULL,
                              &executable));
  CHECK(hsa_executable_load_code_object(executable, gpu, object, NULL));
  hsa_executable_state_t state;
  CHECK(hsa_executable_get_info(executable, HSA_EXECUTABLE_INFO_STATE, &state));
  REQUIRE(state == HSA_EXECUTABLE_STATE_UNFROZEN);
  CHECK(hsa_executable_freeze(executable, NULL));
  CHECK(hsa_executable_get_info(executable, HSA_EXECUTABLE_INFO_STATE, &state));
  REQUIRE(state == HSA_EXECUTABLE_STATE_FROZEN);
  REQUIRE(hsa_executable_freeze(executable, NULL) ==
          HSA_STATUS_ERROR_FROZEN_EXECUTABLE);
  uint32_t validation = UINT32_MAX;
  CHECK(hsa_executable_validate(executable, &validation));
  REQUIRE(!validation);
  validation = UINT32_MAX;
  CHECK(hsa_executable_validate_alt(executable, NULL, &validation));
  REQUIRE(!validation);
  struct kernels kernels = {.object = object};
  CHECK(hsa_executable_iterate_agent_symbols(executable, gpu, record_kernel,
                                             &kernels));
  REQUIRE(kernels.found == 2 && kernels.handles[0] != kernels.handles[1]);
  CHECK(hsa_executable_iterate_symbols(executable, check_symbol, &kernels));
  REQUIRE(kernels.checked == 3);
  CHECK(hsa_executable_destroy(executable));
  CHECK(hsa_code_object_destroy(object));
}

struct definition {
  void *storage;
  unsigned visits;
};

static hsa_status_t check_definition(hsa_executable_t executable,
                                     hsa_executable_symbol_t symbol,
                                     void *data) {
  struct definition *definition = data;
  hsa_executable_symbol_t found;
  CHECK(hsa_executable_get_symbol_by_name(executable, "shared_counter", NULL,
                                          &found));
  REQUIRE(found.handle == symbol.handle);
  hsa_symbol_kind_t kind;
  hsa_variable_allocation_t allocation;
  hsa_variable_segment_t segment;
  uint64_t address;
  bool constant;
  CHECK(hsa_executable_symbol_get_info(symbol, HSA_EXECUTABLE_SYMBOL_INFO_TYPE,
                                       &kind));
  REQUIRE(kind == HSA_SYMBOL_KIND_VARIABLE);
  CHECK(hsa_executable_symbol_get_info(
      symbol, HSA_EXECUTABLE_SYMBOL_INFO_VARIABLE_ALLOCATION, &allocation));
  CHECK(hsa_executable_symbol_get_info(
      symbol, HSA_EXECUTABLE_SYMBOL_INFO_VARIABLE_SEGMENT, &segment));
  CHECK(hsa_executable_symbol_get_info(
      symbol, HSA_EXECUTABLE_SYMBOL_INFO_VARIABLE_IS_CONST, &constant));
  REQUIRE(allocation == HSA_VARIABLE_ALLOCATION_PROGRAM &&
          segment == HSA_VARIABLE_SEGMENT_GLOBAL && !constant);
  CHECK(hsa_executable_symbol_get_info(
      symbol, HSA_EXECUTABLE_SYMBOL_INFO_VARIABLE_ADDRESS, &address));
  REQUIRE(address == (uintptr_t)definition->storage);
  ++definition->visits;
  return HSA_STATUS_INFO_BREAK;
}

// A data-only program image. Its one word is relocated to the address of an
// external program variable. No kernel or dispatch is needed to check it.
struct program_image {
  Elf64_Ehdr header;
  Elf64_Phdr load;
  Elf64_Shdr sections[5];
  Elf64_Sym symbols[3];
  Elf64_Rela relocation;
  char names[32];
  uint64_t pointer;
};

static struct program_image program_image(void) {
  struct program_image image = {0};
  image.header =
      (Elf64_Ehdr){.e_ident = {ELFMAG0, ELFMAG1, ELFMAG2, ELFMAG3, ELFCLASS64,
                               ELFDATA2LSB, EV_CURRENT, 64, 4}, // AMD HSA V6
                   .e_type = ET_DYN,
                   .e_machine = EM_AMDGPU,
                   .e_version = EV_CURRENT,
                   .e_flags = 0x4e, // gfx1201
                   .e_ehsize = sizeof(Elf64_Ehdr),
                   .e_phoff = offsetof(struct program_image, load),
                   .e_phentsize = sizeof(Elf64_Phdr),
                   .e_phnum = 1,
                   .e_shoff = offsetof(struct program_image, sections),
                   .e_shentsize = sizeof(Elf64_Shdr),
                   .e_shnum = COUNT(image.sections)};
  image.load = (Elf64_Phdr){.p_type = PT_LOAD,
                            .p_flags = PF_R | PF_W,
                            .p_offset = offsetof(struct program_image, pointer),
                            .p_vaddr = 0x1000,
                            .p_filesz = 8,
                            .p_memsz = 8,
                            .p_align = 8};
  image.sections[1] = (Elf64_Shdr){.sh_type = SHT_PROGBITS,
                                   .sh_flags = SHF_ALLOC | SHF_WRITE,
                                   .sh_addr = image.load.p_vaddr,
                                   .sh_offset = image.load.p_offset,
                                   .sh_size = 8,
                                   .sh_addralign = 8};
  image.sections[2] =
      (Elf64_Shdr){.sh_type = SHT_STRTAB,
                   .sh_offset = offsetof(struct program_image, names),
                   .sh_size = sizeof(image.names)};
  image.sections[3] =
      (Elf64_Shdr){.sh_type = SHT_SYMTAB,
                   .sh_link = 2,
                   .sh_info = 2,
                   .sh_offset = offsetof(struct program_image, symbols),
                   .sh_size = sizeof(image.symbols),
                   .sh_entsize = sizeof(Elf64_Sym)};
  image.sections[4] =
      (Elf64_Shdr){.sh_type = SHT_RELA,
                   .sh_link = 3,
                   .sh_offset = offsetof(struct program_image, relocation),
                   .sh_size = sizeof(Elf64_Rela),
                   .sh_entsize = sizeof(Elf64_Rela)};
  static const char names[] = "\0mod::ptr\0external";
  memcpy(image.names, names, sizeof(names));
  image.symbols[1] =
      (Elf64_Sym){.st_name = 1,
                  .st_info = ELF64_ST_INFO(STB_LOCAL, STT_OBJECT),
                  .st_shndx = 1,
                  .st_value = image.load.p_vaddr,
                  .st_size = 8};
  image.symbols[2] =
      (Elf64_Sym){.st_name = sizeof("\0mod::ptr"),
                  .st_info = ELF64_ST_INFO(STB_GLOBAL, STT_OBJECT),
                  .st_shndx = SHN_UNDEF};
  image.relocation.r_offset = image.load.p_vaddr;
  image.relocation.r_info = ELF64_R_INFO(2, 3); // R_AMDGPU_ABS64
  return image;
}

static void check_program_symbols(struct program_image *image) {
  hsa_code_object_t object;
  CHECK(hsa_code_object_deserialize(image, sizeof(*image), NULL, &object));
  hsa_code_symbol_t symbol;
  CHECK(hsa_code_object_get_symbol_from_name(object, "mod", "ptr", &symbol));
#define CODE(attr, value)                                                      \
  CHECK(hsa_code_symbol_get_info(symbol, HSA_CODE_SYMBOL_INFO_##attr, value))
  uint32_t length, size, alignment;
  char module[] = "???";
  bool constant, defined;
  hsa_variable_allocation_t allocation;
  hsa_variable_segment_t segment;
  hsa_symbol_linkage_t linkage;
  CODE(MODULE_NAME_LENGTH, &length);
  REQUIRE(length == 3);
  CODE(MODULE_NAME, module);
  REQUIRE(!strcmp(module, "mod"));
  CODE(LINKAGE, &linkage);
  CODE(VARIABLE_ALLOCATION, &allocation);
  CODE(VARIABLE_SEGMENT, &segment);
  CODE(VARIABLE_ALIGNMENT, &alignment);
  CODE(VARIABLE_SIZE, &size);
  CODE(VARIABLE_IS_CONST, &constant);
  REQUIRE(linkage == HSA_SYMBOL_LINKAGE_MODULE &&
          allocation == HSA_VARIABLE_ALLOCATION_PROGRAM);
  REQUIRE(segment == HSA_VARIABLE_SEGMENT_GLOBAL && alignment == 8 &&
          size == 8 && !constant);
  CHECK(hsa_code_object_get_symbol(object, "external", &symbol));
  CODE(IS_DEFINITION, &defined);
  REQUIRE(!defined);
#undef CODE
  CHECK(hsa_code_object_destroy(object));
}

static void check_incompatible_program(struct program_image image) {
  // An unknown machine and a GFX1201 object requiring unsupported XNACK
  // must both fail even when other GPU families are visible.
  const uint32_t machines[] = {0xff, 0x4e | 0x300};
  for (size_t i = 0; i < COUNT(machines); ++i) {
    image.header.e_flags = machines[i];
    hsa_code_object_t object;
    CHECK(hsa_code_object_deserialize(&image, sizeof(image), NULL, &object));
    hsa_isa_t isa;
    EXPECT(hsa_code_object_get_info(object, HSA_CODE_OBJECT_INFO_ISA, &isa),
           HSA_STATUS_ERROR_INVALID_ISA_NAME);
    CHECK(hsa_code_object_destroy(object));
    hsa_code_object_reader_t reader;
    CHECK(hsa_code_object_reader_create_from_memory(&image, sizeof(image),
                                                    &reader));
    hsa_executable_t owner;
    CHECK(hsa_executable_create_alt(
        HSA_PROFILE_BASE, HSA_DEFAULT_FLOAT_ROUNDING_MODE_NEAR, NULL, &owner));
    EXPECT(hsa_executable_load_program_code_object(owner, reader, NULL, NULL),
           HSA_STATUS_ERROR_INCOMPATIBLE_ARGUMENTS);
    REQUIRE(segment_count() == 0);
    CHECK(hsa_executable_destroy(owner));
    CHECK(hsa_code_object_reader_destroy(reader));
  }
}

static void check_program_load(void *storage) {
  struct program_image image = program_image();
  check_program_symbols(&image);
  check_incompatible_program(image);
  char path[] = "/tmp/hsa-loader-XXXXXX";
  int fd = mkstemp(path);
  REQUIRE(fd >= 0);
  REQUIRE(write(fd, "prefix", 6) == 6);
  REQUIRE(write(fd, &image, sizeof(image)) == (ssize_t)sizeof(image));
  REQUIRE(lseek(fd, 2, SEEK_SET) == 2);
  hsa_code_object_reader_t reader;
  CHECK(
      api.hsa_ven_amd_loader_code_object_reader_create_from_file_with_offset_size(
          fd, 6, sizeof(image), &reader));
  REQUIRE(lseek(fd, 0, SEEK_CUR) == 2);
  REQUIRE(unlink(path) == 0);
  hsa_executable_t owner;
  CHECK(hsa_executable_create_alt(
      HSA_PROFILE_BASE, HSA_DEFAULT_FLOAT_ROUNDING_MODE_ZERO, NULL, &owner));
  EXPECT(hsa_executable_load_program_code_object(owner, reader, NULL, NULL),
         HSA_STATUS_ERROR_INCOMPATIBLE_ARGUMENTS);
  REQUIRE(segment_count() == 0);
  CHECK(hsa_executable_destroy(owner));
  CHECK(hsa_executable_create_alt(
      HSA_PROFILE_BASE, HSA_DEFAULT_FLOAT_ROUNDING_MODE_NEAR, NULL, &owner));
  hsa_loaded_code_object_t loaded;
  // A failed resolution leaves the single program slot available for retry.
  EXPECT(hsa_executable_load_program_code_object(owner, reader, NULL, &loaded),
         HSA_STATUS_ERROR_VARIABLE_UNDEFINED);
  REQUIRE(segment_count() == 0);
  CHECK(hsa_executable_global_variable_define(owner, "external", storage));
  CHECK(hsa_executable_load_program_code_object(owner, reader, NULL, &loaded));
  EXPECT(hsa_executable_load_program_code_object(owner, reader, NULL, NULL),
         HSA_STATUS_ERROR_INCOMPATIBLE_ARGUMENTS);
  hsa_executable_symbol_t symbol, same;
  CHECK(hsa_executable_get_symbol(owner, "mod", "ptr", (hsa_agent_t){0}, 0,
                                  &symbol));
  CHECK(hsa_executable_get_symbol_by_name(owner, "mod::ptr", NULL, &same));
  REQUIRE(same.handle == symbol.handle);
  char module[] = "???";
  uint32_t length, alignment, size;
  CHECK(hsa_executable_symbol_get_info(
      symbol, HSA_EXECUTABLE_SYMBOL_INFO_MODULE_NAME_LENGTH, &length));
  REQUIRE(length == 3);
  CHECK(hsa_executable_symbol_get_info(
      symbol, HSA_EXECUTABLE_SYMBOL_INFO_MODULE_NAME, module));
  REQUIRE(!strcmp(module, "mod"));
  CHECK(hsa_executable_symbol_get_info(
      symbol, HSA_EXECUTABLE_SYMBOL_INFO_VARIABLE_ALIGNMENT, &alignment));
  CHECK(hsa_executable_symbol_get_info(
      symbol, HSA_EXECUTABLE_SYMBOL_INFO_VARIABLE_SIZE, &size));
  REQUIRE(alignment == 8 && size == 8);
  uint64_t address = UINT64_MAX;
  CHECK(hsa_executable_symbol_get_info(
      symbol, HSA_EXECUTABLE_SYMBOL_INFO_VARIABLE_ADDRESS, &address));
  REQUIRE(!address);
  CHECK(hsa_executable_freeze(owner, NULL));
  CHECK(hsa_executable_symbol_get_info(
      symbol, HSA_EXECUTABLE_SYMBOL_INFO_VARIABLE_ADDRESS, &address));
  uint64_t base, relocated;
  uint32_t kind;
  INFO(KIND, &kind);
  INFO(LOAD_BASE, &base);
  REQUIRE(kind == HSA_VEN_AMD_LOADER_LOADED_CODE_OBJECT_KIND_PROGRAM &&
          address == base);
  const void *mapped;
  CHECK(api.hsa_ven_amd_loader_query_host_address(
      (const void *)(uintptr_t)address, &mapped));
  memcpy(&relocated, mapped, sizeof(relocated));
  REQUIRE(relocated == (uintptr_t)storage);
  char expected[128], uri[128];
  int n = snprintf(expected, sizeof(expected), "file://%s#offset=6&size=%zu",
                   path, sizeof(image));
  INFO(URI_LENGTH, &length);
  REQUIRE(n > 0 && length == (uint32_t)n && length < sizeof(uri));
  INFO(URI, uri);
  REQUIRE(!strcmp(uri, expected));
  CHECK(hsa_executable_destroy(owner));
  REQUIRE(segment_count() == 0);
  CHECK(hsa_code_object_reader_destroy(reader));
  REQUIRE(close(fd) == 0);
}

static hsa_status_t find_device_region(hsa_region_t region, void *data) {
  // This provider shares a handle between the GPU pool and its core region.
  if (region.handle == device.pool.handle)
    *(hsa_region_t *)data = region;
  return HSA_STATUS_SUCCESS;
}

static hsa_status_t check_agent_symbol(hsa_executable_t owner,
                                       hsa_agent_t agent,
                                       hsa_executable_symbol_t symbol,
                                       void *data) {
  hsa_executable_symbol_t same;
  CHECK(hsa_executable_get_symbol_by_name(owner, "local", &agent, &same));
  REQUIRE(agent.handle == gpu.handle && same.handle == symbol.handle);
  uint64_t address;
  hsa_variable_allocation_t allocation;
  CHECK(hsa_executable_symbol_get_info(
      symbol, HSA_EXECUTABLE_SYMBOL_INFO_VARIABLE_ALLOCATION, &allocation));
  CHECK(hsa_executable_symbol_get_info(
      symbol, HSA_EXECUTABLE_SYMBOL_INFO_VARIABLE_ADDRESS, &address));
  REQUIRE(allocation == HSA_VARIABLE_ALLOCATION_AGENT &&
          address == (uintptr_t)data);
  return HSA_STATUS_INFO_BREAK;
}

static void check_agent_definition(void) {
  hsa_region_t region = {0};
  CHECK(hsa_agent_iterate_regions(gpu, find_device_region, &region));
  REQUIRE(region.handle);
  void *storage;
  CHECK(hsa_memory_allocate(region, device.granule, &storage));
  hsa_executable_t owner;
  CHECK(hsa_executable_create_alt(
      HSA_PROFILE_BASE, HSA_DEFAULT_FLOAT_ROUNDING_MODE_NEAR, NULL, &owner));
  CHECK(hsa_executable_agent_global_variable_define(owner, gpu, "local",
                                                    storage));
  EXPECT(
      hsa_executable_agent_global_variable_define(owner, gpu, "local", storage),
      HSA_STATUS_ERROR_VARIABLE_ALREADY_DEFINED);
  CHECK(hsa_executable_freeze(owner, NULL));
  EXPECT(hsa_executable_iterate_agent_symbols(owner, gpu, check_agent_symbol,
                                              storage),
         HSA_STATUS_INFO_BREAK);
  CHECK(hsa_executable_destroy(owner));
  CHECK(hsa_memory_free(storage));
}

static void check_program_definition(void) {
  struct definition variable = {0};
  CHECK(hsa_amd_memory_pool_allocate(host.pool, host.granule, 0,
                                     &variable.storage));
  CHECK(hsa_amd_agents_allow_access(1, &gpu, NULL, variable.storage));
  hsa_executable_t executable;
  CHECK(hsa_executable_create_alt(HSA_PROFILE_BASE,
                                  HSA_DEFAULT_FLOAT_ROUNDING_MODE_NEAR, NULL,
                                  &executable));
  CHECK(hsa_executable_global_variable_define(executable, "shared_counter",
                                              variable.storage));
  EXPECT(hsa_executable_global_variable_define(executable, "shared_counter",
                                               variable.storage),
         HSA_STATUS_ERROR_VARIABLE_ALREADY_DEFINED);
  CHECK(hsa_executable_freeze(executable, NULL));
  EXPECT(hsa_executable_global_variable_define(executable, "other",
                                               variable.storage),
         HSA_STATUS_ERROR_FROZEN_EXECUTABLE);
  EXPECT(hsa_executable_iterate_program_symbols(executable, check_definition,
                                                &variable),
         HSA_STATUS_INFO_BREAK);
  REQUIRE(variable.visits == 1);
  CHECK(hsa_executable_destroy(executable));
  check_program_load(variable.storage);
  CHECK(hsa_amd_memory_pool_free(variable.storage));
}

int main(int argc, char **argv) {
  REQUIRE(argc == 2);
  start();
  gpu = device.agent;
  CHECK(hsa_system_get_extension_table(HSA_EXTENSION_AMD_LOADER, 1, 4, &api));
  check_program_definition();
  check_agent_definition();
  REQUIRE(gpu.handle && segment_count() == 0);

  FILE *file = fopen(argv[1], "rb");
  REQUIRE(file && !fseek(file, 0, SEEK_END));
  long length = ftell(file);
  REQUIRE(length > 0 && !fseek(file, 0, SEEK_SET));
  size_t bytes = (size_t)length, span, memory_span;
  unsigned char *elf = malloc(bytes);
  REQUIRE(elf && fread(elf, 1, bytes, file) == bytes);
  check_legacy(elf, bytes);
  hsa_code_object_reader_t reader;
  CHECK(hsa_code_object_reader_create_from_file(fileno(file), &reader));
  CHECK(api.hsa_ven_amd_loader_code_object_reader_get_load_size(reader, &span));
  CHECK(hsa_code_object_reader_destroy(reader));
  CHECK(
      api.hsa_ven_amd_loader_code_object_reader_create_from_file_with_offset_size(
          fileno(file), 0, bytes, &reader));
  CHECK(api.hsa_ven_amd_loader_code_object_reader_get_load_size(reader, &span));
  CHECK(hsa_code_object_reader_destroy(reader));
  REQUIRE(!fclose(file));
  CHECK(hsa_code_object_reader_create_from_memory(elf, bytes, &reader));
  CHECK(api.hsa_ven_amd_loader_code_object_reader_get_load_size(reader,
                                                                &memory_span));
  REQUIRE(span && memory_span == span);

  // Use a caller allocation with explicit GPU execute permission. Keep both
  // the allocation and the reader until publication and destruction succeed.
  hsa_amd_memory_pool_t pool = device.pool;
  REQUIRE(pool.handle);
  exercise(reader, elf, bytes, span, NULL, pool);
  void *destination = NULL;
  // Preserve a complete span even for the alignment rejection at base + 1.
  REQUIRE(span < SIZE_MAX);
  CHECK(hsa_amd_memory_pool_allocate(
      pool, span + 1, HSA_AMD_MEMORY_POOL_EXECUTABLE_FLAG, &destination));
  REQUIRE(destination && (uintptr_t)destination % 256 == 0);
  check_allocation(destination, span);
  exercise(reader, elf, bytes, span, destination, pool);
  check_allocation(destination, span);
  // The loader no longer knows this address. Its ELF header and the
  // writable zero-filled tail of the last PT_LOAD still belong to the caller.
  unsigned char *mapped = destination;
  REQUIRE(!memcmp(mapped, elf, sizeof(Elf64_Ehdr)));
  volatile unsigned char *tail = mapped + span - 1;
  REQUIRE(*tail == 0);
  *tail = 54;
  REQUIRE(*tail == 54);
  CHECK(hsa_amd_memory_pool_free(destination));
  CHECK(hsa_code_object_reader_destroy(reader));
  free(elf);
  CHECK(hsa_shut_down());
  puts("Loader 1.04 metadata, traversal and retirement passed for runtime and "
       "caller storage");
  return 0;
}
