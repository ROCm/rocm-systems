// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Each importer starts in a fresh process with its own GPU address space.
// The parent keeps exported storage alive and checks writes after the child
// has released every import and shut down its independent HSA session.
#include "memory_contracts.h"
#include <errno.h>
#include <spawn.h>
#include <sys/eventfd.h>
#include <sys/wait.h>
#include <unistd.h>

extern char **environ;

static void child(char *mode, int input) {
  posix_spawn_file_actions_t actions;
  REQUIRE(posix_spawn_file_actions_init(&actions) == 0);
  REQUIRE(posix_spawn_file_actions_adddup2(&actions, input, STDIN_FILENO) == 0);
  char *args[] = {"/proc/self/exe", mode, NULL};
  pid_t pid;
  REQUIRE(posix_spawn(&pid, args[0], &actions, NULL, args, environ) == 0);
  REQUIRE(posix_spawn_file_actions_destroy(&actions) == 0);
  int status;
  REQUIRE(waitpid(pid, &status, 0) == pid);
  REQUIRE(WIFEXITED(status) && WEXITSTATUS(status) == EXIT_SUCCESS);
}

struct notice {
  uintptr_t expected;
  unsigned calls;
};

static void released(void *ptr, void *arg) {
  struct notice *notice = arg;
  REQUIRE((uintptr_t)ptr == notice->expected);
  ++notice->calls;
  // Re-enter a read-only API. Notification must run outside the registry lock.
  uint64_t frequency;
  CHECK(hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &frequency));
  REQUIRE(frequency);
}

static void watch(unsigned char *ptr, struct notice *notice) {
  notice->expected = (uintptr_t)(ptr + 1);
  CHECK(hsa_amd_register_deallocation_callback(ptr, released, notice));
  CHECK(hsa_amd_register_deallocation_callback(ptr + 1, released, notice));
  CHECK(hsa_amd_deregister_deallocation_callback(ptr, released));
  EXPECT(hsa_amd_deregister_deallocation_callback(ptr, released),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
}

static void check_word(void *ptr, uint32_t expected) {
  uint32_t observed = 0;
  CHECK(hsa_memory_copy(&observed, ptr, sizeof(observed)));
  REQUIRE(observed == expected);
}

static void check_import(void *ptr, hsa_amd_pointer_type_t type,
                         uint32_t before, uint32_t after) {
  CHECK(hsa_amd_pointer_info_set_userdata(ptr, &device));
  hsa_amd_pointer_info_t info = describe((unsigned char *)ptr + 1);
  REQUIRE(info.type == type && info.userData == &device);
  REQUIRE(info.agentBaseAddress == ptr && info.sizeInBytes >= device.granule);
  EXPECT(hsa_amd_agents_allow_access(1, &device.agent, NULL, ptr),
         HSA_STATUS_ERROR_INVALID_ALLOCATION);
  // Retaining a live import also protects its borrowed mapping until the
  // dependency is satisfied and the last byte is available on the host.
  uint32_t word = 0;
  hsa_signal_t gate = signal_with_value(1), done = signal_with_value(1);
  CHECK(hsa_amd_memory_async_copy(&word, host.agent, ptr, device.agent,
                                  sizeof(word), 1, &gate, done));
  if (type == HSA_EXT_POINTER_TYPE_GRAPHICS)
    EXPECT(hsa_amd_interop_unmap_buffer(ptr),
           HSA_STATUS_ERROR_OUT_OF_RESOURCES);
  else
    EXPECT(hsa_amd_ipc_memory_detach(ptr), HSA_STATUS_ERROR_OUT_OF_RESOURCES);
  hsa_signal_store_screlease(gate, 0);
  join(done);
  REQUIRE(word == before);
  CHECK(hsa_signal_destroy(done));
  CHECK(hsa_signal_destroy(gate));
  CHECK(hsa_amd_memory_fill(ptr, after, 1));
  check_word(ptr, after);
}

static void import_graphics(void) {
  void *ptr = NULL;
  size_t size = 0, metadata_size = SIZE_MAX;
  const void *metadata = NULL;
  EXPECT(hsa_amd_interop_map_buffer(1, &host.agent, STDIN_FILENO, 0, &size,
                                    &ptr, NULL, NULL),
         HSA_STATUS_ERROR_INVALID_AGENT);
  REQUIRE(!ptr && !size);
  CHECK(hsa_amd_interop_map_buffer(1, &device.agent, STDIN_FILENO, 0, &size,
                                   &ptr, &metadata_size, &metadata));
  REQUIRE(size >= device.granule && metadata_size != SIZE_MAX);
  REQUIRE(!metadata_size || metadata);
  check_import(ptr, HSA_EXT_POINTER_TYPE_GRAPHICS, 10, 11);
  CHECK(hsa_amd_interop_unmap_buffer(ptr));
  CHECK(hsa_amd_interop_map_buffer_with_size(1, &device.agent, STDIN_FILENO, 0,
                                             size, &size, &ptr, NULL, NULL));
  REQUIRE(close(STDIN_FILENO) == 0);
  check_import(ptr, HSA_EXT_POINTER_TYPE_GRAPHICS, 11, 12);
  CHECK(hsa_amd_interop_unmap_buffer(ptr));
}

static void import_ipc(void) {
  hsa_amd_ipc_memory_t handle;
  REQUIRE(read(STDIN_FILENO, &handle, sizeof(handle)) ==
          (ssize_t)sizeof(handle));
  hsa_agent_t invalid = {0};
  void *ptr = NULL;
  EXPECT(hsa_amd_ipc_memory_attach(&handle, device.granule, 1, &invalid, &ptr),
         HSA_STATUS_ERROR_INVALID_AGENT);
  REQUIRE(!ptr);
  EXPECT(hsa_amd_ipc_memory_attach(&handle, 2 * device.granule, 0, NULL, &ptr),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  REQUIRE(!ptr);
  CHECK(hsa_amd_ipc_memory_attach(&handle, device.granule, 0, NULL, &ptr));
  check_import(ptr, HSA_EXT_POINTER_TYPE_IPC, 12, 13);
  CHECK(hsa_amd_ipc_memory_detach(ptr));
  CHECK(hsa_amd_ipc_memory_attach(&handle, device.granule, 1, &device.agent,
                                  &ptr));
  check_import(ptr, HSA_EXT_POINTER_TYPE_IPC, 13, 14);
  CHECK(hsa_amd_ipc_memory_detach(ptr));
}

static void file_io(void *ptr, size_t size) {
  FILE *file = tmpfile();
  REQUIRE(file);
  hsa_amd_ais_file_handle_t handle = {.fd = fileno(file)};
  uint64_t copied = UINT64_MAX;
  int32_t status = -1;
  uint32_t untracked = 0;
  CHECK(hsa_amd_memory_fill(ptr, 0x12345678, 1));
  CHECK(hsa_amd_ais_file_write(handle, ptr, sizeof(uint32_t), 8, &copied,
                               &status));
  REQUIRE(!status && copied == sizeof(uint32_t));
  uint32_t word;
  REQUIRE(pread(handle.fd, &word, sizeof(word), 8) == (ssize_t)sizeof(word));
  REQUIRE(word == 0x12345678);
  word = 0xabcdef01;
  REQUIRE(pwrite(handle.fd, &word, sizeof(word), 16) == (ssize_t)sizeof(word));
  copied = UINT64_MAX;
  status = -1;
  CHECK(hsa_amd_ais_file_read(handle, ptr, sizeof(word), 16, &copied, &status));
  REQUIRE(!status && copied == sizeof(word));
  check_word(ptr, word);

  hsa_amd_ais_file_handle_t invalid = {.fd = INT32_MAX};
  EXPECT(hsa_amd_ais_file_read(invalid, ptr, 4, 0, NULL, &status),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  REQUIRE(status == -EBADF);
  EXPECT(hsa_amd_ais_file_write(handle, ptr, 0, 0, NULL, NULL),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  EXPECT(hsa_amd_ais_file_read(handle, ptr, 0, 0, NULL, NULL),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  EXPECT(hsa_amd_ais_file_write(handle, &untracked, 4, 0, NULL, NULL),
         HSA_STATUS_ERROR_INVALID_ALLOCATION);
  EXPECT(
      hsa_amd_ais_file_read(handle, (char *)ptr + size - 2, 4, 0, NULL, NULL),
      HSA_STATUS_ERROR_INVALID_ALLOCATION);
  REQUIRE(!fclose(file));
}

// A live descriptor keeps the old backing visible after its HSA allocation
// is freed. A new request of the same size must get independent storage.
static void exported_pool_lifetime(void) {
  void *ptr;
  int fd;
  uint64_t offset;
  CHECK(hsa_amd_memory_pool_allocate(device.pool, device.granule, 0, &ptr));
  CHECK(hsa_amd_memory_fill(ptr, 10, 1));
  CHECK(hsa_amd_portable_export_dmabuf(ptr, device.granule, &fd, &offset));
  REQUIRE(!offset);
  CHECK(hsa_amd_memory_pool_free(ptr));
  CHECK(hsa_amd_memory_pool_allocate(device.pool, device.granule, 0, &ptr));
  CHECK(hsa_amd_memory_fill(ptr, 42, 1));
  child("graphics", fd);
  CHECK(hsa_amd_portable_close_dmabuf(fd));
  check_word(ptr, 42);
  CHECK(hsa_amd_memory_pool_free(ptr));
}

static bool share_pool(void) {
  size_t bytes = device.granule;
  void *ptr;
  CHECK(hsa_amd_memory_pool_allocate(device.pool, bytes, 0, &ptr));
  struct notice notice = {0};
  watch(ptr, &notice);
  file_io(ptr, bytes);
  CHECK(hsa_amd_memory_fill(ptr, 10, 1));

  int fd = -1;
  uint64_t offset = UINT64_MAX;
  EXPECT(hsa_amd_portable_export_dmabuf((char *)ptr + 1, bytes, &fd, &offset),
         HSA_STATUS_ERROR_INVALID_ALLOCATION);
  REQUIRE(fd == -1 && offset == UINT64_MAX);
  unsigned status = hsa_amd_portable_export_dmabuf_v2(
      (char *)ptr + 4, bytes - 4, &fd, &offset,
      HSA_AMD_DMABUF_MAPPING_TYPE_PCIE);
  bool pcie = status == HSA_STATUS_SUCCESS;
  if (!pcie) {
    REQUIRE(status == HSA_STATUS_ERROR_NOT_SUPPORTED);
    REQUIRE(fd == -1 && offset == UINT64_MAX);
    puts("PCIe DMA-BUF mapping unavailable, checking default export");
    CHECK(hsa_amd_portable_export_dmabuf_v2((char *)ptr + 4, bytes - 4, &fd,
                                            &offset, 0));
  }
  REQUIRE(offset == 4);
  CHECK(hsa_amd_portable_close_dmabuf(fd));
  CHECK(hsa_amd_portable_export_dmabuf(ptr, bytes, &fd, &offset));
  REQUIRE(!offset);
  child("graphics", fd);
  CHECK(hsa_amd_portable_close_dmabuf(fd));
  check_word(ptr, 12);

  hsa_amd_ipc_memory_t handle;
  EXPECT(hsa_amd_ipc_memory_create(ptr, bytes - 1, &handle),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  CHECK(hsa_amd_ipc_memory_create(ptr, bytes, &handle));
  int channel[2];
  REQUIRE(pipe(channel) == 0);
  REQUIRE(write(channel[1], &handle, sizeof(handle)) ==
          (ssize_t)sizeof(handle));
  REQUIRE(close(channel[1]) == 0);
  child("ipc", channel[0]);
  REQUIRE(close(channel[0]) == 0);
  check_word(ptr, 14);
  REQUIRE(!notice.calls);
  CHECK(hsa_amd_memory_pool_free(ptr));
  REQUIRE(notice.calls == 1);
  return pcie;
}

static void change_permissions(void *ptr, size_t size) {
  hsa_amd_memory_access_desc_t changes[] = {
      {HSA_ACCESS_PERMISSION_RW, host.agent},
      {HSA_ACCESS_PERMISSION_RO, device.agent}};
  CHECK(hsa_amd_vmem_set_access(ptr, size, changes, 2));
  changes[0].permissions = HSA_ACCESS_PERMISSION_NONE;
  changes[1].agent_handle = (hsa_agent_t){0};
  EXPECT(hsa_amd_vmem_set_access(ptr, size, changes, 2),
         HSA_STATUS_ERROR_INVALID_AGENT);
  hsa_access_permission_t access;
  CHECK(hsa_amd_vmem_get_access(ptr, &access, host.agent));
  REQUIRE(access == HSA_ACCESS_PERMISSION_RW);

  // Store both descriptors in the mapping itself. The first revokes the
  // CPU view, so the provider must have captured the second before applying it.
  changes[1] =
      (hsa_amd_memory_access_desc_t){HSA_ACCESS_PERMISSION_RW, device.agent};
  memcpy(ptr, changes, sizeof(changes));
  hsa_amd_memory_access_desc_t ro = {HSA_ACCESS_PERMISSION_RO, host.agent};
  CHECK(hsa_amd_vmem_set_access(ptr, size, &ro, 1));
  CHECK(hsa_amd_vmem_get_access(ptr, &access, host.agent));
  REQUIRE(access == HSA_ACCESS_PERMISSION_RO);
  CHECK(hsa_amd_vmem_set_access(ptr, size, ptr, 2));
  CHECK(hsa_amd_vmem_get_access(ptr, &access, host.agent));
  REQUIRE(access == HSA_ACCESS_PERMISSION_NONE);
  CHECK(hsa_amd_vmem_get_access(ptr, &access, device.agent));
  REQUIRE(access == HSA_ACCESS_PERMISSION_RW);
}

static void check_placement(hsa_amd_vmem_alloc_handle_t handle,
                            struct endpoint owner, size_t size) {
  hsa_amd_memory_pool_t pool;
  hsa_amd_memory_type_t type;
  CHECK(hsa_amd_vmem_get_alloc_properties_from_handle(handle, &pool, &type));
  REQUIRE(type == MEMORY_TYPE_NONE);
  uint32_t flags;
  CHECK(hsa_amd_memory_pool_get_info(
      pool, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags));
  REQUIRE(flags & owner.flags);
  hsa_amd_vmem_handle_info_t placement = {.size = sizeof(placement)};
  CHECK(hsa_amd_vmem_get_vmem_info(handle, &placement));
  REQUIRE(placement.alloc_size == size);
  hsa_device_type_t location;
  CHECK(hsa_agent_get_info(placement.agent, HSA_AGENT_INFO_DEVICE, &location));
  if (owner.agent.handle == device.agent.handle)
    REQUIRE(location == HSA_DEVICE_TYPE_GPU &&
            placement.agent.handle == device.agent.handle);
  else
    REQUIRE(location == HSA_DEVICE_TYPE_CPU);
}

// The provider stores a fabric token by value and defers native import until
// access is granted. Only run with a GPU known to reject fabric access, so
// this placeholder can never be submitted to a fabric driver.
static void deferred_fabric_import(void) {
  hsa_fabric_handle_t token = {{1}};
  hsa_amd_vmem_alloc_handle_t imported, retained;
  EXPECT(hsa_amd_vmem_import_fabric_handle(token, NULL),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  CHECK(hsa_amd_vmem_import_fabric_handle(token, &imported));
  hsa_amd_vmem_handle_info_t info = {
      .size = sizeof(info), .alloc_size = SIZE_MAX, .agent = host.agent};
  EXPECT(hsa_amd_vmem_get_vmem_info(imported, &info),
         HSA_STATUS_ERROR_INVALID_ALLOCATION);
  REQUIRE(info.size == sizeof(info) && info.alloc_size == SIZE_MAX &&
          info.agent.handle == host.agent.handle);
  EXPECT(hsa_amd_vmem_export_fabric_handle(&token, imported, 0),
         HSA_STATUS_ERROR_INCOMPATIBLE_ARGUMENTS);

  size_t size = device.granule;
  void *ptr;
  CHECK(hsa_amd_vmem_address_reserve(&ptr, size, 0, 0));
  CHECK(hsa_amd_vmem_map(ptr, size, 0, imported, 0));
  CHECK(hsa_amd_vmem_handle_release(imported));
  hsa_amd_memory_access_desc_t rw = {HSA_ACCESS_PERMISSION_RW, device.agent};
  EXPECT(hsa_amd_vmem_set_access(ptr, size, &rw, 1),
         HSA_STATUS_ERROR_NOT_SUPPORTED);
  hsa_access_permission_t access;
  EXPECT(hsa_amd_vmem_get_access(ptr, &access, device.agent),
         HSA_STATUS_ERROR_INVALID_ALLOCATION);
  CHECK(hsa_amd_vmem_retain_alloc_handle(&retained, ptr));
  REQUIRE(retained.handle == imported.handle);
  CHECK(hsa_amd_vmem_unmap(ptr, size));
  CHECK(hsa_amd_vmem_address_free(ptr, size));
  CHECK(hsa_amd_vmem_handle_release(retained));
}

static void *unexpected_allocation(size_t bytes) {
  fprintf(stderr, "Empty agent list requested %zu bytes\n", bytes);
  exit(EXIT_FAILURE);
}

static void share_backing(struct endpoint owner, bool pcie) {
  REQUIRE(owner.granule <= SIZE_MAX / 2);
  size_t size = 2 * owner.granule;
  hsa_amd_vmem_alloc_handle_t original, imported, retained;
  CHECK(hsa_amd_vmem_handle_create(owner.pool, size, MEMORY_TYPE_NONE, 0,
                                   &original));
  check_placement(original, owner, size);
  void *ptr = NULL;
  EXPECT(hsa_amd_vmem_address_reserve_align(&ptr, size, 0, 1, 0),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  REQUIRE(!ptr);
  CHECK(hsa_amd_vmem_address_reserve(&ptr, size, 0, 0));
  struct notice notice = {0};
  watch(ptr, &notice);
  CHECK(hsa_amd_pointer_info_set_userdata(ptr, &notice));
  // Neither a misaligned start nor an aligned range extending past the
  // reservation may consume any part of it.
  EXPECT(hsa_amd_vmem_map((char *)ptr + 1, size, 0, original, 0),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  EXPECT(hsa_amd_vmem_map((char *)ptr + owner.granule, size, 0, original, 0),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  EXPECT(hsa_amd_vmem_map(ptr, size, size, original, 0),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  CHECK(hsa_amd_vmem_map(ptr, size, 0, original, 0));
  hsa_amd_pointer_info_t initial = {.size = sizeof(initial)};
  uint32_t count = UINT32_MAX;
  hsa_agent_t *agents = &host.agent;
  CHECK(hsa_amd_pointer_info(ptr, &initial, unexpected_allocation, &count,
                             &agents));
  REQUIRE(initial.type == HSA_EXT_POINTER_TYPE_HSA_VMEM &&
          !initial.hostBaseAddress && !count && !agents);
  EXPECT(hsa_amd_vmem_map(ptr, size, 0, original, 0),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  bool fabric;
  CHECK(hsa_system_get_info(
      (hsa_system_info_t)HSA_AMD_SYSTEM_INFO_FABRIC_HANDLES_SUPPORTED,
      &fabric));
  hsa_fabric_handle_t token;
  if (owner.agent.handle == host.agent.handle) {
    EXPECT(hsa_amd_vmem_export_fabric_handle(&token, original, 0),
           HSA_STATUS_ERROR_INVALID_ARGUMENT);
    change_permissions(ptr, size);
  } else if (!fabric) {
    EXPECT(hsa_amd_vmem_export_fabric_handle(&token, original, 0),
           HSA_STATUS_ERROR_NOT_SUPPORTED);
    deferred_fabric_import();
  }
  hsa_amd_memory_access_desc_t rw = {HSA_ACCESS_PERMISSION_RW, device.agent};
  CHECK(hsa_amd_vmem_set_access(ptr, size, &rw, 1));
  CHECK(hsa_amd_memory_fill(ptr, 42, 1));
  CHECK(hsa_amd_vmem_unmap(ptr, size));
  retained = original;
  EXPECT(hsa_amd_vmem_retain_alloc_handle(&retained, ptr),
         HSA_STATUS_ERROR_INVALID_ALLOCATION);
  REQUIRE(retained.handle == original.handle);
  hsa_access_permission_t grant = HSA_ACCESS_PERMISSION_RO;
  EXPECT(hsa_amd_vmem_get_access(ptr, &grant, device.agent),
         HSA_STATUS_ERROR_INVALID_ALLOCATION);
  REQUIRE(grant == HSA_ACCESS_PERMISSION_RO);

  // The exported descriptor now becomes the sole owner. Close it after
  // import, then drop the public import while the new mapping is live.
  int fd = -1;
  if (owner.agent.handle == device.agent.handle) {
    // Portable and VM exports must agree about this GPU's PCIe support.
    EXPECT(hsa_amd_vmem_export_shareable_handle(
               &fd, original, HSA_AMD_DMABUF_MAPPING_TYPE_PCIE),
           pcie ? HSA_STATUS_SUCCESS : HSA_STATUS_ERROR_NOT_SUPPORTED);
    REQUIRE(pcie ? fd >= 0 : fd == -1);
  }
  if (fd == -1)
    CHECK(hsa_amd_vmem_export_shareable_handle(&fd, original, 0));
  CHECK(hsa_amd_vmem_handle_release(original));
  EXPECT(hsa_amd_vmem_map(ptr, size, 0, original, 0),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  EXPECT(hsa_amd_vmem_import_shareable_handle(fd, NULL),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  CHECK(hsa_amd_vmem_import_shareable_handle(fd, &imported));
  REQUIRE(close(fd) == 0);
  EXPECT(hsa_amd_vmem_export_shareable_handle(&fd, imported, 0),
         HSA_STATUS_ERROR_INCOMPATIBLE_ARGUMENTS);
  CHECK(hsa_amd_vmem_map(ptr, size, 0, imported, 0));
  CHECK(hsa_amd_vmem_handle_release(imported));
  // Only the mapping remains. A second release cannot consume its reference.
  EXPECT(hsa_amd_vmem_handle_release(imported),
         HSA_STATUS_ERROR_INVALID_ALLOCATION);
  EXPECT(hsa_amd_vmem_address_free(ptr, size), HSA_STATUS_ERROR_RESOURCE_FREE);
  REQUIRE(!notice.calls);
  CHECK(hsa_amd_vmem_set_access(ptr, size, &rw, 1));
  CHECK(hsa_amd_vmem_retain_alloc_handle(&retained, (char *)ptr + size - 1));
  REQUIRE(retained.handle == imported.handle);
  // A DMA-BUF import identifies placement class but cannot identify
  // the exporting host NUMA node or its original memory grain.
  check_placement(retained, owner, size);
  hsa_amd_pointer_info_t info = describe(ptr);
  REQUIRE(info.type == HSA_EXT_POINTER_TYPE_HSA_VMEM &&
          info.userData == &notice);
  REQUIRE(!info.agentOwner.handle && !info.global_flags && !info.alloc_flags);
  check_word(ptr, 42);
  CHECK(hsa_amd_vmem_handle_release(retained));
  CHECK(hsa_amd_vmem_unmap(ptr, size));
  REQUIRE(!notice.calls);
  CHECK(hsa_amd_vmem_address_free(ptr, size));
  REQUIRE(notice.calls == 1);
}

// Linux/KFD rejects external semaphore import before interpreting the OS
// object. Use a live, caller-owned descriptor to check that rejection leaves
// ownership with the caller.
static void unavailable_semaphore(void) {
  int fd = eventfd(0, EFD_CLOEXEC | EFD_SEMAPHORE);
  REQUIRE(fd >= 0);
  hsa_amd_external_semaphore_handle_descriptor_t descriptor = {
      .type = HSA_AMD_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD,
      .handle.fd = fd};
  hsa_amd_external_semaphore_t result = {0};
  EXPECT(
      hsa_amd_external_semaphore_handle_open(host.agent, &descriptor, &result),
      HSA_STATUS_ERROR_INVALID_AGENT);
  EXPECT(hsa_amd_external_semaphore_handle_open(device.agent, NULL, &result),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  EXPECT(hsa_amd_external_semaphore_handle_open(device.agent, &descriptor,
                                                &result),
         HSA_STATUS_ERROR_NOT_SUPPORTED);
  REQUIRE(!result.handle);
  EXPECT(hsa_amd_external_semaphore_handle_close(result), HSA_STATUS_ERROR);
  REQUIRE(!close(fd));
}

int main(int argc, char **argv) {
  start();
  if (argc == 2 && !strcmp(argv[1], "graphics")) {
    import_graphics();
  } else if (argc == 2 && !strcmp(argv[1], "ipc")) {
    import_ipc();
  } else {
    REQUIRE(argc == 1);
    unavailable_semaphore();
    exported_pool_lifetime();
    bool pcie = share_pool();
    share_backing(device, pcie);
    share_backing(host, pcie);
    puts("Graphics, IPC and virtual memory ownership checks passed");
  }
  CHECK(hsa_shut_down());
  return 0;
}
