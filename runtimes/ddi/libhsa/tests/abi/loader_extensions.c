// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// CPU-only loader discovery, runtime lifetime and executable state contracts.
#define _POSIX_C_SOURCE 200809L
#include <hsa/hsa.h>
#include <hsa/hsa_ven_amd_loader.h>
#include <stdbool.h>
#include <stdio.h>

#define REQUIRE(condition)                                                     \
  do {                                                                         \
    if (!(condition)) {                                                        \
      fprintf(stderr, "Loader extension check failed at line %d: %s\n",        \
              __LINE__, #condition);                                           \
      return 1;                                                                \
    }                                                                          \
  } while (0)

#define EXPECT(call, code)                                                     \
  do {                                                                         \
    hsa_status_t status = (call);                                              \
    if (status != (code)) {                                                    \
      fprintf(stderr, "%s:%d: %s returned %#x, expected %s\n", __FILE__,       \
              __LINE__, #call, (unsigned)status, #code);                       \
      return 1;                                                                \
    }                                                                          \
  } while (0)

static hsa_status_t stop_at_executable(hsa_executable_t executable,
                                       void *data) {
  *(hsa_executable_t *)data = executable;
  return HSA_STATUS_INFO_BREAK;
}

static hsa_status_t stop_at_object(hsa_executable_t executable,
                                   hsa_loaded_code_object_t object,
                                   void *data) {
  (void)executable;
  (void)object;
  (void)data;
  return HSA_STATUS_INFO_BREAK;
}

static hsa_status_t stop_at_symbol(hsa_executable_t executable,
                                   hsa_executable_symbol_t symbol, void *data) {
  (void)executable;
  (void)symbol;
  (void)data;
  return HSA_STATUS_INFO_BREAK;
}

static hsa_status_t stop_at_agent_symbol(hsa_executable_t executable,
                                         hsa_agent_t agent,
                                         hsa_executable_symbol_t symbol,
                                         void *data) {
  (void)agent;
  return stop_at_symbol(executable, symbol, data);
}

static hsa_status_t stop_at_code_symbol(hsa_code_object_t object,
                                        hsa_code_symbol_t symbol, void *data) {
  (void)object;
  (void)symbol;
  (void)data;
  return HSA_STATUS_INFO_BREAK;
}

// Call the exported functions directly outside a runtime lifetime. Extension
// tables are only retained and used while that lifetime is active.
static int check_uninitialized(void) {
  hsa_executable_t executable = {0};
  hsa_executable_symbol_t symbol = {0};
  hsa_loaded_code_object_t loaded = {0};
  hsa_code_object_reader_t reader = {0};
  hsa_code_object_t object = {0};
  hsa_code_symbol_t code_symbol = {0};
  hsa_agent_t agent = {0};
  size_t size = 0;
  unsigned value = 0;
  const void *host;
#define INACTIVE(call) EXPECT(call, HSA_STATUS_ERROR_NOT_INITIALIZED)
  INACTIVE(hsa_code_object_reader_create_from_memory(&value, sizeof(value),
                                                     &reader));
  INACTIVE(hsa_code_object_reader_destroy(reader));
  INACTIVE(hsa_code_object_deserialize(&value, sizeof(value), NULL, &object));
  INACTIVE(hsa_code_object_destroy(object));
  INACTIVE(hsa_code_object_get_info(object, HSA_CODE_OBJECT_INFO_TYPE, &value));
  INACTIVE(hsa_code_object_get_symbol(object, "missing", &code_symbol));
  INACTIVE(
      hsa_code_symbol_get_info(code_symbol, HSA_CODE_SYMBOL_INFO_TYPE, &value));
  INACTIVE(hsa_code_object_iterate_symbols(object, stop_at_code_symbol, NULL));
  INACTIVE(hsa_executable_create(
      HSA_PROFILE_BASE, HSA_EXECUTABLE_STATE_UNFROZEN, NULL, &executable));
  INACTIVE(hsa_executable_create_alt(HSA_PROFILE_BASE,
                                     HSA_DEFAULT_FLOAT_ROUNDING_MODE_NEAR, NULL,
                                     &executable));
  INACTIVE(
      hsa_executable_get_info(executable, HSA_EXECUTABLE_INFO_STATE, &value));
  INACTIVE(hsa_executable_load_program_code_object(executable, reader, NULL,
                                                   &loaded));
  INACTIVE(hsa_executable_load_agent_code_object(executable, agent, reader,
                                                 NULL, &loaded));
  INACTIVE(hsa_executable_load_code_object(executable, agent, object, NULL));
  INACTIVE(hsa_executable_validate(executable, &value));
  INACTIVE(
      hsa_executable_get_symbol_by_name(executable, "missing", NULL, &symbol));
  INACTIVE(hsa_executable_get_symbol(executable, NULL, "missing", agent, 0,
                                     &symbol));
  INACTIVE(hsa_executable_symbol_get_info(
      symbol, HSA_EXECUTABLE_SYMBOL_INFO_TYPE, &value));
  INACTIVE(hsa_executable_global_variable_define(executable, "value", &value));
  INACTIVE(hsa_executable_agent_global_variable_define(executable, agent,
                                                       "value", &value));
  INACTIVE(hsa_executable_readonly_variable_define(executable, agent, "value",
                                                   &value));
  INACTIVE(hsa_executable_iterate_symbols(executable, stop_at_symbol, NULL));
  INACTIVE(hsa_executable_iterate_agent_symbols(executable, agent,
                                                stop_at_agent_symbol, NULL));
  INACTIVE(
      hsa_executable_iterate_program_symbols(executable, stop_at_symbol, NULL));
  INACTIVE(hsa_ven_amd_loader_query_segment_descriptors(NULL, &size));
  INACTIVE(hsa_ven_amd_loader_query_host_address(&value, &host));
  INACTIVE(hsa_ven_amd_loader_query_executable(&value, &executable));
  INACTIVE(
      hsa_ven_amd_loader_iterate_executables(stop_at_executable, &executable));
  INACTIVE(hsa_ven_amd_loader_executable_iterate_loaded_code_objects(
      executable, stop_at_object, NULL));
  INACTIVE(hsa_ven_amd_loader_loaded_code_object_get_info(
      loaded, HSA_VEN_AMD_LOADER_LOADED_CODE_OBJECT_INFO_KIND, &value));
  INACTIVE(hsa_ven_amd_loader_code_object_reader_get_load_size(reader, &size));
#undef INACTIVE
  return 0;
}

static int check_readers(const hsa_ven_amd_loader_1_04_pfn_t *api) {
  hsa_code_object_reader_t reader = {0};
  size_t size = 42;
  unsigned bytes = 0;
  FILE *file = tmpfile();
  REQUIRE(file);
  int fd = fileno(file);
  EXPECT(hsa_code_object_reader_create_from_file(fd, &reader),
         HSA_STATUS_ERROR_INVALID_CODE_OBJECT);
  EXPECT(
      api->hsa_ven_amd_loader_code_object_reader_create_from_file_with_offset_size(
          -1, 0, 1, &reader),
      HSA_STATUS_ERROR_INVALID_FILE);
  EXPECT(
      api->hsa_ven_amd_loader_code_object_reader_create_from_file_with_offset_size(
          fd, 0, 0, &reader),
      HSA_STATUS_ERROR_INVALID_CODE_OBJECT);
  EXPECT(
      api->hsa_ven_amd_loader_code_object_reader_create_from_file_with_offset_size(
          fd, 0, 1, NULL),
      HSA_STATUS_ERROR_INVALID_ARGUMENT);
  REQUIRE(fwrite(&bytes, sizeof(bytes), 1, file) == 1 && fflush(file) == 0);
  EXPECT(
      api->hsa_ven_amd_loader_code_object_reader_create_from_file_with_offset_size(
          fd, 1, sizeof(bytes), &reader),
      HSA_STATUS_ERROR_INVALID_CODE_OBJECT);
  REQUIRE(fclose(file) == 0);

  EXPECT(
      hsa_code_object_reader_create_from_memory(NULL, sizeof(bytes), &reader),
      HSA_STATUS_ERROR_INVALID_ARGUMENT);
  reader = (hsa_code_object_reader_t){0};
  EXPECT(hsa_code_object_reader_destroy(reader),
         HSA_STATUS_ERROR_INVALID_CODE_OBJECT_READER);
  EXPECT(
      api->hsa_ven_amd_loader_code_object_reader_get_load_size(reader, &size),
      HSA_STATUS_ERROR_INVALID_CODE_OBJECT_READER);
  // This provider snapshots memory at creation and decodes ELF on first use.
  EXPECT(
      hsa_code_object_reader_create_from_memory(&bytes, sizeof(bytes), &reader),
      HSA_STATUS_SUCCESS);
  EXPECT(api->hsa_ven_amd_loader_code_object_reader_get_load_size(reader, NULL),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  EXPECT(
      api->hsa_ven_amd_loader_code_object_reader_get_load_size(reader, &size),
      HSA_STATUS_ERROR_INVALID_CODE_OBJECT);
  REQUIRE(size == 42);
  EXPECT(hsa_code_object_reader_destroy(reader), HSA_STATUS_SUCCESS);
  return 0;
}

static int check_empty_queries(const hsa_ven_amd_loader_1_04_pfn_t *api) {
  hsa_executable_t executable = {0};
  hsa_loaded_code_object_t loaded = {0};
  hsa_ven_amd_loader_segment_descriptor_t descriptor;
  const void *host;
  size_t count = 0;
  unsigned kind;
  EXPECT(api->hsa_ven_amd_loader_query_segment_descriptors(NULL, NULL),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  EXPECT(api->hsa_ven_amd_loader_query_segment_descriptors(&descriptor, &count),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  count = 1;
  EXPECT(api->hsa_ven_amd_loader_query_segment_descriptors(NULL, &count),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  EXPECT(api->hsa_ven_amd_loader_query_host_address(NULL, &host),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  EXPECT(api->hsa_ven_amd_loader_query_host_address(&kind, &host),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  EXPECT(api->hsa_ven_amd_loader_query_executable(&kind, NULL),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  EXPECT(api->hsa_ven_amd_loader_iterate_executables(NULL, NULL),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  EXPECT(api->hsa_ven_amd_loader_executable_iterate_loaded_code_objects(
             executable, NULL, NULL),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  EXPECT(api->hsa_ven_amd_loader_executable_iterate_loaded_code_objects(
             executable, stop_at_object, NULL),
         HSA_STATUS_ERROR_INVALID_EXECUTABLE);
  EXPECT(api->hsa_ven_amd_loader_loaded_code_object_get_info(
             loaded, HSA_VEN_AMD_LOADER_LOADED_CODE_OBJECT_INFO_KIND, NULL),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  EXPECT(api->hsa_ven_amd_loader_loaded_code_object_get_info(
             loaded, HSA_VEN_AMD_LOADER_LOADED_CODE_OBJECT_INFO_KIND, &kind),
         HSA_STATUS_ERROR_INVALID_CODE_OBJECT);
  return 0;
}

static int check_invalid_code_handles(void) {
  hsa_code_object_t object = {0};
  hsa_code_symbol_t symbol = {0};
  unsigned value;
  EXPECT(hsa_code_object_deserialize(NULL, 0, NULL, &object),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  EXPECT(hsa_code_object_destroy(object), HSA_STATUS_ERROR_INVALID_CODE_OBJECT);
  EXPECT(hsa_code_object_get_info(object, HSA_CODE_OBJECT_INFO_TYPE, NULL),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  EXPECT(hsa_code_object_get_info(object, HSA_CODE_OBJECT_INFO_TYPE, &value),
         HSA_STATUS_ERROR_INVALID_CODE_OBJECT);
  EXPECT(hsa_code_object_get_symbol(object, "missing", &symbol),
         HSA_STATUS_ERROR_INVALID_CODE_OBJECT);
  EXPECT(hsa_code_symbol_get_info(symbol, HSA_CODE_SYMBOL_INFO_TYPE, NULL),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  EXPECT(hsa_code_symbol_get_info(symbol, HSA_CODE_SYMBOL_INFO_TYPE, &value),
         HSA_STATUS_ERROR_INVALID_CODE_SYMBOL);
  EXPECT(hsa_code_object_iterate_symbols(object, NULL, NULL),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  EXPECT(hsa_code_object_iterate_symbols(object, stop_at_code_symbol, NULL),
         HSA_STATUS_ERROR_INVALID_CODE_OBJECT);
  return 0;
}

static int check_rejected_loads(hsa_executable_t owner,
                                hsa_status_t reader_error,
                                hsa_status_t object_error) {
  hsa_code_object_reader_t reader = {0};
  hsa_code_object_t object = {0};
  hsa_agent_t agent = {0};
  EXPECT(
      hsa_executable_load_agent_code_object(owner, agent, reader, NULL, NULL),
      reader_error);
  EXPECT(hsa_executable_load_program_code_object(owner, reader, NULL, NULL),
         reader_error);
  EXPECT(hsa_executable_load_code_object(owner, agent, object, NULL),
         object_error);
  return 0;
}

static int check_executable_states(const hsa_ven_amd_loader_1_04_pfn_t *api) {
  hsa_executable_t invalid = {0}, executable, visited = {0};
  hsa_executable_symbol_t symbol = {0};
  hsa_agent_t agent = {0};
  unsigned value = 0;
  EXPECT(hsa_executable_create(HSA_PROFILE_BASE, HSA_EXECUTABLE_STATE_FROZEN,
                               NULL, NULL),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  EXPECT(hsa_executable_create_alt(HSA_PROFILE_BASE,
                                   HSA_DEFAULT_FLOAT_ROUNDING_MODE_NEAR, NULL,
                                   NULL),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  EXPECT(hsa_executable_get_info(invalid, HSA_EXECUTABLE_INFO_STATE, &value),
         HSA_STATUS_ERROR_INVALID_EXECUTABLE);
  EXPECT(hsa_executable_validate(invalid, &value),
         HSA_STATUS_ERROR_INVALID_EXECUTABLE);
  EXPECT(hsa_executable_freeze(invalid, NULL),
         HSA_STATUS_ERROR_INVALID_EXECUTABLE);
  EXPECT(hsa_executable_destroy(invalid), HSA_STATUS_ERROR_INVALID_EXECUTABLE);
  EXPECT(hsa_executable_get_symbol_by_name(invalid, "x", NULL, &symbol),
         HSA_STATUS_ERROR_INVALID_EXECUTABLE);
  EXPECT(hsa_executable_get_symbol(invalid, NULL, "x", agent, 0, &symbol),
         HSA_STATUS_ERROR_INVALID_EXECUTABLE);
  EXPECT(hsa_executable_symbol_get_info(symbol, HSA_EXECUTABLE_SYMBOL_INFO_TYPE,
                                        &value),
         HSA_STATUS_ERROR_INVALID_EXECUTABLE_SYMBOL);
  EXPECT(hsa_executable_iterate_symbols(invalid, stop_at_symbol, NULL),
         HSA_STATUS_ERROR_INVALID_EXECUTABLE);
  EXPECT(hsa_executable_iterate_program_symbols(invalid, stop_at_symbol, NULL),
         HSA_STATUS_ERROR_INVALID_EXECUTABLE);
  EXPECT(hsa_executable_global_variable_define(invalid, "x", &value),
         HSA_STATUS_ERROR_INVALID_EXECUTABLE);

  EXPECT(hsa_executable_create_alt(HSA_PROFILE_FULL,
                                   HSA_DEFAULT_FLOAT_ROUNDING_MODE_ZERO, NULL,
                                   &executable),
         HSA_STATUS_SUCCESS);
  EXPECT(
      api->hsa_ven_amd_loader_iterate_executables(stop_at_executable, &visited),
      HSA_STATUS_INFO_BREAK);
  REQUIRE(visited.handle == executable.handle);
  EXPECT(api->hsa_ven_amd_loader_executable_iterate_loaded_code_objects(
             executable, stop_at_object, NULL),
         HSA_STATUS_SUCCESS);
  EXPECT(
      hsa_executable_get_info(executable, HSA_EXECUTABLE_INFO_PROFILE, &value),
      HSA_STATUS_SUCCESS);
  REQUIRE(value == HSA_PROFILE_FULL);
  EXPECT(
      hsa_executable_get_info(
          executable, HSA_EXECUTABLE_INFO_DEFAULT_FLOAT_ROUNDING_MODE, &value),
      HSA_STATUS_SUCCESS);
  REQUIRE(value == HSA_DEFAULT_FLOAT_ROUNDING_MODE_ZERO);
  EXPECT(hsa_executable_get_info(executable, HSA_EXECUTABLE_INFO_STATE, NULL),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  EXPECT(hsa_executable_validate(executable, NULL),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  EXPECT(hsa_executable_get_symbol_by_name(executable, "x", NULL, &symbol),
         HSA_STATUS_ERROR_INVALID_SYMBOL_NAME);
  EXPECT(
      hsa_executable_get_symbol(executable, "module", "x", agent, 0, &symbol),
      HSA_STATUS_ERROR_INVALID_SYMBOL_NAME);
  EXPECT(
      hsa_executable_iterate_program_symbols(executable, stop_at_symbol, NULL),
      HSA_STATUS_SUCCESS);
  EXPECT(hsa_executable_iterate_agent_symbols(executable, agent,
                                              stop_at_agent_symbol, NULL),
         HSA_STATUS_ERROR_INVALID_AGENT);
  EXPECT(hsa_executable_iterate_symbols(executable, NULL, NULL),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  EXPECT(hsa_executable_iterate_agent_symbols(executable, agent, NULL, NULL),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  EXPECT(hsa_executable_iterate_program_symbols(executable, NULL, NULL),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  EXPECT(hsa_executable_agent_global_variable_define(executable, agent, "x",
                                                     &value),
         HSA_STATUS_ERROR_INVALID_AGENT);
  EXPECT(
      hsa_executable_readonly_variable_define(executable, agent, "x", &value),
      HSA_STATUS_ERROR_INVALID_AGENT);

  // Only a mutable executable reaches the input-handle lookup.
  REQUIRE(check_rejected_loads(invalid, HSA_STATUS_ERROR_INVALID_EXECUTABLE,
                               HSA_STATUS_ERROR_INVALID_EXECUTABLE) == 0);
  REQUIRE(check_rejected_loads(executable,
                               HSA_STATUS_ERROR_INVALID_CODE_OBJECT_READER,
                               HSA_STATUS_ERROR_INVALID_CODE_OBJECT) == 0);
  EXPECT(hsa_executable_freeze(executable, NULL), HSA_STATUS_SUCCESS);
  REQUIRE(check_rejected_loads(executable, HSA_STATUS_ERROR_FROZEN_EXECUTABLE,
                               HSA_STATUS_ERROR_FROZEN_EXECUTABLE) == 0);
  EXPECT(hsa_executable_destroy(executable), HSA_STATUS_SUCCESS);
  EXPECT(hsa_executable_create(HSA_PROFILE_BASE, HSA_EXECUTABLE_STATE_FROZEN,
                               NULL, &executable),
         HSA_STATUS_SUCCESS);
  EXPECT(hsa_executable_freeze(executable, NULL),
         HSA_STATUS_ERROR_FROZEN_EXECUTABLE);
  EXPECT(hsa_executable_destroy(executable), HSA_STATUS_SUCCESS);
  return 0;
}

int main(void) {
  REQUIRE(check_uninitialized() == 0);
  hsa_status_t initialized = hsa_init();
  if (initialized != HSA_STATUS_SUCCESS) {
    fprintf(stderr, "CPU-only HSA initialization unavailable: %#x\n",
            (unsigned)initialized);
    return 77;
  }

  // Distinguish an invalid descriptor from a missing output location.
  hsa_code_object_reader_t reader;
  REQUIRE(hsa_code_object_reader_create_from_file(-1, &reader) ==
          HSA_STATUS_ERROR_INVALID_FILE);
  FILE *file = tmpfile();
  REQUIRE(file != NULL);
  REQUIRE(hsa_code_object_reader_create_from_file(fileno(file), NULL) ==
          HSA_STATUS_ERROR_INVALID_ARGUMENT);
  REQUIRE(fclose(file) == 0);

  bool supported = false;
  REQUIRE(hsa_system_extension_supported(HSA_EXTENSION_AMD_LOADER, 1, 4,
                                         &supported) == HSA_STATUS_SUCCESS);
  REQUIRE(supported);
  hsa_ven_amd_loader_1_04_pfn_t table = {0};
  REQUIRE(hsa_system_get_extension_table(HSA_EXTENSION_AMD_LOADER, 1, 4,
                                         &table) == HSA_STATUS_SUCCESS);
  REQUIRE(table.hsa_ven_amd_loader_query_host_address != NULL);
  REQUIRE(table.hsa_ven_amd_loader_query_segment_descriptors != NULL);
  REQUIRE(table.hsa_ven_amd_loader_query_executable != NULL);
  REQUIRE(table.hsa_ven_amd_loader_executable_iterate_loaded_code_objects !=
          NULL);
  REQUIRE(table.hsa_ven_amd_loader_loaded_code_object_get_info != NULL);
  REQUIRE(table.hsa_ven_amd_loader_iterate_executables != NULL);
  REQUIRE(
      table
          .hsa_ven_amd_loader_code_object_reader_create_from_file_with_offset_size !=
      NULL);
  REQUIRE(table.hsa_ven_amd_loader_code_object_reader_get_load_size != NULL);
  REQUIRE(
      table.hsa_ven_amd_loader_executable_load_agent_code_object_at_address !=
      NULL);
  REQUIRE(hsa_system_extension_supported(HSA_EXTENSION_AMD_LOADER, 1, 5,
                                         &supported) == HSA_STATUS_SUCCESS);
  REQUIRE(!supported);
  REQUIRE(check_readers(&table) == 0);
  REQUIRE(check_empty_queries(&table) == 0);
  REQUIRE(check_invalid_code_handles() == 0);
  REQUIRE(check_executable_states(&table) == 0);
  REQUIRE(hsa_shut_down() == HSA_STATUS_SUCCESS);
  return 0;
}
