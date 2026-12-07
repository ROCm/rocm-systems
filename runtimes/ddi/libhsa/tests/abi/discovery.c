// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/* Cross-check discovery through the public agent, ISA and system interfaces. */
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <hsa/hsa_ext_finalize.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(expr)                                                            \
  do {                                                                         \
    if (!(expr)) {                                                             \
      fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr);               \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)
#define OK(expr) CHECK((expr) == HSA_STATUS_SUCCESS)
#define COUNT(a) (sizeof(a) / sizeof((a)[0]))

/* The optional HSAIL plugin is absent. Its exported compatibility
   functions must leave caller outputs alone even after HSA starts. */
static void check_absent_finalizer(void) {
  const hsa_status_t absent = HSA_STATUS_ERROR_NOT_INITIALIZED;
  hsa_ext_program_t program = {.handle = UINT64_MAX};
  hsa_code_object_t object = {.handle = UINT64_MAX};
  hsa_profile_t profile = HSA_PROFILE_FULL;
  bool supported = true;
  OK(hsa_system_extension_supported(HSA_EXTENSION_FINALIZER, 1, 0, &supported));
  CHECK(!supported);
  CHECK(hsa_ext_program_create(HSA_MACHINE_MODEL_LARGE, HSA_PROFILE_BASE,
                               HSA_DEFAULT_FLOAT_ROUNDING_MODE_NEAR, NULL,
                               &program) == absent);
  CHECK(program.handle == UINT64_MAX);
  CHECK(hsa_ext_program_get_info(program, HSA_EXT_PROGRAM_INFO_PROFILE,
                                 &profile) == absent);
  CHECK(profile == HSA_PROFILE_FULL);
  CHECK(hsa_ext_program_add_module(program, NULL) == absent);
  CHECK(hsa_ext_program_iterate_modules(program, NULL, NULL) == absent);
  hsa_ext_control_directives_t directives = {0};
  CHECK(hsa_ext_program_finalize(program, (hsa_isa_t){0}, 0, directives, NULL,
                                 HSA_CODE_OBJECT_TYPE_PROGRAM, &object) == absent);
  CHECK(object.handle == UINT64_MAX);
  CHECK(hsa_ext_program_destroy(program) == absent);
}

static void check_system(void) {
  uint16_t major, minor;
  uint64_t before, after, frequency, wait;
  hsa_machine_model_t model;
  hsa_endianness_t endian;
  OK(hsa_system_get_info(HSA_SYSTEM_INFO_VERSION_MAJOR, &major));
  OK(hsa_system_get_info(HSA_SYSTEM_INFO_VERSION_MINOR, &minor));
  CHECK(major == 1 && minor > 0);
  OK(hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP, &before));
  OK(hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &frequency));
  OK(hsa_system_get_info(HSA_SYSTEM_INFO_SIGNAL_MAX_WAIT, &wait));
  OK(hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP, &after));
  CHECK(after >= before && frequency && wait);
  OK(hsa_system_get_info(HSA_SYSTEM_INFO_ENDIANNESS, &endian));
  OK(hsa_system_get_info(HSA_SYSTEM_INFO_MACHINE_MODEL, &model));
  CHECK(endian == HSA_ENDIANNESS_LITTLE && model == HSA_MACHINE_MODEL_LARGE);
  const hsa_system_info_t flags[] = {
      HSA_AMD_SYSTEM_INFO_SVM_SUPPORTED,
      HSA_AMD_SYSTEM_INFO_SVM_ACCESSIBLE_BY_DEFAULT,
      HSA_AMD_SYSTEM_INFO_MWAITX_ENABLED,
      HSA_AMD_SYSTEM_INFO_DMABUF_SUPPORTED,
      HSA_AMD_SYSTEM_INFO_VIRTUAL_MEM_API_SUPPORTED,
      HSA_AMD_SYSTEM_INFO_XNACK_ENABLED,
      HSA_AMD_SYSTEM_INFO_FABRIC_HANDLES_SUPPORTED,
      HSA_AMD_SYSTEM_INFO_HOST_ALLOC_DMA_BUF_SUPPORTED};
  for (size_t i = 0; i < COUNT(flags); ++i) {
    unsigned char value[8];
    memset(value, 0xa5, sizeof(value));
    OK(hsa_system_get_info(flags[i], value));
    CHECK(value[0] <= 1 && value[1] == 0xa5);
  }
  OK(hsa_system_get_info(HSA_AMD_SYSTEM_INFO_EXT_VERSION_MAJOR, &major));
  OK(hsa_system_get_info(HSA_AMD_SYSTEM_INFO_EXT_VERSION_MINOR, &minor));
  CHECK(major == 1 && minor >= 41);
  CHECK(hsa_system_get_info(HSA_SYSTEM_INFO_VERSION_MAJOR, NULL) ==
        HSA_STATUS_ERROR_INVALID_ARGUMENT);
  CHECK(hsa_system_get_info((hsa_system_info_t)0x7fff, &major) ==
        HSA_STATUS_ERROR_INVALID_ARGUMENT);
}

static void invalid_extensions(hsa_agent_t agent) {
  /* An undefined identifier is a bad argument even when the requested
     version would be valid for a different extension. Test both ID gaps. */
  const uint16_t invalid[] = {HSA_EXTENSION_STD_LAST + 1,
                              HSA_AMD_LAST_EXTENSION + 1};
  bool supported;
  uint16_t minor;
  for (size_t i = 0; i < COUNT(invalid); ++i) {
    const uint16_t id = invalid[i];
    const char *name = NULL;
    CHECK(hsa_extension_get_name(id, &name) == HSA_STATUS_ERROR_INVALID_ARGUMENT);
    CHECK(hsa_system_extension_supported(id, 1, 0, &supported) ==
          HSA_STATUS_ERROR_INVALID_ARGUMENT);
    CHECK(hsa_system_major_extension_supported(id, 1, &minor, &supported) ==
          HSA_STATUS_ERROR_INVALID_ARGUMENT);
    CHECK(hsa_agent_extension_supported(id, agent, 1, 0, &supported) ==
          HSA_STATUS_ERROR_INVALID_ARGUMENT);
    CHECK(hsa_agent_major_extension_supported(id, agent, 1, &minor, &supported) ==
          HSA_STATUS_ERROR_INVALID_ARGUMENT);
    uintptr_t table = 23;
    CHECK(hsa_system_get_extension_table(id, 1, 0, &table) ==
          HSA_STATUS_ERROR_INVALID_ARGUMENT);
    CHECK(hsa_system_get_major_extension_table(id, 1, sizeof(table), &table) ==
          HSA_STATUS_ERROR_INVALID_ARGUMENT);
    CHECK(table == 23);
  }

  /* A missing output is invalid even for an unsupported major version. */
  CHECK(hsa_system_major_extension_supported(HSA_EXTENSION_IMAGES, UINT16_MAX,
                                             NULL, &supported) ==
        HSA_STATUS_ERROR_INVALID_ARGUMENT);
  CHECK(hsa_agent_major_extension_supported(HSA_EXTENSION_IMAGES, agent,
                                            UINT16_MAX, NULL, &supported) ==
        HSA_STATUS_ERROR_INVALID_ARGUMENT);
}

static void check_extensions(hsa_agent_t agent) {
  invalid_extensions(agent);
  const uint16_t ids[] = {HSA_EXTENSION_FINALIZER,
                          HSA_EXTENSION_IMAGES,
                          HSA_EXTENSION_PERFORMANCE_COUNTERS,
                          HSA_EXTENSION_PROFILING_EVENTS,
                          HSA_EXTENSION_AMD_PROFILER,
                          HSA_EXTENSION_AMD_LOADER,
                          HSA_EXTENSION_AMD_AQLPROFILE,
                          HSA_EXTENSION_AMD_PC_SAMPLING};
  uint8_t system[128], local[128];
  OK(hsa_system_get_info(HSA_SYSTEM_INFO_EXTENSIONS, system));
  OK(hsa_agent_get_info(agent, HSA_AGENT_INFO_EXTENSIONS, local));
  for (size_t i = 0; i < COUNT(ids); ++i) {
    uint16_t id = ids[i], minor;
    bool supported, legacy;
    const char *name = NULL;
    OK(hsa_extension_get_name(id, &name));
    CHECK(name && strncmp(name, "HSA_EXTENSION_", 14) == 0);
    OK(hsa_system_major_extension_supported(id, 1, &minor, &supported));
    OK(hsa_system_extension_supported(id, 1, 0, &legacy));
    CHECK(supported == legacy &&
          supported == !!(system[id / 8] & (1u << (id % 8))));
    OK(hsa_agent_major_extension_supported(id, agent, 1, &minor, &supported));
    OK(hsa_agent_extension_supported(id, agent, 1, 0, &legacy));
    CHECK(supported == legacy &&
          supported == !!(local[id / 8] & (1u << (id % 8))));
    OK(hsa_agent_major_extension_supported(id, agent, UINT16_MAX, &minor,
                                           &supported));
    CHECK(!supported);
    OK(hsa_system_major_extension_supported(id, UINT16_MAX, &minor,
                                            &supported));
    CHECK(!supported);
  }
}

/* A fixed-size query must overwrite the same bytes from either initial
 * pattern, leaving every byte after the advertised result unchanged. Only
 * use this for stable, padding-free values. */
struct attribute {
  unsigned id;
  size_t size;
  const char *name;
};
#define ATTR(id, type)                                                         \
  { id, sizeof(type), #id }
#define AMD(id, type) ATTR(HSA_AMD_AGENT_INFO_##id, type)
static void check_widths(hsa_agent_t agent, const struct attribute *fields,
                         size_t count) {
  for (size_t i = 0; i < count; ++i) {
    _Alignas(max_align_t) unsigned char a[144], b[144];
    memset(a, 0xa5, sizeof(a));
    memset(b, 0x5a, sizeof(b));
    size_t size = fields[i].size;
    CHECK(size < sizeof(a));
    hsa_status_t status = hsa_agent_get_info(agent, fields[i].id, a);
    if (status != HSA_STATUS_SUCCESS) {
      fprintf(stderr, "%s returned %#x\n", fields[i].name, status);
      exit(1);
    }
    OK(hsa_agent_get_info(agent, fields[i].id, b));
    for (size_t j = 0; j < sizeof(a); ++j) {
      if (j < size ? a[j] != b[j] : a[j] != 0xa5 || b[j] != 0x5a) {
        fprintf(stderr, "%s expected %zu bytes, mismatch at %zu\n",
                fields[i].name, size, j);
        exit(1);
      }
    }
  }
}

static hsa_status_t wavefront(hsa_wavefront_t wave, void *data) {
  uint32_t size;
  OK(hsa_wavefront_get_info(wave, HSA_WAVEFRONT_INFO_SIZE, &size));
  CHECK(size == *(uint32_t *)data);
  CHECK(hsa_wavefront_get_info(wave, (hsa_wavefront_info_t)99, &size) ==
        HSA_STATUS_ERROR_INVALID_ARGUMENT);
  return HSA_STATUS_INFO_BREAK;
}

struct discovery {
  hsa_agent_t agent;
  unsigned isas;
};

static hsa_status_t isa_info(hsa_isa_t isa, void *data) {
  struct discovery *d = data;
  uint32_t length;
  OK(hsa_isa_get_info_alt(isa, HSA_ISA_INFO_NAME_LENGTH, &length));
  CHECK(length && length < 1024);
  char name[1025];
  name[length] = '!';
  OK(hsa_isa_get_info_alt(isa, HSA_ISA_INFO_NAME, name));
  CHECK(name[length] == '!' && !memchr(name, 0, length));
  name[length] = 0;
  hsa_isa_t found;
  OK(hsa_isa_from_name(name, &found));
  CHECK(found.handle == isa.handle);
  bool compatible = false;
  OK(hsa_isa_compatible(found, isa, &compatible));
  CHECK(compatible);
  if (!d->isas++) {
    OK(hsa_agent_get_info(d->agent, HSA_AGENT_INFO_ISA, &found));
    CHECK(found.handle == isa.handle);
  }
  bool models[2], profiles[2], defaults[3], base[3], fast;
  OK(hsa_isa_get_info_alt(isa, HSA_ISA_INFO_MACHINE_MODELS, models));
  OK(hsa_isa_get_info_alt(isa, HSA_ISA_INFO_PROFILES, profiles));
  OK(hsa_isa_get_info_alt(isa, HSA_ISA_INFO_DEFAULT_FLOAT_ROUNDING_MODES,
                          defaults));
  OK(hsa_isa_get_info_alt(
      isa, HSA_ISA_INFO_BASE_PROFILE_DEFAULT_FLOAT_ROUNDING_MODES, base));
  OK(hsa_isa_get_info_alt(isa, HSA_ISA_INFO_FAST_F16_OPERATION, &fast));
  CHECK(models[HSA_MACHINE_MODEL_LARGE] && profiles[HSA_PROFILE_BASE] && fast);
  CHECK(defaults[HSA_DEFAULT_FLOAT_ROUNDING_MODE_NEAR]);
  CHECK(!base[HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT] && (base[1] || base[2]));
  uint32_t conventions, width, waves, barriers, agent_width;
  OK(hsa_isa_get_info(isa, HSA_ISA_INFO_CALL_CONVENTION_COUNT, 0,
                      &conventions));
  CHECK(conventions == 1);
  OK(hsa_isa_get_info(isa, HSA_ISA_INFO_CALL_CONVENTION_INFO_WAVEFRONT_SIZE, 0,
                      &width));
  OK(hsa_isa_get_info(
      isa, HSA_ISA_INFO_CALL_CONVENTION_INFO_WAVEFRONTS_PER_COMPUTE_UNIT, 0,
      &waves));
  CHECK(hsa_isa_get_info(isa, HSA_ISA_INFO_CALL_CONVENTION_INFO_WAVEFRONT_SIZE,
                         conventions,
                         &width) == HSA_STATUS_ERROR_INVALID_INDEX);
  OK(hsa_agent_get_info(d->agent, HSA_AGENT_INFO_WAVEFRONT_SIZE, &agent_width));
  CHECK(waves && width && width == agent_width);
  CHECK(hsa_isa_iterate_wavefronts(isa, wavefront, &width) ==
        HSA_STATUS_INFO_BREAK);
  uint16_t dims[3], policy, agent_policy;
  uint32_t group;
  uint64_t grid;
  hsa_dim3_t grid_dims;
  OK(hsa_isa_get_info_alt(isa, HSA_ISA_INFO_WORKGROUP_MAX_DIM, dims));
  OK(hsa_isa_get_info_alt(isa, HSA_ISA_INFO_WORKGROUP_MAX_SIZE, &group));
  OK(hsa_isa_get_info_alt(isa, HSA_ISA_INFO_GRID_MAX_DIM, &grid_dims));
  OK(hsa_isa_get_info_alt(isa, HSA_ISA_INFO_GRID_MAX_SIZE, &grid));
  OK(hsa_isa_get_info_alt(isa, HSA_ISA_INFO_FBARRIER_MAX_SIZE, &barriers));
  CHECK(barriers >= 32 && grid >= group && group > 0);
  CHECK(dims[0] <= group && dims[1] <= group && dims[2] <= group);
  CHECK(grid_dims.x >= dims[0] && grid_dims.y >= dims[1] &&
        grid_dims.z >= dims[2]);
  OK(hsa_isa_get_exception_policies(isa, HSA_PROFILE_BASE, &policy));
  OK(hsa_agent_get_exception_policies(d->agent, HSA_PROFILE_BASE,
                                      &agent_policy));
  CHECK(policy == agent_policy);
  const hsa_fp_type_t types[] = {HSA_FP_TYPE_16, HSA_FP_TYPE_32,
                                 HSA_FP_TYPE_64};
  for (size_t i = 0; i < COUNT(types); ++i) {
    hsa_round_method_t method;
    OK(hsa_isa_get_round_method(isa, types[i], HSA_FLUSH_MODE_FTZ, &method));
    CHECK(method == HSA_ROUND_METHOD_SINGLE);
    OK(hsa_isa_get_round_method(isa, types[i], HSA_FLUSH_MODE_NON_FTZ,
                                &method));
    CHECK(method == HSA_ROUND_METHOD_SINGLE);
  }
  return HSA_STATUS_SUCCESS;
}

static void check_gpu(hsa_agent_t agent) {
  static const struct attribute gpu[] = {
      ATTR(HSA_AGENT_INFO_DEFAULT_FLOAT_ROUNDING_MODE,
           hsa_default_float_rounding_mode_t),
      ATTR(HSA_AGENT_INFO_BASE_PROFILE_DEFAULT_FLOAT_ROUNDING_MODES, uint32_t),
      ATTR(HSA_AGENT_INFO_FAST_F16_OPERATION, bool),
      ATTR(HSA_AGENT_INFO_WORKGROUP_MAX_DIM, uint16_t[3]),
      ATTR(HSA_AGENT_INFO_WORKGROUP_MAX_SIZE, uint32_t),
      ATTR(HSA_AGENT_INFO_GRID_MAX_DIM, hsa_dim3_t),
      ATTR(HSA_AGENT_INFO_GRID_MAX_SIZE, uint32_t),
      ATTR(HSA_AGENT_INFO_FBARRIER_MAX_SIZE, uint32_t),
      ATTR(HSA_AGENT_INFO_QUEUES_MAX, uint32_t),
      ATTR(HSA_AGENT_INFO_QUEUE_TYPE, hsa_queue_type32_t),
      AMD(MEMORY_WIDTH, uint32_t),
      AMD(MEMORY_MAX_FREQUENCY, uint32_t),
      AMD(MAX_WAVES_PER_CU, uint32_t),
      AMD(NUM_SIMDS_PER_CU, uint32_t),
      AMD(NUM_SHADER_ENGINES, uint32_t),
      AMD(NUM_SHADER_ARRAYS_PER_SE, uint32_t),
      AMD(COOPERATIVE_QUEUES, bool),
      AMD(HDP_FLUSH, hsa_amd_hdp_flush_t),
      AMD(HAS_EXPERT_SCHED_MODE, bool),
      AMD(ASIC_REVISION, uint32_t),
      AMD(SVM_DIRECT_HOST_ACCESS, bool),
      AMD(COOPERATIVE_COMPUTE_UNIT_COUNT, uint32_t),
      AMD(ASIC_FAMILY_ID, uint32_t),
      AMD(UCODE_VERSION, uint32_t),
      AMD(SDMA_UCODE_VERSION, uint32_t),
      AMD(NUM_SDMA_ENG, uint32_t),
      AMD(NUM_SDMA_XGMI_ENG, uint32_t),
      AMD(IOMMU_SUPPORT, hsa_amd_iommu_version_t),
      AMD(NUM_XCC, uint32_t),
      AMD(DRIVER_UID, uint32_t),
      AMD(MEMORY_PROPERTIES, uint8_t[8]),
      AMD(AQL_EXTENSIONS, uint8_t[8]),
      AMD(SCRATCH_LIMIT_MAX, uint64_t),
      AMD(SCRATCH_LIMIT_CURRENT, uint64_t),
      AMD(PM4_EMULATION, bool),
      AMD(CUID, uint8_t[16]),
      AMD(KERNEL_WG_MAX_SIZE, uint64_t),
      AMD(KERNEL_CLUSTER_MAX_DIM, hsa_amd_dim3_t),
      AMD(KERNEL_CLUSTER_MAX_SIZE, uint64_t),
      AMD(CLUSTER_MAX_DIM, hsa_amd_dim3_t),
      AMD(CLUSTER_MAX_SIZE, uint64_t),
      AMD(KERNEL_WG_MAX_DIM, hsa_amd_dim3_t),
      AMD(MAX_DATA_PREFETCH_REGIONS, uint32_t),
      AMD(HOST_ALLOC_DMABUF_SUPPORTED, bool),
      AMD(PCIE_STORES_NEED_FLUSH, bool),
      AMD(HOST_ATOMICS_SUPPORTED, bool)};
  check_widths(agent, gpu, COUNT(gpu));
  uint32_t min, max;
  OK(hsa_agent_get_info(agent, HSA_AGENT_INFO_QUEUE_MIN_SIZE, &min));
  OK(hsa_agent_get_info(agent, HSA_AGENT_INFO_QUEUE_MAX_SIZE, &max));
  CHECK(min && min <= max && !(min & (min - 1)) && !(max & (max - 1)));
  hsa_agent_t nearest;
  hsa_device_type_t type;
  OK(hsa_agent_get_info(agent, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_NEAREST_CPU,
                        &nearest));
  OK(hsa_agent_get_info(nearest, HSA_AGENT_INFO_DEVICE, &type));
  CHECK(type == HSA_DEVICE_TYPE_CPU);
  uint64_t available, frequency;
  hsa_amd_clock_counters_t counters;
  OK(hsa_agent_get_info(
      agent, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_MEMORY_AVAIL, &available));
  OK(hsa_agent_get_info(
      agent, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_TIMESTAMP_FREQUENCY,
      &frequency));
  OK(hsa_agent_get_info(
      agent, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_CLOCK_COUNTERS, &counters));
  CHECK(frequency && counters.system_clock_frequency);
  size_t limit, before, after, too_large = SIZE_MAX;
  hsa_agent_info_t request =
      (hsa_agent_info_t)HSA_AMD_AGENT_INFO_REQUEST_PERSISTING_L2_CACHE_SIZE;
  OK(hsa_agent_get_info(
      agent, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_MAX_PERSISTING_L2_CACHE_SIZE,
      &limit));
  OK(hsa_agent_get_info(agent, request, &before));
  CHECK(before <= limit && limit < too_large);
  CHECK(hsa_amd_agent_set_attribute(
            agent, HSA_AMD_AGENT_ATTRIBUTE_REQUEST_PERSISTING_L2_CACHE_SIZE,
            &too_large) == HSA_STATUS_ERROR_INVALID_ARGUMENT);
  OK(hsa_agent_get_info(agent, request, &after));
  CHECK(before == after);
  struct discovery d = {.agent = agent};
  OK(hsa_agent_iterate_isas(agent, isa_info, &d));
  CHECK(d.isas);
}

struct cache_visit {
  uint32_t previous;
  unsigned count;
  hsa_status_t result;
};

static hsa_status_t inspect_cache(hsa_cache_t cache, void *data) {
  struct cache_visit *visit = data;
  uint8_t level[8];
  uint32_t size[2] = {0, UINT32_MAX}, length[2] = {0, UINT32_MAX};
  memset(level, 0xa5, sizeof(level));
  OK(hsa_cache_get_info(cache, HSA_CACHE_INFO_LEVEL, level));
  CHECK(level[0] > 0 && level[0] >= visit->previous);
  for (size_t i = 1; i < sizeof(level); ++i)
    CHECK(level[i] == 0xa5);
  visit->previous = level[0];
  ++visit->count;
  OK(hsa_cache_get_info(cache, HSA_CACHE_INFO_SIZE, size));
  OK(hsa_cache_get_info(cache, HSA_CACHE_INFO_NAME_LENGTH, length));
  CHECK(size[1] == UINT32_MAX && length[1] == UINT32_MAX);
  char *name = malloc((size_t)length[0] + 2);
  CHECK(name);
  memset(name, '!', (size_t)length[0] + 2);
  OK(hsa_cache_get_info(cache, HSA_CACHE_INFO_NAME, name));
  CHECK(memchr(name, 0, (size_t)length[0] + 1) == name + length[0]);
  CHECK(name[length[0] + 1] == '!');
  free(name);
  CHECK(hsa_cache_get_info(cache, HSA_CACHE_INFO_SIZE, NULL) ==
        HSA_STATUS_ERROR_INVALID_ARGUMENT);
  CHECK(hsa_cache_get_info(cache, (hsa_cache_info_t)UINT32_MAX, size) ==
        HSA_STATUS_ERROR_INVALID_ARGUMENT);
  return visit->result;
}

static void check_caches(hsa_agent_t agent) {
  struct cache_visit visit = {0};
  CHECK(hsa_agent_iterate_caches(agent, NULL, NULL) ==
        HSA_STATUS_ERROR_INVALID_ARGUMENT);
  CHECK(hsa_agent_iterate_caches((hsa_agent_t){0}, inspect_cache, &visit) ==
        HSA_STATUS_ERROR_INVALID_AGENT);
  uint32_t size;
  CHECK(hsa_cache_get_info((hsa_cache_t){0}, HSA_CACHE_INFO_SIZE, &size) ==
        HSA_STATUS_ERROR_INVALID_CACHE);
  OK(hsa_agent_iterate_caches(agent, inspect_cache, &visit));
  if (visit.count) {
    const hsa_status_t stops[] = {HSA_STATUS_INFO_BREAK, HSA_STATUS_ERROR};
    for (size_t i = 0; i < COUNT(stops); ++i) {
      visit = (struct cache_visit){.result = stops[i]};
      CHECK(hsa_agent_iterate_caches(agent, inspect_cache, &visit) == stops[i]);
      CHECK(visit.count == 1);
    }
  }
}

/* Stop at the first matching agent. Nested traversals must propagate their
   own callback results without advancing the outer traversal. */
struct search {
  hsa_device_type_t type;
  unsigned agents, regions, pools;
};

static hsa_status_t first_region(hsa_region_t region, void *data) {
  hsa_region_segment_t segment;
  OK(hsa_region_get_info(region, HSA_REGION_INFO_SEGMENT, &segment));
  ++((struct search *)data)->regions;
  return HSA_STATUS_INFO_BREAK;
}

static hsa_status_t first_pool(hsa_amd_memory_pool_t pool, void *data) {
  hsa_amd_segment_t segment;
  OK(hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_SEGMENT,
                                  &segment));
  ++((struct search *)data)->pools;
  return HSA_STATUS_ERROR;
}

static hsa_status_t first_agent(hsa_agent_t agent, void *data) {
  struct search *search = data;
  hsa_device_type_t type;
  CHECK(!search->agents);
  OK(hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type));
  if (type != search->type)
    return HSA_STATUS_SUCCESS;
  ++search->agents;
  CHECK(hsa_agent_iterate_regions(agent, first_region, data) ==
        HSA_STATUS_INFO_BREAK);
  CHECK(hsa_amd_agent_iterate_memory_pools(agent, first_pool, data) ==
        HSA_STATUS_ERROR);
  return HSA_STATUS_INFO_BREAK;
}

static hsa_status_t inspect(hsa_agent_t agent, void *data) {
  static const struct attribute common[] = {
      ATTR(HSA_AGENT_INFO_NAME, char[64]),
      ATTR(HSA_AGENT_INFO_VENDOR_NAME, char[64]),
      ATTR(HSA_AGENT_INFO_FEATURE, hsa_agent_feature_t),
      ATTR(HSA_AGENT_INFO_MACHINE_MODEL, hsa_machine_model_t),
      ATTR(HSA_AGENT_INFO_PROFILE, hsa_profile_t),
      ATTR(HSA_AGENT_INFO_NODE, uint32_t),
      ATTR(HSA_AGENT_INFO_CACHE_SIZE, uint32_t[4]),
      ATTR(HSA_AGENT_INFO_VERSION_MAJOR, uint16_t),
      ATTR(HSA_AGENT_INFO_VERSION_MINOR, uint16_t),
      AMD(CHIP_ID, uint32_t),
      AMD(CACHELINE_SIZE, uint32_t),
      AMD(COMPUTE_UNIT_COUNT, uint32_t),
      AMD(MAX_CLOCK_FREQUENCY, uint32_t),
      AMD(DRIVER_NODE_ID, uint32_t),
      AMD(MAX_ADDRESS_WATCH_POINTS, uint32_t),
      AMD(BDFID, uint32_t),
      AMD(DOMAIN, uint32_t),
      AMD(PRODUCT_NAME, char[64]),
      AMD(UUID, char[21])};
  check_widths(agent, common, COUNT(common));
  CHECK(hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, NULL) ==
        HSA_STATUS_ERROR_INVALID_ARGUMENT);
  uint64_t untouched = UINT64_MAX;
  CHECK(hsa_agent_get_info(agent, (hsa_agent_info_t)UINT32_MAX, &untouched) ==
        HSA_STATUS_ERROR_INVALID_ARGUMENT);
  CHECK(untouched == UINT64_MAX);
  check_extensions(agent);
  check_caches(agent);
  hsa_device_type_t type;
  OK(hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type));
  CHECK(type == HSA_DEVICE_TYPE_CPU || type == HSA_DEVICE_TYPE_GPU);
  ((unsigned *)data)[type]++;
  if (type == HSA_DEVICE_TYPE_GPU) {
    check_gpu(agent);
  } else {
    uint64_t bytes;
    CHECK(hsa_agent_get_info(agent,
                             (hsa_agent_info_t)HSA_AMD_AGENT_INFO_MEMORY_AVAIL,
                             &bytes) == HSA_STATUS_ERROR_INVALID_ARGUMENT);
  }
  return HSA_STATUS_SUCCESS;
}

int main(int argc, char **argv) {
  bool gpu = argc == 2 && !strcmp(argv[1], "--gpu");
  CHECK(gpu || argc == 1);
  unsigned counts[2] = {0};
  OK(hsa_init());
  check_system();
  check_absent_finalizer();
  OK(hsa_iterate_agents(inspect, counts));
  CHECK(counts[HSA_DEVICE_TYPE_CPU] && !!counts[HSA_DEVICE_TYPE_GPU] == gpu);
  for (unsigned i = 0; i < COUNT(counts); ++i) {
    if (!counts[i])
      continue;
    struct search search = {.type = (hsa_device_type_t)i};
    CHECK(hsa_iterate_agents(first_agent, &search) == HSA_STATUS_INFO_BREAK);
    CHECK(search.agents == 1 && search.regions == 1 && search.pools == 1);
  }
  OK(hsa_shut_down());
  return 0;
}
