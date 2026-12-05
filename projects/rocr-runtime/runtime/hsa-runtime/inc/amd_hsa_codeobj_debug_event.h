/*
Copyright © Advanced Micro Devices, Inc., or its affiliates.
SPDX-License-Identifier: MIT
*/

/* EXPERIMENTAL debugger-facing code object lifecycle ABI. Not a stable API. */

#ifndef HSA_RUNTIME_INC_AMD_HSA_CODEOBJ_DEBUG_EVENT_H_
#define HSA_RUNTIME_INC_AMD_HSA_CODEOBJ_DEBUG_EVENT_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define AMD_CODEOBJ_DEBUG_EVENT_VERSION 1u
#define AMD_CODEOBJ_DEBUG_EVENT_MAGIC 0x414d44434f444231ull /* "AMDCODB1" */
#define AMD_CODEOBJ_DEBUG_MAX_URI_LENGTH (16u * 1024u * 1024u)
#define AMD_CODEOBJ_DEBUG_MAX_ELF_SIZE (1ull << 40)

/* Address in the traced process; a different process must never dereference one. */
typedef uint64_t amd_codeobj_debug_target_address_t;

typedef enum {
  AMD_CODEOBJ_DEBUG_EVENT_LOAD = 1,
  AMD_CODEOBJ_DEBUG_EVENT_UNLOAD = 2,
  AMD_CODEOBJ_DEBUG_EVENT_PUBLISH = 3,
  AMD_CODEOBJ_DEBUG_EVENT_GAP = 4
} amd_codeobj_debug_event_kind_t;

typedef enum {
  /* Original input ELF bytes are readable at elf_address for elf_size until the marker returns. */
  AMD_CODEOBJ_DEBUG_EVENT_FLAG_ELF = 1u << 0,
  /* load_base/load_size/load_delta describe the single loaded segment. */
  AMD_CODEOBJ_DEBUG_EVENT_FLAG_LOAD_RANGE = 1u << 1
} amd_codeobj_debug_event_flags_t;

typedef struct amd_codeobj_debug_event_s {
  uint32_t size;     /* sizeof(amd_codeobj_debug_event_t) for this version. */
  uint32_t version;  /* AMD_CODEOBJ_DEBUG_EVENT_VERSION. */
  uint32_t kind;     /* amd_codeobj_debug_event_kind_t. */
  uint32_t flags;    /* amd_codeobj_debug_event_flags_t. */
  uint64_t magic;    /* AMD_CODEOBJ_DEBUG_EVENT_MAGIC; required before trusting link_map.l_ld. */
  uint64_t reserved; /* Must be zero. */
  /* Allocation label, not arrival/snapshot order or a watermark. Gaps and wrap reuse are legal. */
  uint64_t sequence;
  /* Pairs events and correlates with link_map.l_ld. Never zero/reused for a tracked object. */
  uint64_t load_id;
  uint64_t agent_handle;              /* hsa_agent_t.handle; may be 0 for agent-less loads. */
  uint64_t executable_handle;         /* hsa_executable_t.handle. */
  uint64_t loaded_code_object_handle; /* hsa_loaded_code_object_t.handle. */
  amd_codeobj_debug_target_address_t uri_address; /* NUL-terminated URI, link_map.l_name. */
  uint64_t uri_length;                            /* strlen of the URI. */
  amd_codeobj_debug_target_address_t elf_address;
  uint64_t elf_size;  /* ELF size even when FLAG_ELF is clear; 0 means unknown. */
  int64_t load_delta; /* Equals link_map.l_addr. */
  amd_codeobj_debug_target_address_t load_base;
  uint64_t load_size;
} amd_codeobj_debug_event_t;

/* Persistent snapshot metadata, published by link_map.l_ld while a frozen object is listed. */
typedef amd_codeobj_debug_event_t amd_codeobj_debug_state_t;

#ifdef __cplusplus
static_assert(sizeof(amd_codeobj_debug_event_t) == 128, "amd_codeobj_debug_event_t layout");
#else
_Static_assert(sizeof(amd_codeobj_debug_event_t) == 128, "amd_codeobj_debug_event_t layout");
#endif

/*
 * Exported marker located through target ELF dynsym. Its descriptor and all pointed-to data are
 * valid only until it returns: an external collector stopped here must copy them before resume.
 * This function is unrelated to _loader_debug_state and must not alter legacy r_debug handling.
 */
void _amdgpu_codeobj_debug_event(const amd_codeobj_debug_event_t* event);

/* Validates a descriptor copied out of the target; copied_size may be truncated. Returns 0 if
 * valid. */
static inline int amd_codeobj_debug_event_validate(const amd_codeobj_debug_event_t* event,
                                                   size_t copied_size) {
  if (event == NULL || copied_size < sizeof(*event)) return -1;
  if (event->size != sizeof(*event)) return -1;
  if (event->version != AMD_CODEOBJ_DEBUG_EVENT_VERSION) return -1;
  if (event->magic != AMD_CODEOBJ_DEBUG_EVENT_MAGIC || event->reserved != 0) return -1;
  if (event->kind == AMD_CODEOBJ_DEBUG_EVENT_GAP) {
    const int control_only = event->flags == 0 && event->sequence != 0 && event->load_id == 0 &&
        event->agent_handle == 0 && event->executable_handle == 0 &&
        event->loaded_code_object_handle == 0 && event->uri_address == 0 &&
        event->uri_length == 0 && event->elf_address == 0 && event->elf_size == 0 &&
        event->load_delta == 0 && event->load_base == 0 && event->load_size == 0;
    return control_only ? 0 : -1;
  }
  if (event->kind != AMD_CODEOBJ_DEBUG_EVENT_LOAD &&
      event->kind != AMD_CODEOBJ_DEBUG_EVENT_UNLOAD &&
      event->kind != AMD_CODEOBJ_DEBUG_EVENT_PUBLISH)
    return -1;
  if ((event->flags &
       ~(uint32_t)(AMD_CODEOBJ_DEBUG_EVENT_FLAG_ELF | AMD_CODEOBJ_DEBUG_EVENT_FLAG_LOAD_RANGE)) !=
      0)
    return -1;
  if (event->sequence == 0 || event->load_id == 0 || event->executable_handle == 0 ||
      event->loaded_code_object_handle == 0 || event->uri_address == 0)
    return -1;
  if (event->uri_length > AMD_CODEOBJ_DEBUG_MAX_URI_LENGTH) return -1;
  if (event->uri_address > UINT64_MAX - (event->uri_length + 1)) return -1;
  if (event->elf_size > AMD_CODEOBJ_DEBUG_MAX_ELF_SIZE) return -1;
  if (event->flags & AMD_CODEOBJ_DEBUG_EVENT_FLAG_ELF) {
    if (event->kind != AMD_CODEOBJ_DEBUG_EVENT_LOAD || event->elf_address == 0) return -1;
    if (event->elf_size < 64 /* ELF64 header */) return -1;
    if (event->elf_address + event->elf_size < event->elf_address) return -1;
  } else if (event->elf_address != 0) {
    return -1;
  }
  if (event->flags & AMD_CODEOBJ_DEBUG_EVENT_FLAG_LOAD_RANGE) {
    if (event->load_base == 0 || event->load_size == 0) return -1;
    if (event->load_base + event->load_size < event->load_base) return -1;
  } else if (event->load_delta != 0 || event->load_base != 0 || event->load_size != 0) {
    return -1;
  }
  return 0;
}

#ifdef __cplusplus
}
#endif

#endif  // HSA_RUNTIME_INC_AMD_HSA_CODEOBJ_DEBUG_EVENT_H_
