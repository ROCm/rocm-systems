// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#ifndef AMDF_QUEUE_H_
#define AMDF_QUEUE_H_

#include "amdf/base.h"
#include "amdf/memory.h"
#include "amdf/native_event.h"

#ifdef __cplusplus
extern "C" {
#endif

/// Native command representation accepted by a queue family.
typedef uint32_t amdf_queue_command_type_t;
enum amdf_queue_command_type_e {
  /// No command representation. Advertised families never use this value.
  AMDF_QUEUE_COMMAND_TYPE_UNKNOWN = 0,
  /// Native AMD GPU PM4 command streams.
  AMDF_QUEUE_COMMAND_TYPE_GPU_PM4 = 1,
  /// Native AMD GPU SDMA command streams.
  AMDF_QUEUE_COMMAND_TYPE_GPU_SDMA = 2,
  /// Native AMD GPU AQL packets reaching hardware without CPU translation.
  AMDF_QUEUE_COMMAND_TYPE_GPU_AQL = 3,
  /// Native AMD XDNA execution commands.
  AMDF_QUEUE_COMMAND_TYPE_XDNA = 4,
  /// Gfx1250 AQL metadata dispatch and barrier packets.
  AMDF_QUEUE_COMMAND_TYPE_GPU_AQL_METADATA = 5,
};

/// Encoding features within a command format and version.
///
/// Bit meanings belong to the command type and are documented by its extension.
/// These describe native packet layouts and required register settings, not
/// additional publication services.
/// A zero value reports the baseline encoding; it never means unqueried state.
typedef uint64_t amdf_queue_format_features_t;

/// Queue publication mechanisms implemented by a provider.
typedef uint32_t amdf_queue_publication_modes_t;
enum amdf_queue_publication_mode_bits_e {
  /// Commands are published directly through caller-mapped queue state.
  AMDF_QUEUE_PUBLICATION_MODE_USER = 1u << 0,
  /// Commands are accepted through a bounded provider call.
  AMDF_QUEUE_PUBLICATION_MODE_KERNEL = 1u << 1,
};

/// Semantic operations accepted by one queue family.
typedef uint64_t amdf_queue_roles_t;
enum amdf_queue_role_bits_e {
  /// Executes compute dispatches.
  AMDF_QUEUE_ROLE_COMPUTE = UINT64_C(1) << 0,
  /// Executes memory transfer operations.
  AMDF_QUEUE_ROLE_TRANSFER = UINT64_C(1) << 1,
  /// Executes device atomic operations.
  AMDF_QUEUE_ROLE_ATOMIC = UINT64_C(1) << 2,
  /// Executes engine cache ownership transitions.
  AMDF_QUEUE_ROLE_CACHE_CONTROL = UINT64_C(1) << 3,
  /// Executes virtual-address mapping operations.
  AMDF_QUEUE_ROLE_VIRTUAL_MEMORY = UINT64_C(1) << 4,
};

/// Reservation protocol used by a directly published queue.
typedef uint32_t amdf_queue_producer_mode_t;
enum amdf_queue_producer_mode_e {
  /// Exactly one producer reserves and publishes commands.
  AMDF_QUEUE_PRODUCER_MODE_SINGLE = 1,
  /// Multiple producers atomically reserve and independently publish commands.
  AMDF_QUEUE_PRODUCER_MODE_MULTI = 2,
};

/// Supported directly published queue producer modes.
typedef uint32_t amdf_queue_producer_modes_t;
enum amdf_queue_producer_mode_bits_e {
  /// Single-producer reservation is supported.
  AMDF_QUEUE_PRODUCER_MODE_BIT_SINGLE = 1u << AMDF_QUEUE_PRODUCER_MODE_SINGLE,
  /// Multi-producer reservation is supported.
  AMDF_QUEUE_PRODUCER_MODE_BIT_MULTI = 1u << AMDF_QUEUE_PRODUCER_MODE_MULTI,
};

/// Scheduling priority requested at queue creation.
typedef uint32_t amdf_queue_priority_t;
enum amdf_queue_priority_e {
  /// Lower than normal scheduling priority.
  AMDF_QUEUE_PRIORITY_LOW = 1,
  /// Normal scheduling priority.
  AMDF_QUEUE_PRIORITY_NORMAL = 2,
  /// Higher than normal scheduling priority.
  AMDF_QUEUE_PRIORITY_HIGH = 3,
};

/// Supported scheduling priorities.
typedef uint32_t amdf_queue_priority_capabilities_t;
enum amdf_queue_priority_capability_bits_e {
  /// Low scheduling priority is supported.
  AMDF_QUEUE_PRIORITY_CAPABILITY_LOW = 1u << AMDF_QUEUE_PRIORITY_LOW,
  /// Normal scheduling priority is supported.
  AMDF_QUEUE_PRIORITY_CAPABILITY_NORMAL = 1u << AMDF_QUEUE_PRIORITY_NORMAL,
  /// High scheduling priority is supported.
  AMDF_QUEUE_PRIORITY_CAPABILITY_HIGH = 1u << AMDF_QUEUE_PRIORITY_HIGH,
};

/// Locality guarantee for primary command storage. Control indices, queue
/// descriptors, and scratch are placed independently. Unified storage may
/// satisfy either locality; DEVICE_LOCAL does not imply host inaccessibility.
typedef uint32_t amdf_queue_placement_t;
enum amdf_queue_placement_e {
  /// Provider-selected placement, with no required locality.
  AMDF_QUEUE_PLACEMENT_DEFAULT = 0,
  /// Command storage is local to the host.
  AMDF_QUEUE_PLACEMENT_HOST_LOCAL = 1,
  /// Command storage is local to the queue's execution device.
  AMDF_QUEUE_PLACEMENT_DEVICE_LOCAL = 2,
  /// Number of entries in a placement-indexed table, including DEFAULT.
  AMDF_QUEUE_PLACEMENT_COUNT = 3,
};

/// Supported explicit primary command-storage placements. DEFAULT is always
/// accepted. Each bit admits that placement with the family's producer modes
/// and capabilities; placement does not remove producer access.
typedef uint32_t amdf_queue_placement_capabilities_t;
enum amdf_queue_placement_capability_bits_e {
  /// Host-local command storage can be required.
  AMDF_QUEUE_PLACEMENT_CAPABILITY_HOST_LOCAL =
      1u << AMDF_QUEUE_PLACEMENT_HOST_LOCAL,
  /// Device-local command storage can be required.
  AMDF_QUEUE_PLACEMENT_CAPABILITY_DEVICE_LOCAL =
      1u << AMDF_QUEUE_PLACEMENT_DEVICE_LOCAL,
};

/// Native requirements for publishing prepared commands from a host producer.
/// These exclude command preparation, capacity waits, and execution. They are
/// mechanism facts, not latency estimates or placement recommendations.
typedef uint32_t amdf_queue_host_publication_flags_t;
enum amdf_queue_host_publication_flag_bits_e {
  /// Publication requirements are not exposed by this implementation.
  AMDF_QUEUE_HOST_PUBLICATION_FLAG_UNKNOWN = 0,
  /// Requirements are known. Absent DEVICE_READ and KERNEL_CALL bits guarantee
  /// that publication needs neither operation. KNOWN alone means CPU ordering
  /// and writes, potentially including a write-only MMIO notification.
  AMDF_QUEUE_HOST_PUBLICATION_FLAG_KNOWN = 1u << 0,
  /// Publication requires a synchronous device-control read, such as a posting
  /// read completing an earlier write. Command-ring contents are not read.
  AMDF_QUEUE_HOST_PUBLICATION_FLAG_DEVICE_READ = 1u << 1,
  /// Publication enters the native kernel driver. DEVICE_READ may also be set
  /// when that call reads a device register.
  AMDF_QUEUE_HOST_PUBLICATION_FLAG_KERNEL_CALL = 1u << 2,
};

/// Native publication and scheduling contracts established by one user queue.
typedef uint64_t amdf_user_queue_capabilities_t;
enum amdf_user_queue_capability_bits_e {
  /// The queue can be mapped into the host process.
  AMDF_USER_QUEUE_CAPABILITY_HOST_PRODUCER = UINT64_C(1) << 0,
  /// The queue can be mapped into a device producer.
  AMDF_USER_QUEUE_CAPABILITY_DEVICE_PRODUCER = UINT64_C(1) << 1,
  /// Native scheduling permits cooperative grid synchronization for a dispatch
  /// whose complete grid fits its available execution resources. The caller
  /// supplies the kernel's synchronization state and residency validation.
  /// Requested during construction; never enabled by mapping an ordinary queue.
  AMDF_USER_QUEUE_CAPABILITY_COOPERATIVE_DISPATCH = UINT64_C(1) << 2,
  /// Queue construction accepts an exact execution-resource selection using
  /// the engine's advertised geometry. Selection confines kernels; it neither
  /// reserves resources exclusively nor isolates shared caches or bandwidth.
  AMDF_USER_QUEUE_CAPABILITY_EXECUTION_RESOURCE_SELECTION = UINT64_C(1) << 3,
  /// Host non-temporal stores can publish separately allocated payloads through
  /// the queue's format-defined commit protocol. The format specifies eligible
  /// memory, ownership, store instructions, and consumer acquisition. This does
  /// not change generic memory-pair cache transitions or qualify cached stores.
  /// Family discovery reports potential support; the live queue reports
  /// achievement for its placement and activated memory profile. Currently
  /// defined by GPU AQL format version 1.
  AMDF_USER_QUEUE_CAPABILITY_HOST_NON_TEMPORAL_PUBLICATION = UINT64_C(1) << 4,
};

/// Optional kernel-mediated queue operations.
typedef uint64_t amdf_kernel_queue_capabilities_t;
enum amdf_kernel_queue_capability_bits_e {
  /// One call can submit several native batches atomically.
  AMDF_KERNEL_QUEUE_CAPABILITY_VECTOR_SUBMIT = UINT64_C(1) << 0,
  /// The queue can apply virtual-address mapping operations.
  AMDF_KERNEL_QUEUE_CAPABILITY_VIRTUAL_MEMORY = UINT64_C(1) << 1,
  /// Native external wait and signal primitives can be attached.
  AMDF_KERNEL_QUEUE_CAPABILITY_EXTERNAL_SYNCHRONIZATION = UINT64_C(1) << 2,
  /// Queue info can supply a cacheable native progress observation.
  AMDF_KERNEL_QUEUE_CAPABILITY_PROGRESS_OBSERVATION = UINT64_C(1) << 3,
};

/// Format identity of an optional queue metadata sidecar.
typedef struct amdf_queue_metadata_format_t {
  /// Sidecar command representation, or UNKNOWN when absent.
  amdf_queue_command_type_t command_type;
  /// Version defining metadata dispatch packets.
  uint32_t dispatch_version;
  /// Version defining metadata barrier packets.
  uint32_t barrier_version;
  /// Reserved for compatible growth and always zero.
  uint32_t reserved;
} amdf_queue_metadata_format_t;

/// Immutable properties of one endpoint-local native queue family.
///
/// A family identifies a command representation and every mechanism its later
/// constructors can actually create. Command types, versions, and encoding
/// features define command encoding, index units, atomic access, ring wrap,
/// and direct publication ordering. User- and kernel-specific fields are zero
/// when their corresponding publication mode is absent.
typedef struct amdf_queue_family_info_t {
  /// Must be `AMDF_STRUCTURE_TYPE_QUEUE_FAMILY_INFO`.
  amdf_structure_type_t type;
  /// Must be at least `sizeof(amdf_queue_family_info_t)`.
  uint32_t structure_size;
  /// Optional output extension chain. No extensions are defined in ABI v1.
  void* next;
  /// Dense ordinal accepted by later queue creation operations.
  uint32_t ordinal;
  /// Native command representation accepted by queues in this family.
  amdf_queue_command_type_t command_type;
  /// User- and kernel-mode publication paths implemented by the provider.
  amdf_queue_publication_modes_t publication_modes;
  /// Version defining commands and their queue publication protocol.
  uint32_t format_version;
  /// Native encoding features defined by the command type and version.
  amdf_queue_format_features_t format_features;
  /// Semantic operations accepted by queues in this family.
  amdf_queue_roles_t roles;
  /// Semantic cache operations encoded by this command representation.
  amdf_cache_operations_t cache_operations;
  /// Range and global forms available for the reported cache operations.
  amdf_cache_transition_kinds_t cache_transition_kinds;
  /// Reserved for compatible growth and always zero.
  uint32_t reserved;
  /// Atomic operations encoded by this command representation.
  amdf_atomic_capabilities_t atomic_capabilities;
  /// Native publication and scheduling contracts supported by user queues.
  amdf_user_queue_capabilities_t user_queue_capabilities;
  /// Optional operations supported by kernel-mediated queues.
  amdf_kernel_queue_capabilities_t kernel_queue_capabilities;
  /// Supported direct-publication producer modes.
  amdf_queue_producer_modes_t producer_modes;
  /// Supported user-queue scheduling priorities, or zero without user
  /// publication. Kernel queue creation has no priority selector.
  amdf_queue_priority_capabilities_t priority_capabilities;
  /// Optional sidecar metadata format.
  amdf_queue_metadata_format_t metadata;
  /// Minimum supported power-of-two primary user ring length in bytes.
  uint64_t minimum_ring_byte_length;
  /// Maximum supported power-of-two primary user ring length in bytes.
  uint64_t maximum_ring_byte_length;
  /// Required primary user ring length alignment in bytes.
  uint64_t ring_byte_length_alignment;
} amdf_queue_family_info_t;

/// Complete queue-storage contract qualified by explicit device creation.
///
/// Endpoint discovery describes command formats and expected services. Ring
/// placement and host-publication costs additionally depend on the native
/// connection, including virtualization and register-mapping admission.
typedef struct amdf_queue_family_placement_info_t {
  /// Must be `AMDF_STRUCTURE_TYPE_QUEUE_FAMILY_PLACEMENT_INFO`.
  amdf_structure_type_t type;
  /// Must be at least `sizeof(amdf_queue_family_placement_info_t)`.
  uint32_t structure_size;
  /// Optional output extension chain. No extensions are currently defined.
  void* next;
  /// Endpoint-local ordinal identifying this queue family.
  uint32_t ordinal;
  /// Supported explicit primary-ring placements for user publication.
  amdf_queue_placement_capabilities_t placement_capabilities;
  /// Host-publication requirements indexed by amdf_queue_placement_t.
  /// DEFAULT describes the provider's chosen placement. Unsupported explicit
  /// placements and families without direct host publication report UNKNOWN.
  amdf_queue_host_publication_flags_t
      host_publication[AMDF_QUEUE_PLACEMENT_COUNT];
} amdf_queue_family_placement_info_t;

/// An infinite timeout accepted by operations that explicitly wait.
#define AMDF_TIMEOUT_INFINITE UINT64_MAX

/// Lifecycle state shared by native user and kernel queues.
typedef uint32_t amdf_queue_state_t;
enum amdf_queue_state_e {
  /// The queue accepts new work subject to its reported capacity.
  AMDF_QUEUE_STATE_ACTIVE = 1,
  /// The queue encountered a terminal provider or firmware failure.
  AMDF_QUEUE_STATE_FAILED = 2,
  /// The queue's device can no longer execute or retire work.
  AMDF_QUEUE_STATE_DEVICE_LOST = 3,
};

/// Immutable properties of one directly published native queue.
typedef struct amdf_user_queue_info_t {
  /// Must be `AMDF_STRUCTURE_TYPE_USER_QUEUE_INFO`.
  amdf_structure_type_t type;
  /// Must be at least `sizeof(amdf_user_queue_info_t)`.
  uint32_t structure_size;
  /// Optional output extension chain. No extensions are currently defined.
  void* next;
  /// Identity of the materialized device owning this queue.
  amdf_device_id_t device_id;
  /// Stable queue identity for telemetry and failure attribution.
  amdf_queue_id_t queue_id;
  /// Device reset epoch in which this queue remains valid.
  uint64_t reset_epoch;
  /// Endpoint-local family selected when the queue was created.
  uint32_t queue_family_ordinal;
  /// Native command representation accepted by the queue.
  amdf_queue_command_type_t command_type;
  /// Version defining command, index, and publication semantics.
  uint32_t format_version;
  /// Encoding features inherited from the selected queue family.
  amdf_queue_format_features_t format_features;
  /// Reservation protocol selected for this queue.
  amdf_queue_producer_mode_t producer_mode;
  /// Scheduling priority selected for this queue.
  amdf_queue_priority_t priority;
  /// Achieved primary-ring locality, or DEFAULT when no guarantee is exposed.
  amdf_queue_placement_t placement;
  /// Native publication and scheduling contracts achieved by this queue.
  amdf_user_queue_capabilities_t capabilities;
  /// Semantic operations achieved by this queue.
  amdf_queue_roles_t roles;
  /// Optional sidecar metadata format.
  amdf_queue_metadata_format_t metadata;
  /// Writable primary ring capacity in bytes.
  uint64_t ring_byte_length;
  /// Writable sidecar ring capacity in bytes, or zero when absent.
  uint64_t metadata_ring_byte_length;
} amdf_user_queue_info_t;

/// Producer-local addresses in one directly published queue mapping.
///
/// An all-zero `producer_device_id` identifies a host mapping. Other addresses
/// are meaningful only to the exact producer device. The queue's command type
/// and format version define the required atomic loads, stores, fences, ring
/// wrap, and doorbell publication protocol. Every mapping exposes a directly
/// writable notification doorbell; there is no mediated notification path.
typedef struct amdf_user_queue_mapping_info_t {
  /// Must be `AMDF_STRUCTURE_TYPE_USER_QUEUE_MAPPING_INFO`.
  amdf_structure_type_t type;
  /// Must be at least `sizeof(amdf_user_queue_mapping_info_t)`.
  uint32_t structure_size;
  /// Optional output extension chain. No extensions are currently defined.
  void* next;
  /// Exact producer device identity, or all-zero for the host.
  amdf_device_id_t producer_device_id;
  /// Identity of the directly published queue.
  amdf_queue_id_t queue_id;
  /// Consumer queue reset epoch in which returned addresses remain valid.
  uint64_t queue_reset_epoch;
  /// Producer reset epoch, or zero for a host mapping.
  uint64_t producer_reset_epoch;
  /// Native command representation stored in the primary ring.
  amdf_queue_command_type_t command_type;
  /// Version defining command, index, and publication semantics.
  uint32_t format_version;
  /// Encoding features inherited from the mapped queue.
  amdf_queue_format_features_t format_features;
  /// Producer-local base address of the writable primary ring.
  uint64_t ring_address;
  /// Writable primary ring capacity in bytes.
  uint64_t ring_byte_length;
  /// Producer-local address of the consumer-owned read index.
  uint64_t read_index_address;
  /// Producer-local address of the producer-owned write index.
  uint64_t write_index_address;
  /// Producer-local address of the write-only notification doorbell.
  uint64_t doorbell_address;
  /// Storage width of the read and write indices.
  uint32_t index_bits;
  /// Atomic write width of the doorbell aperture.
  uint32_t doorbell_bits;
  /// Release executor between command-body stores and publication of a valid
  /// packet header or producer index. NONE requires no release; HOST_DIRECT
  /// executes host_publish_fence; HOST_API calls user_queue_mapping_flush.
  /// Device mappings report NONE and follow their format's device protocol.
  amdf_cache_transition_executor_t host_publish_executor;
  /// Fence for HOST_DIRECT, and NONE for other executors. The format's
  /// header/index and doorbell ordering still applies after this release.
  amdf_host_cache_fence_t host_publish_fence;
  /// Optional sidecar metadata format.
  amdf_queue_metadata_format_t metadata;
  /// Producer-local base address of the writable metadata ring.
  uint64_t metadata_ring_address;
  /// Writable metadata ring capacity in bytes, or zero when absent.
  uint64_t metadata_ring_byte_length;
} amdf_user_queue_mapping_info_t;

/// Current progress and terminal state of one directly published queue.
typedef struct amdf_user_queue_status_t {
  /// Must be `AMDF_STRUCTURE_TYPE_USER_QUEUE_STATUS`.
  amdf_structure_type_t type;
  /// Must be at least `sizeof(amdf_user_queue_status_t)`.
  uint32_t structure_size;
  /// Optional output extension chain. No extensions are currently defined.
  void* next;
  /// Current queue lifecycle state.
  amdf_queue_state_t state;
  /// Reserved for compatible growth and always zero.
  uint32_t reserved;
  /// Device reset epoch associated with state and progress.
  uint64_t reset_epoch;
  /// Current producer-owned queue frontier.
  ///
  /// The queue format defines whether this frontier advances when storage is
  /// reserved or when commands are release-published. It is the value sampled
  /// from the mapping's write index and uses that format's index units.
  uint64_t producer_index;
  /// Greatest index completely consumed by the native queue, expanded into
  /// the producer frontier's monotonic domain when native counters wrap.
  uint64_t consumed_index;
  /// Sticky terminal failure, or `AMDF_STATUS_OK` while active.
  amdf_status_t terminal_status;
} amdf_user_queue_status_t;

/// Optional output of kernel_queue_query_info. The observed word is a wake
/// hint. Use kernel_queue_refresh_status or kernel_queue_wait to establish
/// retirement or failure.
typedef struct amdf_kernel_queue_progress_observation_t {
  /// Must be `AMDF_STRUCTURE_TYPE_KERNEL_QUEUE_PROGRESS_OBSERVATION`.
  amdf_structure_type_t type;
  /// Must be at least `sizeof(amdf_kernel_queue_progress_observation_t)`.
  uint32_t structure_size;
  /// Reserved for future output extensions.
  void* next;
  /// Read-only, naturally aligned, CPU-cacheable native submission frontier,
  /// or NULL when unavailable. An acquire load differing from the last
  /// checked retired_submission warrants refreshing status, including on reset.
  /// All readers must join before queue destruction or exclusive inactivation
  /// begins, even if inactivation subsequently reports an error.
  const volatile uint64_t* address;
} amdf_kernel_queue_progress_observation_t;

/// Properties of one live kernel-mediated queue.
typedef struct amdf_kernel_queue_info_t {
  /// Must be `AMDF_STRUCTURE_TYPE_KERNEL_QUEUE_INFO`.
  amdf_structure_type_t type;
  /// Must be at least `sizeof(amdf_kernel_queue_info_t)`.
  uint32_t structure_size;
  /// Optional amdf_kernel_queue_progress_observation_t output when advertised.
  void* next;
  /// Identity of the materialized device owning this queue.
  amdf_device_id_t device_id;
  /// Device reset epoch in which this queue remains valid.
  uint64_t reset_epoch;
  /// Endpoint-local family selected when the queue was created.
  uint32_t queue_family_ordinal;
  /// Native command representation accepted by the queue.
  amdf_queue_command_type_t command_type;
  /// Nonzero maximum accepted submissions that may remain unretired.
  /// Native resource exhaustion may reject work before this bound is reached.
  uint32_t maximum_pending_submission_count;
  /// Maximum commands accepted by one submission.
  uint32_t maximum_command_count;
  /// Native wake destinations accepted by kernel_queue_request_notification.
  /// Zero means notification is unavailable; all bits are resolved at creation.
  amdf_native_event_types_t notification_types;
  /// Optional operations resolved for this live queue without lazy setup.
  amdf_kernel_queue_capabilities_t capabilities;
} amdf_kernel_queue_info_t;

/// Current retirement and terminal state of one kernel-mediated queue.
typedef struct amdf_kernel_queue_status_t {
  /// Must be `AMDF_STRUCTURE_TYPE_KERNEL_QUEUE_STATUS`.
  amdf_structure_type_t type;
  /// Must be at least `sizeof(amdf_kernel_queue_status_t)`.
  uint32_t structure_size;
  /// Optional output extension chain. No extensions are currently defined.
  void* next;
  /// Greatest accepted submission whose checked retirement, including
  /// command-result inspection, is complete.
  /// Native fence completion alone does not advance this frontier.
  uint64_t retired_submission;
  /// Current queue lifecycle state.
  amdf_queue_state_t state;
  /// Reserved for future use and always zero.
  uint32_t reserved;
  /// Sticky terminal failure, or `AMDF_STATUS_OK` while active.
  amdf_status_t terminal_status;
} amdf_kernel_queue_status_t;

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // AMDF_QUEUE_H_
