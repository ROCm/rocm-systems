// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "aql_packet.h"
#include "group_flat_oracle.h"
#include "native_d16_oracle.h"
#include "rocjitsu/code/consan/target.h"
#include "rocjitsu/hooks/consan/api.h"
#include "rocjitsu/hooks/consan/testing.h"
#include "transpose_oracle.h"

#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>
#include <unistd.h>
#include <vector>

namespace {

namespace aql = rocjitsu::consan::test;

constexpr uint32_t kTensorAliasGlobalIncrementWords = 1u << 16;

// Word 0 starts the global tensor, word 8 holds per-thread state, and word
// 72 starts the issuing wave's readback of the entire eight-word LDS region.
bool check_tensor_layout(std::string_view mode, const std::vector<uint32_t> &last_output) {
  std::array<uint32_t, 8> lds{}, global{};
  for (uint32_t i = 0; i < lds.size(); ++i) {
    lds[i] = 100 + i;
    global[i] = 1000 + i;
  }
  if (mode == "tensor_store_b32_rank2") {
    global[0] = lds[0];
    global[3] = lds[2];
  } else if (mode == "tensor_store_b32_iterate") {
    global[0] = lds[0];
    global[3] = lds[4];
  } else if (mode.ends_with("_scatter")) {
    lds[1] = lds[0];
    lds[5] = lds[4];
    global[3] = lds[0];
  } else if (mode.ends_with("_gather")) {
    lds[0] = lds[1] = global[3];
    lds[2] = 0;
  } else {
    lds[0] = global[0];
    lds[1] = global[1];
    if (!mode.ends_with("_alias")) {
      const uint32_t second = mode.ends_with("_padding") ? 3 : mode.ends_with("_iterate") ? 4 : 2;
      lds[second] = global[3];
      lds[second + 1] = global[4];
    }
  }
  for (uint32_t i = 0; i < lds.size(); ++i) {
    if (last_output[72 + i] != lds[i] || last_output[i] != global[i]) {
      std::cerr << mode << " tensor layout word " << i << " LDS=" << last_output[72 + i]
                << " expected=" << lds[i] << " global=" << last_output[i]
                << " expected=" << global[i] << '\n';
      return false;
    }
  }
  return true;
}

struct Agents {
  hsa_agent_t cpu{}, gpu{};
  std::string_view target;
};

hsa_status_t inspect_agent(hsa_agent_t agent, void *data) {
  Agents &found = *static_cast<Agents *>(data);
  hsa_device_type_t type = {};
  hsa_status_t status = hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type);
  if (status != HSA_STATUS_SUCCESS)
    return status;
  if (type == HSA_DEVICE_TYPE_CPU)
    found.cpu = agent;
  if (type != HSA_DEVICE_TYPE_GPU)
    return HSA_STATUS_SUCCESS;

  hsa_isa_t isa = {};
  status = hsa_agent_get_info(agent, HSA_AGENT_INFO_ISA, &isa);
  if (status != HSA_STATUS_SUCCESS)
    return status;
  uint32_t bytes = 0;
  status = hsa_isa_get_info_alt(isa, HSA_ISA_INFO_NAME_LENGTH, &bytes);
  if (status != HSA_STATUS_SUCCESS)
    return status;
  std::array<char, 256> name = {};
  if (bytes == 0 || bytes > name.size())
    return HSA_STATUS_ERROR;
  status = hsa_isa_get_info_alt(isa, HSA_ISA_INFO_NAME, name.data());
  if (status != HSA_STATUS_SUCCESS)
    return status;

  std::string_view identity(name.data(), bytes);
  if (identity.back() == '\0')
    identity.remove_suffix(1);
  constexpr std::string_view prefix = "amdgcn-amd-amdhsa--";
  if (!identity.starts_with(prefix) || identity.find('\0') != std::string_view::npos)
    return HSA_STATUS_ERROR;
  identity.remove_prefix(prefix.size());
  identity = identity.substr(0, identity.find(':'));
  if (identity.empty())
    return HSA_STATUS_ERROR;
  if (identity == found.target)
    found.gpu = agent;
  return HSA_STATUS_SUCCESS;
}

int find_agents(Agents &found) {
  const hsa_status_t status = hsa_iterate_agents(inspect_agent, &found);
  if (status != HSA_STATUS_SUCCESS) {
    std::cerr << "HSA agent discovery failed with status " << status << '\n';
    return 3;
  }
  return found.cpu.handle && found.gpu.handle ? 0 : 77;
}

hsa_amd_memory_pool_t fine_pool(hsa_agent_t cpu) {
  hsa_amd_memory_pool_t found{};
  hsa_amd_agent_iterate_memory_pools(
      cpu,
      [](hsa_amd_memory_pool_t pool, void *data) {
        hsa_amd_segment_t segment{};
        uint32_t flags = 0;
        bool allowed = false;
        if (hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &segment) ==
                HSA_STATUS_SUCCESS &&
            segment == HSA_AMD_SEGMENT_GLOBAL &&
            hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags) ==
                HSA_STATUS_SUCCESS &&
            hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED,
                                         &allowed) == HSA_STATUS_SUCCESS &&
            allowed &&
            (flags & (HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT |
                      HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_FINE_GRAINED)) ==
                (HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT |
                 HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_FINE_GRAINED)) {
          *static_cast<hsa_amd_memory_pool_t *>(data) = pool;
          return HSA_STATUS_INFO_BREAK;
        }
        return HSA_STATUS_SUCCESS;
      },
      &found);
  return found;
}

// Match the source layout of the CDNA direct-to-LDS publication kernel.
constexpr uint32_t direct_lds_source_word(uint32_t word) {
  if (word < 64)
    return 0xd7200000u | (word * 17 + 3);
  const uint32_t component = word - 64;
  return 0xd7300000u | ((component / 4) << 4) | (component % 4);
}

constexpr uint32_t async_source_word(uint32_t word) { return 0x12501f01u + word * 0x01030507u; }

// Staged slots use 1, 1, 2 and 4 dwords per lane for B8, B32, B64 and B128.
constexpr uint32_t async_expected_word(uint32_t word, bool from_lds) {
  const uint32_t words_per_lane = word < 64 ? 1 : word < 128 ? 2 : 4;
  const uint32_t array_words = 32 * words_per_lane;
  const uint32_t array_start = word < 32 ? 0 : word < 64 ? 32 : word < 128 ? 64 : 128;
  const uint32_t source = array_start + (word - array_start + words_per_lane) % array_words;
  const uint32_t payload = from_lds ? 0x1250b001u + source * 4 : async_source_word(source);
  return word < 32 ? payload & 0xffu : payload;
}

int run(int argc, char **argv) {
  if (argc > 1 && std::string_view(argv[1]) == "--probe-target") {
    const bool uuid_requested = argc == 4 && std::string_view(argv[3]) == "--uuid";
    if (argc != 3 && !uuid_requested) {
      return 3;
    }
    const rocjitsu::consan::TargetProfile *profile =
        rocjitsu::consan::target_profile(std::string_view(argv[2]));
    if (profile == nullptr) {
      return 3;
    }
    if (hsa_init() != HSA_STATUS_SUCCESS) {
      return 77;
    }
    Agents hardware = {.target = profile->name};
    const int discovery = find_agents(hardware);
    if (discovery != 0) {
      (void)hsa_shut_down();
      return discovery;
    }
    if (!uuid_requested) {
      (void)hsa_shut_down();
      return 0;
    }
    std::array<char, 21> uuid = {};
    const hsa_status_t queried = hsa_agent_get_info(
        hardware.gpu, static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_UUID), uuid.data());
    (void)hsa_shut_down();
    const std::string_view identity(uuid.data(), uuid.size() - 1);
    if (queried != HSA_STATUS_SUCCESS || uuid.back() != '\0' || !identity.starts_with("GPU-") ||
        !std::ranges::all_of(identity.substr(4), [](char digit) {
          return (digit >= '0' && digit <= '9') || (digit >= 'a' && digit <= 'f') ||
                 (digit >= 'A' && digit <= 'F');
        })) {
      return 3;
    }
    std::cout << identity << '\n';
    return 0;
  }
  if (argc < 5) {
    std::cerr
        << "Usage: consan_hsa_runner --probe-target TARGET [--uuid]\n"
           "       consan_hsa_runner ORIGINAL ENTRY LAUNCHES MODE "
           "[--baseline] [--application-dispatch] "
           "[--bad-geometry] [--profiling] [--reuse-signal] [--target GPU] [--wave-size N] "
           "[--threads N] [--test-statistics] [--batch-barrier-and|--batch-barrier-or] "
           "[--separate-barrier] [--high-lane] [--workgroups N] [--amd-signals] "
           "[--dynamic-group-bytes N]\n"
           "MODE: grouped, grouped_sync, defined, synchronized, mixed, wide_u8, wide_i8, "
           "wide_b8_peer, wide_d16_u8, wide_d16_i8, wide_d16_u16, wide_d16_peer, wide_u16, "
           "wide_i16, "
           "wide_b64, wide_b96, wide_b128, atomic_u32_count, atomic_u64_count, atomic_f32_count, "
           "atomic_f64_count, atomic_cas_count, flat_half_values, flat_b64_values, "
           "flat_b128_values, transpose_BITS_SCENARIO, direct_lds_correct, direct_lds_unordered, "
           "async_to_lds_correct, async_to_lds_unordered, async_from_lds_correct, "
           "async_from_lds_unordered, tensor_load_SCENARIO, tensor_store_SCENARIO, observe\n";
    return 3;
  }
  uint32_t launches = 0;
  const std::from_chars_result parsed =
      std::from_chars(argv[3], argv[3] + std::strlen(argv[3]), launches);
  if (parsed.ec != std::errc{} || *parsed.ptr != '\0' || launches == 0 || launches > 16) {
    return 3;
  }
  const std::string_view mode(argv[4]);
  uint32_t transpose_bits = 0;
  std::string_view transpose_scenario;
  if (mode.starts_with("transpose_")) {
    const std::string_view suffix = mode.substr(10);
    const char *end = suffix.data() + suffix.size();
    const auto parsed_bits = std::from_chars(suffix.data(), end, transpose_bits);
    if (parsed_bits.ec != std::errc{} || parsed_bits.ptr == end || *parsed_bits.ptr != '_' ||
        (transpose_bits != 4 && transpose_bits != 6 && transpose_bits != 8 &&
         transpose_bits != 16)) {
      return 3;
    }
    transpose_scenario = {parsed_bits.ptr + 1, end};
    if (transpose_scenario != "full" && transpose_scenario != "empty" &&
        transpose_scenario != "partial" && transpose_scenario != "overlap" &&
        transpose_scenario != "adjacent" && transpose_scenario != "short") {
      return 3;
    }
  }
  const uint32_t flat_width = mode == "flat_b64_values" ? 8 : mode == "flat_b128_values" ? 16 : 0;
  const bool uniform_subword = mode.starts_with("uniform_b8_") || mode.starts_with("uniform_b16_");
  const bool flat_half = mode == "flat_half_values";
  const bool tensor_iterate_alias = mode == "tensor_load_b32_iterate_alias";
  const bool tensor_layout =
      mode == "tensor_load_b32_rank2" || mode == "tensor_store_b32_rank2" ||
      mode == "tensor_load_b32_padding" || mode == "tensor_load_b32_gather" ||
      mode == "tensor_store_b32_scatter" || mode == "tensor_load_b32_iterate" ||
      mode == "tensor_store_b32_iterate" || tensor_iterate_alias;
  const bool wrong_token = mode == "publication_wrong_token";
  const bool upper_exec = mode == "publication_upper_exec";
  const bool two_tokens = wrong_token || upper_exec;
  const bool publication = mode == "publication" || mode == "publication_no_release" ||
                           mode == "publication_earlier_ds_wait" || two_tokens;
  const bool pipeline = mode.starts_with("tensor_pipeline_");
  const bool tensor_extent = mode == "tensor_load_b32_extent";
  const bool tensor_multi = mode == "tensor_load_multi";
  const bool tensor_two_writers = mode == "tensor_load_b32_two_writers";
  const bool tensor_store = mode.starts_with("tensor_store_");
  const bool tensor_masked = mode == "tensor_store_b32_masked";
  const uint32_t tensor_width =
      mode == "tensor_load_b8_overlap" || mode == "tensor_store_b8_readread"      ? 1
      : mode == "tensor_load_b16_overlap" || mode == "tensor_store_b16_overlap"   ? 2
      : mode == "tensor_load_b64_adjacent" || mode == "tensor_store_b64_adjacent" ? 8
      : mode == "tensor_load_b32_overlap" || tensor_multi || tensor_layout || tensor_extent ||
              tensor_two_writers || mode == "tensor_store_b32_mixed" || tensor_masked
          ? 4
          : 0;
  const bool async_transfer = mode == "async_to_lds_correct" || mode == "async_to_lds_unordered" ||
                              mode == "async_from_lds_correct" ||
                              mode == "async_from_lds_unordered";
  const bool direct_lds = mode == "direct_lds_correct" || mode == "direct_lds_unordered";
  const bool atomic_cas = mode == "atomic_cas_count";
  const bool atomic_wide = mode == "atomic_u64_count" || mode == "atomic_f64_count";
  const bool defined =
      mode == "defined" || mode == "atomic_u32_count" || mode == "atomic_f32_count";
  const bool grouped = mode == "grouped" || mode == "grouped_sync";
  const bool group_barrier = mode == "grouped_sync";
  const bool mixed = mode == "mixed";
  const bool synchronized = mode == "synchronized" || mixed;
  const bool d16 = mode == "wide_d16_u8" || mode == "wide_d16_i8" || mode == "wide_d16_u16" ||
                   mode == "wide_d16_peer";
  const uint32_t wide_width = mode == "wide_u8" || mode == "wide_i8" || mode == "wide_b8_peer" ? 1
                              : mode == "wide_u16" || mode == "wide_i16"                       ? 2
                              : mode == "wide_b64"                                             ? 8
                              : mode == "wide_b96"                                             ? 12
                              : mode == "wide_b128"                                            ? 16
                                                                                               : 0;
  if (!uniform_subword && !flat_width && !flat_half && !atomic_wide && !atomic_cas && !defined &&
      !synchronized && !grouped && wide_width == 0 && !d16 && !transpose_bits && !direct_lds &&
      !async_transfer && !tensor_width && !pipeline && !publication && mode != "observe") {
    return 3;
  }
  std::string_view target = "gfx1100";
  uint32_t threads = 64, wave_size = 32, workgroups = 1;
  uint32_t dynamic_group_bytes = 0;
  bool baseline = false, bad_geometry = false, profiling = false, reuse_signal = false;
  bool application_dispatch = false;
  bool test_statistics = false, separate_barrier = false, high_lane = false, amd_signals = false;
  uint16_t barrier_type = 0;
  for (int index = 5; index < argc; ++index) {
    const std::string_view option(argv[index]);
    if (option == "--high-lane") {
      high_lane = true;
    } else if (option == "--baseline") {
      baseline = true;
    } else if (option == "--application-dispatch") {
      application_dispatch = true;
    } else if (option == "--bad-geometry") {
      bad_geometry = true;
    } else if (option == "--profiling") {
      profiling = true;
    } else if (option == "--reuse-signal") {
      reuse_signal = true;
    } else if (option == "--test-statistics") {
      test_statistics = true;
    } else if (option == "--amd-signals") {
      amd_signals = true;
    } else if (option == "--batch-barrier-and" || option == "--batch-barrier-or") {
      barrier_type = option == "--batch-barrier-and" ? HSA_PACKET_TYPE_BARRIER_AND
                                                     : HSA_PACKET_TYPE_BARRIER_OR;
    } else if (option == "--separate-barrier") {
      separate_barrier = true;
    } else if (option == "--target" && index + 1 < argc) {
      target = argv[++index];
    } else if ((option == "--threads" || option == "--wave-size" || option == "--workgroups" ||
                option == "--dynamic-group-bytes") &&
               index + 1 < argc) {
      const char *value = argv[++index];
      uint32_t &number = option == "--threads"      ? threads
                         : option == "--wave-size"  ? wave_size
                         : option == "--workgroups" ? workgroups
                                                    : dynamic_group_bytes;
      const std::from_chars_result conversion =
          std::from_chars(value, value + std::strlen(value), number);
      if (conversion.ec != std::errc{} || *conversion.ptr != '\0') {
        return 3;
      }
    } else {
      return 3;
    }
  }
  const rocjitsu::consan::TargetProfile *profile = rocjitsu::consan::target_profile(target);
  if (profile == nullptr || !rocjitsu::consan::supports_wave(*profile, wave_size) || threads == 0 ||
      threads > 1024 || workgroups == 0 || workgroups > 32 || dynamic_group_bytes > 65536) {
    return 3;
  }
  if (publication && (launches != 1 || workgroups != 1 || threads != wave_size * 2 ||
                      !rocjitsu::consan::supports_publication(profile->id, wave_size)))
    return 3;
  if (upper_exec && (target != "gfx1201" || wave_size != 64))
    return 3;
  if (direct_lds && (threads != 128 || wave_size != 64 || workgroups != 1))
    return 3;
  if ((async_transfer || tensor_width || pipeline) &&
      (target != "gfx1250" || threads != (pipeline ? 96u : 64u) || wave_size != 32 ||
       workgroups != 1))
    return 3;
  const uint32_t transfer_words = async_transfer ? 256u : (target == "gfx942" ? 64u : 320u);
  const uint32_t wave_count = (threads + wave_size - 1) / wave_size;
  const uint32_t tensor_state_word = tensor_two_writers ? 128u : 8u;
  const uint32_t output_words =
      publication                      ? 7
      : tensor_iterate_alias           ? kTensorAliasGlobalIncrementWords + 2
      : tensor_layout                  ? 80
      : (tensor_width || pipeline)     ? tensor_state_word + threads
      : (async_transfer || direct_lds) ? 2 * transfer_words + threads
      : uniform_subword                ? 4u
      : transpose_bits                 ? 4u * threads * workgroups
      : flat_width                     ? (2 * flat_width / 4) * wave_count * workgroups
      : flat_half                      ? 6u * wave_count * workgroups
                  : std::max(((wide_width || d16 || atomic_cas) ? 4u : (atomic_wide ? 2u : 1u)) *
                                 wave_count * workgroups,
                             2u);
  const size_t output_bytes = output_words * sizeof(uint32_t);
  if (baseline && (bad_geometry || profiling || reuse_signal || test_statistics || barrier_type)) {
    return 3;
  }
  if (application_dispatch && (barrier_type || separate_barrier || reuse_signal || bad_geometry)) {
    return 3;
  }
  if (separate_barrier && (!barrier_type || !bad_geometry)) {
    return 3;
  }
  if (hsa_init() != HSA_STATUS_SUCCESS) {
    return 77;
  }
  Agents hardware = {.target = target};
  const int discovery = find_agents(hardware);
  void *plugin = nullptr;
  rj_consan_finish_fn finish = nullptr;
  rj_consan_drain_fn drain = nullptr;
  rj_consan_statistics_fn statistics = nullptr;
  if (!baseline) {
    const char *path = std::getenv("RJ_CONSAN_PLUGIN_PATH");
    if (path) {
      plugin = ::dlopen(path, RTLD_NOW | RTLD_NOLOAD);
    }
    if (plugin) {
      finish = reinterpret_cast<rj_consan_finish_fn>(::dlsym(plugin, "rj_consan_finish"));
      drain = reinterpret_cast<rj_consan_drain_fn>(::dlsym(plugin, "rj_consan_drain"));
      if (test_statistics) {
        statistics =
            reinterpret_cast<rj_consan_statistics_fn>(::dlsym(plugin, "rj_consan_get_statistics"));
      }
    }
    if (!finish || !drain || drain() != 0) {
      std::cerr << "required ConSan plugin was not active before original load\n";
      return 3;
    }
    if (test_statistics && !statistics) {
      std::cerr << "required ConSan test statistics interface is unavailable\n";
      return 3;
    }
  }
  if (discovery != 0) {
    if (finish) {
      (void)finish();
    }
    (void)hsa_shut_down();
    if (plugin) {
      ::dlclose(plugin);
    }
    return discovery;
  }

  hsa_executable_t executable{};
  hsa_code_object_reader_t reader{};
  hsa_queue_t *queue = nullptr;
  hsa_signal_t signal{};
  hsa_signal_t barrier_signal{};
  hsa_signal_value_t barrier_completion = 1;
  void *arguments = nullptr, *output = nullptr;
  void *counter = nullptr;
  int result = 0;
  uint32_t completed = 0;
  size_t output_allocation_bytes = 0;
  int64_t dispatch_wall_ns = 0, drain_wall_ns = 0;
  int profiling_status = 0;
  std::vector<uint32_t> last_output(output_words);
  const auto require = [&](hsa_status_t status, const char *operation) {
    if (status == HSA_STATUS_SUCCESS) {
      return true;
    }
    std::cerr << operation << " failed with HSA status " << uint32_t(status) << '\n';
    return false;
  };
  const int descriptor = ::open(argv[1], O_RDONLY | O_CLOEXEC);
  if (descriptor < 0 ||
      !require(hsa_code_object_reader_create_from_file(descriptor, &reader), "original reader") ||
      !require(hsa_executable_create_alt(HSA_PROFILE_FULL, HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT,
                                         nullptr, &executable),
               "executable create") ||
      !require(
          hsa_executable_load_agent_code_object(executable, hardware.gpu, reader, nullptr, nullptr),
          "original load through plugin") ||
      !require(hsa_executable_freeze(executable, nullptr), "freeze/binding")) {
    result = 20;
  }
  if (descriptor >= 0 && ::close(descriptor) != 0 && result == 0) {
    result = 20;
  }
  uint64_t kernel = 0;
  uint32_t kernarg_bytes = 0, group_bytes = 0;
  hsa_executable_symbol_t symbol{};
  const std::string name = std::string(argv[2]) + ".kd";
  if (result == 0 &&
      (!require(hsa_executable_get_symbol_by_name(executable, name.c_str(), &hardware.gpu, &symbol),
                "kernel symbol") ||
       !require(hsa_executable_symbol_get_info(symbol, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT,
                                               &kernel),
                "kernel object") ||
       !require(hsa_executable_symbol_get_info(
                    symbol, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_SIZE, &kernarg_bytes),
                "original argument ABI") ||
       !require(hsa_executable_symbol_get_info(
                    symbol, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_GROUP_SEGMENT_SIZE, &group_bytes),
                "LDS extent") ||
       kernarg_bytes != 16 || kernel == 0 || group_bytes > 65536 - dynamic_group_bytes)) {
    result = 20;
  }
  const hsa_amd_memory_pool_t pool = fine_pool(hardware.cpu);
  if (result == 0 &&
      (!pool.handle ||
       !require(hsa_amd_memory_pool_allocate(pool, 16, 0, &arguments), "original arguments") ||
       !require(hsa_amd_memory_pool_allocate(pool, output_bytes, 0, &output),
                "output allocation") ||
       !require(hsa_amd_agents_allow_access(1, &hardware.gpu, nullptr, arguments),
                "argument access") ||
       !require(hsa_amd_agents_allow_access(1, &hardware.gpu, nullptr, output), "output access") ||
       !require(hsa_queue_create(hardware.gpu, 128, HSA_QUEUE_TYPE_SINGLE, nullptr, nullptr, 0, 0,
                                 &queue),
                "controlled queue"))) {
    result = 20;
  }
  if (result == 0) {
    hsa_amd_pointer_info_t output_info = {};
    output_info.size = sizeof(output_info);
    if (!require(hsa_amd_pointer_info(output, &output_info, nullptr, nullptr, nullptr),
                 "output allocation info") ||
        output_info.type != HSA_EXT_POINTER_TYPE_HSA) {
      result = 20;
    } else {
      output_allocation_bytes = output_info.sizeInBytes;
    }
  }
  if (result == 0 && publication &&
      (!require(
           hsa_amd_memory_pool_allocate(pool, (two_tokens ? 2 : 1) * sizeof(uint32_t), 0, &counter),
           "counter allocation") ||
       !require(hsa_amd_agents_allow_access(1, &hardware.gpu, nullptr, counter), "counter access")))
    result = 20;
  if (result == 0 && profiling) {
    profiling_status = hsa_amd_profiling_set_profiler_enabled(queue, 1);
    if (profiling_status == HSA_STATUS_SUCCESS) {
      result = 21;
    }
  }
  if (const char *maps = std::getenv("CONSAN_PROCESS_MAPS")) {
    std::ifstream source("/proc/self/maps");
    std::ofstream destination(maps);
    destination << source.rdbuf();
    destination.close();
    if (destination.fail() && result == 0) {
      result = 22;
    }
  }
  const auto create_completion = [amd_signals](hsa_signal_t *completion) {
    return amd_signals ? hsa_amd_signal_create(1, 0, nullptr, 0, completion)
                       : hsa_signal_create(1, 0, nullptr, completion);
  };
  for (uint32_t index = 0; result == 0 && index < launches; ++index) {
    if (signal.handle == 0) {
      if (!require(create_completion(&signal), "dedicated signal")) {
        result = 21;
        break;
      }
    } else {
      hsa_signal_store_screlease(signal, 1);
    }
    const uint32_t input = 7 + 16 * index;
    std::memset(arguments, 0, 16);
    std::memcpy(arguments, &input, 4);
    std::memcpy(static_cast<uint8_t *>(arguments) + 4, &wave_count, 4);
    std::memcpy(static_cast<uint8_t *>(arguments) + 8, &output, 8);
    std::memset(output, 0, output_bytes);
    if (publication) {
      // Only this launch accesses the private allocations, from initialization
      // through the completion wait. Each allocation has one virtual mapping.
      if (setenv("RJ_CONSAN_PUBLICATION_ISOLATION", "exclusive-unaliased-dispatch", 1) != 0) {
        result = 20;
        break;
      }
      *static_cast<uint32_t *>(counter) = 0;
      if (two_tokens) {
        if (reinterpret_cast<uintptr_t>(counter) % 8) {
          result = 20;
          break;
        }
        static_cast<uint32_t *>(counter)[1] = wrong_token ? 1 : 0;
      }
      std::memcpy(arguments, &counter, sizeof(counter));
      std::memset(output, 0xff, output_bytes);
    }
    if (pipeline) {
      auto *words = static_cast<uint32_t *>(output);
      words[0] = 0x1250d001;
      words[1] = words[2] = words[3] = 0xcccccccc;
    }
    if (tensor_width) {
      auto *words = static_cast<uint32_t *>(output);
      if (tensor_layout) {
        for (uint32_t word = 0; word < 8; ++word)
          words[word] = 1000 + word;
        if (tensor_iterate_alias) {
          // Both iterations write the same LDS slots and carry identical values.
          words[kTensorAliasGlobalIncrementWords] = words[0];
          words[kTensorAliasGlobalIncrementWords + 1] = words[1];
        }
      } else {
        words[0] = tensor_store ? 0xaaaaaaaaU : 0xf4c38167u;
        words[1] = tensor_store ? 0xaaaaaaaaU : 0xb598273du;
        // These workgroups run outside a cluster, so the multicast mask is zero.
        words[2] = (tensor_width == 8 ? 3u : tensor_width / 2) << 16;
        words[5] = 0xfeedaa55u;
      }
    }
    if (direct_lds || mode.starts_with("async_to_lds_")) {
      for (uint32_t word = 0; word < transfer_words; ++word)
        static_cast<uint32_t *>(output)[word] =
            async_transfer ? async_source_word(word) : direct_lds_source_word(word);
    }
    if (barrier_type && !require(create_completion(&barrier_signal), "barrier completion")) {
      result = 21;
      break;
    }
    const uint64_t packet_count = barrier_type || application_dispatch ? 2 : 1;
    const uint64_t write_index = hsa_queue_add_write_index_relaxed(queue, packet_count);
    auto *packet = static_cast<hsa_kernel_dispatch_packet_t *>(queue->base_address) +
                   (write_index & (queue->size - 1));
    aql::clear_packet_body(*packet);
    packet->setup = 1;
    packet->workgroup_size_x = static_cast<uint16_t>(threads);
    packet->workgroup_size_y = packet->workgroup_size_z = 1;
    packet->grid_size_x = threads * workgroups + uint32_t{bad_geometry};
    packet->grid_size_y = packet->grid_size_z = 1;
    packet->group_segment_size = group_bytes + dynamic_group_bytes;
    packet->kernel_object = kernel;
    packet->kernarg_address = arguments;
    packet->completion_signal = application_dispatch ? hsa_signal_t{} : signal;
    const uint16_t header = (HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE) |
                            (1u << HSA_PACKET_HEADER_BARRIER) |
                            (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) |
                            (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE);
    if (barrier_type) {
      auto *barrier = reinterpret_cast<hsa_barrier_and_packet_t *>(queue->base_address) +
                      ((write_index + 1) & (queue->size - 1));
      aql::clear_packet_body(*barrier);
      barrier->dep_signal[0] = signal;
      barrier->completion_signal = barrier_signal;
      if (!separate_barrier) {
        const uint16_t barrier_header =
            barrier_type | (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) |
            (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE);
        aql::publish_packet_header(barrier->header, barrier_header);
      }
    }
    if (application_dispatch) {
      // This application-owned barrier supplies its host wait while the original
      // dispatch has null completion, matching the application tools profile.
      auto *barrier = reinterpret_cast<hsa_barrier_and_packet_t *>(queue->base_address) +
                      ((write_index + 1) & (queue->size - 1));
      aql::clear_packet_body(*barrier);
      barrier->completion_signal = signal;
      const uint16_t barrier_header = (header & ~uint16_t{0xff}) | HSA_PACKET_TYPE_BARRIER_AND;
      aql::publish_packet_header(barrier->header, barrier_header);
    }
    // Host wall time includes simulator/driver work and completion forwarding;
    // it is not a profiling timestamp from the GPU.
    const auto dispatch_started = std::chrono::steady_clock::now();
    // Keep the second header invalid for the separate-callback control.
    aql::publish_packet_header(packet->header, header);
    hsa_signal_store_screlease(queue->doorbell_signal,
                               separate_barrier ? write_index : write_index + packet_count - 1);
    if (separate_barrier) {
      if (hsa_signal_load_scacquire(signal) != -1) {
        std::cerr << "separate dispatch did not report rejection; retaining live HSA resources\n";
        ::_exit(24);
      }
      auto *barrier = reinterpret_cast<hsa_barrier_and_packet_t *>(queue->base_address) +
                      ((write_index + 1) & (queue->size - 1));
      const uint16_t barrier_header =
          barrier_type | (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) |
          (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE);
      aql::publish_packet_header(barrier->header, barrier_header);
      hsa_signal_store_screlease(queue->doorbell_signal, write_index + 1);
    }
    if (barrier_type) {
      const std::chrono::steady_clock::time_point deadline =
          std::chrono::steady_clock::now() + std::chrono::seconds(5);
      while (barrier_completion == 1 && std::chrono::steady_clock::now() < deadline) {
        barrier_completion = hsa_signal_wait_scacquire(barrier_signal, HSA_SIGNAL_CONDITION_LT, 1,
                                                       1000000, HSA_WAIT_STATE_BLOCKED);
      }
      if (barrier_completion != -1) {
        std::cerr << "batch barrier did not report failure; retaining live HSA resources\n";
        ::_exit(24);
      }
    }
    hsa_signal_value_t value = 1;
    const std::chrono::steady_clock::time_point deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(20);
    while (value == 1 && std::chrono::steady_clock::now() < deadline) {
      value = hsa_signal_wait_scacquire(signal, HSA_SIGNAL_CONDITION_LT, 1, 1000000,
                                        HSA_WAIT_STATE_BLOCKED);
    }
    if (value == 1) {
      std::cerr << "dispatch timed out without completion proof; retaining live GPU allocations\n";
      ::_exit(24);
    }
    if (value != 0) {
      result = 21;
      break;
    }
    dispatch_wall_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now() - dispatch_started)
                            .count();
    ++completed;
    std::memcpy(last_output.data(), output, output_bytes);
    std::cout << "launch=" << index + 1 << " input=" << input << " output=" << last_output[0] << ','
              << last_output[1] << '\n';
    if (publication) {
      const uint32_t *counter_words = static_cast<const uint32_t *>(counter);
      const uint32_t total = counter_words[0];
      std::cout << "counter_address=" << reinterpret_cast<uintptr_t>(counter)
                << " counter=" << total << " sum=" << last_output[2] << '\n';
      const bool valid_counter = wrong_token
                                     ? total == 1 && counter_words[1] == 2 && last_output[0] == 0
                                     : total == 2 && (!upper_exec || counter_words[1] == 2);
      if (!valid_counter || last_output[0] > 1 || last_output[1] != 1 - last_output[0] ||
          ((mode == "publication" || upper_exec) && last_output[2] != 20 + wave_size) ||
          last_output[3] != 0x12500001 || last_output[4] != 0x12500001 || last_output[5] != 1 ||
          last_output[6] != 1)
        result = 23;
    }
    if (pipeline) {
      const bool no_a = mode == "tensor_pipeline_no_a";
      const bool no_b = mode == "tensor_pipeline_no_b";
      const bool loop = mode == "tensor_pipeline_loop";
      const uint32_t payload = last_output[0] + 7;
      if (last_output[0] != 0x1250d001 || last_output[3] != 0xcccccccc ||
          (!no_a && last_output[2] != payload) ||
          (!no_b && last_output[1] != (loop ? 0x1250cafe : last_output[2]))) {
        std::cerr << mode << " pipeline payload mismatch\n";
        result = 23;
      }
      const uint32_t exec = mode == "tensor_pipeline_full"      ? ~0u
                            : mode == "tensor_pipeline_partial" ? 0x81000009u
                                                                : 0;
      for (uint32_t tid = 0; tid < threads; ++tid) {
        const uint32_t checkpoints = 2u - no_a - no_b + (tid / wave_size != 1);
        const uint32_t update = 0x81000009u + ((exec >> (tid % wave_size)) & 1);
        if (last_output[8 + tid] != 0x1250c000u + tid + checkpoints * update) {
          std::cerr << mode << " pipeline state mismatch at thread " << tid << '\n';
          result = 23;
          break;
        }
      }
    }
    if (tensor_width) {
      const uint32_t mask = tensor_width == 1 ? 0xffu : tensor_width == 2 ? 0xffffu : ~0u;
      if (tensor_layout) {
        if (!check_tensor_layout(mode, last_output))
          result = 23;
      } else if (tensor_extent) {
        if (last_output[3] >> 16 != 0x8167u) {
          std::cerr << mode << " retained tensor bytes mismatch\n";
          result = 23;
        }
      } else if (tensor_store) {
        const uint64_t payload = 0xb598273df4c38167ull;
        const uint64_t observed = last_output[0] | (uint64_t{last_output[1]} << 32);
        for (uint32_t byte = 0; byte < 8; ++byte) {
          const uint8_t expected =
              byte < tensor_width && !tensor_masked ? payload >> (8 * byte) : 0xaa;
          const uint8_t actual = observed >> (8 * byte);
          // Lane 29 in the peer wave can replace the second source byte with 61.
          if (actual != expected &&
              !(mode == "tensor_store_b16_overlap" && byte == 1 && actual == 61)) {
            std::cerr << mode << " tensor destination mismatch at byte " << byte << '\n';
            result = 23;
          }
        }
      } else if (!tensor_two_writers && ((last_output[3] & mask) != (0xf4c38167u & mask) ||
                                         (tensor_width == 8 && last_output[4] != 0xb598273du) ||
                                         (tensor_multi && last_output[5] != 0))) {
        std::cerr << mode << " tensor payload mismatch\n";
        result = 23;
      }
      const uint32_t exec = tensor_width == 8 || tensor_multi ? 0
                            : tensor_width == 1               ? ~0u
                                                              : 0x81000009u;
      for (uint32_t tid = 0; tid < threads; ++tid) {
        const uint32_t updated = (exec >> (tid % wave_size)) & 1u;
        if (last_output[tensor_state_word + tid] != (0x1250c000u + tid + updated + 0x81000009u)) {
          std::cerr << mode << " tensor state mismatch at thread " << tid << '\n';
          result = 23;
          break;
        }
      }
    }
    if (direct_lds || async_transfer) {
      if (mode.ends_with("_correct")) {
        for (uint32_t word = 0; word < transfer_words; ++word) {
          const uint32_t source_word = target == "gfx942" ? (word + 1) % 64 : word;
          const uint32_t expected =
              async_transfer ? async_expected_word(word, mode == "async_from_lds_correct")
                             : direct_lds_source_word(source_word);
          if (last_output[transfer_words + word] != expected) {
            std::cerr << mode << " payload mismatch at word " << word << '\n';
            result = 23;
            break;
          }
        }
      }
      // Direct-to-LDS controls include the guest M0 readbacks.
      const uint32_t m0_sum = target == "gfx942" ? 0x10000u : 0x40000u + 256u;
      const uint32_t control = async_transfer ? 0x1250a000u : 0xd7100000u + m0_sum;
      for (uint32_t thread = 0; thread < threads; ++thread) {
        if (last_output[2 * transfer_words + thread] != control + thread) {
          std::cerr << mode << " control mismatch at thread " << thread << '\n';
          result = 23;
          break;
        }
      }
    }
    if (uniform_subword) {
      const std::array<uint32_t, 4> expected =
          rocjitsu::consan::test::uniform_subword_output(mode, target);
      if (!std::equal(expected.begin(), expected.end(), last_output.begin())) {
        result = 23;
      }
    }
    if (defined) {
      for (uint32_t wave = 0; wave < wave_count; ++wave) {
        const uint32_t expected = mode == "atomic_f32_count"
                                      ? 0x40200000u
                                      : input + wave + (mode == "atomic_u32_count" ? 2u : 0u);
        if (last_output[wave] != expected) {
          result = 23;
        }
      }
    }
    if (flat_width || flat_half) {
      for (uint32_t wave = 0; wave < wave_count; ++wave) {
        const std::vector<uint32_t> expected =
            flat_width ? rocjitsu::consan::test::flat_wide_output(flat_width, input, wave)
                       : rocjitsu::consan::test::flat_half_output(target, wave);
        for (size_t word = 0; word < expected.size(); ++word) {
          const uint32_t observed = last_output[wave * expected.size() + word];
          if (observed != expected[word]) {
            std::cerr << "wave " << wave << " word " << word << " expected " << expected[word]
                      << " observed " << observed << '\n';
            result = 23;
          }
        }
      }
    }
    if (atomic_cas) {
      for (uint32_t wave = 0; wave < wave_count; ++wave) {
        const std::array<uint32_t, 4> expected = {input, wave == 0 ? 0x2468u : input,
                                                  1008 + 8 * wave, 0};
        if (!std::equal(expected.begin(), expected.end(), last_output.begin() + 4 * wave))
          result = 23;
      }
    }
    if (atomic_wide) {
      const uint32_t expected_high = mode == "atomic_f64_count" ? 0x40040000u : 4u;
      for (uint32_t wave = 0; wave < wave_count; ++wave) {
        if (last_output[2 * wave] != 0 || last_output[2 * wave + 1] != expected_high) {
          result = 23;
        }
      }
    }
    if (synchronized) {
      // This checks output preservation, not that a wait actually blocked: an
      // eager producer can also yield input without a barrier. The simulator's
      // Gfx1250PublicationBarrierBlocksAnEarlyConsumer test supplies that control.
      for (size_t word = 0; word < last_output.size(); ++word) {
        if (last_output[word] != (word == 0 ? input + uint32_t{mixed} : 0)) {
          result = 23;
        }
      }
    }
    if (transpose_bits) {
      // Partial EXEC on gfx950 is an undefined input used only for the simulator diagnosis.
      if (target != "gfx950" || transpose_scenario != "partial") {
        for (uint32_t thread = 0; thread < threads * workgroups; ++thread) {
          const auto expected = rocjitsu::consan::test::transpose_output(
              thread % wave_size, transpose_bits, target == "gfx950", transpose_scenario);
          if (!std::equal(expected.begin(), expected.end(), last_output.begin() + 4 * thread)) {
            result = 23;
          }
        }
      }
    } else if (wide_width || d16) {
      for (uint32_t wave = 0; wave < wave_count; ++wave) {
        std::array<uint32_t, 4> expected{input + wave, 0x01234567u, 0x76543210u, 0xa5a5a5a5u};
        if (mode == "wide_d16_peer") {
          expected = {input + wave, 0x89abcdefu, 0x13579bdfu, 0xfedcba98u};
        } else if (d16) {
          expected = rocjitsu::consan::test::d16_output(target, wave, mode == "wide_d16_u16",
                                                        mode == "wide_d16_i8");
        } else if (wide_width == 1) {
          const uint32_t byte = (0x80u + input + wave) & 0xffu;
          expected[0] = mode == "wide_i8" && (byte & 0x80) ? (0xffffff00u | byte) : byte;
          if (mode != "wide_b8_peer") {
            expected[1] = (byte << 24) | 0x00234567u;
          }
        } else if (mode == "wide_i16") {
          expected[0] += 0xffff8000u;
        } else if (wide_width == 2) {
          expected[0] += 0x8000u;
        } else {
          expected[1] = 0x89abcdefu;
        }
        if (wide_width >= 12) {
          expected[2] = 0x13579bdfu;
        }
        if (wide_width == 16) {
          expected[3] = 0xfedcba98u;
        }
        if (high_lane && wave * wave_size + wave_size - 1 >= threads) {
          expected.fill(0);
        }
        for (uint32_t word = 0; word < 4; ++word) {
          if (last_output[4 * wave + word] != expected[word]) {
            result = 23;
          }
        }
      }
    } else if (grouped) {
      for (uint32_t group = 0; group < workgroups; ++group) {
        for (uint32_t wave = 0; wave < wave_count; ++wave) {
          if (last_output[group * wave_count + wave] !=
              input + 16 * group + (group_barrier ? 0 : wave)) {
            result = 23;
          }
        }
      }
    }
    if (drain) {
      const auto drain_started = std::chrono::steady_clock::now();
      if (drain() != 0) {
        result = 22;
      }
      drain_wall_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
                           std::chrono::steady_clock::now() - drain_started)
                           .count();
    }
    if (!reuse_signal) {
      if (!require(hsa_signal_destroy(signal), "completed signal destroy") && result == 0) {
        result = 22;
      }
      signal = {};
    }
  }
  // This explicit finish is before signal/queue/executable teardown and HSA
  // shutdown, so GPU and capture last users are still inside HSA's lifetime.
  const auto finish_started = std::chrono::steady_clock::now();
  const int finish_status = finish ? finish() : 0;
  const int64_t finish_wall_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                     std::chrono::steady_clock::now() - finish_started)
                                     .count();
  if (finish_status != 0 && result == 0) {
    result = 22;
  }
  const rj_consan_statistics stats = statistics ? statistics() : rj_consan_statistics{};
  if (signal.handle && !require(hsa_signal_destroy(signal), "signal cleanup") && result == 0) {
    result = 22;
  }
  if (barrier_signal.handle &&
      !require(hsa_signal_destroy(barrier_signal), "barrier signal cleanup") && result == 0) {
    result = 22;
  }
  if (queue && !require(hsa_queue_destroy(queue), "queue cleanup") && result == 0) {
    result = 22;
  }
  if (reader.handle && !require(hsa_code_object_reader_destroy(reader), "reader cleanup") &&
      result == 0) {
    result = 22;
  }
  if (executable.handle && !require(hsa_executable_destroy(executable), "executable cleanup") &&
      result == 0) {
    result = 22;
  }
  if (arguments && !require(hsa_amd_memory_pool_free(arguments), "argument cleanup") &&
      result == 0) {
    result = 22;
  }
  if (counter && !require(hsa_amd_memory_pool_free(counter), "counter cleanup") && result == 0)
    result = 22;
  if (output && !require(hsa_amd_memory_pool_free(output), "output cleanup") && result == 0) {
    result = 22;
  }
  if (!require(hsa_shut_down(), "HSA shutdown") && result == 0) {
    result = 22;
  }
  if (plugin) {
    ::dlclose(plugin);
  }
  std::cout << "{\"app_status\":" << result << ",\"finish_status\":" << finish_status
            << ",\"completed\":" << completed
            << ",\"output_allocation_bytes\":" << output_allocation_bytes
            << ",\"dispatch_wall_ns\":" << dispatch_wall_ns
            << ",\"drain_wall_ns\":" << drain_wall_ns << ",\"finish_wall_ns\":" << finish_wall_ns;
  if (barrier_type) {
    std::cout << ",\"barrier_completion\":" << barrier_completion;
  }
  if (statistics) {
    std::cout << ",\"submitted\":" << stats.submitted << ",\"forwarded\":" << stats.forwarded
              << ",\"copied\":" << stats.copied << ",\"written\":" << stats.written
              << ",\"reused\":" << stats.reused;
  }
  std::cout << ",\"profiling_status\":" << profiling_status << "}\n";
  return result;
}

} // namespace

int main(int argc, char **argv) { return run(argc, argv); }
