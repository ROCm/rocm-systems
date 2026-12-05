/*
Copyright (c) 2020 - present Advanced Micro Devices, Inc. All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
*/
#include "RdciDiscoverySubSystem.h"

#include <getopt.h>
#include <unistd.h>

#include <cstring>
#include <iomanip>
#include <set>
#include <vector>

#include "common/rdc_utils.h"
#include "rdc/rdc.h"
#include "rdc/rdc_private.h"
#include "rdc_lib/RdcException.h"
#include "rdc_lib/rdc_common.h"

namespace amd {
namespace rdc {

RdciDiscoverySubSystem::RdciDiscoverySubSystem()
    : show_help_(false), is_list_(false), is_partition_(false), show_version_(false) {}

void RdciDiscoverySubSystem::parse_cmd_opts(int argc, char** argv) {
  const int HOST_OPTIONS = 1000;
  const int JSON_OPTIONS = 1001;
  const struct option long_options[] = {{"host", required_argument, nullptr, HOST_OPTIONS},
                                        {"help", optional_argument, nullptr, 'h'},
                                        {"unauth", optional_argument, nullptr, 'u'},
                                        {"list", optional_argument, nullptr, 'l'},
                                        {"json", optional_argument, nullptr, JSON_OPTIONS},
                                        {"version", optional_argument, nullptr, 'v'},
                                        {nullptr, 0, nullptr, 0}};

  int option_index = 0;
  int opt = 0;

  while ((opt = getopt_long(argc, argv, "hliuv", long_options, &option_index)) != -1) {
    switch (opt) {
      case HOST_OPTIONS:
        ip_port_ = optarg;
        break;
      case JSON_OPTIONS:
        set_json_output(true);
        break;
      case 'h':
        show_help_ = true;
        return;
      case 'u':
        use_auth_ = false;
        break;
      case 'l':
        is_list_ = true;
        break;
      case 'i':
        is_partition_ = true;
        break;
      case 'v':
        show_version_ = true;
        break;
      default:
        show_help();
        throw RdcException(RDC_ST_BAD_PARAMETER, "Unknown command line options");
    }
  }

  int opCount = (is_list_ ? 1 : 0) + (is_partition_ ? 1 : 0) + (show_version_ ? 1 : 0);
  if (opCount != 1) {
    show_help();
    throw RdcException(RDC_ST_BAD_PARAMETER, "Need to specify exactly one operation");
  }
}

void RdciDiscoverySubSystem::show_help() const {
  if (is_json_output()) return;
  std::cout << " discovery -- Used to discover and identify GPUs "
            << "and their attributes, as well as server version information.\n\n";
  std::cout << "Usage\n";
  std::cout << "    rdci discovery [--host <IP/FQDN>:port] [--json]"
            << " [-u] -l -v\n";
  std::cout << "\nFlags:\n";
  show_common_usage();
  std::cout << "  --json                         "
            << "Output using json.\n";
  std::cout << "  -l  --list                     list GPU discovered"
            << " on the system\n";
  std::cout << "  -i  --gpu-instance             list GPU discovered"
            << " on the system with partitions\n";
  std::cout << "  -v  --version                  Display version information of the"
            << " the server and libraries used by the server\n";
}

void RdciDiscoverySubSystem::show_attributes() {
  uint32_t gpu_index_list[RDC_MAX_NUM_DEVICES];
  uint32_t count = 0;

  rdc_status_t result = rdc_device_get_all(rdc_handle_, gpu_index_list, &count);
  if (result != RDC_ST_OK) {
    throw RdcException(result, "Fail to get device information");
  }
  if (count == 0) {
    if (is_json_output()) {
      std::cout << "\"gpus\" : [], \"status\": \"ok\"";
    } else {
      std::cout << "No GPUs found on the system\n";
    }
    return;
  }

  // Read every GPU first, so that a failure prints only the error. A GPU AMD SMI cannot
  // identify (RDC_ST_NOT_FOUND) keeps its index and is listed as unavailable.
  std::vector<rdc_device_attributes_t> attributes(count);
  std::vector<bool> available(count, true);
  for (uint32_t i = 0; i < count; i++) {
    result = rdc_device_get_attributes(rdc_handle_, gpu_index_list[i], &attributes[i]);
    if (result == RDC_ST_NOT_FOUND) {
      available[i] = false;
    } else if (result != RDC_ST_OK) {
      throw RdcException(result,
                         "Fail to get the attributes of GPU " + std::to_string(gpu_index_list[i]));
    }
  }

  if (is_json_output()) {
    std::cout << "\"gpus\" : [";
  } else {
    std::cout << count << " GPUs found.\n";
    std::cout << "------------------------------------------------"
              << "-----------------\n";
    std::cout << "GPU Index\t Device Information\n";
  }
  for (uint32_t i = 0; i < count; i++) {
    const rdc_device_attributes_t& attribute = attributes[i];
    if (is_json_output()) {
      if (available[i]) {
        std::cout << "{\"gpu_index\": \"" << i << "\", \"device_name\": \""
                  << rdc_escape_text(attribute.device_name, true) << "\"}";
      } else {
        std::cout << "{\"gpu_index\": \"" << i << "\", \"available\": false}";
      }
      if (i != count - 1) {
        std::cout << ",";
      }
    } else {
      std::cout << i << "\t\t"
                << (available[i] ? rdc_escape_text(attribute.device_name, false) : "unavailable")
                << std::endl;
    }
  }
  if (is_json_output()) {
    std::cout << ']';
  } else {
    std::cout << "------------------------------------------------"
              << "-----------------\n";
  }
}

void RdciDiscoverySubSystem::show_attributes_with_partitions() {
  uint32_t gpu_index_list[RDC_MAX_NUM_DEVICES];
  uint32_t count = 0;
  rdc_status_t result = rdc_device_get_all(rdc_handle_, gpu_index_list, &count);
  if (result != RDC_ST_OK) {
    throw RdcException(result, "Fail to get all devices");
  }

  if (count == 0) {
    if (is_json_output())
      std::cout << "\"gpus\" : [], \"status\": \"ok\"";
    else
      std::cout << "No GPUs found on the system\n";
    return;
  }

  // Read every GPU first, so that a failure prints only the error. A GPU AMD SMI cannot
  // identify (RDC_ST_NOT_FOUND) keeps its index and is listed as unavailable.
  std::vector<rdc_device_attributes_t> attributes(count);
  std::vector<uint16_t> num_partitions(count, 0);
  std::vector<bool> available(count, true);
  for (uint32_t i = 0; i < count; i++) {
    result = rdc_device_get_attributes(rdc_handle_, gpu_index_list[i], &attributes[i]);
    if (result == RDC_ST_NOT_FOUND) {
      available[i] = false;
      continue;
    }
    if (result != RDC_ST_OK) {
      throw RdcException(result,
                         "Fail to get the attributes of GPU " + std::to_string(gpu_index_list[i]));
    }
    result = rdc_get_num_partition(rdc_handle_, gpu_index_list[i], &num_partitions[i]);
    if (result != RDC_ST_OK) {
      throw RdcException(
          result, "Fail to get the partition count of GPU " + std::to_string(gpu_index_list[i]));
    }
  }

  // RDC lists GPU indexes GPU by GPU, a GPU's partitions in a row, including those AMD SMI
  // cannot identify (count 0 here). This rdcd counts each partition 1, so give each partition
  // the count of its GPU, read from the GPU's first partition instance; `gpu` is the GPU's place
  // in AMD SMI's list of sockets, taken to follow the order of the GPU indexes. An older rdcd
  // gives each partition its GPU's count already, and a GPU that cannot be partitioned
  // (UINT16_MAX) is listed once. A GPU that AMD SMI cannot identify at all has no count to read.
  // If its GPU indexes are at i, the walk passes them. If, at an identified GPU index i, the read
  // finds no identified GPU on socket `gpu` (its GPU was passed already, AMD SMI cannot identify
  // it, or RDC leaves the socket out of its list), the walk tries the next socket at the same i.
  // When the GPUs are in different modes or one cannot be partitioned, a GPU index can still end
  // with a wrong count if AMD SMI cannot identify a GPU at all, or if two GPUs next to each other
  // are each listed once with the same count. `gpu < RDC_MAX_NUM_DEVICES` only bounds the loop:
  // AMD SMI numbers the GPU sockets before its CPU sockets, and a system with that many GPU
  // sockets is not expected.
  for (uint32_t i = 0, gpu = 0; i < count && gpu < RDC_MAX_NUM_DEVICES; gpu++) {
    const uint16_t own = num_partitions[i];
    uint32_t indexes = 1;  // the GPU indexes this step passes
    if (own > 1 && own != UINT16_MAX) {
      // A GPU listed once, or an older rdcd's partitions of one GPU
      while (indexes < own && i + indexes < count &&
             (num_partitions[i + indexes] == own || !available[i + indexes])) {
        indexes++;
      }
    } else if (own <= 1) {
      rdc_entity_info_t first_instance = {};
      first_instance.device_index = gpu;
      first_instance.instance_index = 0;
      first_instance.entity_role = RDC_DEVICE_ROLE_PARTITION_INSTANCE;
      first_instance.device_type = RDC_DEVICE_TYPE_GPU;
      uint16_t gpu_count = 0;
      const rdc_status_t status = rdc_get_num_partition(
          rdc_handle_, rdc_get_entity_index_from_info(first_instance), &gpu_count);
      if (status == RDC_ST_OK && gpu_count > 1 && gpu_count != UINT16_MAX) {
        // Its partitions: the GPU indexes that count 1 or cannot be read, up to its count (at
        // least index i)
        indexes = 0;
        while (indexes < gpu_count && i + indexes < count && num_partitions[i + indexes] <= 1) {
          if (available[i + indexes]) {
            num_partitions[i + indexes] = gpu_count;
          }
          indexes++;
        }
      } else if (!available[i]) {
        while (i + indexes < count && !available[i + indexes]) {
          indexes++;
        }
      } else if (status == RDC_ST_NOT_FOUND) {
        continue;  // read the next socket for index i
      }
      // Any other result keeps the counts read above instead of failing discovery: an rdcd from
      // ROCm 10.1 or 10.2 fails this read for a socket on which it lists no GPU, as
      // RDC_ST_UNKNOWN_ERROR.
    }
    i += indexes;
  }

  // Print header.
  if (!is_json_output()) {
    std::cout << count << " GPUs found." << std::endl;
    std::cout << "---------------------------------------------------------------------"
              << std::endl;
    std::cout << std::setw(12) << std::left << "GPU Index" << std::setw(20) << "Instance Index"
              << std::setw(25) << "Device Information" << std::setw(8) << "XCC" << std::setw(8)
              << "DECODER" << std::endl;
  } else {
    std::cout << "\"gpus\" : [";
  }

  // A resource count, or N/A when it cannot be read
  auto profile_string = [this](uint32_t entity_index, rdc_instance_resource_type_t type,
                               rdc_resource_profile_t* profile) {
    *profile = {};
    if (rdc_instance_profile_get(rdc_handle_, entity_index, type, profile) != RDC_ST_OK) {
      return std::string("N/A");
    }
    return std::to_string(profile->partition_resource);
  };
  // Each GPU index's socket and partition
  const std::vector<GpuPartition> partitions = GpuPartitions(num_partitions);

  // Loop over each GPU.
  for (uint32_t i = 0; i < count; i++) {
    const rdc_device_attributes_t& attribute = attributes[i];
    if (!available[i]) {
      if (!is_json_output()) {
        std::cout << std::setw(12) << std::left << i << std::setw(20) << "" << "unavailable"
                  << std::endl;
      } else {
        std::cout << "{\"gpu_index\": \"" << i << "\", \"available\": false"
                  << (i != count - 1 ? "}," : "}");
      }
      continue;
    }

    // Build physical device entity info.
    rdc_entity_info_t phys_info;
    phys_info.device_index = i;
    phys_info.instance_index = 0;
    phys_info.entity_role = RDC_DEVICE_ROLE_PHYSICAL;
    phys_info.device_type = RDC_DEVICE_TYPE_GPU;
    uint32_t phys_entity_index = rdc_get_entity_index_from_info(phys_info);

    rdc_resource_profile_t phys_xcc = {};
    rdc_resource_profile_t phys_decoder_profile = {};
    std::string phys_xcc_str = profile_string(phys_entity_index, RDC_ACCELERATOR_XCC, &phys_xcc);
    std::string phys_decoder_str =
        profile_string(phys_entity_index, RDC_ACCELERATOR_DECODER, &phys_decoder_profile);

    if (!is_json_output()) {
      std::cout << std::setw(12) << std::left << i << std::setw(20) << "" << std::setw(25)
                << rdc_escape_text(attribute.device_name, false) << std::setw(8) << phys_xcc_str
                << std::setw(8) << phys_decoder_str << std::endl;
    } else {
      std::cout << "{\"gpu_index\": \"" << i << "\", "
                << "\"device_name\": \"" << rdc_escape_text(attribute.device_name, true) << "\", "
                << "\"physical\": {"
                << "\"xcc\": \"" << phys_xcc_str << "\", "
                << "\"decoder\": \"" << phys_decoder_str << "\" "
                << "}";
    }

    // A GPU index that is a partition shows it as g<socket>.<partition>, the ID RDC takes
    const GpuPartition& slot = partitions[i];
    if (slot.partition >= 0) {
      rdc_entity_info_t part_info;
      part_info.device_index = slot.socket;
      part_info.instance_index = static_cast<uint32_t>(slot.partition);
      part_info.entity_role = RDC_DEVICE_ROLE_PARTITION_INSTANCE;
      part_info.device_type = RDC_DEVICE_TYPE_GPU;
      uint32_t part_entity_index = rdc_get_entity_index_from_info(part_info);
      std::string instance_str =
          "g" + std::to_string(slot.socket) + "." + std::to_string(slot.partition);

      rdc_resource_profile_t part_xcc = {};
      rdc_resource_profile_t part_decoder = {};
      std::string part_xcc_str = profile_string(part_entity_index, RDC_ACCELERATOR_XCC, &part_xcc);
      std::string part_decoder_str =
          profile_string(part_entity_index, RDC_ACCELERATOR_DECODER, &part_decoder);
      std::string starColumn = " ";
      if (part_decoder.num_partitions_share_resource > 1) {
        starColumn = "*";
      }

      if (!is_json_output()) {
        std::cout << std::setw(12) << "" << std::setw(20) << instance_str << std::setw(25) << ""
                  << std::setw(7) << part_xcc_str << std::setw(1) << starColumn << std::setw(8)
                  << part_decoder_str << std::endl;
      } else {
        std::string decoder_shared =
            (part_decoder.num_partitions_share_resource > 1) ? "true" : "false";
        std::cout << ", \"partitions\": [{\"instance_index\": \"" << instance_str << "\", "
                  << "\"xcc\": \"" << part_xcc_str << "\", "
                  << "\"decoder\": \"" << part_decoder_str << "\", "
                  << "\"decoder_shared\": " << decoder_shared << "}]";
      }
    }

    if (is_json_output()) {
      if (i != count - 1)
        std::cout << "},";
      else
        std::cout << "}";
    }
  }

  if (!is_json_output()) {
    std::cout << "---------------------------------------------------------------------"
              << std::endl;
    std::cout << "* if the resource is shared" << std::endl;
  } else {
    std::cout << ']';
  }
}

void RdciDiscoverySubSystem::show_version() {
  rdc_component_version_t smiv;
  rdc_status_t result = rdc_device_get_component_version(rdc_handle_, RDC_AMDSMI_COMPONENT, &smiv);
  if (result != RDC_ST_OK) {
    throw RdcException(result, std::string("Fail to get the AMD SMI library version: ") +
                                   rdc_status_string(result));
  }

  mixed_component_version_t rdcdv;
  result = get_mixed_component_version(rdc_handle_, RDCD_COMPONENT, &rdcdv);
  if (result != RDC_ST_OK) {
    throw RdcException(result,
                       std::string("Fail to get the rdcd version: ") + rdc_status_string(result));
  }

  if (is_json_output()) {
    std::cout << "\"version\" : ";
    std::cout << '{';
    std::cout << "\"rdcd\": "
              << "\"" << rdc_escape_text(rdcdv.version, true) << "\", ";
    std::cout << "\"amdsmi_lib\": "
              << "\"" << rdc_escape_text(smiv.version, true) << "\"";
    std::cout << '}';
  } else {
    std::cout << "RDCD : " << rdc_escape_text(rdcdv.version, false) << "  |  "
              << "AMDSMI Library : " << rdc_escape_text(smiv.version, false) << std::endl;
  }

  return;
}

void RdciDiscoverySubSystem::process() {
  if (show_help_) {
    return show_help();
  }

  if (is_list_) {
    return show_attributes();
  }

  if (is_partition_) {
    return show_attributes_with_partitions();
  }

  if (show_version_) {
    return show_version();
  }
}

}  // namespace rdc
}  // namespace amd
