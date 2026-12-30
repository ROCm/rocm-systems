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
#include "rdc_lib/impl/RdcGroupSettingsImpl.h"

#include <cstring>
#include <ctime>

#include "amd_smi/amdsmi.h"
#include "rdc_lib/RdcLogger.h"
#include "rdc_lib/impl/RdcPartitionImpl.h"
#include "rdc_lib/impl/SmiUtils.h"
#include "rdc_lib/rdc_common.h"

namespace amd {
namespace rdc {

// Copies a name into a char array of RDC_MAX_STR_LENGTH bytes, zero-filled after it. A longer
// name is cut before the character that the cut would split, so that a valid UTF-8 name stays
// valid.
static void copy_name(char (&to)[RDC_MAX_STR_LENGTH], const char* name) {
  memset(to, 0, sizeof(to));
  size_t length = strnlen(name, RDC_MAX_STR_LENGTH);
  if (length == RDC_MAX_STR_LENGTH) {
    length = RDC_MAX_STR_LENGTH - 1;
    // name[length] is the first byte left out: back up over a split character's
    // continuation bytes (10xxxxxx) to its first byte.
    while (length > 0 && (static_cast<unsigned char>(name[length]) & 0xC0) == 0x80) {
      --length;
    }
  }
  memcpy(to, name, length);
}

RdcGroupSettingsImpl::RdcGroupSettingsImpl(const RdcPartitionPtr& partition)
    : partition_(partition) {
  // Add the default job stats fields
  rdc_field_t job_fields[] = {RDC_FI_GPU_MEMORY_USAGE,
                              RDC_FI_POWER_USAGE,
                              RDC_FI_GPU_CLOCK,
                              RDC_FI_GPU_UTIL,
                              RDC_FI_PCIE_TX,
                              RDC_FI_PCIE_RX,
                              RDC_FI_PCIE_BANDWIDTH,
                              RDC_FI_PCIE_LC_PERF_OTHER_END_RECOVERY,
                              RDC_FI_PCIE_NAK_RCVD_COUNT_ACC,
                              RDC_FI_PCIE_NAK_SENT_COUNT_ACC,
                              RDC_FI_MEM_CLOCK,
                              RDC_FI_GPU_TEMP};
  char job_field_group[] = "JobStatsFields";
  rdc_field_grp_t fgid = JOB_FIELD_ID;

  rdc_group_field_create(sizeof(job_fields) / sizeof(uint32_t), job_fields, job_field_group, &fgid);
}

rdc_status_t RdcGroupSettingsImpl::rdc_group_gpu_create(const char* group_name,
                                                        rdc_gpu_group_t* p_rdc_group_id) {
  // rdci prints names to other users: clean text only
  if (group_name == nullptr || !rdc_is_clean_text(group_name, strlen(group_name))) {
    return RDC_ST_BAD_PARAMETER;
  }
  RDC_LOG(RDC_DEBUG, "Create group " << group_name);
  rdc_group_info_t ginfo;
  copy_name(ginfo.group_name, group_name);
  ginfo.count = 0;

  std::lock_guard<std::mutex> guard(group_mutex_);
  if (gpu_group_.size() >= RDC_MAX_NUM_GROUPS) {
    return RDC_ST_MAX_LIMIT;
  }
  gpu_group_.emplace(cur_group_id_, ginfo);
  *p_rdc_group_id = cur_group_id_;
  cur_group_id_++;

  return RDC_ST_OK;
}

rdc_status_t RdcGroupSettingsImpl::rdc_group_gpu_destroy(rdc_gpu_group_t p_rdc_group_id) {
  std::lock_guard<std::mutex> guard(group_mutex_);
  if (!gpu_group_.erase(p_rdc_group_id)) return RDC_ST_GROUP_NOT_FOUND;
  return RDC_ST_OK;
}

rdc_status_t RdcGroupSettingsImpl::rdc_group_gpu_add(rdc_gpu_group_t groupId, uint32_t gpu_index) {
  std::lock_guard<std::mutex> guard(group_mutex_);
  auto ite = gpu_group_.find(groupId);
  if (ite == gpu_group_.end()) {
    return RDC_ST_GROUP_NOT_FOUND;
  }

  rdc_entity_info_t entity_info = rdc_get_info_from_entity_index(gpu_index);

  uint16_t num_partitions = 0;
  // Pass the full entity index so the partition helper resolves the correct socket for
  // CPX partition instances (entity_info.device_index alone is only the socket index).
  rdc_status_t status = partition_->rdc_get_num_partition_impl(gpu_index, &num_partitions);
  // A GPU AMD SMI cannot identify keeps its index in groups, and so does each of its partition
  // instances; their fields read as not found. Such a GPU has no partition count to check an
  // instance against, so the instance needs a slot (a placeholder) in the GPU table.
  bool unavailable_instance = false;
  if (status == RDC_ST_NOT_FOUND) {
    amdsmi_processor_handle unused = nullptr;
    if (entity_info.entity_role == RDC_DEVICE_ROLE_PHYSICAL && entity_info.instance_index == 0) {
      num_partitions = 1;
      status = RDC_ST_OK;
    } else if (get_processor_handle_from_id(gpu_index, &unused) == AMDSMI_STATUS_NOT_FOUND) {
      unavailable_instance = true;
      status = RDC_ST_OK;
    }
  }
  if (status != RDC_ST_OK) {
    RDC_LOG(RDC_ERROR, "rdc_group_gpu_add: get_num_partition failed for gpu_index="
                           << gpu_index << " device_index=" << entity_info.device_index
                           << " instance_index=" << entity_info.instance_index
                           << " role=" << entity_info.entity_role << " status=" << status);
    return status;
  }
  RDC_LOG(RDC_DEBUG, "rdc_group_gpu_add: gpu_index=" << gpu_index
                                                     << " device_index=" << entity_info.device_index
                                                     << " num_partitions=" << num_partitions
                                                     << " role=" << entity_info.entity_role);

  if (num_partitions != UINT16_MAX && num_partitions > 1) {
    if (entity_info.entity_role == RDC_DEVICE_ROLE_PARTITION_INSTANCE) {
      if (entity_info.instance_index >= num_partitions) {
        RDC_LOG(RDC_INFO, "Invalid partition instance: GPU "
                              << entity_info.device_index << " supports " << num_partitions
                              << " partitions, but instance index is "
                              << entity_info.instance_index);
        return RDC_ST_BAD_PARAMETER;
      }
    }
  } else if (!unavailable_instance) {
    // A GPU that is not partitioned has one partition, partition instance 0, which a group takes
    // as it takes the instances of a GPU with several partitions.
    if ((entity_info.entity_role != RDC_DEVICE_ROLE_PHYSICAL) &&
        (entity_info.device_type == RDC_DEVICE_TYPE_GPU) && (entity_info.instance_index != 0)) {
      RDC_LOG(RDC_INFO, "GPU " << entity_info.device_index
                               << " has one partition, but partition instance "
                               << entity_info.instance_index << " was provided.");
      return RDC_ST_BAD_PARAMETER;
    }
  }

  // Check whether the index already exists. It compares entity indexes: a GPU and one of its
  // partition instances, such as g0 and g0.0 of a GPU with one partition, are two entries even
  // where they name the same GPU.
  for (uint32_t i = 0; i < ite->second.count; i++) {
    if (ite->second.entity_ids[i] == gpu_index) {
      RDC_LOG(RDC_INFO, "Fail to add " << gpu_index << " to GPU group " << groupId
                                       << " as it is already exists");
      return RDC_ST_BAD_PARAMETER;
    }
  }
  if (ite->second.count < RDC_GROUP_MAX_ENTITIES) {
    ite->second.entity_ids[ite->second.count] = gpu_index;
    ite->second.count++;
  } else {
    return RDC_ST_MAX_LIMIT;
  }

  return RDC_ST_OK;
}

rdc_status_t RdcGroupSettingsImpl::rdc_group_gpu_get_info(rdc_gpu_group_t p_rdc_group_id,
                                                          rdc_group_info_t* p_rdc_group_info) {
  std::lock_guard<std::mutex> guard(group_mutex_);
  auto ite = gpu_group_.find(p_rdc_group_id);
  if (ite != gpu_group_.end()) {
    auto info = ite->second;
    strncpy_with_null(p_rdc_group_info->group_name, info.group_name, RDC_MAX_STR_LENGTH);
    p_rdc_group_info->count = info.count;
    for (uint32_t i = 0; i < info.count; i++) {
      p_rdc_group_info->entity_ids[i] = info.entity_ids[i];
    }
  } else {
    return RDC_ST_GROUP_NOT_FOUND;
  }

  return RDC_ST_OK;
}

rdc_status_t RdcGroupSettingsImpl::rdc_group_get_all_ids(rdc_gpu_group_t group_id_list[],
                                                         uint32_t* count) {
  if (!count) {
    return RDC_ST_BAD_PARAMETER;
  }

  *count = 0;
  std::lock_guard<std::mutex> guard(group_mutex_);
  auto ite = gpu_group_.begin();
  for (; ite != gpu_group_.end(); ite++) {
    if (*count >= RDC_MAX_NUM_GROUPS) {
      return RDC_ST_MAX_LIMIT;
    }
    group_id_list[*count] = ite->first;
    (*count)++;
  }

  return RDC_ST_OK;
}

rdc_status_t RdcGroupSettingsImpl::rdc_group_field_create(uint32_t num_field_ids,
                                                          rdc_field_t* field_ids,
                                                          const char* field_group_name,
                                                          rdc_field_grp_t* rdc_field_group_id) {
  // rdci prints names to other users: clean text only
  if (field_group_name == nullptr ||
      !rdc_is_clean_text(field_group_name, strlen(field_group_name))) {
    return RDC_ST_BAD_PARAMETER;
  }
  RDC_LOG(RDC_DEBUG, "Create field group " << field_group_name);
  rdc_field_group_info_t finfo;
  finfo.count = num_field_ids;
  copy_name(finfo.group_name, field_group_name);
  if (num_field_ids <= RDC_MAX_FIELD_IDS_PER_FIELD_GROUP) {
    for (uint32_t i = 0; i < num_field_ids; i++) {
      finfo.field_ids[i] = field_ids[i];
    }
  } else {
    return RDC_ST_MAX_LIMIT;
  }

  std::lock_guard<std::mutex> guard(field_group_mutex_);
  // The field group of job statistics is RDC's own: it takes none of the user's field groups.
  if (field_group_.size() - field_group_.count(JOB_FIELD_ID) >= RDC_MAX_NUM_FIELD_GROUPS) {
    return RDC_ST_MAX_LIMIT;
  }
  field_group_.emplace(cur_field_group_id_, finfo);
  *rdc_field_group_id = cur_field_group_id_;
  cur_field_group_id_++;

  return RDC_ST_OK;
}

rdc_status_t RdcGroupSettingsImpl::rdc_group_field_add_field(rdc_field_grp_t rdc_field_group_id,
                                                             rdc_field_t field_id) {
  if (rdc_field_group_id == JOB_FIELD_ID) {
    RDC_LOG(RDC_INFO, "Cannot change system JOB_FIELD_ID field group");
    return RDC_ST_BAD_PARAMETER;
  }
  std::lock_guard<std::mutex> guard(field_group_mutex_);

  auto ite = field_group_.find(rdc_field_group_id);
  if (ite == field_group_.end()) {
    return RDC_ST_FLDGROUP_NOT_FOUND;
  }

  // Check if field already exists in the group
  for (uint32_t i = 0; i < ite->second.count; i++) {
    if (ite->second.field_ids[i] == field_id) {
      return RDC_ST_BAD_PARAMETER;
    }
  }

  // Check if we have room for another field
  if (ite->second.count >= RDC_MAX_FIELD_IDS_PER_FIELD_GROUP) {
    return RDC_ST_MAX_LIMIT;
  }

  // Add the field to the group
  ite->second.field_ids[ite->second.count] = field_id;
  ite->second.count++;

  return RDC_ST_OK;
}

rdc_status_t RdcGroupSettingsImpl::rdc_group_field_destroy(rdc_field_grp_t rdc_field_group_id) {
  if (rdc_field_group_id == JOB_FIELD_ID) {
    RDC_LOG(RDC_INFO, "Cannot delete system JOB_FIELD_ID field group");
    return RDC_ST_BAD_PARAMETER;
  }
  std::lock_guard<std::mutex> guard(field_group_mutex_);
  if (!field_group_.erase(rdc_field_group_id)) return RDC_ST_FLDGROUP_NOT_FOUND;
  return RDC_ST_OK;
}

rdc_status_t RdcGroupSettingsImpl::rdc_group_field_get_info(
    rdc_field_grp_t rdc_field_group_id, rdc_field_group_info_t* field_group_info) {
  std::lock_guard<std::mutex> guard(field_group_mutex_);
  auto ite = field_group_.find(rdc_field_group_id);
  if (ite != field_group_.end()) {
    auto info = ite->second;
    strncpy_with_null(field_group_info->group_name, info.group_name, RDC_MAX_STR_LENGTH);
    field_group_info->count = info.count;
    for (uint32_t i = 0; i < info.count; i++) {
      field_group_info->field_ids[i] = info.field_ids[i];
    }
  } else {
    return RDC_ST_FLDGROUP_NOT_FOUND;
  }
  return RDC_ST_OK;
}

rdc_status_t RdcGroupSettingsImpl::rdc_group_field_get_all_ids(
    rdc_field_grp_t field_group_id_list[], uint32_t* count) {
  if (!count) {
    return RDC_ST_BAD_PARAMETER;
  }

  *count = 0;
  std::lock_guard<std::mutex> guard(field_group_mutex_);
  auto ite = field_group_.begin();
  for (; ite != field_group_.end(); ite++) {
    if (*count >= RDC_MAX_NUM_FIELD_GROUPS) {
      return RDC_ST_MAX_LIMIT;
    }

    // Skip system defined JOB_FIELD_ID
    if (ite->first == JOB_FIELD_ID) continue;

    field_group_id_list[*count] = ite->first;
    (*count)++;
  }

  return RDC_ST_OK;
}

}  // namespace rdc
}  // namespace amd
