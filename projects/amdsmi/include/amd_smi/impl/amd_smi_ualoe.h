// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "amd_smi/amdsmi.h"
#include "amd_smi/impl/amd_smi_gpu_device.h"

/**
 *  @brief Populate physical_acc_id for a single GPU via UALoE. Implemented in
 *  amd_smi_ualoe.cc; keeps ualoe_lib types out of amd_smi.cc.
 *
 *  @note Unlike sibling UALoE functions, this does not acquire the device's
 *  SMIGPUDEVICE_MUTEX internally; the caller must already hold it.
 *
 *  @param[in]  device GPU device to query.
 *  @param[out] phys_id Physical accelerator ID; sentinel-filled on any
 *  NOT_SUPPORTED/error path.
 *
 *  @retval ::AMDSMI_STATUS_SUCCESS on success, ::AMDSMI_STATUS_NOT_SUPPORTED if the
 *  device has no active UALoE session.
 */
amdsmi_status_t get_physical_acc_id_from_ualoe(amd::smi::AMDSmiGPUDevice* device,
                                               uint32_t* phys_id);

/**
 *  @brief Fall back physical_acc_id to oam_id when the device has no UALink
 *  fabric (e.g. MI3XX), so it reports the same physical identifier as
 *  UALink-equipped hardware (e.g. MI4XX).
 *
 *  @note Gated on an explicit capability check (@p has_ualink) rather than
 *  just physical_acc_id's UINT32_MAX sentinel: a UALoE session that merely
 *  failed to open on fabric-equipped hardware also leaves physical_acc_id at
 *  that sentinel, and must not be mistaken for "no fabric".
 *
 *  @param[in] has_ualink Whether the device has a UALink fabric; see
 *  AMDSmiGPUDevice::device_has_ualink().
 *  @param[in] oam_id The device's oam_id (UINT32_MAX if not supported).
 *  @param[in,out] physical_acc_id Replaced with oam_id only when still
 *  UINT32_MAX and the device has no UALink fabric; left untouched otherwise.
 */
void apply_physical_acc_id_oam_fallback(bool has_ualink, uint32_t oam_id,
                                        uint32_t* physical_acc_id);
