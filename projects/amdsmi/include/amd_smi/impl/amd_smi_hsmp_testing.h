// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>

#include "amd_smi/amdsmi.h"

// Library-local test seam for the HSMP read-back policy. Not amdsmi_-prefixed, so
// the linker version script keeps it out of libamd_smi.so; tests reach it through
// the static archive. Shared by the definitions (src/amd_smi/amd_smi.cc) and the
// unit tests so the signatures stay in sync.

// Minimum HSMP protocol version for the read-back getters.
constexpr uint32_t kSmiHsmpReadbackMinProto = 7;

// True for Family 1Ah Model 50h-5Fh. This range is observed, not documented by
// ESMI. It gates the HSMP read-back getters and power-efficiency modes 4 and 5.
// Single place to extend when a newer model is validated on hardware.
bool smi_hsmp_is_family_1ah_model_50h_5fh(uint32_t family, uint32_t model);

// Pure policy behind the HSMP read-back getters (APB status, XGMI link width,
// DF P-state range). Returns AMDSMI_STATUS_SUCCESS when the protocol version is
// 7 or later and the CPU is Family 1Ah Model 50h-5Fh, otherwise
// AMDSMI_STATUS_NOT_SUPPORTED.
amdsmi_status_t smi_hsmp_readback_policy(uint32_t hsmp_proto_ver, uint32_t family, uint32_t model);
