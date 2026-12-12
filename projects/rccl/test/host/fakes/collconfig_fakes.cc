/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Fakes for the symbols defined by src/config/collconfig.cc. collTaskAppend
// reads a per-call config through these two, so a target that includes
// enqueue.cc and covers collTaskAppend references them.
//
// The isolation predicate is reproduced rather than stubbed: it is pure
// arithmetic over the config header, so a copy cannot drift in behaviour, only
// in the fields it knows about. The mask query is faithful for the
// no-selection case and fails loud otherwise, because honoring a selection
// needs the real parser (ncclAlgParse / ncclAlgValidForFuncMask, src/config/
// algorithm_{parser,registry}.cc), which this binary does not link: a test that
// scripts config->algSelection must add those oracle TUs to the target rather
// than silently read back "automatic".

#include <cstdint>

#include "nccl.h"
#include "config/collconfig.h"

#include "collconfig_fakes.h"
#include "fail_loud.h"
#include "signature-drift.h"

ASSERT_HOOK_MATCHES_PROD(g_parseCollConfig, ncclParseCollConfig);
ASSERT_HOOK_MATCHES_PROD(g_collConfigGetAlgMask, ncclCollConfigGetAlgMask);
#undef ASSERT_HOOK_MATCHES_PROD

// Mirrors src/config/collconfig.cc: a zero-size config means no user config.
hipEvent_t ncclCollConfigGetLaunchCompletionEvent(const ncclCollConfig_t* c) {
  return (c == nullptr || c->size == 0) ? nullptr : c->launchCompletionEvent;
}

bool ncclCollConfigHasAlgSelection(const ncclCollConfig_t* config) {
  if (config == NULL) return false;
  return config->algSelection != NCCL_CONFIG_UNDEF_PTR && config->algSelection[0] != '\0';
}

bool ncclCollConfigNeedAggIsolate(const ncclCollConfig_t* config) {
  if (config->size == 0) return false;  // no user config passed
  if (config->minCTAs != NCCL_CONFIG_UNDEF_INT || config->maxCTAs != NCCL_CONFIG_UNDEF_INT) return true;
  if (config->nvlsCTAs != NCCL_CONFIG_UNDEF_INT) return true;
  if (ncclCollConfigHasAlgSelection(config)) return true;
  return false;
}

// Reproduces ncclCollConfigResolveCTAPolicy as pure arithmetic, the same way ncclCollConfigNeedAggIsolate is.
int ncclCollConfigResolveCTAPolicy(int configVal, int commVal, bool envOverridden) {
  if (envOverridden || configVal == NCCL_CONFIG_UNDEF_INT) return commVal;
  if ((configVal & NCCL_CTA_POLICY_ZERO) && (configVal & NCCL_CTA_POLICY_EFFICIENCY)) {
    configVal &= ~NCCL_CTA_POLICY_EFFICIENCY;
  }
  return configVal;
}

static ncclResult_t DefaultCollConfigGetAlgMask(const ncclCollConfig_t* config, ncclFunc_t, rcclTuningMask* outMask) {
  if (ncclCollConfigHasAlgSelection(config)) {
    FailLoud("collconfig_fakes", "ncclCollConfigGetAlgMask: config->algSelection needs the real parser");
  }
  *outMask = rcclTuningMask();  // no selection -> automatic
  return ncclSuccess;
}
std::function<ncclResult_t(const ncclCollConfig_t*, ncclFunc_t, rcclTuningMask*)> g_collConfigGetAlgMask =
    DefaultCollConfigGetAlgMask;
ncclResult_t ncclCollConfigGetAlgMask(const ncclCollConfig_t* config, ncclFunc_t func, rcclTuningMask* outMask) {
  return g_collConfigGetAlgMask(config, func, outMask);
}

static ncclResult_t DefaultParseCollConfig(const ncclCollConfig_t*, ncclCollConfig_t*) {
  FailLoudUnfaked("collconfig_fakes", "ncclParseCollConfig");
}
std::function<ncclResult_t(const ncclCollConfig_t*, ncclCollConfig_t*)> g_parseCollConfig = DefaultParseCollConfig;
ncclResult_t ncclParseCollConfig(const ncclCollConfig_t* config, ncclCollConfig_t* internal) {
  return g_parseCollConfig(config, internal);
}

void ResetCollConfigFakes() {
  g_parseCollConfig = DefaultParseCollConfig;
  g_collConfigGetAlgMask = DefaultCollConfigGetAlgMask;
}
