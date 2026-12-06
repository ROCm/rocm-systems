/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Implementation of the src/misc/xtp_wrap.cc fakes. See xtp_fakes.h.

#include "xtp_fakes.h"
#include "signature-drift.h"

ASSERT_HOOK_MATCHES_PROD(g_xtpClassAInt, rcclXtpClassAInt);
ASSERT_HOOK_MATCHES_PROD(g_xtpActive, rcclXtpActive);
ASSERT_HOOK_MATCHES_PROD(g_xtpCommFree, rcclXtpCommFree);

static bool DefaultXtpClassAInt(struct ncclComm*, const char*, int64_t*) { return false; }
static bool DefaultXtpActive() { return false; }
static void DefaultXtpCommFree(struct ncclComm*) {}

std::function<bool(struct ncclComm*, const char*, int64_t*)> g_xtpClassAInt = DefaultXtpClassAInt;
std::function<bool()> g_xtpActive = DefaultXtpActive;
std::function<void(struct ncclComm*)> g_xtpCommFree = DefaultXtpCommFree;

void ResetXtpFakes() {
  g_xtpClassAInt = DefaultXtpClassAInt;
  g_xtpActive = DefaultXtpActive;
  g_xtpCommFree = DefaultXtpCommFree;
}

bool rcclXtpClassAInt(struct ncclComm* comm, const char* key, int64_t* out) { return g_xtpClassAInt(comm, key, out); }
bool rcclXtpActive() { return g_xtpActive(); }
void rcclXtpCommFree(struct ncclComm* comm) { g_xtpCommFree(comm); }
