// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
//
// Optional runtime binding to an XTP tuning-profile reader, dlopen'd when
// RCCL_XTP names a bundle directory. Every entry point fails closed, so callers
// keep their built-in tuning when no profile applies.

#ifndef XTP_WRAP_H_
#define XTP_WRAP_H_

#include <cstdint>

struct ncclComm;

// Looks up a comm-level knob ("PXN_DISABLE", "P2P_NET_CHUNKSIZE", ...) in the
// profile matching this comm. Binds the comm on first use and re-binds when its
// topology facts change. Returns false and leaves *out untouched when no
// profile supplies the knob. Does not check the environment; callers do that.
bool rcclXtpClassAInt(struct ncclComm* comm, const char* key, int64_t* out);

// True if the reader and bundle loaded. Used to check that all ranks agree.
bool rcclXtpActive();

// Releases the binding held for comm. Safe on a comm that was never bound.
void rcclXtpCommFree(struct ncclComm* comm);

#endif // XTP_WRAP_H_
