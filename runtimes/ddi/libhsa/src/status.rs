// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

//! HSA status translation and the C ABI panic boundary.

#[cfg(not(test))]
use crate::admission::{ApiLeaseScope, process_admission};
#[cfg(not(test))]
use crate::ffi::NOT_INITIALIZED;
use crate::ffi::{ERROR, INVALID_ARGUMENT, NOT_SUPPORTED, OUT_OF_RESOURCES, RESOURCE_BUSY, Status};

#[allow(clippy::needless_pass_by_value)]
/// Maps a private native error to its HSA status.
pub(crate) fn map_error(error: rocddi::Error) -> Status {
    match error.kind() {
        rocddi::ErrorKind::InvalidArgument => INVALID_ARGUMENT,
        rocddi::ErrorKind::Unsupported => NOT_SUPPORTED,
        rocddi::ErrorKind::ResourceExhausted => OUT_OF_RESOURCES,
        // Busy describes a live native dependency. Only queue-handle
        // validation in the queue adapter may return INVALID_QUEUE.
        rocddi::ErrorKind::Busy => RESOURCE_BUSY,
        _ => ERROR,
    }
}

/// Runs an HSA ABI operation behind the panic-to-status boundary.
pub(crate) fn boundary(operation: impl FnOnce() -> Status) -> Status {
    boundary_with_rejection(|| {}, operation)
}

/// Some APIs promise output initialization even when admission is closed.
/// Keep that work inside the process guard so fork children never touch
/// inherited application storage.
pub(crate) fn boundary_with_rejection(
    on_closed: impl FnOnce(),
    operation: impl FnOnce() -> Status,
) -> Status {
    if !crate::platform::process_is_current() {
        return crate::ffi::NOT_INITIALIZED;
    }
    #[cfg(not(test))]
    {
        let Some(token) = process_admission().enter_static() else {
            return plain_boundary(|| {
                on_closed();
                NOT_INITIALIZED
            });
        };
        ApiLeaseScope::run(token, || plain_boundary(operation))
    }
    #[cfg(test)]
    {
        let _ = on_closed;
        plain_boundary(operation)
    }
}

/// Runs lifecycle and pure ABI operations without requiring HSA admission.
pub(crate) fn plain_boundary(operation: impl FnOnce() -> Status) -> Status {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(operation)).unwrap_or(ERROR)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests;
