// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

//! Shared admission and output-publication rules for the AMDF entry points.
//!
//! The imported C contract requires each handle to come from this provider and
//! remain alive, with its borrowed parents, throughout the operation. It also
//! requires destruction to be serialized against other uses. Pointer alignment
//! checks cannot prove those properties; adding a handle registry here would
//! change both ownership and the cost of ordinary metadata queries.
//!
//! A caller supplies the declared readable input extent and writable output
//! extent. Output payload fields may be uninitialized: only their header is read
//! before success publishes a complete record. Larger caller extents and their
//! trailing bytes survive unchanged. Count/prefix enumeration is the explicit
//! exception to the usual rule that failure leaves every output untouched.
//! Entry-point unsafe blocks rely on these common obligations; comments at
//! acquisition, publication, and destruction explain the additional ownership
//! transitions that require care.

use crate::generated::amdf::*;
use std::mem::{align_of, size_of};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicU64, Ordering};

pub(crate) const INVALID: u64 = AMDF_STATUS_CODE_INVALID_ARGUMENT as u64;
pub(crate) const RANGE: u64 = AMDF_STATUS_CODE_OUT_OF_RANGE as u64;
pub(crate) const UNSUPPORTED: u64 = AMDF_STATUS_CODE_UNSUPPORTED as u64;
pub(crate) const NOT_FOUND: u64 = AMDF_STATUS_CODE_NOT_FOUND as u64;
pub(crate) const EXHAUSTED: u64 = AMDF_STATUS_CODE_RESOURCE_EXHAUSTED as u64;
pub(crate) const BUSY: u64 = AMDF_STATUS_CODE_BUSY as u64;
pub(crate) const DEADLINE: u64 = AMDF_STATUS_CODE_DEADLINE_EXCEEDED as u64;
pub(crate) const LOST: u64 = AMDF_STATUS_CODE_DEVICE_LOST as u64;
pub(crate) const VERSION: u64 = AMDF_STATUS_CODE_VERSION_MISMATCH as u64;
pub(crate) const SMALL: u64 = AMDF_STATUS_CODE_BUFFER_TOO_SMALL as u64;
pub(crate) const PRECONDITION: u64 = AMDF_STATUS_CODE_FAILED_PRECONDITION as u64;
pub(crate) const INTERNAL: u64 = AMDF_STATUS_CODE_INTERNAL as u64;

pub(crate) fn boundary(body: impl FnOnce() -> Result<(), u64>) -> u64 {
    match catch_unwind(AssertUnwindSafe(body)) {
        Ok(Ok(())) => 0,
        Ok(Err(status)) => status,
        Err(_) => INTERNAL,
    }
}

pub(crate) fn output_pointer<T>(p: *mut T) -> Result<(), u64> {
    if p.is_null() || (p as usize) % align_of::<T>() != 0 {
        Err(INVALID)
    } else {
        Ok(())
    }
}

pub(crate) unsafe fn object<'a, T>(p: *const T) -> Result<&'a T, u64> {
    output_pointer(p.cast_mut())?;
    // SAFETY: The caller supplies a live object of this exact type.
    Ok(unsafe { &*p })
}

pub(crate) unsafe fn exclusive<'a, T>(p: *mut T) -> Result<&'a mut T, u64> {
    output_pointer(p)?;
    // SAFETY: Callers use this helper only for destruction after checking that
    // no child can hold a shared borrow of this object. The C contract also
    // excludes concurrent direct use of the public handle being destroyed.
    Ok(unsafe { &mut *p })
}

pub(crate) unsafe fn array<'a, T>(p: *const T, count: u32) -> Result<&'a [T], u64> {
    if count == 0 {
        return Ok(&[]);
    }
    output_array(p.cast_mut(), count)?;
    // SAFETY: The caller provides the complete contiguous array extent.
    Ok(unsafe { std::slice::from_raw_parts(p, count as usize) })
}

/// Output arrays may contain uninitialized bytes. Check only their raw extent;
/// constructing a Rust slice would incorrectly assert initialized elements.
pub(crate) fn output_array<T>(p: *mut T, count: u32) -> Result<(), u64> {
    if count == 0 {
        return Ok(());
    }
    output_pointer(p)?;
    if (count as usize)
        .checked_mul(size_of::<T>())
        .is_none_or(|n| n > isize::MAX as usize)
    {
        return Err(INVALID);
    }
    Ok(())
}

/// Universal prefix read before a caller-provided extensible record is trusted.
#[repr(C)]
#[derive(Clone, Copy)]
struct Prefix {
    /// AMDF structure type discriminator.
    kind: u32,
    /// Caller-reported byte extent of the record.
    size: u32,
}

/// Admits an extensible record before any access beyond its common header.
/// A shorter supported prefix never grants access to the remainder of T.
pub(crate) unsafe fn validate_prefix<T>(
    p: *const T,
    kind: u32,
    minimum: usize,
    allow_next: bool,
) -> Result<amdf_input_structure_t, u64> {
    output_pointer(p.cast_mut())?;
    // Only the universal eight-byte prefix is read until its extent is valid.
    // In particular, a short record can safely end at a guard page.
    let prefix = unsafe { p.cast::<Prefix>().read() };
    if prefix.kind != kind
        || (prefix.size as usize) < minimum.max(size_of::<amdf_input_structure_t>())
    {
        return Err(INVALID);
    }
    // SAFETY: Every typed record has this prefix, now covered by its size.
    let header = unsafe { p.cast::<amdf_input_structure_t>().read() };
    if !allow_next && !header.next.is_null() {
        return Err(UNSUPPORTED);
    }
    Ok(header)
}

unsafe fn validate<T>(p: *const T, kind: u32) -> Result<amdf_input_structure_t, u64> {
    unsafe { validate_prefix(p, kind, size_of::<T>(), false) }
}

pub(crate) unsafe fn input<T: Copy>(p: *const T, kind: u32) -> Result<T, u64> {
    unsafe { validate(p, kind)? };
    // SAFETY: Header admission precedes reading the complete typed record.
    Ok(unsafe { p.read() })
}

/// Validated output slot retaining the caller's original extensible header.
///
/// Publication preserves the extension pointer and any trailing bytes beyond
/// this ABI's structure size. A retained record can publish its payload without
/// copying the header or materializing a full temporary.
pub(crate) struct Output<T> {
    /// Validated caller-owned output record.
    pointer: *mut T,
    /// Original extensible header preserved across publication.
    header: amdf_input_structure_t,
}

pub(crate) unsafe fn output<T>(p: *mut T, kind: u32) -> Result<Output<T>, u64> {
    Ok(Output {
        pointer: p,
        header: unsafe { validate(p, kind)? },
    })
}

/// Admits the single extension chain explicitly supported by the caller.
pub(crate) unsafe fn output_with_next<T>(p: *mut T, kind: u32) -> Result<Output<T>, u64> {
    Ok(Output {
        pointer: p,
        header: unsafe { validate_prefix(p, kind, size_of::<T>(), true)? },
    })
}

/// Unknown extension tags need only their discriminator to be readable.
pub(crate) unsafe fn extension<T>(
    next: *mut std::ffi::c_void,
    kind: u32,
) -> Result<Option<Output<T>>, u64> {
    if next.is_null() {
        return Ok(None);
    }
    if unsafe { *object(next.cast::<u32>())? } != kind {
        return Err(UNSUPPORTED);
    }
    unsafe { output(next.cast(), kind) }.map(Some)
}

impl<T> Output<T> {
    pub(crate) fn next(&self) -> *mut std::ffi::c_void {
        self.header.next.cast_mut()
    }
}

impl<T> Output<T> {
    pub(crate) unsafe fn publish(self, mut value: T) {
        // Preserve the caller's larger extent and extension pointer. Unknown
        // trailing bytes are never overwritten by this provider version.
        unsafe {
            (&raw mut value)
                .cast::<amdf_input_structure_t>()
                .write(self.header);
            self.pointer.write(value);
        }
    }

    /// Publish a retained ABI record while keeping the caller's validated
    /// extensible header and any bytes beyond the known record untouched.
    pub(crate) unsafe fn publish_from(self, source: *const T)
    where
        T: Copy,
    {
        let header_size = size_of::<amdf_input_structure_t>();
        // SAFETY: The caller supplied a complete writable T slot, source is
        // initialized, and every ABI record begins with the common header.
        // copy permits overlapping source and destination ranges.
        unsafe {
            std::ptr::copy(
                source.cast::<u8>().add(header_size),
                self.pointer.cast::<u8>().add(header_size),
                size_of::<T>() - header_size,
            );
        }
    }
}

pub(crate) fn range(offset: u64, length: u64, extent: u64) -> Result<(), u64> {
    if offset > extent || length > extent - offset {
        Err(RANGE)
    } else {
        Ok(())
    }
}

pub(crate) fn next_id(counter: &AtomicU64) -> Result<u64, u64> {
    counter
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
        .map_err(|_| EXHAUSTED)
}

pub(crate) fn register(counter: &AtomicU64) -> Result<(), u64> {
    next_id(counter).map(|_| ())
}
pub(crate) fn unregister(counter: &AtomicU64) {
    counter.fetch_sub(1, Ordering::Release);
}

pub(crate) fn native(error: &rocddi::Error) -> u64 {
    if let Some(status) = error.native_status() {
        let domain = match status.domain {
            rocddi::NativeStatusDomain::Errno => AMDF_STATUS_DOMAIN_ERRNO,
            rocddi::NativeStatusDomain::Win32 => AMDF_STATUS_DOMAIN_WIN32,
            rocddi::NativeStatusDomain::NtStatus => AMDF_STATUS_DOMAIN_NTSTATUS,
            rocddi::NativeStatusDomain::Hresult => AMDF_STATUS_DOMAIN_HRESULT,
            rocddi::NativeStatusDomain::Firmware => AMDF_STATUS_DOMAIN_FIRMWARE,
        };
        return (u64::from(domain) << 32) | u64::from(status.code);
    }
    match error.kind() {
        rocddi::ErrorKind::InvalidArgument => INVALID,
        rocddi::ErrorKind::NotFound => NOT_FOUND,
        rocddi::ErrorKind::Unsupported => UNSUPPORTED,
        rocddi::ErrorKind::PermissionDenied => u64::from(AMDF_STATUS_CODE_PERMISSION_DENIED),
        rocddi::ErrorKind::ResourceExhausted => EXHAUSTED,
        rocddi::ErrorKind::Busy => BUSY,
        rocddi::ErrorKind::DeviceLost => LOST,
        _ => INTERNAL,
    }
}

#[cfg(test)]
mod native_status_tests {
    use super::*;
    use rocddi::{Error, ErrorKind, NativeStatus, NativeStatusDomain};

    #[test]
    fn amdf_preserves_native_namespaces_and_high_bits() {
        for (domain, abi_domain) in [
            (NativeStatusDomain::Errno, AMDF_STATUS_DOMAIN_ERRNO),
            (NativeStatusDomain::Win32, AMDF_STATUS_DOMAIN_WIN32),
            (NativeStatusDomain::NtStatus, AMDF_STATUS_DOMAIN_NTSTATUS),
            (NativeStatusDomain::Hresult, AMDF_STATUS_DOMAIN_HRESULT),
            (NativeStatusDomain::Firmware, AMDF_STATUS_DOMAIN_FIRMWARE),
        ] {
            for code in [5, 0x8007_0005, 0xc000_0022, u32::MAX] {
                let error = Error::DriverOperation {
                    kind: ErrorKind::PermissionDenied,
                    operation: "native status test",
                    status: NativeStatus { domain, code },
                };
                assert_eq!(
                    native(&error),
                    (u64::from(abi_domain) << 32) | u64::from(code)
                );
            }
        }
        assert_eq!(
            native(&Error::Operation {
                kind: ErrorKind::Unsupported,
                detail: "missing service"
            }),
            UNSUPPORTED
        );
    }
}
