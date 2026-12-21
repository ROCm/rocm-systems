// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

//! Linux host memory and address-reservation ownership.
//!
//! Host allocation is independent of GPU activation and works for both driver
//! context lifetime policies. `Reservation` owns the underlying virtual range;
//! explicit release keeps that owner when unmapping fails so cleanup can retry.

#![allow(unsafe_code)]

mod host_reservation;
mod reservation;

pub(crate) use host_reservation::HostReservation;
pub(crate) use reservation::Reservation;

use super::invalid_data;
use crate::error::error;
use crate::memory::storage::{Allocator, OwnerVec, Shared, TryPush};
use crate::os::ProcessIdentity;
use crate::os::native_error;
use crate::{Error, ErrorKind};
use std::ffi::{c_int, c_void};
use std::fs::File;
use std::io;
use std::os::fd::FromRawFd;
use std::ptr;
use std::sync::atomic::AtomicU32;

unsafe extern "C" {
    fn getpagesize() -> c_int;
    fn madvise(address: *mut c_void, length: usize, advice: c_int) -> c_int;
}

/// Gives a retained anonymous reservation ordinary demand-paged host backing.
///
/// # Safety
/// The caller owns this whole anonymous range and excludes other mappings or
/// concurrent protection changes while this operation runs.
pub(crate) unsafe fn commit_svm_range(address: usize, size: usize) -> io::Result<()> {
    // SAFETY: The caller retains the anonymous VMA and grants host access to it.
    if unsafe {
        libc::mprotect(
            address as *mut c_void,
            size,
            libc::PROT_READ | libc::PROT_WRITE,
        )
    } != 0
    {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// Discards pages in an anonymous mapping retained by a higher-level owner.
///
/// # Safety
/// The range must remain mapped, anonymous and page aligned. The caller must
/// exclude host and device accesses whose contents need to survive discard.
pub(crate) unsafe fn discard_svm_range(
    address: usize,
    size: usize,
    immediate: bool,
) -> io::Result<()> {
    let advice = if immediate {
        libc::MADV_DONTNEED
    } else {
        libc::MADV_FREE
    };
    // SAFETY: The caller owns the complete mapping and permits discarding it.
    if unsafe { madvise(address as *mut c_void, size, advice) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// Returns the Linux page size after checking it is a nonzero power of two.
pub(crate) fn page_size() -> io::Result<usize> {
    // SAFETY: getpagesize has no pointer arguments or mutable process state.
    let size = unsafe { getpagesize() };
    let size = usize::try_from(size).map_err(invalid_data)?;
    if !size.is_power_of_two() {
        return Err(invalid_data(
            "Linux page size is not a nonzero power of two",
        ));
    }
    Ok(size)
}

/// An unpublished page that can hold a process identity marker across `fork`.
/// The page is unmapped on drop unless publication transfers it to process
/// lifetime ownership.
pub(super) struct ForkMarkerPage {
    /// Start of the private anonymous mapping.
    address: usize,
    /// Byte extent to unmap if publication does not occur.
    length: usize,
}

impl ForkMarkerPage {
    /// Allocates a private page that Linux will zero in a fork child.
    pub(super) fn new() -> io::Result<Self> {
        let length = page_size()?;
        if length < size_of::<AtomicU32>() {
            return Err(invalid_data("page is too small for a process marker"));
        }
        // SAFETY: This acquires a new private anonymous mapping. No Rust
        // reference is created until the page is published by its owner.
        let mapped = unsafe {
            libc::mmap(
                ptr::null_mut(),
                length,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if mapped == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        let page = Self {
            address: mapped as usize,
            length,
        };
        if page.address <= 1 {
            return Err(invalid_data(
                "process marker mapping overlaps a state sentinel",
            ));
        }
        // SAFETY: This owner retains the complete live mapping. The advice
        // changes fork inheritance without releasing or aliasing its storage.
        if unsafe { madvise(mapped, length, libc::MADV_WIPEONFORK) } != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(page)
    }

    /// Returns the unpublished page address for atomic publication.
    pub(super) fn address(&self) -> usize {
        self.address
    }

    /// Transfers the page to process lifetime ownership after publication.
    pub(super) fn retain_until_exit(self) -> usize {
        let address = self.address;
        std::mem::forget(self);
        address
    }
}

impl Drop for ForkMarkerPage {
    fn drop(&mut self) {
        // SAFETY: Only an unpublished page reaches this destructor. It still
        // owns the complete mapping acquired by mmap.
        let _ = unsafe { libc::munmap(self.address as *mut c_void, self.length) };
    }
}

/// Page-aligned CPU storage with retryable mapping destruction.
pub(crate) struct HostAllocation {
    /// `Some` until the mapping is released successfully. A failed release
    /// leaves the same owner here for a later explicit retry.
    mapping: Option<Reservation>,
    /// Creating process retained even after the mapping is released.
    process: ProcessIdentity,
    /// File backing only for allocations requested as remappable sources.
    source: Option<File>,
}

fn valid_host_layout(size: usize, alignment: usize, page: usize) -> bool {
    crate::memory::constraints::AllocationLimits {
        alignment: page as u64,
        granularity: page as u64,
        maximum_size: isize::MAX as u64,
    }
    .supports(crate::memory::constraints::AllocationDesc {
        size: size as u64,
        alignment: alignment as u64,
    })
}

fn numa_node_mask(node: u32, allocator: Allocator) -> Result<OwnerVec<libc::c_ulong>, Error> {
    if u64::from(node) >= host_memory_capabilities()?.numa_node_limit {
        return Err(error(
            ErrorKind::InvalidArgument,
            "NUMA mask exceeds one page",
        ));
    }
    let word = (node / libc::c_ulong::BITS) as usize;
    let mut mask = OwnerVec::try_with_allocator(allocator, word + 1)?;
    for _ in 0..word {
        mask.try_push(0)?;
    }
    mask.try_push(1 << (node % libc::c_ulong::BITS))?;
    Ok(mask)
}

impl HostAllocation {
    /// Validates size and alignment, reserves shared ownership metadata, then
    /// acquires page-aligned host memory. The retained `process` guards later
    /// unmapping.
    pub(crate) fn create(size: u64, alignment: u64, process: u32) -> Result<Shared<Self>, Error> {
        let size = usize::try_from(size).map_err(|_| {
            error(
                ErrorKind::InvalidArgument,
                "host allocation size exceeds address width",
            )
        })?;
        let alignment = usize::try_from(alignment).map_err(|_| {
            error(
                ErrorKind::InvalidArgument,
                "host allocation alignment exceeds address width",
            )
        })?;
        let page = page_size().map_err(|e| native_error("host page size", e))?;
        if !valid_host_layout(size, alignment, page) {
            return Err(error(
                ErrorKind::InvalidArgument,
                "invalid host allocation extent or alignment",
            ));
        }
        let owner = Shared::try_new_uninit()?;
        let mapping =
            Reservation::new_host_in_process(size, alignment, (0, isize::MAX as u64), process)
                .map_err(|e| native_error("host allocation mmap", e))?;
        let process = mapping.process_identity();
        Ok(owner.write(Self {
            mapping: Some(mapping),
            process,
            source: None,
        }))
    }

    pub(crate) fn create_remappable(
        size: u64,
        alignment: u64,
        process: u32,
    ) -> Result<Shared<Self>, Error> {
        let size = usize::try_from(size).map_err(|_| {
            error(
                ErrorKind::InvalidArgument,
                "host source exceeds address width",
            )
        })?;
        let alignment = usize::try_from(alignment).map_err(|_| {
            error(
                ErrorKind::InvalidArgument,
                "host source alignment exceeds address width",
            )
        })?;
        let page = page_size().map_err(|source| native_error("host page size", source))?;
        if !valid_host_layout(size, alignment, page) {
            return Err(error(
                ErrorKind::InvalidArgument,
                "invalid host source geometry",
            ));
        }
        let file_size = i64::try_from(size).map_err(|_| {
            error(
                ErrorKind::InvalidArgument,
                "host source exceeds file offset width",
            )
        })?;
        let owner = Shared::try_new_uninit()?;
        // SAFETY: memfd_create returns a newly owned descriptor or -1.
        let descriptor = unsafe { libc::memfd_create(c"rocddi-host".as_ptr(), libc::MFD_CLOEXEC) };
        if descriptor < 0 {
            return Err(native_error(
                "host source memfd_create",
                io::Error::last_os_error(),
            ));
        }
        // SAFETY: The successful syscall transferred this descriptor to us.
        let file = unsafe { File::from_raw_fd(descriptor) };
        // SAFETY: ftruncate only changes the owned file's length.
        if unsafe { libc::ftruncate(descriptor, file_size) } != 0 {
            return Err(native_error(
                "host source ftruncate",
                io::Error::last_os_error(),
            ));
        }
        let mut mapping =
            Reservation::new_host_in_process(size, alignment, (0, isize::MAX as u64), process)
                .map_err(|source| native_error("host source reservation", source))?;
        mapping
            .map_file_read_write(&file, 0)
            .map_err(|source| native_error("host source mmap", source))?;
        let process = mapping.process_identity();
        Ok(owner.write(Self {
            mapping: Some(mapping),
            process,
            source: Some(file),
        }))
    }

    pub(crate) fn is_remappable(&self) -> bool {
        self.source.is_some()
    }

    /// Set a policy on fresh pages before the caller or an alias can touch them.
    pub(crate) fn place_on_node(&self, node: u32, allocator: Allocator) -> Result<(), Error> {
        let mapping = self.mapping.as_ref().ok_or_else(|| {
            error(
                ErrorKind::InvalidArgument,
                "host allocation is no longer live",
            )
        })?;
        let mask = numa_node_mask(node, allocator)?;
        let address = mapping.address() as *mut c_void;
        let length = mapping.usable_size();
        // Linux subtracts one from maxnode when reading the mask.
        let maxnode = libc::c_ulong::from(node) + 2;
        // SAFETY: This owner retains the entire fresh mapping. The mask
        // covers maxnode - 1 bits and stays live throughout the syscall.
        if unsafe {
            libc::syscall(
                libc::SYS_mbind,
                address,
                length,
                libc::MPOL_BIND | libc::MPOL_F_STATIC_NODES,
                mask.as_ptr(),
                maxnode,
                0_u32,
            )
        } != 0
        {
            return Err(native_error("host NUMA mbind", io::Error::last_os_error()));
        }
        // SAFETY: The private or memfd mapping remains writable. Populate
        // every page here so failures are returned before the first CPU store.
        if unsafe { madvise(address, length, libc::MADV_POPULATE_WRITE) } != 0 {
            return Err(native_error(
                "host NUMA populate",
                io::Error::last_os_error(),
            ));
        }
        Ok(())
    }

    pub(crate) fn source(&self) -> Option<&File> {
        self.source.as_ref()
    }

    /// Rejects an inherited source before its file can be shared with a new
    /// child-process reservation.
    pub(crate) fn check_process(&self) -> io::Result<()> {
        self.process.check()
    }

    /// Returns the numeric address and size of the live mapped extent.
    /// After successful release, both values are zero.
    pub(crate) fn extent(&self) -> (usize, u64) {
        (
            self.mapping.as_ref().map_or(0, Reservation::address),
            self.mapping.as_ref().map_or(0, |m| m.usable_size() as u64),
        )
    }

    /// Releases the mapping once. Native failure leaves ownership available
    /// for retry; repeated successful calls do nothing.
    pub(crate) fn free(&mut self) -> Result<(), Error> {
        self.check_process()
            .map_err(|source| native_error("host allocation process identity", source))?;
        if let Some(mapping) = self.mapping.as_mut() {
            mapping
                .release()
                .map_err(|e| native_error("host allocation munmap", e))?;
            self.mapping = None;
        }
        Ok(())
    }
}

/// Returns the validated host page size without opening a device driver.
pub(crate) fn host_page_size() -> Result<u64, Error> {
    page_size()
        .map(|size| size as u64)
        .map_err(|source| native_error("host page size", source))
}

impl Drop for HostAllocation {
    fn drop(&mut self) {
        if self.check_process().is_err() {
            // This copy does not own the parent's VMA. It has no native
            // rollback to report or reservation to release in the child.
            std::mem::forget(self.mapping.take());
            return;
        }
        if let Err(error) = self.free() {
            let (_, size) = self.extent();
            crate::memory::device::record_rollback(error, size);
            // The mapping may still be live. Keep its owner from running a
            // second, unchecked unmap during this destructor.
            if let Some(mapping) = self.mapping.take() {
                std::mem::forget(mapping);
            }
        }
    }
}

pub(crate) fn host_memory_capabilities()
-> Result<crate::memory::host::HostMemoryCapabilities, Error> {
    use crate::memory::constraints::AllocationLimits;
    use crate::memory::host::{HostMemoryCapabilities, HostReservationCapabilities};
    let page = host_page_size()?;
    Ok(HostMemoryCapabilities {
        allocation: AllocationLimits {
            alignment: page,
            granularity: page,
            maximum_size: isize::MAX as u64,
        },
        // Linux accepts at most one page of bits in an mbind mask.
        numa_node_limit: page * u64::from(u8::BITS),
        remappable_backing: true,
        reservation: Some(HostReservationCapabilities {
            reservation_granularity: page,
            mapping_granularity: page,
            maximum_size: (isize::MAX as u64) & !(page - 1),
            maximum_alignment: 1_u64 << (usize::BITS - 2),
            minimum_address: page,
            maximum_address: usize::MAX as u64,
        }),
    })
}

#[cfg(test)]
#[allow(unsafe_code, clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::host::cache::{CacheMaintenance, CachePolicy};
    use crate::memory::host::{HostAllocation as PublicHostAllocation, host_page_size};
    use crate::os::linux::errno;
    use crate::session::{DriverContextLifetime, Session};

    #[test]
    fn numa_mask_selects_one_absolute_node_and_fits_in_one_page() {
        let limit = u32::try_from(host_memory_capabilities().unwrap().numa_node_limit).unwrap();
        let allocator = Allocator::system();
        let bits = libc::c_ulong::BITS;
        for node in [0, bits - 1, bits, limit - 1] {
            let mask = numa_node_mask(node, allocator).unwrap();
            assert_eq!(mask.len(), (node / bits + 1) as usize);
            assert_eq!(mask.iter().map(|word| word.count_ones()).sum::<u32>(), 1);
            assert_eq!(mask[(node / bits) as usize], 1 << (node % bits));
        }
        for node in [limit, u32::MAX] {
            assert!(numa_node_mask(node, allocator).is_err());
        }
    }

    #[test]
    fn svm_commit_preserves_contents_and_discard_only_replaces_selected_pages() {
        let page = page_size().unwrap();
        let mut reservation =
            HostReservation::create(page * 3, page, page, std::process::id()).unwrap();
        let (address, length) = reservation.extent();
        // SAFETY: This test exclusively owns the anonymous three-page mapping
        // and uses only raw pointers while changing its backing.
        unsafe {
            commit_svm_range(address, length).unwrap();
            std::ptr::write_bytes(address as *mut u8, 0x5a, length);
            commit_svm_range(address + page, page).unwrap();
            assert_eq!((address as *const u8).add(page).read_volatile(), 0x5a);

            discard_svm_range(address + page, page, true).unwrap();
            let bytes = std::slice::from_raw_parts(address as *const u8, length);
            assert!(bytes[..page].iter().all(|&byte| byte == 0x5a));
            assert!(bytes[page..page * 2].iter().all(|&byte| byte == 0));
            assert!(bytes[page * 2..].iter().all(|&byte| byte == 0x5a));

            // Lazy discard does not promise whether earlier contents survive;
            // a later write must cancel lazy reclamation for the written page.
            discard_svm_range(address + page, page, false).unwrap();
            (address as *mut u8).add(page).write_volatile(0xa5);
            assert_eq!((address as *const u8).add(page).read_volatile(), 0xa5);
        }
        reservation.free().unwrap();
    }

    #[test]
    fn cpu_storage_remains_available_after_session_shutdown() {
        let mut session = Session::new(DriverContextLifetime::Session).unwrap();
        session.destroy().unwrap();
        let page = host_page_size().unwrap();
        let size = page * 2;
        let alignment = page * 16;
        let mut allocation = PublicHostAllocation::allocate(size, alignment).unwrap();
        assert_eq!(allocation.info().host_address as u64 % alignment, 0);
        assert_eq!(allocation.info().size, size);
        if let Ok(recipe) = CacheMaintenance::qualify(CachePolicy::WriteBack) {
            // SAFETY: The newly allocated extent remains mapped.
            unsafe {
                recipe.apply(allocation.info().host_address, size).unwrap();
            }
        }
        allocation.free().unwrap();
        allocation.free().unwrap();
    }
    #[test]
    fn failed_host_free_preserves_the_mapping_and_retries_only_remaining_work() {
        let page = host_page_size().unwrap();
        let mut allocation = HostAllocation::create(page, page, std::process::id()).unwrap();
        let extent = allocation.extent();
        Shared::get_mut(&mut allocation)
            .unwrap()
            .mapping
            .as_mut()
            .unwrap()
            .fail_release_once(errno::EIO);
        assert_eq!(
            Shared::get_mut(&mut allocation)
                .unwrap()
                .free()
                .unwrap_err()
                .native_status()
                .and_then(crate::NativeStatus::errno_code),
            Some(errno::EIO)
        );
        assert_eq!(allocation.extent(), extent);
        Shared::get_mut(&mut allocation).unwrap().free().unwrap();
        assert!(allocation.mapping.is_none());
    }

    #[test]
    fn invalid_host_extent_fails_before_metadata_allocation() {
        let page = host_page_size().unwrap();
        let count = crate::test_support::allocation_counter::allocations(|| {
            assert_eq!(
                HostAllocation::create(0, page, std::process::id())
                    .err()
                    .unwrap()
                    .kind(),
                ErrorKind::InvalidArgument
            );
        });
        assert_eq!(count, 0);
    }
}
