// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#![cfg_attr(
    windows,
    allow(
        clippy::forget_non_drop,
        reason = "resource Drop glue is absent until a native provider is installed"
    )
)]

//! Virtual-address reservations, detached memory, mappings, and interval ownership.
//!
//! Session retirement rejects new reservations, mappings, and permission
//! changes while preserving unmap and release, including failed-cleanup retries.

use super::{
    DeviceAccess, MemoryKind, VirtualAddressInfo, VirtualMapRequest, VirtualMemoryInfo,
    VirtualMemoryOptions,
};
use crate::device::Device;
use crate::driver::{self, AddressSpaceInfo, CachedInfo, VirtualMemoryOperations};
use crate::memory::constraints::{CheckedRange, RangeTail};
use crate::memory::storage::TryPush;
use crate::memory::storage::{Owned, Shared};
use crate::os::ProcessIdentity;
use crate::{Error, ErrorKind};
use std::sync::Mutex;

/// One occupied host range within a virtual-address reservation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct HostInterval {
    /// First byte in the reserved process address space.
    address: u64,
    /// Number of occupied bytes.
    size: u64,
}

impl HostInterval {
    fn overlaps(self, address: u64, size: u64) -> bool {
        // Both ends were checked by validate_virtual_mapping before insertion.
        address < self.address + self.size && self.address < address + size
    }
}

/// Serializes host page-table replacement in one VA reservation. A failed
/// unmap keeps its interval occupied until retry succeeds.
pub(crate) struct HostIntervals {
    /// Host ranges kept occupied until native unmap succeeds.
    ranges: Mutex<Vec<HostInterval>>,
}

impl HostIntervals {
    pub(crate) fn new() -> Self {
        Self {
            ranges: Mutex::new(Vec::new()),
        }
    }

    fn lock(&self) -> Result<std::sync::MutexGuard<'_, Vec<HostInterval>>, Error> {
        self.ranges.lock().map_err(|_| Error::Operation {
            kind: ErrorKind::Internal,
            detail: "virtual-address host-mapping lock is poisoned",
        })
    }

    fn overlaps(ranges: &[HostInterval], address: u64, size: u64) -> bool {
        ranges.iter().any(|range| range.overlaps(address, size))
    }

    fn release(ranges: &mut Vec<HostInterval>, address: u64, size: u64) {
        if let Some(index) = ranges
            .iter()
            .position(|range| range.address == address && range.size == size)
        {
            let last = ranges.len() - 1;
            ranges.as_mut_slice().swap(index, last);
            let _ = ranges.pop();
        }
    }
}

/// An occupied range together with the address space in which it is mapped.
struct DeviceInterval<S: AddressSpaceInfo> {
    /// Activated device state used to identify the native address space.
    device: S,
    /// Bytes occupied within that address space.
    range: HostInterval,
}

/// Serializes mappings within each native device address space. Different
/// device VMs may map the same process reservation at the same address.
pub(crate) struct DeviceIntervals<S: AddressSpaceInfo> {
    /// Device ranges grouped by their native address-space identity.
    ranges: Mutex<Vec<DeviceInterval<S>>>,
}

impl<S: AddressSpaceInfo> DeviceIntervals<S> {
    pub(crate) fn new() -> Self {
        Self {
            ranges: Mutex::new(Vec::new()),
        }
    }

    fn lock(&self) -> Result<std::sync::MutexGuard<'_, Vec<DeviceInterval<S>>>, Error> {
        self.ranges.lock().map_err(|_| Error::Operation {
            kind: ErrorKind::Internal,
            detail: "virtual-address device-mapping lock is poisoned",
        })
    }

    fn overlaps(ranges: &[DeviceInterval<S>], device: &S, address: u64, size: u64) -> bool {
        ranges.iter().any(|range| {
            S::shares_address_domain(&range.device, device) && range.range.overlaps(address, size)
        })
    }

    fn release(ranges: &mut Vec<DeviceInterval<S>>, device: &S, address: u64, size: u64) {
        if let Some(index) = ranges.iter().position(|range| {
            S::shares_address_domain(&range.device, device)
                && range.range.address == address
                && range.range.size == size
        }) {
            let last = ranges.len() - 1;
            ranges.as_mut_slice().swap(index, last);
            let _ = ranges.pop();
        }
    }
}

/// Shared reservation ownership for any driver with virtual-memory support.
pub(crate) struct DriverVirtualAddress<D: VirtualMemoryOperations>
where
    D::DeviceState: AddressSpaceInfo,
{
    /// Reservation owner dropped before the shared driver instance.
    pub(crate) inner: Shared<Owned<D::VirtualAddress>>,
    /// Prevents overlapping host mappings within this reservation.
    host_intervals: Shared<HostIntervals>,
    /// Prevents overlapping mappings within each device address space.
    device_intervals: Shared<DeviceIntervals<D::DeviceState>>,
    /// Keeps the creating driver alive through reservation cleanup.
    driver: Shared<D>,
    /// Cached address, extent, and mapping granularity.
    info: VirtualAddressInfo,
    /// Rejects inherited mappings before their interval mutexes are entered.
    process: ProcessIdentity,
}

impl<D: VirtualMemoryOperations> DriverVirtualAddress<D>
where
    D::DeviceState: AddressSpaceInfo,
{
    /// Constructs one reservation and its mapping bookkeeping after the
    /// caller has checked the devices' common address aperture.
    pub(crate) fn reserve(
        driver: &Shared<D>,
        bounds: (u64, u64),
        size: u64,
        alignment: u64,
        address: u64,
    ) -> Result<Self, Error> {
        let _operation = driver.admission().enter()?;
        // Allocate metadata before reserving native address space so a
        // metadata failure cannot strand a successful driver reservation.
        let process = ProcessIdentity::capture().map_err(|source| {
            crate::os::native_error("virtual reservation process identity", source)
        })?;
        let owner = Shared::try_new_uninit()?;
        let host_intervals = Shared::new(HostIntervals::new())?;
        let device_intervals = Shared::new(DeviceIntervals::new())?;
        let inner = driver.reserve_virtual_address(bounds, size, alignment, address)?;
        Ok(Self::new(
            driver.clone(),
            owner.write(inner),
            host_intervals,
            device_intervals,
            process,
        ))
    }

    pub(crate) fn new(
        driver: Shared<D>,
        inner: Shared<Owned<D::VirtualAddress>>,
        host_intervals: Shared<HostIntervals>,
        device_intervals: Shared<DeviceIntervals<D::DeviceState>>,
        process: ProcessIdentity,
    ) -> Self {
        let info = inner.cached_info();
        Self {
            inner,
            host_intervals,
            device_intervals,
            driver,
            info,
            process,
        }
    }

    fn ensure_process(&self) -> Result<(), Error> {
        self.process.check().map_err(|_| Error::Operation {
            kind: ErrorKind::InvalidArgument,
            detail: "virtual reservation belongs to another process",
        })
    }

    #[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
    pub(crate) fn with_locked_host_intervals_for_test<R>(&self, test: impl FnOnce() -> R) -> R {
        let _held = self
            .host_intervals
            .ranges
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        test()
    }

    pub(crate) fn info(&self) -> VirtualAddressInfo {
        self.info
    }

    pub(crate) fn free(&mut self) -> Result<(), Error> {
        self.ensure_process()?;
        let inner = Shared::get_mut(&mut self.inner).ok_or(Error::Operation {
            kind: ErrorKind::Busy,
            detail: "virtual-address reservation has live mappings",
        })?;
        D::free_virtual_address(inner)
    }
}

impl<D: VirtualMemoryOperations> Drop for DriverVirtualAddress<D>
where
    D::DeviceState: AddressSpaceInfo,
{
    fn drop(&mut self) {
        if self.process.check().is_err() {
            // Keep every inherited owner alive in the child. Dropping the
            // last strong reference could invoke native or allocator cleanup.
            std::mem::forget(self.inner.clone());
            std::mem::forget(self.host_intervals.clone());
            std::mem::forget(self.device_intervals.clone());
            std::mem::forget(self.driver.clone());
            std::mem::forget(self.process.clone());
        }
    }
}

/// Owns a process virtual-address reservation used by detached memory mappings.
pub struct VirtualAddress {
    /// Concrete driver reservation and interval bookkeeping.
    pub(crate) inner: driver::VirtualAddressState,
}

impl VirtualAddress {
    /// Reserves one process virtual-address range common to the supplied
    /// activated devices. All devices must use the same driver instance. A
    /// nonzero requested address is a hint and may fall back to another address
    /// in the common aperture. The selected driver's virtual-memory capability
    /// owns the reservation.
    ///
    /// # Errors
    /// Rejects an empty or mixed-driver device set, incompatible apertures,
    /// invalid page-aligned extents, unsupported virtual memory, or address-space
    /// exhaustion. Driver process and lifecycle errors are propagated.
    pub fn reserve(
        devices: &[&Device],
        size: u64,
        alignment: u64,
        address: u64,
    ) -> Result<Self, Error> {
        let first = devices.first().ok_or(Error::Operation {
            kind: ErrorKind::InvalidArgument,
            detail: "virtual-address reservation requires an activated device",
        })?;
        let selected_driver = &first.driver_state;
        let mut bounds = selected_driver.address_range();
        for device in &devices[1..] {
            if !device.driver_state.shares_driver_instance(selected_driver) {
                return Err(Error::Operation {
                    kind: ErrorKind::InvalidArgument,
                    detail: "virtual-address devices must share one driver instance",
                });
            }
            let range = device.driver_state.address_range();
            bounds = (bounds.0.max(range.0), bounds.1.min(range.1));
        }
        if bounds.0 > bounds.1 {
            return Err(Error::Operation {
                kind: ErrorKind::Unsupported,
                detail: "activated devices have no common virtual-address aperture",
            });
        }
        Ok(Self {
            inner: selected_driver.reserve_virtual_address(bounds, size, alignment, address)?,
        })
    }

    /// Returns the immutable base and extent of this reservation.
    #[must_use]
    pub fn info(&self) -> VirtualAddressInfo {
        self.inner.info()
    }

    /// Releases an unused address range. All device and host mapping owners
    /// that refer to this range must have been freed first.
    ///
    /// # Errors
    /// Reports a native release failure while retaining the owner for retry.
    pub fn free(&mut self) -> Result<(), Error> {
        self.inner.free()
    }
}

/// Shared detached-backing ownership for any virtual-memory driver.
pub(crate) struct DriverVirtualMemory<D: VirtualMemoryOperations> {
    /// Physical backing shared by mappings until native cleanup completes.
    pub(crate) inner: Shared<Owned<D::VirtualMemory>>,
    /// Keeps the creating driver alive until backing cleanup completes.
    driver: Shared<D>,
    /// Creating process checked before native work and inherited cleanup.
    process: ProcessIdentity,
    /// Cached physical extent and backing identity.
    info: VirtualMemoryInfo,
}

impl<D: VirtualMemoryOperations> DriverVirtualMemory<D>
where
    D::DeviceState: AddressSpaceInfo,
{
    pub(crate) fn admit(&self) -> Result<crate::session::SessionOperation, Error> {
        self.driver.admission().enter()
    }

    pub(crate) fn new(
        driver: Shared<D>,
        inner: Shared<Owned<D::VirtualMemory>>,
        process: ProcessIdentity,
    ) -> Self {
        let info = inner.cached_info();
        Self {
            inner,
            driver,
            process,
            info,
        }
    }

    fn ensure_process(&self) -> Result<(), Error> {
        self.process.check().map_err(|_| Error::Operation {
            kind: ErrorKind::InvalidArgument,
            detail: "virtual-memory backing belongs to another process",
        })
    }

    pub(crate) fn info(&self) -> VirtualMemoryInfo {
        self.info
    }

    pub(crate) fn driver_state(&self) -> Result<&D::VirtualMemory, Error> {
        self.ensure_process()?;
        Ok(&self.inner)
    }

    pub(crate) fn map_host(
        &self,
        reservation: &DriverVirtualAddress<D>,
        address: u64,
        offset: u64,
        size: u64,
        permissions: DeviceAccess,
    ) -> Result<DriverVirtualHostMapping<D>, Error> {
        let _operation = self.admit()?;
        self.ensure_process()?;
        reservation.ensure_process()?;
        if !Shared::ptr_eq(&self.driver, &reservation.driver) {
            return Err(Error::Operation {
                kind: ErrorKind::InvalidArgument,
                detail: "virtual-memory owners must belong to one session",
            });
        }
        validate_virtual_mapping(self.info, reservation.info, address, offset, size)?;
        let mut ranges = reservation.host_intervals.lock()?;
        if HostIntervals::overlaps(ranges.as_slice(), address, size) {
            return Err(Error::Operation {
                kind: ErrorKind::Busy,
                detail: "virtual-address range already has a host mapping",
            });
        }
        // Reserve metadata before the driver can replace host page tables.
        ranges.try_push(HostInterval { address, size })?;
        let inner = match D::map_virtual_host(
            &self.inner,
            &reservation.inner,
            address,
            offset,
            size,
            permissions,
        ) {
            Ok(inner) => inner,
            Err(error) => {
                HostIntervals::release(&mut ranges, address, size);
                return Err(error);
            }
        };
        drop(ranges);
        Ok(DriverVirtualHostMapping {
            inner: Some(inner),
            driver: Some(self.driver.clone()),
            reservation: Some(reservation.inner.clone()),
            backing: Some(self.inner.clone()),
            host_intervals: Some(reservation.host_intervals.clone()),
            process: reservation.process.clone(),
            address,
            size,
        })
    }

    pub(crate) fn map_device(
        &self,
        device_driver: &Shared<D>,
        state: &D::DeviceState,
        reservation: &DriverVirtualAddress<D>,
        request: VirtualMapRequest,
    ) -> Result<DriverVirtualDeviceMapping<D>, Error> {
        let _operation = self.admit()?;
        self.ensure_process()?;
        reservation.ensure_process()?;
        let VirtualMapRequest {
            address,
            offset,
            size,
            permissions,
        } = request;
        if !Shared::ptr_eq(device_driver, &self.driver)
            || !Shared::ptr_eq(device_driver, &reservation.driver)
        {
            return Err(Error::Operation {
                kind: ErrorKind::InvalidArgument,
                detail: "virtual-memory owners must belong to one session",
            });
        }
        validate_virtual_mapping(self.info, reservation.info, address, offset, size)?;
        let mut ranges = reservation.device_intervals.lock()?;
        if DeviceIntervals::overlaps(ranges.as_slice(), state, address, size) {
            return Err(Error::Operation {
                kind: ErrorKind::Busy,
                detail: "virtual-address range already has a device mapping",
            });
        }
        ranges.try_push(DeviceInterval {
            device: state.clone(),
            range: HostInterval { address, size },
        })?;
        let inner = match D::map_virtual_device(
            &self.inner,
            &reservation.inner,
            state,
            address,
            offset,
            size,
            permissions,
        ) {
            Ok(inner) => inner,
            Err(error) => {
                // The driver must make an ambiguous result unavailable before
                // this tentative occupancy record can be released.
                DeviceIntervals::release(&mut ranges, state, address, size);
                return Err(error);
            }
        };
        drop(ranges);
        Ok(DriverVirtualDeviceMapping {
            inner: Some(inner),
            driver: Some(self.driver.clone()),
            reservation: Some(reservation.inner.clone()),
            backing: Some(self.inner.clone()),
            device_intervals: Some(reservation.device_intervals.clone()),
            process: reservation.process.clone(),
            device_state: Some(state.clone()),
            address,
            size,
        })
    }

    pub(crate) fn free(&mut self) -> Result<(), Error> {
        self.ensure_process()?;
        let inner = Shared::get_mut(&mut self.inner).ok_or(Error::Operation {
            kind: ErrorKind::Busy,
            detail: "virtual-memory backing has live mappings",
        })?;
        D::free_virtual_memory(inner)
    }
}

impl<D: VirtualMemoryOperations> Drop for DriverVirtualMemory<D> {
    fn drop(&mut self) {
        if self.process.check().is_err() {
            // The backing may still refer to parent-owned GPU state, and its
            // final release may call a retained frontend allocator.
            std::mem::forget(self.inner.clone());
            std::mem::forget(self.driver.clone());
            std::mem::forget(self.process.clone());
        }
    }
}

/// Owns detached physical backing used by virtual-memory mappings.
pub struct VirtualMemory {
    /// Concrete driver owner of the detached physical backing.
    pub(crate) inner: driver::VirtualMemoryState,
}

impl VirtualMemory {
    pub(crate) fn new(inner: driver::VirtualMemoryState) -> Self {
        Self { inner }
    }

    /// Returns immutable backing facts.
    #[must_use]
    pub fn info(&self) -> VirtualMemoryInfo {
        self.inner.info()
    }

    /// Maps a subrange of this backing into the process host page tables at a
    /// range owned by `reservation` with exactly the requested permissions.
    ///
    /// # Errors
    /// Rejects cross-session or out-of-range mappings and reports a native
    /// host-mapping failure.
    pub fn map_host(
        &self,
        reservation: &VirtualAddress,
        address: u64,
        offset: u64,
        size: u64,
        permissions: DeviceAccess,
    ) -> Result<VirtualHostMapping, Error> {
        Ok(VirtualHostMapping {
            inner: self
                .inner
                .map_host(&reservation.inner, address, offset, size, permissions)?,
        })
    }

    /// Releases detached physical backing after every mapping has been freed.
    ///
    /// # Errors
    /// Reports native cleanup failure while retaining unfinished ownership.
    pub fn free(&mut self) -> Result<(), Error> {
        self.inner.free()
    }
}

/// Shared device-mapping ownership, including retryable native cleanup.
pub(crate) struct DriverVirtualDeviceMapping<D: VirtualMemoryOperations>
where
    D::DeviceState: AddressSpaceInfo,
{
    /// Native mapping owner whose cleanup can be retried.
    inner: Option<Owned<D::VirtualDeviceMapping>>,
    /// Creating driver retained until native unmap succeeds.
    driver: Option<Shared<D>>,
    /// Reservation retained while the device mapping exists.
    reservation: Option<Shared<Owned<D::VirtualAddress>>>,
    /// Physical backing retained while the device mapping exists.
    backing: Option<Shared<Owned<D::VirtualMemory>>>,
    /// Interval occupancy released only after successful unmap.
    device_intervals: Option<Shared<DeviceIntervals<D::DeviceState>>>,
    /// Creating process checked before the interval lock.
    process: ProcessIdentity,
    /// Native address-space identity used for interval release.
    device_state: Option<D::DeviceState>,
    /// First mapped device byte.
    address: u64,
    /// Mapped byte extent.
    size: u64,
}

impl<D: VirtualMemoryOperations> DriverVirtualDeviceMapping<D>
where
    D::DeviceState: AddressSpaceInfo,
{
    pub(crate) fn free(&mut self) -> Result<(), Error> {
        self.process.check().map_err(|_| Error::Operation {
            kind: ErrorKind::InvalidArgument,
            detail: "virtual device mapping belongs to another process",
        })?;
        let mut ranges = self
            .device_intervals
            .as_ref()
            .map(|intervals| intervals.lock())
            .transpose()?;
        let inner = self.inner.as_mut().ok_or(Error::Operation {
            kind: ErrorKind::InvalidArgument,
            detail: "virtual device mapping is no longer live",
        })?;
        D::free_virtual_device_mapping(inner)?;
        if let (Some(ranges), Some(device)) = (&mut ranges, &self.device_state) {
            DeviceIntervals::release(ranges, device, self.address, self.size);
        }
        drop(ranges);
        self.device_intervals = None;
        self.device_state = None;
        self.reservation = None;
        self.backing = None;
        self.driver = None;
        Ok(())
    }
}

impl<D: VirtualMemoryOperations> Drop for DriverVirtualDeviceMapping<D>
where
    D::DeviceState: AddressSpaceInfo,
{
    fn drop(&mut self) {
        if self.process.check().is_err() {
            // Neither the native destructor nor its retained allocator may
            // run in a child that inherited the parent's mapping.
            if let Some(inner) = self.inner.take() {
                std::mem::forget(inner);
            }
            if let Some(device_state) = self.device_state.take() {
                std::mem::forget(device_state);
            }
            std::mem::forget(self.process.clone());
        } else if self.free().is_ok() {
            return;
        }
        if let Some(intervals) = self.device_intervals.take() {
            std::mem::forget(intervals);
        }
        if let Some(reservation) = self.reservation.take() {
            std::mem::forget(reservation);
        }
        if let Some(backing) = self.backing.take() {
            std::mem::forget(backing);
        }
        if let Some(driver) = self.driver.take() {
            std::mem::forget(driver);
        }
    }
}

/// Owns one virtual-memory mapping in an activated device VM.
pub struct VirtualDeviceMapping {
    /// Concrete driver mapping and retryable cleanup state.
    pub(crate) inner: driver::VirtualDeviceMappingState,
}

impl VirtualDeviceMapping {
    /// Removes the device mapping and releases its imported native-memory
    /// reference.
    ///
    /// # Errors
    /// Reports an unmap or handle-release failure while retaining cleanup state.
    pub fn free(&mut self) -> Result<(), Error> {
        self.inner.free()
    }
}

/// Shared host-mapping ownership, including retryable native cleanup.
pub(crate) struct DriverVirtualHostMapping<D: VirtualMemoryOperations> {
    /// Native mapping owner whose cleanup can be retried.
    inner: Option<Owned<D::VirtualHostMapping>>,
    /// Creating driver retained until native unmap succeeds.
    driver: Option<Shared<D>>,
    /// Reservation retained while the host mapping exists.
    reservation: Option<Shared<Owned<D::VirtualAddress>>>,
    /// Physical backing retained while the host mapping exists.
    backing: Option<Shared<Owned<D::VirtualMemory>>>,
    /// Interval occupancy released only after successful unmap.
    host_intervals: Option<Shared<HostIntervals>>,
    /// Creating process checked before the interval lock.
    process: ProcessIdentity,
    /// First mapped host byte.
    address: u64,
    /// Mapped byte extent.
    size: u64,
}

impl<D: VirtualMemoryOperations> DriverVirtualHostMapping<D> {
    pub(crate) fn diagnostic_memory(
        &self,
    ) -> Result<crate::device::gpu::diagnostic::DiagnosticMemory<'_>, Error> {
        self.process.check().map_err(|_| Error::Operation {
            kind: ErrorKind::InvalidArgument,
            detail: "foreign diagnostic mapping",
        })?;
        let inner = self
            .inner
            .as_ref()
            .filter(|_| self.host_intervals.is_some())
            .ok_or(Error::Operation {
                kind: ErrorKind::Unsupported,
                detail: "virtual host map has retired",
            })?;
        D::diagnostic_virtual_host_mapping(inner)
    }

    pub(crate) fn set_permissions(&mut self, permissions: DeviceAccess) -> Result<(), Error> {
        self.process.check().map_err(|_| Error::Operation {
            kind: ErrorKind::InvalidArgument,
            detail: "virtual host mapping belongs to another process",
        })?;
        if self.host_intervals.is_none() {
            return Err(Error::Operation {
                kind: ErrorKind::InvalidArgument,
                detail: "virtual host mapping is no longer live",
            });
        }
        let _operation = self
            .driver
            .as_ref()
            .ok_or(Error::Operation {
                kind: ErrorKind::InvalidArgument,
                detail: "virtual host mapping is no longer live",
            })?
            .admission()
            .enter()?;
        let inner = self.inner.as_mut().ok_or(Error::Operation {
            kind: ErrorKind::InvalidArgument,
            detail: "virtual host mapping is no longer live",
        })?;
        D::set_virtual_host_mapping_permissions(inner, permissions)
    }

    pub(crate) fn free(&mut self) -> Result<(), Error> {
        self.process.check().map_err(|_| Error::Operation {
            kind: ErrorKind::InvalidArgument,
            detail: "virtual host mapping belongs to another process",
        })?;
        let mut ranges = self
            .host_intervals
            .as_ref()
            .map(|intervals| intervals.lock())
            .transpose()?;
        let inner = self.inner.as_mut().ok_or(Error::Operation {
            kind: ErrorKind::InvalidArgument,
            detail: "virtual host mapping is no longer live",
        })?;
        D::free_virtual_host_mapping(inner)?;
        if let Some(ranges) = &mut ranges {
            HostIntervals::release(ranges, self.address, self.size);
        }
        drop(ranges);
        self.host_intervals = None;
        self.reservation = None;
        self.backing = None;
        self.driver = None;
        Ok(())
    }
}

impl<D: VirtualMemoryOperations> Drop for DriverVirtualHostMapping<D> {
    fn drop(&mut self) {
        if self.process.check().is_err() {
            // A child must not invoke the native mapping destructor or its
            // retained allocator callback after a rejected explicit free.
            if let Some(inner) = self.inner.take() {
                std::mem::forget(inner);
            }
            std::mem::forget(self.process.clone());
        } else if self.free().is_ok() {
            return;
        }
        if let Some(intervals) = self.host_intervals.take() {
            std::mem::forget(intervals);
        }
        if let Some(reservation) = self.reservation.take() {
            std::mem::forget(reservation);
        }
        if let Some(backing) = self.backing.take() {
            std::mem::forget(backing);
        }
        if let Some(driver) = self.driver.take() {
            std::mem::forget(driver);
        }
    }
}

/// Owns one virtual-memory mapping in the process host page tables.
pub struct VirtualHostMapping {
    /// Concrete driver mapping and retryable cleanup state.
    pub(crate) inner: driver::VirtualHostMappingState,
}

impl VirtualHostMapping {
    /// Borrows a live host mapping for fatal diagnostic reads.
    ///
    /// # Errors
    /// Rejects retired or unsupported backing and foreign processes.
    pub fn diagnostic_memory(
        &self,
    ) -> Result<crate::device::gpu::diagnostic::DiagnosticMemory<'_>, Error> {
        self.inner.diagnostic_memory()
    }

    /// Changes process-wide CPU page permissions on a live host map.
    ///
    /// # Errors
    /// Reports invalid permissions or a native protection failure without
    /// releasing the mapping.
    pub fn set_permissions(&mut self, permissions: DeviceAccess) -> Result<(), Error> {
        self.inner.set_permissions(permissions)
    }

    /// Removes the host mapping while preserving the encompassing address
    /// reservation for reuse.
    ///
    /// # Errors
    /// Reports a native mapping failure while retaining cleanup state.
    pub fn free(&mut self) -> Result<(), Error> {
        self.inner.free()
    }
}

pub(crate) fn validate_virtual_mapping(
    memory: VirtualMemoryInfo,
    reservation: VirtualAddressInfo,
    address: u64,
    offset: u64,
    size: u64,
) -> Result<(), Error> {
    if !memory.mapping_granularity.is_power_of_two()
        || !reservation.mapping_granularity.is_power_of_two()
        || memory.size == 0
        || memory.size % memory.mapping_granularity != 0
        || reservation.address % reservation.mapping_granularity != 0
        || reservation.size == 0
        || reservation.size % reservation.mapping_granularity != 0
    {
        return Err(Error::Operation {
            kind: ErrorKind::DriverContract,
            detail: "virtual-memory owner has invalid mapping granularity",
        });
    }
    let granularity = memory
        .mapping_granularity
        .max(reservation.mapping_granularity);
    let mapping_end = address.checked_add(size).ok_or(Error::Operation {
        kind: ErrorKind::InvalidArgument,
        detail: "virtual-memory mapping address overflows",
    })?;
    let reservation_end =
        reservation
            .address
            .checked_add(reservation.size)
            .ok_or(Error::Operation {
                kind: ErrorKind::DriverContract,
                detail: "virtual-address reservation extent overflows",
            })?;
    if address % granularity != 0
        || address < reservation.address
        || mapping_end > reservation_end
        || CheckedRange::new(
            memory.size,
            offset,
            size,
            granularity,
            RangeTail::WholeUnits,
        )
        .is_none()
    {
        return Err(Error::Operation {
            kind: ErrorKind::InvalidArgument,
            detail: "virtual-memory mapping is outside its aligned owners",
        });
    }
    Ok(())
}

impl Device {
    /// Creates detached physical backing for later virtual-address mappings.
    /// The allocation has no usable device or host address until a mapping
    /// owner is created with explicit access permissions.
    ///
    /// # Errors
    /// Rejects unsupported placement or invalid extents and reports native
    /// allocation or native share-handle creation failures.
    pub fn create_virtual_memory(
        &self,
        kind: MemoryKind,
        size: u64,
        options: VirtualMemoryOptions,
    ) -> Result<VirtualMemory, Error> {
        self.driver_state.create_virtual_memory(kind, size, options)
    }

    /// Maps a subrange of detached physical backing into this device's VM at a
    /// range owned by `reservation` with exactly the requested permissions.
    ///
    /// # Errors
    /// Rejects cross-session owners, ranges outside either owner, invalid
    /// permissions, device loss, or native import and mapping failures.
    pub fn map_virtual_memory(
        &self,
        memory: &VirtualMemory,
        reservation: &VirtualAddress,
        address: u64,
        offset: u64,
        size: u64,
        permissions: DeviceAccess,
    ) -> Result<VirtualDeviceMapping, Error> {
        Ok(VirtualDeviceMapping {
            inner: self.driver_state.map_virtual_memory(
                &memory.inner,
                &reservation.inner,
                VirtualMapRequest {
                    address,
                    offset,
                    size,
                    permissions,
                },
            )?,
        })
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[derive(Clone)]
    struct FakeDeviceState(u8);

    impl AddressSpaceInfo for FakeDeviceState {
        fn address_range(&self) -> (u64, u64) {
            (0, u64::MAX)
        }

        fn shares_address_domain(&self, other: &Self) -> bool {
            self.0 == other.0
        }
    }

    #[test]
    fn device_intervals_scope_occupancy_to_driver_vm() -> Result<(), Error> {
        let intervals = DeviceIntervals::<FakeDeviceState>::new();
        let mut ranges = intervals.lock()?;
        ranges.try_push(DeviceInterval {
            device: FakeDeviceState(1),
            range: HostInterval {
                address: 0x1000,
                size: 0x2000,
            },
        })?;
        assert!(DeviceIntervals::overlaps(
            ranges.as_slice(),
            &FakeDeviceState(1),
            0x2000,
            0x1000
        ));
        assert!(!DeviceIntervals::overlaps(
            ranges.as_slice(),
            &FakeDeviceState(2),
            0x2000,
            0x1000
        ));
        assert!(!DeviceIntervals::overlaps(
            ranges.as_slice(),
            &FakeDeviceState(1),
            0x3000,
            0x1000
        ));
        DeviceIntervals::release(&mut ranges, &FakeDeviceState(2), 0x1000, 0x2000);
        assert_eq!(ranges.len(), 1);
        DeviceIntervals::release(&mut ranges, &FakeDeviceState(1), 0x1000, 0x2000);
        assert!(ranges.is_empty());
        Ok(())
    }

    #[test]
    fn virtual_mapping_ranges_must_fit_both_owners() {
        let memory = VirtualMemoryInfo {
            size: 0x4000,
            mapping_granularity: 0x1000,
            physical_backing_id: [1, 2],
            placement: None,
        };
        let reservation = VirtualAddressInfo {
            address: 0x1_0000,
            size: 0x8000,
            mapping_granularity: 0x1000,
        };

        assert!(validate_virtual_mapping(memory, reservation, 0x1_1000, 0x2000, 0x2000).is_ok());
        for (address, offset, size) in [
            (0x1_1001, 0x2000, 0x1000),
            (0x1_1000, 0x2001, 0x1000),
            (0x1_1000, 0x2000, 0),
            (0x0_f000, 0, 0x1000),
            (0x1_7000, 0, 0x2000),
            (0x1_1000, 0x3000, 0x2000),
        ] {
            assert_eq!(
                validate_virtual_mapping(memory, reservation, address, offset, size)
                    .unwrap_err()
                    .kind(),
                ErrorKind::InvalidArgument
            );
        }
    }

    #[test]
    fn virtual_mapping_uses_the_stricter_owner_granularity() {
        let memory = VirtualMemoryInfo {
            size: 0x2_0000,
            mapping_granularity: 0x1_0000,
            physical_backing_id: [1, 2],
            placement: None,
        };
        let reservation = VirtualAddressInfo {
            address: 0x10_0000,
            size: 0x4_0000,
            mapping_granularity: 0x1000,
        };

        assert!(validate_virtual_mapping(memory, reservation, 0x10_0000, 0, 0x1_0000).is_ok());
        assert_eq!(
            validate_virtual_mapping(memory, reservation, 0x10_1000, 0, 0x1_0000)
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidArgument
        );

        let invalid = VirtualMemoryInfo {
            mapping_granularity: 0,
            ..memory
        };
        assert_eq!(
            validate_virtual_mapping(invalid, reservation, 0x10_0000, 0, 0x1_0000)
                .unwrap_err()
                .kind(),
            ErrorKind::DriverContract
        );

        let invalid = VirtualAddressInfo {
            address: reservation.address + 1,
            ..reservation
        };
        assert_eq!(
            validate_virtual_mapping(memory, invalid, 0x10_0000, 0, 0x1_0000)
                .unwrap_err()
                .kind(),
            ErrorKind::DriverContract
        );
    }

    #[test]
    #[ignore = "requires a qualified GPU and live DRM virtual-memory mapping"]
    #[cfg(target_os = "linux")]
    fn live_device_mapping_rejects_overlap_and_reuses_freed_interval() {
        use crate::session::{DriverContextLifetime, Session};

        // Each ignored GPU test runs in the same Rust test process. Use a
        // separate KFD context so one test cannot retain the primary VM that
        // another test would try to acquire.
        let mut session = Session::new(DriverContextLifetime::Session).unwrap();
        let mut endpoint = None;
        session
            .enumerate(&mut |candidate| {
                if endpoint.is_none() && candidate.gpu().is_some() {
                    endpoint = Some(candidate);
                }
                Ok(())
            })
            .unwrap();
        let device = session.activate(&endpoint.unwrap()).unwrap();
        let size = 2 * 1024 * 1024;
        let mut first_memory = device
            .create_virtual_memory(MemoryKind::System, size, VirtualMemoryOptions::default())
            .unwrap();
        let mut second_memory = device
            .create_virtual_memory(MemoryKind::System, size, VirtualMemoryOptions::default())
            .unwrap();
        let granularity = first_memory
            .info()
            .mapping_granularity
            .max(second_memory.info().mapping_granularity);
        let mut reservation = VirtualAddress::reserve(&[&device], size, granularity, 0).unwrap();
        let address = reservation.info().address;
        let mut first = device
            .map_virtual_memory(
                &first_memory,
                &reservation,
                address,
                0,
                granularity,
                DeviceAccess::READ | DeviceAccess::WRITE,
            )
            .unwrap();
        assert_eq!(
            device
                .map_virtual_memory(
                    &second_memory,
                    &reservation,
                    address,
                    0,
                    granularity,
                    DeviceAccess::READ,
                )
                .err()
                .unwrap()
                .kind(),
            ErrorKind::Busy
        );
        first.free().unwrap();
        let mut second = device
            .map_virtual_memory(
                &second_memory,
                &reservation,
                address,
                0,
                granularity,
                DeviceAccess::READ,
            )
            .unwrap();
        second.free().unwrap();
        first_memory.free().unwrap();
        second_memory.free().unwrap();
        reservation.free().unwrap();
        drop((
            first,
            second,
            first_memory,
            second_memory,
            reservation,
            device,
        ));
        session.destroy().unwrap();
    }

    #[test]
    #[cfg(target_os = "linux")]
    #[ignore = "requires a qualified GPU and live KFD virtual-memory mapping"]
    fn live_host_mapping_rejects_overlap_and_reuses_freed_interval() {
        use crate::session::{DriverContextLifetime, Session};

        let mut session = Session::new(DriverContextLifetime::Session).unwrap();
        let mut endpoint = None;
        session
            .enumerate(&mut |candidate| {
                if endpoint.is_none() && candidate.gpu().is_some() {
                    endpoint = Some(candidate);
                }
                Ok(())
            })
            .unwrap();
        let endpoint = endpoint.unwrap();
        let device = session.activate(&endpoint).unwrap();
        let mut reservation = VirtualAddress::reserve(&[&device], 4096, 4096, 0).unwrap();
        let mut first_memory = device
            .create_virtual_memory(MemoryKind::System, 4096, VirtualMemoryOptions::default())
            .unwrap();
        let mut second_memory = device
            .create_virtual_memory(MemoryKind::System, 4096, VirtualMemoryOptions::default())
            .unwrap();
        let address = reservation.info().address;
        let mut first = first_memory
            .map_host(
                &reservation,
                address,
                0,
                4096,
                DeviceAccess::READ | DeviceAccess::WRITE,
            )
            .unwrap();
        assert_eq!(
            second_memory
                .map_host(&reservation, address, 0, 4096, DeviceAccess::READ)
                .err()
                .unwrap()
                .kind(),
            ErrorKind::Busy
        );
        first.free().unwrap();
        let mut second = second_memory
            .map_host(&reservation, address, 0, 4096, DeviceAccess::READ)
            .unwrap();
        second.free().unwrap();
        first_memory.free().unwrap();
        second_memory.free().unwrap();
        reservation.free().unwrap();
        drop(first);
        drop(second);
        drop(first_memory);
        drop(second_memory);
        drop(reservation);
        drop(device);
        session.destroy().unwrap();
    }
}
