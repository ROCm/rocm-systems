// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#![cfg_attr(
    windows,
    allow(
        unused_imports,
        unused_variables,
        clippy::trivially_copy_pass_by_ref,
        clippy::needless_pass_by_value,
        clippy::unnecessary_wraps,
        reason = "native provider routes are absent on this host target"
    )
)]

//! Concrete resource routing for drivers installed in a session.
//!
//! The public owners and their validation rules live in the memory and queue
//! modules. This private module pairs those owners with the activated driver
//! that created them. Adding a driver variant changes routing here while the
//! generic ownership and rollback algorithms remain shared.

#[cfg(test)]
use super::test_driver::{TestAllocation, TestDriver, TestQueue};
use super::{
    AllocationOperations, DeviceDriverState, GpuDriverRef, GpuKernelQueueOperations,
    GpuPcSamplingOperations, GpuUserQueueOperations, VirtualMemoryOperations,
};
#[cfg(target_os = "linux")]
use super::{KfdAllocation, KfdDriver, KfdKernelQueue, KfdPcSampling, KfdQueue};
use crate::Error;
#[cfg(test)]
use crate::ErrorKind;
use crate::device::Device;
use crate::device::gpu::HostPublisher;
use crate::device::gpu::kernel_queue::{
    DriverKernelQueue, KernelCommand, KernelQueueFormat, KernelQueueStatus, KernelQueueWait,
};
use crate::device::gpu::profiling::{DriverPcSampling, PcSamplingRequest};
use crate::device::gpu::queue::{
    DriverQueue, QueuePriority, QueueRequest, QueueScratch, QueueTransport,
};
use crate::memory::storage::{Owned, Shared};
use crate::memory::{
    Allocation, AllocationInfo, DeviceAccess, DriverAllocation, DriverVirtualAddress,
    DriverVirtualDeviceMapping, DriverVirtualHostMapping, DriverVirtualMemory, HostRegistration,
    MemoryKind, VirtualAddressInfo, VirtualMapRequest, VirtualMemory, VirtualMemoryInfo,
    VirtualMemoryOptions, set_device_access_for,
};

#[cfg(test)]
fn unsupported_memory<T>() -> Result<T, Error> {
    Err(Error::Operation {
        kind: ErrorKind::Unsupported,
        detail: "activated driver has no matching memory capability",
    })
}

/// Driver-selected owner of a virtual-address reservation.
pub(crate) enum VirtualAddressState {
    #[cfg(not(target_os = "linux"))]
    Unavailable(std::convert::Infallible),
    /// Reservation owned by the Linux KFD backend.
    #[cfg(target_os = "linux")]
    LinuxKfd(DriverVirtualAddress<KfdDriver>),
}

impl VirtualAddressState {
    #[cfg(test)]
    #[cfg(target_os = "linux")]
    pub(crate) fn from_linux_kfd(address: DriverVirtualAddress<KfdDriver>) -> Self {
        Self::LinuxKfd(address)
    }

    #[cfg(test)]
    #[cfg(target_os = "linux")]
    pub(crate) fn linux_kfd(&self) -> &DriverVirtualAddress<KfdDriver> {
        match self {
            #[cfg(not(target_os = "linux"))]
            Self::Unavailable(never, ..) => match *never {},
            #[cfg(target_os = "linux")]
            Self::LinuxKfd(address) => address,
        }
    }

    pub(crate) fn info(&self) -> VirtualAddressInfo {
        match self {
            #[cfg(not(target_os = "linux"))]
            Self::Unavailable(never, ..) => match *never {},
            #[cfg(target_os = "linux")]
            Self::LinuxKfd(address) => address.info(),
        }
    }

    pub(crate) fn free(&mut self) -> Result<(), Error> {
        match self {
            #[cfg(not(target_os = "linux"))]
            Self::Unavailable(never, ..) => match *never {},
            #[cfg(target_os = "linux")]
            Self::LinuxKfd(address) => address.free(),
        }
    }
}

impl DeviceDriverState {
    pub(crate) fn reserve_virtual_address(
        &self,
        bounds: (u64, u64),
        size: u64,
        alignment: u64,
        address: u64,
    ) -> Result<VirtualAddressState, Error> {
        let _operation = self.admit()?;
        match self {
            #[cfg(not(target_os = "linux"))]
            Self::Unavailable(never, ..) => match *never {},
            #[cfg(target_os = "linux")]
            Self::LinuxKfd { driver, .. } => Ok(VirtualAddressState::LinuxKfd(
                DriverVirtualAddress::reserve(driver, bounds, size, alignment, address)?,
            )),
            #[cfg(test)]
            Self::Test { .. } => Err(Error::Operation {
                kind: ErrorKind::Unsupported,
                detail: "device driver has no virtual-memory capability",
            }),
        }
    }
}

/// Driver-selected owner of detached physical backing.
pub(crate) enum VirtualMemoryState {
    #[cfg(not(target_os = "linux"))]
    Unavailable(std::convert::Infallible),
    /// Physical backing owned by the Linux KFD backend.
    #[cfg(target_os = "linux")]
    LinuxKfd(DriverVirtualMemory<KfdDriver>),
}

impl VirtualMemoryState {
    #[cfg(target_os = "linux")]
    pub(crate) fn from_linux_kfd(memory: DriverVirtualMemory<KfdDriver>) -> Self {
        Self::LinuxKfd(memory)
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn linux_kfd(&self) -> &DriverVirtualMemory<KfdDriver> {
        match self {
            #[cfg(not(target_os = "linux"))]
            Self::Unavailable(never, ..) => match *never {},
            #[cfg(target_os = "linux")]
            Self::LinuxKfd(memory) => memory,
        }
    }

    pub(crate) fn info(&self) -> VirtualMemoryInfo {
        match self {
            #[cfg(not(target_os = "linux"))]
            Self::Unavailable(never, ..) => match *never {},
            #[cfg(target_os = "linux")]
            Self::LinuxKfd(memory) => memory.info(),
        }
    }

    pub(crate) fn map_host(
        &self,
        reservation: &VirtualAddressState,
        address: u64,
        offset: u64,
        size: u64,
        permissions: DeviceAccess,
    ) -> Result<VirtualHostMappingState, Error> {
        match (self, reservation) {
            #[cfg(not(target_os = "linux"))]
            (Self::Unavailable(never, ..), ..) => match *never {},
            #[cfg(target_os = "linux")]
            (Self::LinuxKfd(memory), VirtualAddressState::LinuxKfd(reservation)) => {
                Ok(VirtualHostMappingState::LinuxKfd(memory.map_host(
                    reservation,
                    address,
                    offset,
                    size,
                    permissions,
                )?))
            }
        }
    }

    pub(crate) fn free(&mut self) -> Result<(), Error> {
        match self {
            #[cfg(not(target_os = "linux"))]
            Self::Unavailable(never, ..) => match *never {},
            #[cfg(target_os = "linux")]
            Self::LinuxKfd(memory) => memory.free(),
        }
    }
}

/// Driver-selected owner of one device virtual-memory mapping.
pub(crate) enum VirtualDeviceMappingState {
    #[cfg(not(target_os = "linux"))]
    Unavailable(std::convert::Infallible),
    /// Device mapping owned by the Linux KFD backend.
    #[cfg(target_os = "linux")]
    LinuxKfd(DriverVirtualDeviceMapping<KfdDriver>),
}

impl VirtualDeviceMappingState {
    pub(crate) fn free(&mut self) -> Result<(), Error> {
        match self {
            #[cfg(not(target_os = "linux"))]
            Self::Unavailable(never, ..) => match *never {},
            #[cfg(target_os = "linux")]
            Self::LinuxKfd(mapping) => mapping.free(),
        }
    }
}

/// Driver-selected owner of one host virtual-memory mapping.
pub(crate) enum VirtualHostMappingState {
    #[cfg(not(target_os = "linux"))]
    Unavailable(std::convert::Infallible),
    /// Host mapping owned by the Linux KFD backend.
    #[cfg(target_os = "linux")]
    LinuxKfd(DriverVirtualHostMapping<KfdDriver>),
}

impl VirtualHostMappingState {
    pub(crate) fn diagnostic_memory(
        &self,
    ) -> Result<crate::device::gpu::diagnostic::DiagnosticMemory<'_>, Error> {
        match self {
            #[cfg(not(target_os = "linux"))]
            Self::Unavailable(never, ..) => match *never {},
            #[cfg(target_os = "linux")]
            Self::LinuxKfd(mapping) => mapping.diagnostic_memory(),
        }
    }

    pub(crate) fn set_permissions(&mut self, permissions: DeviceAccess) -> Result<(), Error> {
        match self {
            #[cfg(not(target_os = "linux"))]
            Self::Unavailable(never, ..) => match *never {},
            #[cfg(target_os = "linux")]
            Self::LinuxKfd(mapping) => mapping.set_permissions(permissions),
        }
    }

    pub(crate) fn free(&mut self) -> Result<(), Error> {
        match self {
            #[cfg(not(target_os = "linux"))]
            Self::Unavailable(never, ..) => match *never {},
            #[cfg(target_os = "linux")]
            Self::LinuxKfd(mapping) => mapping.free(),
        }
    }
}

/// Driver-selected owner of device-accessible backing.
pub(crate) enum AllocationState {
    #[cfg(not(target_os = "linux"))]
    Unavailable(std::convert::Infallible),
    /// Allocation owned by the Linux KFD backend.
    #[cfg(target_os = "linux")]
    LinuxKfd(DriverAllocation<KfdDriver>),
    /// Allocation owned by a unit-test backend.
    #[cfg(test)]
    Test(DriverAllocation<TestDriver>),
}

impl AllocationState {
    pub(crate) fn publish_host_writes(&self, kernel_call: bool) -> Result<(), Error> {
        match self {
            #[cfg(not(target_os = "linux"))]
            Self::Unavailable(never) => match *never {},
            #[cfg(target_os = "linux")]
            Self::LinuxKfd(allocation) => {
                allocation.driver_state().publish_host_writes(kernel_call)
            }
            #[cfg(test)]
            Self::Test(_) => unsupported_memory(),
        }
    }

    pub(crate) fn admit(&self) -> Result<crate::session::SessionOperation, Error> {
        match self {
            #[cfg(not(target_os = "linux"))]
            Self::Unavailable(never, ..) => match *never {},
            #[cfg(target_os = "linux")]
            Self::LinuxKfd(allocation) => allocation.admit(),
            #[cfg(test)]
            Self::Test(allocation) => allocation.admit(),
        }
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn from_linux_kfd(driver: &Shared<KfdDriver>, inner: Owned<KfdAllocation>) -> Self {
        Self::LinuxKfd(DriverAllocation::new(driver.clone(), inner))
    }

    #[cfg(test)]
    pub(crate) fn from_test(driver: &Shared<TestDriver>, inner: Owned<TestAllocation>) -> Self {
        Self::Test(DriverAllocation::new(driver.clone(), inner))
    }

    #[allow(
        clippy::unnecessary_wraps,
        reason = "other allocation drivers require an error"
    )]
    #[cfg(target_os = "linux")]
    pub(crate) fn linux_kfd(&self) -> Result<&DriverAllocation<KfdDriver>, Error> {
        match self {
            #[cfg(not(target_os = "linux"))]
            Self::Unavailable(never, ..) => match *never {},
            #[cfg(target_os = "linux")]
            Self::LinuxKfd(allocation) => Ok(allocation),
            #[cfg(test)]
            Self::Test(_) => Err(Error::Operation {
                kind: ErrorKind::Unsupported,
                detail: "allocation does not belong to Linux KFD",
            }),
        }
    }

    #[allow(
        clippy::unnecessary_wraps,
        reason = "other allocation drivers require an error"
    )]
    #[cfg(target_os = "linux")]
    pub(crate) fn linux_kfd_mut(&mut self) -> Result<&mut DriverAllocation<KfdDriver>, Error> {
        match self {
            #[cfg(not(target_os = "linux"))]
            Self::Unavailable(never, ..) => match *never {},
            #[cfg(target_os = "linux")]
            Self::LinuxKfd(allocation) => Ok(allocation),
            #[cfg(test)]
            Self::Test(_) => Err(Error::Operation {
                kind: ErrorKind::Unsupported,
                detail: "allocation does not belong to Linux KFD",
            }),
        }
    }

    pub(crate) fn info(&self) -> AllocationInfo {
        match self {
            #[cfg(not(target_os = "linux"))]
            Self::Unavailable(never, ..) => match *never {},
            #[cfg(target_os = "linux")]
            Self::LinuxKfd(allocation) => allocation.info(),
            #[cfg(test)]
            Self::Test(allocation) => allocation.info(),
        }
    }

    pub(crate) fn diagnostic_memory(
        &self,
    ) -> Result<crate::device::gpu::diagnostic::DiagnosticMemory<'_>, Error> {
        match self {
            #[cfg(not(target_os = "linux"))]
            Self::Unavailable(never, ..) => match *never {},
            #[cfg(target_os = "linux")]
            Self::LinuxKfd(allocation) => allocation.driver_state().diagnostic_memory(),
            #[cfg(test)]
            Self::Test(_) => Err(Error::Operation {
                kind: ErrorKind::Unsupported,
                detail: "test diagnostic memory",
            }),
        }
    }

    pub(crate) fn backing_offset(&self) -> Option<u64> {
        match self {
            #[cfg(not(target_os = "linux"))]
            Self::Unavailable(never, ..) => match *never {},
            #[cfg(target_os = "linux")]
            Self::LinuxKfd(allocation) => KfdDriver::backing_offset(allocation.driver_state()),
            #[cfg(test)]
            Self::Test(_) => None,
        }
    }

    pub(crate) fn publish_local_backing_identity(
        &self,
        identity: crate::memory::device::LocalBackingIdentity,
    ) -> Result<(), Error> {
        let _operation = self.admit()?;
        match self {
            #[cfg(not(target_os = "linux"))]
            Self::Unavailable(never, ..) => match *never {},
            #[cfg(target_os = "linux")]
            Self::LinuxKfd(allocation) => {
                KfdDriver::publish_local_backing_identity(allocation.driver_state(), identity)
            }
            #[cfg(test)]
            Self::Test(allocation) => {
                TestDriver::publish_local_backing_identity(allocation.driver_state(), identity)
            }
        }
    }

    pub(crate) fn remaining_backing_byte_length(&self) -> u64 {
        match self {
            #[cfg(not(target_os = "linux"))]
            Self::Unavailable(never, ..) => match *never {},
            #[cfg(target_os = "linux")]
            Self::LinuxKfd(allocation) => allocation.driver_state().remaining_backing_byte_length(),
            #[cfg(test)]
            Self::Test(_) => 0,
        }
    }

    pub(crate) fn check(&self) -> Result<(), Error> {
        match self {
            #[cfg(not(target_os = "linux"))]
            Self::Unavailable(never, ..) => match *never {},
            #[cfg(target_os = "linux")]
            Self::LinuxKfd(allocation) => allocation.check(),
            #[cfg(test)]
            Self::Test(allocation) => allocation.check(),
        }
    }

    pub(crate) fn device_address(&self, device: &DeviceDriverState) -> Result<u64, Error> {
        match (self, device) {
            #[cfg(not(target_os = "linux"))]
            (Self::Unavailable(never, ..), ..) => match *never {},
            #[cfg(target_os = "linux")]
            (Self::LinuxKfd(allocation), DeviceDriverState::LinuxKfd { state, .. }) => {
                allocation.device_address(state)
            }
            #[cfg(test)]
            (Self::Test(allocation), DeviceDriverState::Test { state, .. }) => {
                allocation.device_address(state)
            }
            #[cfg(test)]
            _ => Err(Error::Operation {
                kind: ErrorKind::Unsupported,
                detail: "device driver cannot address this allocation",
            }),
        }
    }

    pub(crate) fn shares_driver_instance(&self, device: &DeviceDriverState) -> bool {
        match (self, device) {
            #[cfg(not(target_os = "linux"))]
            (Self::Unavailable(never, ..), ..) => match *never {},
            #[cfg(target_os = "linux")]
            (Self::LinuxKfd(allocation), DeviceDriverState::LinuxKfd { driver, .. }) => {
                allocation.shares_driver_instance(driver)
            }
            #[cfg(test)]
            (Self::Test(allocation), DeviceDriverState::Test { driver, .. }) => {
                allocation.shares_driver_instance(driver)
            }
            #[cfg(test)]
            _ => false,
        }
    }

    pub(crate) fn set_device_access(
        &mut self,
        origin: &Device,
        devices: &[&Device],
    ) -> Result<(), Error> {
        match self {
            #[cfg(not(target_os = "linux"))]
            Self::Unavailable(never, ..) => match *never {},
            #[cfg(target_os = "linux")]
            Self::LinuxKfd(allocation) => {
                set_device_access_for::<KfdDriver, _>(allocation, origin, devices, |device| {
                    device.driver_state.linux_kfd().ok()
                })
            }
            #[cfg(test)]
            Self::Test(_) => unsupported_memory(),
        }
    }

    pub(crate) fn originates_from(&self, device: &DeviceDriverState) -> bool {
        match (self, device) {
            #[cfg(not(target_os = "linux"))]
            (Self::Unavailable(never, ..), ..) => match *never {},
            #[cfg(target_os = "linux")]
            (Self::LinuxKfd(allocation), DeviceDriverState::LinuxKfd { state, .. }) => {
                allocation.originates_from(state)
            }
            #[cfg(test)]
            (Self::Test(allocation), DeviceDriverState::Test { state, .. }) => {
                allocation.originates_from(state)
            }
            #[cfg(test)]
            _ => false,
        }
    }

    pub(crate) fn metadata(&self) -> &[u8] {
        match self {
            #[cfg(not(target_os = "linux"))]
            Self::Unavailable(never, ..) => match *never {},
            #[cfg(target_os = "linux")]
            Self::LinuxKfd(allocation) => allocation.driver_state().metadata(),
            #[cfg(test)]
            Self::Test(_) => &[],
        }
    }

    pub(crate) fn free(&mut self) -> Result<(), Error> {
        match self {
            #[cfg(not(target_os = "linux"))]
            Self::Unavailable(never, ..) => match *never {},
            #[cfg(target_os = "linux")]
            Self::LinuxKfd(allocation) => allocation.free(),
            #[cfg(test)]
            Self::Test(allocation) => allocation.free(),
        }
    }
}

impl DeviceDriverState {
    pub(crate) fn allocate_owned(
        &self,
        kind: MemoryKind,
        size: u64,
        alignment: u64,
        permissions: DeviceAccess,
    ) -> Result<Allocation, Error> {
        let _operation = self.admit()?;
        match self {
            #[cfg(not(target_os = "linux"))]
            Self::Unavailable(never, ..) => match *never {},
            #[cfg(target_os = "linux")]
            Self::LinuxKfd { driver, state } => {
                Ok(Allocation::new(AllocationState::from_linux_kfd(
                    driver,
                    driver.allocate_owned(state, &[], kind, size, alignment, permissions)?,
                )))
            }
            #[cfg(test)]
            Self::Test { driver, state } => Ok(Allocation::new(AllocationState::from_test(
                driver,
                driver.allocate_owned(state, &[], kind, size, alignment, permissions)?,
            ))),
        }
    }

    /// # Safety
    /// The caller retains the complete registered page cover until release.
    #[allow(unsafe_code)]
    pub(crate) unsafe fn register_host(
        &self,
        request: HostRegistration,
    ) -> Result<Allocation, Error> {
        let _operation = self.admit()?;
        match self {
            #[cfg(not(target_os = "linux"))]
            Self::Unavailable(never, ..) => match *never {},
            #[cfg(target_os = "linux")]
            Self::LinuxKfd { driver, state } => {
                // SAFETY: The caller preserves the page cover across native use.
                let inner = unsafe { driver.register_host(state, &[], request)? };
                Ok(Allocation::new(AllocationState::from_linux_kfd(
                    driver, inner,
                )))
            }
            #[cfg(test)]
            Self::Test { driver, state } => {
                // SAFETY: The caller preserves the complete page cover.
                let inner = unsafe { driver.register_host(state, &[], request)? };
                Ok(Allocation::new(AllocationState::from_test(driver, inner)))
            }
        }
    }

    pub(crate) fn create_virtual_memory(
        &self,
        kind: MemoryKind,
        size: u64,
        options: VirtualMemoryOptions,
    ) -> Result<VirtualMemory, Error> {
        let _operation = self.admit()?;
        match self {
            #[cfg(not(target_os = "linux"))]
            Self::Unavailable(never, ..) => match *never {},
            #[cfg(target_os = "linux")]
            Self::LinuxKfd { driver, state } => {
                let process = crate::os::ProcessIdentity::capture().map_err(|source| {
                    crate::os::native_error("virtual memory process identity", source)
                })?;
                let owner = Shared::try_new_uninit()?;
                let inner = driver.create_virtual_memory(state, kind, size, options)?;
                Ok(VirtualMemory::new(VirtualMemoryState::from_linux_kfd(
                    DriverVirtualMemory::new(driver.clone(), owner.write(inner), process),
                )))
            }
            #[cfg(test)]
            Self::Test { .. } => unsupported_memory(),
        }
    }

    pub(crate) fn map_virtual_memory(
        &self,
        memory: &VirtualMemoryState,
        reservation: &VirtualAddressState,
        request: VirtualMapRequest,
    ) -> Result<VirtualDeviceMappingState, Error> {
        let _operation = self.admit()?;
        match (self, memory, reservation) {
            #[cfg(not(target_os = "linux"))]
            (Self::Unavailable(never, ..), ..) => match *never {},
            #[cfg(target_os = "linux")]
            (
                Self::LinuxKfd { driver, state },
                VirtualMemoryState::LinuxKfd(memory),
                VirtualAddressState::LinuxKfd(reservation),
            ) => Ok(VirtualDeviceMappingState::LinuxKfd(memory.map_device(
                driver,
                state,
                reservation,
                request,
            )?)),
            #[cfg(test)]
            _ => Err(Error::Operation {
                kind: ErrorKind::Unsupported,
                detail: "device driver cannot map this virtual memory",
            }),
        }
    }

    pub(crate) fn allocate_with_peers(
        &self,
        origin: &Device,
        peers: &[&Device],
        kind: MemoryKind,
        size: u64,
        alignment: u64,
        permissions: DeviceAccess,
    ) -> Result<Allocation, Error> {
        let _operation = self.admit()?;
        match self {
            #[cfg(not(target_os = "linux"))]
            Self::Unavailable(never, ..) => match *never {},
            #[cfg(target_os = "linux")]
            Self::LinuxKfd { driver, state } => {
                let states = origin.peer_states_for(
                    peers,
                    matches!(kind, MemoryKind::DeviceLocal { .. }),
                    driver,
                    state,
                    |peer| peer.driver_state.linux_kfd().ok(),
                )?;
                let inner = driver.allocate_owned(
                    state,
                    states.as_slice(),
                    kind,
                    size,
                    alignment,
                    permissions,
                )?;
                Ok(Allocation::new(AllocationState::from_linux_kfd(
                    driver, inner,
                )))
            }
            #[cfg(test)]
            Self::Test { driver, state } => {
                let states = origin.peer_states_for(
                    peers,
                    matches!(kind, MemoryKind::DeviceLocal { .. }),
                    driver,
                    state,
                    |peer| peer.driver_state.test_driver(),
                )?;
                let inner = driver.allocate_owned(
                    state,
                    states.as_slice(),
                    kind,
                    size,
                    alignment,
                    permissions,
                )?;
                Ok(Allocation::new(AllocationState::from_test(driver, inner)))
            }
        }
    }

    /// # Safety
    /// The caller retains the complete registered page cover until release.
    #[allow(unsafe_code)]
    pub(crate) unsafe fn register_host_with_peers(
        &self,
        origin: &Device,
        peers: &[&Device],
        request: HostRegistration,
    ) -> Result<Allocation, Error> {
        let _operation = self.admit()?;
        match self {
            #[cfg(not(target_os = "linux"))]
            Self::Unavailable(never, ..) => match *never {},
            #[cfg(target_os = "linux")]
            Self::LinuxKfd { driver, state } => {
                let states = origin.peer_states_for(peers, false, driver, state, |peer| {
                    peer.driver_state.linux_kfd().ok()
                })?;
                // SAFETY: The caller preserves the page cover across native use.
                let inner = unsafe { driver.register_host(state, states.as_slice(), request)? };
                Ok(Allocation::new(AllocationState::from_linux_kfd(
                    driver, inner,
                )))
            }
            #[cfg(test)]
            Self::Test { driver, state } => {
                let states = origin.peer_states_for(peers, false, driver, state, |peer| {
                    peer.driver_state.test_driver()
                })?;
                // SAFETY: The caller preserves the complete page cover.
                let inner = unsafe { driver.register_host(state, states.as_slice(), request)? };
                Ok(Allocation::new(AllocationState::from_test(driver, inner)))
            }
        }
    }
}

impl GpuDriverRef<'_> {
    pub(crate) fn allocate_queue_scratch(&self, size: u64) -> Result<Allocation, Error> {
        let _operation = self.admit()?;
        match self {
            #[cfg(not(target_os = "linux"))]
            Self::Unavailable(never, ..) => match *never {},
            #[cfg(target_os = "linux")]
            Self::LinuxKfd { driver, state } => {
                Ok(Allocation::new(AllocationState::from_linux_kfd(
                    driver,
                    driver.allocate_queue_scratch(state, size)?,
                )))
            }
            #[cfg(test)]
            Self::Test { .. } => Err(super::instance::unsupported_test_gpu()),
        }
    }

    pub(crate) fn map_mmio_remap(&self) -> Result<Allocation, Error> {
        let _operation = self.admit()?;
        match self {
            #[cfg(not(target_os = "linux"))]
            Self::Unavailable(never, ..) => match *never {},
            #[cfg(target_os = "linux")]
            Self::LinuxKfd { driver, state } => Ok(Allocation::new(
                AllocationState::from_linux_kfd(driver, driver.map_mmio_remap(state)?),
            )),
            #[cfg(test)]
            Self::Test { .. } => Err(super::instance::unsupported_test_gpu()),
        }
    }

    pub(crate) fn open_host_publisher(&self) -> Result<Option<HostPublisher>, Error> {
        let _operation = self.admit()?;
        match self {
            #[cfg(not(target_os = "linux"))]
            Self::Unavailable(never, ..) => match *never {},
            #[cfg(target_os = "linux")]
            Self::LinuxKfd { driver, state } => state.open_host_publisher(driver),
            #[cfg(test)]
            Self::Test { .. } => Ok(None),
        }
    }
}

/// Driver-selected owner of a user-mode GPU queue.
#[cfg_attr(
    all(test, windows),
    allow(
        clippy::large_enum_variant,
        reason = "the test provider is the only inhabited queue variant on Windows"
    )
)]
pub(crate) enum QueueState {
    #[cfg(not(target_os = "linux"))]
    Unavailable(std::convert::Infallible),
    /// Direct queue owned by the Linux KFD backend.
    #[cfg(target_os = "linux")]
    LinuxKfd(DriverQueue<KfdDriver, KfdQueue>),
    /// Numeric-only transport owned by the test GPU backend.
    #[cfg(test)]
    Test(DriverQueue<TestDriver, TestQueue>),
}

impl QueueState {
    pub(crate) fn info(&self) -> QueueTransport {
        match self {
            #[cfg(not(target_os = "linux"))]
            Self::Unavailable(never, ..) => match *never {},
            #[cfg(target_os = "linux")]
            Self::LinuxKfd(queue) => queue.info(),
            #[cfg(test)]
            Self::Test(queue) => queue.info(),
        }
    }

    pub(crate) fn map_device(&self, device: &Device) -> Result<QueueTransport, Error> {
        match (self, &device.driver_state) {
            #[cfg(not(target_os = "linux"))]
            (Self::Unavailable(never, ..), ..) => match *never {},
            #[cfg(target_os = "linux")]
            (Self::LinuxKfd(queue), DeviceDriverState::LinuxKfd { driver, state }) => {
                queue.map_device(driver, state)
            }
            #[cfg(test)]
            (Self::Test(queue), DeviceDriverState::Test { driver, state }) => {
                queue.map_device(driver, state)
            }
            #[cfg(test)]
            _ => Err(Error::Operation {
                kind: ErrorKind::Unsupported,
                detail: "device driver cannot map this GPU queue",
            }),
        }
    }

    pub(crate) fn progress(&self) -> Result<(u64, u64), Error> {
        match self {
            #[cfg(not(target_os = "linux"))]
            Self::Unavailable(never, ..) => match *never {},
            #[cfg(target_os = "linux")]
            Self::LinuxKfd(queue) => queue.progress(),
            #[cfg(test)]
            Self::Test(queue) => queue.progress(),
        }
    }

    pub(crate) fn publication_consumed(&self) -> bool {
        match self {
            #[cfg(not(target_os = "linux"))]
            Self::Unavailable(never, ..) => match *never {},
            #[cfg(target_os = "linux")]
            Self::LinuxKfd(queue) => queue.publication_consumed(),
            #[cfg(test)]
            Self::Test(queue) => queue.publication_consumed(),
        }
    }

    pub(crate) fn execution_status(&self) -> Result<(), Error> {
        match self {
            #[cfg(not(target_os = "linux"))]
            Self::Unavailable(never, ..) => match *never {},
            #[cfg(target_os = "linux")]
            Self::LinuxKfd(queue) => queue.execution_status(),
            #[cfg(test)]
            Self::Test(queue) => queue.execution_status(),
        }
    }

    pub(crate) fn query_vm_fault(&self) -> Result<bool, Error> {
        match self {
            #[cfg(not(target_os = "linux"))]
            Self::Unavailable(never, ..) => match *never {},
            #[cfg(target_os = "linux")]
            Self::LinuxKfd(queue) => queue.query_vm_fault(),
            #[cfg(test)]
            Self::Test(queue) => queue.query_vm_fault(),
        }
    }

    pub(crate) fn core_snapshot(
        &mut self,
    ) -> Result<crate::device::gpu::diagnostic::CoreQueueSnapshot<'_>, Error> {
        match self {
            #[cfg(not(target_os = "linux"))]
            Self::Unavailable(never, ..) => match *never {},
            #[cfg(target_os = "linux")]
            Self::LinuxKfd(queue) => queue.core_snapshot(),
            #[cfg(test)]
            Self::Test(queue) => queue.core_snapshot(),
        }
    }

    pub(crate) fn inactivate(&mut self) -> Result<(), Error> {
        match self {
            #[cfg(not(target_os = "linux"))]
            Self::Unavailable(never, ..) => match *never {},
            #[cfg(target_os = "linux")]
            Self::LinuxKfd(queue) => queue.inactivate(),
            #[cfg(test)]
            Self::Test(queue) => queue.inactivate(),
        }
    }

    #[allow(unsafe_code)]
    pub(crate) unsafe fn retire_execution(&mut self) -> Result<(), Error> {
        match self {
            #[cfg(not(target_os = "linux"))]
            Self::Unavailable(never, ..) => match *never {},
            #[cfg(target_os = "linux")]
            // SAFETY: The caller permanently stopped all producers.
            Self::LinuxKfd(queue) => unsafe { queue.retire_execution() },
            #[cfg(test)]
            // SAFETY: The caller permanently stopped all producers.
            Self::Test(queue) => unsafe { queue.retire_execution() },
        }
    }

    #[allow(unsafe_code)]
    pub(crate) unsafe fn set_dispatch_timestamps(&self, enabled: bool) -> Result<(), Error> {
        match self {
            #[cfg(not(target_os = "linux"))]
            Self::Unavailable(never, ..) => match *never {},
            #[cfg(target_os = "linux")]
            // SAFETY: The caller joined all work and serialized reconfiguration.
            Self::LinuxKfd(queue) => unsafe { queue.set_dispatch_timestamps(enabled) },
            #[cfg(test)]
            // SAFETY: The caller joined all work and serialized reconfiguration.
            Self::Test(queue) => unsafe { queue.set_dispatch_timestamps(enabled) },
        }
    }

    pub(crate) fn set_priority(&mut self, priority: QueuePriority) -> Result<(), Error> {
        match self {
            #[cfg(not(target_os = "linux"))]
            Self::Unavailable(never, ..) => match *never {},
            #[cfg(target_os = "linux")]
            Self::LinuxKfd(queue) => queue.set_priority(priority),
            #[cfg(test)]
            Self::Test(queue) => queue.set_priority(priority),
        }
    }

    pub(crate) fn set_cu_mask(&mut self, mask: &[u32]) -> Result<(), Error> {
        match self {
            #[cfg(not(target_os = "linux"))]
            Self::Unavailable(never, ..) => match *never {},
            #[cfg(target_os = "linux")]
            Self::LinuxKfd(queue) => queue.set_cu_mask(mask),
            #[cfg(test)]
            Self::Test(queue) => queue.set_cu_mask(mask),
        }
    }

    /// # Safety
    /// The command processor has stopped the queue and scratch remains live.
    #[allow(unsafe_code)]
    pub(crate) unsafe fn set_scratch(
        &mut self,
        scratch: Option<QueueScratch>,
    ) -> Result<(), Error> {
        match self {
            #[cfg(not(target_os = "linux"))]
            Self::Unavailable(never, ..) => match *never {},
            // SAFETY: The caller preserves the stopped queue and backing.
            #[cfg(target_os = "linux")]
            Self::LinuxKfd(queue) => unsafe { queue.set_scratch(scratch) },
            #[cfg(test)]
            // SAFETY: The caller preserves the stopped queue and backing.
            Self::Test(queue) => unsafe { queue.set_scratch(scratch) },
        }
    }

    pub(crate) fn enable_async_scratch(&mut self) -> Result<(), Error> {
        match self {
            #[cfg(not(target_os = "linux"))]
            Self::Unavailable(never, ..) => match *never {},
            #[cfg(target_os = "linux")]
            Self::LinuxKfd(queue) => queue.enable_async_scratch(),
            #[cfg(test)]
            Self::Test(queue) => queue.enable_async_scratch(),
        }
    }

    #[allow(unsafe_code)]
    pub(crate) unsafe fn enable_scratch_service(
        &mut self,
        event: Option<(u64, u32)>,
    ) -> Result<usize, Error> {
        match self {
            #[cfg(not(target_os = "linux"))]
            Self::Unavailable(never, ..) => match *never {},
            #[cfg(target_os = "linux")]
            // SAFETY: The caller retains the event and excludes publication.
            Self::LinuxKfd(queue) => unsafe { queue.enable_scratch_service(event) },
            #[cfg(test)]
            // SAFETY: The same contract applies to test transports.
            Self::Test(queue) => unsafe { queue.enable_scratch_service(event) },
        }
    }

    #[allow(unsafe_code)]
    pub(crate) unsafe fn update_serviced_scratch(
        &self,
        scratch: Option<QueueScratch>,
    ) -> Result<(), Error> {
        match self {
            #[cfg(not(target_os = "linux"))]
            Self::Unavailable(never, ..) => match *never {},
            #[cfg(target_os = "linux")]
            // SAFETY: The caller serializes service and preserves backing.
            Self::LinuxKfd(queue) => unsafe { queue.update_serviced_scratch(scratch) },
            #[cfg(test)]
            // SAFETY: The same contract applies to test transports.
            Self::Test(queue) => unsafe { queue.update_serviced_scratch(scratch) },
        }
    }

    pub(crate) fn reclaim_scratch(
        &mut self,
        cancel: &std::sync::atomic::AtomicBool,
    ) -> Result<(), Error> {
        match self {
            #[cfg(not(target_os = "linux"))]
            Self::Unavailable(never, ..) => match *never {},
            #[cfg(target_os = "linux")]
            Self::LinuxKfd(queue) => queue.reclaim_scratch(cancel),
            #[cfg(test)]
            Self::Test(queue) => queue.reclaim_scratch(cancel),
        }
    }

    pub(crate) fn check(&self) -> Result<(), Error> {
        match self {
            #[cfg(not(target_os = "linux"))]
            Self::Unavailable(never, ..) => match *never {},
            #[cfg(target_os = "linux")]
            Self::LinuxKfd(queue) => queue.check(),
            #[cfg(test)]
            Self::Test(queue) => queue.check(),
        }
    }

    /// # Safety
    /// The caller has retired producers and transport mappings.
    #[allow(unsafe_code)]
    pub(crate) unsafe fn destroy(&mut self) -> Result<(), Error> {
        match self {
            #[cfg(not(target_os = "linux"))]
            Self::Unavailable(never, ..) => match *never {},
            // SAFETY: The caller has retired all queue reachability.
            #[cfg(target_os = "linux")]
            Self::LinuxKfd(queue) => unsafe { queue.destroy() },
            #[cfg(test)]
            // SAFETY: The caller has retired all queue reachability.
            Self::Test(queue) => unsafe { queue.destroy() },
        }
    }

    /// # Safety
    /// The caller has retired producers and transport mappings. The callback
    /// releases external dependencies only after native queue retirement.
    #[allow(unsafe_code)]
    pub(crate) unsafe fn destroy_with_retained_transport(
        &mut self,
        callback: &mut dyn FnMut(),
    ) -> Result<(), Error> {
        match self {
            #[cfg(not(target_os = "linux"))]
            Self::Unavailable(never, ..) => match *never {},
            // SAFETY: The caller preserves both retirement obligations.
            #[cfg(target_os = "linux")]
            Self::LinuxKfd(queue) => unsafe { queue.destroy_with_retained_transport(callback) },
            #[cfg(test)]
            // SAFETY: The caller preserves both retirement obligations.
            Self::Test(queue) => unsafe { queue.destroy_with_retained_transport(callback) },
        }
    }
}

/// Driver-selected owner of a kernel-mediated GPU queue.
pub(crate) enum KernelQueueState {
    #[cfg(not(target_os = "linux"))]
    Unavailable(std::convert::Infallible),
    /// Driver-mediated queue owned by the Linux KFD backend.
    #[cfg(target_os = "linux")]
    LinuxKfd(DriverKernelQueue<KfdDriver, KfdKernelQueue>),
}

/// Driver-selected owner of one native PC sampling registration.
pub(crate) enum PcSamplingState {
    #[cfg(not(target_os = "linux"))]
    Unavailable(std::convert::Infallible),
    /// Registration owned by the Linux KFD backend.
    #[cfg(target_os = "linux")]
    LinuxKfd(DriverPcSampling<KfdDriver, KfdPcSampling>),
}

impl PcSamplingState {
    pub(crate) fn start(&mut self) -> Result<(), Error> {
        match self {
            #[cfg(not(target_os = "linux"))]
            Self::Unavailable(never, ..) => match *never {},
            #[cfg(target_os = "linux")]
            Self::LinuxKfd(session) => session.start(),
        }
    }

    pub(crate) fn stop(&mut self) -> Result<(), Error> {
        match self {
            #[cfg(not(target_os = "linux"))]
            Self::Unavailable(never, ..) => match *never {},
            #[cfg(target_os = "linux")]
            Self::LinuxKfd(session) => session.stop(),
        }
    }

    pub(crate) fn destroy(&mut self) -> Result<(), Error> {
        match self {
            #[cfg(not(target_os = "linux"))]
            Self::Unavailable(never, ..) => match *never {},
            #[cfg(target_os = "linux")]
            Self::LinuxKfd(session) => session.destroy(),
        }
    }

    pub(crate) fn relinquish_adopted(&mut self) -> Result<(), Error> {
        match self {
            #[cfg(not(target_os = "linux"))]
            Self::Unavailable(never, ..) => match *never {},
            #[cfg(target_os = "linux")]
            Self::LinuxKfd(session) => session.relinquish_adopted(),
        }
    }
}

impl KernelQueueState {
    /// # Safety
    /// Command storage remains reachable until native retirement is proved.
    #[allow(unsafe_code)]
    pub(crate) unsafe fn submit(&self, command: KernelCommand) -> Result<u64, Error> {
        match self {
            #[cfg(not(target_os = "linux"))]
            Self::Unavailable(never, ..) => match *never {},
            // SAFETY: The caller preserves the command backing.
            #[cfg(target_os = "linux")]
            Self::LinuxKfd(queue) => unsafe { queue.submit(command) },
        }
    }

    pub(crate) fn status(&self) -> KernelQueueStatus {
        match self {
            #[cfg(not(target_os = "linux"))]
            Self::Unavailable(never, ..) => match *never {},
            #[cfg(target_os = "linux")]
            Self::LinuxKfd(queue) => queue.status(),
        }
    }

    pub(crate) fn refresh_status(&self) -> Result<KernelQueueStatus, Error> {
        match self {
            #[cfg(not(target_os = "linux"))]
            Self::Unavailable(never, ..) => match *never {},
            #[cfg(target_os = "linux")]
            Self::LinuxKfd(queue) => queue.refresh_status(),
        }
    }

    pub(crate) fn wait(
        &self,
        submission: u64,
        timeout_nanoseconds: u64,
        poll_duration_nanoseconds: u64,
    ) -> Result<KernelQueueWait, Error> {
        match self {
            #[cfg(not(target_os = "linux"))]
            Self::Unavailable(never, ..) => match *never {},
            #[cfg(target_os = "linux")]
            Self::LinuxKfd(queue) => {
                queue.wait(submission, timeout_nanoseconds, poll_duration_nanoseconds)
            }
        }
    }

    pub(crate) fn destroy(&mut self) -> Result<(), Error> {
        match self {
            #[cfg(not(target_os = "linux"))]
            Self::Unavailable(never, ..) => match *never {},
            #[cfg(target_os = "linux")]
            Self::LinuxKfd(queue) => queue.destroy(),
        }
    }
}

impl GpuDriverRef<'_> {
    /// # Safety
    /// Every GPU address in the request remains backed through queue teardown.
    #[allow(unsafe_code)]
    pub(crate) unsafe fn create_queue(&self, desc: QueueRequest) -> Result<QueueState, Error> {
        let _operation = self.admit()?;
        match self {
            #[cfg(not(target_os = "linux"))]
            Self::Unavailable(never, ..) => match *never {},
            #[cfg(target_os = "linux")]
            Self::LinuxKfd { driver, state } => {
                // SAFETY: The caller preserves every request address.
                let inner = unsafe { driver.create_user_queue(state, desc) }?;
                Ok(QueueState::LinuxKfd(DriverQueue::new(
                    (*driver).clone(),
                    inner,
                    desc,
                )?))
            }
            #[cfg(test)]
            Self::Test { driver, state } => {
                let inner = driver.create_user_queue(state, desc)?;
                Ok(QueueState::Test(DriverQueue::new(
                    (*driver).clone(),
                    inner,
                    desc,
                )?))
            }
        }
    }

    pub(crate) fn create_kernel_queue(
        &self,
        format: KernelQueueFormat,
    ) -> Result<KernelQueueState, Error> {
        let _operation = self.admit()?;
        match self {
            #[cfg(not(target_os = "linux"))]
            Self::Unavailable(never, ..) => match *never {},
            #[cfg(target_os = "linux")]
            Self::LinuxKfd { driver, state } => {
                let inner = driver.create_kernel_queue(state, format)?;
                Ok(KernelQueueState::LinuxKfd(DriverKernelQueue::new(
                    (*driver).clone(),
                    inner,
                )))
            }
            #[cfg(test)]
            Self::Test { .. } => Err(super::instance::unsupported_test_gpu()),
        }
    }

    pub(crate) fn create_pc_sampling(
        &self,
        request: PcSamplingRequest,
    ) -> Result<PcSamplingState, Error> {
        let _operation = self.admit()?;
        match self {
            #[cfg(not(target_os = "linux"))]
            Self::Unavailable(never, ..) => match *never {},
            #[cfg(target_os = "linux")]
            Self::LinuxKfd { driver, state } => {
                let inner = driver.create_pc_sampling(state, request)?;
                Ok(PcSamplingState::LinuxKfd(DriverPcSampling::new(
                    (*driver).clone(),
                    inner,
                )))
            }
            #[cfg(test)]
            Self::Test { .. } => Err(super::instance::unsupported_test_gpu()),
        }
    }
}
