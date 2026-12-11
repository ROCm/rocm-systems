// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

//! Concrete KFD queue ownership. Every ring and pointer page is a separate BO:
//! `CREATE_QUEUE` checks their GPU mapping extents, so suballocating from a larger
//! mapping would violate the kernel contract. Compute queues also retain EOP
//! and context-save storage; the process/device VM retains its doorbell slice.

use super::target::KfdTargetProfile;
use crate::memory::storage::TryPush;
use crate::memory::storage::{Owned, Shared};
use std::io;
use std::mem::{offset_of, size_of};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering, fence};

use super::memory::{BufferKind, DeviceVm, KfdAllocation};
use super::{connection, drm, errno, error, native_error, os_memory, sysfs, uapi};
use crate::device::gpu::queue::{
    AqlControlLayout, AqlControlRegion, AqlQueueHeader, MAX_PRIVATE_SEGMENT_BYTES,
    QueueAccessWidth, QueueErrorEvent, QueueParameters, QueuePriority, QueueProducerMode,
    QueueRequest, QueueRingMemory, QueueScratch, QueueTransport, SdmaEngineSelection,
    serviced_scratch_lanes,
};
use crate::memory::AllocationDesc;
use crate::memory::DeviceAccess;
use crate::session::DriverContextLifetime;
use crate::topology::{GpuScratchEncoding, GpuTargetProfile};

use crate::{Error, ErrorKind};

const DOORBELL_SLICE: usize = 8192;
const PM4_RING_SIZE: u32 = 4096;
const PM4_READ_OFFSET: usize = 0;
const SDMA_READ_OFFSET: usize = 0;
const SDMA_WRITE_OFFSET: usize = 8;
const CWSR_ALIGNMENT: usize = 2 * 1024 * 1024;
const SCRATCH_ALIGNMENT: u64 = 256;
const GFX9_SCRATCH_ALIGNMENT: u64 = 1024;
const GFX9_SCRATCH_RESOURCE_WORD3: u32 =
    4 | (5 << 3) | (6 << 6) | (7 << 9) | (4 << 12) | (4 << 15) | (1 << 19) | (3 << 21) | (1 << 23);
const GFX10_SCRATCH_RESOURCE_WORD3: u32 = GFX12_SCRATCH_RESOURCE_WORD3 | (1 << 24);
const GFX12_SCRATCH_RESOURCE_WORD3: u32 =
    4 | (5 << 3) | (6 << 6) | (7 << 9) | (0x14 << 12) | (1 << 23) | (2 << 28);
/// A progress query cannot wait indefinitely for a busy producer to pause.
/// Destruction calls this only after producers stop, so exhaustion is retryable.
const MAX_WRAPPING_INDEX_SAMPLES: usize = 64;

/// Expand a ring-relative native read index into one stable producer window.
/// Sampling the write index on both sides of the read rejects a concurrent
/// wrap that would otherwise choose the wrong lap. Exact expansion requires
/// less than one ring between publication and native read-index writeback,
/// even if a completion marker independently proves consumption.
fn sample_wrapping_indices(
    read_mask: u64,
    mut load_write: impl FnMut() -> u64,
    mut load_read: impl FnMut() -> u64,
) -> io::Result<(u64, u64)> {
    for _ in 0..MAX_WRAPPING_INDEX_SAMPLES {
        let first_write = load_write();
        let native_read = load_read();
        let second_write = load_write();
        if first_write == second_write {
            let consumed =
                first_write.wrapping_sub(first_write.wrapping_sub(native_read) & read_mask);
            return Ok((consumed, first_write));
        }
        std::hint::spin_loop();
    }
    Err(io::Error::from(io::ErrorKind::WouldBlock))
}

const AQL_CONTROL_SIZE: usize = size_of::<AqlControlLayout>();
// Keep the native 64-byte AMD user signal and the exception word beyond the
// complete descriptor, including V2's per-XCC scratch bookkeeping.
const AQL_INACTIVE_SIGNAL: usize = AQL_CONTROL_SIZE;
const AQL_INACTIVE_VALUE: usize = AQL_INACTIVE_SIGNAL + 8;
const AQL_ERROR_PAYLOAD: usize = AQL_INACTIVE_SIGNAL + 64;
const AQL_CONTROL_EXTENT: usize = AQL_ERROR_PAYLOAD + 8;
const AQL_WRITE_OFFSET: usize = offset_of!(AqlControlLayout, write_dispatch_id);
const AQL_READ_OFFSET: usize = offset_of!(AqlControlLayout, read_dispatch_id);
const AQL_DISPATCH_TIMESTAMPS: u32 = 1 << 3;

const _: () = assert!(size_of::<AqlQueueHeader>() == 40);
const _: () = assert!(AQL_CONTROL_SIZE == 2304);
const _: () = assert!(AQL_WRITE_OFFSET == 56);
const _: () = assert!(AQL_READ_OFFSET == 128);

fn firmware_error(reason: u64) -> Error {
    let Ok(code) = u32::try_from(reason) else {
        return error(ErrorKind::Internal, "invalid native queue failure code");
    };
    Error::DriverOperation {
        kind: ErrorKind::Driver,
        operation: "GPU queue execution",
        status: crate::NativeStatus {
            domain: crate::NativeStatusDomain::Firmware,
            code,
        },
    }
}

/// KFD has one doorbell VMA per device/process. Repeated discovery and concurrent
/// creation therefore share this mapping through the exact acquired `DeviceVm`.
/// A device-producer request upgrades that retained CPU mapping with a KFD
/// doorbell BO at the same VA and maps it into the owning GPU VM.
#[derive(Default)]
pub(super) struct Doorbells {
    /// Process mapping shared across queue creation and peer access.
    mapping: Mutex<Option<DoorbellMapping>>,
}

/// Process doorbell mapping and optional GPU-visible backing.
struct DoorbellMapping {
    /// Reserved CPU range holding the native doorbell page.
    storage: Option<os_memory::Reservation>,
    /// Native doorbell slice offset within the device aperture.
    offset: u64,
    /// KFD GPU ID that supplied this mapping.
    gpu_id: u32,
    /// Optional BO used when a GPU producer needs doorbell access.
    handle: Option<u64>,
    /// Progress of mapping that BO into the owning GPU VM.
    gpu_mapping: DoorbellGpuMapping,
    /// Other GPU VMs that can reach the shared doorbell backing.
    peers: Vec<DoorbellPeer>,
    /// An operation may have completed despite reporting an error.
    uncertain: bool,
}

/// Peer VM retaining its device-visible mapping of shared doorbell storage.
struct DoorbellPeer {
    /// Peer VM that can reach the shared doorbell allocation.
    vm: Shared<DeviceVm>,
    /// Mapping phase retained through partial failure.
    gpu_mapping: DoorbellGpuMapping,
    /// Native mapping result cannot be safely replayed.
    uncertain: bool,
}

/// Native GPU mapping progress of shared doorbell backing.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum DoorbellGpuMapping {
    /// GPU mapping has not begun.
    Unmapped,
    /// Mapping changed the given number of native entries.
    Mapping(u32),
    /// GPU mapping and synchronization completed.
    Mapped,
    /// Unmapping changed the given number of native entries.
    Unmapping(u32),
}

/// CPU and optional GPU addresses for one allocated doorbell slot.
#[derive(Clone, Copy)]
struct DoorbellAddresses {
    /// CPU MMIO address used by host producers.
    host: usize,
    /// GPU address used by a qualified device producer.
    device: Option<u64>,
}

fn doorbell_error(operation: &'static str, source: std::io::Error) -> Error {
    if matches!(
        source.raw_os_error(),
        Some(errno::EINVAL | errno::ENOTTY | errno::EOPNOTSUPP)
    ) {
        Error::NativeOperation {
            kind: ErrorKind::Unsupported,
            operation,
            source,
        }
    } else {
        native_error(operation, source)
    }
}

impl DoorbellPeer {
    fn transfer(&mut self, handle: u64, map: bool) -> Result<(), Error> {
        let (DoorbellGpuMapping::Mapping(completed) | DoorbellGpuMapping::Unmapping(completed)) =
            &mut self.gpu_mapping
        else {
            return Err(error(
                ErrorKind::Internal,
                "peer doorbell mapping has an invalid transfer state",
            ));
        };
        let result = self
            .vm
            .kfd()
            .transfer(handle, &[self.vm.gpu_id], completed, map);
        if result.as_ref().err().is_some_and(|source| {
            source.kind() == std::io::ErrorKind::InvalidData
                || source.raw_os_error() == Some(errno::EFAULT)
        }) {
            self.uncertain = true;
        }
        result.map_err(|source| {
            doorbell_error(
                if map {
                    "AMDKFD_IOC_MAP_MEMORY_TO_GPU for peer doorbells"
                } else {
                    "AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU for peer doorbells"
                },
                source,
            )
        })
    }

    fn enable(&mut self, handle: u64) -> Result<(), Error> {
        if self.uncertain {
            return Err(error(
                ErrorKind::DriverContract,
                "peer doorbell mapping outcome is uncertain",
            ));
        }
        if matches!(self.gpu_mapping, DoorbellGpuMapping::Mapped) {
            return Ok(());
        }
        if !matches!(self.gpu_mapping, DoorbellGpuMapping::Mapping(_)) {
            return Err(error(
                ErrorKind::DriverContract,
                "peer doorbell mapping cleanup is incomplete",
            ));
        }
        self.transfer(handle, true)?;
        self.gpu_mapping = DoorbellGpuMapping::Mapped;
        self.vm.check()
    }

    fn close(&mut self, handle: u64) -> Result<(), Error> {
        if self.uncertain {
            return Err(error(
                ErrorKind::DriverContract,
                "peer doorbell mapping outcome is uncertain",
            ));
        }
        match self.gpu_mapping {
            DoorbellGpuMapping::Mapping(0) => {
                self.gpu_mapping = DoorbellGpuMapping::Unmapped;
            }
            DoorbellGpuMapping::Mapping(1) | DoorbellGpuMapping::Mapped => {
                self.gpu_mapping = DoorbellGpuMapping::Unmapping(0);
            }
            DoorbellGpuMapping::Mapping(_) => {
                self.uncertain = true;
                return Err(error(
                    ErrorKind::DriverContract,
                    "peer doorbell mapping returned an invalid completion count",
                ));
            }
            DoorbellGpuMapping::Unmapped | DoorbellGpuMapping::Unmapping(_) => {}
        }
        if matches!(self.gpu_mapping, DoorbellGpuMapping::Unmapping(_)) {
            self.transfer(handle, false)?;
            self.gpu_mapping = DoorbellGpuMapping::Unmapped;
        }
        Ok(())
    }
}

impl DoorbellMapping {
    fn address(&self) -> Result<usize, Error> {
        self.storage
            .as_ref()
            .map(os_memory::Reservation::address)
            .ok_or_else(|| error(ErrorKind::Internal, "doorbell mapping has no storage"))
    }

    fn transfer(&mut self, kfd: &connection::Kfd, map: bool) -> Result<(), Error> {
        let handle = self
            .handle
            .ok_or_else(|| error(ErrorKind::Internal, "doorbell mapping has no handle"))?;
        let (DoorbellGpuMapping::Mapping(completed) | DoorbellGpuMapping::Unmapping(completed)) =
            &mut self.gpu_mapping
        else {
            return Err(error(
                ErrorKind::Internal,
                "doorbell mapping has an invalid transfer state",
            ));
        };
        let result = kfd.transfer(handle, &[self.gpu_id], completed, map);
        if result.as_ref().err().is_some_and(|source| {
            source.kind() == std::io::ErrorKind::InvalidData
                || source.raw_os_error() == Some(errno::EFAULT)
        }) {
            self.uncertain = true;
        }
        result.map_err(|source| {
            doorbell_error(
                if map {
                    "AMDKFD_IOC_MAP_MEMORY_TO_GPU for doorbells"
                } else {
                    "AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU for doorbells"
                },
                source,
            )
        })
    }

    fn rollback_device(&mut self, kfd: &connection::Kfd) -> Result<(), Error> {
        if self.uncertain {
            return Err(error(
                ErrorKind::DriverContract,
                "doorbell GPU mapping outcome is uncertain",
            ));
        }
        match self.gpu_mapping {
            DoorbellGpuMapping::Mapping(0) => {
                self.gpu_mapping = DoorbellGpuMapping::Unmapped;
            }
            DoorbellGpuMapping::Mapping(1) | DoorbellGpuMapping::Mapped => {
                self.gpu_mapping = DoorbellGpuMapping::Unmapping(0);
            }
            DoorbellGpuMapping::Mapping(_) => {
                self.uncertain = true;
                return Err(error(
                    ErrorKind::DriverContract,
                    "doorbell mapping returned an invalid completion count",
                ));
            }
            DoorbellGpuMapping::Unmapped | DoorbellGpuMapping::Unmapping(_) => {}
        }
        if matches!(self.gpu_mapping, DoorbellGpuMapping::Unmapping(_)) {
            self.transfer(kfd, false)?;
            self.gpu_mapping = DoorbellGpuMapping::Unmapped;
        }
        if let Some(handle) = self.handle {
            kfd.free(handle)
                .map_err(|source| native_error("KFD doorbell BO free", source))?;
            self.handle = None;
        }
        Ok(())
    }

    fn enable_device(&mut self, vm: &DeviceVm) -> Result<u64, Error> {
        if self.uncertain {
            return Err(error(
                ErrorKind::DriverContract,
                "doorbell GPU mapping outcome is uncertain",
            ));
        }
        if matches!(self.gpu_mapping, DoorbellGpuMapping::Mapped) {
            return Ok(self.address()? as u64);
        }
        if matches!(self.gpu_mapping, DoorbellGpuMapping::Mapping(_)) {
            self.transfer(vm.kfd(), true)?;
            self.gpu_mapping = DoorbellGpuMapping::Mapped;
            return Ok(self.address()? as u64);
        }
        if self.handle.is_some() || !matches!(self.gpu_mapping, DoorbellGpuMapping::Unmapped) {
            return Err(error(
                ErrorKind::DriverContract,
                "doorbell GPU mapping cleanup is incomplete",
            ));
        }
        let mut args = uapi::AllocMemory {
            va: self.address()? as u64,
            size: DOORBELL_SLICE as u64,
            gpu_id: vm.gpu_id,
            flags: uapi::DOORBELL | uapi::WRITABLE | uapi::COHERENT | uapi::NO_SUBSTITUTE,
            ..uapi::AllocMemory::default()
        };
        let result = vm.kfd().allocate_doorbells(&mut args);
        self.handle = (args.handle != 0).then_some(args.handle);
        self.uncertain = result
            .as_ref()
            .err()
            .is_some_and(|source| source.raw_os_error() == Some(errno::EFAULT));
        if let Err(source) = result {
            let failure = doorbell_error("KFD doorbell BO allocation", source);
            if !self.uncertain {
                self.rollback_device(vm.kfd())?;
            }
            return Err(failure);
        }
        if self.handle.is_none() {
            self.uncertain = true;
            return Err(error(
                ErrorKind::DriverContract,
                "KFD doorbell allocation succeeded without a handle",
            ));
        }
        self.gpu_mapping = DoorbellGpuMapping::Mapping(0);
        if let Err(failure) = self.transfer(vm.kfd(), true) {
            if !self.uncertain {
                self.rollback_device(vm.kfd())?;
            }
            return Err(failure);
        }
        self.gpu_mapping = DoorbellGpuMapping::Mapped;
        vm.check()?;
        Ok(self.address()? as u64)
    }

    fn enable_peer(
        &mut self,
        owner: &Shared<DeviceVm>,
        peer: Shared<DeviceVm>,
    ) -> Result<u64, Error> {
        if Shared::ptr_eq(owner, &peer) {
            return self.enable_device(owner);
        }
        if !owner.shares_kfd(&peer) {
            return Err(error(
                ErrorKind::InvalidArgument,
                "queue producer must share one KFD session",
            ));
        }
        let address = self.address()? as u64;
        let size = self
            .storage
            .as_ref()
            .ok_or_else(|| error(ErrorKind::Internal, "doorbell mapping has no storage"))?
            .usable_size() as u64;
        let end = address
            .checked_add(size.saturating_sub(1))
            .ok_or_else(|| error(ErrorKind::Internal, "doorbell address overflow"))?;
        let (base, limit) = peer.address_range();
        if address < base || end > limit {
            return Err(error(
                ErrorKind::Unsupported,
                "doorbell mapping is outside the producer GPU address range",
            ));
        }
        let handle = self
            .handle
            .ok_or_else(|| error(ErrorKind::Unsupported, "device doorbell mapping is absent"))?;
        if let Some(existing) = self
            .peers
            .iter_mut()
            .find(|existing| Shared::ptr_eq(&existing.vm, &peer))
        {
            existing.enable(handle)?;
            return Ok(address);
        }
        self.peers.try_reserve(1)?;
        self.peers.try_push(DoorbellPeer {
            vm: peer,
            gpu_mapping: DoorbellGpuMapping::Mapping(0),
            uncertain: false,
        })?;
        let index = self.peers.len() - 1;
        if let Err(failure) = self.peers[index].enable(handle) {
            if !self.peers[index].uncertain {
                self.peers[index].close(handle)?;
                let _ = self.peers.pop();
            }
            return Err(failure);
        }
        Ok(address)
    }

    fn close_peers(&mut self) -> Result<(), Error> {
        if let Some(handle) = self.handle {
            while let Some(peer) = self.peers.last_mut() {
                peer.close(handle)?;
                self.peers.pop();
            }
        }
        Ok(())
    }

    fn close(&mut self, kfd: &connection::Kfd) -> Result<(), Error> {
        self.close_peers()?;
        self.rollback_device(kfd)?;
        if let Some(storage) = &mut self.storage {
            storage
                .release()
                .map_err(|source| native_error("doorbell munmap", source))?;
        }
        self.storage = None;
        Ok(())
    }
}

impl Drop for DoorbellMapping {
    fn drop(&mut self) {
        if self.handle.is_some()
            || !matches!(self.gpu_mapping, DoorbellGpuMapping::Unmapped)
            || self.uncertain
        {
            if let Some(storage) = self.storage.take() {
                std::mem::forget(storage);
            }
            for peer in &self.peers {
                if peer.uncertain || !matches!(peer.gpu_mapping, DoorbellGpuMapping::Unmapped) {
                    std::mem::forget(peer.vm.clone());
                }
            }
        }
    }
}

impl Doorbells {
    /// The session exclusively owns the driver and has stopped admission.
    /// Its VM bindings can still retain one another through peer doorbells.
    /// Account for these exact references before unmapping any peer, so an
    /// abandoned queue or allocation still prevents teardown.
    pub(super) fn retire_session_peers(devices: &[Shared<DeviceVm>]) -> Result<(), Error> {
        if devices.iter().all(|vm| Shared::strong_count(vm) == 1) {
            return Ok(());
        }
        for target in devices {
            let mut internal = 1; // The registry owns one reference.
            for source in devices {
                let mapping = source.doorbells.mapping.lock().map_err(|_| {
                    error(ErrorKind::Internal, "doorbell mapping lock was poisoned")
                })?;
                if mapping.as_ref().is_some_and(|mapping| {
                    mapping
                        .peers
                        .iter()
                        .any(|peer| Shared::ptr_eq(&peer.vm, target))
                }) {
                    internal += 1;
                }
            }
            if Shared::strong_count(target) != internal {
                return Err(error(
                    ErrorKind::DriverContract,
                    "retained native VM dependencies prevent session destruction",
                ));
            }
        }
        // Keep every render VM alive until all peer unmaps succeed, including
        // reciprocal mappings. A failed unmap keeps its owner for retry.
        for vm in devices {
            let mut mapping =
                vm.doorbells.mapping.lock().map_err(|_| {
                    error(ErrorKind::Internal, "doorbell mapping lock was poisoned")
                })?;
            if let Some(mapping) = mapping.as_mut() {
                mapping.close_peers()?;
            }
        }
        Ok(())
    }

    pub(super) fn close(&mut self, kfd: &connection::Kfd) -> Result<(), Error> {
        let mapping = self
            .mapping
            .get_mut()
            .map_err(|_| error(ErrorKind::Internal, "doorbell mapping lock was poisoned"))?;
        if let Some(mapping) = mapping {
            mapping.close(kfd)?;
        }
        *mapping = None;
        Ok(())
    }

    fn addresses(
        &self,
        vm: &DeviceVm,
        offset: u64,
        device: bool,
    ) -> Result<DoorbellAddresses, Error> {
        // A fork child may inherit this lock held by a thread that no longer
        // exists. Check the endpoint before even reading initialization state.
        vm.kfd()
            .check_process()
            .map_err(|source| native_error("KFD doorbell mapping", source))?;
        let within = usize::try_from(offset & (DOORBELL_SLICE as u64 - 1)).map_err(|_| {
            error(
                ErrorKind::DriverContract,
                "doorbell offset exceeds host width",
            )
        })?;
        let base = offset - within as u64;
        if within % 8 != 0 || within + 8 > DOORBELL_SLICE {
            return Err(error(
                ErrorKind::DriverContract,
                "KFD returned an invalid doorbell offset",
            ));
        }
        let mut mapping = self.mapping.lock().map_err(|_| {
            error(
                ErrorKind::Internal,
                "KFD doorbell initialization lock was poisoned",
            )
        })?;
        if mapping.is_none() {
            let storage = vm
                .kfd()
                .map_doorbells(base, DOORBELL_SLICE, vm.address_range())
                .map_err(|source| native_error("KFD doorbell mmap", source))?;
            *mapping = Some(DoorbellMapping {
                storage: Some(storage),
                offset: base,
                gpu_id: vm.gpu_id,
                handle: None,
                gpu_mapping: DoorbellGpuMapping::Unmapped,
                peers: Vec::new(),
                uncertain: false,
            });
        }
        let mapping = mapping.as_mut().ok_or_else(|| {
            error(
                ErrorKind::Internal,
                "KFD doorbell mapping was not published",
            )
        })?;
        if mapping.offset != base {
            return Err(error(
                ErrorKind::DriverContract,
                "KFD changed a retained doorbell slice",
            ));
        }
        let host = mapping.address()? + within;
        let device = if device {
            Some(
                mapping
                    .enable_device(vm)?
                    .checked_add(within as u64)
                    .ok_or_else(|| error(ErrorKind::Internal, "doorbell address overflow"))?,
            )
        } else {
            None
        };
        Ok(DoorbellAddresses { host, device })
    }

    fn peer_address(
        &self,
        owner: &Shared<DeviceVm>,
        peer: Shared<DeviceVm>,
        offset: u64,
    ) -> Result<u64, Error> {
        owner
            .kfd()
            .check_process()
            .map_err(|source| native_error("KFD peer doorbell mapping", source))?;
        let within = usize::try_from(offset & (DOORBELL_SLICE as u64 - 1)).map_err(|_| {
            error(
                ErrorKind::DriverContract,
                "doorbell offset exceeds host width",
            )
        })?;
        let base = offset - within as u64;
        if within % 8 != 0 || within + 8 > DOORBELL_SLICE {
            return Err(error(
                ErrorKind::DriverContract,
                "KFD returned an invalid doorbell offset",
            ));
        }
        let mut mapping = self.mapping.lock().map_err(|_| {
            error(
                ErrorKind::Internal,
                "KFD doorbell initialization lock was poisoned",
            )
        })?;
        let mapping = mapping.as_mut().ok_or_else(|| {
            error(
                ErrorKind::DriverContract,
                "device doorbell mapping was not created",
            )
        })?;
        if mapping.offset != base {
            return Err(error(
                ErrorKind::DriverContract,
                "KFD changed a retained doorbell slice",
            ));
        }
        mapping
            .enable_peer(owner, peer)?
            .checked_add(within as u64)
            .ok_or_else(|| error(ErrorKind::Internal, "doorbell address overflow"))
    }
}

/// Computed context-save allocation requirements for a compute queue.
#[derive(Clone, Copy)]
struct ComputeStorage {
    /// Native context-save extent per XCC.
    context_size: u32,
    /// Native control-stack extent.
    control_stack_size: u32,
    /// Additional debug state extent.
    debug_size: u32,
    /// Number of XCCs requiring context storage.
    xcc_count: u32,
    /// Total allocation extent after native alignment.
    total_size: u64,
}

/// Fully validated native queue request used by the acquisition path.
struct Request {
    /// Requested placement of the descriptor and index words.
    control_memory: QueueRingMemory,
    /// Validated ring byte size.
    ring_size: u32,
    /// Requested host or device ring placement.
    ring_memory: QueueRingMemory,
    /// KFD queue type passed to creation.
    queue_type: u32,
    /// Native scheduling priority.
    priority: u32,
    /// Whether another GPU may produce queue packets.
    device_producer: bool,
    /// Compute context storage geometry, when required.
    compute: Option<ComputeStorage>,
    /// AQL control fields, when this is an AQL queue.
    aql: Option<AqlControl>,
    /// PM4 control fields, when this is a PM4 queue.
    pm4: Option<Pm4Control>,
    /// Selected SDMA engine policy, when this is an SDMA queue.
    sdma_target: Option<SdmaTarget>,
}

/// Validated SDMA engine selection and number of available native engines.
#[derive(Clone, Copy)]
struct SdmaTarget {
    /// Default engine or an explicit logical engine index.
    selection: SdmaEngineSelection,
    /// Number of engines available for this queue family.
    count: u32,
}

/// A peer VM's mappings of the queue ring and control/index allocation.
struct QueuePeerMapping {
    /// Peer VM receiving queue ring and control mappings.
    vm: Shared<DeviceVm>,
    /// KFD allocation handles for ring and control backing.
    handles: [u64; 2],
    /// Native mapping phase for each handle.
    mappings: [DoorbellGpuMapping; 2],
    /// Native update outcome cannot be safely replayed.
    uncertain: bool,
}

impl QueuePeerMapping {
    fn new(vm: Shared<DeviceVm>, handles: [u64; 2]) -> Self {
        Self {
            vm,
            handles,
            mappings: [DoorbellGpuMapping::Unmapped; 2],
            uncertain: false,
        }
    }

    fn transfer(&mut self, index: usize, map: bool) -> Result<(), Error> {
        let (DoorbellGpuMapping::Mapping(completed) | DoorbellGpuMapping::Unmapping(completed)) =
            &mut self.mappings[index]
        else {
            return Err(error(
                ErrorKind::Internal,
                "queue peer mapping has an invalid transfer state",
            ));
        };
        let result = self
            .vm
            .kfd()
            .transfer(self.handles[index], &[self.vm.gpu_id], completed, map);
        if result.as_ref().err().is_some_and(|source| {
            source.kind() == std::io::ErrorKind::InvalidData
                || source.raw_os_error() == Some(errno::EFAULT)
        }) {
            self.uncertain = true;
        }
        result.map_err(|source| {
            let operation = if map {
                "AMDKFD_IOC_MAP_MEMORY_TO_GPU for a queue producer"
            } else {
                "AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU for a queue producer"
            };
            if matches!(
                source.raw_os_error(),
                Some(errno::EINVAL | errno::ENOTTY | errno::EOPNOTSUPP)
            ) {
                Error::NativeOperation {
                    kind: ErrorKind::Unsupported,
                    operation,
                    source,
                }
            } else {
                native_error(operation, source)
            }
        })
    }

    fn enable(&mut self) -> Result<(), Error> {
        if self.uncertain {
            return Err(error(
                ErrorKind::DriverContract,
                "queue peer mapping outcome is uncertain",
            ));
        }
        for index in 0..self.mappings.len() {
            match self.mappings[index] {
                DoorbellGpuMapping::Unmapped => {
                    self.mappings[index] = DoorbellGpuMapping::Mapping(0);
                }
                DoorbellGpuMapping::Mapping(_) => {}
                DoorbellGpuMapping::Mapped => continue,
                DoorbellGpuMapping::Unmapping(_) => {
                    return Err(error(
                        ErrorKind::DriverContract,
                        "queue peer mapping cleanup is incomplete",
                    ));
                }
            }
            self.transfer(index, true)?;
            self.mappings[index] = DoorbellGpuMapping::Mapped;
        }
        self.vm.check()
    }

    fn close(&mut self) -> Result<(), Error> {
        if self.uncertain {
            return Err(error(
                ErrorKind::DriverContract,
                "queue peer mapping outcome is uncertain",
            ));
        }
        for index in (0..self.mappings.len()).rev() {
            match self.mappings[index] {
                DoorbellGpuMapping::Mapping(0) => {
                    self.mappings[index] = DoorbellGpuMapping::Unmapped;
                }
                DoorbellGpuMapping::Mapping(1) | DoorbellGpuMapping::Mapped => {
                    self.mappings[index] = DoorbellGpuMapping::Unmapping(0);
                }
                DoorbellGpuMapping::Mapping(_) => {
                    self.uncertain = true;
                    return Err(error(
                        ErrorKind::DriverContract,
                        "queue peer mapping returned an invalid completion count",
                    ));
                }
                DoorbellGpuMapping::Unmapping(_) => {}
                DoorbellGpuMapping::Unmapped => continue,
            }
            if matches!(self.mappings[index], DoorbellGpuMapping::Unmapping(_)) {
                self.transfer(index, false)?;
                self.mappings[index] = DoorbellGpuMapping::Unmapped;
            }
        }
        Ok(())
    }

    fn is_mapped(&self) -> bool {
        !self.uncertain
            && self
                .mappings
                .iter()
                .all(|mapping| matches!(mapping, DoorbellGpuMapping::Mapped))
    }
}

/// Hardware scratch registers derived from one validated scratch allocation.
#[derive(Clone, Copy)]
struct ScratchControl {
    /// Encoded compute temporary-ring size register.
    tmpring_size: u32,
    /// Hardware scratch resource descriptor words.
    resource: [u32; 4],
    /// GPU address of scratch backing.
    backing_address: u64,
    /// Scratch bytes per 64-lane wave.
    wave64_lane_bytes: u32,
}

/// AQL-specific queue metadata needed for creation and later scratch updates.
#[derive(Clone, Copy)]
struct AqlControl {
    /// Host or device packet producer mode.
    producer_mode: QueueProducerMode,
    /// Whether the queue supports global work synchronization.
    global_work_sync: bool,
    /// Shader and queue geometry used for control-page fields.
    properties: sysfs::KfdQueueProperties,
    /// GPU address of the queue inactive signal, when supplied.
    inactive_signal: Option<u64>,
    /// Native event used for queue error notification.
    error_event: Option<QueueErrorEvent>,
    /// Initial or HSA-managed scratch registers. Caller-serviced queues
    /// update their mapped descriptor directly after publication.
    scratch: Option<ScratchControl>,
    /// Enables recovery through the queue-owned inactive signal only.
    scratch_service: bool,
}

/// PM4-specific control-page offsets and wrapped read-index mask.
#[derive(Clone, Copy)]
struct Pm4Control {
    /// Write-index offset in the shared control page.
    write_offset: usize,
    /// Queue error payload offset in that page.
    error_offset: usize,
    /// Mask used to expand wrapped native read indices.
    read_mask: u64,
}

fn validate_pm4(
    native: &sysfs::KfdNode,
    desc: QueueRequest,
    ring_size: u32,
) -> Result<Pm4Control, Error> {
    if desc.device_producer {
        return Err(error(
            ErrorKind::Unsupported,
            "native PM4 is qualified only for a host producer",
        ));
    }
    if desc.priority != QueuePriority::Normal {
        return Err(error(
            ErrorKind::Unsupported,
            "native PM4 is qualified only at normal priority",
        ));
    }
    if ring_size != PM4_RING_SIZE {
        return Err(error(
            ErrorKind::Unsupported,
            "native PM4 requires a 4096-byte ring",
        ));
    }
    pm4_control(native).ok_or_else(|| {
        error(
            ErrorKind::Unsupported,
            "native PM4 context is not qualified",
        )
    })
}

fn validate_aql(
    properties: sysfs::KfdQueueProperties,
    desc: QueueRequest,
) -> Result<AqlControl, Error> {
    let QueueParameters::Aql {
        producer_mode,
        global_work_sync,
        inactive_signal,
        error_event,
        scratch,
        ..
    } = desc.parameters
    else {
        return Err(error(
            ErrorKind::InvalidArgument,
            "AQL validation requires AQL queue parameters",
        ));
    };
    if inactive_signal == Some(0) {
        return Err(error(
            ErrorKind::InvalidArgument,
            "AQL inactive signal handle is null",
        ));
    }
    if global_work_sync && properties.gws_count == 0 {
        return Err(error(
            ErrorKind::Unsupported,
            "native GPU does not advertise global work synchronization",
        ));
    }
    if error_event.is_some_and(|event| {
        event.payload_address == 0
            || event.native_event_token == 0
            || event.native_event_token > u64::from(u32::MAX)
    }) {
        return Err(error(
            ErrorKind::InvalidArgument,
            "AQL error event is incomplete",
        ));
    }
    Ok(AqlControl {
        producer_mode,
        global_work_sync,
        properties,
        inactive_signal,
        error_event,
        scratch: validate_scratch(properties, scratch)?,
        scratch_service: false,
    })
}

fn validate_sdma(properties: sysfs::KfdQueueProperties, desc: QueueRequest) -> Result<(), Error> {
    if !properties.sdma_qualified {
        return Err(error(
            ErrorKind::Unsupported,
            "native SDMA packet ABI is not qualified",
        ));
    }
    if desc.priority != QueuePriority::Normal {
        return Err(error(
            ErrorKind::Unsupported,
            "KFD SDMA does not implement this scheduling priority",
        ));
    }
    if properties.sdma_engines == 0 {
        return Err(error(
            ErrorKind::Unsupported,
            "device reports no general-purpose SDMA engines",
        ));
    }
    Ok(())
}

impl Request {
    fn error_offset(&self) -> Option<usize> {
        if let Some(pm4) = self.pm4 {
            Some(pm4.error_offset)
        } else {
            self.aql
                .filter(|aql| aql.inactive_signal.is_none() && aql.error_event.is_none())
                .map(|_| AQL_ERROR_PAYLOAD)
        }
    }

    #[allow(
        clippy::too_many_lines,
        reason = "validate all queue options before acquiring native resources"
    )]
    fn validate(native: &sysfs::KfdNode, desc: QueueRequest) -> Result<Self, Error> {
        let properties = native.queues;
        // These generations share eight-byte doorbells and the pointer
        // protocol. Context and debugger backing use reported wave geometry.
        if native.gpu_id == 0 || !properties.target_profile.supports_aql() {
            return Err(error(
                ErrorKind::Unsupported,
                "KFD queue backing is unsupported on this GPU target",
            ));
        }
        let page = os_memory::page_size()
            .map_err(|source| native_error("queue page size", source))? as u64;
        if page < 4096 {
            return Err(error(
                ErrorKind::Unsupported,
                "KFD queue allocation requires host pages of at least 4 KiB",
            ));
        }
        let ring_size = u32::try_from(desc.ring_size_bytes).map_err(|_| {
            error(
                ErrorKind::InvalidArgument,
                "queue ring exceeds the KFD size field",
            )
        })?;
        if ring_size < 1024 || !ring_size.is_power_of_two() {
            return Err(error(
                ErrorKind::InvalidArgument,
                "KFD ring size must be a power of two of at least 1024 bytes",
            ));
        }
        let (queue_type, aql, pm4) = match desc.parameters {
            QueueParameters::Pm4 | QueueParameters::Pm4Local => {
                (0, None, Some(validate_pm4(native, desc, ring_size)?))
            }
            QueueParameters::Aql { .. } if supports_aql(native) => {
                (2, Some(validate_aql(properties, desc)?), None)
            }
            QueueParameters::Aql { .. } => {
                return Err(error(
                    ErrorKind::Unsupported,
                    "native AQL context is not qualified",
                ));
            }
            QueueParameters::Sdma | QueueParameters::SdmaLocal => {
                validate_sdma(properties, desc)?;
                (1, None, None)
            }
            QueueParameters::SdmaByEngine { .. } => {
                validate_sdma(properties, desc)?;
                (4, None, None)
            }
        };
        let sdma_target = if let QueueParameters::SdmaByEngine { selection, .. } = desc.parameters {
            let count = properties
                .sdma_engines
                .checked_add(properties.sdma_xgmi_engines)
                .ok_or_else(|| error(ErrorKind::InvalidData, "SDMA engine count overflows"))?;
            if matches!(selection, SdmaEngineSelection::Id(id) if id >= count) {
                return Err(error(
                    ErrorKind::InvalidArgument,
                    "selected SDMA engine ID is out of range",
                ));
            }
            Some(SdmaTarget { selection, count })
        } else {
            None
        };
        let compute = if queue_type == 0 || queue_type == 2 {
            Some(compute_storage(properties)?)
        } else {
            None
        };
        let ring_memory = match desc.parameters {
            QueueParameters::Aql { ring_memory, .. }
            | QueueParameters::SdmaByEngine { ring_memory, .. } => ring_memory,
            QueueParameters::Pm4 | QueueParameters::Sdma => QueueRingMemory::System,
            QueueParameters::Pm4Local | QueueParameters::SdmaLocal => {
                QueueRingMemory::HostVisibleLocal
            }
        };
        if ring_memory == QueueRingMemory::HostVisibleLocal
            && native.public_memory_bytes < u64::from(ring_size).div_ceil(page) * page
        {
            return Err(error(
                ErrorKind::Unsupported,
                "host-visible local queue ring is unavailable on this GPU",
            ));
        }
        Ok(Self {
            control_memory: if desc.control_memory == QueueRingMemory::HostVisibleLocal {
                if !native.host_atomics || native.public_memory_bytes < page {
                    return Err(error(
                        ErrorKind::Unsupported,
                        "local queue controls require coherent host atomic access",
                    ));
                }
                desc.control_memory
            } else {
                QueueRingMemory::System
            },
            ring_size,
            ring_memory,
            queue_type,
            device_producer: desc.device_producer,
            compute,
            aql,
            pm4,
            sdma_target,
            priority: match desc.priority {
                QueuePriority::Low => 0,
                QueuePriority::Normal => 7,
                QueuePriority::High => 15,
            },
        })
    }
}

fn scratch_wave_bytes(scratch: QueueScratch, alignment: u64) -> Result<u64, Error> {
    if scratch.maximum_private_segment_byte_length == 0
        || scratch.maximum_private_segment_byte_length > MAX_PRIVATE_SEGMENT_BYTES
        || !matches!(scratch.lanes_per_wave, 32 | 64)
    {
        return Err(error(
            ErrorKind::InvalidArgument,
            "scratch private segment or execution width is invalid",
        ));
    }
    let wave_bytes = u64::from(scratch.lanes_per_wave)
        .checked_mul(u64::from(scratch.maximum_private_segment_byte_length))
        .ok_or_else(|| error(ErrorKind::InvalidArgument, "scratch wave size overflows"))?;
    if wave_bytes % alignment != 0 {
        return Err(error(
            ErrorKind::InvalidArgument,
            "scratch private segment does not meet wave alignment",
        ));
    }
    Ok(wave_bytes)
}

#[allow(
    clippy::too_many_lines,
    reason = "target scratch geometry and register encoding share one checked path"
)]
fn validate_scratch(
    properties: sysfs::KfdQueueProperties,
    scratch: Option<QueueScratch>,
) -> Result<Option<ScratchControl>, Error> {
    let Some(scratch) = scratch else {
        return Ok(None);
    };
    let encoding = properties
        .target_profile
        .scratch_encoding(properties.wavefront_size);
    let (alignment, wave_size_limit, waves_per_engine, swizzle, resource_word3) = match encoding {
        Some(GpuScratchEncoding::Gfx9) => (
            GFX9_SCRATCH_ALIGNMENT,
            0x1fff,
            false,
            1 << 31,
            GFX9_SCRATCH_RESOURCE_WORD3,
        ),
        Some(GpuScratchEncoding::Gfx10) => (
            GFX9_SCRATCH_ALIGNMENT,
            0x1fff,
            false,
            1 << 31,
            GFX10_SCRATCH_RESOURCE_WORD3,
        ),
        Some(GpuScratchEncoding::Gfx11) => (
            SCRATCH_ALIGNMENT,
            0x7fff,
            true,
            1 << 30,
            GFX12_SCRATCH_RESOURCE_WORD3,
        ),
        Some(GpuScratchEncoding::Gfx12) => (
            SCRATCH_ALIGNMENT,
            0x3_ffff,
            true,
            1 << 30,
            GFX12_SCRATCH_RESOURCE_WORD3,
        ),
        None => {
            return Err(error(
                ErrorKind::Unsupported,
                "fixed AQL scratch requires an implemented target encoding",
            ));
        }
    };
    if encoding == Some(GpuScratchEncoding::Gfx9) && scratch.lanes_per_wave != 64 {
        return Err(error(
            ErrorKind::InvalidArgument,
            "GFX9 scratch requires wave64 execution",
        ));
    }
    if properties.xcc_count == 0 {
        return Err(error(
            ErrorKind::Unsupported,
            "fixed AQL scratch requires nonzero XCC geometry",
        ));
    }
    if scratch.device_address % alignment != 0
        || scratch.byte_length % alignment != 0
        || scratch.maximum_wave_count == 0
    {
        return Err(error(
            ErrorKind::InvalidArgument,
            "scratch range or limits do not meet target alignment",
        ));
    }
    let wave_bytes = scratch_wave_bytes(scratch, alignment)?;
    let shader_engines = properties
        .shader_engine_count_per_xcc
        .checked_mul(properties.xcc_count)
        .filter(|count| *count != 0)
        .ok_or_else(|| error(ErrorKind::InvalidData, "invalid shader-engine geometry"))?;
    let maximum_waves = properties
        .compute_units
        .div_ceil(shader_engines)
        .checked_mul(shader_engines)
        .and_then(|units| units.checked_mul(properties.maximum_scratch_wave_count_per_compute_unit))
        .ok_or_else(|| error(ErrorKind::InvalidData, "scratch-wave limit overflows"))?;
    if scratch.maximum_wave_count > maximum_waves
        || scratch.maximum_wave_count % shader_engines != 0
    {
        return Err(error(
            ErrorKind::InvalidArgument,
            "scratch wave count exceeds or does not divide target geometry",
        ));
    }
    let wave_units = wave_bytes / alignment;
    let required = wave_units
        .checked_mul(alignment)
        .and_then(|size| size.checked_mul(u64::from(scratch.maximum_wave_count)))
        .ok_or_else(|| error(ErrorKind::InvalidArgument, "scratch extent overflows"))?;
    // Physical storage includes any padded CU slots. On older targets
    // the per-XCC register cannot enable more than the active wave count.
    let encoded_waves = if waves_per_engine {
        scratch.maximum_wave_count / shader_engines
    } else {
        let active =
            properties.compute_units * properties.maximum_scratch_wave_count_per_compute_unit;
        (scratch.maximum_wave_count / properties.xcc_count).min(active)
    };
    if required > scratch.byte_length
        || wave_units > wave_size_limit
        || encoded_waves > 0x0fff
        || (!waves_per_engine && encoded_waves % properties.shader_engine_count_per_xcc != 0)
        || scratch.byte_length / u64::from(properties.xcc_count) > u64::from(u32::MAX)
        || scratch.byte_length % u64::from(properties.xcc_count) != 0
        || scratch.device_address >> 48 != 0
        || scratch
            .device_address
            .checked_add(scratch.byte_length)
            .is_none()
    {
        return Err(error(
            ErrorKind::InvalidArgument,
            "scratch backing cannot represent the requested execution limits",
        ));
    }
    let wave_units = u32::try_from(wave_units).map_err(|_| {
        error(
            ErrorKind::Internal,
            "validated scratch wave size overflowed",
        )
    })?;
    let address_low =
        u32::try_from(scratch.device_address & u64::from(u32::MAX)).map_err(|_| {
            error(
                ErrorKind::Internal,
                "validated scratch address low word overflowed",
            )
        })?;
    let address_high = u32::try_from(scratch.device_address >> 32).map_err(|_| {
        error(
            ErrorKind::Internal,
            "validated scratch address high word overflowed",
        )
    })?;
    let backing_size = u32::try_from(scratch.byte_length / u64::from(properties.xcc_count))
        .map_err(|_| error(ErrorKind::Internal, "validated scratch size overflowed"))?;
    let wave64_lane_bytes = u32::try_from(wave_bytes / 64).map_err(|_| {
        error(
            ErrorKind::Internal,
            "validated scratch lane size overflowed",
        )
    })?;
    Ok(Some(ScratchControl {
        tmpring_size: encoded_waves | (wave_units << 12),
        resource: [
            address_low,
            (address_high & 0xffff) | swizzle,
            backing_size,
            resource_word3,
        ],
        backing_address: scratch.device_address,
        wave64_lane_bytes,
    }))
}

fn put_u32(bytes: &mut [u8], offset: usize, value: u32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_ne_bytes());
}

fn put_u64(bytes: &mut [u8], offset: usize, value: u64) {
    bytes[offset..offset + 8].copy_from_slice(&value.to_ne_bytes());
}

fn put_aql_scratch(bytes: &mut [u8], profile: GpuTargetProfile, scratch: Option<ScratchControl>) {
    let resource = offset_of!(AqlControlLayout, scratch_resource_descriptor);
    match profile {
        GpuTargetProfile::Gfx9 => {
            put_u32(bytes, resource + 4, 1 << 31);
            put_u32(bytes, resource + 12, GFX9_SCRATCH_RESOURCE_WORD3);
        }
        GpuTargetProfile::Gfx10 => {
            put_u32(bytes, resource + 4, 1 << 31);
            put_u32(bytes, resource + 12, GFX10_SCRATCH_RESOURCE_WORD3);
        }
        GpuTargetProfile::Gfx11
        | GpuTargetProfile::Gfx1200
        | GpuTargetProfile::Gfx1201
        | GpuTargetProfile::Gfx1250 => {
            put_u32(bytes, resource + 4, 1 << 30);
            put_u32(bytes, resource + 12, GFX12_SCRATCH_RESOURCE_WORD3);
        }
        GpuTargetProfile::Other => {}
    }
    if let Some(scratch) = scratch {
        put_u32(
            bytes,
            offset_of!(AqlControlLayout, compute_tmpring_size),
            scratch.tmpring_size,
        );
        let resource = offset_of!(AqlControlLayout, scratch_resource_descriptor);
        for (index, value) in scratch.resource.into_iter().enumerate() {
            put_u32(bytes, resource + index * 4, value);
        }
        put_u64(
            bytes,
            offset_of!(AqlControlLayout, scratch_backing_memory_location),
            scratch.backing_address,
        );
        put_u32(
            bytes,
            offset_of!(AqlControlLayout, scratch_wave64_lane_byte_size),
            scratch.wave64_lane_bytes,
        );
    }
    // AMD_QUEUE_PROPERTIES_IS_PTR64. Scratch recovery keeps this invariant
    // while replacing the adjacent target-specific control fields.
    put_u32(
        bytes,
        offset_of!(AqlControlLayout, queue_properties),
        1 << 1,
    );
    put_u64(
        bytes,
        offset_of!(AqlControlLayout, scratch_max_use_index),
        u64::MAX,
    );
    put_u64(
        bytes,
        offset_of!(AqlControlLayout, alt_scratch_max_use_index),
        u64::MAX,
    );
}

fn initialize_aql_control(
    storage: &mut KfdAllocation,
    request: &Request,
    ring_address: u64,
    control_address: u64,
    apertures: (u64, u64),
) -> Result<(), Error> {
    let aql = request
        .aql
        .as_ref()
        .ok_or_else(|| error(ErrorKind::Internal, "missing AQL control description"))?;
    let mut bytes = [0_u8; AQL_CONTROL_EXTENT];
    let read_offset = u32::try_from(AQL_READ_OFFSET)
        .map_err(|_| error(ErrorKind::Internal, "AQL read offset is not representable"))?;
    put_u32(
        &mut bytes,
        offset_of!(AqlControlLayout, queue_header) + offset_of!(AqlQueueHeader, queue_type),
        match aql.producer_mode {
            QueueProducerMode::Single => 1,
            QueueProducerMode::Multiple => 0,
        },
    );
    put_u32(
        &mut bytes,
        offset_of!(AqlControlLayout, queue_header) + offset_of!(AqlQueueHeader, features),
        1,
    );
    put_u64(
        &mut bytes,
        offset_of!(AqlControlLayout, queue_header) + offset_of!(AqlQueueHeader, base_address),
        ring_address,
    );
    put_u32(
        &mut bytes,
        offset_of!(AqlControlLayout, queue_header) + offset_of!(AqlQueueHeader, size),
        request.ring_size / 64,
    );
    put_u64(
        &mut bytes,
        offset_of!(AqlControlLayout, queue_header) + offset_of!(AqlQueueHeader, id),
        u64::MAX,
    );
    put_u32(
        &mut bytes,
        offset_of!(AqlControlLayout, group_segment_aperture_base_hi),
        (apertures.0 >> 32) as u32,
    );
    put_u32(
        &mut bytes,
        offset_of!(AqlControlLayout, private_segment_aperture_base_hi),
        (apertures.1 >> 32) as u32,
    );
    put_u32(
        &mut bytes,
        offset_of!(AqlControlLayout, max_cu_id),
        aql.properties.compute_units - 1,
    );
    put_u32(
        &mut bytes,
        offset_of!(AqlControlLayout, max_wave_id),
        aql.properties.maximum_wave_count_per_compute_unit - 1,
    );
    put_u32(
        &mut bytes,
        offset_of!(AqlControlLayout, read_dispatch_id_field_base_byte_offset),
        read_offset,
    );
    let signal = aql.inactive_signal.unwrap_or_else(|| {
        // AMD_SIGNAL_KIND_USER, initially zero with no event mailbox.
        put_u64(&mut bytes, AQL_INACTIVE_SIGNAL, 1);
        control_address + AQL_INACTIVE_SIGNAL as u64
    });
    put_u64(
        &mut bytes,
        offset_of!(AqlControlLayout, queue_inactive_signal),
        signal,
    );
    put_aql_scratch(&mut bytes, aql.properties.target_profile, aql.scratch);
    storage.write_bytes(0, &bytes)
}

// KFD validates reported CWSR backing against its saved-wave debugger extent.
// Discovery already divided array_count by simd_arrays_per_engine and XCCs
// to obtain shader_engine_count_per_xcc; retain that single kernel division.
fn gfx9_saved_waves(
    properties: sysfs::KfdQueueProperties,
    compute_units_per_xcc: u32,
) -> Result<u32, Error> {
    if properties.shader_engine_count_per_xcc == 0 {
        return Err(error(
            ErrorKind::Unsupported,
            "missing GFX9 save-wave geometry",
        ));
    }
    let overflow = || {
        error(
            ErrorKind::DriverContract,
            "GFX9 context-save sizing overflows",
        )
    };
    let wave_limit = properties
        .shader_engine_count_per_xcc
        .checked_mul(properties.xcc_count)
        .and_then(|engines| engines.checked_mul(512))
        .filter(|limit| *limit != 0)
        .ok_or_else(overflow)?;
    Ok(compute_units_per_xcc
        .checked_mul(40)
        .ok_or_else(overflow)?
        .min(wave_limit))
}

fn compute_storage(properties: sysfs::KfdQueueProperties) -> Result<ComputeStorage, Error> {
    let xcc_count = properties.xcc_count;
    let context_size = properties.context_size;
    let control_stack_size = properties.control_stack_size;
    if xcc_count == 0
        || properties.compute_units == 0
        || properties.compute_units % xcc_count != 0
        || context_size == 0
        || context_size % 4096 != 0
        || control_stack_size < 40
        || control_stack_size % 4096 != 0
        || control_stack_size > context_size
    {
        return Err(error(
            ErrorKind::Unsupported,
            "KFD did not report usable queue context-save sizes",
        ));
    }
    let compute_units_per_xcc = properties.compute_units / xcc_count;
    let saved_waves = if properties.target_profile == GpuTargetProfile::Gfx9 {
        gfx9_saved_waves(properties, compute_units_per_xcc)?
    } else {
        compute_units_per_xcc
            .checked_mul(properties.maximum_wave_count_per_compute_unit)
            .ok_or_else(|| error(ErrorKind::DriverContract, "KFD wave count overflows"))?
    };
    let debug_size = saved_waves
        .checked_mul(32)
        .and_then(|bytes| bytes.checked_add(63))
        .map(|bytes| bytes / 64 * 64)
        .ok_or_else(|| error(ErrorKind::DriverContract, "KFD debugger storage overflows"))?;
    let total_size = (u64::from(context_size) + u64::from(debug_size))
        .checked_mul(u64::from(xcc_count))
        .ok_or_else(|| error(ErrorKind::Unsupported, "KFD context-save extent overflows"))?;
    let page =
        os_memory::page_size().map_err(|source| native_error("queue page size", source))? as u64;
    let total_size = total_size
        .div_ceil(page)
        .checked_mul(page)
        .ok_or_else(|| error(ErrorKind::Unsupported, "KFD context-save extent overflows"))?;
    // DebugOffset and DebugSize in the native header are u32. Check their
    // complete multi-XCC extent before any buffer is acquired or initialized.
    if total_size > u64::from(u32::MAX) {
        return Err(error(
            ErrorKind::Unsupported,
            "KFD context-save extent exceeds its header fields",
        ));
    }
    Ok(ComputeStorage {
        context_size,
        control_stack_size,
        debug_size,
        xcc_count,
        total_size,
    })
}

fn pm4_control(native: &sysfs::KfdNode) -> Option<Pm4Control> {
    let properties = native.queues;
    if !cfg!(any(target_arch = "x86_64", target_arch = "aarch64"))
        || !matches!(
            properties.target_profile,
            GpuTargetProfile::Gfx1200 | GpuTargetProfile::Gfx1201 | GpuTargetProfile::Gfx1250
        )
        || properties.compute_queues == 0
        || properties.wavefront_size != 32
        || properties.xcc_count == 0
        || properties.maximum_wave_count_per_compute_unit == 0
        || compute_storage(properties).is_err()
        || os_memory::page_size().ok()? != 4096
    {
        return None;
    }
    let cache_line = usize::try_from(
        crate::host::cache::CacheMaintenance::qualify(crate::host::cache::CachePolicy::WriteBack)
            .ok()?
            .line_size_bytes()?,
    )
    .ok()?;
    if cache_line < size_of::<u64>() || !cache_line.is_power_of_two() || cache_line > 4096 / 3 {
        return None;
    }
    Some(Pm4Control {
        write_offset: cache_line,
        error_offset: 2 * cache_line,
        read_mask: u64::from(PM4_RING_SIZE / 4 - 1),
    })
}

pub(super) fn supports_aql(native: &sysfs::KfdNode) -> bool {
    native.queues.target_profile.supports_aql()
        && native.queues.compute_queues != 0
        && compute_storage(native.queues).is_ok()
}

pub(super) fn supports_pm4(native: &sysfs::KfdNode) -> bool {
    native.gpu_id != 0 && pm4_control(native).is_some()
}

pub(super) fn create(
    vm: Shared<DeviceVm>,
    native: &sysfs::KfdNode,
    desc: QueueRequest,
    lifetime: DriverContextLifetime,
) -> Result<Owned<KfdQueue>, Error> {
    let request = Request::validate(native, desc)?;
    vm.kfd()
        .enable_runtime()
        .map_err(|source| native_error("AMDKFD_IOC_RUNTIME_ENABLE", source))?;
    KfdQueue::create(vm, &request, lifetime)
}

/// Queue context backing, either registered SVM or an owned native allocation.
enum QueueContext {
    /// Host SVM reservation registered with KFD.
    Svm(os_memory::Reservation),
    /// Native allocation containing the queue control pages.
    Native(Owned<KfdAllocation>),
}

impl QueueContext {
    #[allow(unsafe_code)]
    fn diagnostic_memory(
        &self,
    ) -> Result<crate::device::gpu::diagnostic::DiagnosticMemory<'_>, Error> {
        match self {
            Self::Native(storage) => storage.diagnostic_memory(),
            // SAFETY: The owned SVM reservation retains this complete CPU/GPU range.
            Self::Svm(storage) => unsafe {
                crate::device::gpu::diagnostic::DiagnosticMemory::borrow(
                    self,
                    storage.address() as u64,
                    Some(storage.address()),
                    storage.usable_size() as u64,
                )
            },
        }
    }

    fn address(&self, vm: &Shared<DeviceVm>) -> Result<u64, Error> {
        match self {
            Self::Svm(storage) => Ok(storage.address() as u64),
            Self::Native(storage) => storage.device_address(vm),
        }
    }

    fn prepare_zeroed(&mut self) -> Result<(), Error> {
        match self {
            // This SVM context is a fresh MAP_PRIVATE | MAP_ANONYMOUS mapping.
            // Its untouched pages are already zero-filled; faulting all of them
            // before KFD registration adds milliseconds to queue creation.
            Self::Svm(_) => Ok(()),
            Self::Native(storage) => storage.zero(),
        }
    }

    fn write_bytes(&mut self, offset: usize, bytes: &[u8]) -> Result<(), Error> {
        match self {
            Self::Svm(storage) => storage
                .write_bytes(offset, bytes)
                .map_err(|source| native_error("queue context initialization", source)),
            Self::Native(storage) => storage.write_bytes(offset, bytes),
        }
    }

    fn register_svm(&self, vm: &DeviceVm) -> std::io::Result<()> {
        let Self::Svm(storage) = self else {
            return Ok(());
        };
        let flags = uapi::SVM_FLAG_HOST_ACCESS
            | uapi::SVM_FLAG_GPU_EXECUTE
            | uapi::SVM_FLAG_GPU_ALWAYS_MAPPED;
        let mut attributes = [
            uapi::SvmAttribute {
                attribute_type: uapi::SVM_ATTR_PREFETCH_LOCATION,
                value: vm.gpu_id,
            },
            uapi::SvmAttribute {
                attribute_type: uapi::SVM_ATTR_PREFERRED_LOCATION,
                value: uapi::SVM_LOCATION_SYSTEM,
            },
            uapi::SvmAttribute {
                attribute_type: uapi::SVM_ATTR_CLEAR_FLAGS,
                value: !flags,
            },
            uapi::SvmAttribute {
                attribute_type: uapi::SVM_ATTR_SET_FLAGS,
                value: flags,
            },
            uapi::SvmAttribute {
                attribute_type: uapi::SVM_ATTR_ACCESS,
                value: vm.gpu_id,
            },
            uapi::SvmAttribute {
                attribute_type: uapi::SVM_ATTR_GRANULARITY,
                value: 0xff,
            },
        ];
        vm.kfd().svm_attributes(
            storage.address() as u64,
            storage.usable_size() as u64,
            uapi::SVM_OP_SET_ATTR,
            &mut attributes,
        )
    }

    fn release(&mut self) -> Result<(), Error> {
        match self {
            Self::Svm(storage) => storage
                .release()
                .map_err(|source| native_error("queue context munmap", source)),
            Self::Native(storage) => storage.free(),
        }
    }
}

fn initialize_queue_context(
    storage: &mut QueueContext,
    request: &Request,
    compute: &ComputeStorage,
    pointer_device_address: u64,
) -> Result<(), Error> {
    storage.prepare_zeroed()?;
    for xcc in 0..compute.xcc_count {
        let offset = xcc as usize * compute.context_size as usize;
        storage.write_bytes(
            offset + 16,
            &((compute.xcc_count - xcc) * compute.context_size).to_ne_bytes(),
        )?;
        storage.write_bytes(
            offset + 20,
            &(compute.debug_size * compute.xcc_count).to_ne_bytes(),
        )?;
        if let Some(error_event) = request.aql.and_then(|aql| aql.error_event) {
            let event_id = u32::try_from(error_event.native_event_token).map_err(|_| {
                error(
                    ErrorKind::InvalidArgument,
                    "KFD queue event identity exceeds the native field",
                )
            })?;
            storage.write_bytes(offset + 24, &error_event.payload_address.to_ne_bytes())?;
            storage.write_bytes(offset + 32, &event_id.to_ne_bytes())?;
        } else if let Some(error_offset) = request.error_offset() {
            storage.write_bytes(
                offset + 24,
                &(pointer_device_address + error_offset as u64).to_ne_bytes(),
            )?;
        }
    }
    Ok(())
}

/// Whether a callback at the native retirement boundary has run.
#[derive(Clone, Copy, Eq, PartialEq)]
enum RetirementCallbackState {
    Pending,
    Delivered,
}

/// Complete KFD queue owner with resumable teardown state.
///
/// Ring, pointer, optional context, peer mappings, and doorbell state outlive
/// the native queue ID. Destruction records each completed phase so retry does
/// not replay an ioctl or release backing still reachable by hardware.
pub(crate) struct KfdQueue {
    /// Activated VM whose KFD connection owns the queue ID.
    vm: Shared<DeviceVm>,
    /// Ring, index/control, and optional EOP allocations.
    backing: [Option<Owned<KfdAllocation>>; 3],
    /// Private GPU mapping invalidated after removal to flush outstanding
    /// accesses while every queue-reachable mapping is still live.
    retirement_flush: Option<Owned<KfdAllocation>>,
    /// Compute context backing retained through native destruction.
    context: Option<QueueContext>,
    /// Exact context geometry accepted at creation.
    compute: Option<ComputeStorage>,
    /// Additional VMs with mappings of this queue transport.
    peer_mappings: Mutex<Vec<QueuePeerMapping>>,
    /// Placement determines whether index words may be read after device loss.
    control_memory: QueueRingMemory,
    /// Read index location within the control allocation.
    read_offset: usize,
    /// Write index location within the control allocation.
    write_offset: usize,
    /// KFD exception payload in the control allocation, when queue-owned.
    error_offset: Option<usize>,
    /// AQL-specific control state when this is a compute queue.
    aql: Option<AqlControl>,
    /// Native read-index wrap mask for narrow counters.
    read_index_mask: Option<u64>,
    /// Offset of this queue's doorbell within the device aperture.
    doorbell_offset: u64,
    /// Native queue ID until destruction succeeds.
    id: Option<u32>,
    /// Whether the native queue may still execute work.
    active: bool,
    /// Current native scheduling priority.
    priority: u32,
    /// Native destruction has begun and cannot accept new updates.
    destroying: bool,
    /// Tracks delivery of the external retirement callback.
    retirement_callback: RetirementCallbackState,
    /// A native result was ambiguous, so backing cannot be reused.
    uncertain: bool,
    /// Failed descriptor reconfiguration blocks further updates. The queue
    /// identifier remains owned for removal.
    descriptor_failed: AtomicBool,
    /// Cached transport addresses and queue properties.
    info: QueueTransport,
}

impl KfdQueue {
    #[allow(
        clippy::too_many_lines,
        reason = "keep native queue acquisition and publication in one auditable path"
    )]
    fn create(
        vm: Shared<DeviceVm>,
        request: &Request,
        lifetime: DriverContextLifetime,
    ) -> Result<Owned<Self>, Error> {
        vm.check()?;
        if vm.version.major != 1 || vm.version.minor < 17 {
            return Err(error(
                ErrorKind::Unsupported,
                "queue allocation requires KFD UAPI 1.17 or newer",
            ));
        }
        if request.aql.is_some() {
            vm.initialize_scratch()?;
        }
        let selected_sdma_engine_id = request.sdma_target.map(|target| match target.selection {
            SdmaEngineSelection::Any => vm.next_sdma_engine_id(target.count),
            SdmaEngineSelection::Id(id) => id,
        });
        let page = os_memory::page_size()
            .map_err(|source| native_error("queue page size", source))? as u64;
        let allocate = |size: u64, kind, permissions| {
            KfdAllocation::create(
                vm.clone(),
                AllocationDesc {
                    size: size.div_ceil(page) * page,
                    alignment: page,
                },
                kind,
                permissions,
            )
        };
        let local_ring = request.ring_memory == QueueRingMemory::HostVisibleLocal;
        let ring_kind = if local_ring {
            BufferKind::Vram {
                public: true,
                coherent: false,
                extended_coherent: false,
                uncached: true,
                contiguous: false,
            }
        } else if request.aql.is_some() && lifetime == DriverContextLifetime::Process {
            BufferKind::OwnedUserptr {
                cache: crate::memory::HostMappingPolicy::Uncached,
            }
        } else {
            // KFD USERPTR cannot be allocated in a secondary INSTANCE VM.
            // Coherent GTT provides a host view of the ring in that context.
            BufferKind::Gtt
        };
        let mut ring = allocate(
            u64::from(request.ring_size).div_ceil(page) * page,
            ring_kind,
            DeviceAccess::READ | DeviceAccess::WRITE | DeviceAccess::EXECUTE,
        )?;
        ring.zero()?;
        if request.queue_type == 2 {
            // An empty AQL slot has type INVALID (1); zero is vendor-specific.
            // Initialize every slot before KFD can observe the ring.
            let mut packet = [0; 64];
            packet[0] = 1;
            ring.fill_records(&packet, request.ring_size as usize / packet.len())?;
        }
        if local_ring {
            // Drain write-combined stores and read back the last ring word
            // to complete posted PCIe writes before KFD can enable the queue.
            let last = ring.queue_word(request.ring_size as usize - size_of::<u64>())?;
            crate::device::gpu::queue::order_host_readback();
            let _ = last.load(Ordering::Acquire);
        }
        let mut pointers = allocate(
            page,
            if request.control_memory == QueueRingMemory::HostVisibleLocal {
                BufferKind::Vram {
                    public: true,
                    coherent: true,
                    extended_coherent: true,
                    uncached: false,
                    contiguous: false,
                }
            } else {
                BufferKind::Gtt
            },
            DeviceAccess::READ | DeviceAccess::WRITE,
        )?;
        pointers.zero()?;
        let ring_host_address = ring.host_address()?;
        let ring_device_address = ring.device_address(&vm)?;
        let pointer_host_address = pointers.host_address()?;
        let pointer_device_address = pointers.device_address(&vm)?;
        if request.aql.is_some()
            && (page < AQL_CONTROL_EXTENT as u64
                || pointer_host_address % 256 != 0
                || pointer_host_address.checked_add(AQL_CONTROL_SIZE).is_none())
        {
            return Err(error(
                ErrorKind::Driver,
                "AQL control mapping does not contain an aligned control layout",
            ));
        }
        let mut eop = None;
        let mut context = None;
        if let Some(compute) = &request.compute {
            eop = Some(allocate(
                page,
                BufferKind::Vram {
                    public: false,
                    coherent: false,
                    extended_coherent: false,
                    uncached: false,
                    contiguous: false,
                },
                DeviceAccess::READ | DeviceAccess::WRITE | DeviceAccess::EXECUTE,
            )?);
            let context_size = usize::try_from(compute.total_size).map_err(|_| {
                error(
                    ErrorKind::ResourceExhausted,
                    "queue context size exceeds the host address width",
                )
            })?;
            let mut storage = match os_memory::Reservation::new_aligned_host(
                context_size,
                CWSR_ALIGNMENT,
                (0, isize::MAX as u64),
            ) {
                Ok(reservation) => QueueContext::Svm(reservation),
                Err(_) => QueueContext::Native(allocate(
                    compute.total_size,
                    BufferKind::Gtt,
                    DeviceAccess::READ | DeviceAccess::WRITE | DeviceAccess::EXECUTE,
                )?),
            };
            if let QueueContext::Svm(reservation) = &storage {
                let _ = reservation.dont_fork();
            }
            initialize_queue_context(&mut storage, request, compute, pointer_device_address)?;
            if storage.register_svm(&vm).is_err() {
                storage = QueueContext::Native(allocate(
                    compute.total_size,
                    BufferKind::Gtt,
                    DeviceAccess::READ | DeviceAccess::WRITE | DeviceAccess::EXECUTE,
                )?);
                initialize_queue_context(&mut storage, request, compute, pointer_device_address)?;
            }
            context = Some(storage);
        }
        let (read_offset, write_offset) = if request.aql.is_some() {
            initialize_aql_control(
                &mut pointers,
                request,
                ring_device_address,
                pointer_device_address,
                vm.queue_apertures(),
            )?;
            (AQL_READ_OFFSET, AQL_WRITE_OFFSET)
        } else if let Some(pm4) = request.pm4 {
            (PM4_READ_OFFSET, pm4.write_offset)
        } else {
            (SDMA_READ_OFFSET, SDMA_WRITE_OFFSET)
        };
        let aql_control = if request.aql.is_some() {
            Some(
                AqlControlRegion::new(
                    pointer_host_address,
                    AQL_CONTROL_SIZE,
                    256,
                    size_of::<AqlQueueHeader>(),
                    pointer_host_address + AQL_READ_OFFSET,
                    pointer_host_address + AQL_WRITE_OFFSET,
                    pointer_host_address + offset_of!(AqlControlLayout, queue_properties),
                )
                .ok_or_else(|| error(ErrorKind::Driver, "invalid AQL control region"))?,
            )
        } else {
            None
        };
        let info = QueueTransport {
            ring_host_address,
            ring_device_address,
            ring_size_bytes: u64::from(request.ring_size),
            aql_control,
            sdma_engine_id: selected_sdma_engine_id,
            read_index_host_address: pointer_host_address + read_offset,
            read_index_device_address: pointer_device_address + read_offset as u64,
            write_index_host_address: pointer_host_address + write_offset,
            write_index_device_address: pointer_device_address + write_offset as u64,
            read_index_width: QueueAccessWidth::Bits64,
            write_index_width: QueueAccessWidth::Bits64,
            index_unit_bytes: match request.queue_type {
                0 => 4,
                2 => 64,
                _ => 1,
            },
            read_index_wraps: request.pm4.is_some(),
            doorbell_host_address: 0,
            doorbell_device_address: None,
            doorbell_width: QueueAccessWidth::Bits64,
            host_publication: crate::device::gpu::queue::HostQueuePublication::Ordered64BitMmio,
        };
        let mut args = uapi::CreateQueue {
            ring_address: ring_device_address,
            write_pointer: pointer_device_address + write_offset as u64,
            read_pointer: pointer_device_address + read_offset as u64,
            ring_size: request.ring_size,
            gpu_id: vm.gpu_id,
            queue_type: request.queue_type,
            sdma_engine_id: selected_sdma_engine_id.unwrap_or(0),
            percentage: 100,
            priority: request.priority,
            ..uapi::CreateQueue::default()
        };
        if let (Some(eop), Some(context), Some(compute)) = (&eop, &context, &request.compute) {
            args.eop_address = eop.device_address(&vm)?;
            args.eop_size = page;
            args.context_address = context.address(&vm)?;
            args.context_size = compute.context_size;
            args.control_stack_size = compute.control_stack_size;
        }

        let retirement_flush = allocate(
            page,
            BufferKind::PrivateGtt,
            DeviceAccess::READ | DeviceAccess::WRITE,
        )?;
        let mut queue = Owned::new(Self {
            vm,
            backing: [Some(ring), Some(pointers), eop],
            retirement_flush: Some(retirement_flush),
            context,
            compute: request.compute,
            peer_mappings: Mutex::new(Vec::new()),
            control_memory: request.control_memory,
            read_offset,
            write_offset,
            error_offset: request.error_offset(),
            aql: request.aql,
            read_index_mask: request.pm4.map(|pm4| pm4.read_mask),
            doorbell_offset: 0,
            id: None,
            active: true,
            priority: request.priority,
            destroying: false,
            retirement_callback: RetirementCallbackState::Pending,
            uncertain: false,
            descriptor_failed: AtomicBool::new(false),
            info,
        })?;
        // An unwind inside CREATE must retain the same backing as a copy fault.
        queue.uncertain = true;
        let result = queue.vm.kfd().create_queue(&mut args);
        if result.is_ok() {
            // Zero is a valid native queue ID. Only successful CREATE transfers
            // the returned ID; a copy fault may conceal an entirely different ID.
            queue.id = Some(args.queue_id);
            queue.uncertain = false;
        } else {
            queue.uncertain = result
                .as_ref()
                .err()
                .is_some_and(|source| source.raw_os_error() == Some(errno::EFAULT));
        }
        if let Err(source) = result {
            return Err(if queue.uncertain {
                Error::QueueBackingMayBeLive {
                    operation: "AMDKFD_IOC_CREATE_QUEUE outcome is uncertain",
                    source: crate::NativeStatus::from_io(&source),
                }
            } else {
                native_error("AMDKFD_IOC_CREATE_QUEUE", source)
            });
        }
        if request.aql.is_some_and(|aql| aql.global_work_sync) {
            if let Err(failure) = queue.vm.kfd().alloc_queue_gws(args.queue_id) {
                if queue.destroy().is_err() {
                    std::mem::forget(queue);
                    return Err(Error::QueueBackingMayBeLive {
                        operation: "KFD queue cleanup after GWS allocation",
                        source: None,
                    });
                }
                return Err(native_error("AMDKFD_IOC_ALLOC_QUEUE_GWS", failure));
            }
        }
        let doorbell =
            queue
                .vm
                .doorbells
                .addresses(&queue.vm, args.doorbell_offset, request.device_producer);
        let doorbell = match doorbell {
            Ok(doorbell) => doorbell,
            Err(failure) => {
                if queue.destroy().is_err() {
                    std::mem::forget(queue);
                    return Err(Error::QueueBackingMayBeLive {
                        operation: "KFD queue cleanup after transport acquisition",
                        source: None,
                    });
                }
                return Err(failure);
            }
        };
        queue.info.doorbell_host_address = doorbell.host;
        queue.info.doorbell_device_address = doorbell.device;
        queue.doorbell_offset = args.doorbell_offset;
        if let Err(failure) = queue.vm.check() {
            if queue.destroy().is_err() {
                std::mem::forget(queue);
                return Err(Error::QueueBackingMayBeLive {
                    operation: "KFD queue cleanup after device check",
                    source: None,
                });
            }
            return Err(failure);
        }
        Ok(queue)
    }
}

impl KfdQueue {
    pub(crate) fn cached_info(&self) -> QueueTransport {
        self.info
    }
    pub(crate) fn check(&self) -> Result<(), Error> {
        self.info().map(|_| ())
    }
    pub(crate) fn progress(&self) -> Result<(u64, u64), Error> {
        self.check_transport()?;
        self.sample_indices()
    }

    pub(crate) fn publication_consumed(&self) -> bool {
        // retire_execution can lose the ID and its private flush page, but
        // only destruction can release the control allocation. As for normal
        // destruction, avoid a lost device's local aperture. Never query or
        // remove the possibly recycled ID to check these retained words.
        !self.destroying
            && self.vm.kfd().check_process().is_ok()
            && (self.control_memory == QueueRingMemory::System || !self.vm.has_latched_loss())
            && self
                .sample_indices()
                .is_ok_and(|(read, write)| read == write)
    }

    /// Called in the owning process while the control allocation is readable.
    fn sample_indices(&self) -> Result<(u64, u64), Error> {
        let pointers = self.backing[1]
            .as_ref()
            .ok_or_else(|| error(ErrorKind::Internal, "queue pointer backing is missing"))?;
        let read = pointers.queue_word(self.read_offset)?;
        let write = pointers.queue_word(self.write_offset)?;
        if let Some(mask) = self.read_index_mask {
            sample_wrapping_indices(
                mask,
                || write.load(Ordering::Acquire),
                || read.load(Ordering::Acquire),
            )
            .map_err(|e| native_error("queue index read", e))
        } else {
            Ok((read.load(Ordering::Acquire), write.load(Ordering::Acquire)))
        }
    }

    pub(crate) fn query_vm_fault(&self) -> Result<bool, Error> {
        self.check_transport()?;
        drm::query_vm_fault(self.vm.render()?)
            .map_err(|e| native_error("AMDGPU_INFO_GPUVM_FAULT", e))
    }

    pub(crate) fn execution_status(&self) -> Result<(), Error> {
        self.check_transport()?;
        let pointers = self.backing[1]
            .as_ref()
            .ok_or_else(|| error(ErrorKind::Internal, "queue pointer backing is missing"))?;
        if let Some(offset) = self.error_offset {
            let payload = pointers.queue_word(offset)?.load(Ordering::Acquire);
            if payload != 0 {
                // kfd_dbg_trap_exception_code uses bit (code - 1). Device
                // and process exceptions take precedence over queue bits.
                const DEVICE_PROCESS: u64 = (0x1f << 31) | (3 << 47);
                const QUEUE: u64 = 0x3f | (7 << 15) | (0xf << 19) | (3 << 29);
                if payload & DEVICE_PROCESS != 0 {
                    return Err(error(ErrorKind::DeviceLost, "KFD device exception"));
                }
                if payload & !QUEUE != 0 {
                    return Err(error(ErrorKind::Internal, "unknown KFD exception"));
                }
                return Err(firmware_error(payload));
            }
        }
        if let Some(aql) = self.aql.filter(|aql| aql.inactive_signal.is_none()) {
            let reason = pointers
                .queue_word(AQL_INACTIVE_VALUE)?
                .load(Ordering::Acquire);
            if reason != 0 && !(aql.scratch_service && serviced_scratch_lanes(reason).is_some()) {
                return Err(firmware_error(reason));
            }
        }
        Ok(())
    }

    /// Disconnects or reconnects while preserving ring identity and scheduling priority.
    fn update_scheduling(&self, percentage: u32) -> Result<(), Error> {
        let id = self
            .id
            .ok_or_else(|| error(ErrorKind::Unsupported, "queue has no native identifier"))?;
        let ring_size = u32::try_from(self.info.ring_size_bytes).map_err(|_| {
            error(
                ErrorKind::InvalidData,
                "queue ring size exceeds native field",
            )
        })?;
        self.vm
            .kfd()
            .update_queue(&mut uapi::UpdateQueue {
                ring_address: self.info.ring_device_address,
                queue_id: id,
                ring_size,
                percentage,
                priority: self.priority,
            })
            .map_err(|source| native_error("AMDKFD_IOC_UPDATE_QUEUE", source))
    }

    fn scratch_scheduling(&mut self, percentage: u32) -> Result<(), Error> {
        if let Err(failure) = self.update_scheduling(percentage) {
            // UPDATE may have disconnected the queue before failing. Do not
            // let teardown or a later caller infer that old scratch retired.
            self.uncertain = true;
            return Err(failure);
        }
        Ok(())
    }

    /// Installs an optional CP notification mailbox in the queue's coherent
    /// USER signal before first publication. The independent KFD exception
    /// payload stays enabled for callers that also poll queue status.
    pub(crate) fn enable_scratch_service(
        &mut self,
        event: Option<(u64, u32)>,
    ) -> Result<usize, Error> {
        self.check_transport()?;
        if !self.active
            || self.control_memory != QueueRingMemory::System
            || self.progress()? != (0, 0)
        {
            return Err(error(
                ErrorKind::Unsupported,
                "scratch service requires an unpublished queue",
            ));
        }
        let aql = self
            .aql
            .as_mut()
            .filter(|aql| {
                !aql.scratch_service && aql.inactive_signal.is_none() && aql.error_event.is_none()
            })
            .ok_or_else(|| {
                error(
                    ErrorKind::Unsupported,
                    "scratch service requires a queue-owned signal",
                )
            })?;
        let pointers = self.backing[1]
            .as_mut()
            .ok_or_else(|| error(ErrorKind::Internal, "queue control backing is missing"))?;
        let address = pointers.queue_word(AQL_INACTIVE_VALUE)?.as_ptr() as usize;
        if let Some((mailbox, context)) = event {
            if mailbox == 0 || context == 0 {
                return Err(error(ErrorKind::InvalidArgument, "incomplete CP event"));
            }
            pointers.write_bytes(AQL_INACTIVE_SIGNAL + 16, &mailbox.to_ne_bytes())?;
            pointers.write_bytes(AQL_INACTIVE_SIGNAL + 24, &context.to_ne_bytes())?;
        }
        aql.scratch_service = true;
        Ok(address)
    }

    /// Only the serialized service writer accesses these descriptor fields.
    /// Status queries and packet publication may use other words concurrently.
    #[allow(unsafe_code)]
    pub(crate) unsafe fn update_serviced_scratch(
        &self,
        scratch: Option<QueueScratch>,
    ) -> Result<(), Error> {
        self.execution_status()?;
        let aql = self
            .aql
            .filter(|aql| aql.scratch_service)
            .ok_or_else(|| error(ErrorKind::Unsupported, "scratch service is disabled"))?;
        if !self.active || self.descriptor_failed.load(Ordering::Acquire) {
            return Err(error(
                ErrorKind::Unsupported,
                "queue cannot be reconfigured",
            ));
        }
        let notification = self.backing[1]
            .as_ref()
            .ok_or_else(|| error(ErrorKind::Internal, "queue control backing is missing"))?
            .queue_word(AQL_INACTIVE_VALUE)?;
        let reason = notification.load(Ordering::Acquire);
        let region = self
            .info
            .aql_control
            .ok_or_else(|| error(ErrorKind::Internal, "AQL control mapping is missing"))?;
        let control = validate_scratch(aql.properties, scratch)?;
        let mut bytes = [0; offset_of!(AqlControlLayout, scratch_last_used_index)];
        put_aql_scratch(&mut bytes, aql.properties.target_profile, control);
        if let Some(scratch) = scratch {
            if serviced_scratch_lanes(reason) != Some(scratch.lanes_per_wave) {
                return Err(error(
                    ErrorKind::InvalidArgument,
                    "scratch pause does not match replacement",
                ));
            }
        } else {
            if reason != 0 {
                return Err(error(ErrorKind::Busy, "scratch pause is pending"));
            }
            // SAFETY: The caller joined execution and excludes publication
            // and other service writers. Repeating a trim needs no ioctl.
            let layout = region.host_base() as *const AqlControlLayout;
            if unsafe {
                std::ptr::addr_of!((*layout).scratch_wave64_lane_byte_size).read_volatile()
            } == 0
            {
                return Ok(());
            }
            self.descriptor_failed.store(true, Ordering::Release);
            self.update_scheduling(0)?;
        }
        // SAFETY: CP paused or was disconnected. Copy only the scratch
        // fields, leaving the queue properties, notification and indices
        // untouched. All fallible resume validation preceded this write.
        let start = offset_of!(AqlControlLayout, compute_tmpring_size);
        let end = offset_of!(AqlControlLayout, queue_properties);
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr().add(start),
                (region.host_base() as *mut u8).add(start),
                end - start,
            );
        }
        if scratch.is_some() {
            notification.store(0, Ordering::Release);
        } else {
            fence(Ordering::SeqCst);
            self.update_scheduling(100)?;
            self.descriptor_failed.store(false, Ordering::Release);
        }
        Ok(())
    }

    /// The caller has joined all work and excludes other descriptor writers.
    #[allow(unsafe_code)]
    pub(crate) unsafe fn set_dispatch_timestamps(&self, enabled: bool) -> Result<(), Error> {
        self.check_transport()?;
        if !self.active || self.descriptor_failed.load(Ordering::Acquire) {
            return Err(error(
                ErrorKind::Unsupported,
                "queue cannot be reconfigured",
            ));
        }
        let control = self.info.aql_control.ok_or_else(|| {
            error(
                ErrorKind::Unsupported,
                "dispatch timestamps require an AQL queue",
            )
        })?;
        let properties = control.properties_host_address() as *mut u32;
        // SAFETY: The retained AQL control region guarantees size and alignment.
        // The caller excludes other descriptor writers and packet processing.
        let current = unsafe { properties.read_volatile() };
        if (current & AQL_DISPATCH_TIMESTAMPS != 0) == enabled {
            return Ok(());
        }
        // CP caches properties after publication. Disconnect and reconnect
        // the same queue to reload them, preserving ring identity and scratch.
        let reload = self.progress()?.1 != 0;
        if reload {
            self.descriptor_failed.store(true, Ordering::Release);
            self.update_scheduling(0)?;
        }
        // SAFETY: This word is exclusively writable before first publication
        // or after the successful native disconnect above.
        unsafe { properties.write_volatile(current ^ AQL_DISPATCH_TIMESTAMPS) };
        fence(Ordering::SeqCst);
        if reload {
            self.update_scheduling(100)?;
            self.descriptor_failed.store(false, Ordering::Release);
        }
        Ok(())
    }

    pub(crate) fn enable_async_scratch(&mut self) -> Result<(), Error> {
        self.check()?;
        if !self.active
            || self.aql.is_none_or(|aql| aql.scratch_service)
            || self.progress()? != (0, 0)
        {
            return Err(error(
                ErrorKind::Busy,
                "scratch bookkeeping requires an unpublished AQL queue",
            ));
        }
        self.scratch_scheduling(0)?;
        let result = self.backing[1]
            .as_mut()
            .ok_or_else(|| error(ErrorKind::Internal, "AQL control backing is missing"))?
            .write_bytes(
                offset_of!(AqlControlLayout, caps),
                &(1_u32 << 1).to_ne_bytes(),
            );
        // Reconnect on a failed CPU update too; backing remains retained.
        self.scratch_scheduling(100)?;
        result
    }

    #[allow(unsafe_code)]
    pub(crate) fn reclaim_scratch(
        &mut self,
        cancel: &std::sync::atomic::AtomicBool,
    ) -> Result<(), Error> {
        self.check()?;
        if !self.active {
            return Err(error(ErrorKind::Busy, "scratch queue is inactive"));
        }
        let aql = self
            .aql
            .as_ref()
            .ok_or_else(|| error(ErrorKind::Unsupported, "scratch reclaim requires AQL"))?;
        let xcc = aql.properties.xcc_count as usize;
        if xcc == 0 || xcc > 128 {
            return Err(error(ErrorKind::InvalidData, "invalid scratch XCC count"));
        }
        let control = self
            .info
            .aql_control
            .ok_or_else(|| error(ErrorKind::Internal, "AQL control mapping is missing"))?;
        let layout = control.host_base() as *const AqlControlLayout;
        // SAFETY: The queue retains the complete V2 native control allocation.
        let caps = unsafe { std::ptr::addr_of!((*layout).caps).read_volatile() };
        if caps & 3 != 3 {
            return Err(error(
                ErrorKind::Unsupported,
                "CP has not confirmed asynchronous scratch",
            ));
        }
        if aql.scratch.is_none() {
            return Ok(());
        }
        // A prior attempt may already have bounded CP's cached descriptor.
        // Resume its retirement without repeatedly disconnecting a busy queue.
        let mut last =
            unsafe { std::ptr::addr_of!((*layout).scratch_max_use_index).read_volatile() };
        if last == u64::MAX {
            self.scratch_scheduling(0)?;
            // KFD's synchronous disconnect fence publishes CP's per-XCC
            // last-use indices before the acquire and reads below.
            std::sync::atomic::fence(Ordering::Acquire);
            last = 0;
            for index in 0..xcc {
                // SAFETY: xcc is bounded by the native V2 array extent.
                last = last.max(unsafe {
                    std::ptr::addr_of!((*layout).scratch_last_used_index[index][0]).read_volatile()
                });
            }
            let result = self.backing[1]
                .as_mut()
                .ok_or_else(|| error(ErrorKind::Internal, "AQL control backing is missing"))?
                .write_bytes(
                    offset_of!(AqlControlLayout, scratch_max_use_index),
                    &last.to_ne_bytes(),
                );
            self.scratch_scheduling(100)?;
            result?;
        }
        let (read, _) = self.progress()?;
        if read <= last || cancel.load(Ordering::Acquire) {
            // The owner keeps backing and retries from its worker. This call
            // never polls while the frontend's registry lock is held.
            return Err(error(ErrorKind::Busy, "scratch last use has not retired"));
        }
        // Clear the visible descriptor but preserve max_use_index. CP's cached
        // descriptor may name the old backing until its next scratch fault;
        // the retained index bound prevents it from using that backing again.
        self.backing[1]
            .as_mut()
            .ok_or_else(|| error(ErrorKind::Internal, "AQL control backing is missing"))?
            .write_bytes(offset_of!(AqlControlLayout, compute_tmpring_size), &[0; 40])?;
        if let Some(aql) = self.aql.as_mut() {
            aql.scratch = None;
        }
        Ok(())
    }

    #[allow(unsafe_code)]
    pub(crate) fn set_scratch(&mut self, scratch: Option<QueueScratch>) -> Result<(), Error> {
        self.check()?;
        if self.aql.is_some_and(|aql| aql.scratch_service) {
            return Err(error(
                ErrorKind::Unsupported,
                "queue uses caller-serviced scratch",
            ));
        }
        if self.active && self.aql.as_ref().is_some_and(|aql| aql.scratch.is_some()) {
            let control = self
                .info
                .aql_control
                .ok_or_else(|| error(ErrorKind::Internal, "AQL control mapping is missing"))?;
            let layout = control.host_base() as *const AqlControlLayout;
            // SAFETY: The queue retains its complete aligned control mapping.
            let last =
                unsafe { std::ptr::addr_of!((*layout).scratch_max_use_index).read_volatile() };
            if last != u64::MAX && self.progress()?.0 <= last {
                return Err(error(
                    ErrorKind::Busy,
                    "previous scratch lifetime is still retiring",
                ));
            }
        }
        let aql = self.aql.as_mut().ok_or_else(|| {
            error(
                ErrorKind::Unsupported,
                "scratch backing requires an AQL compute queue",
            )
        })?;
        let control = validate_scratch(aql.properties, scratch)?;
        let pointers = self.backing[1]
            .as_mut()
            .ok_or_else(|| error(ErrorKind::Internal, "queue pointer backing is missing"))?;
        let start = offset_of!(AqlControlLayout, compute_tmpring_size);
        let end = offset_of!(AqlControlLayout, queue_properties);
        let mut bytes = [0_u8; 40];
        debug_assert_eq!(bytes.len(), end - start);
        if let Some(control) = control {
            put_u32(
                &mut bytes,
                offset_of!(AqlControlLayout, compute_tmpring_size) - start,
                control.tmpring_size,
            );
            let resource = offset_of!(AqlControlLayout, scratch_resource_descriptor) - start;
            for (index, value) in control.resource.into_iter().enumerate() {
                put_u32(&mut bytes, resource + index * 4, value);
            }
            put_u64(
                &mut bytes,
                offset_of!(AqlControlLayout, scratch_backing_memory_location) - start,
                control.backing_address,
            );
            put_u32(
                &mut bytes,
                offset_of!(AqlControlLayout, scratch_wave64_lane_byte_size) - start,
                control.wave64_lane_bytes,
            );
        }
        pointers.write_bytes(start, &bytes)?;
        pointers.write_bytes(
            offset_of!(AqlControlLayout, scratch_max_use_index),
            &u64::MAX.to_ne_bytes(),
        )?;
        pointers.write_bytes(
            offset_of!(AqlControlLayout, alt_scratch_max_use_index),
            &u64::MAX.to_ne_bytes(),
        )?;
        aql.scratch = control;
        Ok(())
    }

    pub(crate) fn map_device(&self, device: Shared<DeviceVm>) -> Result<QueueTransport, Error> {
        self.info()?;
        if Shared::ptr_eq(&self.vm, &device) {
            return Ok(self.info);
        }
        if self.info.doorbell_device_address.is_none() {
            return Err(error(
                ErrorKind::Unsupported,
                "queue was not created for device producers",
            ));
        }
        let (ring_handle, ring_address) = self.backing[0]
            .as_ref()
            .ok_or_else(|| error(ErrorKind::Internal, "queue ring backing is missing"))?
            .peer_mapping_source(&device)?;
        let (pointer_handle, pointer_address) = self.backing[1]
            .as_ref()
            .ok_or_else(|| error(ErrorKind::Internal, "queue pointer backing is missing"))?
            .peer_mapping_source(&device)?;
        let mut peers = self
            .peer_mappings
            .lock()
            .map_err(|_| error(ErrorKind::Internal, "queue peer mapping lock was poisoned"))?;
        let index = if let Some(index) = peers
            .iter()
            .position(|mapping| Shared::ptr_eq(&mapping.vm, &device))
        {
            index
        } else {
            peers.try_reserve(1)?;
            peers.try_push(QueuePeerMapping::new(
                device.clone(),
                [ring_handle, pointer_handle],
            ))?;
            peers.len() - 1
        };
        if !peers[index].is_mapped() {
            if let Err(failure) = peers[index].enable() {
                if !peers[index].uncertain {
                    peers[index].close()?;
                    if index + 1 == peers.len() {
                        let _ = peers.pop();
                    }
                }
                return Err(failure);
            }
        }
        let doorbell = match self
            .vm
            .doorbells
            .peer_address(&self.vm, device, self.doorbell_offset)
        {
            Ok(address) => address,
            Err(failure) => {
                peers[index].close()?;
                if index + 1 == peers.len() {
                    let _ = peers.pop();
                }
                return Err(failure);
            }
        };
        Ok(QueueTransport {
            ring_device_address: ring_address,
            read_index_device_address: pointer_address + self.read_offset as u64,
            write_index_device_address: pointer_address + self.write_offset as u64,
            doorbell_device_address: Some(doorbell),
            ..self.info
        })
    }
}

impl KfdQueue {
    /// Reads established state only. Status callers must not take the
    /// shared event lock or consume another frontend's native observation.
    fn check_transport(&self) -> Result<(), Error> {
        self.vm
            .kfd()
            .check_process()
            .map_err(|source| native_error("KFD queue process check", source))?;
        if self.vm.has_latched_loss() {
            return Err(error(ErrorKind::DeviceLost, "KFD reported device loss"));
        }
        if self.destroying || self.uncertain || self.id.is_none() {
            return Err(error(
                ErrorKind::Unsupported,
                "queue transport is no longer available",
            ));
        }
        Ok(())
    }

    pub(crate) fn info(&self) -> Result<QueueTransport, Error> {
        self.check_transport()?;
        self.vm.check()?;
        if self.descriptor_failed.load(Ordering::Acquire) {
            return Err(error(
                ErrorKind::Unsupported,
                "queue descriptor update failed",
            ));
        }
        Ok(self.info)
    }

    #[allow(unsafe_code)]
    pub(crate) fn core_snapshot(
        &mut self,
    ) -> Result<crate::device::gpu::diagnostic::CoreQueueSnapshot<'_>, Error> {
        let compute = self
            .compute
            .ok_or_else(|| error(ErrorKind::Unsupported, "queue has no CWSR state"))?;
        self.inactivate()?;
        let queue_id = self
            .id
            .ok_or_else(|| error(ErrorKind::Unsupported, "queue was destroyed"))?;
        let context = self
            .context
            .as_ref()
            .ok_or_else(|| error(ErrorKind::Internal, "missing queue context"))?
            .diagnostic_memory()?;
        let host = context
            .host_address
            .ok_or_else(|| error(ErrorKind::Unsupported, "CWSR is not host visible"))?;
        let mut args = uapi::QueueWaveState {
            control_stack_address: host as u64,
            queue_id,
            ..uapi::QueueWaveState::default()
        };
        // SAFETY: Inactivation succeeded. This exclusive queue borrow retains
        // the original writable CWSR allocation and excludes native destruction.
        unsafe { self.vm.kfd().queue_wave_state(&mut args) }
            .map_err(|source| native_error("AMDKFD_IOC_GET_QUEUE_WAVE_STATE", source))?;
        if args.control_stack_used_size > compute.control_stack_size
            || u64::from(args.save_area_used_size) + u64::from(compute.control_stack_size)
                > u64::from(compute.context_size)
        {
            return Err(error(
                ErrorKind::DriverContract,
                "wave state exceeds retained context",
            ));
        }
        let ring = self.backing[0]
            .as_ref()
            .ok_or_else(|| error(ErrorKind::Internal, "missing queue ring"))?
            .diagnostic_memory()?;
        let control = self.backing[1]
            .as_ref()
            .ok_or_else(|| error(ErrorKind::Internal, "missing queue controls"))?
            .diagnostic_memory()?;
        Ok(crate::device::gpu::diagnostic::CoreQueueSnapshot {
            queue_id,
            gpu_id: self.vm.gpu_id,
            queue_type: if self.aql.is_some() { 2 } else { 0 },
            write_pointer: self.info.write_index_device_address,
            read_pointer: self.info.read_index_device_address,
            ring_size_bytes: u32::try_from(self.info.ring_size_bytes)
                .map_err(|_| error(ErrorKind::DriverContract, "ring size exceeds KFD field"))?,
            context_size: compute.context_size,
            memory: [ring, control, context],
        })
    }

    pub(crate) fn inactivate(&mut self) -> Result<(), Error> {
        self.vm
            .kfd()
            .check_process()
            .map_err(|source| native_error("KFD queue inactivation", source))?;
        if self.destroying || self.uncertain {
            return Err(error(ErrorKind::Unsupported, "queue is not available"));
        }
        if !self.active {
            return Ok(());
        }
        let id = self
            .id
            .ok_or_else(|| error(ErrorKind::Unsupported, "queue has no native identifier"))?;
        self.vm
            .kfd()
            .update_queue(&mut uapi::UpdateQueue {
                ring_address: 0,
                queue_id: id,
                ring_size: 0,
                percentage: 0,
                priority: self.priority,
            })
            .map_err(|source| native_error("AMDKFD_IOC_UPDATE_QUEUE", source))?;
        self.active = false;
        Ok(())
    }

    pub(crate) fn set_priority(&mut self, priority: QueuePriority) -> Result<(), Error> {
        self.check()?;
        // KFD's SDMA MQD builders do not consume queue_properties::priority.
        // Updating the ioctl field would otherwise claim scheduling behavior
        // that only the compute MQD builders implement.
        if self.info.index_unit_bytes == 1 && priority != QueuePriority::Normal {
            return Err(error(
                ErrorKind::Unsupported,
                "KFD SDMA does not implement this scheduling priority",
            ));
        }
        if !self.active {
            return Err(error(ErrorKind::Unsupported, "queue is inactive"));
        }
        let id = self
            .id
            .ok_or_else(|| error(ErrorKind::Unsupported, "queue has no native identifier"))?;
        let priority = match priority {
            QueuePriority::Low => 0,
            QueuePriority::Normal => 7,
            QueuePriority::High => 15,
        };
        self.vm
            .kfd()
            .update_queue(&mut uapi::UpdateQueue {
                ring_address: self.info.ring_device_address,
                queue_id: id,
                ring_size: u32::try_from(self.info.ring_size_bytes).map_err(|_| {
                    error(ErrorKind::Internal, "queue ring size exceeds native field")
                })?,
                percentage: 100,
                priority,
            })
            .map_err(|source| native_error("AMDKFD_IOC_UPDATE_QUEUE", source))?;
        self.priority = priority;
        Ok(())
    }

    pub(crate) fn set_cu_mask(&mut self, mask: &[u32]) -> Result<(), Error> {
        self.check()?;
        if self.aql.is_none() {
            return Err(error(
                ErrorKind::Unsupported,
                "CU masking requires an AQL compute queue",
            ));
        }
        let id = self
            .id
            .ok_or_else(|| error(ErrorKind::Unsupported, "queue has no native identifier"))?;
        self.vm
            .kfd()
            .set_cu_mask(id, mask)
            .map_err(|source| native_error("AMDKFD_IOC_SET_CU_MASK", source))
    }

    pub(crate) fn destroy(&mut self) -> Result<(), Error> {
        self.destroy_with_retained_transport(&mut || {})
    }

    pub(crate) fn retire_execution(&mut self) -> Result<(), Error> {
        self.vm
            .kfd()
            .check_process()
            .map_err(|source| native_error("KFD queue retirement", source))?;
        if self.destroying {
            return Err(error(ErrorKind::Unsupported, "queue destruction has begun"));
        }
        let result = self.remove_native_queue();
        // Explicit retirement is a one-shot operation, even for native
        // failures that ordinary resource destruction could retry.
        self.uncertain = result.is_err();
        result
    }

    fn remove_native_queue(&mut self) -> Result<(), Error> {
        if self.uncertain {
            return Err(error(
                ErrorKind::DriverContract,
                "KFD queue outcome is uncertain; dependencies are retained until process teardown",
            ));
        }
        if let Some(id) = self.id {
            self.uncertain = true;
            if let Err(source) = self.vm.kfd().destroy_queue(id) {
                // KFD can return ETIME/EIO after removing the queue and making
                // its ID reusable. Replay only errors whose paths retain it.
                // Unknown errors are conservative: keep backing, never replay.
                // The syscall boundary restarts an internal ERESTARTSYS or
                // reports EINTR, so ERESTARTSYS cannot appear in io::Error.
                self.uncertain =
                    !matches!(source.raw_os_error(), Some(errno::EINTR | errno::EBUSY));
                return Err(native_error("AMDKFD_IOC_DESTROY_QUEUE", source));
            }
            // Backing cleanup may fail. Clear the released ID first so that a
            // later cleanup attempt cannot destroy another queue reusing it.
            self.id = None;
            self.active = false;
            self.uncertain = false;
        }
        // As in HRX System's KFD queue plan, unmapping this private page
        // forces the VM TLB flush before any reachable address is released.
        if let Some(trigger) = &mut self.retirement_flush {
            trigger.free()?;
            self.retirement_flush = None;
        }
        Ok(())
    }

    pub(crate) fn destroy_with_retained_transport(
        &mut self,
        callback: &mut dyn FnMut(),
    ) -> Result<(), Error> {
        self.vm
            .kfd()
            .check_process()
            .map_err(|source| native_error("KFD queue destroy", source))?;
        // Loss cannot prove consumption. System-memory indices remain
        // readable, but a lost device's local aperture may be inaccessible.
        if self.active
            && !self.destroying
            && !self.uncertain
            && self.id.is_some()
            && (self.control_memory == QueueRingMemory::System || !self.vm.has_latched_loss())
        {
            let (read, write) = self.sample_indices()?;
            if read != write {
                return Err(error(ErrorKind::Busy, "queue still has published work"));
            }
        }
        self.destroying = true;
        self.remove_native_queue()?;
        // Removal and the flush completed. The control BO remains mapped
        // until the backing loop below, including across cleanup retries.
        if self.retirement_callback == RetirementCallbackState::Pending {
            self.retirement_callback = RetirementCallbackState::Delivered;
            callback();
        }
        let peers = self
            .peer_mappings
            .get_mut()
            .map_err(|_| error(ErrorKind::Internal, "queue peer mapping lock was poisoned"))?;
        for peer in peers.iter_mut().rev() {
            peer.close()?;
        }
        peers.clear();
        for slot in &mut self.backing {
            if let Some(allocation) = slot {
                allocation.free()?;
                *slot = None;
            }
        }
        if let Some(context) = &mut self.context {
            context.release()?;
            self.context = None;
        }
        Ok(())
    }
}

impl Drop for KfdQueue {
    fn drop(&mut self) {
        // A returned queue may still have a producer even when one sample of
        // its indices is empty. Only an explicit destroy call can carry the
        // adapter's producer-quiescence contract into native teardown. Queue
        // creation failures have no published transport and can still clean up
        // here when no native ID was acquired.
        let live_without_explicit_teardown =
            !self.destroying && (self.id.is_some() || !self.active);
        if live_without_explicit_teardown || self.destroy().is_err() {
            // Native queue references can outlive an unsuccessful destructor.
            // Retain their exact BOs and mappings without allocating cleanup
            // work; the kernel's process teardown remains the final owner.
            for slot in &mut self.backing {
                if let Some(allocation) = slot.take() {
                    std::mem::forget(allocation);
                }
            }
            if let Some(context) = self.context.take() {
                std::mem::forget(context);
            }
            if let Some(trigger) = self.retirement_flush.take() {
                std::mem::forget(trigger);
            }
            let peers = self
                .peer_mappings
                .get_mut()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for peer in peers.iter() {
                if peer.uncertain
                    || peer
                        .mappings
                        .iter()
                        .any(|mapping| !matches!(mapping, DoorbellGpuMapping::Unmapped))
                {
                    std::mem::forget(peer.vm.clone());
                }
            }
            std::mem::forget(self.vm.clone());
        }
    }
}

#[cfg(test)]
#[path = "tests/queue.rs"]
mod tests;
