// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

//! Minimal DRM calls needed for KFD-bound VM mappings and command submission.
//!
//! This is a deliberately narrow raw-ioctl boundary, not a general libdrm
//! replacement. Every wrapper owns the exact request layout, validates kernel
//! outputs before publication, and leaves retry or rollback policy to the
//! higher-level virtual-memory owner. GEM handles and timeline sync objects are
//! process-local resources and must be closed through the same render file that
//! created or imported them.

#![allow(unsafe_code)]

use super::errno;
use std::ffi::{c_int, c_ulong, c_void};
use std::fs::File;
use std::io;
use std::os::fd::{AsRawFd, FromRawFd};
use std::ptr;

unsafe extern "C" {
    fn ioctl(fd: c_int, request: c_ulong, ...) -> c_int;
}

const fn request(direction: u32, number: u32, size: u32) -> u64 {
    ((direction << 30) | (size << 16) | ((b'd' as u32) << 8) | number) as u64
}

const GEM_CLOSE: u64 = request(1, 0x09, 8);
const PRIME_FD_TO_HANDLE: u64 = request(3, 0x2e, 12);
const AMDGPU_GEM_USERPTR: u64 = request(3, 0x51, 24);
const AMDGPU_INFO: u64 = request(1, 0x45, 32);
const AMDGPU_GEM_OP: u64 = request(3, 0x50, 24);
const AMDGPU_GEM_LIST_HANDLES: u64 = request(3, 0x59, 16);
const AMDGPU_UALINK_HANDLE: u64 = request(3, 0x5b, 24);
const AMDGPU_GEM_VA: u64 = request(1, 0x48, 64);
const AMDGPU_CTX: u64 = request(3, 0x42, 16);
const AMDGPU_CS: u64 = request(3, 0x44, 24);
const AMDGPU_WAIT_CS: u64 = request(3, 0x49, 32);
const AMDGPU_VM: u64 = request(3, 0x53, 8);
const SYNCOBJ_CREATE: u64 = request(3, 0xbf, 8);
const SYNCOBJ_DESTROY: u64 = request(3, 0xc0, 8);
const SYNCOBJ_TIMELINE_WAIT: u64 = request(3, 0xca, 48);

const AMDGPU_VA_OP_MAP: u32 = 1;
const AMDGPU_VA_OP_UNMAP: u32 = 2;
const AMDGPU_VM_PAGE_READABLE: u32 = 1 << 1;
const AMDGPU_VM_PAGE_WRITEABLE: u32 = 1 << 2;
const AMDGPU_VM_PAGE_EXECUTABLE: u32 = 1 << 3;
const AMDGPU_VM_MTYPE_UC: u32 = 4 << 5;
const AMDGPU_GEM_USERPTR_VALIDATE: u32 = 1 << 2;
const AMDGPU_GEM_USERPTR_REGISTER: u32 = 1 << 3;
const AMDGPU_GEM_OP_GET_GEM_CREATE_INFO: u32 = 0;
const AMDGPU_INFO_DEV_INFO: u32 = 0x16;
const AMDGPU_INFO_HW_IP_INFO: u32 = 0x02;
const AMDGPU_INFO_TIMESTAMP: u32 = 0x05;
const AMDGPU_INFO_GPUVM_FAULT: u32 = 0x23;
const AMDGPU_VM_OP_GL2_PERSISTING_L2_CACHE: u32 = 3;
pub(super) const GEM_DOMAIN_GTT: u64 = 1 << 1;
pub(super) const GEM_CREATE_NO_CPU_ACCESS: u64 = 1 << 1;
pub(super) const GEM_CREATE_CPU_GTT_USWC: u64 = 1 << 2;
pub(super) const GEM_CREATE_COHERENT: u64 = 1 << 13;
pub(super) const GEM_CREATE_UNCACHED: u64 = 1 << 14;
pub(super) const GEM_CREATE_ENCRYPTED: u64 = 1 << 10;
pub(super) const GEM_CREATE_DISCARDABLE: u64 = 1 << 12;
pub(super) const GEM_CREATE_GFX12_DCC: u64 = 1 << 16;
pub(super) const GEM_CREATE_SPARSE: u64 = 1 << 29;
const GEM_LIST_HANDLES_IS_IMPORT: u32 = 1;
const DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT: u32 = 1 << 1;
const VM_UPDATE_WAIT_NANOSECONDS: i64 = 5_000_000_000;
const CTX_ALLOC: u32 = 1;
const CTX_FREE: u32 = 2;
const CHUNK_IB: u32 = 1;
const CHUNK_SYNCOBJ_TIMELINE_SIGNAL: u32 = 9;

/// DRM hardware IP selected for one opaque native command stream.
pub(super) const HW_IP_COMPUTE: u32 = 1;
/// DRM hardware IP selected for one opaque SDMA command stream.
pub(super) const HW_IP_DMA: u32 = 2;

/// One DRM command submission target. Ring indices are scoped to an IP type.
#[derive(Clone, Copy)]
pub(super) struct CommandEngine {
    pub(super) ip_type: u32,
    pub(super) ring: u32,
}

/// DRM request to release a GEM handle.
#[repr(C)]
#[derive(Default)]
struct GemClose {
    handle: u32,
    pad: u32,
}

/// DRM PRIME conversion between a descriptor and GEM handle.
#[repr(C)]
#[derive(Default)]
struct PrimeHandle {
    handle: u32,
    flags: u32,
    descriptor: i32,
}

/// `UALink` fabric handle import or export request.
#[repr(C)]
#[derive(Default)]
struct UalinkHandle {
    operation: u32,
    flags: u32,
    handle: [u64; 2],
}

const _: () = assert!(std::mem::size_of::<UalinkHandle>() == 24);

/// Exports a process-local GEM handle as a 128-bit `UALink` fabric handle.
pub(super) fn export_fabric_handle(file: &File, gem: u32) -> io::Result<[u8; 16]> {
    if gem == 0 {
        return Err(io::Error::from(io::ErrorKind::InvalidInput));
    }
    let mut body = UalinkHandle {
        handle: [u64::from(gem), 0],
        ..UalinkHandle::default()
    };
    call(file, AMDGPU_UALINK_HANDLE, &mut body)?;
    // The ioctl overlays its 16-byte output on the start of the input union.
    let mut result = [0; 16];
    result[..4].copy_from_slice(&body.operation.to_ne_bytes());
    result[4..8].copy_from_slice(&body.flags.to_ne_bytes());
    result[8..].copy_from_slice(&body.handle[0].to_ne_bytes());
    Ok(result)
}

/// Imports a fabric handle and owns the DMA-BUF descriptor returned by DRM.
pub(super) fn import_fabric_handle(file: &File, fabric: [u8; 16]) -> io::Result<File> {
    let mut body = UalinkHandle {
        operation: 1,
        handle: [
            u64::from_ne_bytes(
                fabric[..8]
                    .try_into()
                    .map_err(|_| io::ErrorKind::InvalidData)?,
            ),
            u64::from_ne_bytes(
                fabric[8..]
                    .try_into()
                    .map_err(|_| io::ErrorKind::InvalidData)?,
            ),
        ],
        ..UalinkHandle::default()
    };
    call(file, AMDGPU_UALINK_HANDLE, &mut body)?;
    // The output union's first u32 is an owned DMA-BUF file descriptor.
    let descriptor =
        i32::try_from(body.operation).map_err(|_| io::Error::from(io::ErrorKind::InvalidData))?;
    // SAFETY: A successful ioctl transferred a new descriptor to this process.
    Ok(unsafe { File::from_raw_fd(descriptor) })
}

/// DRM registration of caller-owned host pages as a GEM object.
#[repr(C)]
#[derive(Default)]
struct GemUserptr {
    address: u64,
    size: u64,
    flags: u32,
    handle: u32,
}

/// DRM VM operation and its persisting L2 size argument.
#[repr(C)]
#[derive(Default)]
struct VmControl {
    operation: u32,
    size_bytes: u32,
}

/// Sets the native process-VM persisting L2 reservation through the render file
/// that owns the KFD VM. The request has no user-memory lifetime after return.
pub(super) fn set_persisting_l2_cache_size(file: &File, size_bytes: u32) -> io::Result<()> {
    call(
        file,
        AMDGPU_VM,
        &mut VmControl {
            operation: AMDGPU_VM_OP_GL2_PERSISTING_L2_CACHE,
            size_bytes,
        },
    )
}

/// DRM information query with a caller-owned result buffer.
#[repr(C)]
#[derive(Default)]
struct AmdgpuInfoQuery {
    return_pointer: u64,
    return_size: u32,
    query: u32,
    payload: [u32; 4],
}

/// Last fault cached for the render file's GPU VM.
#[repr(C)]
#[derive(Default)]
struct GpuVmFault {
    address: u64,
    status: u32,
    vmhub: u32,
}

pub(super) fn query_vm_fault(file: &File) -> io::Result<bool> {
    let mut fault = GpuVmFault::default();
    let mut query = AmdgpuInfoQuery {
        return_pointer: (&raw mut fault) as u64,
        return_size: u32::try_from(std::mem::size_of::<GpuVmFault>())
            .map_err(|_| io::Error::from(io::ErrorKind::InvalidData))?,
        query: AMDGPU_INFO_GPUVM_FAULT,
        ..AmdgpuInfoQuery::default()
    };
    call(file, AMDGPU_INFO, &mut query)?;
    Ok(fault.status != 0)
}

/// DRM hardware IP capabilities and available ring mask.
#[repr(C)]
#[derive(Default)]
struct HwIpInfo {
    version_major: u32,
    version_minor: u32,
    capabilities: u64,
    ib_start_alignment: u32,
    ib_size_alignment: u32,
    available_rings: u32,
    discovery_version: u32,
    userq_slots: u32,
}

/// Returns the DRM ring bitmask for DMA IP instance zero. This is the ring
/// namespace used by `AMDGPU_CS` and `AMDGPU_WAIT_CS`.
pub(super) fn sdma_available_rings(file: &File) -> io::Result<u32> {
    let mut info = HwIpInfo::default();
    let mut query = AmdgpuInfoQuery {
        return_pointer: (&raw mut info) as u64,
        return_size: u32::try_from(std::mem::size_of::<HwIpInfo>())
            .map_err(|_| io::Error::from(io::ErrorKind::InvalidData))?,
        query: AMDGPU_INFO_HW_IP_INFO,
        payload: [HW_IP_DMA, 0, 0, 0],
    };
    call(file, AMDGPU_INFO, &mut query)?;
    Ok(info.available_rings)
}

/// Stable prefix of `drm_amdgpu_info_device` from the DRM UAPI.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct DeviceInfoPrefix {
    pub(super) device_id: u32,
    chip_revision: u32,
    pub(super) external_revision: u32,
    pci_revision: u32,
    pub(super) family_id: u32,
    shader_engine_count: u32,
    shader_arrays_per_engine: u32,
    pub(super) gpu_counter_frequency_khz: u32,
}

pub(super) fn device_info_prefix(file: &File) -> io::Result<DeviceInfoPrefix> {
    let mut info = DeviceInfoPrefix::default();
    let mut query = AmdgpuInfoQuery {
        return_pointer: (&raw mut info) as u64,
        return_size: u32::try_from(std::mem::size_of::<DeviceInfoPrefix>())
            .map_err(|_| io::Error::from(io::ErrorKind::InvalidData))?,
        query: AMDGPU_INFO_DEV_INFO,
        ..AmdgpuInfoQuery::default()
    };
    call(file, AMDGPU_INFO, &mut query)?;
    Ok(info)
}

/// Prefix of DRM device information through the function mode in `ids_flags`.
#[repr(C)]
#[derive(Default)]
struct DeviceModeInfo {
    prefix: DeviceInfoPrefix,
    clocks_and_geometry: [u64; 13],
    ids_flags: u64,
}

pub(super) fn has_hdp_remap(file: &File, device_id: u32) -> io::Result<bool> {
    let mut info = DeviceModeInfo {
        // A truncated response must not be mistaken for a physical function.
        ids_flags: u64::MAX,
        ..DeviceModeInfo::default()
    };
    let mut query = AmdgpuInfoQuery {
        return_pointer: (&raw mut info) as u64,
        return_size: u32::try_from(std::mem::size_of::<DeviceModeInfo>())
            .map_err(|_| io::Error::from(io::ErrorKind::InvalidData))?,
        query: AMDGPU_INFO_DEV_INFO,
        ..AmdgpuInfoQuery::default()
    };
    call(file, AMDGPU_INFO, &mut query)?;
    if info.prefix.device_id != device_id {
        return Err(io::Error::from(io::ErrorKind::InvalidData));
    }
    // AMDGPU_IDS_FLAGS_MODE_PF and MODE_PT can expose the remap. MODE_VF
    // and unknown modes remain unavailable even with a full-size BAR.
    Ok(matches!((info.ids_flags & 0x300) >> 8, 0 | 2))
}

/// Completes a posted write on GPUs whose HDP register cannot be read.
pub(super) fn timestamp_posting_read(file: &File) -> io::Result<()> {
    let mut timestamp = 0_u64;
    let mut query = AmdgpuInfoQuery {
        return_pointer: (&raw mut timestamp) as u64,
        return_size: 8,
        query: AMDGPU_INFO_TIMESTAMP,
        ..AmdgpuInfoQuery::default()
    };
    loop {
        match call(file, AMDGPU_INFO, &mut query) {
            Err(e) if e.kind() == io::ErrorKind::Interrupted => (),
            result => return result,
        }
    }
}

/// Original GEM creation parameters reported by DRM.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct GemCreateInfo {
    pub(super) size: u64,
    pub(super) alignment: u64,
    pub(super) domains: u64,
    pub(super) flags: u64,
}

/// Operation on one GEM handle with a caller-owned result buffer.
#[repr(C)]
#[derive(Default)]
struct GemOp {
    handle: u32,
    operation: u32,
    value: u64,
    count: u32,
    padding: u32,
}

/// GEM handle metadata returned by the DRM handle list.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct GemHandleInfo {
    pub(super) handle: u32,
    flags: u32,
    pub(super) size: u64,
    pub(super) domains: u64,
    pub(super) create_flags: u64,
    pub(super) alignment: u64,
}

impl GemHandleInfo {
    pub(super) fn is_imported(self) -> bool {
        self.flags & GEM_LIST_HANDLES_IS_IMPORT != 0
    }
}

/// DRM handle list request with a caller-owned output array.
#[repr(C)]
#[derive(Default)]
struct GemListHandles {
    entries: u64,
    count: u32,
    padding: u32,
}

/// DRM GPU virtual-address map or unmap request.
#[repr(C)]
#[derive(Default)]
struct GemVa {
    handle: u32,
    pad: u32,
    operation: u32,
    flags: u32,
    address: u64,
    offset: u64,
    size: u64,
    timeline_point: u64,
    timeline_syncobj: u32,
    input_syncobj_count: u32,
    input_syncobjs: u64,
}

/// DRM synchronization object creation request.
#[repr(C)]
#[derive(Default)]
struct SyncobjCreate {
    handle: u32,
    flags: u32,
}

/// DRM synchronization object destruction request.
#[repr(C)]
#[derive(Default)]
struct SyncobjDestroy {
    handle: u32,
    pad: u32,
}

/// DRM timeline wait request and first signaled index.
#[repr(C)]
struct SyncobjTimelineWait {
    handles: u64,
    points: u64,
    timeout_nanoseconds: i64,
    count: u32,
    flags: u32,
    first_signaled: u32,
    pad: u32,
    deadline_nanoseconds: u64,
}

/// Request half of DRM command context creation or release.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct ContextInput {
    operation: u32,
    flags: u32,
    context_id: u32,
    priority: i32,
}

/// Result half of DRM command context creation or release.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct ContextOutput {
    context_id: u32,
    pad: u32,
}

/// Overlapping input and output halves of the DRM context ioctl.
#[repr(C)]
union Context {
    input: ContextInput,
    output: ContextOutput,
}

/// Request half of a DRM command-stream submission.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CommandStreamInput {
    context_id: u32,
    bo_list_handle: u32,
    chunk_count: u32,
    flags: u32,
    chunks: u64,
}

/// Overlapping submission request and returned sequence number.
#[repr(C)]
union CommandStream {
    input: CommandStreamInput,
    sequence: u64,
}

/// One typed chunk in a DRM command-stream submission.
#[repr(C)]
struct CommandChunk {
    kind: u32,
    length_dwords: u32,
    data: u64,
}

/// Command buffer location and hardware engine selection.
#[repr(C)]
struct IndirectBuffer {
    pad: u32,
    flags: u32,
    address: u64,
    byte_length: u32,
    ip_type: u32,
    ip_instance: u32,
    ring: u32,
}

/// Timeline point signaled by a command-stream submission.
#[repr(C)]
struct TimelineSignal {
    handle: u32,
    flags: u32,
    point: u64,
}

/// DRM command completion wait by context and sequence.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CommandWaitInput {
    sequence: u64,
    absolute_deadline_nanoseconds: u64,
    ip_type: u32,
    ip_instance: u32,
    ring: u32,
    context_id: u32,
}

/// Overlapping command wait request and busy result.
#[repr(C)]
union CommandWait {
    input: CommandWaitInput,
    busy: u64,
}

#[cfg(test)]
#[derive(Debug)]
pub(super) enum TestCall {
    QuerySdmaRings(Result<u32, i32>),
    QueryVmFault(Result<u32, i32>),
    QueryDeviceMode(Result<(u32, u64), i32>),
    ReadTimestamp(Result<(), i32>),
    SetPersistingL2CacheSize(u32, Result<(), i32>),
    CreateSyncobj(u32),
    FailCreateSyncobj(i32),
    DestroySyncobj,
    FailDestroySyncobj(i32),
    CreateContext(u32),
    FailCreateContext(i32),
    DestroyContext,
    FailDestroyContext(i32),
    Submit(Result<u64, i32>),
    SubmitOnRing(u32, Result<u64, i32>),
    WaitSubmission(Result<bool, i32>),
    WaitSubmissionOnRing(u32, Result<bool, i32>),
    WaitTimeline(Result<bool, i32>),
    RegisterUserptr {
        address: u64,
        size: u64,
        handle: u32,
        errno: Option<i32>,
    },
    ExportFabric {
        gem: u32,
        value: [u8; 16],
    },
    ImportFabric {
        value: [u8; 16],
        file: File,
    },
    OpenRender(u32),
    GemInfo(u32, GemCreateInfo),
    ListGems(&'static [(u32, bool)]),
    ImportGem(u32),
    CloseGem(Result<(), i32>),
    Map(Result<(), i32>),
    Unmap(Result<(), i32>),
    Wait(Result<(), i32>),
}

#[cfg(test)]
thread_local! {
    static SCRIPT: std::cell::RefCell<Option<std::collections::VecDeque<TestCall>>> =
        const { std::cell::RefCell::new(None) };
}

/// A qualification import opens a fresh GEM namespace. Never open the
/// machine's actual render node while its DRM calls are scripted.
#[cfg(test)]
pub(super) fn scripted_render(minor: u32) -> Option<io::Result<File>> {
    SCRIPT.with(|script| {
        let mut script = script.borrow_mut();
        let next = script.as_mut()?.pop_front();
        assert!(
            matches!(next, Some(TestCall::OpenRender(expected)) if expected == minor),
            "unexpected renderD{minor} open for {next:?}"
        );
        Some(File::open("/dev/null"))
    })
}

/// Run a native-owner test with a typed, ordered DRM reply script. Every
/// expected ioctl must be consumed before the test returns.
#[cfg(test)]
#[allow(clippy::panic, reason = "a mismatched test ioctl is a test failure")]
pub(super) fn with_script<R>(
    steps: impl IntoIterator<Item = TestCall>,
    run: impl FnOnce() -> R,
) -> R {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            SCRIPT.with(|script| {
                script.replace(None);
            });
        }
    }
    SCRIPT.with(|script| {
        assert!(script.replace(Some(steps.into_iter().collect())).is_none());
    });
    let reset = Reset;
    let result = run();
    SCRIPT.with(|script| {
        let remaining = script.borrow();
        assert!(
            remaining
                .as_ref()
                .is_some_and(std::collections::VecDeque::is_empty),
            "unconsumed DRM test calls: {remaining:?}"
        );
    });
    drop(reset);
    result
}

#[cfg(test)]
#[allow(
    clippy::panic,
    clippy::expect_used,
    reason = "a mismatched test ioctl is a test failure"
)]
fn scripted_vm_control(
    body: &mut dyn std::any::Any,
    expected: u32,
    reply: Result<(), i32>,
) -> io::Result<()> {
    let record = body
        .downcast_ref::<VmControl>()
        .expect("DRM VM control body");
    assert_eq!(record.operation, AMDGPU_VM_OP_GL2_PERSISTING_L2_CACHE);
    assert_eq!(record.size_bytes, expected);
    reply.map_err(io::Error::from_raw_os_error)
}

#[cfg(test)]
#[allow(
    unsafe_code,
    clippy::expect_used,
    reason = "the scripted ioctl inspects live request buffers owned by its caller"
)]
fn scripted_submission_ring(body: &mut dyn std::any::Any, ring: u32) {
    let record = body
        .downcast_ref::<CommandStream>()
        .expect("DRM command submission body");
    // SAFETY: submit_indirect_buffer owns the live chunk array and IB record
    // throughout this synchronous scripted ioctl call.
    let input = unsafe { record.input };
    assert_eq!(input.chunk_count, 2);
    let chunk_address = unsafe { *(input.chunks as *const u64) };
    let chunk = unsafe { &*(chunk_address as *const CommandChunk) };
    assert_eq!(chunk.kind, CHUNK_IB);
    let ib = unsafe { &*(chunk.data as *const IndirectBuffer) };
    assert_eq!(ib.ring, ring);
}

#[cfg(test)]
#[allow(
    clippy::panic,
    clippy::expect_used,
    clippy::too_many_lines,
    reason = "a mismatched test ioctl is a test failure"
)]
fn scripted_call<T: 'static>(request: u64, body: &mut T) -> Option<io::Result<()>> {
    use std::any::Any;
    SCRIPT.with(|script| {
        let mut script = script.borrow_mut();
        let steps = script.as_mut()?;
        let step = steps
            .pop_front()
            .expect("unexpected DRM ioctl after script");
        let body = body as &mut dyn Any;
        let reply = match (request, step) {
            (AMDGPU_INFO, TestCall::QuerySdmaRings(reply)) => {
                let query = body
                    .downcast_ref::<AmdgpuInfoQuery>()
                    .expect("DRM info query body");
                assert_eq!(query.query, AMDGPU_INFO_HW_IP_INFO);
                assert_eq!(query.payload[..2], [HW_IP_DMA, 0]);
                assert_eq!(query.return_size as usize, std::mem::size_of::<HwIpInfo>());
                match reply {
                    Ok(mask) => {
                        // SAFETY: sdma_available_rings owns this output record
                        // throughout the synchronous scripted ioctl call.
                        let info = unsafe { &mut *(query.return_pointer as *mut HwIpInfo) };
                        info.available_rings = mask;
                        Ok(())
                    }
                    Err(errno) => Err(io::Error::from_raw_os_error(errno)),
                }
            }
            (AMDGPU_INFO, TestCall::QueryVmFault(reply)) => {
                let query = body
                    .downcast_ref::<AmdgpuInfoQuery>()
                    .expect("DRM info query body");
                assert_eq!(query.query, AMDGPU_INFO_GPUVM_FAULT);
                assert_eq!(query.payload, [0; 4]);
                assert_eq!(
                    query.return_size as usize,
                    std::mem::size_of::<GpuVmFault>()
                );
                reply.map_err(io::Error::from_raw_os_error).map(|status| {
                    // SAFETY: query_vm_fault lends its output until this call returns.
                    let fault = unsafe { &mut *(query.return_pointer as *mut GpuVmFault) };
                    fault.status = status;
                })
            }
            (AMDGPU_INFO, TestCall::QueryDeviceMode(reply)) => {
                let query = body
                    .downcast_ref::<AmdgpuInfoQuery>()
                    .expect("DRM info query body");
                assert_eq!(query.query, AMDGPU_INFO_DEV_INFO);
                assert_eq!(query.payload, [0; 4]);
                assert_eq!(
                    query.return_size as usize,
                    std::mem::size_of::<DeviceModeInfo>()
                );
                reply
                    .map_err(io::Error::from_raw_os_error)
                    .map(|(device, flags)| {
                        // SAFETY: has_hdp_remap lends its output until this call returns.
                        let info = unsafe { &mut *(query.return_pointer as *mut DeviceModeInfo) };
                        info.prefix.device_id = device;
                        info.ids_flags = flags;
                    })
            }
            (AMDGPU_INFO, TestCall::ReadTimestamp(reply)) => {
                let query = body
                    .downcast_ref::<AmdgpuInfoQuery>()
                    .expect("DRM timestamp query");
                assert_eq!(query.query, AMDGPU_INFO_TIMESTAMP);
                assert_eq!(query.payload, [0; 4]);
                assert_eq!(query.return_size, 8);
                assert_ne!(query.return_pointer, 0);
                reply.map_err(io::Error::from_raw_os_error)
            }
            (AMDGPU_VM, TestCall::SetPersistingL2CacheSize(expected, reply)) => {
                scripted_vm_control(body, expected, reply)
            }
            (SYNCOBJ_CREATE, TestCall::CreateSyncobj(handle)) => {
                body.downcast_mut::<SyncobjCreate>()
                    .expect("DRM syncobj create body")
                    .handle = handle;
                Ok(())
            }
            (SYNCOBJ_DESTROY, TestCall::DestroySyncobj) => Ok(()),
            (SYNCOBJ_CREATE, TestCall::FailCreateSyncobj(errno))
            | (SYNCOBJ_DESTROY, TestCall::FailDestroySyncobj(errno)) => {
                Err(io::Error::from_raw_os_error(errno))
            }
            (AMDGPU_CTX, TestCall::CreateContext(context_id))
                if body
                    .downcast_ref::<Context>()
                    .is_some_and(|record| unsafe { record.input.operation == CTX_ALLOC }) =>
            {
                body.downcast_mut::<Context>()
                    .expect("DRM context create body")
                    .output = ContextOutput { context_id, pad: 0 };
                Ok(())
            }
            (AMDGPU_CTX, TestCall::FailCreateContext(errno))
                if body
                    .downcast_ref::<Context>()
                    .is_some_and(|record| unsafe { record.input.operation == CTX_ALLOC }) =>
            {
                Err(io::Error::from_raw_os_error(errno))
            }
            (AMDGPU_CTX, TestCall::FailDestroyContext(errno))
                if body
                    .downcast_ref::<Context>()
                    .is_some_and(|record| unsafe { record.input.operation == CTX_FREE }) =>
            {
                Err(io::Error::from_raw_os_error(errno))
            }
            (AMDGPU_CTX, TestCall::DestroyContext)
                if body
                    .downcast_ref::<Context>()
                    .is_some_and(|record| unsafe { record.input.operation == CTX_FREE }) =>
            {
                Ok(())
            }
            (AMDGPU_CS, TestCall::Submit(reply)) => match reply {
                Ok(sequence) => {
                    body.downcast_mut::<CommandStream>()
                        .expect("DRM command submission body")
                        .sequence = sequence;
                    Ok(())
                }
                Err(errno) => Err(io::Error::from_raw_os_error(errno)),
            },
            (AMDGPU_CS, TestCall::SubmitOnRing(ring, reply)) => {
                scripted_submission_ring(body, ring);
                match reply {
                    Ok(sequence) => {
                        body.downcast_mut::<CommandStream>()
                            .expect("DRM command submission body")
                            .sequence = sequence;
                        Ok(())
                    }
                    Err(errno) => Err(io::Error::from_raw_os_error(errno)),
                }
            }
            (AMDGPU_WAIT_CS, TestCall::WaitSubmission(reply)) => match reply {
                Ok(retired) => {
                    body.downcast_mut::<CommandWait>()
                        .expect("DRM command wait body")
                        .busy = u64::from(!retired);
                    Ok(())
                }
                Err(errno) => Err(io::Error::from_raw_os_error(errno)),
            },
            (AMDGPU_WAIT_CS, TestCall::WaitSubmissionOnRing(ring, reply)) => {
                let record = body
                    .downcast_ref::<CommandWait>()
                    .expect("DRM command wait body");
                // SAFETY: wait_submission initialized the input arm before
                // this synchronous scripted ioctl call.
                assert_eq!(unsafe { record.input.ring }, ring);
                match reply {
                    Ok(retired) => {
                        body.downcast_mut::<CommandWait>()
                            .expect("DRM command wait body")
                            .busy = u64::from(!retired);
                        Ok(())
                    }
                    Err(errno) => Err(io::Error::from_raw_os_error(errno)),
                }
            }
            (SYNCOBJ_TIMELINE_WAIT, TestCall::WaitTimeline(reply)) => {
                reply.map(|_| ()).map_err(io::Error::from_raw_os_error)
            }
            (
                AMDGPU_GEM_USERPTR,
                TestCall::RegisterUserptr {
                    address,
                    size,
                    handle,
                    errno,
                },
            ) => {
                let request = body.downcast_mut::<GemUserptr>().expect("DRM USERPTR body");
                assert_eq!((request.address, request.size), (address, size));
                assert_eq!(
                    request.flags,
                    AMDGPU_GEM_USERPTR_REGISTER | AMDGPU_GEM_USERPTR_VALIDATE
                );
                assert_eq!(request.handle, 0);
                request.handle = handle;
                errno.map_or(Ok(()), |code| Err(io::Error::from_raw_os_error(code)))
            }
            (AMDGPU_UALINK_HANDLE, TestCall::ExportFabric { gem, value }) => {
                let args = body
                    .downcast_mut::<UalinkHandle>()
                    .expect("DRM fabric export");
                assert_eq!(
                    (args.operation, args.flags, args.handle),
                    (0, 0, [u64::from(gem), 0])
                );
                // The UAPI returns 16 opaque bytes at the start of the union.
                args.operation = u32::from_ne_bytes(value[..4].try_into().expect("first word"));
                args.flags = u32::from_ne_bytes(value[4..8].try_into().expect("second word"));
                args.handle[0] = u64::from_ne_bytes(value[8..].try_into().expect("upper half"));
                Ok(())
            }
            (AMDGPU_UALINK_HANDLE, TestCall::ImportFabric { value, file }) => {
                use std::os::fd::IntoRawFd;
                let args = body
                    .downcast_mut::<UalinkHandle>()
                    .expect("DRM fabric import");
                assert_eq!((args.operation, args.flags), (1, 0));
                assert_eq!(args.handle[0].to_ne_bytes(), value[..8]);
                assert_eq!(args.handle[1].to_ne_bytes(), value[8..]);
                args.operation = u32::try_from(file.into_raw_fd()).expect("owned descriptor");
                Ok(())
            }
            (AMDGPU_GEM_OP, TestCall::GemInfo(handle, info)) => {
                let args = body.downcast_ref::<GemOp>().expect("DRM GEM query");
                assert_eq!(args.operation, AMDGPU_GEM_OP_GET_GEM_CREATE_INFO);
                assert_eq!(args.handle, handle);
                // SAFETY: gem_create_info lends its local output record for this call.
                unsafe { (args.value as *mut GemCreateInfo).write(info) };
                Ok(())
            }
            (AMDGPU_GEM_LIST_HANDLES, TestCall::ListGems(entries)) => {
                let args = body.downcast_mut::<GemListHandles>().expect("DRM GEM list");
                if entries.len() <= args.count as usize {
                    for (index, &(handle, imported)) in entries.iter().enumerate() {
                        let flags = if imported {
                            GEM_LIST_HANDLES_IS_IMPORT
                        } else {
                            0
                        };
                        // SAFETY: list_gem_handles lends count writable entries.
                        // The size check excludes a null query buffer for every write.
                        unsafe {
                            (args.entries as *mut GemHandleInfo)
                                .add(index)
                                .write(GemHandleInfo {
                                    handle,
                                    flags,
                                    ..GemHandleInfo::default()
                                });
                        }
                    }
                }
                args.count = u32::try_from(entries.len()).expect("scripted GEM count");
                Ok(())
            }
            (PRIME_FD_TO_HANDLE, TestCall::ImportGem(handle)) => {
                body.downcast_mut::<PrimeHandle>()
                    .expect("DRM import body")
                    .handle = handle;
                Ok(())
            }
            (AMDGPU_GEM_VA, TestCall::Map(reply))
                if body
                    .downcast_ref::<GemVa>()
                    .is_some_and(|record| record.operation == AMDGPU_VA_OP_MAP) =>
            {
                reply.map_err(io::Error::from_raw_os_error)
            }
            (AMDGPU_GEM_VA, TestCall::Unmap(reply))
                if body
                    .downcast_ref::<GemVa>()
                    .is_some_and(|record| record.operation == AMDGPU_VA_OP_UNMAP) =>
            {
                reply.map_err(io::Error::from_raw_os_error)
            }
            (SYNCOBJ_TIMELINE_WAIT, TestCall::Wait(reply))
            | (GEM_CLOSE, TestCall::CloseGem(reply)) => reply.map_err(io::Error::from_raw_os_error),
            (request, step) => panic!("unexpected DRM ioctl {request:#x} for {step:?}"),
        };
        Some(reply)
    })
}

fn call<T: 'static>(file: &File, request: u64, body: &mut T) -> io::Result<()> {
    #[cfg(test)]
    if let Some(reply) = scripted_call(request, body) {
        return reply;
    }
    // SAFETY: Every caller supplies the exact repr(C) body for this request and
    // keeps it writable for the duration of the synchronous ioctl.
    let result = unsafe {
        ioctl(
            file.as_raw_fd(),
            request as c_ulong,
            ptr::from_mut(body).cast::<c_void>(),
        )
    };
    if result == -1 {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}

/// Allocates one private DRM context on the render file bound to the KFD VM.
pub(super) fn create_context(file: &File) -> io::Result<u32> {
    let mut body = Context {
        input: ContextInput {
            operation: CTX_ALLOC,
            ..ContextInput::default()
        },
    };
    call(file, AMDGPU_CTX, &mut body)?;
    // SAFETY: successful context allocation writes the documented output arm.
    let context_id = unsafe { body.output.context_id };
    if context_id == 0 {
        return Err(io::Error::from(io::ErrorKind::InvalidData));
    }
    Ok(context_id)
}

/// Frees one private DRM context after every command stream retires.
pub(super) fn destroy_context(file: &File, context_id: u32) -> io::Result<()> {
    call(
        file,
        AMDGPU_CTX,
        &mut Context {
            input: ContextInput {
                operation: CTX_FREE,
                context_id,
                ..ContextInput::default()
            },
        },
    )
}

/// Submits a caller-owned native indirect buffer without touching its bytes.
///
/// The returned sequence starts at one in a newly allocated DRM context. An
/// `EFAULT` result is ambiguous: DRM can enqueue before ioctl output copyout.
/// The owner must conservatively publish and track that possible submission.
pub(super) fn submit_indirect_buffer(
    file: &File,
    context_id: u32,
    engine: CommandEngine,
    address: u64,
    byte_length: u32,
    completion_syncobj: u32,
    completion_point: u64,
) -> io::Result<u64> {
    let buffer = IndirectBuffer {
        pad: 0,
        flags: 0,
        address,
        byte_length,
        ip_type: engine.ip_type,
        ip_instance: 0,
        ring: engine.ring,
    };
    let completion = TimelineSignal {
        handle: completion_syncobj,
        flags: 0,
        point: completion_point,
    };
    let chunks = [
        CommandChunk {
            kind: CHUNK_IB,
            length_dwords: 8,
            data: ptr::from_ref(&buffer) as u64,
        },
        CommandChunk {
            kind: CHUNK_SYNCOBJ_TIMELINE_SIGNAL,
            length_dwords: 4,
            data: ptr::from_ref(&completion) as u64,
        },
    ];
    let chunk_addresses = [
        ptr::from_ref(&chunks[0]) as u64,
        ptr::from_ref(&chunks[1]) as u64,
    ];
    let mut body = CommandStream {
        input: CommandStreamInput {
            context_id,
            chunk_count: 2,
            chunks: chunk_addresses.as_ptr() as u64,
            ..CommandStreamInput::default()
        },
    };
    call(file, AMDGPU_CS, &mut body)?;
    // SAFETY: successful CS submission writes the documented sequence arm.
    Ok(unsafe { body.sequence })
}

/// Performs one DRM fence wait. `None` requests an infinite wait.
pub(super) fn wait_submission(
    file: &File,
    context_id: u32,
    engine: CommandEngine,
    sequence: u64,
    timeout_nanoseconds: Option<u64>,
) -> io::Result<bool> {
    let deadline = if let Some(timeout) = timeout_nanoseconds {
        let mut now = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: libc fills its own timespec representation.
        if unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &raw mut now) } != 0 {
            return Err(io::Error::last_os_error());
        }
        let now = u64::try_from(now.tv_sec)
            .ok()
            .and_then(|seconds| seconds.checked_mul(1_000_000_000))
            .and_then(|value| value.checked_add(u64::try_from(now.tv_nsec).ok()?))
            .ok_or_else(|| io::Error::from(io::ErrorKind::InvalidData))?;
        now.saturating_add(timeout).min(i64::MAX as u64)
    } else {
        u64::MAX
    };
    let mut body = CommandWait {
        input: CommandWaitInput {
            sequence,
            absolute_deadline_nanoseconds: deadline,
            ip_type: engine.ip_type,
            ring: engine.ring,
            context_id,
            ..CommandWaitInput::default()
        },
    };
    call(file, AMDGPU_WAIT_CS, &mut body)?;
    // SAFETY: successful WAIT_CS writes the documented busy status arm.
    Ok(unsafe { body.busy == 0 })
}

/// Waits for a preattached timeline point; a timeout leaves native work live.
pub(super) fn wait_timeline_point(
    file: &File,
    handle: u32,
    point: u64,
    timeout_nanoseconds: Option<u64>,
) -> io::Result<bool> {
    let deadline = if let Some(timeout) = timeout_nanoseconds {
        let mut now = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: libc fills its own timespec representation.
        if unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &raw mut now) } != 0 {
            return Err(io::Error::last_os_error());
        }
        let now = now
            .tv_sec
            .checked_mul(1_000_000_000)
            .and_then(|value| value.checked_add(now.tv_nsec))
            .ok_or_else(|| io::Error::from(io::ErrorKind::InvalidData))?;
        now.saturating_add(i64::try_from(timeout).unwrap_or(i64::MAX))
    } else {
        i64::MAX
    };
    let handles = [handle];
    let points = [point];
    let mut body = SyncobjTimelineWait {
        handles: handles.as_ptr() as u64,
        points: points.as_ptr() as u64,
        timeout_nanoseconds: deadline,
        count: 1,
        flags: DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT,
        first_signaled: 0,
        pad: 0,
        deadline_nanoseconds: 0,
    };
    match call(file, SYNCOBJ_TIMELINE_WAIT, &mut body) {
        Ok(()) => Ok(true),
        Err(error) if matches!(error.raw_os_error(), Some(errno::ETIME | errno::ETIMEDOUT)) => {
            Ok(false)
        }
        Err(error) => Err(error),
    }
}

pub(super) fn create_syncobj(file: &File) -> io::Result<u32> {
    let mut body = SyncobjCreate::default();
    call(file, SYNCOBJ_CREATE, &mut body)?;
    if body.handle == 0 {
        return Err(io::Error::from(io::ErrorKind::InvalidData));
    }
    Ok(body.handle)
}

pub(super) fn destroy_syncobj(file: &File, handle: u32) -> io::Result<()> {
    if handle == 0 {
        return Ok(());
    }
    call(
        file,
        SYNCOBJ_DESTROY,
        &mut SyncobjDestroy { handle, pad: 0 },
    )
}

pub(super) fn import_dma_buf(file: &File, descriptor: i32) -> io::Result<u32> {
    if descriptor < 0 {
        return Err(io::Error::from(io::ErrorKind::InvalidInput));
    }
    let mut body = PrimeHandle {
        descriptor,
        ..PrimeHandle::default()
    };
    call(file, PRIME_FD_TO_HANDLE, &mut body)?;
    if body.handle == 0 {
        return Err(io::Error::from(io::ErrorKind::InvalidData));
    }
    Ok(body.handle)
}

/// Returns immutable creation facts for a handle in this render file.
pub(super) fn gem_create_info(file: &File, handle: u32) -> io::Result<GemCreateInfo> {
    let mut info = GemCreateInfo::default();
    call(
        file,
        AMDGPU_GEM_OP,
        &mut GemOp {
            handle,
            operation: AMDGPU_GEM_OP_GET_GEM_CREATE_INFO,
            value: ptr::from_mut(&mut info) as u64,
            ..GemOp::default()
        },
    )?;
    Ok(info)
}

/// Reports the number of handles, writing the snapshot only when it fits.
pub(super) fn list_gem_handles(file: &File, entries: &mut [GemHandleInfo]) -> io::Result<usize> {
    let count =
        u32::try_from(entries.len()).map_err(|_| io::Error::from(io::ErrorKind::InvalidInput))?;
    let mut args = GemListHandles {
        entries: if entries.is_empty() {
            0
        } else {
            entries.as_mut_ptr() as u64
        },
        count,
        ..GemListHandles::default()
    };
    call(file, AMDGPU_GEM_LIST_HANDLES, &mut args)?;
    Ok(args.count as usize)
}

/// A cold activation probe; unsupported ioctls keep IMPORT unadvertised.
pub(super) fn supports_system_dma_buf_import(file: &File) -> bool {
    list_gem_handles(file, &mut []).is_ok()
        && gem_create_info(file, 0)
            .is_err_and(|source| source.raw_os_error() == Some(errno::ENOENT))
}

/// Registers a borrowed, page-aligned host extent in this render VM. The
/// caller retains the pages through GEM close and owns the returned handle.
///
/// # Safety
/// The complete host page range must remain mapped and accessible until GEM
/// close or final closure of the render file.
#[allow(unsafe_code)]
pub(super) unsafe fn register_userptr(
    file: &File,
    address: u64,
    size: u64,
    handle: &mut u32,
) -> io::Result<()> {
    let mut body = GemUserptr {
        address,
        size,
        flags: AMDGPU_GEM_USERPTR_REGISTER | AMDGPU_GEM_USERPTR_VALIDATE,
        ..GemUserptr::default()
    };
    let result = call(file, AMDGPU_GEM_USERPTR, &mut body);
    *handle = body.handle;
    result?;
    if *handle == 0 {
        return Err(io::Error::from(io::ErrorKind::InvalidData));
    }
    Ok(())
}

pub(super) fn close_gem(file: &File, handle: u32) -> io::Result<()> {
    if handle == 0 {
        return Ok(());
    }
    call(file, GEM_CLOSE, &mut GemClose { handle, pad: 0 })
}

#[allow(
    clippy::too_many_arguments,
    reason = "keep the raw GEM VA ioctl fields explicit at its only call boundary"
)]
pub(super) fn map(
    file: &File,
    handle: u32,
    address: u64,
    offset: u64,
    size: u64,
    permission_bits: u32,
    timeline_syncobj: u32,
    timeline_point: u64,
) -> io::Result<()> {
    map_with_cache(
        file,
        handle,
        address,
        offset,
        size,
        permission_bits,
        false,
        timeline_syncobj,
        timeline_point,
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "keep DRM VA fields explicit at the native registration boundary"
)]
pub(super) fn map_with_cache(
    file: &File,
    handle: u32,
    address: u64,
    offset: u64,
    size: u64,
    permission_bits: u32,
    uncached: bool,
    timeline_syncobj: u32,
    timeline_point: u64,
) -> io::Result<()> {
    if permission_bits & !7 != 0 {
        return Err(io::Error::from(io::ErrorKind::InvalidInput));
    }
    let flags = if permission_bits & 1 != 0 {
        AMDGPU_VM_PAGE_READABLE
    } else {
        0
    } | if permission_bits & 2 != 0 {
        AMDGPU_VM_PAGE_WRITEABLE
    } else {
        0
    } | if permission_bits & 4 != 0 {
        AMDGPU_VM_PAGE_EXECUTABLE
    } else {
        0
    } | if uncached { AMDGPU_VM_MTYPE_UC } else { 0 };
    call(
        file,
        AMDGPU_GEM_VA,
        &mut GemVa {
            handle,
            operation: AMDGPU_VA_OP_MAP,
            flags,
            address,
            offset,
            size,
            timeline_point,
            timeline_syncobj,
            ..GemVa::default()
        },
    )
}

pub(super) fn unmap(
    file: &File,
    handle: u32,
    address: u64,
    offset: u64,
    size: u64,
    timeline_syncobj: u32,
    timeline_point: u64,
) -> io::Result<()> {
    call(
        file,
        AMDGPU_GEM_VA,
        &mut GemVa {
            handle,
            operation: AMDGPU_VA_OP_UNMAP,
            address,
            offset,
            size,
            timeline_point,
            timeline_syncobj,
            ..GemVa::default()
        },
    )
}

pub(super) fn wait(file: &File, handle: u32, point: u64) -> io::Result<()> {
    let mut now = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: libc fills its own timespec representation.
    if unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &raw mut now) } != 0 {
        return Err(io::Error::last_os_error());
    }
    let deadline = now
        .tv_sec
        .checked_mul(1_000_000_000)
        .and_then(|value| value.checked_add(now.tv_nsec))
        .and_then(|value| value.checked_add(VM_UPDATE_WAIT_NANOSECONDS))
        .ok_or_else(|| io::Error::from(io::ErrorKind::InvalidData))?;
    let handles = [handle];
    let points = [point];
    call(
        file,
        SYNCOBJ_TIMELINE_WAIT,
        &mut SyncobjTimelineWait {
            handles: handles.as_ptr() as u64,
            points: points.as_ptr() as u64,
            timeout_nanoseconds: deadline,
            count: 1,
            flags: DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT,
            first_signaled: 0,
            pad: 0,
            deadline_nanoseconds: 0,
        },
    )
}

const _: () = {
    assert!(std::mem::size_of::<AmdgpuInfoQuery>() == 32);
    assert!(std::mem::size_of::<GpuVmFault>() == 16);
    assert!(std::mem::offset_of!(GpuVmFault, status) == 8);
    assert!(std::mem::size_of::<DeviceInfoPrefix>() == 32);
    assert!(std::mem::size_of::<DeviceModeInfo>() == 144);
    assert!(std::mem::offset_of!(DeviceModeInfo, ids_flags) == 136);
    assert!(std::mem::offset_of!(DeviceInfoPrefix, gpu_counter_frequency_khz) == 28);
    assert!(std::mem::size_of::<HwIpInfo>() == 40);
    assert!(std::mem::offset_of!(HwIpInfo, available_rings) == 24);
    assert!(std::mem::size_of::<VmControl>() == 8);
    assert!(std::mem::size_of::<GemClose>() == 8);
    assert!(std::mem::size_of::<PrimeHandle>() == 12);
    assert!(std::mem::size_of::<GemCreateInfo>() == 32);
    assert!(std::mem::size_of::<GemOp>() == 24);
    assert!(std::mem::offset_of!(GemOp, value) == 8);
    assert!(std::mem::size_of::<GemListHandles>() == 16);
    assert!(std::mem::size_of::<GemHandleInfo>() == 40);
    assert!(std::mem::offset_of!(GemHandleInfo, create_flags) == 24);
    assert!(std::mem::size_of::<GemVa>() == 64);
    assert!(std::mem::size_of::<SyncobjCreate>() == 8);
    assert!(std::mem::size_of::<SyncobjDestroy>() == 8);
    assert!(std::mem::size_of::<SyncobjTimelineWait>() == 48);
    assert!(std::mem::size_of::<Context>() == 16);
    assert!(std::mem::size_of::<CommandStream>() == 24);
    assert!(std::mem::size_of::<CommandWait>() == 32);
    assert!(std::mem::size_of::<CommandChunk>() == 16);
    assert!(std::mem::size_of::<IndirectBuffer>() == 32);
    assert!(std::mem::size_of::<TimelineSignal>() == 16);
    assert!(GEM_CLOSE == 0x4008_6409);
    assert!(PRIME_FD_TO_HANDLE == 0xc00c_642e);
    assert!(AMDGPU_GEM_OP == 0xc018_6450);
    assert!(AMDGPU_GEM_LIST_HANDLES == 0xc010_6459);
    assert!(AMDGPU_GEM_VA == 0x4040_6448);
    assert!(SYNCOBJ_CREATE == 0xc008_64bf);
    assert!(SYNCOBJ_DESTROY == 0xc008_64c0);
    assert!(SYNCOBJ_TIMELINE_WAIT == 0xc030_64ca);
    assert!(AMDGPU_CTX == 0xc010_6442);
    assert!(AMDGPU_CS == 0xc018_6444);
    assert!(AMDGPU_WAIT_CS == 0xc020_6449);
    assert!(AMDGPU_VM == 0xc008_6453);
};

#[cfg(test)]
#[test]
fn persisting_l2_request_uses_vm_ioctl_layout() -> io::Result<()> {
    let file = File::open("/dev/null")?;
    with_script([TestCall::SetPersistingL2CacheSize(4096, Ok(()))], || {
        assert!(set_persisting_l2_cache_size(&file, 4096).is_ok());
    });
    with_script(
        [TestCall::SetPersistingL2CacheSize(8192, Err(errno::EINVAL))],
        || {
            assert!(matches!(
                set_persisting_l2_cache_size(&file, 8192),
                Err(error) if error.raw_os_error() == Some(errno::EINVAL)
            ));
        },
    );
    Ok(())
}
