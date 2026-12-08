// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

//! Native rocddi contract checks for the first GPU target.
#![cfg(target_os = "linux")]
#![allow(unsafe_code)]
#![allow(
    clippy::cast_possible_truncation,
    reason = "the test pattern deliberately wraps each byte index modulo 256"
)]

use std::error::Error;
use std::fs::OpenOptions;
use std::io;
use std::os::fd::AsRawFd;
use std::os::unix::fs::FileExt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU32, AtomicU64, Ordering, fence};
use std::time::{Duration, Instant};

use rocddi::device::gpu::queue::{
    KernelCommand, KernelQueueFormat, QueueAccessWidth, QueueParameters, QueuePriority,
    QueueProducerMode, QueueRequest, QueueRingMemory, RetainedQueue, SdmaEngineSelection,
    complete_host_stores, store_ordered_mmio64,
};
use rocddi::device::gpu::{CopyRect, GpuCopySequence, GpuDevice, HostPublisher};
use rocddi::memory::device::{
    DeviceAccess, HostMappingPolicy, MemoryKind, VirtualAddress, VirtualMemoryOptions,
};
use rocddi::memory::interop::linux::{AisFileOperation, ais_transfer};
use rocddi::memory::storage::RetainOnDrop;
use rocddi::session::{DriverContextLifetime, Session};

#[test]
#[ignore = "requires a GFX1201 GPU, KFD, and a bound DRM render node"]
fn gfx1201_code_cache_publication_contract() -> Result<(), Box<dyn Error>> {
    use rocddi::ErrorKind;

    let mut session = Session::new(DriverContextLifetime::Process)?;
    let mut selected = None;
    session.enumerate(&mut |endpoint| {
        if endpoint
            .gpu()
            .is_some_and(|gpu| (gpu.gfx_major, gpu.gfx_minor, gpu.gfx_stepping) == (12, 0, 1))
        {
            selected = Some(endpoint);
        }
        Ok(())
    })?;
    let endpoint = selected.ok_or_else(|| io::Error::other("GFX1201 endpoint is unavailable"))?;
    let device = session.activate(&endpoint)?;
    let gpu = device.gpu()?;
    let mut code = device.allocate(
        MemoryKind::System,
        4096,
        4096,
        DeviceAccess::READ | DeviceAccess::EXECUTE,
    )?;
    let address = code.device_address(&device)?;
    let size = code.info().size;
    // Validation precedes cancellation. Keep cancellation set for malformed
    // inputs so even a missed range check cannot submit work for them.
    let cancel = AtomicBool::new(true);
    for (start, length, expected) in [
        (0, size, Some(ErrorKind::InvalidArgument)),
        (address, 0, Some(ErrorKind::InvalidArgument)),
        (u64::MAX, 1, Some(ErrorKind::InvalidArgument)),
        (address, size, Some(ErrorKind::Busy)),
    ]
    .into_iter()
    // Reuse the same completion and cross two 64-packet ring wraps.
    .chain(std::iter::repeat_n((address, size, None), 129))
    {
        if expected.is_none() {
            cancel.store(false, Ordering::Release);
        }
        let result = gpu.invalidate_code_cache(start, length, &cancel);
        match result {
            Err(failure) if failure.operands_may_be_live => {
                std::mem::forget(code);
                std::mem::forget(device);
                std::mem::forget(session);
                return Err(Box::new(failure.error));
            }
            Err(failure) if expected.is_none() => return Err(Box::new(failure.error)),
            Err(failure) => assert_eq!(Some(failure.error.kind()), expected),
            Ok(()) => assert_eq!(expected, None),
        }
    }
    code.free()?;
    drop(code);
    drop(device);
    session.destroy()?;
    Ok(())
}

#[test]
#[ignore = "requires a GFX1201 GPU, KFD, and a bound DRM render node"]
fn gfx1201_kernel_queue_refresh_contract() -> Result<(), Box<dyn Error>> {
    let mut session = Session::new(DriverContextLifetime::Process)?;
    let mut selected = None;
    session.enumerate(&mut |endpoint| {
        if endpoint
            .gpu()
            .is_some_and(|gpu| (gpu.gfx_major, gpu.gfx_minor, gpu.gfx_stepping) == (12, 0, 1))
        {
            selected = Some(endpoint);
        }
        Ok(())
    })?;
    let endpoint = selected.ok_or_else(|| io::Error::other("GFX1201 endpoint is unavailable"))?;
    let device = session.activate(&endpoint)?;
    let gpu = device.gpu()?;
    let mut command = device.allocate(
        MemoryKind::System,
        4096,
        4096,
        DeviceAccess::READ | DeviceAccess::EXECUTE,
    )?;
    let info = command.info();
    let host = info
        .host_address
        .ok_or_else(|| io::Error::other("command allocation has no host mapping"))?;
    // SAFETY: The live SYSTEM allocation has at least 32 writable host bytes.
    // Zero dwords encode SDMA NOP packets on the qualified GFX1201 target.
    unsafe { std::ptr::write_bytes(host as *mut u8, 0, 32) };
    fence(Ordering::Release);
    let mut queue = gpu.create_kernel_queue(KernelQueueFormat::Sdma)?;
    assert_eq!(queue.refresh_status()?.retired_submission, 0);
    // SAFETY: The executable command allocation remains live until checked
    // retirement, including every refresh failure or timeout path below.
    let submission = unsafe {
        queue.submit(KernelCommand {
            device_address: info.device_address,
            byte_length: 32,
        })?
    };
    assert_eq!(queue.status().retired_submission, 0);
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        match queue.refresh_status() {
            Ok(status) if status.retired_submission >= submission => {
                assert_eq!(status.terminal, None);
                break;
            }
            Ok(_) if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(1)),
            outcome => {
                // An unretired command may still read its source after this
                // test returns. Preserve all owners and backing until exit.
                std::mem::forget(queue);
                std::mem::forget(command);
                std::mem::forget(device);
                std::mem::forget(session);
                return Err(Box::new(io::Error::other(format!(
                    "kernel queue refresh did not retire submission {submission}: {outcome:?}"
                ))));
            }
        }
    }
    assert_eq!(queue.status().retired_submission, submission);
    queue.destroy()?;
    drop(queue);
    command.free()?;
    drop(command);
    drop(device);
    session.destroy()?;
    Ok(())
}

#[test]
#[ignore = "requires GFX1201, KFD AIS, and ROCDDI_CTS_AIS_DIR on P2P-capable storage"]
fn gfx1201_ais_vram_file_contract() -> Result<(), Box<dyn Error>> {
    const BYTES: usize = 4096;

    struct RemoveFile(PathBuf);
    impl Drop for RemoveFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    let directory = std::env::var_os("ROCDDI_CTS_AIS_DIR")
        .ok_or_else(|| io::Error::other("ROCDDI_CTS_AIS_DIR is required for AIS CTS"))?;
    let mut path = PathBuf::from(directory);
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)?
        .as_nanos();
    path.push(format!("rocddi-ais-{}-{nonce}", std::process::id()));
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&path)?;
    let _cleanup = RemoveFile(path);

    let mut expected = [0_u8; BYTES];
    for (index, byte) in expected.iter_mut().enumerate() {
        *byte = (index as u8).wrapping_mul(7).wrapping_add(3);
    }
    file.write_all_at(&expected, 0)?;
    file.write_all_at(&[0_u8; BYTES], BYTES as u64)?;
    file.sync_all()?;

    let mut session = Session::new(DriverContextLifetime::Process)?;
    let mut selected = None;
    session.enumerate(&mut |endpoint| {
        if endpoint
            .gpu()
            .is_some_and(|gpu| (gpu.gfx_major, gpu.gfx_minor, gpu.gfx_stepping) == (12, 0, 1))
        {
            selected = Some(endpoint);
        }
        Ok(())
    })?;
    let endpoint = selected.ok_or_else(|| io::Error::other("GFX1201 endpoint is unavailable"))?;
    let device = session.activate(&endpoint)?;
    let mut allocation = device.allocate(
        MemoryKind::DeviceLocal {
            host_visible: false,
            coherent: false,
            extended_coherent: false,
            uncached: false,
            contiguous: false,
        },
        BYTES as u64,
        BYTES as u64,
        DeviceAccess::READ | DeviceAccess::WRITE,
    )?;
    assert_eq!(allocation.info().host_address, None);

    let read = ais_transfer(
        &allocation,
        file.as_raw_fd(),
        0,
        BYTES as u64,
        0,
        AisFileOperation::Read,
    )?;
    assert_eq!((read.size_copied, read.status), (BYTES as u64, 0));
    let write = ais_transfer(
        &allocation,
        file.as_raw_fd(),
        0,
        BYTES as u64,
        i64::try_from(BYTES)?,
        AisFileOperation::Write,
    )?;
    assert_eq!((write.size_copied, write.status), (BYTES as u64, 0));
    let mut actual = [0_u8; BYTES];
    file.read_exact_at(&mut actual, BYTES as u64)?;
    assert_eq!(actual, expected);

    allocation.free()?;
    drop(allocation);
    drop(device);
    session.destroy()?;
    Ok(())
}

/// The caller retains disjoint, writable GPU allocations of at least one page.
unsafe fn check_gfx1201_copy_rejections(
    gpu: GpuDevice<'_>,
    destination: u64,
    source: u64,
) -> Result<(), Box<dyn Error>> {
    use rocddi::ErrorKind;
    use rocddi::device::gpu::{CopyFailure, GpuCopyOptions, GpuCopySignal, GpuCopySignalOperation};

    // Cancellation prevents publication even if capability checks regress.
    // A rejected sequence stays terminal without retaining either operand.
    let cancel = AtomicBool::new(true);
    let rejected = |result: Result<(), CopyFailure>, kind| {
        assert!(result.is_err_and(|failure| {
            failure.error.kind() == kind && !failure.operands_may_be_live
        }));
    };
    let options = GpuCopyOptions {
        signal: Some(GpuCopySignal {
            address: destination + 128,
            operation: GpuCopySignalOperation::Write,
            data: 1,
        }),
        ..GpuCopyOptions::default()
    };
    // SAFETY: The caller owns both ranges and the separate aligned signal word.
    unsafe {
        let mut swap = GpuCopySequence::begin(gpu, &cancel).map_err(|failure| failure.error)?;
        rejected(
            swap.swap_linear(source, destination, 64),
            ErrorKind::Unsupported,
        );
        rejected(swap.enable_timing(), ErrorKind::Busy);
        drop(swap);
        let mut copy = GpuCopySequence::begin(gpu, &cancel).map_err(|failure| failure.error)?;
        rejected(
            copy.copy_linear_with_options(destination, source, 64, options),
            ErrorKind::Unsupported,
        );
        drop(copy);
        let empty = CopyRect::linear(destination, source, 0);
        let valid = CopyRect::linear(destination, source, 64);
        gpu.copy_rects(&[empty], &cancel)
            .map_err(|failure| failure.error)?;
        rejected(gpu.copy_rects(&[empty, valid], &cancel), ErrorKind::Busy);
        gpu.fill_u32(destination, 1, 0, &cancel)
            .map_err(|failure| failure.error)?;
        rejected(gpu.fill_u32(destination, 1, 16, &cancel), ErrorKind::Busy);
    }
    Ok(())
}

#[test]
#[ignore = "requires a GFX1201 GPU, KFD, and a bound DRM render node"]
#[allow(
    clippy::too_many_lines,
    reason = "one native session checks linear, pitched, and virtual-memory copies"
)]
fn gfx1201_sdma_copy_contract() -> Result<(), Box<dyn Error>> {
    let mut session = Session::new(DriverContextLifetime::Process)?;
    let mut selected = None;
    session.enumerate(&mut |endpoint| {
        if endpoint
            .gpu()
            .is_some_and(|gpu| (gpu.gfx_major, gpu.gfx_minor, gpu.gfx_stepping) == (12, 0, 1))
        {
            selected = Some(endpoint);
        }
        Ok(())
    })?;
    let endpoint = selected.ok_or_else(|| io::Error::other("GFX1201 endpoint is unavailable"))?;
    let device = session.activate(&endpoint)?;
    let gpu = device.gpu()?;
    assert!(gpu.supports_linear_copy());
    gpu.preload_linear_copy().map_err(|failure| failure.error)?;
    gpu.preload_linear_copy().map_err(|failure| failure.error)?;
    let counters = gpu.clock_counters()?;
    assert!(counters.gpu_info.frequency_hz > 0);

    let access = DeviceAccess::READ | DeviceAccess::WRITE;
    let mut source = device.allocate(MemoryKind::System, 4096, 4096, access)?;
    let mut destination = device.allocate(MemoryKind::System, 4096, 4096, access)?;
    let source_info = source.info();
    let destination_info = destination.info();
    let source_host = source_info
        .host_address
        .ok_or_else(|| io::Error::other("source has no host mapping"))?;
    let destination_host = destination_info
        .host_address
        .ok_or_else(|| io::Error::other("destination has no host mapping"))?;
    // SAFETY: Each live allocation provides a writable 4096-byte host mapping.
    let (source_bytes, destination_bytes) = unsafe {
        (
            std::slice::from_raw_parts_mut(source_host as *mut u8, 4096),
            std::slice::from_raw_parts_mut(destination_host as *mut u8, 4096),
        )
    };
    for (index, byte) in source_bytes.iter_mut().enumerate() {
        *byte = (index as u8).wrapping_mul(7).wrapping_add(3);
    }
    destination_bytes.fill(0xa5);
    // SAFETY: Both distinct system allocations are mapped read/write.
    unsafe {
        check_gfx1201_copy_rejections(
            gpu,
            destination_info.device_address,
            source_info.device_address,
        )?;
    }
    assert!(destination_bytes.iter().all(|byte| *byte == 0xa5));
    let cancel = AtomicBool::new(false);
    // SAFETY: Both mapped allocations remain live until native retirement.
    if let Err(failure) = unsafe {
        gpu.copy_linear(
            destination_info.device_address,
            source_info.device_address,
            4096,
            &cancel,
        )
    } {
        if failure.operands_may_be_live {
            std::mem::forget(source);
            std::mem::forget(destination);
            std::mem::forget(device);
            std::mem::forget(session);
        }
        return Err(Box::new(failure.error));
    }
    assert_eq!(destination_bytes, source_bytes);

    source_bytes[..64].fill(0x5a);
    destination_bytes[..64].fill(0xa5);
    // SAFETY: The two mapped allocations remain live through this second
    // default-ring copy after the first operation returned its DRM submission
    // context.
    if let Err(failure) = unsafe {
        gpu.copy_linear(
            destination_info.device_address,
            source_info.device_address,
            64,
            &cancel,
        )
    } {
        if failure.operands_may_be_live {
            std::mem::forget(source);
            std::mem::forget(destination);
            std::mem::forget(device);
            std::mem::forget(session);
        }
        return Err(Box::new(failure.error));
    }
    assert_eq!(&destination_bytes[..64], &source_bytes[..64]);

    let engine_mask = gpu.available_sdma_engines()?;
    assert_ne!(engine_mask & 1, 0);
    for engine in 0..u32::BITS {
        if engine_mask & (1_u32 << engine) == 0 {
            continue;
        }
        destination_bytes[..64].fill(0xa5);
        let mut sequence = match GpuCopySequence::begin_on_sdma_engine(gpu, &cancel, engine) {
            Ok(sequence) => sequence,
            Err(failure) => return Err(Box::new(failure.error)),
        };
        // SAFETY: Both system allocations remain GPU-mapped until this
        // selected-engine submission retires or its owners are retained.
        if let Err(failure) = unsafe {
            sequence.copy_linear(
                destination_info.device_address,
                source_info.device_address,
                64,
            )
        } {
            drop(sequence);
            if failure.operands_may_be_live {
                std::mem::forget(source);
                std::mem::forget(destination);
                std::mem::forget(device);
                std::mem::forget(session);
            }
            return Err(Box::new(failure.error));
        }
        drop(sequence);
        assert_eq!(&destination_bytes[..64], &source_bytes[..64]);
    }

    destination_bytes[..64].fill(0xa5);
    let before = gpu.clock_counters()?;
    let mut timed = GpuCopySequence::begin(gpu, &cancel).map_err(|failure| failure.error)?;
    timed.enable_timing().map_err(|failure| failure.error)?;
    assert!(timed.enable_timing().is_err_and(|failure| {
        failure.error.kind() == rocddi::ErrorKind::InvalidArgument && !failure.operands_may_be_live
    }));
    // Empty host legs must leave timing armed for the first actual transfer.
    // SAFETY: Both device addresses remain mapped and the slices are empty.
    unsafe {
        timed
            .copy_from_host(destination_info.device_address, &[])
            .map_err(|failure| failure.error)?;
        timed
            .copy_to_host(&mut [], source_info.device_address)
            .map_err(|failure| failure.error)?;
    }
    assert!(timed.finish_timing().is_err_and(|failure| {
        failure.error.kind() == rocddi::ErrorKind::InvalidArgument && !failure.operands_may_be_live
    }));
    // SAFETY: Both mapped allocations stay live until the timed copy retires.
    if let Err(failure) = unsafe {
        timed.copy_rect(CopyRect {
            destination: destination_info.device_address,
            source: source_info.device_address,
            width: 32,
            height: 2,
            depth: 1,
            destination_pitch: 32,
            source_pitch: 32,
            destination_slice: 64,
            source_slice: 64,
        })
    } {
        drop(timed);
        if failure.operands_may_be_live {
            std::mem::forget(source);
            std::mem::forget(destination);
            std::mem::forget(device);
            std::mem::forget(session);
        }
        return Err(Box::new(failure.error));
    }
    let ticks = timed.finish_timing().map_err(|failure| failure.error)?;
    drop(timed);
    let after = gpu.clock_counters()?;
    assert!(
        before.gpu <= ticks.start && ticks.start <= ticks.end && ticks.end <= after.gpu,
        "SDMA timestamps are outside the surrounding clock samples: \
         before={before:?}, start={}, end={}, after={after:?}",
        ticks.start,
        ticks.end
    );
    assert_eq!(&destination_bytes[..64], &source_bytes[..64]);

    destination_bytes.fill(0xa5);
    let rect = CopyRect {
        destination: destination_info.device_address + 4,
        source: source_info.device_address + 4,
        width: 32,
        height: 3,
        depth: 2,
        destination_pitch: 64,
        source_pitch: 64,
        destination_slice: 256,
        source_slice: 256,
    };
    // SAFETY: Every selected row lies within the two live allocations.
    if let Err(failure) = unsafe { gpu.copy_rect(rect, &cancel) } {
        if failure.operands_may_be_live {
            std::mem::forget(source);
            std::mem::forget(destination);
            std::mem::forget(device);
            std::mem::forget(session);
        }
        return Err(Box::new(failure.error));
    }
    for layer in 0..2 {
        for row in 0..3 {
            let first = 4 + layer * 256 + row * 64;
            assert_eq!(
                &destination_bytes[first..first + 32],
                &source_bytes[first..first + 32]
            );
            assert!(
                destination_bytes[first + 32..first + 64]
                    .iter()
                    .all(|byte| *byte == 0xa5)
            );
        }
    }
    assert_eq!(destination_bytes[3], 0xa5);
    assert_eq!(destination_bytes[4 + 2 * 256 + 3 * 64], 0xa5);

    destination_bytes.fill(0xa5);
    let batch = [
        CopyRect::linear(
            destination_info.device_address,
            source_info.device_address,
            96,
        ),
        CopyRect::linear(
            destination_info.device_address + 512,
            source_info.device_address + 1024,
            128,
        ),
    ];
    // SAFETY: Both ranges are disjoint, mapped, and retained until retirement.
    if let Err(failure) = unsafe { gpu.copy_rects(&batch, &cancel) } {
        if failure.operands_may_be_live {
            std::mem::forget(source);
            std::mem::forget(destination);
            std::mem::forget(device);
            std::mem::forget(session);
        }
        return Err(Box::new(failure.error));
    }
    assert_eq!(&destination_bytes[..96], &source_bytes[..96]);
    assert_eq!(&destination_bytes[512..640], &source_bytes[1024..1152]);
    assert!(destination_bytes[96..512].iter().all(|byte| *byte == 0xa5));
    assert!(destination_bytes[640..].iter().all(|byte| *byte == 0xa5));

    destination_bytes.fill(0xa5);
    // SAFETY: The selected dword range stays mapped and writable until native
    // retirement; on uncertain retirement its owner is retained below.
    if let Err(failure) = unsafe {
        gpu.fill_u32(
            destination_info.device_address + 1024,
            0x1122_3344,
            64,
            &cancel,
        )
    } {
        if failure.operands_may_be_live {
            std::mem::forget(source);
            std::mem::forget(destination);
            std::mem::forget(device);
            std::mem::forget(session);
        }
        return Err(Box::new(failure.error));
    }
    assert!(destination_bytes[..1024].iter().all(|byte| *byte == 0xa5));
    assert!(
        destination_bytes[1024..1280]
            .chunks_exact(4)
            .all(|word| word == 0x1122_3344_u32.to_ne_bytes())
    );
    assert!(destination_bytes[1280..].iter().all(|byte| *byte == 0xa5));

    let mut staged_output = [0_u8; 256];
    // SAFETY: The selected GPU ranges remain mapped through retirement. The
    // host input is copied into rocddi staging before native submission, and
    // the output slice is written only after native retirement.
    let staged_copy = unsafe {
        gpu.copy_from_host(
            destination_info.device_address + 2048,
            &source_bytes[..256],
            &cancel,
        )
        .and_then(|()| {
            gpu.copy_to_host(
                &mut staged_output,
                destination_info.device_address + 2048,
                &cancel,
            )
        })
    };
    if let Err(failure) = staged_copy {
        if failure.operands_may_be_live {
            std::mem::forget(source);
            std::mem::forget(destination);
            std::mem::forget(device);
            std::mem::forget(session);
        }
        return Err(Box::new(failure.error));
    }
    assert_eq!(staged_output, source_bytes[..256]);
    assert_eq!(&destination_bytes[2048..2304], &source_bytes[..256]);

    let mut host_input = [0_u8; 4096];
    for (index, byte) in host_input.iter_mut().enumerate() {
        *byte = (index as u8).wrapping_mul(11).wrapping_add(9);
    }
    let mut host_output = [0xa5_u8; 4096];
    for size in [1, 63, 257, 4096] {
        source_bytes.fill(0x5a);
        destination_bytes.fill(0xa5);
        host_output.fill(0xa5);
        let mut sequence = match GpuCopySequence::begin(gpu, &cancel) {
            Ok(sequence) => sequence,
            Err(failure) => return Err(Box::new(failure.error)),
        };
        // SAFETY: The two mapped allocations retain their GPU addresses and
        // permissions through native retirement. The host slices remain live
        // until the sequence returns, and the sequence stages each host leg.
        let result = unsafe {
            sequence
                .copy_from_host(source_info.device_address, &host_input[..size])
                .and_then(|()| {
                    sequence.copy_linear(
                        destination_info.device_address,
                        source_info.device_address,
                        size as u64,
                    )
                })
                .and_then(|()| {
                    sequence.copy_to_host(&mut host_output[..size], destination_info.device_address)
                })
        };
        if let Err(failure) = result {
            drop(sequence);
            if failure.operands_may_be_live {
                std::mem::forget(source);
                std::mem::forget(destination);
                std::mem::forget(device);
                std::mem::forget(session);
            }
            return Err(Box::new(failure.error));
        }
        assert_eq!(&host_output[..size], &host_input[..size]);
        assert_eq!(&destination_bytes[..size], &host_input[..size]);
        assert!(destination_bytes[size..].iter().all(|byte| *byte == 0xa5));
        assert!(host_output[size..].iter().all(|byte| *byte == 0xa5));
    }

    let cancelled = AtomicBool::new(true);
    let mut sequence = match GpuCopySequence::begin(gpu, &cancelled) {
        Ok(sequence) => sequence,
        Err(failure) => return Err(Box::new(failure.error)),
    };
    // SAFETY: Both ranges remain mapped. Cancellation rejects the packet
    // before submission, so no operand retention is required.
    let result = unsafe {
        sequence.copy_linear(
            destination_info.device_address,
            source_info.device_address,
            64,
        )
    };
    let Err(failure) = result else {
        return Err(io::Error::other("cancelled sequence accepted a packet").into());
    };
    assert_eq!(failure.error.kind(), rocddi::ErrorKind::Busy);
    assert!(!failure.operands_may_be_live);
    cancelled.store(false, Ordering::Release);
    // SAFETY: Both ranges remain mapped; a failed sequence cannot submit
    // another packet even after cancellation is lifted.
    let result = unsafe {
        sequence.copy_linear(
            destination_info.device_address,
            source_info.device_address,
            64,
        )
    };
    let Err(failure) = result else {
        return Err(io::Error::other("failed sequence accepted another packet").into());
    };
    assert_eq!(failure.error.kind(), rocddi::ErrorKind::Busy);
    assert!(!failure.operands_may_be_live);
    drop(sequence);

    let mut private = device.allocate(
        MemoryKind::DeviceLocal {
            host_visible: false,
            coherent: false,
            extended_coherent: false,
            uncached: false,
            contiguous: false,
        },
        4096,
        4096,
        access,
    )?;
    let private_info = private.info();
    assert_eq!(private_info.host_address, None);
    let mut uncached = device.allocate(
        MemoryKind::DeviceLocal {
            host_visible: false,
            coherent: true,
            extended_coherent: false,
            uncached: true,
            contiguous: false,
        },
        4096,
        4096,
        access,
    )?;
    let uncached_info = uncached.info();
    assert_eq!(uncached_info.host_address, None);
    destination_bytes.fill(0xa5);
    // SAFETY: All allocations remain mapped through the native submissions.
    // Neither private VRAM address has a CPU mapping to fall back to.
    let private_copy = unsafe {
        gpu.copy_linear(
            private_info.device_address,
            source_info.device_address,
            4096,
            &cancel,
        )
        .and_then(|()| {
            gpu.copy_linear(
                uncached_info.device_address,
                private_info.device_address,
                4096,
                &cancel,
            )
        })
        .and_then(|()| {
            gpu.copy_linear(
                destination_info.device_address,
                uncached_info.device_address,
                4096,
                &cancel,
            )
        })
    };
    if let Err(failure) = private_copy {
        if failure.operands_may_be_live {
            std::mem::forget(private);
            std::mem::forget(uncached);
            std::mem::forget(source);
            std::mem::forget(destination);
            std::mem::forget(device);
            std::mem::forget(session);
        }
        return Err(Box::new(failure.error));
    }
    assert_eq!(destination_bytes, source_bytes);
    private.free()?;
    uncached.free()?;
    drop(private);
    drop(uncached);

    let mut virtual_memory =
        device.create_virtual_memory(MemoryKind::System, 4096, VirtualMemoryOptions::default())?;
    let mut reservation = VirtualAddress::reserve(&[&device], 4096, 4096, 0)?;
    let virtual_address = reservation.info().address;
    let mut mapping = device.map_virtual_memory(
        &virtual_memory,
        &reservation,
        virtual_address,
        0,
        4096,
        access,
    )?;
    destination_bytes.fill(0xa5);
    // SAFETY: The virtual mapping and both allocations stay live through each
    // retired submission. Both directions have the required GPU permissions.
    let virtual_copy = unsafe {
        gpu.copy_linear(virtual_address, source_info.device_address, 4096, &cancel)
            .and_then(|()| {
                gpu.copy_linear(
                    destination_info.device_address,
                    virtual_address,
                    4096,
                    &cancel,
                )
            })
    };
    if let Err(failure) = virtual_copy {
        if failure.operands_may_be_live {
            std::mem::forget(mapping);
            std::mem::forget(virtual_memory);
            std::mem::forget(reservation);
            std::mem::forget(source);
            std::mem::forget(destination);
            std::mem::forget(device);
            std::mem::forget(session);
        }
        return Err(Box::new(failure.error));
    }
    assert_eq!(destination_bytes, source_bytes);
    mapping.free()?;
    virtual_memory.free()?;
    reservation.free()?;
    drop(mapping);
    drop(virtual_memory);
    drop(reservation);

    let mut uncached_memory = device.create_virtual_memory(
        MemoryKind::DeviceLocal {
            host_visible: false,
            coherent: true,
            extended_coherent: false,
            uncached: true,
            contiguous: false,
        },
        4096,
        VirtualMemoryOptions {
            uncached: true,
            ..VirtualMemoryOptions::default()
        },
    )?;
    let mut uncached_reservation = VirtualAddress::reserve(&[&device], 4096, 4096, 0)?;
    let uncached_address = uncached_reservation.info().address;
    let mut uncached_mapping = device.map_virtual_memory(
        &uncached_memory,
        &uncached_reservation,
        uncached_address,
        0,
        4096,
        access,
    )?;
    destination_bytes.fill(0xa5);
    // SAFETY: The coherent, uncached VRAM mapping and both operands remain
    // live through the native copies or are retained on uncertain retirement.
    let uncached_copy = unsafe {
        gpu.copy_linear(uncached_address, source_info.device_address, 4096, &cancel)
            .and_then(|()| {
                gpu.copy_linear(
                    destination_info.device_address,
                    uncached_address,
                    4096,
                    &cancel,
                )
            })
    };
    if let Err(failure) = uncached_copy {
        if failure.operands_may_be_live {
            std::mem::forget(uncached_mapping);
            std::mem::forget(uncached_memory);
            std::mem::forget(uncached_reservation);
            std::mem::forget(source);
            std::mem::forget(destination);
            std::mem::forget(device);
            std::mem::forget(session);
        }
        return Err(Box::new(failure.error));
    }
    assert_eq!(destination_bytes, source_bytes);
    uncached_mapping.free()?;
    uncached_memory.free()?;
    uncached_reservation.free()?;
    drop(uncached_mapping);
    drop(uncached_memory);
    drop(uncached_reservation);

    let mut uncached_host = device.allocate(
        MemoryKind::OwnedHost {
            policy: HostMappingPolicy::Uncached,
        },
        4096,
        4096,
        access,
    )?;
    let uncached_host_info = uncached_host.info();
    let host_address = uncached_host_info
        .host_address
        .ok_or_else(|| io::Error::other("owned host allocation has no host mapping"))?;
    // SAFETY: The live allocation owns a writable 4096-byte host mapping.
    let host_bytes = unsafe { std::slice::from_raw_parts_mut(host_address as *mut u8, 4096) };
    host_bytes.fill(0x7d);
    destination_bytes.fill(0xa5);
    // SAFETY: All three allocations stay mapped through both retired copies.
    // Uncertain retirement retains their owners for process teardown.
    if let Err(failure) = unsafe {
        gpu.copy_linear(
            destination_info.device_address,
            uncached_host_info.device_address,
            4096,
            &cancel,
        )
        .and_then(|()| {
            gpu.copy_linear(
                uncached_host_info.device_address,
                source_info.device_address,
                4096,
                &cancel,
            )
        })
    } {
        std::mem::forget(uncached_host);
        std::mem::forget(source);
        std::mem::forget(destination);
        std::mem::forget(device);
        std::mem::forget(session);
        return Err(Box::new(failure.error));
    }
    let read_matches = destination_bytes.iter().all(|byte| *byte == 0x7d);
    let write_matches = host_bytes == source_bytes;
    uncached_host.free()?;
    assert!(read_matches);
    assert!(write_matches);
    drop(uncached_host);

    for cache in [
        HostMappingPolicy::Coarse,
        HostMappingPolicy::Fine,
        HostMappingPolicy::Extended,
    ] {
        let mut host =
            device.allocate(MemoryKind::OwnedHost { policy: cache }, 4096, 4096, access)?;
        let info = host.info();
        assert_eq!(info.host_address, Some(info.device_address as usize));
        host.free()?;
    }

    let mut host_pages = Box::new([0_u8; 8192]);
    let host_base = host_pages.as_mut_ptr() as usize;
    let host_address = (host_base + 4095) & !4095;
    let host_offset = host_address - host_base;
    host_pages[host_offset..host_offset + 4096].fill(0x3c);
    // SAFETY: The aligned 4096-byte page lies inside the boxed 8192-byte
    // extent. The box stays mapped until native deregistration succeeds.
    let mut registered = match unsafe {
        device.register_host(
            host_address,
            HostMappingPolicy::Uncached,
            4096,
            4096,
            access,
        )
    } {
        Ok(registered) => registered,
        Err(error) => {
            // Native acquisition may have retained the caller's page cover.
            std::mem::forget(host_pages);
            std::mem::forget(source);
            std::mem::forget(destination);
            std::mem::forget(device);
            std::mem::forget(session);
            return Err(Box::new(error));
        }
    };
    let registered_info = registered.info();
    destination_bytes.fill(0xa5);
    // SAFETY: The registered page, source, and destination stay mapped until
    // both copies retire. Uncertain retirement retains their native owners
    // and the page.
    if let Err(failure) = unsafe {
        gpu.copy_linear(
            destination_info.device_address,
            registered_info.device_address,
            4096,
            &cancel,
        )
        .and_then(|()| {
            gpu.copy_linear(
                registered_info.device_address,
                source_info.device_address,
                4096,
                &cancel,
            )
        })
    } {
        std::mem::forget(registered);
        std::mem::forget(host_pages);
        std::mem::forget(source);
        std::mem::forget(destination);
        std::mem::forget(device);
        std::mem::forget(session);
        return Err(Box::new(failure.error));
    }
    let read_matches = destination_bytes.iter().all(|byte| *byte == 0x3c);
    let write_matches = host_pages[host_offset..host_offset + 4096] == *source_bytes;
    if let Err(error) = registered.free() {
        std::mem::forget(registered);
        std::mem::forget(host_pages);
        std::mem::forget(source);
        std::mem::forget(destination);
        std::mem::forget(device);
        std::mem::forget(session);
        return Err(Box::new(error));
    }
    assert_eq!(registered_info.host_address, Some(host_address));
    assert!(read_matches);
    assert!(write_matches);
    drop(registered);

    for cache in [
        HostMappingPolicy::Coarse,
        HostMappingPolicy::Fine,
        HostMappingPolicy::Extended,
    ] {
        // SAFETY: The boxed page cover remains live through successful
        // deregistration or is retained on uncertain native cleanup.
        let mut registration =
            match unsafe { device.register_host(host_address, cache, 4096, 4096, access) } {
                Ok(registration) => registration,
                Err(error) => {
                    std::mem::forget(host_pages);
                    std::mem::forget(source);
                    std::mem::forget(destination);
                    std::mem::forget(device);
                    std::mem::forget(session);
                    return Err(Box::new(error));
                }
            };
        assert_eq!(registration.info().host_address, Some(host_address));
        if let Err(error) = registration.free() {
            std::mem::forget(registration);
            std::mem::forget(host_pages);
            std::mem::forget(source);
            std::mem::forget(destination);
            std::mem::forget(device);
            std::mem::forget(session);
            return Err(Box::new(error));
        }
    }

    source.free()?;
    destination.free()?;
    drop(source);
    drop(destination);

    // Cross the 16-packet indirect buffer boundary with timing enabled. A
    // short final packet must leave the byte immediately after the copy intact.
    let size: usize = (64 << 20) + 1;
    let input: Vec<u8> = (0..size).map(|i| (i ^ (i >> 20)) as u8).collect();
    let mut output = device.allocate(
        MemoryKind::System,
        (size as u64 + 1).next_multiple_of(4096),
        4096,
        access,
    )?;
    let info = output.info();
    let host = info
        .host_address
        .ok_or_else(|| io::Error::other("output has no host mapping"))?;
    // SAFETY: The live, writable allocation covers the output and guard.
    unsafe { std::ptr::write_bytes(host as *mut u8, 0xa5, size + 1) };
    let mut timed = GpuCopySequence::begin(gpu, &cancel).map_err(|failure| failure.error)?;
    timed.enable_timing().map_err(|failure| failure.error)?;
    // SAFETY: The writable destination and owned staging remain mapped
    // through retirement. Retain the destination too if retirement is unknown.
    if let Err(failure) = unsafe { timed.copy_from_host(info.device_address, &input) } {
        drop(timed);
        if failure.operands_may_be_live {
            std::mem::forget(output);
            std::mem::forget(device);
            std::mem::forget(session);
        }
        return Err(Box::new(failure.error));
    }
    let ticks = timed.finish_timing().map_err(|failure| failure.error)?;
    assert!(ticks.start < ticks.end);
    drop(timed);
    // SAFETY: The transfer retired and the allocation covers the guard byte.
    let copied = unsafe { std::slice::from_raw_parts(host as *const u8, size + 1) };
    let mismatch = copied[..size]
        .iter()
        .zip(&input)
        .position(|(actual, expected)| actual != expected);
    assert_eq!(mismatch, None, "first mismatched byte in the batched copy");
    assert_eq!(copied[size], 0xa5);
    output.free()?;
    drop(output);
    drop(device);
    session.destroy()?;
    Ok(())
}

#[test]
#[ignore = "requires GFX1201, KFD secondary contexts, and a bound DRM render node"]
#[allow(
    clippy::too_many_lines,
    reason = "one native session verifies both copy directions and uncertain ownership"
)]
fn gfx1201_secondary_extended_host_contract() -> Result<(), Box<dyn Error>> {
    const BYTES: usize = 4096;
    let mut session = Session::new(DriverContextLifetime::Session)?;
    let mut selected = None;
    session.enumerate(&mut |endpoint| {
        if endpoint
            .gpu()
            .is_some_and(|gpu| (gpu.gfx_major, gpu.gfx_minor, gpu.gfx_stepping) == (12, 0, 1))
        {
            selected = Some(endpoint);
        }
        Ok(())
    })?;
    let endpoint = selected.ok_or_else(|| io::Error::other("GFX1201 endpoint is unavailable"))?;
    let device = session.activate(&endpoint)?;
    let gpu = device.gpu()?;
    let access = DeviceAccess::READ | DeviceAccess::WRITE;
    let mut source = device.allocate(MemoryKind::System, BYTES as u64, BYTES as u64, access)?;
    let mut destination =
        device.allocate(MemoryKind::System, BYTES as u64, BYTES as u64, access)?;
    let source_info = source.info();
    let destination_info = destination.info();
    let source_host = source_info
        .host_address
        .ok_or_else(|| io::Error::other("system source has no host mapping"))?;
    let destination_host = destination_info
        .host_address
        .ok_or_else(|| io::Error::other("system destination has no host mapping"))?;
    // SAFETY: The allocations own writable BYTES-sized host mappings.
    let source_bytes = unsafe { std::slice::from_raw_parts_mut(source_host as *mut u8, BYTES) };
    let destination_bytes =
        unsafe { std::slice::from_raw_parts_mut(destination_host as *mut u8, BYTES) };
    source_bytes.fill(0x5c);
    destination_bytes.fill(0);

    let mut host_pages = Box::new([0_u8; BYTES * 2]);
    let host_base = host_pages.as_mut_ptr() as usize;
    let host_address = (host_base + BYTES - 1) & !(BYTES - 1);
    let host_offset = host_address - host_base;
    host_pages[host_offset..host_offset + BYTES].fill(0x3c);
    // SAFETY: The aligned page lies inside host_pages, which stays live
    // through native deregistration or is retained on uncertain cleanup.
    let mut registered = match unsafe {
        device.register_host(
            host_address,
            HostMappingPolicy::Extended,
            BYTES as u64,
            BYTES as u64,
            access,
        )
    } {
        Ok(registered) => registered,
        Err(error) => {
            std::mem::forget(host_pages);
            std::mem::forget(source);
            std::mem::forget(destination);
            std::mem::forget(device);
            std::mem::forget(session);
            return Err(Box::new(error));
        }
    };
    let registered_info = registered.info();
    let cancel = AtomicBool::new(false);
    // SAFETY: All three mappings stay live until the copies retire.
    if let Err(failure) = unsafe {
        gpu.copy_linear(
            destination_info.device_address,
            registered_info.device_address,
            BYTES as u64,
            &cancel,
        )
        .and_then(|()| {
            gpu.copy_linear(
                registered_info.device_address,
                source_info.device_address,
                BYTES as u64,
                &cancel,
            )
        })
    } {
        std::mem::forget(registered);
        std::mem::forget(host_pages);
        std::mem::forget(source);
        std::mem::forget(destination);
        std::mem::forget(device);
        std::mem::forget(session);
        return Err(Box::new(failure.error));
    }
    let read_matches = destination_bytes.iter().all(|byte| *byte == 0x3c);
    let write_matches = host_pages[host_offset..host_offset + BYTES]
        .iter()
        .all(|byte| *byte == 0x5c);
    if let Err(error) = registered.free() {
        std::mem::forget(registered);
        std::mem::forget(host_pages);
        std::mem::forget(source);
        std::mem::forget(destination);
        std::mem::forget(device);
        std::mem::forget(session);
        return Err(Box::new(error));
    }
    assert_eq!(registered_info.host_address, Some(host_address));
    assert!(read_matches);
    assert!(write_matches);
    drop(registered);

    source.free()?;
    destination.free()?;
    drop(source);
    drop(destination);
    drop(device);
    session.destroy()?;
    Ok(())
}

#[test]
#[ignore = "requires a GFX1201 GPU, KFD 1.20+, and a bound DRM render node"]
fn gfx1201_gpu_capability_contract() -> Result<(), Box<dyn Error>> {
    let mut session = Session::new(DriverContextLifetime::Process)?;
    let mut selected = None;
    session.enumerate(&mut |endpoint| {
        if endpoint
            .gpu()
            .is_some_and(|gpu| (gpu.gfx_major, gpu.gfx_minor, gpu.gfx_stepping) == (12, 0, 1))
        {
            selected = Some(endpoint);
        }
        Ok(())
    })?;
    let endpoint = selected.ok_or_else(|| io::Error::other("GFX1201 endpoint is unavailable"))?;
    let device = session.activate(&endpoint)?;
    let gpu = device.gpu()?;
    assert!(gpu.supports_expert_scheduling()?);
    assert_ne!(gpu.info().xcc_count, 0);
    assert_eq!(
        gpu.info().maximum_scratch_aperture_bytes(),
        (8_u64 << 30) * u64::from(gpu.info().xcc_count)
    );
    drop(device);
    session.destroy()?;
    Ok(())
}

/// Local rings on GFX1201 use the device's HDP flush aperture.
fn ring_publisher(
    gpu: GpuDevice<'_>,
    ring_memory: QueueRingMemory,
) -> Result<Option<HostPublisher>, Box<dyn Error>> {
    if ring_memory == QueueRingMemory::HostVisibleLocal {
        let publisher = gpu
            .open_host_publisher()?
            .ok_or_else(|| io::Error::other("local ring requires HDP publication"))?;
        Ok(Some(publisher))
    } else {
        Ok(None)
    }
}

/// Drain write-combined CPU stores, then complete the GPU's posted HDP flush.
fn publish_local_ring(publisher: Option<&HostPublisher>) -> Result<(), rocddi::Error> {
    if let Some(publisher) = publisher {
        complete_host_stores();
        publisher.publish()?;
    }
    Ok(())
}

/// A cached fault belongs to the VM and cannot establish queue retirement.
fn check_unpublished_queue(queue: &RetainedQueue<()>) -> Result<(), Box<dyn Error>> {
    match queue.query_vm_fault() {
        Ok(true) => return Err(io::Error::other("GPU VM fault before packet publication").into()),
        Ok(false) => (),
        Err(error) if error.kind() == rocddi::ErrorKind::Unsupported => (),
        Err(error) => return Err(error.into()),
    }
    queue.execution_status()?;
    assert_eq!(queue.progress()?, (0, 0));
    Ok(())
}

/// Require both command completion and consumption of the entire ring prefix.
fn wait_for_user_queue(
    queue: &RetainedQueue<()>,
    published: u64,
    expected: i64,
    completion: impl Fn() -> i64,
) -> Result<(), Box<dyn Error>> {
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let (read, write) = queue.progress()?;
        let value = completion();
        if read == published && write == published && value == expected {
            return Ok(());
        }
        if read > write || Instant::now() >= deadline {
            return Err(io::Error::other(format!(
                "queue did not retire: signal={value}, expected={expected}, \
                 read={read}, write={write}, published={published}, \
                 vm_fault={:?}, execution_status={:?}",
                queue.query_vm_fault(),
                queue.execution_status(),
            ))
            .into());
        }
        std::thread::yield_now();
    }
}

#[test]
#[ignore = "requires a GFX1201 GPU, KFD, and a bound DRM render node"]
fn gfx1201_user_sdma_queue_contract() -> Result<(), Box<dyn Error>> {
    gfx1201_user_sdma_queue(QueueRingMemory::System)
}

#[test]
#[ignore = "requires GFX1201 with HDP publication, CPU-visible VRAM, KFD, and a DRM render node"]
fn gfx1201_local_ring_sdma_queue_contract() -> Result<(), Box<dyn Error>> {
    gfx1201_user_sdma_queue(QueueRingMemory::HostVisibleLocal)
}

#[allow(
    clippy::too_many_lines,
    reason = "one native queue lifetime covers packet publication, retirement, and cleanup"
)]
fn gfx1201_user_sdma_queue(ring_memory: QueueRingMemory) -> Result<(), Box<dyn Error>> {
    const COPY_BYTES: usize = 256;
    const SLOT_BYTES: usize = 128;
    const FENCE_SYSTEM: u32 = 0x0013_0005;
    const TOKEN: u32 = 1;
    const GCR: u32 = 0x11 | (1 << 8);
    const WRITEBACK: u32 = (1 << 31) | (1 << 22);
    const INVALIDATE: u32 = (1 << 30) | (1 << 25) | (1 << 24) | (1 << 23);

    let session = Session::new(DriverContextLifetime::Process)?;
    let mut selected = None;
    session.enumerate(&mut |endpoint| {
        if endpoint.gpu().is_some_and(|gpu| {
            (gpu.gfx_major, gpu.gfx_minor, gpu.gfx_stepping) == (12, 0, 1)
                && gpu.queues.sdma_system_cache_control
        }) {
            selected = Some(endpoint);
        }
        Ok(())
    })?;
    let endpoint = selected.ok_or_else(|| io::Error::other("GFX1201 endpoint is unavailable"))?;
    if ring_memory == QueueRingMemory::HostVisibleLocal {
        assert!(endpoint.host_visible_local_memory_bytes >= 4096);
    }
    let device = session.activate(&endpoint)?;
    let gpu = device.gpu()?;
    let publisher = ring_publisher(gpu, ring_memory)?;
    let access = DeviceAccess::READ | DeviceAccess::WRITE;
    let source = device.allocate(MemoryKind::System, 4096, 4096, access)?;
    let destination = device.allocate(MemoryKind::System, 4096, 4096, access)?;
    // Keep the polled fence off the payload's cache lines.
    let signal = device.allocate(MemoryKind::System, 4096, 4096, access)?;
    let signal_info = signal.info();
    let signal_host = signal_info
        .host_address
        .ok_or_else(|| io::Error::other("signal has no host mapping"))?;
    assert_eq!(signal_host % 4, 0);
    assert_eq!(signal_info.device_address % 4, 0);
    // SAFETY: The aligned system allocation remains live until retirement.
    let signal_value = unsafe { AtomicU32::from_ptr(signal_host as *mut u32) };
    signal_value.store(0, Ordering::Relaxed);
    let source_info = source.info();
    let destination_info = destination.info();
    let source_host = source_info
        .host_address
        .ok_or_else(|| io::Error::other("source has no host mapping"))?;
    let destination_host = destination_info
        .host_address
        .ok_or_else(|| io::Error::other("destination has no host mapping"))?;
    let expected: [u8; COPY_BYTES] =
        std::array::from_fn(|index| (index as u8).wrapping_mul(13).wrapping_add(7));
    // SAFETY: Both allocations expose COPY_BYTES writable bytes. No host
    // reference to the destination survives publication of the copy.
    unsafe {
        std::ptr::copy_nonoverlapping(expected.as_ptr(), source_host as *mut u8, COPY_BYTES);
        std::ptr::write_bytes(destination_host as *mut u8, 0xa5, COPY_BYTES);
    }

    // SAFETY: This request contains no external GPU pointers. The single
    // producer writes one complete stream and stops before destruction.
    let queue = unsafe {
        gpu.create_queue_with_dependencies(
            QueueRequest {
                control_memory: rocddi::device::gpu::queue::QueueRingMemory::System,
                ring_size_bytes: 4096,
                parameters: QueueParameters::SdmaByEngine {
                    selection: SdmaEngineSelection::Id(0),
                    ring_memory,
                },
                priority: QueuePriority::Normal,
                device_producer: true,
            },
            (),
        )?
    };
    // A fault, timeout, failed destruction or panic must preserve every
    // potentially reachable owner through process teardown.
    let mut pending = RetainOnDrop::new((
        queue,
        source,
        destination,
        signal,
        publisher,
        device,
        session,
    ));
    let (queue, _, _, _, publisher, ..) = &mut *pending;
    check_unpublished_queue(queue)?;
    let transport = queue.info();
    assert_eq!(transport.sdma_engine_id, Some(0));
    assert_eq!(transport.index_unit_bytes, 1);
    assert_eq!(transport.read_index_width, QueueAccessWidth::Bits64);
    assert_eq!(transport.write_index_width, QueueAccessWidth::Bits64);
    assert_eq!(transport.doorbell_width, QueueAccessWidth::Bits64);
    assert!(transport.ring_size_bytes >= SLOT_BYTES as u64);
    assert_eq!(transport.read_index_host_address % 8, 0);
    assert_eq!(transport.write_index_host_address % 8, 0);
    assert_eq!(transport.doorbell_host_address % 8, 0);
    assert_ne!(transport.read_index_device_address, 0);
    assert_ne!(transport.write_index_device_address, 0);
    assert!(
        transport
            .doorbell_device_address
            .is_some_and(|address| address != 0)
    );

    // GFX1201 USER_GCR acquire, COPY_LINEAR, USER_GCR release, then an
    // uncached system-memory FENCE. Zero SDMA NOPs pad the 128-byte slot
    // exactly as in libamdf/examples/sdma-copy.c.
    let mut packet = [0_u32; SLOT_BYTES / 4];
    packet[0] = GCR;
    packet[2] = WRITEBACK | INVALIDATE;
    packet[5] = 1;
    packet[6] = COPY_BYTES as u32 - 1;
    packet[8] = source_info.device_address as u32;
    packet[9] = (source_info.device_address >> 32) as u32;
    packet[10] = destination_info.device_address as u32;
    packet[11] = (destination_info.device_address >> 32) as u32;
    packet[12] = GCR;
    packet[14] = WRITEBACK;
    packet[17] = FENCE_SYSTEM;
    packet[18] = signal_info.device_address as u32;
    packet[19] = (signal_info.device_address >> 32) as u32;
    packet[20] = TOKEN;
    // SAFETY: The live queue owns a writable ring of at least SLOT_BYTES.
    unsafe {
        std::ptr::copy_nonoverlapping(
            packet.as_ptr().cast::<u8>(),
            transport.ring_host_address as *mut u8,
            SLOT_BYTES,
        );
    }
    // Make local ring bytes visible before releasing the system index.
    publish_local_ring(publisher.as_ref())?;
    // SAFETY: The live queue exposes aligned 64-bit index and doorbell words.
    // The doorbell helper fences the index store before notifying SDMA.
    unsafe {
        (&*(transport.write_index_host_address as *const AtomicU64))
            .store(SLOT_BYTES as u64, Ordering::Release);
        store_ordered_mmio64(transport.doorbell_host_address, SLOT_BYTES as u64);
    }

    wait_for_user_queue(queue, SLOT_BYTES as u64, i64::from(TOKEN), || {
        i64::from(signal_value.load(Ordering::Acquire))
    })?;
    // SAFETY: The acquired system fence follows the payload writeback. The
    // destination is live and the sole producer publishes no further work.
    let copied = unsafe { (destination_host as *const [u8; COPY_BYTES]).read() };
    // SAFETY: The producer has stopped and SDMA consumed all published bytes.
    unsafe { queue.destroy()? };
    let (queue, mut source, mut destination, mut signal, publisher, device, mut session) =
        pending.into_inner();
    drop(queue);
    if let Some(mut publisher) = publisher {
        publisher.close()?;
    }
    signal.free()?;
    source.free()?;
    destination.free()?;
    drop((signal, source, destination, device));
    session.destroy()?;
    assert_eq!(copied, expected);
    Ok(())
}

#[test]
#[ignore = "requires a GFX1201 GPU, KFD, and a bound DRM render node"]
fn gfx1201_aql_barrier_contract() -> Result<(), Box<dyn Error>> {
    gfx1201_aql_barrier(false, QueueRingMemory::System)
}

#[test]
#[ignore = "requires GFX1201 with KFD GWS and a bound DRM render node"]
fn gfx1201_gws_aql_barrier_contract() -> Result<(), Box<dyn Error>> {
    gfx1201_aql_barrier(true, QueueRingMemory::System)
}

#[test]
#[ignore = "requires GFX1201 with HDP publication, CPU-visible VRAM, KFD, and a DRM render node"]
fn gfx1201_local_ring_aql_barrier_contract() -> Result<(), Box<dyn Error>> {
    gfx1201_aql_barrier(false, QueueRingMemory::HostVisibleLocal)
}

#[test]
#[ignore = "requires GFX1201 with HDP publication, CPU-visible VRAM, KFD GWS, and a DRM render node"]
fn gfx1201_local_ring_gws_aql_barrier_contract() -> Result<(), Box<dyn Error>> {
    gfx1201_aql_barrier(true, QueueRingMemory::HostVisibleLocal)
}

#[allow(
    clippy::too_many_lines,
    reason = "one native queue lifetime covers AQL publication, completion, and teardown"
)]
fn gfx1201_aql_barrier(
    global_work_sync: bool,
    ring_memory: QueueRingMemory,
) -> Result<(), Box<dyn Error>> {
    const AQL_PACKET_BYTES: usize = 64;
    const BARRIER_HEADER: u32 = 3 | (1 << 8) | (2 << 9) | (2 << 11);

    let session = Session::new(DriverContextLifetime::Process)?;
    let mut selected = None;
    session.enumerate(&mut |endpoint| {
        if endpoint
            .gpu()
            .is_some_and(|gpu| (gpu.gfx_major, gpu.gfx_minor, gpu.gfx_stepping) == (12, 0, 1))
        {
            selected = Some(endpoint);
        }
        Ok(())
    })?;
    let endpoint = selected.ok_or_else(|| io::Error::other("GFX1201 endpoint is unavailable"))?;
    let device = session.activate(&endpoint)?;
    let gpu = device.gpu()?;
    let publisher = ring_publisher(gpu, ring_memory)?;
    if global_work_sync {
        assert_ne!(gpu.info().gws_count, 0);
    }
    if ring_memory == QueueRingMemory::HostVisibleLocal {
        assert!(endpoint.host_visible_local_memory_bytes >= 4096);
    }
    let signal = device.allocate(
        MemoryKind::System,
        4096,
        4096,
        DeviceAccess::READ | DeviceAccess::WRITE,
    )?;
    let signal_info = signal.info();
    let signal_host = signal_info
        .host_address
        .ok_or_else(|| io::Error::other("signal has no host mapping"))?;
    assert_eq!(signal_host % 64, 0);
    assert_eq!(signal_info.device_address % 64, 0);
    // AMD's 64-byte user signal record has its kind at byte 0 and its
    // completion value at byte 8. Both addresses belong to the live allocation.
    let signal_value = unsafe {
        std::ptr::write_bytes(signal_host as *mut u8, 0, 64);
        (&*(signal_host as *const AtomicI64)).store(1, Ordering::Relaxed);
        let value = &*((signal_host + 8) as *const AtomicI64);
        value.store(1, Ordering::Relaxed);
        value
    };

    // SAFETY: The sole producer writes one complete packet before ringing the
    // doorbell. Its completion signal stays mapped until native retirement.
    let queue = unsafe {
        gpu.create_queue_with_dependencies(
            QueueRequest {
                control_memory: rocddi::device::gpu::queue::QueueRingMemory::System,
                ring_size_bytes: 4096,
                parameters: QueueParameters::Aql {
                    producer_mode: if global_work_sync {
                        QueueProducerMode::Multiple
                    } else {
                        QueueProducerMode::Single
                    },
                    ring_memory,
                    global_work_sync,
                    inactive_signal: None,
                    error_event: None,
                    scratch: None,
                },
                priority: QueuePriority::Normal,
                device_producer: false,
            },
            (),
        )?
    };
    let mut pending = RetainOnDrop::new((queue, publisher, signal, device, session));
    let (queue, publisher, ..) = &mut *pending;
    check_unpublished_queue(queue)?;
    let transport = queue.info();
    assert_eq!(transport.index_unit_bytes, AQL_PACKET_BYTES as u32);
    assert_eq!(transport.read_index_width, QueueAccessWidth::Bits64);
    assert_eq!(transport.write_index_width, QueueAccessWidth::Bits64);
    assert_eq!(transport.doorbell_width, QueueAccessWidth::Bits64);
    assert_eq!(transport.ring_host_address % AQL_PACKET_BYTES, 0);
    assert_eq!(transport.write_index_host_address % 8, 0);
    assert_eq!(transport.doorbell_host_address % 8, 0);
    assert!(transport.ring_size_bytes >= AQL_PACKET_BYTES as u64);

    let mut packet = [0_u8; AQL_PACKET_BYTES];
    packet[56..64].copy_from_slice(&signal_info.device_address.to_ne_bytes());
    // SAFETY: The control allocation is system memory. Reserve slot zero
    // atomically even on MULTI. The empty ring has space for the whole packet.
    unsafe {
        let write = AtomicU64::from_ptr(transport.write_index_host_address as *mut u64);
        let slot = write.fetch_add(1, Ordering::Relaxed);
        assert_eq!(slot, 0);
        let ring = transport.ring_host_address as *mut u8;
        // Keep the header INVALID while storing the body. Firmware may poll
        // the slot before the doorbell, so drain WC stores before publication.
        std::ptr::copy_nonoverlapping(packet.as_ptr().add(4), ring.add(4), AQL_PACKET_BYTES - 4);
        publish_local_ring(publisher.as_ref())?;
        AtomicU32::from_ptr(ring.cast()).store(BARRIER_HEADER, Ordering::Release);
        // Complete the posted local header write before notifying CP.
        publish_local_ring(publisher.as_ref())?;
        store_ordered_mmio64(transport.doorbell_host_address, slot);
    }

    wait_for_user_queue(queue, 1, 0, || signal_value.load(Ordering::Acquire))?;
    // SAFETY: The sole producer has stopped, the barrier completed and the
    // packet was consumed. Keep all owners on any native destruction failure.
    unsafe { queue.destroy()? };
    let (queue, publisher, mut signal, device, mut session) = pending.into_inner();
    drop(queue);
    if let Some(mut publisher) = publisher {
        publisher.close()?;
    }
    signal.free()?;
    drop(signal);
    drop(device);
    session.destroy()?;
    Ok(())
}
