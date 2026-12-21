// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

//! Sampling buffer handoff, partial callback consumption and retry.

#![allow(clippy::unwrap_used)]

use super::*;
use std::ptr;

struct Client {
    stop_after: Option<usize>,
    calls: Vec<(usize, usize)>,
    received: Vec<u8>,
    previous: *mut c_void,
}

impl Client {
    fn new(stop_after: Option<usize>) -> Self {
        Self {
            stop_after,
            calls: Vec::new(),
            received: Vec::new(),
            previous: ptr::null_mut(),
        }
    }
}

/// Consume a prefix in two calls. A zero-size request leaves the suffix
/// queued for the next delivery, even if the prefix itself was empty.
unsafe extern "C" fn receive(
    data: *mut c_void,
    available: usize,
    lost: usize,
    copy: PcSamplingDataCopyCallback,
    token: *mut c_void,
) {
    // SAFETY: Both tests retain one client through synchronous delivery.
    let client = unsafe { &mut *data.cast::<Client>() };
    assert!(CallbackScope::active());
    client.calls.push((available, lost));
    let copy = copy.unwrap();
    let mut bytes = vec![0xcc; available + 1];
    let destination = bytes.as_mut_ptr().cast();
    let stop = client.stop_after.take();
    let count = stop.unwrap_or(available);
    let first = count / 2;
    // SAFETY: All nonempty destinations have room for the requested bytes.
    // The callback token is opaque. The old token must be rejected.
    unsafe {
        assert_eq!(copy(client.previous, 1, destination), INVALID_ARGUMENT);
        assert_eq!(copy(token, available + 1, destination), INVALID_ARGUMENT);
        assert_eq!(copy(token, 1, ptr::null_mut()), INVALID_ARGUMENT);
        if first != 0 {
            assert_eq!(copy(token, first, destination), SUCCESS);
        }
        if count != first {
            assert_eq!(
                copy(token, count - first, bytes.as_mut_ptr().add(first).cast()),
                SUCCESS
            );
        }
        if stop.is_some() {
            assert_eq!(copy(token, 0, ptr::null_mut()), SUCCESS);
            assert_eq!(copy(token, 1, destination), INVALID_ARGUMENT);
        }
    }
    assert!(bytes[count..].iter().all(|&byte| byte == 0xcc));
    client.received.extend_from_slice(&bytes[..count]);
    client.previous = token;
}

#[test]
fn every_copy_prefix_preserves_the_suffix_and_reports_loss_once() {
    for prefix in 0..=5 {
        let mut client = Client::new(Some(prefix));
        let mut pending: VecDeque<_> = (0..13).collect();
        let mut lost = 7;
        let data = ptr::from_mut(&mut client).cast();
        deliver_pending(&mut pending, &mut lost, 5, receive, data, false);
        assert_eq!(client.calls, [(5, 7)]);
        assert_eq!(client.received, (0..13).take(prefix).collect::<Vec<_>>());
        assert_eq!(pending, (0..13).skip(prefix).collect::<VecDeque<_>>());
        assert_eq!(lost, 0);
        // SAFETY: The output is writable. The expired token cannot read
        // anything even while the pending bytes still exist.
        let mut byte = 0xcc_u8;
        assert_eq!(
            unsafe { copy_samples(client.previous, 1, ptr::from_mut(&mut byte).cast()) },
            INVALID_ARGUMENT
        );
        assert_eq!(byte, 0xcc);
        deliver_pending(
            &mut pending,
            &mut lost,
            5,
            receive,
            ptr::from_mut(&mut client).cast(),
            false,
        );
        assert_eq!(pending.len(), (13 - prefix) % 5);
        deliver_pending(
            &mut pending,
            &mut lost,
            5,
            receive,
            ptr::from_mut(&mut client).cast(),
            true,
        );
        assert!(pending.is_empty());
        assert_eq!(client.received, (0..13).collect::<Vec<_>>());
        assert!(
            client.calls[1..]
                .iter()
                .all(|&(size, lost)| (1..=5).contains(&size) && lost == 0)
        );
        assert!(!CallbackScope::active());
    }
}

#[test]
fn copy_token_is_local_to_the_innermost_callback_on_its_thread() {
    let bytes = [42_u8];
    let outer = CopyScope::enter(bytes.as_ptr(), bytes.len()).unwrap();
    let address = outer.opaque_token().addr();
    let copy = move || {
        let mut output = 0_u8;
        // SAFETY: The source remains live until both scopes and the worker
        // are gone. The destination is private to this invocation.
        let result = unsafe {
            copy_samples(
                ptr::without_provenance_mut(address),
                1,
                ptr::from_mut(&mut output).cast(),
            )
        };
        (result, output)
    };
    assert_eq!(thread::spawn(copy).join().unwrap(), (INVALID_ARGUMENT, 0));
    let nested = CopyScope::enter(bytes.as_ptr(), 1).unwrap();
    assert_eq!(copy(), (INVALID_ARGUMENT, 0));
    drop(nested);
    assert_eq!(copy(), (SUCCESS, 42));
    assert_eq!(copy(), (INVALID_ARGUMENT, 0));
    assert_eq!(outer.progress(), Some((1, false)));
}

#[test]
#[ignore = "requires a qualified GFX1201 GPU and KFD runtime; run in isolation"]
fn prepared_buffers_retry_the_same_half_and_count_lost_records_once() {
    // Use the real device mappings, signal layout and control path. Do not
    // activate sampling or install a trap. This thread is the only writer.
    assert_eq!(crate::hsa_init(), SUCCESS);
    let (device, info, page, restore) = {
        let guard = crate::lifecycle::lock().unwrap();
        let runtime = guard.as_ref().unwrap();
        let gpu = &runtime.agents.gpus[0];
        let restore = runtime
            .debugger
            .as_ref()
            .unwrap()
            .restore_token(&gpu.device)
            .unwrap();
        (
            gpu.device.clone(),
            gpu.info(),
            runtime.agents.host_page_size,
            restore,
        )
    };
    let mut client = Box::new(Client::new(None));
    // SAFETY: Resources is dropped before the client and no worker is started.
    let data = unsafe { CallbackArg::new(ptr::from_mut(&mut *client).cast()) };
    let request = PcSamplingRequest {
        method: PcSamplingMethod::HostTrap,
        unit: rocddi::device::gpu::profiling::PcSamplingIntervalUnit::Microseconds,
        interval: 512,
    };
    let mut resources = Resources::prepare(
        device,
        &info,
        request,
        None,
        4 * SAMPLE_BYTES,
        page,
        Some(receive),
        data,
        restore,
    )
    .unwrap();
    assert_eq!(resources.xcc.len(), 1);
    let buffer = &resources.xcc[0];
    assert_eq!(buffer.capacity, 2);
    assert_eq!(buffer.metadata().capacity, 2);
    // SAFETY: Each prepared half has space for two records and the
    // device has never received a pointer to this stream.
    unsafe {
        ptr::write_bytes(buffer.samples(0) as *mut u8, 0x11, 2 * SAMPLE_BYTES);
        ptr::write_bytes(buffer.samples(1) as *mut u8, 0x22, SAMPLE_BYTES);
    }
    buffer.signal(0).store(0, Ordering::Release);
    buffer.metadata().ticket.store(3, Ordering::Release);
    buffer.metadata().written0.store(1, Ordering::Release);
    assert_eq!(resources.flush(), ERROR);
    assert!(resources.pending.is_empty());
    assert_eq!(resources.lost, 1);
    let buffer = &resources.xcc[0];
    assert_eq!(buffer.pending_swap, Some((0, 2)));
    assert_eq!(buffer.signal(0).load(Ordering::Acquire), 0);
    assert_eq!(buffer.metadata().ticket.load(Ordering::Acquire), 1 << 63);

    // The next half receives a complete record before the original writer
    // finishes. Retry must retire both halves in order without a second loss.
    buffer.metadata().ticket.fetch_add(1, Ordering::AcqRel);
    buffer.metadata().written1.store(1, Ordering::Release);
    buffer.metadata().written0.store(2, Ordering::Release);
    assert_eq!(resources.flush(), SUCCESS);
    assert_eq!(resources.flush(), SUCCESS);
    assert_eq!(client.calls, [(3 * SAMPLE_BYTES, 1)]);
    assert_eq!(
        &client.received[..2 * SAMPLE_BYTES],
        &[0x11; 2 * SAMPLE_BYTES]
    );
    assert_eq!(&client.received[2 * SAMPLE_BYTES..], &[0x22; SAMPLE_BYTES]);
    let buffer = &resources.xcc[0];
    assert_eq!(buffer.pending_swap, None);
    assert_eq!(buffer.metadata().written0.load(Ordering::Acquire), 0);
    assert_eq!(buffer.metadata().written1.load(Ordering::Acquire), 0);
    for i in 0..2 {
        assert_eq!(buffer.signal(i).load(Ordering::Acquire), 1);
    }
    drop(resources);
    assert_eq!(crate::hsa_shut_down(), SUCCESS);
}
