// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

//! Exercise the tool-only queue table against a real proxy and lower AQL ring.

use super::*;
use crate::api::queue::{core::*, index::*, intercept::*};
use crate::api::signal::{atomic::*, core::*};
use std::time::Instant;

const OUTPUTS: i64 = 65;

/// Records calls in forwarding order. Static storage outlives the worker even
/// if an assertion fails before the isolated test process exits.
static EVENTS: Mutex<Vec<Event>> = Mutex::new(Vec::new());

#[derive(Debug, PartialEq, Eq)]
enum Event {
    Input(u64),
    Rewritten(u64, u64),
    Marker(u64, u64, usize),
    Inactivate(Status),
    Destroy(Status),
}

fn record(event: Event) {
    EVENTS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .push(event);
}

unsafe extern "C" fn marker(packet: *const InterceptMarker, lower: *mut HsaQueue, index: u64) {
    // SAFETY: The forwarding worker lends this exact marker through the call.
    record(Event::Marker(
        unsafe { (*packet).user_data[0] },
        index,
        lower as usize,
    ));
}

// The outer callback drops packet zero and expands packet one beyond a full
// lower ring. Each writer call must restart at the same inner callback.
unsafe extern "C" fn expand(
    packets: *const c_void,
    count: u64,
    index: u64,
    proxy: *mut c_void,
    write: PacketWriter,
) {
    record(Event::Input(index));
    // SAFETY: The test retains the proxy through all callbacks. Callback
    // teardown must reject rather than waiting for its own drain.
    unsafe {
        if index == 0 {
            record(Event::Inactivate(hsa_queue_inactivate(proxy.cast())));
            record(Event::Destroy(hsa_queue_destroy(proxy.cast())));
            return;
        }
        for _ in 0..OUTPUTS {
            write(packets, count);
        }
    }
}

unsafe extern "C" fn annotate(
    packets: *const c_void,
    count: u64,
    index: u64,
    _: *mut c_void,
    write: PacketWriter,
) {
    record(Event::Rewritten(index, count));
    let marker = InterceptMarker {
        header: PACKET_TYPE_VENDOR,
        format: INTERCEPT_MARKER_FORMAT,
        reserved: [0; 5],
        callback: Some(marker),
        user_data: [index; 6],
    };
    // SAFETY: Each writer consumes its complete packet span synchronously.
    unsafe {
        write((&raw const marker).cast(), 1);
        write(packets, count);
    }
}

#[test]
#[allow(clippy::unwrap_used)]
#[ignore = "requires a qualified GPU and KFD runtime; run in isolation"]
fn nested_writers_preserve_markers_across_lower_ring_wrap() {
    assert_eq!(crate::hsa_init(), SUCCESS);
    let agent = HsaAgent {
        handle: GPU_AGENT_BASE,
    };
    let mut proxy = ptr::null_mut();
    let mut done = HsaSignal { handle: 0 };
    // SAFETY: This test is the sole producer. It retains both queue and signal
    // until the hardware completes all rewritten barriers and joins the proxy
    // before inspecting the complete callback history.
    let lower = unsafe {
        assert_eq!(
            hsa_amd_queue_intercept_create(
                agent,
                64,
                QUEUE_TYPE_SINGLE,
                None,
                ptr::null_mut(),
                0,
                0,
                &raw mut proxy,
            ),
            SUCCESS
        );
        let lower = {
            let guard = lock().unwrap();
            guard.as_ref().unwrap().queue_state.intercept_queues[&(proxy as usize)].lower
        };
        assert_ne!(proxy as usize, lower);
        assert_eq!(
            hsa_amd_queue_intercept_register(proxy, Some(annotate), ptr::null_mut()),
            SUCCESS
        );
        assert_eq!(
            hsa_amd_queue_intercept_register(proxy, Some(expand), proxy.cast()),
            SUCCESS
        );
        assert_eq!(
            hsa_signal_create(OUTPUTS, 0, ptr::null(), &raw mut done),
            SUCCESS
        );
        assert_eq!(hsa_queue_add_write_index_relaxed(proxy, 2), 0);
        for i in 0..2 {
            let slot = (*proxy).base_address.cast::<Packet>().add(i);
            // The zeroed BARRIER_AND body has no dependencies. Its last word
            // is the completion signal, shared by every expanded packet.
            ptr::write_bytes(ptr::addr_of_mut!((*slot).payload), 0, 1);
            slot.cast::<u64>().add(7).write(done.handle);
            AtomicU16::from_ptr(ptr::addr_of_mut!((*slot).header))
                .store(3 | (2 << 9) | (2 << 11), Ordering::Release);
        }
        hsa_signal_store_screlease((*proxy).doorbell_signal, 1);
        let deadline = Instant::now() + Duration::from_secs(10);
        while hsa_signal_load_scacquire(done) != 0 {
            assert!(Instant::now() < deadline, "missing rewritten completion");
            thread::yield_now();
        }
        assert_eq!(hsa_queue_load_read_index_scacquire(proxy), 2);
        assert_eq!(hsa_queue_inactivate(proxy), SUCCESS);
        assert_eq!(
            hsa_amd_queue_intercept_register(proxy, Some(annotate), ptr::null_mut()),
            INVALID_QUEUE
        );
        assert_eq!(hsa_queue_destroy(proxy), SUCCESS);
        assert_eq!(hsa_signal_destroy(done), SUCCESS);
        lower
    };
    assert_eq!(crate::hsa_shut_down(), SUCCESS);
    let mut expected = vec![
        Event::Input(0),
        Event::Inactivate(INVALID_RUNTIME_STATE),
        Event::Destroy(INVALID_RUNTIME_STATE),
        Event::Input(1),
    ];
    expected.extend((0..OUTPUTS).map(|_| Event::Rewritten(1, 1)));
    expected.extend((0..OUTPUTS).map(|index| Event::Marker(1, index as u64, lower)));
    assert_eq!(
        *EVENTS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner),
        expected
    );
}

#[test]
#[ignore = "requires a qualified GPU and KFD runtime; run in isolation"]
fn cooperative_queue_keeps_the_first_published_handle() {
    static NOTIFIED: AtomicBool = AtomicBool::new(false);
    unsafe extern "C" fn hidden(_: *const HsaQueue, _: HsaAgent, _: *mut c_void) {
        NOTIFIED.store(true, Ordering::Release);
    }

    assert_eq!(crate::hsa_init(), SUCCESS);
    let agent = HsaAgent {
        handle: GPU_AGENT_BASE,
    };
    let mut supported = false;
    let mut first = ptr::null_mut();
    let mut second = ptr::null_mut();
    // SAFETY: Callback storage is static. Each successful creation contributes
    // one public reference and each lookup occurs while a reference is live.
    unsafe {
        assert_eq!(
            crate::hsa_agent_get_info(
                agent,
                AMD_AGENT_INFO_COOPERATIVE_QUEUES,
                (&raw mut supported).cast()
            ),
            SUCCESS
        );
        assert_eq!(
            hsa_amd_runtime_queue_create_register(Some(hidden), ptr::null_mut()),
            SUCCESS
        );
        assert_eq!(
            hsa_amd_runtime_queue_create_register(Some(hidden), ptr::null_mut()),
            ERROR
        );

        let plain = |out| {
            hsa_queue_create(
                agent,
                64,
                QUEUE_TYPE_COOPERATIVE,
                None,
                ptr::null_mut(),
                0,
                0,
                out,
            )
        };
        let proxy = |out| {
            hsa_amd_queue_intercept_create(
                agent,
                64,
                QUEUE_TYPE_COOPERATIVE,
                None,
                ptr::null_mut(),
                0,
                0,
                out,
            )
        };
        if supported {
            // A live plain handle cannot be replaced by a proxy.
            assert_eq!(plain(&raw mut first), SUCCESS);
            assert_eq!(proxy(&raw mut second), INVALID_QUEUE_CREATION);
            assert_eq!(
                hsa_amd_queue_intercept_register(first, Some(annotate), ptr::null_mut()),
                INVALID_QUEUE
            );
            assert_eq!(hsa_queue_destroy(first), SUCCESS);

            // A proxy created first can serve both callers. Final teardown
            // must release the cooperative slot for another plain queue.
            assert_eq!(proxy(&raw mut first), SUCCESS);
            assert_eq!(plain(&raw mut second), SUCCESS);
            assert_eq!(first, second);
            assert_eq!(hsa_queue_destroy(first), SUCCESS);
            assert_eq!(
                hsa_amd_queue_intercept_register(second, Some(annotate), ptr::null_mut()),
                SUCCESS
            );
            assert_eq!(hsa_queue_destroy(second), SUCCESS);
            assert_eq!(plain(&raw mut first), SUCCESS);
            assert_eq!(hsa_queue_destroy(first), SUCCESS);
        } else {
            assert_eq!(proxy(&raw mut first), INVALID_QUEUE_CREATION);
            assert_eq!(plain(&raw mut second), INVALID_QUEUE_CREATION);
        }
    }
    // These are public queues. The runtime notifier is reserved for hidden queues.
    assert!(!NOTIFIED.load(Ordering::Acquire));
    assert_eq!(crate::hsa_shut_down(), SUCCESS);
}
