// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

//! Compare queue destruction against a small public-handle lifetime model.

use super::*;

#[test]
fn destroy_matches_the_handle_model() {
    use Action::{Consume, Observe, Stop, Unmap};

    // A consuming native error intentionally retains the simulated driver
    // owner. Run the histories in a child so all retained owners disappear
    // before the remaining tests run.
    const CHILD: &str = "AMDF_QUEUE_MODEL_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["destroy_matches_the_handle_model", "--nocapture"])
            .env(CHILD, "1")
            .output()
            .unwrap();
        assert!(
            output.status.success()
                && String::from_utf8_lossy(&output.stdout).contains("checked all queue histories"),
            "child {:?}\n{}\n{}",
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }
    let mut totals = [0_usize; 4];
    for order in orders([Unmap(0), Unmap(1), Consume, Stop, Observe]) {
        for observation in [0, BUSY, LOST, INTERNAL] {
            for stop_fails in [false, true] {
                for reject_once in [false, true] {
                    for cleanup_fails in [false, true] {
                        let (attempts, result) =
                            run(order, observation, stop_fails, reject_once, cleanup_fails)
                                .unwrap();
                        totals[0] += 1;
                        totals[1] += attempts;
                        totals[2] += usize::from(result == 0);
                        totals[3] += usize::from(result != 0);
                    }
                }
            }
        }
    }
    // Include inputs sharing a prefix before early disposal. Check the
    // number of inputs, attempts, releases and retained owners separately.
    assert_eq!(totals, [120 * 4 * 2 * 2 * 2, 22_188, 996, 2_844]);
    println!("checked all queue histories");
}

#[derive(Clone, Copy, Debug)]
enum Action {
    Unmap(usize),
    Consume,
    Stop,
    Observe,
}

fn orders(mut actions: [Action; 5]) -> Vec<[Action; 5]> {
    fn visit(actions: &mut [Action; 5], start: usize, out: &mut Vec<[Action; 5]>) {
        if start == actions.len() {
            out.push(*actions);
        }
        for index in start..actions.len() {
            actions.swap(start, index);
            visit(actions, start + 1, out);
            actions.swap(start, index);
        }
    }
    let mut out = Vec::new();
    visit(&mut actions, 0, &mut out);
    out
}

// Only the documented API BUSY result preserves the public handle.
// A native EBUSY at removal or cleanup is a consuming error once the
// caller satisfies the preconditions. Such cases intentionally retain
// one private fixture reference until the test process exits.
fn run(
    order: [Action; 5],
    mut observation: u64,
    stop_fails: bool,
    reject_once: bool,
    cleanup_fails: bool,
) -> Option<(usize, u64)> {
    let native_busy = (u64::from(AMDF_STATUS_DOMAIN_ERRNO) << 32) | 16;
    let map = crate::API.user_queue_map.unwrap();
    let unmap = crate::API.user_queue_mapping_destroy.unwrap();
    let destroy = crate::API.user_queue_destroy.unwrap();
    let stop = crate::GPU_TABLES[5].user_queue_inactivate.unwrap();
    let environment = Environment::new();
    let (owner, fixture) = fixture_queue(&environment);
    let queue = owner.into_raw().cast();
    let mut mappings = [ptr::null_mut(); 2];
    for mapping in &mut mappings {
        // SAFETY: Exclusive access to the live queue and a fresh output.
        assert_eq!(unsafe { map(queue, ptr::null_mut(), mapping) }, 0);
    }
    let mut visible = observation == 0;
    let mut consumed = false;
    let mut stopped = None;
    let mut cleanups = 0;
    fixture.producer.store(1, Ordering::Release);
    fixture.error.store(observation, Ordering::Release);
    fixture.controls_readable.store(visible, Ordering::Release);
    fixture.fail_removal.store(stop_fails, Ordering::Release);
    fixture
        .busy_destroy_once
        .store(reject_once, Ordering::Release);
    fixture
        .fail_destroy_once
        .store(cleanup_fails, Ordering::Release);
    fixture.destroy_errno.store(16, Ordering::Release);

    // One final attempt resolves a possible native preflight rejection.
    for step in 0..=order.len() + 1 {
        if let Some(action) = step.checked_sub(1).and_then(|i| order.get(i)) {
            match *action {
                Action::Unmap(index) => {
                    let mapping = std::mem::replace(&mut mappings[index], ptr::null_mut());
                    // SAFETY: Each mapping appears exactly once before disposal.
                    assert_eq!(unsafe { unmap(mapping) }, 0);
                }
                Action::Consume => {
                    // Successful removal can leave the packet unconsumed.
                    if stopped != Some(0) {
                        fixture.consumed.store(1, Ordering::Release);
                        consumed = true;
                    }
                }
                Action::Observe => {
                    visible = true;
                    fixture.controls_readable.store(true, Ordering::Release);
                    // Transient contention clears. Terminal errors persist
                    // even when retained controls become readable.
                    if observation == BUSY {
                        observation = 0;
                        fixture.error.store(0, Ordering::Release);
                    }
                }
                Action::Stop => {
                    let result = if stop_fails { native_busy } else { 0 };
                    // SAFETY: Prior destroy attempts preserved the handle.
                    // Both exclusive calls must report the same removal.
                    unsafe {
                        assert_eq!(stop(queue), result);
                        assert_eq!(stop(queue), result);
                    }
                    stopped = Some(result);
                }
            }
        }

        let previous_cleanups = cleanups;
        let borrowed = mappings.iter().any(|mapping| !mapping.is_null());
        let can_release = stopped == Some(0) || (consumed && visible);
        let expected = if borrowed || !can_release {
            BUSY
        } else if stopped == Some(native_busy) {
            native_busy
        } else if stopped.is_none() && observation == INTERNAL {
            INTERNAL
        } else {
            cleanups += 1;
            if reject_once && cleanups == 1 {
                BUSY
            } else if cleanup_fails {
                native_busy
            } else {
                0
            }
        };
        // SAFETY: Exclusive ownership continues only on verified API BUSY.
        let actual = unsafe { destroy(queue) };
        assert_eq!(actual, expected, "step {step}, order {order:?}");
        assert_eq!(
            environment.queues.load(Ordering::Acquire),
            u64::from(actual == BUSY)
        );
        assert_eq!(
            fixture.removal_calls.load(Ordering::Acquire),
            u64::from(stopped.is_some())
        );
        assert_eq!(fixture.destroy_calls.load(Ordering::Acquire), cleanups);
        assert_eq!(Arc::strong_count(&fixture), if actual == 0 { 1 } else { 2 });
        if actual != BUSY {
            // The fixture releases its control words even on a late
            // cleanup error. Earlier failures retain the words too.
            assert_eq!(
                fixture.backing_live.load(Ordering::Acquire),
                cleanups == previous_cleanups
            );
            return Some((step + 1, actual));
        }
        assert!(fixture.backing_live.load(Ordering::Acquire));
    }
    None
}
