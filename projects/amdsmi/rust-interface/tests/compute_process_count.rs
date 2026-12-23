// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// The compute-process calls count, then read, and count again when more
// processes, or GPUs of a process, appeared in between. The fakes below stand in
// for the library calls; each mirrors the rsmi call that the amdsmi call
// returns the status of (rocm_smi.cc), so a change there must be made here too.

use amdsmi::{AmdsmiProcessInfoT, AmdsmiStatusT};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Mutex;

// How many items (processes, or GPUs of a process) the fake library has, how
// many appear after each of the next GROWING_COUNTS counts, how many go after
// the next count, and how many reads (calls with a buffer) it saw.
static ITEMS: AtomicU32 = AtomicU32::new(0);
static GROWTH_PER_COUNT: AtomicU32 = AtomicU32::new(0);
static GROWING_COUNTS: AtomicU32 = AtomicU32::new(0);
static GONE_AFTER_COUNT: AtomicU32 = AtomicU32::new(0);
static READS: AtomicU32 = AtomicU32::new(0);
static SERIAL: Mutex<()> = Mutex::new(());

const FIRST_PID: u32 = 2000;
const PID: u32 = 77;

// After a count: items appear or go, as set up.
fn after_count() {
    if GROWING_COUNTS.load(Ordering::SeqCst) > 0 {
        GROWING_COUNTS.fetch_sub(1, Ordering::SeqCst);
        ITEMS.fetch_add(GROWTH_PER_COUNT.load(Ordering::SeqCst), Ordering::SeqCst);
    }
    let gone = GONE_AFTER_COUNT.swap(0, Ordering::SeqCst);
    ITEMS.fetch_sub(gone.min(ITEMS.load(Ordering::SeqCst)), Ordering::SeqCst);
}

// Mirrors rsmi_compute_process_info_get(): a NULL buffer is a count. Otherwise
// it writes up to *num_items processes and returns INSUFFICIENT_SIZE if more
// run, or lowers *num_items to the number that run.
#[no_mangle]
unsafe extern "C" fn amdsmi_get_gpu_compute_process_info(
    procs: *mut AmdsmiProcessInfoT,
    num_items: *mut u32,
) -> AmdsmiStatusT {
    let running = ITEMS.load(Ordering::SeqCst);
    if procs.is_null() {
        *num_items = running;
        after_count();
        return AmdsmiStatusT::AmdsmiStatusSuccess;
    }
    READS.fetch_add(1, Ordering::SeqCst);
    let capacity = *num_items;
    for i in 0..capacity.min(running) {
        let mut info: AmdsmiProcessInfoT = std::mem::zeroed();
        info.process_id = FIRST_PID + i;
        procs.add(i as usize).write(info);
    }
    if capacity < running {
        return AmdsmiStatusT::AmdsmiStatusInsufficientSize;
    }
    *num_items = running;
    AmdsmiStatusT::AmdsmiStatusSuccess
}

// Mirrors rsmi_compute_process_gpus_get(): a NULL list is a count. Otherwise it
// writes up to *num_devices indices and returns INSUFFICIENT_SIZE if the
// process uses more GPUs, or sets *num_devices to the number it uses.
#[no_mangle]
unsafe extern "C" fn amdsmi_get_gpu_compute_process_gpus(
    pid: u32,
    dv_indices: *mut u32,
    num_devices: *mut u32,
) -> AmdsmiStatusT {
    assert_eq!(pid, PID);
    let gpus = ITEMS.load(Ordering::SeqCst);
    if dv_indices.is_null() {
        *num_devices = gpus;
        after_count();
        return AmdsmiStatusT::AmdsmiStatusSuccess;
    }
    READS.fetch_add(1, Ordering::SeqCst);
    let capacity = *num_devices;
    for i in 0..capacity.min(gpus) {
        dv_indices.add(i as usize).write(i);
    }
    if capacity < gpus {
        return AmdsmiStatusT::AmdsmiStatusInsufficientSize;
    }
    *num_devices = gpus;
    AmdsmiStatusT::AmdsmiStatusSuccess
}

fn set_up(items: u32, growth_per_count: u32, growing_counts: u32) {
    ITEMS.store(items, Ordering::SeqCst);
    GROWTH_PER_COUNT.store(growth_per_count, Ordering::SeqCst);
    GROWING_COUNTS.store(growing_counts, Ordering::SeqCst);
    GONE_AFTER_COUNT.store(0, Ordering::SeqCst);
    READS.store(0, Ordering::SeqCst);
}

fn pids(procs: &[AmdsmiProcessInfoT]) -> Vec<u32> {
    procs.iter().map(|process| process.process_id).collect()
}

#[test]
fn compute_processes_are_counted_again_when_one_starts_before_the_read() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    set_up(1, 1, 1);
    let (procs, num_items) = amdsmi::amdsmi_get_gpu_compute_process_info().unwrap();
    assert_eq!(pids(&procs), vec![FIRST_PID, FIRST_PID + 1]);
    assert_eq!(num_items, 2);
    assert_eq!(READS.load(Ordering::SeqCst), 2);
}

#[test]
fn compute_processes_are_those_still_running_at_the_read() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    set_up(3, 0, 0);
    GONE_AFTER_COUNT.store(2, Ordering::SeqCst);
    let (procs, num_items) = amdsmi::amdsmi_get_gpu_compute_process_info().unwrap();
    assert_eq!(pids(&procs), vec![FIRST_PID]);
    assert_eq!(num_items, 1);
}

#[test]
fn compute_processes_fail_after_three_reads_when_processes_keep_starting() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    set_up(1, 1, u32::MAX);
    let status = amdsmi::amdsmi_get_gpu_compute_process_info().unwrap_err();
    assert_eq!(status, AmdsmiStatusT::AmdsmiStatusInsufficientSize);
    assert_eq!(READS.load(Ordering::SeqCst), 3);
}

#[test]
fn process_gpus_are_counted_again_when_the_process_uses_another_before_the_read() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    set_up(1, 1, 1);
    let gpus = amdsmi::amdsmi_get_gpu_compute_process_gpus(PID).unwrap();
    assert_eq!(gpus, vec![0, 1]);
    assert_eq!(READS.load(Ordering::SeqCst), 2);
}

#[test]
fn process_gpus_are_those_still_used_at_the_read() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    set_up(2, 0, 0);
    GONE_AFTER_COUNT.store(1, Ordering::SeqCst);
    let gpus = amdsmi::amdsmi_get_gpu_compute_process_gpus(PID).unwrap();
    assert_eq!(gpus, vec![0]);
}

#[test]
fn process_gpus_fail_after_three_reads_when_the_process_keeps_using_more() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    set_up(1, 1, u32::MAX);
    let status = amdsmi::amdsmi_get_gpu_compute_process_gpus(PID).unwrap_err();
    assert_eq!(status, AmdsmiStatusT::AmdsmiStatusInsufficientSize);
    assert_eq!(READS.load(Ordering::SeqCst), 3);
}
