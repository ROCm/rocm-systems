// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// amdsmi_get_cper_json is reachable from the crate root and follows the C two-call contract. The
// C function is replaced here, so no library state or GPU is involved.

use amdsmi::{amdsmi_get_cper_json, AmdsmiStatusT};
use std::os::raw::c_char;
use std::sync::Mutex;

const REPORT: &[u8] = b"{\"schema_version\": \"3.6.0\"}\0";

// Each successful call, in order: (record bytes, buffer was NULL).
static CALLS: Mutex<Vec<(Vec<u8>, bool)>> = Mutex::new(Vec::new());

// Exported under the C name, so the crate's wrapper calls it instead of the library's.
#[export_name = "amdsmi_get_cper_json"]
unsafe extern "C" fn fake_amdsmi_get_cper_json(
    cper_buffer: *mut c_char,
    buf_size: u32,
    json_buffer: *mut c_char,
    json_buffer_size: *mut u32,
) -> AmdsmiStatusT {
    let record = std::slice::from_raw_parts(cper_buffer.cast::<u8>(), buf_size as usize).to_vec();
    if record == b"bad" {
        return AmdsmiStatusT::AmdsmiStatusUnexpectedData;
    }
    CALLS.lock().unwrap().push((record, json_buffer.is_null()));
    if json_buffer.is_null() || (*json_buffer_size as usize) < REPORT.len() {
        *json_buffer_size = REPORT.len() as u32;
        return if json_buffer.is_null() {
            AmdsmiStatusT::AmdsmiStatusSuccess
        } else {
            AmdsmiStatusT::AmdsmiStatusInsufficientSize
        };
    }
    std::ptr::copy_nonoverlapping(REPORT.as_ptr(), json_buffer.cast::<u8>(), REPORT.len());
    *json_buffer_size = REPORT.len() as u32;
    AmdsmiStatusT::AmdsmiStatusSuccess
}

#[test]
fn cper_json_sizes_then_fills_and_returns_the_report() {
    CALLS.lock().unwrap().clear();
    let report = amdsmi_get_cper_json(b"CPER-record").expect("the fake reports success");
    assert_eq!(report, "{\"schema_version\": \"3.6.0\"}");
    let calls = CALLS.lock().unwrap().clone();
    assert_eq!(
        calls,
        vec![
            (b"CPER-record".to_vec(), true),
            (b"CPER-record".to_vec(), false)
        ]
    );
}

#[test]
fn cper_json_returns_the_library_status() {
    assert_eq!(
        amdsmi_get_cper_json(b"bad"),
        Err(AmdsmiStatusT::AmdsmiStatusUnexpectedData)
    );
}
