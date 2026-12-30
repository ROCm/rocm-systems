// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

use std::io::ErrorKind;
use std::time::Duration;

/// The supervisor reaps its direct child. An orphaned grandchild can stay
/// in /proc as a zombie until the container's PID 1 calls waitpid.
pub(crate) async fn wait_for_grandchild_exit(pid: u32) -> bool {
    let path = format!("/proc/{pid}/status");
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    loop {
        match std::fs::read_to_string(&path) {
            Ok(status) if status.lines().any(|line| line.starts_with("State:\tZ")) => return true,
            Ok(_) => {}
            Err(e) => {
                assert!(
                    e.kind() == ErrorKind::NotFound || e.raw_os_error() == Some(libc::ESRCH),
                    "reading {path} failed with {e}"
                );
                return true;
            }
        }
        if tokio::time::Instant::now() >= deadline {
            return false;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}
