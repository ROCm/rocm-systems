// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Shared by the rewrite and runtime unit tests. Build in a private directory
// so concurrent Cargo tests never share intermediate files.
use super::{llvm_tool, MCPU};
use std::path::Path;
use std::process::Command;

pub fn fixture(name: &str) -> Vec<u8> {
    let sources = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
    let dir = tempfile::tempdir().unwrap();
    let obj = dir.path().join("kernel.o");
    let hsaco = dir.path().join("kernel.hsaco");
    let run = |cmd: &mut Command| {
        let out = cmd.output().unwrap();
        assert!(
            out.status.success(),
            "{name}: {cmd:?}\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    };
    run(Command::new(llvm_tool("llvm-mc").unwrap())
        .args([
            "-triple=amdgcn-amd-amdhsa",
            &format!("-mcpu={MCPU}"),
            "-filetype=obj",
        ])
        .arg("-I")
        .arg(&sources)
        .arg(sources.join(format!("{name}.s")))
        .arg("-o")
        .arg(&obj));
    run(Command::new(llvm_tool("ld.lld").unwrap())
        .arg("-shared")
        .arg(&obj)
        .arg("-o")
        .arg(&hsaco));
    std::fs::read(hsaco).unwrap()
}
