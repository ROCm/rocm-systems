#!/usr/bin/env python3
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""rocJPEG command-line robustness tests, run through the jpegdecode sample.

    robustness_tests.py --jpegdecode_exe <jpegdecode> --files_directory <jpeg_samples> --results_directory <dir>

Stages (select with --stages, default: all):
  crop       crop / output-format matrix, odd offsets, edge and invalid rectangles
  malformed  truncated, corrupted and unsupported JPEG files (must be rejected cleanly: no crash, no hang)
  env        environment variables and command line edge cases

Exit status is 0 only if no case crashed (signal) or hung (timeout). Decoded pixels are not checked here.
"""

import argparse
import json
import os
import random
import shlex
import struct
import subprocess
import sys
import time
from pathlib import Path

ALL_STAGES = ["crop", "malformed", "env"]
FORMATS = ["native", "yuv_planar", "y", "rgb", "rgb_planar"]

results = []  # (stage, name, status, seconds, detail)


# --------------------------------------------------------------------------- helpers
def log(msg):
    print(msg, flush=True)


def run(cmd, env, timeout, cwd=None):
    """Run cmd; returns (returncode, seconds, output). returncode<0 means killed by signal,
    returncode == 'timeout' is reported as 124."""
    t0 = time.time()
    try:
        p = subprocess.run(
            cmd,
            env=env,
            cwd=cwd,
            timeout=timeout,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        return p.returncode, time.time() - t0, p.stdout
    except subprocess.TimeoutExpired as e:
        out = (
            e.stdout.decode(errors="replace")
            if isinstance(e.stdout, bytes)
            else (e.stdout or "")
        )
        return 124, time.time() - t0, out


def record(stage, name, ok, secs, detail=""):
    results.append((stage, name, "PASS" if ok else "FAIL", secs, detail))
    if not ok:
        log(f"  FAIL [{stage}] {name}: {detail}")


def check_robust(stage, name, cmd, env, timeout, expect_nonzero=None):
    """Input the library must handle without crashing or hanging. Any clean exit passes;
    expect_nonzero=True additionally requires a non-zero exit."""
    rc, secs, out = run(cmd, env, timeout)
    crashed = rc < 0 or rc >= 128 or rc == 124
    ok = not crashed and (expect_nonzero is None or (rc != 0) == expect_nonzero)
    why = "timeout" if rc == 124 else (f"signal {-rc}" if rc < 0 else f"rc={rc}")
    record(
        stage,
        name,
        ok,
        secs,
        "" if ok else f"{why} cmd={shlex.join(cmd)} tail={out[-300:]!r}",
    )
    return ok


def image_files(*dirs):
    files = []
    for d in dirs:
        if d and Path(d).is_dir():
            files += sorted(
                p
                for p in Path(d).rglob("*")
                if p.suffix.lower() in (".jpg", ".jpeg") and "bad_jpeg" not in p.parts
            )
    return files


# --------------------------------------------------------------------------- JPEG mutation
def jpeg_segments(data):
    """Return [(marker, offset, length_field)] up to and including SOS."""
    segs, i = [], 2
    while i < len(data) - 4:
        if data[i] != 0xFF:
            i += 1
            continue
        m = data[i + 1]
        if m in (0xD8, 0x01) or 0xD0 <= m <= 0xD7:
            i += 2
            continue
        if m == 0xD9:
            break
        ln = struct.unpack(">H", data[i + 2 : i + 4])[0]
        segs.append((m, i, ln))
        if m == 0xDA:
            break
        i += 2 + ln
    return segs


def make_malformed(src_path, out_dir, tag, fuzz_count, rng):
    """Write corrupted variants of one valid JPEG into out_dir. Returns the list of paths."""
    src = Path(src_path).read_bytes()
    segs = jpeg_segments(src)
    by = {}
    for s in segs:
        by.setdefault(s[0], s)
    sof = by.get(0xC0) or by.get(0xC1) or by.get(0xC2)
    out = []

    def w(name, data):
        p = Path(out_dir) / f"{tag}_{name}.jpg"
        p.write_bytes(bytes(data))
        out.append(p)

    # truncation
    for pct in (0, 1, 2, 5, 10, 25, 50, 75, 90, 99):
        w(f"trunc{pct:02d}", src[: max(1, len(src) * pct // 100)])
    w("trunc_minus1", src[:-1])
    w("trunc_minus2", src[:-2])
    w("empty", b"")
    w("soi_only", src[:2])
    w("not_jpeg", b"hello world" * 64)
    w("bad_soi", b"\x00\x00" + src[2:])
    w("no_eoi", src[:-2])
    w("trailing_garbage", src + b"\x00\xff\x13\x37" * 100)

    # unsupported / odd coding processes
    if sof:
        for name, m in (
            ("progressive", 0xC2),
            ("ext_huffman_c1", 0xC1),
            ("lossless", 0xC3),
            ("diff_seq", 0xC5),
            ("arith", 0xC9),
            ("arith_prog", 0xCA),
            ("diff_arith", 0xCD),
        ):
            b = bytearray(src)
            b[sof[1] + 1] = m
            w(name, b)
        o = sof[1] + 4  # precision byte
        for name, off, val in (
            ("prec12", o, 12),
            ("prec16", o, 16),
            ("prec0", o, 0),
            ("ncomp0", o + 5, 0),
            ("ncomp2", o + 5, 2),
            ("ncomp4", o + 5, 4),
            ("ncomp255", o + 5, 255),
        ):
            b = bytearray(src)
            b[off] = val
            w(name, b)
        for name, wd, ht in (
            ("w0", 0, None),
            ("h0", None, 0),
            ("w1h1", 1, 1),
            ("w65535", 65535, None),
            ("h65535", None, 65535),
            ("huge", 65535, 65535),
            ("dims_20000", 20000, 20000),
        ):
            b = bytearray(src)
            if ht is not None:
                b[o + 1 : o + 3] = struct.pack(">H", ht)
            if wd is not None:
                b[o + 3 : o + 5] = struct.pack(">H", wd)
            w(name, b)
        for name, hv in (
            ("samp_3x1", 0x31),
            ("samp_4x4", 0x44),
            ("samp_1x3", 0x13),
            ("samp_0x0", 0x00),
            ("samp_2x4", 0x24),
            ("samp_4x1", 0x41),
            ("samp_1x4", 0x14),
        ):
            b = bytearray(src)
            b[o + 7] = hv  # first component sampling factors
            w(name, b)
        for name, hv in (
            ("chroma_2x2", 0x22),
            ("chroma_2x1", 0x21),
            ("chroma_1x2", 0x12),
            ("chroma_4x1", 0x41),
        ):
            b = bytearray(src)
            if len(src) > o + 12:
                b[o + 10] = hv
                b[o + 13] = hv
            w(name, b)

    # segment length / content corruption
    for m, name in ((0xC0, "sof"), (0xDB, "dqt"), (0xC4, "dht"), (0xDA, "sos")):
        s = by.get(m) or (by.get(0xC2) if m == 0xC0 else None)
        if not s:
            continue
        for kind, ln in (
            ("len0", 0),
            ("len1", 1),
            ("len2", 2),
            ("len3", 3),
            ("len_short", max(2, s[2] - 1)),
            ("len_long", s[2] + 7),
            ("len_huge", 65535),
        ):
            b = bytearray(src)
            b[s[1] + 2 : s[1] + 4] = struct.pack(">H", ln)
            w(f"{name}_{kind}", b)
        b = bytearray(src)
        b[s[1] + 4] = 0xFF
        w(f"{name}_byte4_ff", b)
        b = bytearray(src)
        del b[s[1] : s[1] + 2 + s[2]]
        w(f"{name}_removed", b)
        b = bytearray(src)
        b[s[1] + 2 + s[2] : s[1] + 2 + s[2]] = src[s[1] : s[1] + 2 + s[2]]
        w(f"{name}_duplicated", b)
    if 0xDA in by:
        s = by[0xDA]
        for name, off, val in (
            ("sos_ncomp0", 4, 0),
            ("sos_ncomp7", 4, 7),
            ("sos_compid99", 5, 99),
            ("sos_tables_ff", 6, 0xFF),
            ("sos_ss_63", s[2] - 1 + 0, 63),
        ):
            b = bytearray(src)
            if s[1] + off < len(b):
                b[s[1] + off] = val
            w(name, b)
        b = bytearray(src)
        b[s[1] + 2 + s[2] - 3 : s[1] + 2 + s[2]] = b"\x40\x40\x40"
        w("sos_spectral_bad", b)
    if 0xDB in by:
        s = by[0xDB]
        for name, val in (("dqt_id15", 0x0F), ("dqt_prec16", 0x10), ("dqt_id4", 0x04)):
            b = bytearray(src)
            b[s[1] + 4] = val
            w(name, b)
    if 0xC4 in by:
        s = by[0xC4]
        for name, val in (
            ("dht_id_ff", 0xFF),
            ("dht_class2", 0x20),
            ("dht_id3", 0x03),
            ("dht_dc_id1", 0x01),
        ):
            b = bytearray(src)
            b[s[1] + 4] = val
            w(name, b)
        b = bytearray(src)
        b[s[1] + 5 : s[1] + 21] = b"\xff" * 16  # counts that overflow the table
        w("dht_counts_ff", b)

    # extra marker segments before the real data
    for name, seg in (
        ("dri_ok", b"\xff\xdd\x00\x04\x00\x10"),
        ("dri_len6", b"\xff\xdd\x00\x06\x00\x10\x00\x00"),
        ("dri_zero", b"\xff\xdd\x00\x04\x00\x00"),
        ("dri_short", b"\xff\xdd\x00\x03\x00"),
        ("app0_big", b"\xff\xe0\x00\x40" + b"A" * 0x3E),
        ("app14_adobe", b"\xff\xee\x00\x0e" + b"Adobe" + b"\x00" * 7),
        ("comment", b"\xff\xfe\x00\x08abcdef"),
        ("unknown_ff80", b"\xff\x80\x00\x04ab"),
        ("jpg_ext_f0", b"\xff\xf0\x00\x04ab"),
        ("fill_ff", b"\xff\xff\xff"),
        ("garbage", b"\x00\x11\x22"),
        ("rst_early", b"\xff\xd0"),
        ("tem", b"\xff\x01"),
        ("dnl", b"\xff\xdc\x00\x04\x00\x10"),
        ("exp", b"\xff\xdf\x00\x03\x00"),
        ("dac", b"\xff\xcc\x00\x04\x00\x00"),
    ):
        w(name, src[:2] + seg + src[2:])

    # random single/multi byte corruption in the header and the entropy-coded data
    hdr_end = segs[-1][1] + 2 + segs[-1][2] if segs else min(len(src), 700)
    for i in range(fuzz_count):
        b = bytearray(src)
        n = rng.choice((1, 1, 1, 2, 4))
        region = (2, hdr_end) if i % 3 else (hdr_end, len(src))
        for _ in range(n):
            if region[1] > region[0]:
                b[rng.randrange(*region)] = rng.choice(
                    (0x00, 0xFF, 0x01, 0x7F, 0x80, rng.randrange(256))
                )
        w(f"fuzz{i:04d}", b)
    return out


# --------------------------------------------------------------------------- stages
def stage_crop(a, env):
    log("== stage crop")
    exe = a.jpegdecode_exe
    imgs = image_files(a.images_directory, a.files_directory)
    if not imgs:
        results.append(("crop", "images", "SKIP", 0, "no images"))
        return
    imgs = imgs[: a.max_images]
    valid_crops = [
        "0,0,0,0",
        "0,0,64,64",
        "1,1,65,65",
        "1,0,64,64",
        "0,1,65,65",
        "3,5,100,100",
        "2,2,98,98",
        "7,9,201,111",
        "0,0,1,1",
        "1,1,2,2",
    ]
    for img in imgs:
        for fmt in FORMATS:
            for crop in valid_crops:
                # not every format/crop/size combination is valid for every chroma subsampling or GPU; those
                # must be rejected cleanly, so only robustness is checked here
                check_robust(
                    "crop",
                    f"{img.name} {fmt} crop={crop}",
                    [
                        exe,
                        "-i",
                        str(img),
                        "-fmt",
                        fmt,
                        "-crop",
                        crop,
                        "-d",
                        str(a.gpu_device_id),
                    ],
                    env,
                    a.timeout,
                )
    # crops that are invalid for every image: rejected, never a crash
    bad_crops = [
        "10,10,10,10",
        "10,10,5,5",
        "-1,0,10,10",
        "0,-1,10,10",
        "0,0,99999,99999",
        "32767,32767,32767,32767",
        "0,0,0,5",
        "5,0,0,0",
        "100,100,50,50",
        "0,0,1",
        "a,b,c,d",
        ",,,",
    ]
    img = imgs[0]
    for crop in bad_crops:
        for fmt in ("native", "rgb"):
            check_robust(
                "crop",
                f"invalid crop {crop} {fmt}",
                [
                    exe,
                    "-i",
                    str(img),
                    "-fmt",
                    fmt,
                    "-crop",
                    crop,
                    "-d",
                    str(a.gpu_device_id),
                ],
                env,
                a.timeout,
            )
    # many images in one handle (surface pool reuse and eviction), repeated iterations
    if len(imgs) > 2:
        d = Path(imgs[0]).parent
        for fmt in FORMATS:
            check_robust(
                "crop",
                f"directory {d.name} {fmt} -n 3",
                [exe, "-i", str(d), "-fmt", fmt, "-n", "3", "-d", str(a.gpu_device_id)],
                env,
                a.timeout,
            )


def stage_malformed(a, env):
    log("== stage malformed")
    exe = a.jpegdecode_exe
    srcs = (
        image_files(a.images_directory)[: a.malformed_sources]
        or image_files(a.files_directory)[: a.malformed_sources]
    )
    if not srcs:
        results.append(("malformed", "sources", "SKIP", 0, "no images"))
        return
    base = Path(a.results_directory) / "malformed"
    rng = random.Random(a.seed)
    total = 0
    for s in srcs:
        d = base / s.stem
        d.mkdir(parents=True, exist_ok=True)
        files = make_malformed(s, d, s.stem, a.fuzz_count, rng)
        total += len(files)
        for fmt in ("native", "rgb"):
            cmd = [exe, "-i", str(d), "-fmt", fmt, "-d", str(a.gpu_device_id)]
            rc, secs, out = run(cmd, env, a.timeout * 4)
            crashed = rc < 0 or rc >= 128 or rc == 124
            if not crashed:
                record(
                    "malformed",
                    f"{s.stem} directory {fmt} ({len(files)} files)",
                    True,
                    secs,
                )
                continue
            # find the file(s) that crashed or hung the process
            bad = []
            for f in files:
                rc1, secs1, out1 = run(
                    [exe, "-i", str(f), "-fmt", fmt, "-d", str(a.gpu_device_id)],
                    env,
                    a.timeout,
                )
                if rc1 < 0 or rc1 >= 128 or rc1 == 124:
                    bad.append((f.name, rc1))
            if not bad:
                record(
                    "malformed",
                    f"{s.stem} directory {fmt}",
                    False,
                    secs,
                    f"directory run died (rc={rc}) but no single file reproduces it",
                )
            for name, rc1 in bad:
                record("malformed", f"{name} {fmt}", False, 0, f"rc={rc1}")
    # files shipped with the samples that are known-bad / unsupported
    for f in sorted(Path(a.files_directory or ".").rglob("*")):
        if (
            f.is_file()
            and f.suffix.lower() in (".jpg", ".jpeg")
            and ("bad_jpeg" in f.parts or "yuv411" in f.parts)
        ):
            check_robust(
                "malformed",
                f"sample {f.parent.name}/{f.name}",
                [exe, "-i", str(f), "-d", str(a.gpu_device_id)],
                env,
                a.timeout,
            )
    # non-existent / unreadable inputs
    # an empty directory of our own: pointing the sample at /tmp makes its directory walk throw on
    # unreadable entries, which is a sample limitation rather than a rocJPEG behavior
    empty_dir = base / "empty_dir"
    empty_dir.mkdir(parents=True, exist_ok=True)
    for name, path in (
        ("missing file", "/nonexistent/x.jpg"),
        ("directory without jpeg", str(empty_dir)),
        ("empty path", ""),
    ):
        check_robust("malformed", name, [exe, "-i", path], env, a.timeout)
    log(f"  generated and ran {total} malformed files")


def stage_env(a, env):
    log("== stage env")
    exe = a.jpegdecode_exe
    imgs = image_files(a.images_directory, a.files_directory)
    img = str(imgs[0]) if imgs else a.images_directory
    base = [exe, "-i", img, "-d", str(a.gpu_device_id)]
    for lvl in ("0", "1", "2", "3", "4", "9", "-1", "abc", ""):
        for fmt in ("native", "rgb"):
            e = dict(env, ROCJPEG_LOG_LEVEL=lvl)
            check_robust(
                "env",
                f"ROCJPEG_LOG_LEVEL={lvl!r} {fmt}",
                base + ["-fmt", fmt],
                e,
                a.timeout,
            )
    for v in ("1", "0", "yes", ""):
        for fmt in ("rgb", "rgb_planar", "native"):
            e = dict(env, ROCJPEG_ENABLE_VCN_HW_CSC=v)
            check_robust(
                "env",
                f"ROCJPEG_ENABLE_VCN_HW_CSC={v!r} {fmt}",
                base + ["-fmt", fmt],
                e,
                a.timeout,
            )
        e = dict(env, ROCJPEG_ENABLE_VCN_HW_CSC=v, ROCJPEG_LOG_LEVEL="4")
        check_robust(
            "env",
            f"HW_CSC={v!r} + LOG_LEVEL=4 directory",
            [
                exe,
                "-i",
                a.images_directory or img,
                "-fmt",
                "rgb",
                "-d",
                str(a.gpu_device_id),
            ],
            e,
            a.timeout,
        )
    for var in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        for v in ("0", "0,1", "99", "-1", "", "abc"):
            check_robust("env", f"{var}={v!r}", base, dict(env, **{var: v}), a.timeout)
    for rp in ("/nonexistent", "", "/tmp"):
        check_robust(
            "env", f"ROCM_PATH={rp!r}", base, dict(env, ROCM_PATH=rp), a.timeout
        )
    e = dict(env)
    e.pop("ROCM_PATH", None)
    check_robust("env", "ROCM_PATH unset", base, e, a.timeout)
    e = dict(
        env, ROCJPEG_LOG_LEVEL="4", HIP_VISIBLE_DEVICES="0", ROCR_VISIBLE_DEVICES="0"
    )
    check_robust("env", "both visibility vars + LOG_LEVEL=4", base, e, a.timeout)
    # command line edge cases
    for name, extra in (
        ("device 99", ["-d", "99"]),
        ("device -1", ["-d", "-1"]),
        ("backend hybrid", ["-be", "1"]),
        ("backend 7", ["-be", "7"]),
        ("bad fmt", ["-fmt", "bogus"]),
        ("n 0", ["-n", "0"]),
        ("n 5", ["-n", "5"]),
        ("n -3", ["-n", "-3"]),
        ("help", ["-h"]),
        ("unknown option", ["-zzz"]),
        ("missing -i value", ["-i"]),
    ):
        cmd = (
            [exe, "-i", img] + extra
            if name != "help" and name != "missing -i value"
            else [exe] + extra
        )
        check_robust("env", f"cli: {name}", cmd, env, a.timeout)
    check_robust("env", "cli: no arguments", [exe], env, a.timeout)
    out = Path(a.results_directory) / "env_out"
    out.mkdir(parents=True, exist_ok=True)
    for fmt in FORMATS:
        check_robust(
            "env",
            f"cli: -o directory {fmt}",
            base + ["-fmt", fmt, "-o", str(out)],
            env,
            a.timeout,
        )
    check_robust(
        "env",
        "cli: -o bad path",
        base + ["-o", "/nonexistent/dir/x.bin"],
        env,
        a.timeout,
    )


STAGE_FUNCS = {"crop": stage_crop, "malformed": stage_malformed, "env": stage_env}


# --------------------------------------------------------------------------- main
def parse_args():
    p = argparse.ArgumentParser(
        description="rocJPEG command-line robustness tests.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "--jpegdecode_exe", required=True, help="path to the jpegdecode sample binary"
    )
    p.add_argument(
        "--files_directory", default="", help="extracted jpeg_samples directory"
    )
    p.add_argument(
        "--images_directory",
        default="",
        help="bundled images (default: $ROCM_PATH/share/rocjpeg/images)",
    )
    p.add_argument(
        "--results_directory", default=".", help="where logs and generated files go"
    )
    p.add_argument("--gpu_device_id", type=int, default=0)
    p.add_argument(
        "--stages", default="all", help=f"comma list of {','.join(ALL_STAGES)} or 'all'"
    )
    p.add_argument(
        "--timeout", type=int, default=120, help="seconds per jpegdecode run"
    )
    p.add_argument(
        "--fuzz_count",
        type=int,
        default=150,
        help="random corruptions per source image",
    )
    p.add_argument(
        "--malformed_sources",
        type=int,
        default=3,
        help="valid images used as malformed-file seeds",
    )
    p.add_argument(
        "--max_images", type=int, default=6, help="images used for the crop matrix"
    )
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--rocm_path", default=os.getenv("ROCM_PATH", "/opt/rocm"))
    return p.parse_args()


def main():
    a = parse_args()
    a.jpegdecode_exe = str(Path(a.jpegdecode_exe).resolve())
    if not a.images_directory:
        a.images_directory = str(Path(a.rocm_path) / "share" / "rocjpeg" / "images")
    Path(a.results_directory).mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["ROCM_PATH"] = a.rocm_path
    for lib in ("lib", "lib64"):
        if (Path(a.rocm_path) / lib).is_dir():
            env["LD_LIBRARY_PATH"] = (
                f"{Path(a.rocm_path) / lib}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(
                    ":"
                )
            )
            break
    stages = (
        ALL_STAGES if a.stages == "all" else [s.strip() for s in a.stages.split(",")]
    )
    for s in stages:
        if s not in STAGE_FUNCS:
            sys.exit(f"unknown stage {s!r}; choose from {ALL_STAGES}")
    t0 = time.time()
    for s in stages:
        STAGE_FUNCS[s](a, env)

    # summary
    passed = sum(r[2] == "PASS" for r in results)
    failed = [r for r in results if r[2] == "FAIL"]
    skipped = sum(r[2] == "SKIP" for r in results)
    log("\n================ rocJPEG robustness summary ================")
    for s in stages:
        rs = [r for r in results if r[0] == s]
        log(
            f"  {s:10s} pass {sum(r[2] == 'PASS' for r in rs):4d}  fail {sum(r[2] == 'FAIL' for r in rs):3d}  "
            f"skip {sum(r[2] == 'SKIP' for r in rs):2d}"
        )
    log(
        f"  total      pass {passed}  fail {len(failed)}  skip {skipped}  ({time.time() - t0:.0f}s)"
    )
    Path(a.results_directory, "robustness_results.json").write_text(
        json.dumps(
            [
                dict(
                    stage=r[0],
                    name=r[1],
                    status=r[2],
                    seconds=round(r[3], 2),
                    detail=r[4],
                )
                for r in results
            ],
            indent=1,
        )
    )
    if failed:
        log("  failures:")
        for r in failed[:30]:
            log(f"    [{r[0]}] {r[1]}: {r[4][:200]}")
        sys.exit(1)


if __name__ == "__main__":
    main()
