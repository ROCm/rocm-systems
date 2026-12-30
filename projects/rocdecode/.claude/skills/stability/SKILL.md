---
name: stability
description: Decode rocDecode's error/corrupted stream set and check every decode ends gracefully (no crash, abort, hang or VCN fault)
allowed-tools:
  - Bash(cmake *)
  - Bash(test/stability_check.py *)
  - Bash(python3 test/stability_check.py *)
  - Bash(grep ^ROCM_PATH samples/videoDecode/build/CMakeCache.txt)
---

Run the rocDecode stability check: decode every stream in the error-stream set with the
`videoDecode` sample, through both the FFmpeg demuxer and the built-in bitstream reader,
and check that each decode session ends normally with its end-of-decode report. Execute the
steps in order, stopping only if a step fails. Run from the rocDecode project root (the
directory containing `samples/` and `test/`).

IMPORTANT: Run each command as a SEPARATE Bash tool call. Do not chain commands with && or |.

The skill accepts optional arguments:
- `avc` / `hevc` / `av1` / `vp9` — only these codecs (repeatable, e.g. `/stability avc hevc`)
- `ffmpeg` / `builtin` — only this demux path (default: both)
- `m0` / `m1` / `m2` / `m3` — output surface memory type for `videodecode` (`-m`)
- `quick` — the first 3 streams of each leaf subfolder
- `timeout <seconds>` — hang threshold per decode (default 180)
- `keep-going` — do not stop the sweep after a GPU reset or ring timeout
- `exclude <glob>` — skip streams whose file name (or path relative to
  `ROCDECODE_STABILITY_DIR`) matches the glob, e.g. a stream known to hang VCN; repeatable
- `no-exclude-file` — ignore the exclude file (see below), e.g. to check whether a driver
  or firmware update fixed the streams listed in it

Parse the arguments and pass them to `stability_check.py` in Step 3: each codec →
`--codec <codec>`, `ffmpeg`/`builtin` → `--demuxer <name>`, `m<N>` → `--mem-type <N>`,
`quick` → `--quick`, `timeout <s>` → `--timeout <s>`, `keep-going` → `--keep-going`,
`exclude <glob>` → `--exclude '<glob>'` (quote it so the shell does not expand it),
`no-exclude-file` → `--no-exclude-file`.

Streams are located via `ROCDECODE_STABILITY_DIR` (default `$HOME/rocDecodeStability`),
which holds the per-codec subdirectories `AvcStability`, `HevcStability`, `Av1Stability`
and `Vp9Stability`; every file below them (recursively) is a stream. Results go to
`$ROCDECODE_STABILITY_RESULTS_DIR/<timestamp>/` (default `$HOME/rocDecode_stability_results`):
one log per decode plus `results.csv`.

Streams known to hang VCN on this machine's driver/firmware are listed in
`$ROCDECODE_STABILITY_DIR/stability_exclude.txt`, read automatically when it exists: one
glob per line, with an optional `# reason` (e.g. the ticket number) that the report shows
next to each excluded stream. A plain `/stability` therefore skips them. When a sweep stops
on a new VCN hang, suggest adding that stream to the file with its kernel line as the reason.

Each decode is classified as:
- PASS — the decode session ended normally: reached "Total pictures decoded" and exited
  without a signal (a clean error exit after the report, such as "No frames were
  decoded!", still counts). It does not mean every frame was decoded; a bad frame may be
  skipped.
- CRASH — died from a signal, even after the report (e.g. in teardown)
- ABORTED — exited before the report, e.g. through a decoder exception
- HANG — still running after the timeout; killed
- GPU — amdgpu logged a page fault, ring timeout or GPU reset for the decode (read from
  `journalctl -k` and matched by pid, so a fault logged after the decode exited still
  counts and is printed as a LATE GPU FAULT). The detail says how the session itself
  ended, e.g. "decode ended normally (exit 0)" for a page fault the decoder survived. Any
  reset/ring timeout, or a decode that cannot be killed, stops the sweep because later
  results are unreliable.
- not failures: SKIPPED (exit 77, codec unsupported on this GPU), UNRECOGNIZED (the
  FFmpeg demuxer or the built-in reader could not recognize the stream's format or codec,
  typically because of corrupted headers), N/A (container files such as
  `.webm` under the built-in reader), EXCLUDED (matched `exclude` or the exclude file)

The gate is strict: any CRASH, ABORTED, HANG or GPU fails it.

---

## Linux

### Step 1 — Verify the ROCm toolchain

Run: `test/stability_check.py --check-rocm`

If it fails, set `ROCM_PATH` (in `~/.profile`, since skills run in a non-interactive shell)
and re-run.

### Step 2 — Build the videoDecode sample

Stale-build-dir pitfall: the sample caches `ROCM_PATH` on first configure. If
`grep ^ROCM_PATH samples/videoDecode/build/CMakeCache.txt` does not match `ROCM_PATH`,
delete `samples/videoDecode/build` first, or the check exercises the old library.

Run these two commands separately:

1. `cmake -S samples/videoDecode -B samples/videoDecode/build`
2. `cmake --build samples/videoDecode/build`

This requires rocDecode to be installed already (`make install`); run the `/validate` skill
first if you have not built and installed the library this session.

### Step 3 — Run the stability sweep

Error streams can hang VCN badly enough to need a reboot. Unless the user has already
confirmed in this conversation, tell them so and ask before starting the sweep. Say in that
question whether `$ROCDECODE_STABILITY_DIR/stability_exclude.txt` exists: without it (or with
`no-exclude-file`) every stream runs, including any known to hang VCN on this machine, and
the script prints a warning saying so.

Run: `test/stability_check.py` with the options parsed from the skill arguments, as a
background command (the full set takes a while).

Report to the user:
- the summary box (one row per codec and demuxer, plus Overall)
- the "Decode status report" lines for each demuxer
- every stream listed under "Streams that failed the stability check", with its status,
  codec, demuxer and detail; for GPU, say whether the session still ended normally
- the UNRECOGNIZED and EXCLUDED streams, if any, as a separate note
- if the sweep stopped on a GPU fault, say so prominently and quote the kernel line

---

## Windows

`stability_check.py` also runs under Git Bash with `python` (the exe is
`samples/videoDecode/build/Release/videodecode.exe`; build with
`cmake --build samples/videoDecode/build --config Release`). There is no kernel log check
on Windows, so a VCN fault is only caught if it crashes or hangs the decode.
