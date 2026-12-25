# rocDecode Test & Validation Scripts

Developer-facing helpers for building the samples and running a full local validation
sweep before opening a pull request. These wrap the CTest suite and the Python
conformance runners in [`testScripts/`](testScripts/README.md).

All commands are shown relative to the rocDecode project root (the directory containing
`build/`, `samples/`, and `test/`).

## Prerequisites

* `ROCM_PATH` pointing at your ROCm install — the build derives its compiler, install
  prefix, and CTest data path from it (default `/opt/rocm`). If ROCm is elsewhere (e.g. a
  TheRock or custom build), set it. Because Claude Code skills run cmake in a
  **non-interactive** shell that does not source `~/.bashrc`, set it in `~/.profile`:

  ```shell
  export ROCM_PATH="$HOME/TheRock_XXXX"
  ```

  `ROCM_PATH` must also be **writable** — `make install` installs into it, so a system
  `/opt/rocm` would need sudo (which the skill does not use); prefer a user-writable
  install such as a TheRock build in `$HOME`. `test/validate.sh --check-rocm` verifies both
  (compiler present + prefix writable) and fails fast with guidance.
* rocDecode built and installed (`make install`) — the CTest cases and conformance
  runners test against the installed library and data.
* [FFmpeg](https://ffmpeg.org/about.html) dev libraries — required for the samples and
  for the extended CTest cases:

  ```shell
  sudo apt install libavcodec-dev libavformat-dev libavutil-dev
  ```

* Python 3 with `pandas` and `tabulate` (used by the conformance runners):

  ```shell
  python3 -m pip install pandas tabulate
  ```

## `build_samples.sh` — build all sample apps

Configures and cleanly rebuilds every sample app under `samples/`, and the
[`tools/streamProbe`](#toolsstreamprobe--report-how-each-stream-drives-the-decoder) tool (a
`clean` target build followed by a fresh build), each into its own `build/` subdirectory. Uses `cmake --build`, so it
works regardless of the configured CMake generator (Make, Ninja, etc.).

```shell
test/build_samples.sh [JOBS]
```

* `JOBS` — parallel build jobs (optional, default: `nproc`).

## `validate.sh` — full validation sweep

Runs the CTest suite followed by the per-codec conformance tests, then prints a combined
summary box and exits `0` if everything passed, `1` otherwise. Per-phase logs are written
to `$HOME/rocDecode_validation_results/<timestamp>/` (outside the repo, to keep `git
status` clean; override the base with `ROCDECODE_VALIDATION_RESULTS_DIR`).

```shell
test/validate.sh [--build-dir DIR] [--skip-ctest] [--skip-conformance] [--mem-type LIST]
```

| Option | Description |
| --- | --- |
| `--build-dir DIR` | Path to the CMake build directory (default: `build`). |
| `--skip-ctest` | Skip the CTest phase. |
| `--skip-conformance` | Skip all conformance phases. |
| `--mem-type LIST` | Run conformance once per output surface memory type in `LIST`, a comma-separated list of `0` (device internal), `1` (device copied) and `2` (host copied), e.g. `1` or `0,1`. Phases are then labelled per type, e.g. `Conformance VP9 (-m 1)`. Default: the sample's own default (`0`), labelled as before. CTest is not affected. |
| `-h`, `--help` | Show usage and exit. |

The copied modes exercise different code in the `RocVideoDecoder` utility than the default,
so a bug there can pass a default run: for example, VP9 resolution-change streams that pass
in `-m 0` and fail in `-m 1`. Run `--mem-type 0,1` to check both.

### Conformance stream location

Conformance streams are located via the `ROCDECODE_CONFORMANCE_DIR` environment variable
(default: `$HOME/rocDecodeConformance`). That directory must contain one subdirectory per
codec:

```
$ROCDECODE_CONFORMANCE_DIR/
├── AvcConformance/
├── Av1Conformance/
├── HevcConformance/
└── Vp9Conformance/
```

Point the variable at your local stream collection, e.g. add to your shell profile:

```shell
export ROCDECODE_CONFORMANCE_DIR="$HOME/Movies/rocDecodeConformance"
```

Codecs whose directory is missing are reported as `WARNING` and skipped, so the sweep
still runs (and CTest still passes) without the full data set.

## `perf_regression.py` — performance regression check

Measures decode FPS (running the `videoDecodePerf` sample on each stream) and compares it
against the GPU-specific baseline, flagging streams whose Avg FPS has dropped beyond the
tolerance. Prints a summary box, writes a per-stream comparison CSV to
`$HOME/rocDecode_perf_results/<timestamp>_m<N>/` (outside the repo; `<N>` is the output
memory type; override the base with `ROCDECODE_PERF_RESULTS_DIR`), and exits `0` if there
are no regressions, `1` otherwise.

A stream that `videoDecodePerf` fails to decode (non-zero exit or no FPS reported, in any of
its runs) is reported as `FAILED`, not skipped, and fails the run (exit 1) in every mode.

If no baseline is available — either the baseline file is missing or it has no column for
the detected GPU — the script runs in **measure-only mode**: all streams are measured, FPS
is saved to CSV (which can serve as a future baseline), and the summary reports
`— NO BASELINE` per codec with `— MEASURED` overall (exit 0, unless a stream failed). The
specific reason is printed as a WARNING.

```shell
test/perf_regression.py [--perf-dir DIR] [--baseline FILE] [--tolerance PCT] [--runs N] [--device ID] [--gpu NAME] [--quick] [--check-rocm] [--mem-type {0,1,2,3}] [--save-baseline] [--force]
```

| Option | Description |
| --- | --- |
| `--perf-dir DIR` | Streams + baseline dir (default: `$ROCDECODE_PERF_DIR`). |
| `--baseline FILE` | Baseline file, HTML or CSV (default: `<perf-dir>/rocDecode_perf_baseline.html` for `--mem-type 3`, `<perf-dir>/local_baselines/<GPU>_m<N>.csv` otherwise). With `--save-baseline`, the CSV to write. |
| `--mem-type N` | Output surface memory type passed to `videoDecodePerf` as `-m`: 0 device internal, 1 device copied, 2 host copied, 3 not mapped / decode only (default: 3). See [Memory types and local baselines](#memory-types-and-local-baselines). |
| `--save-baseline` | Measure every stream (averaging `--runs` runs each) and save the result as the local baseline for this GPU and memory type, instead of comparing. Not allowed with `--quick`. |
| `--force` | Overwrite an existing baseline file. Only valid together with `--save-baseline`. |
| `--tolerance PCT` | Regression threshold, % Avg FPS drop (default: `$ROCDECODE_PERF_TOLERANCE` or 5). |
| `--runs N` | Runs to average when confirming a flagged stream, or per stream with `--save-baseline` (default: 3). |
| `--device ID` | GPU device id (default: 0). |
| `--gpu NAME` | GPU name for baseline lookup (e.g. `Navi31`, `MI300X`). Overrides auto-detection. Also overridable via `ROCDECODE_PERF_GPU` env var; `--gpu` takes priority. |
| `--quick` | Fast check: one baseline stream per leaf subfolder, capped at ≤4K (8K skipped). |
| `--check-rocm` | Only verify the ROCm toolchain (`ROCM_PATH`) and exit. |

### GPU detection

The local GPU is detected and mapped to the matching baseline column. Detection tries,
in order:

1. `--gpu` flag or `ROCDECODE_PERF_GPU` env var (explicit override, skips auto-detection),
2. `amd-smi` market name (disambiguates parts sharing the same gfx target; Linux only),
3. `rocm-smi` product name / GFX version (Linux only),
4. `hipInfo` Name / gcnArchName (works on both Linux and Windows),
5. KFD `gfx_target_version` (Linux only; unambiguous targets only).

Detection prefers market names because multiple GPUs can share a gfx target (MI300X/MI300A
share `gfx942`, MI350/MI355 share `gfx950`, 780M/760M/740M share `gfx1103`). On Windows,
`amd-smi` and `rocm-smi` are skipped; the `hipInfo` fallback (step 4) handles detection.

The detected label is matched against the baseline HTML columns (`MI250X`, `MI300X`,
`MI300A`, `MI350`, `MI355`, `Navi31`, `Navi48`). If the detected GPU has no matching
column (e.g. `780M`), the script runs in measure-only mode rather than erroring — see
above. Use `--gpu <name>` to override when auto-detection produces the wrong label.

### Perf stream + baseline location

Streams and the baseline file are located via the `ROCDECODE_PERF_DIR` environment variable
(default: `$HOME/rocDecodePerformance`), containing one subdirectory per codec plus the
baseline HTML:

```
$ROCDECODE_PERF_DIR/
├── AvcPerformance/
├── Av1Performance/
├── HevcPerformance/
├── Vp9Performance/
└── rocDecode_perf_baseline.html   # download from SharePoint
```

Point the variable at your local collection, e.g. add to your shell profile:

```shell
export ROCDECODE_PERF_DIR="$HOME/Movies/rocDecodePerformance"
```

The baseline is not distributed with the repo (it lives on an internal SharePoint site);
download `rocDecode_perf_baseline.html` into `$ROCDECODE_PERF_DIR` for regression
comparison. Without the baseline file, the script runs in measure-only mode (see above).

### Memory types and local baselines

The SharePoint baseline holds decode-only numbers, measured with `videoDecodePerf -m 3`,
which never maps a decoded frame. To measure the paths that apps actually use, pass
`--mem-type`: `0` maps each frame in place (`rocDecGetVideoFrame`, no copy), `1` also copies
it to device memory, `2` copies it to host memory. These modes are slower than decode-only,
so they are compared against a **local baseline** recorded on the same machine:

```
$ROCDECODE_PERF_DIR/local_baselines/<GPU>_m<N>.csv    # e.g. Navi31_m1.csv
```

Record a baseline once for each GPU and memory type, using a known-good build:

```shell
test/perf_regression.py --mem-type 1 --save-baseline
```

`--save-baseline` measures every stream (averaging `--runs` runs each). It cannot be
combined with `--quick`: later runs compare only the streams that are in the baseline. It
refuses to overwrite an existing file unless `--force` is given. Besides `File` and `FPS`,
the CSV records the codec, memory type, GPU, time and `ROCM_PATH`, so you can tell later
where a baseline came from. A baseline whose recorded memory type or GPU differs from the run
is rejected (a CSV with only `File` and `FPS` is accepted), so a copied-mode baseline cannot
be compared against a decode-only run by mistake. Local baselines describe one machine and software stack; they
are not a substitute for the shared SharePoint baseline.

Baseline selection:

- `--mem-type 3` (the default) uses the SharePoint HTML. If it has no column for this GPU,
  a local `<GPU>_m3.csv` is used when present.
- `--mem-type 0`, `1` or `2` uses `<GPU>_m<N>.csv`.
- `--baseline FILE` overrides both. Comparing `--mem-type 0`-`2` against the HTML prints a
  warning, because those numbers are decode-only.
- With no usable baseline, the run is measure-only (see above) and prints the
  `--save-baseline` command to record one.

## `stability_check.py` — error-stream stability check

Decodes a set of error and corrupted streams with the `videoDecode` sample and checks that
rocDecode handles them gracefully. Each stream is decoded in its own process, once through
the FFmpeg demuxer and once through the built-in bitstream reader (`-no_ffmpeg_demux`). A
decode passes only if the session ends normally: the sample prints its end-of-decode report
(`Total pictures decoded`) and exits without a signal, and amdgpu reports no fault for it.
Ending normally does not mean every frame was decoded: the decoder may skip a bad frame.
MD5s are not compared, since corrupted input has no reference output.

```shell
test/stability_check.py                      # every codec, both demuxers
test/stability_check.py --codec avc --quick  # first 3 streams of each AVC subfolder
test/stability_check.py --demuxer builtin --mem-type 1 --timeout 60
test/stability_check.py --exclude '*Main_10bits_055*'  # skip a stream known to hang VCN
```

| Status | Meaning | Fails the gate |
|---|---|---|
| `PASS` | the session ended normally: reached the end-of-decode report, no signal (an error exit after the report still counts) | no |
| `CRASH` | died from a signal, including after the report (e.g. in teardown) | yes |
| `ABORTED` | exited before the report, e.g. through a decoder exception | yes |
| `HANG` | still running after `--timeout` seconds (default 180); killed | yes |
| `GPU` | amdgpu logged a page fault, ring timeout or GPU reset for the decode; the `session` column and the detail keep how the session itself ended (e.g. `decode ended normally (exit 0)` for a page fault that did not stop it) | yes |
| `SKIPPED` | exit 77: the codec is not supported on this GPU | no |
| `UNRECOGNIZED` | the demuxer could not recognize the stream's format or codec, typically because of corrupted headers: the built-in reader's probe refused it, or FFmpeg's `avformat_open_input` (format probe) or `avformat_find_stream_info` failed. A real file-access failure would also show as `avformat_open_input failed` | no |
| `N/A` | container file (e.g. `.webm`) under the built-in reader | no |
| `EXCLUDED` | matched `--exclude GLOB` or the exclude file (file name or path relative to the stability dir) | no |

GPU faults are read from `journalctl -k` (Linux only; `dmesg` usually needs root) after
every decode. Each fault is matched to its decode by the pid amdgpu names, so a fault
logged after its decode exited still marks that decode `GPU` (reported as a late fault),
and a line that names no process goes to the decode that just ran. A GPU reset or ring
timeout, whichever process it names, or a decode that cannot be killed, stops the sweep,
since later results are unreliable; `--keep-going` overrides this. After the last decode
the script waits 12 s, longer than amdgpu's default job timeout, and checks the log once
more. Error streams can wedge VCN badly enough to need a reboot, so run the full sweep
where you can reach the machine.

The output lists the streams that failed the stability check, then a per-demuxer "Decode
status report" (modeled on `testScripts/run_rocDecodeSamples.py --check_decode_status 1`)
that counts every stream in the set:

- the decode session ended normally
- the session ended normally but raised a GPU fault (e.g. a VCN page fault the decoder
  survived)
- the session did not end normally (crash, abort, hang, or a GPU fault that stopped it)
- the demuxer could not recognize the stream, which shows how the demuxer itself copes
  with the stream errors
- not decoded (excluded, N/A, skipped, not run)

A summary box with one row per codec and demuxer follows. The exit status is 0 only if no
decode failed. `results.csv` has one row per decode: `status` is the result above, and
`session` is how the decode process itself ended, which differs from `status` only for `GPU`.

`test/test_stability_check.py` unit-tests the script without a GPU or ROCm install (a shell
script stands in for `videodecode`, and the kernel log is scripted):
`python3 test/test_stability_check.py`.

### Stability stream location

Streams are located via `ROCDECODE_STABILITY_DIR` (default `$HOME/rocDecodeStability`),
which holds `AvcStability`, `HevcStability`, `Av1Stability` and `Vp9Stability`. Every file
below them (recursively) is a stream, except side files such as `.md5` or `.txt`. Results
go to `$ROCDECODE_STABILITY_RESULTS_DIR/<timestamp>/` (default
`$HOME/rocDecode_stability_results`): one log per decode and `results.csv`. Each CSV row
and each log is flushed to disk as its decode finishes (and a log's command line before the
decode starts), so the results up to a VCN hang survive the reboot it may force.

### Excluding streams that hang VCN

Some error streams hang VCN badly enough to need a reboot. List the ones known to do so on a
machine's driver/firmware in `$ROCDECODE_STABILITY_DIR/stability_exclude.txt`, so a plain
run skips them and stays safe while the hangs are being fixed:

- The file is read automatically when it exists; `--exclude-file FILE` reads another one (a
  missing `FILE` is an error). Without it, every stream runs and the script prints a warning
  saying so.
- One glob per line, matched against the file name or the path relative to the stability
  dir, with an optional `# reason` (e.g. the ticket number) that the report shows next to
  each excluded stream. Lines that are blank or only a comment are ignored, and a glob that
  matches no stream gets a warning.
- `--exclude GLOB` (repeatable) adds patterns for one run.
- Excluded streams are reported as `EXCLUDED` and do not fail the gate.

```text
# VCN hangs on amdgpu-dkms 6.19.0 / VCN 4.0.0 firmware DEC 9 rev 34
*Main_10bits_055*   # ring timeout, GPU reset failed
```

The list belongs to the machine, not the repo. After a driver or firmware update, run once
with `--no-exclude-file` to see which listed streams are fixed, and prune the file. When a
sweep stops on a new VCN hang, add that stream with the kernel line as its reason.

## `tools/streamProbe` — report how each stream drives the decoder

`stream_probe` runs only the rocDecode parser over video streams (no decoding, no GPU) and
prints one line per stream: the sequence callbacks, how many of them change the format and
which parameter changed (coded size, display area, bit depth, decode surfaces, chroma
format), how many make the decoder replace its surfaces, the first sequence's format and
decode surfaces, the pictures decoded and displayed, and for AV1 whether pictures are
decoded into a separate film-grain surface. Use it to pick conformance streams for targeted
tests, such as resolution-change or film-grain streams.
See [`tools/streamProbe/README.md`](tools/streamProbe/README.md).

## Claude Code Skills

For developers using [Claude Code](https://claude.com/claude-code), the skills under
`.claude/skills/` wrap common rocDecode workflows so they can be invoked by name (e.g.
`/validate`). Each skill is defined by a `SKILL.md` file and typically drives the shell
scripts documented above.

The list of available skills will grow over time (for example, a future performance-test
skill). Add each new skill as its own subsection below.

### Common setup

These notes apply to every skill in this project:

* **Run from the project root** — start the Claude Code session in the rocDecode project
  root so the skill and its relative script paths resolve correctly.
* **Restart to pick up changes** — skills are discovered at session startup, so a freshly
  added or edited skill is only available after restarting the session.
* **Environment variables** — any variable a skill relies on (such as
  `ROCDECODE_CONFORMANCE_DIR`) must be visible to non-interactive shells. Set it in
  `~/.profile` or export it before launching Claude Code; otherwise the skill falls back to
  its default.

### `/validate` — full build and test sweep

Defined in `.claude/skills/validate/SKILL.md`. Runs the entire pipeline end to end:

1. `cmake -B build -DENABLE_EXTENDED_TESTS=ON` — configure the build (creates `build/` on a
   fresh checkout; enables the FFmpeg-based extended CTest cases).
2. `make clean -C build`, `make -j -C build`, `make install -C build` — rebuild and install.
3. `test/build_samples.sh` — build all sample apps.
4. `test/validate.sh` — run CTest + conformance and report the summary.

Invoke it by typing `/validate` in a Claude Code session started from the project root.
Optional arguments `m0`, `m1`, `m2` run conformance in those output surface memory types,
e.g. `/validate m0 m1` runs `test/validate.sh --mem-type 0,1`.

### `/perf-check` — performance regression check

Defined in `.claude/skills/perf-check/SKILL.md`. Measures decode FPS and compares it to the
GPU-specific baseline. Works on both Linux and Windows (Git Bash + MSVC).

**Linux:**

1. `test/perf_regression.py --check-rocm` — verify the ROCm toolchain (`ROCM_PATH`).
2. `cmake -S samples/videoDecodePerf -B samples/videoDecodePerf/build` then
   `cmake --build samples/videoDecodePerf/build` — build the performance sample.
3. `test/perf_regression.py` — detect the GPU, run the perf test, compare to baseline, and
   report the summary.

**Windows:**

1. `python test/perf_regression.py --check-rocm` — verify `ROCM_PATH` exists.
2. `cmake -S samples/videoDecodePerf -B samples/videoDecodePerf/build` then
   `cmake --build samples/videoDecodePerf/build --config Release --parallel` — build the
   performance sample (MSVC multi-config needs `--config Release`).
3. `python test/perf_regression.py` — same regression check; GPU is detected via `hipInfo`.

Invoke it by typing `/perf-check` in a Claude Code session started from the project root.
Optional arguments:

- `/perf-check quick` — fast one-stream-per-subfolder variant (`--quick`, ≤4K only).
- `/perf-check --gpu Navi31` — specify the GPU name for baseline lookup explicitly.
- `/perf-check m1` (or `m0`, `m2`, `m3`) — measure with that output memory type
  (`--mem-type N`); see [Memory types and local baselines](#memory-types-and-local-baselines).
- `/perf-check m1 save-baseline` — record the local baseline for that memory type
  (`--save-baseline`; add `force` to overwrite an existing one).
- Arguments combine, e.g. `/perf-check quick m1 --gpu Navi31`.

Requires `ROCDECODE_PERF_DIR` (streams + baseline) as described under
[`perf_regression.py`](#perf_regressionpy--performance-regression-check) above. On Windows,
`pandas` and `lxml` must be installed (`pip install pandas lxml`).

<!-- Add future skills here as new "### /<skill-name> — <summary>" subsections. -->

### `/stability` — error-stream stability check

Defined in `.claude/skills/stability/SKILL.md`. Runs
[`stability_check.py`](#stability_checkpy--error-stream-stability-check):

1. `test/stability_check.py --check-rocm` — verify the ROCm toolchain (`ROCM_PATH`).
2. `cmake -S samples/videoDecode -B samples/videoDecode/build` then
   `cmake --build samples/videoDecode/build` — build the videoDecode sample.
3. `test/stability_check.py` — decode every stream through both demuxers and report the
   summary. The skill asks before starting, because a VCN hang may need a reboot.

Optional arguments: `avc`/`hevc`/`av1`/`vp9` (codecs), `ffmpeg`/`builtin` (one demux path),
`m0`-`m3` (memory type), `quick`, `timeout <seconds>`, `keep-going`, `exclude <glob>` and
`no-exclude-file`, e.g.
`/stability avc quick`. Requires `ROCDECODE_STABILITY_DIR` as described
[above](#stability-stream-location); streams known to hang VCN on the machine are skipped
through its [exclude file](#excluding-streams-that-hang-vcn).
