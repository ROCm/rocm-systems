# VCN engine busy sampler

`sample-vcn-engine-busy.py` samples the busy percentage of each VCN and JPEG engine from `amd-smi` while a decode workload runs. It streams the samples to a CSV file and prints a summary: how many engines were engaged, how busy they were, and which VCNs the JPEG work reached.

---

## Requirements

- Python 3.6+
- A ROCm installation that includes `amd-smi` (`<path_to_rocm_installation>/bin/amd-smi`)

---

## Quick start

```bash
# sample while a workload runs, stop when it exits
python3 sample-vcn-engine-busy.py --rocm-path <path_to_rocm_installation> --gpu 0 \
    --out perf/busy.csv -- <path_to_jpegdecodeperf> -i <path_to_jpeg_images> -t 4

# sample for a fixed duration (run the workload yourself in another shell)
python3 sample-vcn-engine-busy.py --rocm-path <path_to_rocm_installation> --gpu 0 \
    --duration 30 --out perf/busy-30s.csv

# check that the script can read your amd-smi build before a long run
python3 sample-vcn-engine-busy.py --rocm-path <path_to_rocm_installation> --gpu 0 --probe
```

---

## Arguments

| Argument | Default | Description |
|---|---|---|
| `--rocm-path PATH` | *(required)* | ROCm installation; `amd-smi` is run from `PATH/bin/amd-smi`. |
| `--gpu GPU` | `0` | The GPU to sample, as `amd-smi -g` takes it. One GPU only; `all` is rejected. |
| `--interval SECONDS` | `0.2` | Time between samples. The `amd-smi` start-up cost usually makes anything under about 0.1 s unachievable. |
| `--duration SECONDS` | *(none)* | Stop sampling after this many seconds. Needed when no workload is given; with a workload, sampling stops at whichever comes first. |
| `--out PATH` | *(stdout)* | CSV file. Missing directories are created. The summary is written next to it as `PATH.summary.txt`. Without `--out`, the CSV goes to stdout and the workload's own output goes to stderr. |
| `--json` | off | Read the `amd-smi --json` output instead of its text output. |
| `--warmup FRACTION` | `0.15` | Fraction of the run discarded at each end before averaging, at least 0 and less than 0.5. If no sample falls inside the remaining window, all samples are used and the summary says so. |
| `--engaged-threshold PERCENT` | `1.0` | An engine counts as engaged if its mean over the steady window exceeds this. |
| `--cores-per-vcn N` | *(auto)* | JPEG cores per VCN, used to split each JPEG row into per-VCN slices. By default it is worked out for each XCP from its JPEG and VCN engine counts (8 on MI300/MI325/MI308, 10 on MI350/MI400), when both rows have readings from slot 0 with no gaps; `0` turns the breakdown off. |
| `--pidfile PATH` | *(none)* | Write this process's PID here, so a launcher can stop sampling with `SIGTERM`. |
| `--sudo` | off | Run `amd-smi` under `sudo -n`. |
| `--probe` | off | Take one sample, print what was parsed, and exit. |
| `-- COMMAND ...` | *(none)* | The workload to run while sampling. |

---

## What is sampled

The script runs `amd-smi metric --usage` and reads only two of its fields, `VCN_BUSY` and `JPEG_BUSY`:

- **MI series** (MI300X, MI350, ...): one `XCP_0` row per field, with one slot per engine, for example 4 VCN engines and 32 JPEG cores on MI300X. Some `amd-smi` builds print one row per XCP partition on a partitioned GPU.
- **Navi**: `VCN_BUSY` is a single device-wide value, reported as engine 0. It includes JPEG decoding, so video and JPEG work cannot be told apart. Navi has no `JPEG_BUSY`, so no JPEG information is reported.

A field that `amd-smi` does not print, or prints only as `N/A`, is left out.

---

## Output

- **CSV** (`--out`, or stdout): one row per engine per sample, `t_rel,xcp,block,engine,busy`. The `xcp` column appears only when `amd-smi` reports XCP partitions; on Navi the header is `t_rel,block,engine,busy`.
- **Summary** (stderr, and `<out>.summary.txt`): the sample count, achieved rate, steady window and engaged threshold, then for each block (and XCP): engines engaged, mean busy of the engaged engines, peak, and each engine's mean. A JPEG row that spans several VCNs also gets a per-VCN breakdown.
- **Raw `amd-smi` output** (`<out>.amdsmi-dump.txt`): written when a sample yields nothing usable, for diagnosis.
- **Exit status**: 0 on success, 1 if no sample had a value, 2 for a usage or setup error or a `--probe` that finds nothing to sample. If the workload fails, the script exits with the workload's own exit code (128 + N if signal N killed it), after writing the CSV and summary.
