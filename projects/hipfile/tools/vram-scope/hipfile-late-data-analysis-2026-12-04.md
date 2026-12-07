# hipFile late data analysis, 2026-12-03 and 2026-12-04: does hipFileRead return before its data is in VRAM?

Run on 2026-12-03 and 2026-12-04 against `snoc-think`. The tool and scripts
are in this directory (see "Where things are").

## Summary

- **Yes, the read can return before the data is in VRAM, and it is measurable
  from inside the GPU.** On the MTR drive about 0.2–0.5% of 4 KiB reads are
  followed by a GPU kernel that still sees the old data; on the WD drive
  7–15%. The data always arrives in the end (median 2.9 µs late, worst seen
  5.6 µs). No torn lines and no wrong final data in several million reads.
- **The delay is in the write path into VRAM, not in the drive.** In the late
  reads the drive's command-to-interrupt time is normal; only the moment the
  data becomes readable on the GPU moves.
- **Most likely cause: the path from the PCIe BAR into VRAM goes idle after
  about 10 µs without traffic and takes about 4.3 µs to start again.** Reads
  spaced 15 µs or more apart always get their data 4.3 µs later than
  back-to-back reads. Reads that hit the path while it is going idle (5–10 µs
  gaps) are the late ones. ASPM is not the cause (same result with it
  disabled). I have not identified which block idles.
- **A host thread that keeps reading VRAM through the BAR removes almost all
  of it:** MTR 492 stale of 100,000 becomes 0; WD 10,732 late of 100,000
  becomes 3–5. John's `bar-read` after each read gives 0 on both drives.
- **John's repros reproduce here.** Repro 12 fails on both drives; a 10 µs
  wait or a BAR read after the read fixes it.
- **With NVMe polling and reads 20 µs apart, the read returns before its data
  99.7% of the time** (49,836 of 50,000). Polling takes the interrupt path out,
  so the caller is told 3.3 µs before the data is readable. Back to back, the
  last data is readable 1.0–1.3 µs before the CPU has the completion, at every
  read size from 4 to 64 KiB (Finding 15).
- **Only the head of a read is held, and the completion's arrival at the CPU
  never changes.** After any idle from 20 µs to 1 s, the first data is
  readable about 4.5 µs later than back to back; data that shows up after
  that is on time, and the completion does not move. 16 KiB and larger reads
  look fine only because there is a pause of 3 µs or more between their first
  page and the rest, so the last page comes after the hold is over. Their
  first page is just as late (Finding 15).
- **With the drive writing to DRAM instead of VRAM there is no hold**, and
  the GPU's own reads of DRAM keep working during the hold. So it is
  specific to writes into VRAM; the drive and its side of the CPU are not
  the cause (Finding 16).
- **A "ready" flag written by the CPU into VRAM after the read returns was
  never seen by a GPU kernel before the data: 0 stale in 603,000 reads**, in
  every case that fails with the flag in host memory. Observed, not
  guaranteed by PCIe (Finding 17).
- **With the NVMe completion queue itself in VRAM, a GPU kernel that waits
  for the completion never found stale data: 0 of 1,216,600 reads**, against
  19,998 of 20,000 with the queue in DRAM. The completion is held along with
  the data and released with it. Done with a user-space NVMe driver over
  `vfio-pci`, which also shows the hold without hipFile, kfd or the kernel
  NVMe driver (Finding 19).
- **A kernel launched after hipFileRead returns never saw stale data: 0 of
  1,610,600**, polled and interrupt-driven, 4 to 64 KiB. The kernel starts at
  least 14 µs after the return; the data is there within 3.5 µs in 99.9% of
  reads. Safe by timing margin, not by construction (Finding 21).
- **No HDP register setting changes the hold** (write combining, its timer,
  memory shut-down, clock overrides, early write-ack; Finding 18).
- **What is observed and what is not.** There are two observation points: the
  GPU (when bytes are readable in VRAM) and the CPU (when the completion
  entry is found in DRAM). Nothing is observed at the drive, there is no PCIe
  analyser, and the data crosses from the drive's root complex to the GPU's
  over the CPU's internal fabric, which is not visible either. Where a
  finding says "the drive sends" or "the drive pauses", read "as seen at the
  GPU". The hold could be anywhere from the drive's root port to VRAM.
- **A lone polled 4 or 8 KiB read after an idle always completes before its
  data is readable** (by 3.0 and 2.4 µs), whether the idle was 1 ms or 1 s.
- **It is not the buffer's MTYPE and not a stale GPU L2.** Uncached,
  fine-grained and default memory all show it, with cache-bypassing and plain
  loads alike, and the BAR reader clears every combination.
- **When a read is late, the whole 4 KiB is late.** No byte offset is
  preferred, in any run on either drive.
- **hsa-snoop: the installed binary is stale.** `/usr/local/bin/hsa-snoop` is
  an 11 August build; the AIS monitor was rewritten on 9 October. A build of
  the current source (v1.4.0+7) records the AIS reads, with three limits
  listed in Finding 6.
- Timelines are in [timelines.html](timelines.html).
- 64 KiB, 1 MiB and 16 MiB reads showed no late returns on either drive.
- The MTR drive lost its contents at the reboot, as expected: it is DRAM
  backed and only vaults to NAND on a safe power-down. I formatted it ext4
  again for the new runs.

Decided on 2026-12-03 and done: the new hsa-snoop is installed on snoc-think,
the patched driver stays loaded, the clock-gating test was run (Finding 11),
the tooling is in this directory, and the MTR drive stays as it is.
snoc-think was rebooted after the HDP-flush test took the GPU down; the GPU
is healthy again.

Decisions for you:

1. Is a BAR read before returning from `hipFileRead` an acceptable fix, or
   does the fix belong in the driver (`kfd_ioctl_ais`)? The BAR read costs
   about 1 µs per read here.
2. Who on the GPU hardware side should see Findings 11, 14 and 15? The idle block is not
   one the driver's masks control.

## Setup

- Host `snoc-think`: Threadripper PRO 7955WX, RX 9070 (gfx1201) at `10:00.0`,
  kernel 7.0.0-44, `amd_iommu=on iommu=pt`, no display attached.
- ROCm 10.2.0-2 (HIP 7.17) and amdgpu-dkms 7.2.3-2428518, both the latest in
  the repositories configured on the host.
- Drives: MTR at `81:00.0` (`/dev/nvme2n1`, mounted `/mnt/mtr`) and WD at
  `c2:00.0` (`/mnt/kv-nvme`). GPU and each drive sit under different root
  complexes.
- hipFile and John's 37 repro programs built from
  `users/john00003/hipfile-visibility-minimal-repros` at `4487b2ceebc`.
- No VM was used; bare metal gave direct access to both devices.

## The tool: vram-scope

A persistent GPU kernel watches the destination buffer while `hipFileRead`
runs on the host, and a second pass on the host lines up the two clocks.

- **File contents:** every 64-byte line holds a tag (reader and generation),
  its line index, and 14 words of a 32-bit LFSR seeded from both. A line is
  either one complete generation or it is wrong, and the kernel can tell
  which generation without host help.
- **Scrubber kernel:** one work-item per watched line. It loads the first and
  last word with system-scope atomic loads on uncached memory, so it sees
  VRAM and not a cache. On any change it checks all 16 words against the LFSR
  and logs `{GPU wall-clock time, tag, ok}` into VRAM. A watcher samples its
  line every 215–260 ns.
- **GPU wall clock:** `__builtin_readsteadycounter()`, 100 MHz (10 ns) on this
  GPU.
- **Clock alignment:** the host stores a round number in host memory between
  two `CLOCK_MONOTONIC` reads; a GPU kernel reports its clock just before the
  last old value and just after the new one. 600 rounds before and after the
  run bound the offset to about 1 µs, and drift (2–3 µs per second) is
  interpolated.
- **Verdict per read:** "late" is only counted when the last sample showing
  old data is provably after `hipFileRead` returned. Reads inside the clock
  uncertainty are reported as undecided.
- **Flag-watcher mode** (`--flag-watcher`): John's method, with no clock
  involved. The host sets a flag after the read returns; a GPU kernel then
  looks once at the last line. This is the more sensitive of the two.
- **Kernel timeline:** `nvme-trace.bt` logs `kfd_ioctl_ais` entry and return,
  NVMe command setup and completion, and interrupts on the same monotonic
  clock; `scope-merge.py` joins that to the per-read CSV from `--ios`.

Other options: `--io-size`, `--readers`, `--gap-us` (idle time between
reads), `--after-read bar-read|wait:NS`, `--bar-toucher read|write`
(background host thread on the BAR), `--host-pollers N` (GPU kernels reading
host memory), `--lines-per-page`, `--events FILE`.

## Findings

### 1. John's repros on this host

| Repro | Result |
| --- | --- |
| 12, read returns before data, MTR | 10 wrong within 2,360–3,890 reads (about 0.3%) |
| 12, WD | 10 wrong within 208 reads |
| 12 with `wait-10us` or `bar-read` | 0 of about 2,000,000 |
| 09 CPU stores during kernel | 10 of 10; `bar-read`, `vram-flag`, `wait-100us` give 0 of 200,000 |
| 09 fastpath read during kernel | 0 of 200,000 |
| 11 CPU stores, 64 bytes and 4096 bytes | 5 of 20,000 each; 1 MiB variants pass |

`wait-5us`, `uncached` and `hdp-flush` do not fix 09 or 11.

### 2. What a normal 4 KiB read looks like (MTR, medians)

| Stage | Time |
| --- | --- |
| submit to `kfd_ioctl_ais` entry | 0.96 µs |
| ioctl entry to NVMe command set up | 2.18 µs |
| command to data readable in VRAM | 7.40 µs |
| data in VRAM to interrupt handler | 2.18 µs |
| interrupt to `nvme_complete_rq` | 0.66 µs |
| completion to ioctl return | 3.73 µs |
| ioctl return to `hipFileRead` return | 0.70 µs |

Whole read 17.6 µs traced, 14.9 µs untraced. The 64 lines of a 4 KiB read
become readable over about 1 µs. So the usual margin is 2 µs before the
interrupt and about 6 µs before the return.

### 3. How often the data is late

From one traced run of 50,000 MTR reads, data proven to land after:

| Point | Proven | Undecided |
| --- | --- | --- |
| interrupt handler entry | 281 | 682 |
| `nvme_complete_rq` | 98 | 405 |
| ioctl return | 45 | 49 |
| `hipFileRead` return | 4 | 81 |

So the completion really does overtake the data, about 0.6% of the time at
the interrupt, and the host software path between interrupt and return hides
most of it.

Per 100,000 reads of 4 KiB:

| Case | MTR | WD |
| --- | --- | --- |
| Scrubber, proven late | 4–33 | 10,700–20,900 |
| Flag watcher alone, stale | 182–492 | 7,525 |
| Flag watcher with scrubber on the same line | 24–114 | not run |
| With `--after-read bar-read` | 0 | 0 |
| With `--bar-toucher read` | 0 | 3–5 |

- The scrubber's late count equals the flag watcher's stale count when both
  run together, and in 22–23 of 25–26 stale looks the scrubber independently
  saw old data after that look (none contradicted it).
- Running the scrubber on the line cuts the rate about 4x. Watching changes
  what is watched, so the flag-watcher-alone numbers are the real rate.
- More readers reduce it: WD 4 readers 11,895, 8 readers 6,095 of 200,000;
  MTR 0 and 1.
- 64 KiB (30,000 reads x4 runs), 1 MiB and 16 MiB: 0 late. In a 64 KiB read
  the first page lands, then there is a 9 µs pause before the second
  (probably the drive fetching the PRP list), then about 1.15 µs per page.

### 4. The late reads are a delay into VRAM, not a slow drive

In the late reads of the traced run the command-to-interrupt time is normal
(9.4–11 µs) and no other interrupt intervenes, but the data becomes readable
13.95 µs after the command against the usual 7.40 µs. They come on a 1 ms
grid in the traced run, with 50 ms and 8.3 ms components untraced, which
suggests the host tick stretching the gap between two reads.

### 5. The path into VRAM idles after about 10 µs

Idle time between reads against when the first data is readable (20,000 reads
each, time after submit):

| Gap | MTR first data | MTR late | WD first data | WD late |
| --- | --- | --- | --- | --- |
| 0 | 9.5 µs | 3 | 13.1 µs | 2,596 |
| 2 µs | 9.6 µs | 105 | 13.2 µs | 422 |
| 5 µs | 9.6 µs | 928 | 20.5 µs | 7,365 |
| 10 µs | 13.8 µs | 1,153 | 19.7 µs | 6,959 |
| 15 µs | 14.0 µs | 0 | 17.8 µs | 1 |
| 20–500 µs | 13.7–14.1 µs | 0 | 17.7–18.2 µs | 0–2 |
| 1000 µs | 269 µs | 11 | 18.9 µs | 11,553 |

- Read duration does not change (15 µs MTR, 17 µs WD), so the completion is
  on time and only the data is 4.3 µs later.
- After a long gap all 64 lines appear within 0.1 µs instead of over 1 µs:
  the data queues somewhere and is released at once.
- With ASPM disabled (`pcie_aspm` policy `performance`, confirmed in
  `LnkCtl`) the table is the same, except that the MTR 269 µs read at a 1 ms
  gap goes back to 15 µs. That one row is ASPM on the drive's link.
- With a host thread reading VRAM through the BAR, first data stays at
  9.3 µs (MTR) and 12.9–14.1 µs (WD) at every gap, and late counts fall to
  0–1 of 20,000.
- GPU kernels reading host memory (`--host-pollers`) do not help, so traffic
  on the GPU's link alone is not enough; it has to be traffic through the BAR.
- A background BAR writer did not help, but the BAR is mapped
  write-combining, so that thread produces little traffic. Not a clean test.
- The WD at 5–10 µs gaps is worse than at long gaps on the median too (20 µs
  against 17.8 µs), which fits a path caught while going idle costing more
  than one already idle.
- For the WD at long gaps the median data arrival (17.7 µs) is after the
  median return (17.2 µs) but within clock uncertainty, so those reads count
  as undecided, not late. The true WD rate at long gaps may be higher than
  the table shows.

`amdgpu_pm_info` reports Host Data Path clock gating, light sleep and deep
sleep all off. On: graphics fine and medium grain, repeater fine grain,
address translation hub medium grain and light sleep, interrupt handler,
perfmon. Any of those, a gating the driver does not report, or the host
bridge between the two root complexes could be the idling block.

### 6. hsa-snoop

- The installed `/usr/local/bin/hsa-snoop` was built on 11 August and has no
  `--version`. It hooks AIS with an embedded bpftrace script, which records
  nothing on this host (bpftrace 0.25). The source in `~/Projects/hsa-snoop`
  is at `3af9cda` (v1.4.0 plus 7 commits, branch `feat/hsa-signal`); commit
  `eb8b222` of 9 October replaced the bpftrace script with tracefs kprobes.
- A build of that source (`~/vramscope/hsa-snoop-build/hsa-snoop`) does see
  the AIS traffic: `ais/read [0000:81:00.0]` events with size and GPU.
- Three things limit it for this work:
  - It recorded 14,898 of about 20,060 reads at 60,000 reads a second, so it
    drops about a quarter.
  - The JSON writes timestamps with six significant digits
    (`"ts":2.48936e+10`), which is 100 ms resolution at this uptime. I did not
    check the Perfetto output.
  - It probes the ioctl's entry only, so every event has the placeholder
    duration 0.1 and there is no return time.
- It still shows no AQL packets for vram-scope's four long-running kernels.

### 7. NVMe polling

`kfd_ais_rw_file` reads with a synchronous kiocb. The kernel ignores
`IOCB_HIPRI` on those ("sync dio can't be polled reliably" in iomap), so
setting the flag alone still took one interrupt per read. The working patch
([kfd-ais-polled-read.patch](kfd-ais-polled-read.patch),
66 lines) submits the read asynchronously and spins on the file's `iopoll`
until it completes, behind a module parameter `ais_hipri` that can be flipped
at run time. The drive needs poll queues, which means `nvme.poll_queues=4`
and a re-probe of the controller (a reset is not enough).

MTR, 4 KiB, medians from traced runs (µs after the call):

| Case | Command set up | All data in VRAM | CPU has completion | Returns |
| --- | --- | --- | --- | --- |
| Interrupts, back to back | 3.10 | 10.84 | 13.11 | 17.51 |
| Interrupts, 20 µs idle | 4.15 | 15.67 | 14.23 | 18.66 |
| Polled, back to back | 3.06 | 10.85 | 11.13 | 13.67 |
| Polled, 20 µs idle | 4.10 | 15.58 | 12.24 | 14.80 |

- Polling finds the completion 0.3 µs after the last data is readable (1st
  percentile -0.01 µs, 99th 0.6 µs). With interrupts it is 2.3 µs. So the
  drive sends its data and its completion essentially together, and the gap
  seen with interrupts is interrupt delivery.
- That 0.3 µs is inside the clock error (about 1 µs), so back-to-back polled
  reads are "undecided" at the completion in 49,881 of 49,992 cases.
- After 20 µs idle the data is proven later than the completion in 19,980 of
  20,000 polled reads, and later than the ioctl's return in 17,528.
- With interrupts and 20 µs idle the data is proven later than the interrupt
  handler in 18,641 of 20,000 reads, but never later than the return: the
  4.4 µs of host software after the interrupt covers the 1.4 µs.

What the caller sees (flag watcher, 20 µs idle, stale first looks of 50,000):

| | No BAR reader | BAR reader |
| --- | --- | --- |
| Interrupts | 0 | 3 |
| Polled | 49,836 | 26 |

Back to back, polling lowers the stale count (61 against 282 per 100,000),
because reads are closer together and the path idles less often.

About 1 or 2 reads per 100,000 are late by 20–130 µs, in both modes. Every
run also shows the scrubber itself pausing for about 24 µs at least once
(350 µs once). I did not find out whether the two are the same event.

### 8. Which bytes are old when a read returns early

Three runs per drive (WD 100,000 reads, MTR 200,000), counting only proven
cases:

| Run | Late reads | Whole 4 KiB old | Only the end | Only the start | Other |
| --- | --- | --- | --- | --- | --- |
| WD 1 | 5,918 | 5,647 | 162 | 29 | 80 |
| WD 2 | 7,221 | 7,108 | 20 | 26 | 67 |
| WD 3 | 8,240 | 7,846 | 144 | 90 | 160 |
| MTR 1 | 60 | 57 | 1 | 0 | 2 |
| MTR 2 | 13 | 12 | 0 | 0 | 1 |
| MTR 3 | 29 | 25 | 2 | 0 | 2 |

- Every one of the 64 lines is old about equally often (within about 3% of each
  other in every run). There is no bad offset.
- When only the end is old, it most often starts at byte 2048 (64 of 162, 20
  of 20, 80 of 144), otherwise at multiples of 64 bytes spread over the page.
- A line is never half new: 0 torn lines in every run where I checked the count.
- The last line to land is most often at a 256-byte boundary (byte 0, 2048,
  2560, 3072, 3584), which matches the link's 256-byte MaxPayload.

"Old" here means the previous read's data, intact:

- Every read of a reader lands in the same 4 KiB of one VRAM allocation, so
  each read overwrites the one before it.
- The file holds 61 generations of 4 KiB, each line tagged with its
  generation, written once at start with `pwrite` on an `O_DIRECT` descriptor
  and `fdatasync`. Read *i* fetches generation *(i + 1) mod 61*.
- Of the stale first looks in a flag-watcher run, all found the previous
  read's generation with a valid LFSR: 2,291 of 2,291 on the WD and 217 of
  217 on the MTR.
- The whole read being old is what the timing predicts. A 4 KiB read lands in
  about 1 µs once it starts (0.1 µs after an idle gap), but it starts 3–5 µs
  late, so a look rarely falls inside the 1 µs in which it is half there.
  Those are the "only the end" rows.

vram-scope prints this for any run that has late reads, and `--ios` adds
`first_late_line` and a 64-bit `late_mask` per read.

### 9. MTYPE and the GPU's L2

Flag watcher, MTR, stale first looks of 50,000:

| Buffer memory | Loads | No BAR reader | BAR reader |
| --- | --- | --- | --- |
| Uncached (`hipDeviceMallocUncached`) | system-scope atomic | 76 | 0 |
| Uncached | plain | 419 | 0 |
| Fine-grained | system-scope atomic | 94 | 0 |
| Fine-grained | plain | 463 | 0 |
| Default (`hipMalloc`) | system-scope atomic | 166 | 0 |
| Default | plain | 430 | 0 |

- The buffer in every earlier run was already uncached, so MTYPE_UC does not
  make it go away.
- A stale L2 would survive a host thread reading the BAR; this does not. And
  plain loads on default memory, the case most exposed to the L2, come to 0
  with the BAR reader.
- Plain loads show more stale looks only because the look is quicker (one
  wave of 16 loads instead of 16 atomics), so it lands inside the late window
  more often.
- I did not read the page-table MTYPE bits to confirm which MTYPE each
  allocation got; the rows are by HIP allocation flag.

### 10. Timelines

[timelines.html](timelines.html) (image:
[timelines.png](timelines.png)), built by
`make-timelines.py` from the per-read CSVs in `data/` (not in the repository):

1. One read in five cases, host against VRAM, with the moment the CPU has
   the completion.
2. First-data time and late count against the idle gap, both drives.
3. Read-by-read distribution of data arrival relative to the completion.
4. 4, 8 and 16 KiB reads, polled and interrupt-driven, after an idle gap.
5. Page-by-page arrival of 4 to 64 KiB reads on one clock, back to back and
   as lone reads after an idle, with tables for every idle length.

### 11. Driver clock gating is not the cause

Patched driver reloaded with different parameters; MTR, 20,000 reads per row:

| Parameters | Gating mask reported | First data, back to back | First data, 20 µs idle | Stale of 50,000 |
| --- | --- | --- | --- | --- |
| defaults | `0x3bc000001` | 9.45 µs | 13.92 µs | 181 |
| `cg_mask=0` | `0x8000000` | 9.40 µs | 14.04 µs | 169 |
| `cg_mask=0 aspm=0 runpm=0` | `0x8000000` | 9.38 µs | 13.87 µs | 147 |
| `cg_mask=0 pg_mask=0` | probe failed | | | |

- With every clock-gating flag off except interrupt-handler gating (which
  `cg_mask` does not clear), the 4.5 µs idle delay and the stale rate are
  unchanged. So are they with the driver's ASPM and runtime PM off.
- `pg_mask=0` could not be tested: the probe failed with -110 and the unwind
  hit a NULL dereference in `amdgpu_vcn_idle_work_handler`. A reload with
  defaults recovered the GPU.
- So the block that idles is either gated by hardware or firmware on its own,
  or is power-gated, or is upstream of the GPU core.
- It is not specific to the drive's side. John's CPU-store repros (09, 11)
  fail here and are fixed by the same BAR read, and those writes never touch
  the drive's root complex. That leaves root port `00:03.1`, the card's own
  switch (`0e`/`0f`), and the GPU's bus interface and host data path.

### 12. How a read's 4 KiB is spread in time

`--fast-sample --dither 7` makes a sample one load, with a random pause so
that sampling phase averages out; each line's arrival is then averaged over
100,000 reads against the read's own mean. Mean ns after the earliest line,
one value per 256 bytes (MTR) or 512 bytes (WD):

| Drive, spacing | First 2 KiB | Second 2 KiB | First to last, one read (median) |
| --- | --- | --- | --- |
| MTR, back to back | 0, 23, 48, 176, 244, 343, 422, 524 | 366, 435, 539, 646, 712, 803, 909, 957 | 980 ns |
| WD, back to back | 0, 25, 133, 245 | 146, 234, 377, 481 | 660 ns |
| MTR, 20 µs idle | all within 100 ns | all within 100 ns | 100 ns |
| WD, 20 µs idle | all within 110 ns | all within 110 ns | 100 ns |

- The data arrives in steps of the link's MaxPayload: 256 bytes on the MTR
  (8 GT/s x8), 512 bytes on the WD (16 GT/s x4). The four or eight lines of
  one step appear within 5–20 ns of each other.
- Back to back the steps are 25–130 ns apart and the page takes 0.7–1.0 µs.
- After an idle gap the whole page appears within about 100 ns in the median
  read, and over 0.6–0.7 µs in one read in ten.
- Limits: a sample takes 229–329 ns and the GPU clock ticks every 10 ns, so
  the per-read figure is coarse and the per-line values rest on averaging.
  The two halves are watched by different wavefronts and the second reads
  about 200 ns early against the first on both drives, which I take to be the
  measurement and not the drives.
- The earlier per-line table (0, 720, 320 ... ns) was distorted: a wavefront
  that saw one line change spent 0.7 µs checking it before sampling again.

### 13. 8 KiB and 16 KiB reads

MTR, 50,000 reads per cell, untraced (`sizes.sh`):

| | 4 KiB | 8 KiB | 16 KiB |
| --- | --- | --- | --- |
| Read duration, interrupts / polled | 15.6 / 11.4 µs | 15.6 / 12.3 µs | 21.8 / 18.3 µs |
| First data, back to back / 20 µs idle | 9.1 / 13.7 µs | 9.0 / 13.7 µs | 11.1 / 15.7 µs |
| First to last line, back to back / 20 µs idle | 1.1 / 0.06 µs | 1.8 / 0.16 µs | 5.9 / 1.1 µs |
| Polled, 20 µs idle: returned before data (scrubber) | 49,727 | 49,411 | 0 |
| Polled, 20 µs idle: stale first look (flag watcher) | 49,770 | 0 | 0 |
| Interrupts, 20 µs idle: returned before data | 0 | 1 | 0 |
| Back to back, either mode: returned before data | 3–8 | 5–12 | 0–6 |

- After an idle gap only the start of the data is held back. The last line
  lands at about the same time either way (16 KiB: 17.2 µs back to back,
  17.0 µs after idle), so the spread shrinks instead.
- 4 KiB is all start: the whole read is late.
- 8 KiB polled still returns before its data in 98.8% of reads, but only by
  about 1.5 µs. The flag watcher needs at least 1 µs to see the host's flag
  and look, so it no longer catches it; the scrubber does. In 45,189 of the
  49,411 the whole 8 KiB was old, in 1,388 only the end.
- At 16 KiB the last page leaves the drive after the hold is over, so all the
  data is in VRAM about 1 µs before the completion in every case, polled or
  not. The first page is still held (Finding 15).
- Each cell here is its own run, and runs differ by up to about ±0.5 µs in
  clock alignment. The "0.3 µs at 4 KiB against 1.1 µs at 16 KiB" between
  last data and completion in the traced runs was that error, not a real
  difference: on one clock the figure is the same at every size (Finding 15).
- Traced medians for all twelve cases are in chart 4 of the timelines page
  and its table.

### 14. Is the data held in the HDP block?

This is an inference, not an observation inside the GPU: the delay belongs
to the framebuffer BAR path specifically, and the HDP is what sits behind
that BAR. I have no register-level evidence, and another block that only
framebuffer-BAR traffic touches would fit as well.

The drive's data does not take the same route as the host thread's reads. It
enters at root port `80:03.3`, crosses the CPU's internal fabric to the GPU's
root complex, and leaves through root port `00:03.1`. The host thread's BAR
reads start in a core and use only the second half. So this test cannot
separate "the GPU's framebuffer path idles" from "the peer-to-peer route
through the CPU idles, and CPU traffic to the same BAR address range keeps
part of it awake". The one piece of evidence for the GPU side is that John's
CPU-store repros (09, 11), which never touch the drive's root complex, fail
and are fixed the same way. A PCIe analyser at the GPU slot would settle it.

"First data" is the time from the host calling `hipFileRead` to the scrubber
kernel first reading any new byte of that read in VRAM. A background host
thread, reads 20 µs apart, MTR:

| Background thread | First data, µs after hipFileRead is called | Stale looks of 50,000 (back to back) |
| --- | --- | --- |
| none | 13.71 µs | 88 |
| reads VRAM through the framebuffer BAR | 9.20 µs | 0 |
| reads the register BAR (BAR 5) | 13.52 µs | 44 |
| reads the doorbell BAR (BAR 2) | 13.68 µs | 55 |
| writes the HDP flush register | 92.99 µs | run stalled; GPU lost afterwards |

- Reads of the GPU's other two BARs travel the same root port, switch and
  bus interface and do not help. So it is not the link or the bus interface.
- Only traffic through the framebuffer BAR keeps the path fast.
- Writing the HDP flush register continuously makes the data arrive 80 µs
  later, so the flush acts on this path, and makes it worse, not better.
- It is not data waiting for a flush: it arrives by itself after about
  4.5 µs, and a single HDP flush after the read (John's `hdp-flush`) does not
  fix his repros. It behaves like a block that goes idle after about 10 µs
  and takes about 4.5 µs to wake while the writes queue in front of it.
- The driver reports HDP clock gating, light sleep and deep sleep off, and
  `cg_mask=0` changes nothing (Finding 11), so whatever idles is not under
  those flags.

### 15. One clock for every size, and lone reads after an idle

Why 16 KiB looked fine, and what one read does after the drive has been idle.
`oneshot.sh` interleaves reads of 4, 8, 16, 32 and 64 KiB in one run, so all
sizes share one clock fix; `--idle-ms` puts an idle before each read and a
clock fix after it. MTR, polled, ASPM off. Times are medians in µs after the
NVMe command is set up (the last host step before the drive's doorbell).

When each 4 KiB page is readable in VRAM, and when the CPU has the completion:

| | Back to back (10,000 reads each) | Lone read after 100 ms idle, CPU awake (60 each) |
| --- | --- | --- |
| 4 KiB | 6.98; completion 8.14 | 11.57; completion 8.50 |
| 8 KiB | 7.02, 7.90; completion 8.92 | 11.74, 11.91; completion 9.35 |
| 16 KiB | 8.95, 11.97, 12.90, 13.78; completion 15.03 | 13.88, 13.94, 14.05, 14.24; completion 15.65 |
| 32 KiB | 9.27, 14.62, then every 0.92 to 20.15; completion 21.42 | 14.09, 15.27, then every 0.91 to 20.69; completion 21.96 |
| 64 KiB | 9.31, 19.29 ... 34.35; completion 35.64 | 14.01, 19.60 ... 34.66; completion 36.05 |

Last data to completion (negative: the data is readable after the completion):

| Idle before the read | 4 KiB | 8 KiB | 16 KiB | 32 KiB | 64 KiB |
| --- | --- | --- | --- | --- | --- |
| none (back to back) | +1.17 | +1.03 | +1.29 | +1.27 | +1.29 |
| 20 µs, spinning | -2.97 | -2.32 | +1.33 | +1.16 | +1.37 |
| 1 ms, spinning | -3.00 | -2.30 | +1.30 | +1.11 | +1.34 |
| 100 ms, spinning | -2.96 | -2.37 | +1.43 | +1.24 | +1.43 |
| 5 ms, sleeping | -1.82 | -1.25 | +2.66 | +2.44 | +2.72 |
| 100 ms, sleeping | -3.48 | -2.64 | +1.07 | +0.78 | +1.18 |
| 1 s, sleeping | -2.06 | -1.05 | +2.62 | +2.55 | +2.68 |

- Back to back, the gap from the end of the data to the completion is the
  same at every size, 1.0–1.3 µs, as the drive's ordering (data, then
  completion entry) says it should be.
- The completion's arrival at the CPU does not change with idle: with the CPU
  kept awake it is at 8.1–8.5 µs for 4 KiB after no idle, 20 µs, 1 ms and
  100 ms. The completion goes drive to DRAM and does not cross to the GPU's
  root complex, so this says the drive and its own link are no slower; it
  says nothing about the route the data takes.
- After any idle the first data is readable 4.2–4.6 µs later than back to
  back, and everything the drive sent in that time appears together. Pages
  sent later are on time: the second page of a 32 KiB read moves by 0.2 µs
  and the rest by nothing.
- So the hold applies to the head of the data only, once per idle. It is the
  same from 20 µs to 1 s of idle; there is no second, deeper state.
- 16 KiB is not exempt. Its first page is held like any other (8.95 becomes
  13.3–13.9). Seen at the GPU, page 1 is followed by a pause of about 3 µs
  (5 µs at 32 KiB, 10 µs at 64 KiB) and then a page every 0.92 µs. The last
  page therefore comes after the hold is over. If 16 KiB arrived without the
  pause, all of it would be held. I assume the pause is the drive's, since it
  is there back to back and grows with the read size, but it is not measured
  at the drive.
- Not measured anywhere: when the drive put each TLP on its link. The 1.0–1.3 µs
  between last data and completion is the difference of two arrival times
  over two different routes, plus the poll loop's reaction.
- 4 and 8 KiB: the whole read is inside the hold, so a lone polled read has
  its completion 2.3–3.0 µs before its data, in 58–60 of 60 reads at 4 KiB.
  At 1 ms idle `hipFileRead` itself returned before the data in 33 of 59.
- Sleeping idles add about 7 µs to data and completion alike, and the call
  takes 87 µs to reach the drive instead of 3. That is the CPU waking; the
  spinning rows show the drive is not slower. Run-to-run alignment is about
  ±0.5 µs, which is the spread within the sleeping rows.
- With interrupts, a lone read after a sleep is never late to the caller: the
  interrupt handler runs 2–10 µs after the data is readable (4 KiB,
  100 ms idle: data 18.9, handler 20.3, completion 22.7).
- With ASPM at its default (L1 on the drive's link), a lone 4 KiB read after
  100 ms takes 184 µs from command to completion, and its data is still
  1.5 µs after the polled completion (34 of 40 proven).
- A first attempt at 1 s idles showed data 35 µs late at every size. That was
  the GPU clock drifting along a curve over the 60 s run (up to 45 µs between
  the two end fixes); the per-shot clock fixes removed it.
- A process's very first read (before any idle) is slow at the drive
  (completion at 13–15 µs); one read per run, not looked into.

### 16. A mark from the CPU, and the drive writing to DRAM instead (2026-12-04)

Two additions to the tool. `--mark dram|vram`: the host stores the read's
number in one word as soon as `hipFileRead` returns, and a GPU kernel
(`watchMark`) loads that word in a loop and logs the GPU time it changed, so
mark and data are compared on the GPU's clock alone. `--buffer dram`: the
drive writes into pinned host memory (`preadv2`, O_DIRECT) and the scrubber
watches that memory instead of VRAM. MTR, ASPM off, medians in µs after the
NVMe command is set up. The mark is stored at the return, which is about
1.8–2.5 µs after the completion; a store at the completion itself needs a
driver change.

Mark, polled reads into VRAM:

| | Mark in DRAM | Mark in VRAM |
| --- | --- | --- |
| Store to GPU seeing it, path busy | 0.0 µs (±0.3) | 0.7 µs |
| Lone 4 KiB after 1 ms idle: mark seen / data readable | 9.9 / 11.4 | 11.3 / 11.3 |
| Lone 4 KiB: mark seen before the data, on the GPU clock | 62 of 99 (36 undecided, 1 after) | 0 of 199 (182 undecided) |
| 16 and 64 KiB, lone or back to back: mark seen before the data | 0 | 0 |

- With the mark in DRAM the GPU itself sees "the read has returned" about
  1.4 µs before it can see the read's data, for a lone 4 KiB read.
- With the mark in VRAM the CPU's store goes through the framebuffer BAR and
  is held behind the drive's data: it becomes visible at the same moment as
  the data, 1.4 µs after it was stored instead of 0.7. An application that
  signals through VRAM would never see this problem, and one that signals
  through host memory does.
- The one lone CPU store to VRAM with nothing else in flight (a run's first
  read) took 5.2 µs to become visible. One sample; John's repro 11 is the
  same case.
- A GPU load of DRAM takes 0.68 µs, and keeps doing so all through the hold
  of a lone 4 KiB read. So the link to the GPU and the GPU's own bus
  interface are up during the hold; only writes into VRAM wait.
- When more than 4 KiB arrives during the hold, one GPU load of DRAM is
  stretched: 3.7 µs for every lone 8 KiB read (100 of 100), 1.5 µs for
  16 KiB (100 of 100), none for 4 KiB or 64 KiB (whose second page comes
  after the hold). It starts about when the second page is due and ends
  0.9–1.0 µs before the data is readable. That looks like back-pressure: the
  held writes fill something about 4 KiB deep and block other traffic to the
  GPU behind them. If so the queue is at or after the GPU's root port, not on
  the drive's side. This is an inference from timing.

Drive writing to DRAM (interrupts; `RWF_HIPRI` on a synchronous read did not
poll), same scrubber:

| | Back to back | Lone read after 1 ms idle |
| --- | --- | --- |
| 4 KiB: first / last data, interrupt | 6.08 / 6.78, 9.60 | 7.04 / 7.64, 10.65 |
| 16 KiB pages, interrupt | 8.92, 11.87, 12.75, 13.71; 16.77 | 10.07, 12.94, 13.94, 14.88; 17.84 |
| Data after the completion, or mark before the data | 0 of 40,000 | 0 of 399 |

- No hold. After an idle everything moves about 1 µs later together, data
  and interrupt alike, and the page is still spread over 0.6 µs instead of
  appearing at once. In VRAM the same idle moves the data 4.5 µs and leaves
  the completion where it was.
- Back to back, the pages arrive in DRAM at the same times as in VRAM, to
  0.1–0.2 µs. So the path into VRAM adds nothing when it is busy.
- The pause after the first page of a 16 KiB or larger read is there in
  DRAM too, so it is the drive's (or at least not the GPU path's).
- Together: the drive and its route into the CPU behave the same either way;
  the hold exists only when the destination is VRAM.

### 17. A flag in VRAM as the "data is ready" signal

The flag watcher is the real test of this: a GPU kernel waits for a word the
host stores after `hipFileRead` returns, then looks at the read's last line.
`--flag-memory vram` puts that word in VRAM, so the host's store goes through
the framebuffer BAR after the drive's data. MTR, 4 KiB unless noted, stale
first looks:

| Case | Flag in DRAM | Flag in VRAM |
| --- | --- | --- |
| Polled, 20 µs idle | 99,606 of 100,000 | 0 of 100,000 |
| Polled, back to back | 78 of 100,000 | 0 of 100,000 |
| Polled, 7 µs idle | 33,882 of 100,000 | 0 of 100,000 |
| Polled, lone reads after 1 ms | 2,814 of 3,000 | 0 of 3,000 |
| Polled, 8 KiB, 20 µs idle | 0 of 100,000 | 0 of 100,000 |
| Interrupts, back to back and 7 µs idle | (0.2–0.5%, Finding 3) | 0 of 200,000 |

- 0 stale in 603,000 reads with the flag in VRAM, in every case that fails
  with the flag in DRAM.
- The mark watcher (Finding 16) agrees: in 120,600 reads the GPU never saw a
  VRAM mark before the data. In the held cases the two appear in the same
  sample, so that tool cannot order them; the flag watcher can, because it
  only looks at the data after it has the flag.
- This is an observed ordering, not a guaranteed one. PCIe does not order
  writes from two requesters (the drive and the CPU). It works here because
  both go through one queue into VRAM and the CPU's store is issued after
  the drive's data. Tested on one GPU, one platform, the MTR drive only.
- Cost: the store takes 0.6–0.7 µs to be visible when the path is busy.

### 18. HDP 7.0.0 settings tried on the live GPU

Registers read and written through the driver's debugfs (`hdp-reg.sh`,
`hdp-try.sh`); every value was read back and restored. Reset values:
`HDP_MEM_POWER_CTRL` `0x9f599f59` (memory power control on, shut-down mode,
idle hysteresis 5, power-up recover delay 31), `HDP_HOST_PATH_CNTL`
`0x00680000` (write combining on, 64-byte on, timer 1), `HDP_XDP_HST_CFG`
`0x1b` (same, plus write burst), `HDP_MISC_CNTL` `0x01000b20` (early
write-ack, hub write burst, idle hysteresis 0), `HDP_CLK_CNTL` `0xf`.

Polled 4 KiB reads; baseline first data 9.05 µs back to back, 13.58 µs after
20 µs idle, 19,855 of 20,000 stale first looks:

| Change | First data, back to back / idle | Stale of 20,000 |
| --- | --- | --- |
| Memory shut-down and power control off | 9.00 / 13.49 | 19,898 |
| Write combining off (either register, or both) | 8.80–9.17 / 13.43–13.69 | 19,821–19,846 |
| Write combining and 64-byte combining off | 8.74 / 13.48 | 19,907 |
| Write-combine timer 0, 2, 3; timer preload 1 | 8.74–8.92 / 13.42–13.67 | 19,852–19,918 |
| Host write burst off; hub write burst off | 8.78–8.80 / 13.55–13.60 | 19,740–19,850 |
| Early write-ack off | 8.81 / 13.39 | 19,888 |
| Idle hysteresis 1, 2, 3 | 8.73–9.02 / 13.40–13.44 | 19,851–19,892 |
| All HDP clock overrides on; register clock count 0 | 8.86–9.05 / 13.45–13.65 | 19,883–19,939 |

- Nothing changed the hold, and nothing hung the GPU.
- So the hold is not HDP write combining, its timer, its memory shut-down or
  its clock gating, as far as these registers control them. Either the
  fields are not live after initialisation, or the hold is in a block next
  to the HDP: the bus interface (NBIF 6.3.1), SYSTEMHUB 2.3.0, or the memory
  hub (MMHUB 4.1.0, ATHUB 4.1.0). Not tried yet.
- Correction to Findings 11 and 14: the `cg_mask=0` load never touched
  `HDP_MEM_POWER_CTRL` (the driver's function returns early when no HDP flag
  is set), and HDP shut-down mode is on by default, not off as stated there.
  The table above is the test that Finding 11 did not make.

### 19. A user-space NVMe driver, and the completion queue in VRAM (2026-12-04)

The MTR was taken from the kernel's NVMe driver and bound to `vfio-pci`.
vram-scope now has a small NVMe driver of its own (`--drive`, `unvme.h`): one
I/O queue pair, depth 1, polled, no interrupts, raw blocks, no file system,
no hipFile, no kfd ioctl. The VFIO container accepts the GPU's framebuffer
BAR as a DMA target for the drive, so the data buffer and the completion
queue can each be put in DRAM or in VRAM, run by run.

- **Finding where a GPU buffer is in the BAR:** the GPU writes two random
  words and a page number into each page; the host looks for them through
  the BAR. No amdgpu change.
- **Queue watcher:** a GPU work-item loads the status word of the next
  completion queue entry in a loop. When the completion shows up it logs the
  GPU time and looks once at the read's last line: a GPU consumer that
  trusts the queue. Its verdict needs no clock alignment.
- **`--cq-look-after-us N`:** the host leaves the queue alone for N µs after
  the doorbell, so nothing from the CPU touches the BAR while the read is in
  flight.
- Times below are µs after the doorbell write, medians, ASPM off. The MTR's
  IOMMU domain is now a translated one (it was identity under the kernel
  driver).

**The hold is still there with nothing of the kernel's storage stack in the
way.** Queue in DRAM, 4 KiB reads:

| | First data readable | Host saw the completion | Stale to the GPU consumer |
| --- | --- | --- | --- |
| Back to back | 6.19 | 7.64 | 42 of 400,000 |
| 7 µs between reads | | | 4 of 20,000 |
| 20 µs between reads | 10.81 | 7.66 | 19,998 of 20,000 |
| Lone read, 1 ms idle | 12.45 | 8.47 | 1,000 of 1,000 |
| Lone read, 100 ms idle | 12.03 | 8.30 | 100 of 100 |

- These match the kernel-driver numbers of Findings 7 and 15: a hold of
  about 4.5 µs after a quiet period, and the completion unaffected. So
  hipFile, the kfd ioctl, the block layer and the kernel NVMe driver are all
  ruled out as contributors.
- 16 KiB reads were never stale (0 of 61,100); 8 KiB reads were stale twice,
  both back to back (2 of 61,100).

**With the completion queue in VRAM, the GPU consumer never found stale
data.**

| Reads (4, 8 and 16 KiB mixed unless noted) | Host polls the queue through the BAR | Host leaves the BAR alone for 100 µs |
| --- | --- | --- |
| Back to back | 0 of 60,000; 4 KiB only: 0 of 400,000; mixed again: 0 of 150,000 | 0 of 60,000 |
| 7 µs between reads | 0 of 60,000 | 0 of 60,000 |
| 20 µs between reads | 0 of 60,000; 4 KiB only: 0 of 200,000 | 0 of 60,000; 4 KiB only, 40 µs: 0 of 100,000 |
| Lone read, 1 ms idle | 0 of 3,000 | 0 of 3,000 |
| Lone read, 100 ms idle | 0 of 300 | 0 of 300 |

- In 2 of those 400,000 back-to-back reads the watcher itself was held up
  and looked when the next read's data was already there; those are counted
  as undecided, not stale.
- **The completion is held with the data.** 4 KiB reads 20 µs apart, host
  not touching the BAR: the data is readable at 10.97 and the GPU sees the
  completion entry at 10.59, the same moment within the sampling windows
  (all 20,000 undecided on the GPU's clock; none with the completion
  first). With the queue in DRAM the same read's completion is seen at 6.88,
  4.1 µs before the data, and the GPU's clock alone proves that order in
  19,997 of 19,999 reads.
- So what holds the data holds, and keeps in order, everything the drive
  writes to VRAM. This is what PCIe's rule that posted writes do not pass
  each other requires as far as the GPU's port, and it is observed to hold
  through to VRAM.
- **The host's polling shortens the hold.** With the host reading the queue
  through the BAR in a loop, the 20 µs-gap data is readable at 8.77, not
  10.97. That is the effect of Finding 5's BAR reader again.
- **Cost:** the host sees a VRAM completion about 1.6 µs after the GPU does
  (a read through the BAR), and 1.3 to 2.3 µs later than it sees a DRAM
  completion. Back to back, 4 KiB: 9.00 against 7.64.
- **Not tried:** interrupts. The interrupt takes its own route to the CPU
  and could arrive before the entry can be read through the BAR; a kernel
  driver would then find nothing and wait for its timeout.

**Delay from the last data to the completion entry, on the GPU's clock.**
Queue in VRAM, host leaving the BAR alone, ns, from `order-stats.py`. Each
read's last-data time is only known to about ±1 µs and the completion's to
±0.16 µs, so the medians can carry a common offset of that order; the spread
is the firmer number.

| Reads | Median | 5% to 95% | SD | Completion proven first |
| --- | --- | --- | --- | --- |
| 4 KiB, back to back | 880 | 720 to 1,060 | 154 | 0 of 20,000 |
| 8 KiB, back to back | 620 | 460 to 1,040 | 190 | 0 of 20,000 |
| 16 KiB, back to back | 980 | 820 to 1,100 | 152 | 0 of 20,000 |
| 64 KiB, back to back | 820 | 660 to 1,260 | 227 | 0 of 10,000 |
| 4 KiB, 20 µs apart | -460 | -940 to -340 | 252 | 0 of 20,000 |
| 8 KiB, 20 µs apart | -500 | -1,000 to -360 | 317 | 0 of 20,000 |
| 16 KiB, 20 µs apart | 780 | 660 to 1,200 | 189 | 0 of 20,000 |
| 4 KiB, lone after 1 ms | -460 | -960 to -340 | 447 | 0 of 1,000 |

- Unheld reads: the completion entry is seen 0.6 to 1.0 µs after the last
  data, with a spread of about 0.15 to 0.2 µs. That matches the 1.0 to
  1.3 µs seen at the CPU in Finding 15.
- Held reads (4 and 8 KiB after a quiet period): data and completion appear
  in the same sampling window. The negative medians are inside the ±1 µs
  uncertainty; in no read is the completion proven first.
- About 1 read in 2,000 is an outlier of several µs either way, where a
  watcher was itself delayed.

**Order of arrival within a read.**

- Pages arrive in address order. Of 489,000 pairs of neighbouring pages
  (8 to 64 KiB reads), none is proven out of order, and the midpoints are in
  order in 99.9% of back-to-back reads.
- Line 0 is the first line seen to turn in every back-to-back read.
- Within a page the 16 watched lines turn inside one sampling window here.
  Finding 12, with all 64 lines watched, resolved that: ascending addresses
  over about 0.6 µs.
- After a quiet period the held pages come out together, so a 16 KiB read's
  pages 0 to 2 are indistinguishable in time (page 2's first line has the
  earliest midpoint in 17% of reads, never provably).

### 20. Buffer and completion queue both in DRAM, watched by the CPU (2026-12-04)

`unvme-dram` uses the same user-space driver with no GPU at all. One CPU
thread rings the doorbell, then loads the first and last word of every page
of the buffer and the next completion entry's status word in a loop of 7 to
34 ns, and notes the TSC when each first holds the new value. So this is the
drive's output as it lands in host memory, to tens of ns. Times are µs after
the doorbell, medians; 60,000 reads back to back and 20 µs apart, 6,000 after
1 ms, 300 after 100 ms, four sizes interleaved.

| | 4 KiB | 8 KiB | 16 KiB | 64 KiB |
| --- | --- | --- | --- | --- |
| First word of the read | 5.72 | 5.85 | 7.62 | 7.94 |
| Last word of the read | 6.41 | 7.35 | 13.15 | 33.69 |
| Completion entry | 7.61 | 8.54 | 14.43 | 35.00 |
| Last data to completion, median ns | 1,182 | 1,182 | 1,302 | 1,322 |
| 5% to 95% | 1,102 to 1,342 | 1,112 to 1,322 | 1,142 to 1,362 | 1,132 to 1,372 |
| SD | 241 | 194 | 179 | 163 |

- **The drive posts the completion 1.2 to 1.3 µs after its last data lands,
  whatever the read size.** 98% of reads are within 1.02 to 1.45 µs.
- **Idle makes no difference in DRAM.** A lone 4 KiB read after 100 ms: last
  data 6.55, completion 7.77, gap 1,162 ns. After 20 µs or 1 ms the numbers
  are within 0.05 µs of back to back. The 4.5 µs hold of the VRAM path is
  absent, which confirms Finding 16 at much finer resolution.
- **Arrival is sequential.** A page takes 0.70 to 0.85 µs from its first
  word to its last, and the next page starts 0.01 to 0.15 µs later. A page's
  first word was seen before the previous page's last word in 105 of 126,300
  reads, and words inside a page out of order in 68; both are by tens of ns
  and are most likely the CPU's view of two nearly simultaneous writes.
- **The drive's pauses, now seen directly:** after page 1 of a multi-page
  read (2.2 µs at 16 KiB, 9.2 µs at 64 KiB), and a second one of 2.4 µs
  after page 9 of a 64 KiB read.
- The completion entry was seen before the last data word in 35 of 126,300
  reads, by at most 0.3 µs; one of the 35 was a lone read. This is the CPU's order
  of two writes to different cache lines, not the 4.5 µs effect.
- **Against the VRAM path:** back to back, a 4 KiB read's data is readable
  in VRAM at 6.19 to 6.78 (Finding 19) against 5.72 to 6.41 in DRAM, about
  0.4 µs later (the clocks are aligned to ±0.35 µs). With the queue also in
  VRAM the GPU sees data-to-completion gaps of 0.6 to 1.0 µs with a ±1 µs
  offset uncertainty, which is consistent with the 1.2 to 1.3 µs here.

### 21. A kernel launched after hipFileRead returns (2026-12-04)

Back on the kernel NVMe driver and hipFile. `vram-scope --launch-check` runs
nothing on the GPU during a read. When `hipFileRead` returns it launches a
kernel with one work-item per 64-byte line of the read; each loads its line
once and checks all 16 words. The host waits for the kernel before the next
read, so every read follows a quiet period, which is the case that fails
99.6% of the time for a kernel that is already running (Finding 7).

| Reads | Polled | Interrupts |
| --- | --- | --- |
| 4, 8, 16, 64 KiB interleaved | 0 of 300,000 | 0 of 300,000 |
| 4 KiB, uncached buffer, system-scope loads | 0 of 200,000 | 0 of 200,000 |
| 4 KiB, uncached buffer, plain loads | 0 of 100,000 | 0 of 100,000 |
| 4 KiB, plain `hipMalloc` buffer, plain loads | 0 of 100,000 | 0 of 100,000 |
| 4 KiB, fine-grained buffer | 0 of 100,000 | 0 of 100,000 |
| 4 KiB, 1 ms idle before each read | 0 of 5,000 | 0 of 5,000 |
| 4 KiB, 100 ms idle before each read | 0 of 300 | 0 of 300 |

- **No kernel launched after the return saw stale data: 0 of 1,610,600, and
  not one stale line.**
- **Why:** the launch is slow next to the hold. The kernel's first
  instruction runs at least 14.3 µs after the return (the minimum over all
  runs), 17 to 18 µs at the median, and 120 to 280 µs when the GPU has been
  idle for 1 to 100 ms. The launch call itself returns to the host in 1.6 µs.
- **Against that:** after a polled read 20 µs after the last, a kernel that
  is already running finds the data 1.9 µs after its first look at the
  median, 3.5 µs at 99.9% (800,000 reads).
- About 1 read in 4,000 of those took 10 to 24 µs. In every such case the
  watcher needed only one or two looks, so one of its own loads took that
  long; whether the data was also that late cannot be told from this. If
  data were really late by 17 to 24 µs at that rate, the launch test should
  have seen dozens of stale kernels in its 805,000 polled reads, and it saw
  none.
- So a launch after the return is safe in every case tried, by a margin of
  about 4 times at 99.9%. It is safe because of the time a launch takes, not
  because the launch waits for the data: nothing in these runs shows the
  launch itself releasing the hold, and a kernel that is already running and
  is told through host memory is still exposed.

### 22. The HDP's count of outstanding writes, timed against each read (2026-12-04)

`hdp-poll` reads `HDP_OUTSTANDING_REQ` from the CPU through the register BAR,
one read every 0.53 µs, and logs each change on the clock the read and line
times use (`hdp-timed.sh`, `hdp-merge.py`). The low byte counts writes in
flight; the read count stayed 0. The headers and the driver say nothing more
about the register. Polling did not move the time of the first data. Reads
through hipFile and the kernel NVMe driver, interrupt-driven, on the MTR.

After a 20 µs gap, medians in µs after the submit:

| Read | Count leaves 0 | Time at 9 | Count back to 0 | First data readable | Leaves 0 to first data |
| --- | --- | --- | --- | --- | --- |
| 4 KiB | 8.77 | 4.42 | 13.50 | 13.56 | 4.8 |
| 8 KiB | 8.74 | 2.74 | 11.52 | 13.59 | 4.9 |
| 16 KiB | 10.86 | 3.83 | 15.91 | 15.79 | 4.9 |
| 64 KiB | 11.08 | 4.40 | 32.50 | 15.92 | 4.8 |

- **The hold is visible in the HDP.** After a gap the count goes from 0 to 9
  within one or two polls and stays at 9 for 2.7–4.4 µs. 91–98% of reads
  reach 9, the rest 8.
- **First data is readable 4.8–4.9 µs after the count first rises**, at every
  size. That interval, not the time at 9, is the constant.
- **The count leaving 9 is not the release.** At 4 KiB and 64 KiB the data is
  readable 0.1 µs after the count leaves 9. At 8 KiB the count is back to 0
  a median 2.1 µs before any data is readable, and at 16 KiB it leaves 9
  1.1 µs before. So for part of the hold the writes are no longer counted
  by the HDP and are still not visible.
- **9 is a ceiling.** The count never exceeds 9, though a 4 KiB read is 16
  packets of 256 bytes and a 64 KiB read 256. Whether that is a queue of nine
  entries is an inference; no register states it.
- **Back to back there is no build-up.** In 86% of 4 KiB reads and 80% of
  8 KiB reads the poller never sees a count above 0; the rest peak at 1–4 for
  one poll. In 64 KiB reads the count returns to 0–4 once the hold ends,
  while data keeps arriving for another 21 µs.
- **The rare slow back-to-back reads are the same hold**: 1,402 of 150,000
  4 KiB reads reached 9, stayed a median 5.7 µs, and had their first data at
  17–19 µs instead of 8.9 µs.

### 23. A second kernel launched on another stream while the scrubber runs (2026-12-07)

`vram-scope --launch-scrub` (`launch-scrub.sh`, `launch-merge.py`): the
scrubber runs throughout on one stream; when hipFileRead returns, the CPU
launches a second kernel on another stream, one work-item per line of the
read, which logs the GPU time of its entry and of each look. Both kernels read
the GPU's clock, so they line up without a clock fix. `--fence` puts a fence
before each look; `--loads plain` uses ordinary loads.

What the kernels' memory operations are on gfx1201 (compiled and
disassembled, not assumed):

| Source | Instructions |
| --- | --- |
| System-scope relaxed atomic load (every load in our kernels) | `global_load scope:SCOPE_SYS` |
| The same with acquire ordering | the load, then `global_inv scope:SCOPE_SYS` |
| Agent-scope relaxed atomic load | `global_load scope:SCOPE_DEV` |
| `__threadfence_block()` | `global_inv scope:SCOPE_SE` |
| `__threadfence()` (agent scope) | `global_inv scope:SCOPE_DEV` |
| `__threadfence_system()` | `global_wb scope:SCOPE_SYS`, `global_inv scope:SCOPE_SYS` |

- No kernel of ours had a fence before this. HIP has no
  `__threadfence_agent()`; `__threadfence()` is the agent-scope fence.

Results, hipFile and the kernel NVMe driver on the MTR, 20 µs gap unless
noted:

| Run | Reads | Returned before the scrubber saw the data | Launched kernels with a stale line |
| --- | --- | --- | --- |
| 4 KiB polled (two runs) | 150,000 | 99.5% | 0 |
| 4 KiB polled, no gap | 100,000 | 99.6% | 0 |
| 8 KiB polled | 100,000 | 86.8% | 0 |
| 64 KiB polled | 30,000 | 0 | 0 |
| 4 KiB polled, lone after 1 ms | 5,000 | 98.9% | 0 |
| The same five, interrupt-driven | 335,000 | 0 | 0 |
| 4 KiB polled, fence block, agent, system | 300,000 | 99.5–99.6% | 0 |
| 4 KiB polled, plain loads, no fence and agent fence | 200,000 | 99.6–99.7% | 0 |
| 4 KiB polled, plain loads, default memory, no fence and agent fence | 200,000 | 99.6–99.7% | 0 |
| 4 KiB polled, plain loads, fine-grained memory | 100,000 | 99.6% | 0 |

- **No launched kernel saw stale data: 0 of 1,520,000**, with the hold active
  in almost every polled read.
- **Timeline of a polled 4 KiB read:** the scrubber sees the last line a
  median 0.89 µs after the return (1.36 µs at most); the launched kernel
  enters a median 12.2 µs after that (10.9 µs at 0.1%) and first looks
  2.9–3.5 µs after entering (1.0 µs with plain loads).
- **The fence makes no difference**, and neither do plain loads or the memory
  kind. The launched kernel is safe because it starts 14 µs after the return,
  not because of an acquire.
- No look was taken before the scrubber's window for that line opened, so the
  two kernels never disagreed.
- With the launch and its wait between reads, back-to-back reads are 20 µs
  apart and so are held as well.
- The scrubber itself stalls for 250–350 µs a few times per run; the windows
  of those samples are that wide.

## Not done

- VM with both devices passed through.
- WD kernel timeline and WD polling (only the MTR was traced and re-probed).
- John's full `run-all.sh`; I ran repros 09, 11 and 12 only.
- CPU pinning gave erratic results (19–592 stale per 100,000) that I did not
  chase.

## Changes made on snoc-think

- `libmount-dev` installed (needed to build hipFile).
- `/dev/nvme2n1` (MTR) imaged to `~/vramscope/nvme2n1.pre-vramscope.img`
  (14,434,115,584 bytes, verified against the device), then formatted ext4
  and mounted at `/mnt/mtr`. Its previous contents differed from the
  30 November images in `~/fio-dmabuf`. Restore with
  `sudo umount /mnt/mtr && sudo dd if=~/vramscope/nvme2n1.pre-vramscope.img of=/dev/nvme2n1 bs=1M oflag=direct`.
- `/mnt/kv-nvme/vramscope` created for the WD test files.
- ASPM policy switched to `performance` for two test passes and is back at
  `default`.
- `nvme.poll_queues` set to 4 at run time and the MTR controller unbound and
  rebound, so it now has 4 poll queues (32/0/4). Gone after a reboot.
- `/usr/src/amdgpu-7.2.3-poll` added: a copy of the DKMS source with the
  polling patch, built with `dkms build` but not installed.
- The running `amdgpu` is that patched build (`rmmod` then `insmod`), with
  `ais_hipri` set to N, which is the stock read path. A reboot, or
  `sudo rmmod amdgpu && sudo modprobe amdgpu`, brings the stock module back.
- hsa-snoop rebuilt from the current source with Prometheus on and installed
  as `/usr/local/bin/hsa-snoop`; the old binary is kept as
  `/usr/local/bin/hsa-snoop.2026-08-11`.
- snoc-think was rebooted on 2026-12-03 after the HDP-flush test (Finding 14)
  lost the GPU from the bus. Since the reboot: `nvme.poll_queues=4` set and
  the MTR controller rebound again, the patched `amdgpu` loaded again by
  `rmmod`/`insmod` with `ais_hipri` at N, ASPM policy back at `default`.
- 2026-12-04: the MTR was bound to `vfio-pci` for Findings 19 and 20 and its
  file system overwritten; it is back on the kernel NVMe driver, formatted
  ext4 and mounted at `/mnt/mtr` with 4 poll queues. ASPM policy is
  `performance`.
- The MTR drive came back from the reboot with its pre-test contents
  (identical to the backup image); it is DRAM backed and the reboot was not
  a safe power-down. Formatted ext4 again and mounted at `/mnt/mtr`; the
  mount is not in fstab.

## Where things are

- This directory:
  - The tool: `vram-scope.cpp`, with the user-space NVMe driver `unvme.h`
    (Finding 19) and `repro-common.h`, which is John Tyler's, taken unchanged
    from `users/john00003/hipfile-visibility-minimal-repros` (4487b2ceebc).
  - `unvme-dram.cpp` (Finding 20), `unvme/maptest.c`, `clockprobe.cpp`,
    `syncprobe.cpp`.
  - Run scripts: `build-scope.sh`, `run-traced.sh` with `nvme-trace.bt`,
    `gapsweep.sh`, `matrix.sh`, `sizes.sh`, `sizes-traced.sh`, `rep.sh`,
    `cgtest.sh`, `oneshot.sh`, `unvme-run.sh`, `unvme/to-vfio.sh`,
    `launch-check.sh` (Finding 21), `hdp-reg.sh`, `hdp-try.sh` (Finding 18),
    `setup-host.sh` (run after a reboot of snoc-think).
  - Analysis: `scope-merge.py`, `shot-merge.py`, `order-stats.py`,
    `late-dump.py`, `late-period.py`, `late-shape.py`, `make-timelines.py`,
    and its output `timelines.html` and `timelines.png`.
  - `kfd-ais-polled-read.patch`: the amdgpu polling patch of Finding 7.
  - The scripts assume the layout on snoc-think: this directory's sources in
    `~/vramscope/hipfile/visibility-repros/`, the scripts in `~/vramscope/`.
  - Not in the repository: the per-read CSVs (120 MB), kept in
    `~/Projects/vram-scope/data/` on the machine the work was driven from.
- On `snoc-think:~/vramscope/`: the same files, plus the builds: `bin/` (vram-scope
  and John's repros), `hipfile-build/`, `hsa-snoop-build/`, `poll-mod/`.
- Typical runs, with `LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib`:
  - `bin/vram-scope --iterations 100000 /mnt/mtr/vs`
  - `bin/vram-scope --iterations 100000 --flag-watcher --no-scrub /mnt/mtr/vs`
  - `bin/vram-scope --iterations 50000 --gap-us 20 --flag-watcher --no-scrub /mnt/mtr/vs`
  - `bash run-traced.sh 2 /tmp/out --iterations 50000 /mnt/mtr/vs`
  - `bash gapsweep.sh /mnt/kv-nvme/vramscope WD`
  - `MODES=Y EXTRA=--idle-spin bash oneshot.sh /tmp/os spin100 100 1 300 4096,8192,16384,32768,65536`
  - `bash unvme/to-vfio.sh vfio; bash unvme-run.sh out/u gap20-vram 4096 60000 --cq vram --gap-us 20`
  - Polling on or off: `echo Y | sudo tee /sys/module/amdgpu/parameters/ais_hipri`
