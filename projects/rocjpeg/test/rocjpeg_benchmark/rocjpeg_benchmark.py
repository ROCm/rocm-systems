#!/usr/bin/env python3

import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import json
import argparse
from datetime import datetime
from decimal import Decimal
import csv
try:
    import ctypes
    # prctl, to have Linux stop the engine busy sampler if this script dies (see stop_with_parent)
    _prctl = ctypes.CDLL(None, use_errno=True).prctl
except Exception:
    _prctl = None

# ── Helpers ───────────────────────────────────────────────────────────────────

def is_resolution_dir(name):
    # Resolution folders follow the pattern <width>_<height> (e.g. 1920_1080)
    return bool(re.match(r'^\d+_\d+$', name))

def detect_path_mode(path):
    """
    Inspects the given path and returns one of four modes:
      'single'   - path points to a single .jpg file
      'category' - path is a folder whose subdirs are resolution folders (e.g. jpeg_images/<category>)
      'parent'   - path is a folder whose subdirs are category folders, each containing resolution folders (e.g. jpeg_images/)
      'flat'     - path is a folder with arbitrary images or subfolders, no resolution structure (e.g. jpeg_images/foo)
    """
    if os.path.isfile(path):
        return 'single'
    subdirs = [d for d in os.listdir(path) if os.path.isdir(os.path.join(path, d))]
    if any(is_resolution_dir(d) for d in subdirs):
        return 'category'
    if any(
        is_resolution_dir(sub)
        for d in subdirs
        for sub in os.listdir(os.path.join(path, d))
        if os.path.isdir(os.path.join(path, d, sub))
    ):
        return 'parent'
    return 'flat'

# ── Image preparation ─────────────────────────────────────────────────────────

def copy_images(images_path, num_images, benchmark_mode):
    """
    Copies images from images_path into ~/jpeg_images/, expanding each image
    to num_images copies so the benchmark has enough data to work with.
    Handles four input layouts: single file, flat folder, category folder,
    and parent folder containing multiple categories.
    """
    home_dir = os.path.expanduser('~')
    dst_base = os.path.join(home_dir, 'jpeg_images')
    mode = detect_path_mode(images_path)
    resolutions = ['1920_1080', '3840_2160'] if benchmark_mode == 0 else \
                  ['640_480', '800_600', '1920_1080', '3840_2160', '3991_2661', '7680_4320', '16384_16384']

    if mode == 'single':
        # Create ~/jpeg_images/<image_stem>/ and fill it with num_images copies of the file
        base_name = os.path.splitext(os.path.basename(images_path))[0]
        dst_dir = os.path.join(dst_base, base_name)
        existing = len([f for f in os.listdir(dst_dir) if f.endswith('.jpg')]) if os.path.exists(dst_dir) else 0
        if existing >= num_images:
            print(f"Skipping copy: {dst_dir} already has {existing} images.")
            return
        os.makedirs(dst_dir, exist_ok=True)
        print(f"Copying single image {images_path} to {dst_dir} ({num_images} times)")
        for i in range(num_images):
            shutil.copy(images_path, os.path.join(dst_dir, f'{base_name}_{i}.jpg'))
        return

    if mode == 'flat':
        # Copy the source folder into ~/jpeg_images/<folder_name>/ then duplicate
        # each image so the total per-image count reaches num_images
        folder_name = os.path.basename(images_path.rstrip('/'))
        dst_dir = os.path.join(dst_base, folder_name)
        src_images = [f for f in os.listdir(images_path) if f.endswith('.jpg')]
        expected = len(src_images) * num_images
        existing = len([f for f in os.listdir(dst_dir) if f.endswith('.jpg')]) if os.path.exists(dst_dir) else 0
        if existing >= expected:
            print(f"Skipping copy: {dst_dir} already has {existing} images.")
            return
        os.makedirs(dst_dir, exist_ok=True)
        print(f"Copying flat images from {images_path} to {dst_dir}")
        # Copy originals first
        for img in src_images:
            shutil.copy(os.path.join(images_path, img), os.path.join(dst_dir, img))
        # Add num_images - 1 duplicates per image (original already counts as 1)
        for img in src_images:
            base_stem = os.path.splitext(img)[0]
            src_img = os.path.join(images_path, img)
            for i in range(num_images - 1):
                shutil.copy(src_img, os.path.join(dst_dir, f'{base_stem}_{i}.jpg'))
        return

    # parent mode: iterate each category subdir; category mode: treat images_path itself as the category
    if mode == 'parent':
        categories = [d for d in os.listdir(images_path) if os.path.isdir(os.path.join(images_path, d))]
    else:  # category
        categories = [None]  # None sentinel means images_path itself is the category dir

    for category in categories:
        src_cat_dir = os.path.join(images_path, category) if category else images_path
        dst_cat_dir = os.path.join(dst_base, category if category else os.path.basename(images_path.rstrip(os.sep)))

        for resolution in resolutions:
            src_dir = os.path.join(src_cat_dir, resolution)
            dst_dir = os.path.join(dst_cat_dir, resolution)
            if not os.path.exists(src_dir):
                continue
            src_images = [f for f in os.listdir(src_dir) if f.endswith('.jpg')]
            expected = len(src_images) * num_images
            existing = len([f for f in os.listdir(dst_dir) if f.endswith('.jpg')]) if os.path.exists(dst_dir) else 0
            if existing >= expected:
                print(f"Skipping copy: {dst_dir} already has {existing} images.")
                continue
            os.makedirs(dst_dir, exist_ok=True)
            print(f"Copying images from {src_dir} to {dst_dir}")
            # Copy originals first
            for img in src_images:
                shutil.copy(os.path.join(src_dir, img), os.path.join(dst_dir, img))
            # Add num_images - 1 duplicates per source image (original counts as 1)
            for img in src_images:
                base_stem = os.path.splitext(img)[0]
                src_img = os.path.join(src_dir, img)
                for i in range(num_images - 1):
                    shutil.copy(src_img, os.path.join(dst_dir, f'{base_stem}_{i}.jpg'))

# ── Build ─────────────────────────────────────────────────────────────────────

def build_jpegdecodeperf(rocm_path):
    """
    Builds the jpegdecodeperf sample app from source using cmake and make.
    Skips the build if the binary already exists in ~/jpegdecodeperf-test/.
    If the directory exists but the binary is missing, it is wiped first to
    ensure a clean build.
    """
    home_dir = os.path.expanduser('~')
    build_dir = os.path.join(home_dir, 'jpegdecodeperf-test')
    if os.path.exists(build_dir) and os.path.exists(os.path.join(build_dir, 'jpegdecodeperf')):
        print("jpegdecodeperf is already built.")
    else:
        # Clean any stale build artifacts before starting fresh
        if os.path.exists(build_dir):
            shutil.rmtree(build_dir)
        os.makedirs(build_dir)
        cmake_source = os.path.join(rocm_path, 'share/rocjpeg/samples/jpegDecodePerf/')
        env = {**os.environ, 'ROCM_PATH': rocm_path}
        subprocess.run(['cmake', cmake_source], check=True, env=env, cwd=build_dir)
        subprocess.run(['make', '-j8'], check=True, env=env, cwd=build_dir)

# ── JPEG and VCN engine busy ──────────────────────────────────────────────────

# sample-vcn-engine-busy.py is installed in share/rocjpeg/test/vcn_engine_busy, next to this script's folder, and sits in
# the same place in the source tree
SAMPLER_SCRIPT = os.path.join(os.path.dirname(os.path.dirname(os.path.realpath(__file__))),
                              'vcn_engine_busy', 'sample-vcn-engine-busy.py')

# Result columns filled from the sampler's summary of the run whose metrics are kept
BUSY_FIELDS = [
    'JPEG Cores Engaged', 'JPEG Mean Busy (%)', 'JPEG Mean Busy of Engaged Cores (%)', 'JPEG Peak Busy (%)',
    'VCNs Reached by JPEG', 'VCN Mean Busy (%)', 'Busy Samples'
]

# A run with fewer samples than this in the sampler's steady window gets a warning that its busy values are unreliable
MIN_BUSY_SAMPLES = 5

def stop_with_parent(parent):
    """
    Runs in the sampler's process before it starts (preexec_fn), parent being the PID of this script. Linux then sends
    the sampler SIGTERM if this script dies without stopping it, e.g. when it is killed, and the sampler writes its
    summary and exits instead of sampling until it is killed itself. Best effort: without prctl the sampler is still
    stopped by every normal exit.
    """
    if _prctl is not None:
        _prctl(1, int(signal.SIGTERM))  # PR_SET_PDEATHSIG
    if os.getppid() != parent:
        # This script died before prctl ran, so no signal will come: exit before the sampler starts
        os._exit(1)

class EngineBusy:
    """
    Samples the JPEG and VCN engine busy with sample-vcn-engine-busy.py while jpegdecodeperf decodes, and keeps the
    sampler's CSV, summaries and log for each run in out_dir. Sampling covers the decode loop only: it starts when
    jpegdecodeperf prints "Decoding started" and stops when it prints "Total decoded images", so the setup and
    teardown of the app are left out.
    """
    def __init__(self, rocm_path, device_id, out_dir):
        self.rocm_path = rocm_path
        self.smi = os.path.join(os.path.expanduser(rocm_path), 'bin', 'amd-smi')
        self.device_id = device_id
        self.out_dir = out_dir
        self.gpus_by_pci = None  # {(PCI domain, bus): [amd-smi GPU index, ...]}, read from amd-smi list on first use
        self.warned = set()

    def warn_once(self, message):
        if message not in self.warned:
            self.warned.add(message)
            print(f"warning: {message}")

    def smi_gpus(self):
        """{(PCI domain, bus): [amd-smi GPU index, ...]} from the GPU and BDF lines of amd-smi list."""
        if self.gpus_by_pci is None:
            self.gpus_by_pci = {}
            try:
                text = subprocess.run([self.smi, 'list'], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                      universal_newlines=True, timeout=60).stdout
            except Exception:
                text = ''
            gpu = None
            for line in text.splitlines():
                m = re.match(r'\s*GPU:\s*(\d+)\s*$', line)
                if m:
                    gpu = m.group(1)
                    continue
                # BDF: 0000:83:00.0 -> domain 0, bus 0x83 (a BDF without a domain is in domain 0)
                m = re.match(r'\s*BDF:\s*(?:([0-9a-fA-F]+):)?([0-9a-fA-F]+):[0-9a-fA-F]+\.[0-9a-fA-F]+\s*$', line)
                if m and gpu is not None:
                    pci = (int(m.group(1) or '0', 16), int(m.group(2), 16))
                    self.gpus_by_pci.setdefault(pci, []).append(gpu)
                    gpu = None
        return self.gpus_by_pci

    def smi_gpu(self, pci):
        """
        The amd-smi index of the GPU that jpegdecodeperf decodes on, found by the (PCI domain, bus) in its "Using GPU
        device" line (None if it printed none). HIP device ids and amd-smi indices can differ, e.g. with
        HIP_VISIBLE_DEVICES set, so -d is used only when that matches no single amd-smi GPU.
        """
        if pci is not None:
            gpus = self.smi_gpus().get(pci, [])
            where = f"PCI bus {pci[0]:04x}:{pci[1]:02x}, the bus of GPU device {self.device_id}"
            if len(gpus) == 1:
                return gpus[0]
            if str(self.device_id) in gpus:
                # Several amd-smi GPUs on the bus, e.g. the partitions of one GPU: -d is one of them
                return str(self.device_id)
            if gpus:
                self.warn_once(f"amd-smi GPUs {', '.join(gpus)} are all on {where}; sampling amd-smi GPU {gpus[0]}")
                return gpus[0]
            self.warn_once(f"no amd-smi GPU is on {where}; sampling amd-smi GPU {self.device_id}")
        else:
            self.warn_once(f"jpegdecodeperf did not print the PCI bus of GPU device {self.device_id}; sampling amd-smi "
                           f"GPU {self.device_id}")
        return str(self.device_id)

    def start(self, name, pci):
        """Starts the sampler on the GPU at pci (PCI domain, bus), writing <out_dir>/<name>.csv. Returns a BusyRun."""
        os.makedirs(self.out_dir, exist_ok=True)
        csv_path = os.path.join(self.out_dir, name + '.csv')
        pidfile = csv_path + '.pid'
        for stale in (pidfile, csv_path + '.summary.json'):
            if os.path.exists(stale):
                os.remove(stale)
        log = open(csv_path + '.log', 'w')
        cmd = [sys.executable, SAMPLER_SCRIPT, '--rocm-path', self.rocm_path, '--gpu', self.smi_gpu(pci),
               '--out', csv_path, '--pidfile', pidfile]
        parent = os.getpid()
        try:
            proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                    preexec_fn=lambda: stop_with_parent(parent))
        except Exception:
            log.close()
            raise
        # The sampler handles SIGTERM once it has written its PID. Wait for that, so that stop() cannot kill it before
        # it writes its summary.
        deadline = time.time() + 30
        while not os.path.exists(pidfile) and proc.poll() is None and time.time() < deadline:
            time.sleep(0.01)
        return BusyRun(proc, csv_path, log, pidfile)

class BusyRun:
    """One sampler process, started by EngineBusy.start."""
    def __init__(self, proc, csv_path, log, pidfile):
        self.proc = proc
        self.csv_path = csv_path
        self.log = log
        self.pidfile = pidfile
        self.stopped = False

    def stop(self):
        """Sends the sampler SIGTERM and waits for it to write its summary and exit. Safe to call more than once."""
        if self.stopped:
            return
        self.stopped = True
        try:
            if self.proc.poll() is None:
                self.proc.send_signal(signal.SIGTERM)
            try:
                # It ends after the amd-smi call in progress, which times out after 10 s
                self.proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        finally:
            self.log.close()
            if os.path.exists(self.pidfile):
                os.remove(self.pidfile)

    def output(self):
        """What the sampler printed: its summary, and any warning or error."""
        try:
            with open(self.csv_path + '.log') as f:
                return f.read().strip()
        except OSError:
            return ''

    def summary(self):
        """The sampler's <csv>.summary.json as a dict, or None if it wrote none, e.g. because it failed to start."""
        try:
            with open(self.csv_path + '.summary.json') as f:
                return json.load(f)
        except (OSError, ValueError):
            return None

def busy_columns(summary):
    """
    The BUSY_FIELDS values for a run from its sampler summary (see json_summary in sample-vcn-engine-busy.py). The
    JPEG values cover every JPEG row amd-smi reported (one per XCP partition, if it lists several). A value that the
    GPU does not report is N/A: Navi has no JPEG_BUSY, and its VCN_BUSY includes JPEG decoding.
    """
    na = 'N/A'
    if not summary:
        return [na] * len(BUSY_FIELDS)
    if not summary.get('samples'):
        return [na] * (len(BUSY_FIELDS) - 1) + [0]
    groups = summary.get('groups', [])
    jpeg = [g for g in groups if g['block'] == 'JPEG']
    vcn = [g for g in groups if g['block'] == 'VCN']
    columns = [na] * 5
    if jpeg:
        engines = sum(g['engines'] for g in jpeg)
        engaged = sum(g['engaged'] for g in jpeg)
        mean_busy = sum(g['mean_busy'] * g['engines'] for g in jpeg) / engines
        mean_engaged = sum(g['mean_busy_engaged'] * g['engaged'] for g in jpeg) / engaged if engaged else 0.0
        peak = max(g['peak'] for g in jpeg)
        # The VCNs whose JPEG cores were engaged, e.g. "2 of 4 (0,1)", for each row folded into per-VCN slices
        reached = []
        for g in jpeg:
            if g.get('vcns'):
                text = '%d of %d (%s)' % (len(g['vcns_reached']), len(g['vcns']),
                                          ','.join(str(v) for v in g['vcns_reached']) or 'none')
                reached.append(text if g['xcp'] is None or len(jpeg) == 1 else 'XCP_%d: %s' % (g['xcp'], text))
        columns = [f'{engaged}/{engines}', round(mean_busy, 1), round(mean_engaged, 1), round(peak, 1),
                   '; '.join(reached) or na]
    vcn_engines = sum(g['engines'] for g in vcn)
    vcn_busy = round(sum(g['mean_busy'] * g['engines'] for g in vcn) / vcn_engines, 1) if vcn_engines else na
    return columns + [vcn_busy, summary.get('steady_samples', 0)]

def decode(cmd, env, busy, name):
    """
    Runs jpegdecodeperf with cmd and, with busy (an EngineBusy), samples the engine busy during its decode loop into
    <name>.csv. Returns (returncode, stdout, stderr, sampler), sampler being the BusyRun, or None if it did not start.
    """
    run = None
    pci = None
    lines = []
    # stderr goes to a file, so that a full pipe cannot block the app while stdout is read line by line
    with tempfile.TemporaryFile(mode='w+') as err:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err, universal_newlines=True, env=env)
        try:
            for line in proc.stdout:
                lines.append(line)
                if busy is None:
                    continue
                # e.g. "Using GPU device 0: AMD Instinct MI350X[gfx950:sramecc+:xnack-] on PCI bus 83:00.0", printed as
                # <bus>:<domain>.<device>
                m = re.match(r'Using GPU device \d+: .* on PCI bus ([0-9a-fA-F]+):([0-9a-fA-F]+)\.', line)
                if m:
                    pci = (int(m.group(2), 16), int(m.group(1), 16))
                elif line.startswith('Decoding started') and run is None:
                    run = busy.start(name, pci)
                elif line.startswith('Total decoded images') and run is not None:
                    run.stop()
            proc.wait()
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            proc.stdout.close()
            if run is not None:
                run.stop()
        err.seek(0)
        stderr = err.read()
    return proc.returncode, ''.join(lines), stderr, run

# ── Benchmark execution ───────────────────────────────────────────────────────

def run_one(dir_path, batch_size, num_threads, device_id, rocm_path, output_format=None, crop=None, output_path=None, num_iterations=1, busy=None, name=None):
    """
    Runs jpegdecodeperf on dir_path three times and returns the metrics from
    the best run (highest IPS). Each run decodes every image num_iterations
    times (jpegdecodeperf -n). Parsed from app stdout:
      Images/Sec, Mpixels/Sec, Average processing time per image,
      Total wall time (converted to seconds), Total decoded images.
    With busy (an EngineBusy), each run's engine busy is sampled into
    <name>_run<N>.csv, and the BUSY_FIELDS values of the best run are
    returned as well; without it, that list is empty.
    """
    home_dir = os.path.expanduser('~')
    exe = os.path.join(home_dir, 'jpegdecodeperf-test/jpegdecodeperf')
    env = {**os.environ, 'ROCM_PATH': rocm_path}
    best_ips, best_mps, best_proc_time, best_wall_time, total_images = 0, 0, 0, 0, 0
    best_busy = [] if busy is None else busy_columns(None)
    best_summary = None

    base_cmd = [exe, '-i', dir_path, '-b', str(batch_size), '-t', str(num_threads), '-d', str(device_id)]
    if num_iterations > 1:
        # Passed only when above the app's default of 1, so the command is unchanged without --num_iterations
        base_cmd += ['-n', str(num_iterations)]
    if output_format:
        base_cmd += ['-fmt', output_format]
    if crop:
        base_cmd += ['-crop', crop]
    if output_path:
        base_cmd += ['-o', output_path]

    for run_index in range(3):
        print(f"Decoding images in {dir_path}")
        returncode, stdout, stderr, sampler = decode(base_cmd, env, busy, f'{name}_run{run_index + 1}')
        if returncode != 0:
            print(stderr)
            raise RuntimeError(
                f"jpegdecodeperf failed (exit {returncode}) on {dir_path}"
            )
        print(stdout)
        if sampler is not None:
            # The sampler's summary, or why it has none
            print(sampler.output())
        # jpegdecodeperf answers an option it rejects (e.g. -t above its limit, or a -crop without four values)
        # with its help text and exit status 0. Every run that gets past its options prints this line.
        started = re.search(r'^Decoding started with .*$', stdout, re.MULTILINE)
        if not started:
            message = (f"jpegdecodeperf printed its help text instead of decoding {dir_path}, so it rejected one of "
                       f"the options in: {' '.join(base_cmd)}")
            if num_iterations > 1 or num_threads > 32:
                # Builds before rocJPEG 1.7.0 reject -n, and builds before 1.14.0 reject more than 32 threads
                message += (f". If those options are valid, {exe} may predate rocJPEG 1.14.0, which added -n and "
                            f"up to 64 threads: delete {os.path.dirname(exe)} to rebuild it from {rocm_path}, "
                            f"which must have rocJPEG 1.14.0 or later.")
            raise RuntimeError(message)
        # Builds that honor -n report the iteration count in that line, e.g. "Decoding started with 1 threads,
        # 4 iteration(s) over the image set". jpegdecodeperf from rocJPEG 1.7.0 to 1.13 accepts -n but decodes
        # each image only once, and its line has no count.
        if num_iterations > 1 and not re.search(rf'\b{num_iterations} iteration\(s\)', started.group(0)):
            raise RuntimeError(
                f"{exe} did not decode the images {num_iterations} times (-n {num_iterations}), so it was "
                f"built from a rocJPEG older than 1.14.0 (it printed \"{started.group(0)}\"). Delete "
                f"{os.path.dirname(exe)} to rebuild it from {rocm_path}, which must have rocJPEG 1.14.0 or "
                f"later for --num_iterations."
            )

        ips, mps, proc_time, wall_time, images = 0, 0, 0, 0, 0
        for line in stdout.split('\n'):
            if 'Images/Sec' in line:
                ips = float(line.split(':')[-1].strip())
            if 'Mpixels/Sec' in line:
                mps = float(line.split(':')[-1].strip())
            if 'Average processing time per image' in line:
                proc_time = float(line.split(':')[-1].strip())
            if 'Total wall time' in line:
                # Printed in sec, min, or hours, depending on the length of the run. Decimal keeps the converted
                # value as short as the printed one: 59.9999 min is 3599.994, not 3599.9939999999997.
                scale = 3600 if '(hours)' in line else 60 if '(min)' in line else 1
                wall_time = float(Decimal(line.split(':')[-1].strip()) * scale)
            if 'Total decoded images' in line:
                # Every decode counts: each image once per iteration, without the images the app skipped
                images = int(line.split(':')[-1].strip())

        # Keep only the metrics from the best-performing run
        if ips > best_ips:
            best_ips = ips
            best_mps = mps
            best_proc_time = proc_time
            best_wall_time = wall_time
            total_images = images
            if busy is not None:
                best_summary = sampler.summary() if sampler is not None else None
                best_busy = busy_columns(best_summary)

    if busy is not None and best_ips > 0:
        samples = best_busy[-1]
        if samples == 'N/A':
            print(f"warning: no engine busy summary for the best run on {dir_path}; see the sampler output above")
        elif samples == 0:
            # e.g. amd-smi failed on every sample, which decoding for longer does not help
            print(f"warning: no engine busy for the best run on {dir_path}: "
                  f"{best_summary.get('error', 'no samples collected')}")
        elif samples < MIN_BUSY_SAMPLES:
            print(f"warning: the engine busy of the best run on {dir_path} rests on {samples} sample(s); decode "
                  f"for longer, e.g. with a higher -iter/--num_iterations, for reliable values")

    return best_ips, best_mps, best_proc_time, best_wall_time, total_images, best_busy

def run_benchmark(images_path, batch_size, num_threads, num_images, device_id, benchmark_mode, rocm_path, direct=False, output_format=None, crop=None, output_path=None, num_iterations=1, busy=None):
    """
    Drives run_one() across all relevant directories and collects results for
    every category/resolution combination.
    When direct=True (i.e. -n 1), images_path is passed straight to the app
    without any remapping to ~/jpeg_images/.
    The number of images in each result is the number of images jpegdecodeperf
    decoded, which counts each image once per iteration.
    With busy (an EngineBusy), each result ends with the BUSY_FIELDS values.
    """
    home_dir = os.path.expanduser('~')
    dst_base = os.path.join(home_dir, 'jpeg_images')
    mode = detect_path_mode(images_path)
    resolutions = ['1920_1080', '3840_2160'] if benchmark_mode == 0 else \
                  ['640_480', '800_600', '1920_1080', '3840_2160', '3991_2661', '7680_4320', '16384_16384']
    results = []
    decode_type = output_format if output_format else 'native'

    if mode == 'parent':
        # Benchmark every category found under the parent folder
        categories = sorted(d for d in os.listdir(images_path) if os.path.isdir(os.path.join(images_path, d)))
        for category in categories:
            cat_dir = os.path.join(images_path, category) if direct else os.path.join(dst_base, category)
            for resolution in resolutions:
                dir_path = os.path.join(cat_dir, resolution)
                if not os.path.exists(dir_path):
                    continue
                ips, mps, proc_time, wall_time, total, busy_values = run_one(dir_path, batch_size, num_threads, device_id, rocm_path, output_format, crop, output_path, num_iterations, busy, f'{category}_{resolution}')
                results.append([category, decode_type, resolution.replace('_', 'x'), total, proc_time, ips, mps, wall_time] + busy_values)

    elif mode == 'category':
        # Benchmark each resolution subfolder within the single category
        category = os.path.basename(images_path.rstrip('/'))
        cat_dir = images_path if direct else os.path.join(dst_base, category)
        for resolution in resolutions:
            dir_path = os.path.join(cat_dir, resolution)
            if not os.path.exists(dir_path):
                continue
            ips, mps, proc_time, wall_time, total, busy_values = run_one(dir_path, batch_size, num_threads, device_id, rocm_path, output_format, crop, output_path, num_iterations, busy, f'{category}_{resolution}')
            results.append([category, decode_type, resolution.replace('_', 'x'), total, proc_time, ips, mps, wall_time] + busy_values)

    else:  # flat or single — benchmark the whole folder, or the single file, as one unit
        label = os.path.splitext(os.path.basename(images_path))[0] if mode == 'single' \
                else os.path.basename(images_path.rstrip('/'))
        if direct:
            # Use images_path directly: jpegdecodeperf takes a single file as well as a folder
            dir_path = images_path if mode == 'single' else images_path.rstrip('/')
        else:
            dir_path = os.path.join(dst_base, label)
        ips, mps, proc_time, wall_time, total, busy_values = run_one(dir_path, batch_size, num_threads, device_id, rocm_path, output_format, crop, output_path, num_iterations, busy, label)
        results.append([label, decode_type, 'mixed', total, proc_time, ips, mps, wall_time] + busy_values)

    return results

# ── Results persistence ───────────────────────────────────────────────────────

def results_path(timestamp, batch_size, num_threads, device_id, num_iterations=1):
    """
    The path of the timestamped results CSV inside
    ~/jpeg_decoding_benchmark_results/, without its .csv extension. The
    engine busy files go in the folder of the same name with _engine_busy
    appended. The name records num_iterations only when it is above 1, so it
    is unchanged without --num_iterations.
    """
    results_dir = os.path.join(os.path.expanduser('~'), 'jpeg_decoding_benchmark_results')
    iterations_suffix = f'_num_iterations_{num_iterations}' if num_iterations > 1 else ''
    return os.path.join(
        results_dir,
        f'benchmark_results_{timestamp}_batch_size_{batch_size}_num_threads_{num_threads}_device_id_{device_id}{iterations_suffix}'
    )

def save_results(results, csv_filename, busy=False):
    """
    Writes benchmark results to csv_filename, creating its directory on first
    run. With busy, each result ends with the BUSY_FIELDS columns.
    """
    os.makedirs(os.path.dirname(csv_filename), exist_ok=True)
    with open(csv_filename, 'w', newline='') as csvfile:
        fieldnames = [
            'Image Category', 'Decode Type', 'Resolution', 'Number of Images',
            'Processing Time Per Image (ms)', 'Images Per Second (IPS)',
            'MPixels/sec', 'Total Wall Time (sec)'
        ] + (BUSY_FIELDS if busy else [])
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            writer.writerow(dict(zip(fieldnames, result)))

# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='Benchmark JPEG decoding using AMD ROCm rocJPEG APIs.')
    parser.add_argument('--rocm_path', type=str, required=True,
                        help='Path to the ROCm installation (e.g. /opt/rocm)')
    parser.add_argument('-i', '--images_path', type=str, required=True,
                        help='Path to images to benchmark. Can be a single .jpg file, a category folder of '
                             '<width>_<height> resolution folders, a parent folder of category folders, or a flat '
                             'folder of images')
    parser.add_argument('-n', '--num_images', type=int, default=1,
                        help='Number of images per source image to copy into the benchmark folder (default: 1)')
    parser.add_argument('-iter', '--num_iterations', type=int, default=1,
                        help='Number of times jpegdecodeperf decodes each image in a run, passed as its -n option. '
                             'Lengthens runs without copying images. Requires rocJPEG 1.14.0 or later (default: 1)')
    parser.add_argument('-b', '--batch_size', type=int, default=32,
                        help='Batch size for benchmarking (default: 32)')
    parser.add_argument('-t', '--num_threads', type=int, default=1,
                        help='Number of threads for benchmarking (default: 1)')
    parser.add_argument('-d', '--device_id', type=int, default=0,
                        help='Device id for the GPU for benchmarking (default: 0)')
    parser.add_argument('-m', '--benchmark_mode', type=int, default=0,
                        help='Benchmark mode: 0 for light (2 resolutions), 1 for full (7 resolutions) (default: 0)')
    parser.add_argument('-fmt', '--output_format', type=str, default=None,
                        choices=['native', 'yuv_planar', 'y', 'rgb', 'rgb_planar'],
                        help='rocJPEG output format for decoding: native, yuv_planar, y, rgb, rgb_planar (default: native)')
    parser.add_argument('-crop', '--crop', type=str, default=None,
                        help='Crop rectangle for output in comma-separated format: left,top,right,bottom. Images '
                             'that it does not fit in are decoded in full (optional)')
    parser.add_argument('-o', '--output_path', type=str, default=None,
                        help='Existing directory to write the decoded images to (optional)')
    parser.add_argument('--no_engine_busy', action='store_true',
                        help='Do not sample the JPEG and VCN engine busy with sample-vcn-engine-busy.py during each '
                             'decode, and leave the engine busy columns out of the results (optional)')
    args = parser.parse_args()
    if not os.path.exists(args.images_path):
        # Checked before copying images or building jpegdecodeperf
        parser.error(f'-i/--images_path {args.images_path} does not exist')
    if args.output_path and not os.path.isdir(args.output_path):
        # jpegdecodeperf saves each image in this directory, and saves nothing, without an error, if it is missing
        parser.error(f'-o/--output_path {args.output_path} is not an existing directory')
    if args.num_iterations < 1:
        # Checked here because run_one passes -n only when it is above 1, so a smaller value would silently run
        # one iteration
        parser.error('-iter/--num_iterations must be at least 1')

    # The name of the results CSV and of the engine busy folder next to it, which is filled during the benchmark
    base_path = results_path(datetime.now().strftime('%Y%m%d_%H%M%S'), args.batch_size, args.num_threads,
                             args.device_id, args.num_iterations)
    busy = None
    if not args.no_engine_busy:
        # Checked before copying images or building jpegdecodeperf, rather than failing in the first run
        if not os.path.isfile(SAMPLER_SCRIPT):
            parser.error(f'{SAMPLER_SCRIPT}, which samples the engine busy, does not exist; pass --no_engine_busy to '
                         f'benchmark without it')
        busy = EngineBusy(args.rocm_path, args.device_id, base_path + '_engine_busy')
        if not (os.path.isfile(busy.smi) and os.access(busy.smi, os.X_OK)):
            parser.error(f'{busy.smi}, which the engine busy is sampled with, is not found or not executable; pass '
                         f'--no_engine_busy to benchmark without it')
        # Read the amd-smi GPUs now, so that reading them does not delay the start of sampling in the first decode
        busy.smi_gpus()

    if args.num_images == 1:
        # Skip copying entirely and benchmark the source images_path directly
        print("num_images=1: running benchmark directly on --images_path, skipping copy.")
        direct = True
    else:
        copy_images(args.images_path, args.num_images, args.benchmark_mode)
        direct = False
    build_jpegdecodeperf(args.rocm_path)
    results = run_benchmark(args.images_path, args.batch_size, args.num_threads, args.num_images, args.device_id, args.benchmark_mode, args.rocm_path, direct=direct, output_format=args.output_format, crop=args.crop, output_path=args.output_path, num_iterations=args.num_iterations, busy=busy)
    csv_path = base_path + '.csv'
    save_results(results, csv_path, busy is not None)
    print(f"Results saved to: {csv_path}")
    if busy is not None and os.path.isdir(busy.out_dir):
        print(f"Engine busy samples and summaries of each run saved to: {busy.out_dir}")
    print("Benchmarking completed!")

if __name__ == '__main__':
    main()
