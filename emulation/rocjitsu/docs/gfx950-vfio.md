# Run a gfx950 guest with local peers

This check boots the stock AMDGPU driver, initializes ROCr and runs a HIP
kernel on each GPU. Each requester reaches the previous GPU in a ring.
The kernel performs a successful and an unsuccessful system-scope CAS32,
adds a value wider than 32 bits with ADD64 and stores all three original
values in peer memory. The owner checks the results and an adjacent guard
word after peer access is disabled. The payload uses ordinary `hipMalloc`.
It also checks that HIP reports 4 MiB of L2 on every GPU. Iris uses
this value when selecting a matrix multiplication kernel.

The probe times each launch with HIP events and requires a finite, positive
duration. ROCr calibrates event timestamps using KFD clock samples. On
gfx950, each capture latches the same 100 MHz clock that the command
processor uses for profiling. In functional mode this clock advances with
host time.

The functional MI350X profile exposes one XCC, one AID and two PCIe SDMA
engines. The driver programs the compute queues and user SDMA rings directly.
Use CPU page-table updates, direct firmware loading and the compute-only
IP mask in the guest script. These settings exercise KFD with hardware scheduling, power
management and GPU recovery disabled. Disable compute wave save and restore
(CWSR) for direct scheduling on gfx942 and gfx950. These profiles drain
resident work and publish its read pointer before releasing an HQD. They
do not serialize a partially executed wave into a guest context-save area.

## Run the stock-driver guest

Start in the rocjitsu source directory with a [VFIO build](qemu-vfio.md#build-the-vfio-user-server).
Follow the [system CTS guest recipe](https://github.com/ROCm/rocjitsu-test-corpus/blob/bddf3ee6fd3a94d8da1791f54de3273ff5a22094/corpus/system-cts/guest/README.md)
through the stock image build. Pass its `CORPUS`, `GUEST_WORK` and `guest_sdk`
paths to the same script used by the Release CI lane. The script uses Bash,
Python 3, GNU cpio and gzip. The last argument selects the number of GPUs.

```bash
tests/vmm/run-gfx950-peer-atomics.sh "$CORPUS" "$GUEST_WORK" "$guest_sdk" \
  build-vfio/tools/rocjitsu/rocjitsu 2
```

The script appends the gfx950 HIP payload and firmware fixtures to a copy
of the stock initramfs. It reuses the CTS image's module loader and library
paths. The guest driver parses the synthetic firmware headers, and the
simulator implements the queue protocols without executing their sentinel
payloads. The emulation image uses the CTS RLC v2 extension and v1 MEC
and SDMA headers with empty jump tables. Revision 1 can produce a warning
that MEC does not support SDMA queue counters at teardown. The stock
driver also logs `Unsupported on sched_policy: 2` at process release.

Each GPU pair has a functional link in the generated configuration.
The guest driver discovers its peers under a common PCIe switch and builds
the KFD topology. The launcher checks the payload PASS marker and a separate
marker that `/init` emits after the probe exits successfully.

Check `run/guest.log` under the printed work directory for one result
per GPU and `run/server.log` for queue faults. GC-info 2.1 supplies
the configured L1 per CU and L2 per XCD in KiB. HIP should report
4,194,304 bytes of L2 for this single-XCD profile. CAS32 should return
5 then 8. ADD64 should return `0x3100000007`. Each owner should read
`8 0xfee1face 0x3200000008`. This probe isolates the peer memory path.
Iris copy-engine workloads also need the [XIO guest setup](qemu-vfio.md#iris-sdma-queues-in-a-guest).
