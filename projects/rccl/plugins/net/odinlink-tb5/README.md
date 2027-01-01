# OdinLink Thunderbolt 5 / USB4 RCCL Net Plugin

RCCL/NCCL network plugin that carries collectives over Thunderbolt 5, Thunderbolt 4,
and USB4 links using the OdinLink host-pointer DMA path.

The plugin is a single shared library, `librccl-net-odl_tb5.so`. RCCL loads it when
`NCCL_NET_PLUGIN=odl_tb5` (or when the library is named `librccl-net.so` on the
dynamic-loader path).

Runtime I/O goes through `/dev/odl_tb5_N`, so the OdinLink kernel module
(`odl_tb5.ko`) must already be loaded. Its sources are in [`driver/`](driver).

## Layout

| Path | Role |
|------|------|
| `plugin.c` | NCCL net ABI (v6–v12) and per-comm worker threads |
| `lib/` | Userspace `libodl_tb5` sources, compiled into the plugin |
| `include/odl_tb5/` | Device ioctl / stream API headers |
| `nccl/` | Vendored net plugin ABI headers |
| `driver/` | `odl_tb5.ko` kernel driver (Thunderbolt XDomain service, NHI DMA rings, `/dev/odl_tb5_N`) and its udev rules |

GPU buffers are staged to host memory by RCCL (`ptrSupport = NCCL_PTR_HOST`).
Each send/recv comm owns one TB5 stream; worker threads issue the blocking
stream ioctls so RCCL's proxy thread does not deadlock on bidirectional traffic.
Once connected, each stream is bound to its peer stream, and the driver drops
frames other processes on the peer send to it.
Small sends go out directly from the proxy thread when the comm's worker is idle.

Each send is one stream message. Sends of 0 or 4 bytes, and sends larger than
8 MiB, carry a 4-byte size header, and large payloads go as messages of at most
8 MiB. The receiver ACKs every 4 MiB of sends larger than 64 KiB, which bounds
receive-side buffering. Every rank must run the same plugin version.

## Build

Standalone:

```bash
cd plugins/net/odinlink-tb5
make -j$(nproc)
# produces librccl-net-odl_tb5.so
```

Or with CMake:

```bash
cmake -S plugins/net/odinlink-tb5 -B /tmp/odl-tb5-plugin
cmake --build /tmp/odl-tb5-plugin -j$(nproc)
```

In-tree (optional): configure RCCL with
`BUILD_TESTS=ON -DBUILD_PLUGIN_EXAMPLES=ON`.

### Kernel driver

The driver builds against the running kernel's headers with kbuild; RCCL's
build does not build it. It registers a Thunderbolt XDomain service, so it
needs a kernel with the `thunderbolt` driver and must be loaded on both ends
of every cable.

```bash
make -C plugins/net/odinlink-tb5/driver
# produces driver/odl_tb5.ko

# /dev/odl_tb5_* access for the render group, and no runtime PM on the
# NHI so XDomain hotplug events are not missed
sudo cp plugins/net/odinlink-tb5/driver/71-odl-tb5.rules /etc/udev/rules.d/
sudo udevadm control --reload && sudo udevadm trigger
```

Without the rule only root can open `/dev/odl_tb5_*`. With it, the user running
RCCL must be in the `render` group, which ROCm already requires for `/dev/kfd`
and `/dev/dri`.

## Use

Disable PCIe ASPM on every node before running. ASPM power-saving states add
microseconds of exit latency on the Thunderbolt / USB4 tunnel; `performance`
keeps the link fully active.

```bash
echo performance | sudo tee /sys/module/pcie_aspm/parameters/policy
cat /sys/module/pcie_aspm/parameters/policy
# expect: [performance] ...

# Kernel module, on every node
sudo insmod plugins/net/odinlink-tb5/driver/odl_tb5.ko

export NCCL_NET_PLUGIN=odl_tb5
export LD_LIBRARY_PATH=/path/to/this/plugin:$LD_LIBRARY_PATH
# Optional: pin the plugin by name
export NCCL_NET=OdinLink_TB5
```

### Environment variables

| Variable | Default | Meaning |
|----------|---------|---------|
| `ODL_TB5_VIRTUAL_SINGLE_DEV` | `1` | Present all TB5 ports as one virtual NIC and pick the route from the listen handle. 2-node (one `/dev/odl_tb5_0`) and 4-node mesh share this path; connect always handshakes so windowed ACKs can reverse to the sender stream. |
| `ODL_TB5_FORCE_DEV_INDEX` | unset | Force a kernel device index (`/dev/odl_tb5_N`). Optional; not required for 2-node. |
| `ODL_TB5_RECV_TIMEOUT_MS` | `30000` | How long a receive waits before it reports a silent peer, then again every interval (`0` = never report). The receive keeps waiting until the message arrives or the comm is closed. |
| `ODL_TB5_INLINE_SEND_MAX` | `65536` | Largest send issued directly from the proxy thread when the comm's worker is idle (capped at 64 KiB); `0` always uses the worker |
| `ODL_TB5_RECV_SPIN_US` | `0` | Busy-poll a receive for up to this many microseconds before sleeping. Lowest latency, but costs one spinning CPU thread per comm. Needs a driver that exports `/sys/module/odl_tb5/parameters/rx_nowait`; ignored otherwise |
| `ODL_TB5_TRACE` | off | Log plugin calls to stderr |
| `ODL_TB5_PROFILE` | off | Print periodic TX/RX timing counters |
| `ODL_TB5_PROFILE_INTERVAL` | `1024` | Ops between profile prints |

Shared-memory stats are published at `/run/odl_tb5/rccl_stats` for the OdinLink daemon. Every plugin process on the host adds to the same counters, and `active` is the number of attached processes. The file must be a regular file owned by the user running the job; otherwise the plugin runs without stats.

## License

Userspace plugin and library (`plugin.c`, `lib/`, `include/odl_tb5/`): **MIT**,
from [OdinLink-Five](https://github.com/Geramy/OdinLink-Five). See [`LICENSE`](LICENSE).

NCCL ABI headers under `nccl/` keep their upstream NVIDIA copyright
(BSD / Apache-2.0 as marked in each file).

Kernel driver sources (`driver/`): **MIT**, from OdinLink-Five. The built
`odl_tb5.ko` declares `MODULE_LICENSE("Dual MIT/GPL")` to the kernel.
