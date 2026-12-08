# Continuous SQTT marker tracing

`librocprof-marker-trace.so` is a loadable ROCprofiler-SDK tool for Linux. It starts device-wide, multi-buffer thread tracing on supported AMD GPUs and records markers across kernel launches and HIP streams. The application can run to normal exit without linking to the tool or calling profiling start/stop functions. The capture includes code objects, kernel dispatches, HIP runtime calls and, when requested, SPM counters.

## Build the sample

The sample requires ROCprof Trace Decoder 0.3.0 or later, a ROCprofiler-SDK with multi-SE, multi-buffer support, CMake 3.24 or later and a C++17 compiler. From the SDK source directory, run the following commands.

```sh
cmake -S samples/thread_trace/marker -B build-marker -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_PREFIX_PATH=/opt/rocm
cmake --build build-marker -j
```

The build uses the SDK's `external/json` submodule for the optional capture configuration and the manifest read by the offline decoder. If you build the installed sample or use a checkout without that submodule, CMake looks for the header-only `nlohmann_json` package (3.9 or later). The profiled application needs no JSON library.

The marker targets also build with the other SDK samples. CMake skips the marker targets and their tests when decoder 0.3.0 or later is unavailable. Set `-DROCPROFILER_BUILD_THREAD_TRACE_MARKER_SAMPLE=OFF` to disable them explicitly. Capture requires an AQLprofile and GPU with multi-buffer thread trace support (gfx94x, gfx95x and gfx12xx). To use the sibling decoder, build its shared library and point the sample at its CMake package.

```sh
decoder="$(realpath ../rocprof-trace-decoder)"
cmake -S "$decoder" -B build-decoder -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/opt/rocm
cmake --build build-decoder --target rocprof-trace-decoder -j
cmake -S samples/thread_trace/marker -B build-marker -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_PREFIX_PATH=/opt/rocm \
    -Drocprof-trace-decoder_DIR="$PWD/build-decoder/source"
cmake --build build-marker -j
export LD_LIBRARY_PATH="$PWD/build-decoder/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

## Run the example kernels

The sample build also produces `markers_app` and `markers_demo` when the HIP compiler can compile a kernel with its `libsqtt-marker.so` pass and `amd_sqtt_marker/sqtt_marker.h`. For example, to build the kernels for gfx1201 with the ROCm compiler, configure the sample with `-DCMAKE_HIP_COMPILER=/opt/rocm/bin/amdclang++ -DCMAKE_HIP_ARCHITECTURES=gfx1201`.

```sh
sample="$(realpath build-marker)"
ROCP_TOOL_LIBRARIES="$sample/librocprof-marker-trace.so" \
    MARKER_TRACE_OUTPUT="$PWD/example-capture" "$sample/markers_app" 4 512 8
"$sample/marker-trace-decode" "$PWD/example-capture"
```

`markers_app` prints the expected wave, marker and payload counts for comparison with the decoder output. `markers_demo` exercises two HIP streams, a repeated graph and a producer/consumer matrix kernel.

Run the same five checks used by SDK CI from the sample build. They cover capture, buffer swaps, the demo, SPM on supported gfx12 devices, and host-side stream reassembly. Set `-DBUILD_TESTING=OFF` when configuring a standalone build to omit validation. To build just the production tools, use `cmake --build build-marker --target rocprof-marker-trace marker-trace-decode -j`.

```sh
ctest --test-dir build-marker -R 'execute\.marker-trace-' --output-on-failure
```

## Profile an arbitrary application

Use a new directory for each process. The following commands use the standalone build above.

```sh
sample="$(realpath build-marker)"
capture="$PWD/my-capture"
ROCP_TOOL_LIBRARIES="$sample/librocprof-marker-trace.so" \
    MARKER_TRACE_OUTPUT="$capture" /path/to/application arg1 arg2

"$sample/marker-trace-decode" "$capture" \
    --csv "$capture/markers.csv" --perfetto "$capture/trace.pftrace"
```

The first command works with a ROCm application that loads the profiler through the HIP or HSA runtime. The second command runs offline and can run on another host with the decoder installed. If using a separate SDK installation, set `LD_PRELOAD=/path/to/sdk/lib/librocprofiler-sdk.so` for the application and include its runtime dependencies in `LD_LIBRARY_PATH`. If using a separate decoder build, prepend its `lib` directory to `LD_LIBRARY_PATH` for the decoder command.

Named device markers come from instrumented GPU code objects. To add them to your own kernels, include `<amd_sqtt_marker/sqtt_marker.h>`, call `sqtt_marker_enter("scope")`, `sqtt_marker_data("item", value)`, `sqtt_marker_point("checkpoint")` or `sqtt_marker_exit("scope")`, and compile the GPU translation units with the marker pass. This example targets a gfx1201 GPU.

```sh
rocm=/opt/rocm
"$rocm/bin/hipcc" -O2 --offload-arch=gfx1201 \
    -DAMD_SQTT_MARKER_ENABLE=1 -I"$rocm/llvm/include" \
    -fpass-plugin="$rocm/llvm/lib/libsqtt-marker.so" \
    -Xclang -mllvm -Xclang -sqtt-marker-scope-cu=-1 application.hip -o application
```

Select the architecture of the target GPU. The final flag enables marker emission on all CUs. An ordinary application still produces the host API and dispatch timeline, with device marker rows only from code that emits markers.

The CSV contains the agent, SE, CU/WGP, SIMD, wave slot, shader timestamp, CPU nanoseconds, marker flags, code object, marker ID, kind, name and payload words. CPU time is `-1` when the capture lacks sufficient clock pairs. Open `trace.pftrace` in Perfetto. The default marker tracks count waves inside each named scope. Add `--tracks waves` or `--tracks both` for per-wave scopes and points. `--resolution-ns 1000` bins scope and SPM counters and omits host calls and dispatches shorter than one microsecond. Wave detail and CSV output keep full resolution. Running the decoder with only the capture directory prints counts and timing diagnostics. [Perfetto viewer](https://ui.perfetto.dev)

## Capture settings

| Environment variable | Default | Meaning |
|---|---|---|
| `MARKER_TRACE_OUTPUT` | `marker-trace-<pid>` | New private directory. An existing path causes capture initialization to fail. |
| `MARKER_TRACE_CONFIG` | unset | Path to a JSON configuration file. |
| `MARKER_TRACE_SE_MASK` | all | Shader-engine bitmask per GPU, e.g. `0x1` selects SE 0. |
| `MARKER_TRACE_BUFFER_MB` | 32 | MiB per enabled SE in each GPU trace buffer. |
| `MARKER_TRACE_NUM_BUFFERS` | 4 + enabled SEs, up to 64 | SDK CPU staging buffers per GPU (3–64). |
| `MARKER_TRACE_QUEUE_MB` | 512 | Process-wide memory budget for out-of-order chunk payloads, divided among enabled SEs. Excess payloads spill to the capture directory. |
| `MARKER_TRACE_DEBUG` | 0 | Set to 1 to log each received chunk to stderr. |

Environment settings override the corresponding file settings. The following configuration collects SE 0 and two SPM counters.

```json
{
  "shader_engine_mask": 1,
  "buffer_mb": 32,
  "spm": {
    "counters": ["SQ_WAVES", "SQ_BUSY_CYCLES"],
    "sample_interval": 4096,
    "sample_interval_unit": "sclk_cycles"
  }
}
```

List available SPM counters with `rocprofv3-avail list --spm`. Configuring counters opts into the SDK's experimental SPM service. Select `sclk_cycles` or, where supported, `refclk_cycles`. Instance values are summed per counter and timestamp. SPM covers the entire GPU, including unrelated work. The timeline conversion supports gfx12 SPM samples. On gfx9, the raw samples are available in the capture.

## Capture integrity and cost

The tool writes one continuous `.att` file per active agent and SE. SDK worker callbacks write in-order chunks immediately and retain displaced chunks only until their predecessors arrive. The writer uses regular writes for partial file pages and direct I/O for whole pages where supported. A page-aligned source can supply whole pages directly. An unaligned source goes through a reusable 1 MiB aligned host buffer. If the filesystem cannot pin an aligned SDK allocation, the writer retries through that host buffer and reuses it for subsequent whole pages in the same stream. Filesystems that reject direct I/O use regular writes for the rest of the stream.

The tool also saves the ELF bytes of file-backed and in-memory code objects while they are available. A completed capture has a `manifest.json`, published after the files close successfully. Capture errors go to stderr and leave the application's exit status under its control.

An SDK buffer overrun interrupts tracing. The manifest records the affected segment with `data_lost`. The decoder reports this and starts a fresh decode after the SDK restart. A missing chunk or failed file write prevents publication of the manifest. The decoder aligns each segment's shader clock with the GPU reference clock and then uses that GPU's chunk timestamps to map to the host clock.

Storage bandwidth, enabled SE count, marker density and GPU/host buffer sizes determine whether capture can keep up. Select fewer engines to reduce traffic, or increase buffer capacity to absorb bursts. A whole-run CSV can exceed the raw trace size substantially. For a long capture, counts-only decode avoids export storage, and coarse counter tracks reduce memory and output size. Per-wave export buffers events for a segment, and full-resolution scope counters retain changes across engines until time ordering is complete.
