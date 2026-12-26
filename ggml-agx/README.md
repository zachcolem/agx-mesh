# ggml-agx

Part of [**agx-mesh**](../README.md), which runs one language model across several Macs on Linux.

A dynamically loadable ggml backend for Apple GPU render nodes on Linux with
the Aurora DRM driver. It compiles a pack of ggml shaders ahead of time and
uses agx-runtime to submit them. The optional communicator uses BoltLink for
host-staged and GPU-direct transfers between ranks.

## Build with AGX Mesh

From the top of the repository, run `./build.sh verify` and `JOBS=2 ./build.sh all g13s`.
The integrated build selects the Qwen4 kernel variants expected by the
launcher. The steps below build the backend independently; run them from the
`ggml-agx` directory.

## Standalone build

Use the llama.cpp fork pinned in [components.lock](../components.lock), based on
upstream `e922afc6eaafefa3aafe1ef5a806643171b46841`. Use the same checkout
for the headers, plugin and executables.
Set the following variables to absolute paths. The example builds the
optional communicator and uses BoltLink for its library and mock tests.

```sh
export LLAMA=/path/to/llama.cpp
export LLAMA_BUILD=/path/to/llama.cpp/build
export AGX_RUNTIME=/path/to/agx-mesh/agx-runtime
export BOLTLINK=/path/to/boltlink

cmake -S "$LLAMA" -B "$LLAMA_BUILD" \
  -DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON \
  -DGGML_RPC=ON -DGGML_RPC_RDMA=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build "$LLAMA_BUILD" --parallel 2 --target llama-cli ggml-base
```

The compiler and pack build need Meson, Ninja, Mesa's build dependencies,
`glslc`, Python 3, and a C/C++ toolchain. On the first run the compiler build
downloads and verifies the pinned Mesa source archive. A previously fetched
archive can be placed at `build/mesa-<commit>.tar.gz` for an offline build.
Use the commit in the first column of [mesa.lock](../agx-runtime/mesa.lock).

On Debian 13, install the compiler and pack dependencies with:

```sh
sudo apt-get install build-essential ninja-build cmake python3 pkg-config meson \
  curl glslc flex bison libdrm-dev libexpat1-dev libelf-dev python3-mako \
  python3-yaml python3-packaging libzstd-dev zlib1g-dev libvulkan-dev \
  llvm-dev clang libclang-dev libclang-cpp-dev libclc-19-dev \
  libllvmspirvlib-19-dev spirv-tools
```

Compile all shader compiler targets with
`make compiler`, or build the compiler and pack together:

```sh
export GGML_AGX_TARGET=g13s       # g14x for M2 Pro/Max, g15s for M3 Pro, g16s for M4
export GGML_AGX_COMM=1           # optional; set for both pack and plugin
make -C "$AGX_RUNTIME" fetch-uapi
make -C "$AGX_RUNTIME" TARGET="$GGML_AGX_TARGET"
make -C "$BOLTLINK" lib
./generate.sh "$GGML_AGX_TARGET"

PACK="$PWD/build/pack-$GGML_AGX_TARGET.bin" \
  OUT="$PWD/build/plugin" ./build-plugin.sh
```

The Linux plugin build needs GNU binutils and the PIC runtime archive at
`$AGX_RUNTIME/build/$GGML_AGX_TARGET/libagx-runtime.a`. It links against
`$LLAMA_BUILD/bin/libggml-base.so` and embeds the pack in
`build/plugin/libggml-agx.so`. Pass the plugin path to llama.cpp using
`GGML_BACKEND_PATH`. For example:

```sh
LD_LIBRARY_PATH="$LLAMA_BUILD/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  GGML_BACKEND_PATH="$PWD/build/plugin/libggml-agx.so" \
  "$LLAMA_BUILD/bin/llama-cli" --list-devices
```

A matching render node and driver are required for execution. See the
[chip table and hardware evidence](../docs/CHIPS.md) for tested configurations.
On chips requiring `AGX_ALLOW_UNVALIDATED=1`, reduced barriers, barrier
elision, stream joining, the graph cache, fusions and GPU-direct stay off.
On open, the backend runs a startup check on four kernels from the shipped pack
(cooperative matrix, MoE expert, split/merge attention and 4-token verify, each
with at least 128 workgroups) against a CPU reference and refuses to open on any
mismatch; other kernel variants and full models are not checked on startup.
Set `GGML_AGX_SELF_CHECK=1` to run the same startup check on a tested chip.
Set `GGML_AGX_COMM_DIRECT=1` at runtime when using the GPU-direct communicator
with a compatible BoltLink setup.

## Communication timing

With the AGX Mesh launcher, pass `--trace-dir` to each rank and run
`trace_report.py` on each rank's timeline and log. The launcher constructs
its own backend environment and clears inherited `GGML_*` settings.

When starting a worker directly, set `GGML_AGX_COMM_STATS=2` on each rank
using the GPU-direct communicator. Capture each rank's stderr and allow
normal communicator teardown so it can print its buffered records. The
`[ggml-agx comm direct] trace rank=...` records include:

| Field | Meaning |
| --- | --- |
| `rank`, `seq` | Rank and exchange sequence. |
| `xchg_start`, `xchg_end` | Start and end of the registered exchange call, in microseconds relative to that rank's `trace base`. |
| `bytes` | Payload bytes in that exchange chunk, excluding framing. |
| `gpu` | `1` for GPU-direct staging, `0` for the host path within this communicator. |

Group each rank's trace records by `bytes <= 65536`
or `bytes > 65536`. In each group, count the records, sum `bytes`, and
sum `xchg_end - xchg_start`. The last sum measures **exchange call wall
time**, including peer waits and host work around the ioctl. It cannot
isolate wire time or be added across ranks or to compute time. The size
groups describe exchange chunks, so a single tensor can contribute several
records and neither group identifies prefill or decode. Byte counts use
the transmitted payload after any wire-format conversion.

The trace records successful exchanges and excludes bootstrap from this
accounting. Each communicator keeps the first 200,000 trace records.
Traffic beyond the cap is absent from per-size totals. Level 1 instead
prints aggregate counts and exchange latency summaries without a size
split. Collect throughput numbers with tracing disabled and label trace
runs separately.

`GGML_AGX_TIMELINE=/path/to/rank-timeline.txt` also records host activity
for that rank. Its `compute` record measures graph planning and enqueue
wall time on the asynchronous path. Its `submit` and `drain` records
measure submit calls and outstanding-fence waits. These intervals can
overlap communication and do not measure elapsed GPU kernel time. The
timeline timestamps and the communication trace base use the same
monotonic clock on one host. Monotonic clocks on different hosts do not
share an origin.

## Mock tests

Run `make test` with the environment above on Linux. The suite uses BoltLink's
fake transport and a mocked ggml backend to exercise both communicators
without a render node. For sanitizers, run
`./ggml/test_comm_direct.sh "$LLAMA" asan` or use `tsan` in place of `asan`.

`./ggml/test_backend.sh "$LLAMA"`, also part of `make test`, runs `backend.cpp`
and the real runtime for all four targets against a fake render node
(`agx-runtime/tests/mock-drm.h`). It checks what the GPU is given when a graph
of several commands repeats or changes, and that long prefill graphs are never
waited for longer than the fence wait allows. It needs the DRM headers that
`make -C agx-runtime fetch-uapi` downloads.

## License

[MIT License](../LICENSE). The separately downloaded Mesa sources retain their own notices.
