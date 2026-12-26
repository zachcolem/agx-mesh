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

`AGX0` appears only if the [render node](../agx-runtime/README.md), chip
and driver match the plugin. Set `AGX_RENDER_NODE` to select a particular
node. Listing devices runs no GPU work. See the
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

Two more tests of `make test` cover chained submission
(`GGML_AGX_COMM_ONE_SUBMIT=1`), where one GPU job holds many reductions.
`./ggml/test_chain_backend.sh "$LLAMA" "$LLAMA_BUILD" "$AGX_RUNTIME/build/uapi" g13s`
checks the limits of a chained job in `backend.cpp` and the real runtime, and
that `g14x`, `g15s` and `g16s` refuse to chain. `./ggml/test_comm_stack.sh "$LLAMA"`
runs two ranks, one process each, with the real backend, GPU-direct
communicator and runtime. A thread per rank stands for the GPU and executes the
commands it is given, and every sum is compared bit for bit. It covers each
submission mode with the plan cache off, on and in `verify` mode, and takes
`asan` and `tsan` like the first suite.

`GGML_AGX_COMM_FAST_CHAIN=1` selects chained submission with four additions
around each exchange: a slot scan that looks at every word once, no
`comm_mark`, a wait whose first lines stay short (`comm_wait_f`) and a comm
thread kept to the largest CPUs. Each has a switch of its own
(`GGML_AGX_COMM_FAST_SCAN`, `_MARKLESS`, `_WAIT`, `_PIN`; see the top of
`ggml/comm_direct.cpp`), and a GPU that fails the start-up test gives them up
one at a time. Both suites run the mode with every other submission setting,
`test_comm_stack.sh` together with the plan cache and
`GGML_AGX_COMM_FUSE_MARK`.

`make bench_one_submit` builds `build/bench_one_submit`, which times those modes
between two machines without a model and checks every sum. Its options are at
the top of `ggml/bench_one_submit.cpp`.

`make test` also runs the batched matmul kernels of `mmr.comp` (Q4_K, Q8_0 and
Q4_0, and the kernels that fuse the gate and up products of an FFN with SwiGLU)
in a CPU lane emulator (`test_mmr`) and checks the plans the backend makes with
and without `GGML_AGX_FAST_PREFILL`, and with `GGML_AGX_DFLASH_TURBO=1` and
`GGML_AGX_DEQUANT_GEMM` beside it (`test_mmr_dispatch`, which links
`$LLAMA_BUILD/bin/libggml-base.so`). The emulator runs the kernel source, not
the compiled kernel. `make bench_mmr` builds `build/bench_mmr`, which runs the
compiled kernels of a pack built with `GGML_AGX_FAST_PREFILL=1` on an M1-family
GPU, checks every result and times them next to the kernels they replace:
`build/bench_mmr pack-g13s.bin`. With `--emulate` it needs no GPU and checks
itself.

Which of these kernels takes a product, and in which grid order, is decided by
the timing model in `ggml/mmr-plan.h`, which is fitted to `bench_mmr` on an M1
Pro. `bench_mmr` prints the model's time beside each measured one and, per
product, how far the plan of `GGML_AGX_FAST_PREFILL=1` is from the fastest
single kernel: after a run on another chip, or with kernels the model has only
estimates for, these are the numbers to put into the table of `mmr-plan.h`.
The options of the switch are listed above `FastPrefillCfg` in
`ggml/backend.cpp`.

### Decode-once kernels (`GGML_AGX_DEQUANT_GEMM`)

`dqg.comp` holds a second, opt-in family of G13S kernels for wide batches of
Q4_K and Q8_0 products. The kernels above decode a weight again for every 8 or
16 columns of a batch. These turn the weights of a 256-wide block into FP16
once, in a scratch of at most 8 MiB that the backend allocates on first use and
keeps, and multiply them with every column in a dense FP16 loop with FP32 sums.
A decoded weight is the stock dequantizer's FP32 number rounded to FP16 and an
activation is rounded to FP16: the arithmetic class of `mm_*`, not the FP32
operands of the `mmr_*` kernels. Products that ask for FP32 operands are not
taken.

The dense loop comes in two tiles: 32 rows by 32 columns a pass (the default;
fewer instructions per matrix instruction, 160 half-registers) and 32 by 16
(`tile=32x16`; 104 half-registers). On an M1 Pro the wider tile was the faster
one on every product and width that was timed, by 12% to 22%.

Build the pack with `GGML_AGX_DEQUANT_GEMM=1` beside the other switches (it
appends twelve `dqg_*` kernels after every other kernel, those of the
GPU-direct link included, so a pack built without it is the first bytes of
this one) and set `GGML_AGX_DEQUANT_GEMM` at run time. Unset or `0`, nothing
changes.

`GGML_AGX_DEQUANT_GEMM=1` (or `auto`) takes only the shapes these kernels were
faster on when `bench_dequant_gemm` timed them on an M1 Pro, beside what
`GGML_AGX_FAST_PREFILL=1` plans for the same product. Time of that plan over
theirs, for the dense products of Muse and a 6144-row Q8_0 matrix:

| product (K x N) | 64 columns | 128 | 184 | 512 | `=1` |
|---|---|---|---|---|---|
| Q4_K 6656 x 19968 | 1.11 | 1.20 | 1.11 | 1.20 | taken, from 64 columns |
| Q4_K 19968 x 6656 | 1.06 | 0.76 | 1.06 | 0.97 | left |
| Q8_0 4096 x 6656 | 1.06 | 1.11 | 0.99 | 1.08 | taken in whole chunks of 128 columns |
| Q8_0 6656 x 6144 | 0.95 | 1.07 | 0.96 | 1.06 | taken in whole chunks of 128 columns |
| Q8_0 6656 x 4096 | 0.78 | 0.81 | 0.75 | 0.79 | left |

The rule is `gate` in `ggml/dqg-plan.h`: a Q4_K matrix with at least as many
rows as columns (N >= K), in batches of 64 columns or more; a Q8_0 matrix of
6144 rows or more whose rows are no longer than 6656 (N >= 6144, K <= 6656),
in a batch that is whole chunks of 128 columns and less than one 32-column
pass more (128 to 159 columns, 256 to 287, and so on). Everything else keeps
the kernels it has. The rule takes nothing that was measured slower and leaves
three cells that were 6% faster.

The limit on K is not from a Q8_0 timing: no Q8_0 matrix with a longer row was
timed. The one matrix with a longer row that was (Q4_K 19968 x 6656) lost by a
quarter in a whole chunk of 128 columns, and whole chunks are all the rule
takes of a Q8_0 batch. So the `ffn_down` of a Q8_0 Muse (Q8_0 19968 x 6656) is
left until it is timed, while its `ffn_gate` and `ffn_up` (Q8_0 6656 x 19968)
are taken like the other tall Q8_0 matrices.

The rule rests on five shapes on one GPU, so `GGML_AGX_DEQUANT_GEMM=all` (or
`force`) takes every product that fits, whatever its shape: for comparisons,
and for timing a shape the rule knows nothing of.

The value also takes options: a bare number is the fewest columns of a batch
that is taken (default 64), `tile=` names the tile, `slab` decodes and
multiplies in separate dispatches, `mb=`, `chunk=` and `strips=` size the
scratch and the dispatches. They are listed above `parse` in
`ggml/dqg-plan.h`, which also plans the dispatches for the backend, the tests
and the benchmark alike. An option that is not understood turns the switch off
and says so.

`make test` runs the kernel source in the CPU lane emulator against arithmetic
written without it (`test_dqg`), and checks the plans the backend makes under
several settings and that the products of the table go where it says
(`test_dqg_dispatch`, `test_mmr_dispatch`). `make bench_dequant_gemm` builds
`build/bench_dequant_gemm`, which runs the compiled kernels on an M1-family
GPU: `build/bench_dequant_gemm pack-g13s.bin`. It checks every result bit for
bit on data that is exact in FP16, reads the scratch back, and times the dense
multiply alone and decode plus multiply, with either tile, next to what
`GGML_AGX_FAST_PREFILL=1` plans for the same product. Beside every timing it
says whether `GGML_AGX_DEQUANT_GEMM=1` takes that product, and at the end
whether anything it takes was slower: the numbers to look at before the rule
is used on another chip. With `--emulate` it needs no GPU and checks itself.

The times in `dqg-plan.h` are a model, the one `mmr-plan.h` was fitted to,
applied to the instruction counts of these loops; the benchmark prints them
beside the measured ones. Memory traffic is not in the model, and the GPU
showed a cost it lacks for a wide K and for few rows. That is why the shapes
are chosen by the measurements above and the model only picks the dispatches.

## License

[MIT License](../LICENSE). The separately downloaded Mesa sources retain their own notices.
