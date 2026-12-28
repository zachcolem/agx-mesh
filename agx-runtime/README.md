# agx-runtime

Part of [**agx-mesh**](../README.md), which runs one language model across several Macs on Linux.

A C runtime for submitting precompiled native AGX compute kernels to Aurora
DRM on Apple Silicon Linux. The runtime owns a private GPU VM, maps buffers,
records command streams, submits them, and tracks completion fences.

The `ggml-agx` backend is one consumer. For the complete multi-Mac build,
start with [the build guide](../docs/BUILDING.md). For applications using the C
API directly, follow the standalone build below.

## Build

Use GNU Make, a Linux C11 toolchain, and the Aurora UAPI headers pinned in
[uapi.sha256](uapi.sha256). The build uses the Linux userspace headers for its
target architecture.

```sh
make TARGET=g13s UAPI=/path/to/pinned/include/drm-uapi
make TARGET=g14x UAPI=/path/to/pinned/include/drm-uapi
make TARGET=g15s UAPI=/path/to/pinned/include/drm-uapi
make TARGET=g16s UAPI=/path/to/pinned/include/drm-uapi
```

To fetch the pinned headers into `build/uapi`, run `make fetch-uapi` explicitly.
The fetch checks the three SHA-256 hashes before installing the headers.
Ordinary builds use the local directory named by `UAPI`, which defaults to
`$(OUT)/uapi`. Set `CC`, `AR`, or `CFLAGS` to choose a toolchain or compiler
options. Set `OUT` to put the outputs in another directory.

The build produces `build/<target>/libagx-runtime.a` by default. Add the
runtime's `include/` directory to the consumer's include path, include
`<agx-runtime/runtime.h>`, and link the archive after the consumer's object
files. Compile the consumer with `-DBA_G13` for `g13s`, `-DBA_G14X` for `g14x`,
`-DBA_G15S` for `g15s`, or `-DBA_G16` for `g16s`. The archive, caller, and kernel data must agree on the
target because the kernel descriptor and command layouts differ.

## Runtime requirements

[chips.def](chips.def) lists the chips and their individual capabilities.
A chip that fits an existing target starts with a single opt-in entry.
`ba_feature_policy` reports what the opened device permits. See the
[policy and test evidence](../docs/CHIPS.md) for each feature.

| Target | Chip | Status |
| --- | --- | --- |
| `g13s` | M1 Pro | Tested |
| `g13s` | M1, M1 Max, M2 | Never run. Refused unless `AGX_ALLOW_UNVALIDATED=1` |
| `g14x` | M2 Pro, M2 Max | Never run. Refused unless `AGX_ALLOW_UNVALIDATED=1` |
| `g15s` | M3 Pro | Never run. Refused unless `AGX_ALLOW_UNVALIDATED=1`. [Two launch formats](../docs/CHIPS.md#m3-pro). |
| `g16s` | M4 Pro | Experimental. The [three-Mac accuracy checks](../docs/CHIPS.md#m4-pro-validation) used a patched RPC client. |
| `g16s` | M4, M4 Max | Never run. Refused unless `AGX_ALLOW_UNVALIDATED=1` |
| none | All Ultras, base M3, M3 Max, M5, M6 | Always refused (contributor stubs in `src/agx.c`) |

The never-run chips are listed because Mesa's source gives them the same shader
encoding and launch packet as a target pack we can build (`g14x` adds the two
extra `CDM_UNK_G14X` launch words used by M2 Pro and M2 Max). That is not a
hardware test. Setting `AGX_ALLOW_UNVALIDATED=1` keeps full barriers on and,
when the device opens, compares two small GPU programs with the CPU. **Those
programs do not cover the model kernels.** Compare model output with a CPU run
before trusting it, and please report what you find.

See `unsupported_chip_stubs[]` in [src/agx.c](src/agx.c) for the outstanding
work on other chips. A matching instruction set alone cannot establish that
the launch format, helper page and memory barriers are safe.

`ba_open` expects an accessible Aurora render node at `/dev/dri/renderD128`
and a driver that supports the required VM and queue interfaces. For ggml
compute, the runtime checks the chip, USC and GPU HAL generations, core
layout and VM limits reported by the driver. A known chip with an incompatible
driver reports the expected and observed generations. The opt-in for untested
chips never bypasses those checks. Each context
has a single caller. Drain the queue before reusing a recorded dispatch slot
for a different stream. Submit only trusted offline-generated GPU code that
matches the target. Malformed code or commands can hang the GPU.

Legacy `GGML_AGX_*` environment settings for barrier selection, G13S stream
joining, and the stop guard retain their original behavior. The archive has no
ggml or llama.cpp dependency. Kernel compilation, pack creation, graph
execution, and inter-device transport are handled by consumers.

## Checks

Run `make check TARGET=g13s UAPI=/path/to/headers` and repeat with
`TARGET=g14x`, `TARGET=g15s` and `TARGET=g16s` on Linux. Each checks the headers in C11 and C++17, links the
static archive and checks invalid open arguments, then tests the command
encoder with a fake VM and submit path. These checks require no render node.
`make check-headers TARGET=g13s` (and `g14x`, `g15s` or `g16s`) also works on macOS
without the driver headers. Run `make check-mock TARGET=g13s UAPI=/path/to/headers`
(or `TARGET=g14x`, `TARGET=g15s` or `TARGET=g16s`) to exercise the command encoder on macOS with the pinned
UAPI headers.

## Writing a consumer

The [C API](include/agx-runtime/runtime.h) accepts a compiled kernel descriptor,
its machine code, and dispatch arguments. A framework such as MLX would still
need to lower its operations into kernels and manage tensor lifetimes.

For a synchronous dispatch, check each call for failure before continuing.

1. Call `ba_open` with the code budget in bytes and the number of dispatch
   slots. Allow 128-byte alignment for each uploaded kernel.
2. Use `ba_alloc` for each buffer. Assign distinct, non-overlapping GPU
   addresses aligned to `PAGE_BYTES` starting at `BA_BUFFERS_VA`. Use the
   returned CPU mappings to populate inputs. Keep each allocation's handle.
3. Call `ba_upload` with a writable `ba_kernel` and the target's machine code.
   Pass GPU addresses in `ba_args.buffers` and workgroup counts in
   `ba_args.groups`. Record from slot zero with `ba_begin(dev, 0)` and
   `ba_record`, then call `ba_run`. Only read the outputs after success.
4. Release each allocation with `ba_free` and close the context with `ba_close`.

The [mock tests](tests/test-runtime.c) exercise both command formats, queued
replay, and failure handling. Their kernel bytes are test fixtures and must
never be submitted to hardware.

### Sharing a buffer between queues

`ba_import_dmabuf(dev, fd, offset, bytes, &va, &handle)` borrows the fd.
The caller may close it immediately after the call. Import a nonempty
16 KiB-aligned range from another DRM file. The runtime chooses a free
address below the executable window. Use that address in the recorded
arguments. Keep each returned pair, even when handles match. After the
last use, drain and call `ba_release_dmabuf(dev, va, handle)` for each pair.
Release refuses while any job is live. Retry a failed release before
discarding the pair. Leave PRIME imports and GEM closes on the device's
private DRM file to the runtime.

`ba_queue_many_sync(dev, spans, n, in_fd, &out_fd)` consumes a nonnegative
input SYNC_FD on **every** path. Use -1 for no input and NULL for no output.
On success the caller owns the output SYNC_FD. Transfer it to the next
queue or close it. Failure sets the output to -1. Export can fail after
submission, so drain before cleanup and never replay on error. Multiple
hardware commands with an input require `PER_COMMAND_INPUT_SYNCS`.

Submission does not wait for the input on the CPU. Ring reuse and drain
retire jobs, allowing 30 seconds for the producer and then two seconds for
GPU execution. A timeout leaves the slot busy. Reset only rewinds recording.
Check drain even after handing off an output fence. Older drivers can miss
a producer error on that fence, so retirement also checks the input.

On an M1 Pro with pinned headers in `build/uapi`, run from this directory:

```sh
make TARGET=g13s build/g13s/interop-m1 && ./build/g13s/interop-m1
```

The [hardware test](tests/interop-m1.c) exports a runtime staging page to
a second device and uses the checked-in add kernel. The unfenced control
forces the reader to run first and must see stale data. All 64 fenced reads
must match, with at least one producer fence observed pending.

## Provenance

This library was extracted from a larger research tree. The driver, command
encoder and layout headers come from there. The UAPI headers are pinned by [uapi.sha256](uapi.sha256).

`src/native.h`, `src/native_g14x.h`, `src/native_g15s.h` and `src/native_m4.h` are generated GPU programs, checked in
so that ordinary builds need no shader compiler. Their source is
[generator/](generator), a small program that builds each kernel with Mesa's
Asahi compiler pinned in [mesa.lock](mesa.lock).
It also contains decoder kernels from the research tree that this library
does not use.

To rebuild all four headers and compare them with the checked-in copies, run
`make check-native` on Linux with the Mesa build packages listed in the
[`ggml-agx` README](../ggml-agx/README.md). The first run downloads and builds part of Mesa.

## License

[MIT License](../LICENSE).
