# Known issues and limits

Practical limits verified in the current code. See [the hardware guide](HARDWARE.md) for setup and [the chip table](../README.md#chip-support) for chip status.

## Unsupported Macs still list `AGX0`

`ggml-agx` registers one `AGX0` device unconditionally when `libggml-agx.so` loads, without opening `/dev/dri/renderD128` or inspecting the GPU (`ggml/backend.cpp`). As a result, `llama-cli --list-devices` still prints `AGX0` on unsupported Macs or machines without an Apple GPU. `mesh.py` checks the device tree before launch and the runtime checks the driver when the backend opens.

## Workers have no password or encryption

Neither `ggml-rpc-server` (TCP port `50055`, plus bootstrap port `51055` on rank 0) nor BoltLink authenticates or encrypts anything, so anyone who can reach a worker can use it and may be able to take it over. llama.cpp's own RPC server has the same limit. `mesh.py` refuses to start unless `--hosts` are addresses on a Thunderbolt interface.

That alone does not hide the ports. By default Linux can accept traffic for a Mac's Thunderbolt address even when it arrives over Wi-Fi, so someone on the same network could still reach a worker while it runs. [Turn on a firewall](HARDWARE.md#block-the-worker-ports-everywhere-else) on every Mac. Starting `ggml-rpc-server` by hand skips the launcher's check.

## Mixed-chip accuracy depends on the build

Two M1 Pros and an M4 Pro [ran Qwen4 together](CHIPS.md#mixed-model-run).
With two KV heads and three workers, one worker can get an empty share.
From llama.cpp `c0422e38`, that worker contributes zeros and the reduction
stays on the link. **Update every worker together with the client.** In our
test, a new client with older CPU workers returned garbage and no error. The [three-Mac CPU comparisons](CHIPS.md#m4-pro-validation)
used this version.

GPU-direct is automatic on M1 Pro and [experimental on M4 Pro](CHIPS.md#experimental-m4-direct). On the M4 Pro, `--gpu-direct on` offers direct mode. All ranks must agree or the whole group stages through the CPU. Check the worker logs for `mode=direct` or `mode=host-staged`. On [untested chips](CHIPS.md#untested), the runtime blocks direct mode even with `AGX_ALLOW_UNVALIDATED=1`.

## Thunderbolt interface names and addresses do not survive a reboot

The cable's network interface can come back as `thunderbolt1` where it was `thunderbolt0`, and an address added with `ip addr add` is gone after a restart. A firewall rule that names one interface then blocks the other Mac: the workers start and the model never finishes loading, with no error. [The hardware guide](HARDWARE.md#two-macs) allows every interface number for this reason. Check the address and `ip -br link` after each restart.

## Fixed 2-second GPU fence timeout

`agx-runtime` waits 2 seconds per submitted command in `DRM_IOCTL_SYNCOBJ_WAIT` (`src/agx.c`), and `ggml-agx` splits work using an 8 GiB estimated-read `command_budget` tuned on M1 Pro (`ggml/backend.cpp`). A single command that runs longer than 2 seconds fails with a timeout (`ETIME`). Slower GPUs with fewer cores (such as base M1 or M2), heavy thermal throttling, or large prefill batches can hit this limit.

In GPU-direct mode, the GPU wait shader's single-wait poll budget was shortened from roughly 8 s to roughly 1.2–1.5 s (nominal) so a stalled peer trips the shader's own wait failure before hitting the 2 s fence timeout. This shorter direct-mode wait budget applies to all GPU-direct runs, including default launches without `--fast-dense`, so direct-mode GPU wait commands are not byte-identical to earlier releases (`c9d6a67`) and a peer delay around 1.2–1.5 s can fail a reduction earlier than before. The launcher keeps direct-mode ranks on deferred submission (`GGML_AGX_COMM_DEFER=1`, at most one GPU wait per submitted job) and does not expose multi-reduction chaining switches, because chaining multiple exchanges into one submission can accumulate past the 2 s fence limit even when each exchange succeeds.

## Fixed `/dev/dri/renderD128` device node

`agx-runtime` opens `/dev/dri/renderD128` directly (`src/runtime.c`), `ggml-agx` reads `/sys/dev/char/226:128/device/gpu_mem_limit_pct` (`ggml/backend.cpp`), and `mesh.py` checks `/dev/dri/renderD128` (`mesh.py`). There is no option to select a different render node if the Aurora DRM driver registers under another minor number.

## Replies are not word-for-word identical across configurations

Greedy output hashes can differ between stock llama.cpp and this backend, with the number of Macs, and between MTP on and MTP off. Different kernel widths (width-1 decode vs width-4 verify) and cross-rank reductions accumulate floating-point sums in different orders, so small rounding differences can flip the top token at a near-tie and diverge the rest of a greedy reply even when token probabilities closely match.

## Tuning, fusion matchers and driver compatibility

The published Qwen4 settings were measured on Qwen4-35B-A3B with M1 Pros;
the opt-in `--fast-dense` bundle was measured only on Muse Glimmer 1.5 30B
`Q4_K_M` with two 10-core M1 Pros (512-token replies, no drafting, equal
split). Other dense models and `Q8_0` can be started with `--fast-dense`,
but have not been checked with it. Other models without `--fast-dense` use
[the generic profile](HARDWARE.md#choosing-model-settings) without MTP.
Workers start before the coordinator and cannot inspect its GGUF, so pass
`--profile generic` on each worker for those models. Some kernels require
particular tensor layouts. A different graph can take a slower path or
need operations the backend does not implement.

`agx-mesh` does not monitor temperature and has no built-in thermal
limit. Our test script watches the Macs' sensors and stops a run at
95 °C; we have not tested what happens past that point. Under the Macs'
automatic fan control, both fans stayed at 0 rpm when idle around 55 °C
and after about two minutes above 65 °C (peaking at 83 °C during a
Qwen4 run); both Macs' fans came on within about four minutes of load
starting, targeting about 2,300 and 2,500 rpm out of a maximum of about
5,800–6,200 rpm. Because the fans start late and slowly, a 1,024-token
Muse reply reached our test script's 95 °C stop on both builds: the
baseline on a short prompt at about token 720, and `--fast-dense` on
the 1,583-token prompt after 950 tokens (the two runs used different
prompts, so they are not a direct comparison).

Earlier release `c9d6a67` contained a view-chain guard gap in the fused
MoE router matcher (`vf2_router` in `ggml-agx/ggml/verify-fuse.h` line
624), reachable for batches up to 16 tokens under `--profile qwen4` (or
explicit `FUSIONS` + `KERNEL_TUNING` with `VERIFY_FUSE2=1`). Inspecting
the pinned `llama.cpp` (`c0422e38`, `llama-graph.cpp`) confirmed that
`ggml_argsort_top_k` builds a direct single-step `VIEW(ARGSORT)`, so no
graph from a real model is known to trigger it. This release adds
chained-view, shape and alignment guards across the fusion matchers so
non-matching graphs fall back to separate ops.

The build still pins llama.cpp, BoltLink, Mesa and the driver headers.
[Updating these inputs](BUILDING.md#updating-mesa-or-the-driver-headers)
requires checking generated code and model accuracy on the target hardware.
