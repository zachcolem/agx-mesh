# Chip capabilities

Use `./mesh.py capabilities` to list chips and `./mesh.py capabilities --chip t6040`
to inspect the M4 Pro. Both commands work offline. The launcher and native
runtime read [one chip table](../agx-runtime/chips.def).

A target such as `g13s` selects a shader pack. Several chips can use the same
pack and still need different synchronization and tuning. On a Mac, the
launcher checks the device tree even with `--target`. The runtime checks the
driver's chip ID, GPU configuration and ABI again when it opens the device.
Unknown or conflicting IDs stop the launch. For an offline preview on a build
host, use `./mesh.py probe --target g16s --dry-run`. Diagnostics go to stderr
so stdout remains a shell command.

## Reading the table

| Policy | What the launcher and runtime allow |
| --- | --- |
| `AUTO` | Eligible when the selected profile or operation calls for it. |
| `PENDING` | Enabled in a test build. Validation of this version is still pending. |
| `EXPERIMENTAL` | Requires an explicit request. Check the evidence before using it. |
| `OFF` | Disabled. This is also the default for a missing entry. |

Evidence records **what ran**. A model run can expose a problem. It does
not establish accuracy, prove that every fusion matched or change the policy.

| Feature | Decision |
| --- | --- |
| `GPU_DIRECT` | Offer link buffers to the GPU. Every rank must agree. |
| `DEFER` | Batch graph slices and reduction commands on this rank when direct mode is active. Keep the boundary between marking and waiting. |
| `BARRIER` | Allow the narrower `0x174` graph barrier. Control commands keep full barriers. |
| `ELIDE_BARRIERS` | Permit the dependency check to omit a redundant barrier. On M4 Pro this requires an explicit low-level request outside the launcher. |
| `JOIN_CDM` | Join command streams where the runtime can do so safely. |
| `CACHE` | Enable the graph cache and its early cut option. |
| `FUSIONS` | Let the planner try matching adjacent operations. The shader, shape, type, use-count and alias checks still apply. `--no-fusions` forces the separate plans. |
| `KERNEL_TUNING` | Enable the model profile's individual kernel choices. Experimental means individual `--tune` overrides only. |
| `FAST_DENSE` | Try [single-token Q4_K and Q8_0 kernels](#m1-pro-dense-kernels) on M1 Pro. Requires an explicit request even with `generic`. |

The general algorithms have separate rows. A chip can use radix selection
or one of the verification groups without taking another chip's tile sizes.
The `generic` model profile remains the untuned control by default.

## Direct mode is a group decision

M1 Pro offers direct mode automatically. M4 Pro defaults to host staging.
With these defaults, adding an M4 Pro to a pair of M1 Pros makes **all
three** use host staging. To try direct mode, pass `--gpu-direct on` on the
M4 Pro rank. Leave the M1 Pros on `auto`. Use `--gpu-direct off` to force
host staging.

A dry run can show only the local request. At startup each worker prepares
its buffers. The [communicator](../ggml-agx/ggml/comm.cpp) checks every
rank's offer, slot size and slot count. If any rank cannot participate, all
use host staging. A striped two-cable pair always uses host staging. Check
the `[ggml-agx comm] rank … ready` line for `mode=direct` or
`mode=host-staged` on every worker. Even in direct mode,
some individual reductions can use the host path. See the
[per-operation trace](../ggml-agx/README.md) for the `gpu` field.

## M1 Pro pair

Two M1 Pros ran Qwen4 with the tuned profile and direct communication.
The [benchmark report](BENCHMARKS.md) and [recorded timings](../measurements/qwen4.json)
identify the build, workloads and CPU comparisons. These measurements
predate the current repository layout. They cover the combined configuration.

## M1 Pro dense kernels

For Muse Glimmer, add `--tune FAST_DENSE=1` to `solo` or to each M1 Pro
`rank`. Use `--profile generic` on the ranks. The client reads the GGUF
metadata and needs no tuning flag. Omit the switch to run the control.
The launcher reports the experiment on stderr and `--dry-run` shows the
setting. A direct plugin user can set `GGML_AGX_FAST_DENSE=1`.

Only M1 Pro (`t6000`) allows this experiment. M1, M1 Max and M2 share
the `g13s` pack but cannot select these kernels, even through the
environment. The planner keeps the ordinary kernel for ineligible
shapes or a missing specialization. This choice is independent of
graph fusion and GPU-direct.

On 23 December 2026, M1 Pros with 32 GB each ran Muse Glimmer 1.5 30B
Q4_K_M on `1150238` with llama.cpp `3de8c5a7`. This build predates
the chip check and launcher switch. Each setup ran the [six prompts](../measurements/varied.json)
once, generating 256 tokens per prompt with greedy sampling and no
drafting. All six reply hashes matched across all four runs.

| Setup | Off (tokens/s) | On (tokens/s) | Change |
| --- | ---: | ---: | ---: |
| One Mac | 6.27 | 7.26 | +15.8% |
| Two Macs, GPU-direct | 10.73 | 11.94 | +11.3% |

Accuracy against an FP32 CPU reference over 2,040 scored positions
is shown as mean KL divergence ± standard error and top-1 agreement.

| Setup | Batch | KL off | KL on | Top-1 in both runs |
| --- | ---: | ---: | ---: | ---: |
| One Mac | 1 | 0.002102 ± 0.000088 | 0.002108 ± 0.000089 | 98.039% |
| Two Macs | 1 | 0.002105 ± 0.000089 | 0.002107 ± 0.000089 | 98.039% |
| Two Macs | 512 | 0.002100 ± 0.000089 | 0.002100 ± 0.000089 | 98.088% |

The finished switch was then run on two M1 Pros through `mesh.py rank
--profile generic`, with llama.cpp `c0422e38`. The prompts and settings
were the same, and the Macs cooled to 60 °C before each prompt. The KL
runs decoded one token at a time and compared with a CPU run of the
same file over 2,040 positions.

| Model file | Off (tokens/s) | On (tokens/s) | Change | Same replies | KL off | KL on | Top-1 in both runs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Q4_K_M | 10.10 | 11.17 | +10.6% | 6 of 6 | see above | 0.002107 ± 0.000089 | 98.039% |
| Q8_0 | 7.42 | 9.07 | +22.2% | 4 of 6 | 0.000828 ± 0.000056 | 0.000827 ± 0.000056 | 98.725% |

The new kernels round differently, so greedy Q8_0 replies can take a
different wording. Two of the six did, and repeating the run gave the
same text. The KL shows no measurable loss of accuracy.

Qwen4-35B-A3B UD-Q4_K_XL gave the same six 1,024-token replies with the
switch on as without it, with no speed gain beyond the variation between
runs. Leave it off for that model. Other models, and long prompts with
the switch on, have not been tested.

## Other M1 Pro switches

More kernels and link modes sit behind switches of their own. All are
off by default and none belongs to a profile, so a run that omits
`--fast-dense` and `--tune` selects the same launcher settings and
environment variables as before (note that GPU-direct wait shaders in
this build use a shorter ~1.2–1.5 s single-wait budget even without
`--fast-dense`; see [Fixed 2-second GPU fence timeout](KNOWN-ISSUES.md#fixed-2-second-gpu-fence-timeout)).
The new kernel switches apply to M1 Pro (`t6000`, `g13s`) only. Outside
the measured `--fast-dense` Muse `Q4_K_M` configuration below, every
individual switch (`Q36_TURBO`, `DFLASH_TURBO`, `ID_Q8_FAST`,
`ID_Q4K_V3`, `TILE_Q4_0`, `FAST_PREFILL`, `DEQUANT_GEMM`, `ATTN_BATCH`,
`SOLO3`, `DENSE_FUSE`, `Q4K_V3` and `FAST_Q56K`) is **experimental**:
no speed claim is made for individual switches, and you should compare
output against the CPU before relying on them.

### Fast dense bundle (`--fast-dense`)

On tested M1 Pro (`t6000`, `g13s`) only, `./mesh.py rank --fast-dense`
and `./mesh.py solo --fast-dense` enable the combined M1 Pro dense
stack with one opt-in flag instead of passing each switch separately.
The option stays off by default. The launcher rejects `--fast-dense` on
every other chip (M1, M1 Max, M2, M2 Pro, M2 Max, M3 Pro, M4, M4 Pro
and M4 Max) and on `--profile qwen4`. On `rank`, omitting `--profile`
with `--fast-dense` selects `--profile generic`.

`--fast-dense` can be launched with `Q8_0` or other dense models on
`--profile generic`, **but only Muse Glimmer 1.5 30B `Q4_K_M` on two
10-core M1 Pros (equal split, 512-token replies, no drafting) has been
checked for speed and accuracy**; see [Opt-in `--fast-dense` on two M1
Pros](BENCHMARKS.md#opt-in---fast-dense-on-two-m1-pros-muse-glimmer-15-30b-q4_k_m).
Other chips, `Q8_0` with `--fast-dense`, other dense models, long
conversations and unequal splits have not been tested. `agx-mesh`
itself does not monitor heat and has no temperature limit; our test
script stops runs at 95 °C, and we have not tested past that point.
Under the Macs' automatic fan control (where the fans start late and
slowly — staying at 0 rpm idle around 55 °C and even after about two
minutes above 65 °C up to 83 °C, before both Macs' fans came on within
about four minutes at roughly 2,300 and 2,500 rpm out of ~5,800–6,200
rpm), a 1,024-token Muse reply reached our test script's 95 °C stop on
both builds: the baseline on a short prompt at about token 720, and
`--fast-dense` on the 1,583-token prompt after 950 tokens (different
prompts, so not a direct comparison).

- **`rank --fast-dense` (GPU-direct active):** sets `PLAN_CACHE=1`,
  `BARRIER=0x174`, `JOIN_CDM=1`, `ELIDE_BARRIERS=1`, `CACHE=1`,
  `EARLY_CUT=1`, `PREFILL_SHARED=1`, `FAST_DENSE=1`, `Q4K_V3=r8`,
  `DENSE_FUSE=1`, `FAST_Q56K=1`, `SOLO3=1`, `FAST_PREFILL=1,gu`,
  `ATTN_BATCH=1`, `DEQUANT_GEMM=1`, plus `COMM_DIRECT=1` and
  `COMM_DEFER=1` (deferred submission — at most one GPU wait per
  submitted job, with no multi-reduction chaining). With
  `--gpu-direct off`, it keeps host staging and omits all direct-mode
  `COMM_*` switches.
- **`solo --fast-dense`:** sets the same compute, cache, plan-cache,
  prefill and fusion switches plus `QUEUE_DEPTH=4`, with no `COMM_*`
  switches.
- **`--no-fusions` and `--tune`:** `--no-fusions` still sets
  `GGML_AGX_DISABLE_FUSIONS=1`, and any `--tune NAME=VALUE` (or empty
  `NAME=` to unset) overrides individual switches cleanly.

### Individual `--tune` switches (experimental)

All individual switches below are **experimental**, off by default, and
carry no published speed claim. They follow the `FAST_DENSE` policy:
M1, M1 Max and M2 share the `g13s` pack but cannot select these kernels,
even through the environment, and no other target has them. On M1 Pro
the launcher passes on only what `--fast-dense` or `--tune` names:

| `--tune` name | Values | Selects |
| --- | --- | --- |
| `DENSE_FUSE` | `1` | Fused single-token steps of a dense decoder block. `DENSE_FUSE_FFN=0` leaves its FFN unfused. |
| `Q4K_V3` | `1`, `2` or `r8` | Other single-token Q4_K kernels where `FAST_DENSE=1` applies. |
| `FAST_Q56K` | `1` | Single-token Q6_K and Q5_K kernels. |
| `ID_Q8_FAST` | `1` or `gu` | Routed Q8_0 expert kernels. |
| `TILE_Q4_0` | `1` | A four-column tile for dense Q4_0 products. |
| `SOLO3` | `1`, or a list of `post`, `norm`, `attn`, `block` | Single-token decode kernels on top of `DENSE_FUSE`. `block` is one launch for the four projections of an attention block. |
| `FAST_PREFILL` | `1`, `1,gu` and [mmr options](../ggml-agx/ggml/backend.cpp) | Batched Q4_K, Q8_0 and Q4_0 products on the matrix-unit kernels of `mmr.comp`. |
| `DEQUANT_GEMM` | `1`, `all` and [dqg options](../ggml-agx/README.md#decode-once-kernels-ggml_agx_dequant_gemm) | Decode-once kernels for wide batches. |
| `ID_Q4K_V3` | `1` | Routed Q4_K expert kernels. The dense K=4096 route follows them: `Q36_FAST=0` keeps it off and `Q36_FAST=1` selects it alone. |
| `DFLASH_TURBO` | `1` | Kernels for the DFlash drafter and Muse, and operations the backend otherwise leaves to the CPU. |
| `Q36_TURBO` | `1`, optionally followed by `pair_id_mmr`, `all` or `noidmmr` | Kernels and fusions for Qwen3.6-35B-A3B. |
| `ATTN_BATCH` | `1`, or a list of `bn8`, `bn16`, `nosplit`, `split`, `min=<n>` | Batched attention for heads of 128. |

A direct plugin user sets the same names with the `GGML_AGX_` prefix.

`./build.sh pack g13s` builds all twelve G13S opt-in kernel families
(`DENSE_FUSE`, `Q4K_V3`, `FAST_Q56K`, `ID_Q8_FAST`, `TILE_Q4_0`,
`SOLO3`, `FAST_PREFILL`, `ID_Q4K_V3`, `DFLASH_TURBO`, `Q36_TURBO`,
`ATTN_BATCH` and `DEQUANT_GEMM`) into `ggml-agx/build/pack-g13s.bin`,
followed by `./build.sh plugin g13s`. Their kernels follow those of the
ordinary pack, which stay the same bytes in the same place, and have no
effect when their switches are off. Non-G13S targets (`g14x`, `g15s`
and `g16s`) do not build these G13S-only families.

Runtime and link switches are also selectable through `--tune`:

- **Chip-neutral runtime switches (`rank`, `solo`, `probe`):**
  `PLAN_CACHE` (`0`, `1` or `verify`), `QUEUE_DEPTH` (`0`..`64`),
  `COMMAND_BUDGET_MB` (`1`..`65536`) and `FENCE_WAIT_MS`
  (`1`..`600000`). `PLAN_CACHE=1` keeps the plan of a graph that
  repeats tensor for tensor, and `verify` plans every graph anyway and
  stops when a saved plan differs.
- **GPU-direct link switches (`rank` only):** `COMM_FUSE_MARK` and
  `COMM_COHERENT_WAIT` (gated on `GPU_DIRECT`), and `COMM_DEFER` (gated
  on `GPU_DIRECT` and `DEFER`). Multi-reduction chaining and fast-wait
  overrides (`COMM_ONE_SUBMIT`, `COMM_FAST_CHAIN`, `COMM_RING`,
  `COMM_FAST_SCAN`, `COMM_FAST_MARKLESS`, `COMM_FAST_PIN` and
  `COMM_FAST_WAIT`) are not exposed through `mesh.py`; the launcher
  keeps GPU-direct ranks on deferred submission (at most one GPU wait
  per job) so a chain of exchanges cannot accumulate past the 2 s GPU
  fence timeout. The link switches are local to a rank: the wire is the
  same, and the peer need not use them.

## Mixed model run

On 23 December 2026, two M1 Pros and one M4 Pro ran Qwen4-35B-A3B
UD-Q4_K_XL on `d4bf6fa` with its pinned llama.cpp, `3de8c5a7`. With all
three ranks staging through the CPU, six 1,024-token replies averaged 9.97 tokens/s. The kernel logs were clean.
The text differed from the two-Mac run. This speed test did not measure
accuracy against a CPU reference. Raw logs for the mixed-chip tests are
unpublished.

## Experimental M4 direct

On the same three Macs, requesting `--gpu-direct on` on the M4 Pro let all
three workers negotiate direct transfers and deferred submission. Three
short replies completed with clean kernel logs. The operator stopped the
longer run early because it was slow.

Qwen4 has two key/value heads. With three workers, one can get an empty
share. RPC clients before llama.cpp `c0422e38` then fell back to copies
over TCP for that reduction, even if the group negotiated direct mode.

The pinned `c0422e38` keeps those reductions on the link.
With it, direct mode and equal shares, the same six prompts ran
at 29.45 tokens/s and all six output hashes matched the host-staged run.
Both the RPC code and transfer mode changed, so this comparison cannot
isolate the benefit of either.

With the same llama.cpp and direct mode, assigning half the work to the M4 Pro
(`--split 1 1 2`) gave 33.03 tokens/s. The hashes changed with the split.
The [matched comparison](#m4-pro-validation) below kept this split fixed.

## Direct link test

In a one-cable test on 19 December 2026, an M1 Pro and an M4 Pro reduced
an 8 KiB F32 tensor without a model. Direct mode with deferred submission
gave exact sums on both ranks, including batches of 16 reductions, with
clean kernel logs. Two separate single-submission trials failed. These
measurements predate this release. The raw logs are unpublished.

## M4 Pro fusion checks

A 20-core M4 Pro (`t6040`, G16S) passed
[`./build.sh test-fusions-gpu g16s`](BUILDING.md#checking-a-fusion) with
the seven algorithms below and again with the shared expert projection.
The test requires the expected kernel to run and compares fused and
separate results with ggml on the CPU. It includes uneven three-way splits,
an empty KV share and a final node without the compute flag. It also
checks the top-k indices and the separate projection when the gate is
disabled. No model or second Mac is needed. The operator reported clean
kernel logs after both tests.

## M4 Pro validation

On M4 Pro the `qwen4` profile automatically enables
[`VERIFY_FUSE`](#verify-wave-1), [`VERIFY_FUSE2`](#verify-wave-2),
[`VERIFY_FUSE3`](#verify-wave-3), [`WEIGHTED8`, `PREFILL_HC` and
`PREFILL_SHARED`](#prefill-checks), and [`FAST_SEL`](#radix-selection).
All packs contain the shaders. They stay off on untested chips.

Two M1 Pros and an M4 Pro ran Qwen4-35B-A3B UD-Q4_K_XL on 23 December
2026. The split was `1 1 2`, the M4 Pro requested `--gpu-direct on` and
all three ranks reported direct mode. Every Mac used the pinned
llama.cpp (`c0422e38`) in every speed and accuracy run. It keeps
[reductions with an empty KV share](#experimental-m4-direct) on the link.
Each configuration ran once for speed and generated 1,024 tokens for
each of the [six prompts](../measurements/varied.json). The kernel logs
were clean after every run.

| M4 Pro configuration | Overall tokens/s | Replies identical to control |
| --- | ---: | ---: |
| Original settings on `d4bf6fa` | 33.29 | Control |
| Chip table with original settings | 34.55 | 6 of 6 |
| Seven general settings | 33.33 | 6 of 6 |
| Seven plus `SHARED_GATE` | 31.98 | 0 of 6 |

The seven settings gave the same output with no measured gain in this
three-Mac setup. One run per configuration cannot resolve small speed
differences. The [shared expert projection](#shared-expert-gate) changes
the order of FP32 additions. It changed all six replies and showed no speed
benefit here. It stays off by default on M4 Pro. Use
`--tune SHARED_GATE=1` on that worker to try it. The M1 Pro keeps its
original gate setting.

The [CPU comparisons](BENCHMARKS.md#accuracy) used 16 chunks of 512 tokens
for each batch size. Lower mean KL indicates closer agreement with the CPU
distribution. Top 1 is the fraction of matching top token choices.

| M4 Pro configuration | Batch | Mean KL | Top 1 |
| --- | ---: | ---: | ---: |
| Original settings | 4 | 0.032674 ± 0.001581 | 90.417% |
| Seven general settings | 4 | 0.032674 ± 0.001581 | 90.417% |
| Seven plus `SHARED_GATE` | 4 | 0.032415 ± 0.001514 | 90.368% |
| Original settings | 1 | 0.031945 ± 0.001439 | 90.980% |
| Seven general settings | 1 | 0.031945 ± 0.001439 | 90.980% |
| Seven plus `SHARED_GATE` | 1 | 0.032356 ± 0.001534 | 90.662% |

The seven settings matched the control to the reported precision in all
16 chunk summaries at both batch sizes. With the gate enabled, mean KL
stayed within the control's reported error. The chip table alone had no
separate accuracy run. Accuracy on three Macs has only been measured
with this split and direct mode.

### Repeating the comparison

Keep the three machines, model, split, transport and llama.cpp build
fixed. Change only the M4 Pro worker's settings. Check the prompt hashes,
throughput, worker and kernel logs, and [CPU agreement](BENCHMARKS.md#accuracy).
For the original settings, clear all eight flags on that worker.
`--no-fusions` alone leaves radix selection enabled.

```sh
--tune VERIFY_FUSE= --tune VERIFY_FUSE2= --tune VERIFY_FUSE3= \
  --tune WEIGHTED8= --tune PREFILL_HC= --tune PREFILL_SHARED= \
  --tune FAST_SEL= --tune SHARED_GATE=
```

## Earlier M4 Pro measurements

These M4 Pro tests used earlier plugins, before the checks for scaled
matrix products and readers of in-place views. They explain why the
algorithms were selected for testing. The raw logs are unpublished.
See [the matched comparison](#m4-pro-validation) for the current algorithms.

### Verify wave 1

`VERIFY_FUSE` combines short chains including normalization, elementwise
operations, routing and expert sums. The M4 Pro produced the same 324
output hashes with and without fusion. Qwen4-35B-A3B also ran on a single
M4 Pro with three draft tokens and full barriers.

### Verify wave 2

`VERIFY_FUSE2` adds seven matchers including batched copies, row operations
and a larger router. The M4 Pro's fused and separate unit-test outputs
matched byte for byte. For a 2,387-token prompt, Qwen4-35B-A3B produced
the same 256 greedy tokens as the control and accepted 178 of 228 draft
tokens.

### Verify wave 3

`VERIFY_FUSE3` adds a gated residual update with gain, normalization with
RoPE and a Q8 projection with SiLU. All 828 output hashes agreed on M4 Pro.
The Qwen4-35B-A3B run matched the control's text hash and draft acceptance.
The base Q8 fusion is independent of the `VF3_Q8` kernel choice.

### Prefill checks

`WEIGHTED8`, `PREFILL_HC` and `PREFILL_SHARED` combine expert weighting
and addition, gated residuals with RMS gain, and shared expert gating.
The M4 Pro tests covered random inputs, reversed views, intermediates
with other readers and incomplete batches. The four gate configurations
gave matching hashes.

### Prefill model comparison

At batch 512 on M4 Pro, enabling all three prefill switches for Qwen4
preserved the control's reported agreement with the CPU. Mean KL was
0.030997 and the most likely token matched 90.711% of the time.

### Radix selection

`FAST_SEL` uses radix selection for top-k. The M4 Pro tests matched the
reference even on ties and nonfinite values. The selector alone ran
1.89× faster at 2,387 entries and 5.78× faster at 9,998. A separate
Qwen4-35B-A3B test also used radix selection.

### Shared expert gate

`SHARED_GATE` folds the projection into the sigmoid, multiplication and
addition. On M4 Pro, a configuration using the FP32 shader matched the
control's 512 greedy Qwen4-35B-A3B tokens. The shader changes the order
of the FP32 sum. Compare KL separately because matching text can hide
a change in logits.

### Barrier stress

The M4 Pro passed 200,000 iterations of a barrier-elision stress test
including two concurrent processes. The deliberately unsafe control
failed every time. A model run also matched the control's greedy text.
Repeat the stress test and positive control on the current build before
enabling elision on M4 Pro.

## Untested

The [Testing your Mac guide](TESTING-YOUR-MAC.md) explains how to
send a read-only report and which checks apply to each Mac.

An untested entry has no recorded hardware run for that chip and feature.
Some features are absent from the pack or runtime for that target. For
example, G16S has fewer command slot bits, and the graph cache is compiled
out. A missing entry makes no claim about a silicon limitation.

Chips marked `OPT_IN` require `AGX_ALLOW_UNVALIDATED=1`. This keeps both
GPU self-checks and the pack checks. These chips use full barriers, separate
command streams, unfused operations and host staging. M1, M1 Max and base M2
previously inherited the M1 Pro's automatic settings through `g13s`. The
conservative defaults may be slower. With the Qwen4 profile on those chips,
an explicit kernel selection such as `--tune Q8_VERIFY=1` is allowed with a
warning. Requests that conflict with native restrictions, including
`--gpu-direct on`, produce an error.

### M3 Pro

**G15S has never run on hardware in this project.** The `g15s` pack is for
T6030 only. The driver must report one die, two clusters, ten core slots per
cluster, USC generation 3 and HAL generation 0. The number of active cores
can vary. The [volunteer guide](TESTING-YOUR-MAC.md#m3) starts with a
read-only report. The probe requires `AGX_ALLOW_UNVALIDATED=1`. Model
accuracy, stability and speed are unknown.

The two firmware interfaces both report HAL 0. Aurora's
[legacy driver](https://github.com/omacom/linux-aurora/blob/18caeca808316c32f1d53c90d917a5cb3a557261/drivers/gpu/drm/asahi/g15/params.rs#L126-L140)
uses the old layout. The [newer driver](https://github.com/omacom/linux-aurora/blob/18caeca808316c32f1d53c90d917a5cb3a557261/drivers/gpu/drm/asahi/g16/params.rs#L118-L140)
reports `DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH` (bit 47) when the
firmware takes HAL200 launches. The runtime selects that format only when
the bit is set. The driver version, Mac model and command line cannot
override it.

The [pinned Mesa](../agx-runtime/mesa.lock) generates both templates in
`src/asahi/lib/agx3_compute_program_core.c`. The legacy template retains
the subkernel bits for one-dimensional grids. Both use the full G15
visibility barrier (`0x600215fe`). Offline tests check the built-in programs
and each shader's dispatch in both layouts, including the last argument
slot. These tests inspect commands and simulate submissions. They do not
execute GPU instructions. Fusions, tuning, barrier elision and GPU-direct
are disabled. A group including the M3 Pro uses host staging.

Other M3 chips remain refused.

- **Base M3 (G15G)** has a different VM reservation. Mesa also marks it
  as requiring scheduling stalls. The pinned compiler emitted identical
  shader code for G15G and G15S on all 180 kernels in an offline comparison.
  Whether G15G requires additional instructions here remains unresolved.
- **M3 Max (G15C)** needs the four-cluster helper page, core-mask checks
  and a driver that can start the GPU on that firmware.
- **M3 Ultra (G15D)** needs separate validation of cross-die execution and
  memory visibility.

## Check a Mac locally

On Linux, start with `python3 chip_report.py` for the read-only inventory.
For a chip already listed in [chips.def](../agx-runtime/chips.def), use the
[build prerequisites](BUILDING.md#shader-tools-on-omarchy) and the cached
Mesa archive from a pack build (`AGX_RUNTIME="$PWD/agx-runtime"
ggml-agx/generate.sh compiler` also fetches it). No model, llama.cpp checkout or network is needed for
the check. Close other GPU jobs first. On unvalidated hardware a bad
launch could hang the GPU. Run this only if you want to try it.

```sh
AGX_ALLOW_UNVALIDATED=1 python3 chip_report.py --self-check chip.json
```

The command takes the launcher's GPU lock, rebuilds the compiler from
the local cache and builds a small program against the runtime. With a
trusted compiler built from this revision you can instead append
`--compiler path/to/agx-spirv` for the matching target and provide the
pinned headers in `agx-runtime/build/uapi`. The check uses the selected [Apple render node](HARDWARE.md#check-each-machine-first)
for all trials. Unknown chips and conflicting topologies stop before
submission. The runtime still checks the driver interface, VM and pack.
On an opt-in chip, opening the device also runs the existing matrix-vector
and chained-add checks.

Six small shaders exercise addition with an indexed push constant, a
half-precision round trip, row sum, softmax, RMS normalization and an
affine Q4 matrix product. Each uses output binding 27 and two argument
slots. The runner checks every output against a double-precision CPU
reference and checks inputs and guard words. It then reruns addition
with each recorded work-group budget and one extra group in a second
submission. A recorded Q4 tile changes the rows per group and the inner
loop step. These trials test the numbers on simple workloads. They do
not establish the fastest settings, test an upstream cooperative kernel,
qualify a model or enable any feature.

The half-precision check uses a `float16_t` conversion, which rounds to
nearest. `packHalf2x16` truncates with the pinned Mesa, as GLSL allows. Use
the conversion when a shader writes half-precision results. The check hides
the 16-bit value from the optimizer, which otherwise drops the round trip.

A nonzero exit means the run failed. The local JSON records the last
stage, completed checks, numeric GPU facts, kernel hashes and successful
trial values. It excludes host and user names, serials, addresses,
command output and paths. Nothing is uploaded. Review the file before
sharing it. No launcher reads a local result as permission to run.

## Add a chip

1. Get a read-only report. Compare the ID, generation, variant, dies,
   clusters, USC and HAL with the pinned Mesa tables in
   `src/asahi/lib/agx_chip.c` and `agx_chip.h`. Use the driver's enabled
   core masks for the actual bin. Slots per cluster include disabled cores.
2. Check the instruction encoding, scheduling, VM window, helper page,
   launch words and barriers against an existing target. If they differ,
   build a new target before allowing a launch. Keep multi-die chips out.
   A matching generation alone is insufficient.
3. For a match, add one exact `CHIP` row with `OPT_IN` and `NO_TEST`.
   Leave capabilities absent. Add positive and refusal cases in
   [test-chips.c](../agx-runtime/tests/test-chips.c). Run
   `make -C agx-runtime TARGET=g13s check check-mock` for each of the four
   targets, substituting its name. Run `python3 -B -m unittest` too.
4. Optionally add `TUNE` rows from a measurement on that exact chip.
   Include the value, `SEED` and a source. Omit missing values. Request
   one local check using the command above. Keep chip access, individual
   capabilities and tuning decisions separate.

### Using the chip table from other code

Use [runtime.h](../agx-runtime/include/agx-runtime/runtime.h) and link
`libagx-runtime.a`. No ggml headers are required. After `ba_open`,
`ba_get_chip(dev)` returns the detected ID, name, target, generation,
variant, cluster count, slots per cluster and enabled cores.
`ba_get_tuning(dev, BA_WORK, 0)` returns a pointer with `value`, `tested`
and `source`, or NULL. Pass 1 only for an explicit seed trial. In Python
use `chip_caps.CHIPS["t6030"].setting("WORK", allow_seed=True)` for that
same trial. Use an exact device identity for tuning. A pack preview is
only a launcher policy preview.

The [omarchy-mlx license](omarchy-mlx-LICENSE) covers the imported data
from v0.7.58, under `overlay/mlx/backend/omarchy/`. In `encoder.h`,
`kBatchWorkCalibration` counts work groups for dense decode, prefill,
MoE decode and affine-Q4 MoE decode, respectively `WORK`, `PREFILL_WORK`,
`MOE_WORK` and `MOE_Q4_WORK`. Upstream zeros mean fallback and have no
row here. `QMM_ROWS` and `QMM_STEP_K` describe the 64-row prefill case in
`qmm_prefill_select.h`, SG4 on G13G/G13C/G14C and non-SG4 on G16S.
The original workloads ran through Vulkan. These seeds have no effect on
ggml plans. Even M2 Pro and M2 Max, which share a pack, have independent
results. M2 Pro has no seed.

To mark a value tested, review the report and commit it under
`measurements/chips/`. Edit only that tuning row, replacing `SEED` with
`TESTED` and the source with the relative report path. Keep the upstream
provenance in the review. The Python reader checks the report's schema,
chip, target, successful completion and exact trial value. Run the tests
and rebuild the runtime, which compiles the table into the library.
Require separate measurements on the intended workload before choosing
a performance default.

## Shader arguments and offline checks

The original eight addresses, 128 push bytes, group counts, pack header,
magic and 256-byte argument stride are unchanged. Bit 31 of the kernel
mask (`BA_EXTENDED`) tells the loader to copy two more pointers into
unused slot space. Old runtimes reject that bit. Dynamic 32-bit push
loads use the current slot's push address with a bounded byte offset.
Constant loads still use immediate uniform indices. Bindings 8 through
30 use a separate address table allocated on first use. Pass a zeroed
`struct ba_extra` with `buffers[binding - BA_MAX_BINDINGS]` filled in
to `ba_record_extra(dev, kernel, args, &extra, 1)` whenever
`kernel->mask & BA_EXTRA_MASK` is nonzero. Ordinary recording rejects
missing addresses. This supports one buffer per binding in set zero.
Descriptor arrays and larger push blocks remain unsupported.

`python3 -m unittest test_chip_support` runs the same scalar GLSL bodies
as C++ against the double references. Set `AGX_TEST_COMPILER` to an
absolute compiler path to include the SPIR-V tests. Repeat with each
target. CPU arithmetic exercises the algorithms, indexing and packed
data. It cannot check Mesa code generation, GPU cache visibility,
the loader or firmware execution.

The offline sweep used 1,645 literal `omarchy_shader` variants from
omarchy-mlx v0.7.58, `glslc -O --target-env=vulkan1.3` with their
definitions, then `agx-spirv --views`. The local glslc lacked
`GL_EXT_bfloat16`, leaving 1,567 SPIR-V modules. Each row below counts
successful compilations before and after the changes. No successful
module regressed.

| Target | Base 4fee04e | Updated | Output |
| --- | ---: | ---: | --- |
| g13s | 1083 | 1505 | kernel record |
| g14x | 1083 | 1505 | kernel record |
| g15s | 1067 | 1434 | kernel record |
| g16s | 1067 | 1434 | kernel record |
| G17G | 1091 | 1525 | ISA only |
| G18G | 1091 | 1520 | ISA only |

For the last two rows, compile the wrapper with `BA_G16` and
`BA_COMPILE_ONLY=AGX_CHIP_G17G` or `AGX_CHIP_G18G`. The base needed the
same target selection, Mesa matrix flags and raw binary output added
for comparison. Never load probe output as a pack.

[The small indexed example](../agx-runtime/tests/general/indexed.comp)
reproduces the earlier G13S crash in Mesa's `emit_cf_list`. Depending
on the Mesa build it can also fail with `Unhandled intrinsic store_deref`.
Matrix lowering creates indexed temporaries after preprocessing. The
wrapper now lowers them to branches and SSA before code generation.
With `-DCOLS=16` the example instead tests refusal of a rectangular tile.
Mesa's `agx_nir_lower_cmat.c` requires square 8 or 16 tiles, and integer
8-bit products require native GEMM16. Of the original 16 G13S segfaults,
10 now compile, three rectangular and two integer cases are refused,
and one large Q4 variant still fails Mesa compilation. Two additional
rectangular cases that aborted now fail cleanly. The sweep had no signals.
Other failures include the push-size and type checks, compiler failures
and scratch or staging restrictions. No checks were relaxed to accept
unsupported launches.

## M5 and M6 launch work

**Both are refused, including with opt-in.** The G17P encoding profile
used for M4 Pro is different from the G17G/S/C M5 family. These references
are relative to the [pinned Mesa](../agx-runtime/mesa.lock) source.

- Check the exact driver contracts in `src/asahi/lib/agx_chip.c`,
  `agx_params_m5_supported` and `agx_params_g18g_bringup_supported`.
  Both require USC 3 and currently report HAL 300. T6050 covers both
  G17S and G17C. Before admitting those chips, extend the current
  SoC-only policy key to distinguish variants and cluster counts.
- M5 needs AGX3C code, a cluster-dependent helper lead from
  `src/asahi/lib/agx3_code_container_core.h`, and the same cluster count
  in the IOTO loader. Follow `hk_m5_compute_program_generate` and
  `hk_m5_compute_launch_bind` in `src/asahi/vulkan/hk_cmd_dispatch.c`.
  Use the M5 native bind and dispatch helpers with the device ordering
  scope. Match `hk_queue.c` for storage declarations via
  `DRM_ASAHI_SET_COMPUTE_RESOURCES` and feature-gated visible completion.
- M6 needs the G18G AGX3D shader transcode in
  `src/asahi/compiler/agx_compile.h` and `agx3_transcode.c`, the 0x640-byte
  G18G helper lead and `agx3_g18g_compute_program_generate`. Transcode the
  IOTO separately with `agx3_transcode_agx3d_ioto`. Follow the G18 path in
  `hk_cmd_dispatch.c` for G17G native bind, 1D and shared-memory bits,
  inline strong flags=5 barriers, stream limits and termination.
  Where the driver advertises G18 resources, merge per-stream maxima
  and use the local dimensions of the largest thread group for the
  versioned `drm_asahi_cmd_compute_g18` suffix. See `hk_queue.c` and
  `include/drm-uapi/asahi_drm.h`.
- Add distinct target formats in [abi.h](../agx-runtime/include/agx-runtime/abi.h),
  generate the helper pages and startup kernels in
  [generator](../agx-runtime/generator/), and add loaders, relocation tests
  and dispatch templates alongside [compile-agx3.h](../ggml-agx/ggml/compile-agx3.h).
  Verify VM layout, queue resources, argument replays, barriers and
  completion in [agx.c](../agx-runtime/src/agx.c) and
  [runtime.c](../agx-runtime/src/runtime.c). Add build and report tool
  mappings and mock refusal tests before the first controlled hardware run.

## Recording a new result

1. Check the pack's encoding and the [runtime requirements](../agx-runtime/README.md).
   Add an exact `CHIP` row with `OPT_IN` and `NO_TEST` for a compatible
   new chip. Omit capabilities until they have been investigated.
2. Record the chip, build, topology, flags, test and outcome here. Give
   the result an `EVIDENCE` key with `MODEL`, `NO_MODEL` or `UNTESTED`.
   A capability can cite more than one result.
3. Set the policy for that exact chip and feature separately. Recheck the
   [planner](BUILDING.md#checking-a-fusion), worker logs, CPU accuracy and
   speed before changing defaults. Run `python3 -B -m unittest` and the
   [runtime checks](../agx-runtime/README.md#checks) for all four targets.

## Proposed qualification for model features

The local check above covers small general shaders. A future model check
could exercise each eligible algorithm against the separate plan and CPU. Require proof that the intended
kernel ran. Record only passing features, keyed to the exact chip, GPU
configuration, driver and ABI, plugin hash and pack hash. Any change or
missing result would restore conservative defaults. A cached result would
never override a driver refusal, an incompatible pack or the opt-in requirement.
Barrier elision would need its own concurrent stress test, and GPU-direct
would still need a group test. Neither follows from a local fusion result.

## M4 tuning with existing measurements

An earlier single-M4 Pro test combined FP32 kernel variants on
Qwen4-35B-A3B UD-Q4_K_XL with three draft tokens. It ran at about
80.9 tokens/s against 75.4 for the control, with the same 512 greedy
tokens. Retest those choices separately. The tuned M1 Pro
`Q8_VERIFY`, `Q8_PAIR` and `EXPERTS_W4` paths are excluded on G16S.
`RMS8192`, `F32_VERIFY`, `BF16_VERIFY`, `MM_TILE`, `REGCMAT`, `VF3_Q8`,
`EXPERT_GU`, `Q8_GU`, `Q6_DOWN_OCC` and `Q8V_SEL` select specific
implementations, precision or tile sizes. Keep them separate from the
general algorithms and from command encoding, joining and caching.
