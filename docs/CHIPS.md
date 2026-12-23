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
   [runtime checks](../agx-runtime/README.md#checks) for all three targets.

## Proposed qualification for untested chips

This is a proposal only. An explicit local check could take the GPU lock,
run the existing driver and pack self-checks, then exercise each eligible
algorithm against the separate plan and CPU. Require proof that the intended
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
