# Speed and accuracy on two M1 Pros

For the separate single-Mac MLX experiment, see [MLX on one M1 Pro](MLX.md). The llama.cpp results below use different models and workloads.

Two 32 GB M1 Pros with 16 GPU cores, running Omarchy 4.6.1 (Arch Linux ARM, `linux-aurora` kernel 7.3.0-11, Aurora DRM 1.0.0) with an 88% GPU memory limit, joined by one Thunderbolt cable. Every "release" number comes from one build, made on 22 December 2026 before `agx-runtime` and `ggml-agx` were moved into this repository. Its kernel pack has sha256 `d0e1318549aca1ee…` and its plugin `7c2c7d562012465e…`; [measurements/qwen4.json](../measurements/qwen4.json) holds both in full with the raw timings, and [measurements/macos.json](../measurements/macos.json) the rest. Since then this repository gained the M2 Pro and M2 Max target, one shared chip table and a launcher for more than two Macs. A build with the M2 change scored and ran the same where we checked it. The numbers have not been measured again on the merged layout. No other chip has been measured.

"Stock" is llama.cpp's Vulkan backend on the same two Macs, with layers split between them over TCP. The build used for speed differs from upstream only by an extra transport that stayed switched off. The build used for accuracy also has RPC changes that the layer split does not use, and a small Vulkan memory-safety fix. Neither changes how anything is calculated.

## Speed

Qwen4-35B-A3B UD-Q4_K_XL, six different prompts, 1,024 generated tokens each, greedy decoding. Tokens per second:

| Setup | how-to | code | story | explainer | advice | maths | Overall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Two Macs, 3 draft tokens** | 33.5 | 47.2 | 33.8 | 37.2 | 39.8 | 52.4 | **39.6** |
| Two Macs, no drafting | 34.7 | 34.8 | 34.4 | 34.8 | 34.8 | 34.8 | **34.8** |
| One Mac, 3 draft tokens | 25.2 | 33.0 | 24.9 | 28.9 | 31.4 | 36.6 | **29.4** |
| One Mac, no drafting | 24.3 | 24.4 | 24.4 | 24.4 | 24.4 | 24.5 | **24.4** |
| Stock, two Macs, no drafting | 19.1 | 19.2 | 19.1 | 19.1 | 19.1 | 19.2 | **19.2** |
| Stock, two Macs, 3 draft tokens | 12.7 | 15.5 | 12.4 | 14.1 | 13.8 | 17.8 | **14.2** |

"Overall" is all tokens divided by all decode time. Best setting against best setting, the release is **2.1× stock**. Drafting makes stock slower here, so comparing both with drafting on would give 2.8×. With drafting off on both sides it is 1.8×. A second Mac makes the release 1.34× as fast as one.

**Speed depends on the text.** Drafting works best when the next words are easy to guess. One long prompt that drafts unusually well reached 56.1 tok/s on two Macs (median of three) and 42.8 on one. Do not expect that in general use.

Each prompt ran once. Repeats of one prompt on one setup varied by up to 6%. [The six prompts](../measurements/varied.json).

### Other models

Two Macs, no drafting, one long prompt, 1,024 or more generated tokens per reply.

| Model | Median tok/s | Replies |
| --- | ---: | ---: |
| Muse Glimmer 1.5 30B Q4_K_M | 10.1 | 3 |
| Qwen3.6-35B-A3B Q8_0 | 36.3 | 3 |
| Llama 3.3 70B Q4_K_M | 5.4 | 2 |

### Opt-in `--fast-dense` on two M1 Pros (Muse Glimmer 1.5 30B Q4_K_M)

On two 10-core 32 GB M1 Pros (pinned `llama.cpp c0422e38`, `boltlink a8e96d74`, kernel pack `1022c20305208106…`, plugin `cf18619373a5ea92…`), passing `--fast-dense` to `mesh.py rank` enables an opt-in M1 Pro dense kernel and fusion bundle using deferred GPU-direct submission (at most one GPU wait per job). Default launches without `--fast-dense` do not enable it.

Measured in an A B B A pair comparison (`c9d6a67` baseline vs this release with `--fast-dense`), **no drafting**, greedy decoding, **512-token replies**, equal 2-way split, CPU pinning (`6-9` / `2-9` / `2-5`, passed explicitly via `--cpus`), cooling both Macs to `<= 60 °C` before every arm and prompt:

| Workload (no drafting, 512-token replies) | Baseline (`c9d6a67`) | `--fast-dense` | Change |
| --- | ---: | ---: | ---: |
| Six varied prompts, overall decode (tok/s) | 10.17 | **15.81** | **+55.5%** |
| 1,583-token prompt, decode (tok/s) | 10.26 | **15.59** | **+52.0%** |
| 1,583-token prompt, prefill (tok/s) | 53.3 | **84.2** | **+57.9%** |
| 1,583-token prompt, time to first token (s) | 29.7 | **18.8** | **-36.7%** |

- **Per-prompt decode (tok/s, baseline → `--fast-dense`):** `how-to` `10.14 → 15.79`, `code` `10.14 → 15.80`, `story` `10.14 → 15.80`, `explainer` `10.14 → 15.80`, `advice` `10.14 → 15.79`, `maths` `10.18 → 15.86`, `1,583-token prompt` `10.26 → 15.59`. Arm-to-arm drift was `0.00%` on baseline and `-0.12%` on `--fast-dense`.
- **Output agreement:** **6 of 7 replies** were byte-for-byte identical between baseline and `--fast-dense` (including the 1,583-token prompt). On `maths`, the two builds diverged at one near-tie (`"v2_max"` vs `"vmax"`) after about 1,590 characters; each build repeated its own reply identically across both arms.
- **Switches-off control:** running the same plugin without `--fast-dense` matched `c9d6a67` on **7 of 7 replies** (`10.23 tok/s` varied-6, `10.32 tok/s` long decode, `53.4 tok/s` prefill, `29.7 s` first token).
- **Temperatures and test-script limit (`95 °C`):** `agx-mesh` itself does **not** monitor temperature and has no thermal limit. Our test script watches the Macs' temperature sensors and stops a run at `95 °C`; we have not tested what happens past that point. All 512-token replies stayed below `95 °C` (`87.9–88.2 °C` / `87.2 °C` peak with `--fast-dense`; `90.6–90.9 °C` / `89.7–90.1 °C` without it). Under automatic fan control, a **1,024-token** reply starting from `<= 60 °C` reached our test script's `95 °C` stop on both builds (zero kernel faults): the baseline on a short prompt at about token 720 (`95.1 °C`), and `--fast-dense` on the 1,583-token prompt after 950 tokens (holding `15.58 tok/s` until `96.0 °C` / `95.9 °C`). The two 1,024-token runs used different prompts, so they are not a direct comparison; that thermal limit is why the matched comparison uses 512-token replies. Read-only sensor checks during a Qwen4 run showed why the Macs heat up this much: under automatic fan control, both fans sat at `0 rpm` when idle around `55 °C` and were still at `0 rpm` after about two minutes above `65 °C` (peaking at `83 °C`); both Macs' fans did come on within about four minutes of load starting, targeting about `2,300` and `2,500 rpm` out of a maximum of about `5,800–6,200 rpm`, so the fans start late and slowly.
- **Accuracy (Muse Glimmer 1.5 30B `Q4_K_M`, `--fast-dense`, 2,040 scored positions vs CPU FP32 reference, same pass rule as [Accuracy](#accuracy)):**

| Model (`--fast-dense`) | Batch | KL, `--fast-dense` | KL, stock | Same top token, `--fast-dense` | Stock |
| --- | ---: | ---: | ---: | ---: | ---: |
| Muse Glimmer 1.5 30B Q4_K_M | 512 | 0.002108 ± 0.000089 | 0.005702 ± 0.000184 | 98.04% | 97.06% |
| Muse Glimmer 1.5 30B Q4_K_M | 1 | 0.002108 ± 0.000089 | 0.002126 ± 0.000090 | 98.04% | 97.99% |

- **Not tested with `--fast-dense`:** other Apple Silicon chips (`--fast-dense` is M1 Pro only and opt-in), long multi-turn conversations, `Q8_0` or any dense model other than Muse `Q4_K_M`, and unequal `--split` ratios. Only Muse `Q4_K_M` on two 10-core M1 Pros with equal split has been measured.

## One Mac on macOS

Linking two Macs only pays off if it beats what one of them does alone, so we booted the same M1 Pros into macOS and ran the same prompts with software anyone can install. Same six prompts, 1,024 tokens each, greedy. Tokens per second:

| Setup | how-to | code | story | explainer | advice | maths | Overall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| macOS, llama.cpp (Metal), no drafting | 29.9 | 29.8 | 29.9 | 29.9 | 29.8 | 29.8 | **29.9** |
| macOS, llama.cpp (Metal), 3 draft tokens | 29.6 | 37.4 | 27.2 | 33.9 | 30.8 | 44.1 | **33.0** |
| macOS, oMLX | 39.9 | 40.2 | 40.3 | 40.3 | 40.3 | 40.4 | **40.2** |
| Linux, this project, two Macs, no drafting | 34.7 | 34.8 | 34.4 | 34.8 | 34.8 | 34.8 | **34.8** |
| Linux, this project, two Macs, 3 draft tokens | 33.5 | 47.2 | 33.8 | 37.2 | 39.8 | 52.4 | **39.6** |

- **One Mac on macOS is faster than this project on one Mac, and two linked Macs are about 1.2× one Mac running llama.cpp.** With oMLX, one Mac matches the pair on these prompts.
- llama.cpp is the official macOS build 13548 with the same model file. Apple's own MLX keeps all of Qwen4's weights in memory, about 33 GB, so it does not fit a 32 GB Mac and was not run.
- oMLX 0.8.8 is a third-party app built on MLX that leaves part of the model on disk. It ran its own 4.8-bit file, and its draft-token setting made no difference in our setup, so its row is without drafting.

**A dense model.** Muse Glimmer 1.5 30B on one opening prompt (1,583 tokens in, 1,024 out, three replies each): llama.cpp on macOS 6.0 tok/s, MLX on macOS 10.45, this project 6.1 on one Mac and 10.1 on two. MLX used its own 4-bit file (5.2 bits per weight); the others used Q4_K_M. A dense model reads all of its weights for every token, and by our estimate MLX does that at close to the memory speed of an M1 Pro, while this project and llama.cpp's Metal backend reach a bit over half of it.

**A smaller file of the same model.** Qwen3.6-35B-A3B at 4 bits fits one Mac, where MLX ran it at 53.2 tok/s on the six prompts. We have no Linux number for a 4-bit file of it.

**A file that does not fit.** Qwen3.6-35B-A3B Q8_0 is 36.9 GB. llama.cpp on macOS, with every layer on the GPU, did not finish loading it on one 32 GB Mac in 20 minutes. Two linked Macs run it at 36.3 tok/s. Putting only part of the model on the GPU was not tried.

![Muse on one Mac and two, and a model that needs two](images/one-or-two-macs.png)

## A whole task

Six prompts in a row asking Qwen4 to build and then revise a small website with tool calls, run to the end with a 32k context. Every run passed the same eleven file checks. Replies are sampled (temperature 1.0, seed 1).

| Setup | Time | Tokens written | Tok/s overall |
| --- | ---: | ---: | ---: |
| Linux, stock llama.cpp, two Macs, 3 draft tokens | 19:11 | | |
| Linux, this project, one Mac, 3 draft tokens (earlier build) | 16:56 | | |
| Linux, this project, two Macs, no drafting (earlier build) | 12:44 | | |
| macOS, llama.cpp, one Mac, 3 draft tokens | 10:20 | 24,499 | 42.3 |
| macOS, oMLX, one Mac | 8:58 | 17,361 | 33.0 |
| **Linux, this project, two Macs, 3 draft tokens** | 8:18 | 20,362 | 44.5 |

Each setup writes its own code and a different amount of it, so this is time to finish, not a pure speed test. The macOS llama.cpp run also summarized its context once. The two-Mac run with 3 draft tokens used the build with the M2 change, whose speed and scores matched the measured build where we checked. An earlier build of this project took 7:38 on two Macs in three runs with the same seed. oMLX reports no llama.cpp timings, so its token count and speed come from its own server log.

![Time to finish the website task for each setup](images/website-task.png)

## The link

One 4 KiB message between the two M1 Pros over the same cable, both programs polling on one performance core, three rounds each. Median microseconds:

| | TCP | BoltLink |
| --- | ---: | ---: |
| Round trip | 139 to 266 | 16 |
| Both sides send, receive and add | 123 to 131 | 11 |

TCP's round trip lands on about 135 or about 266 µs. Its median was 266 in all three of these rounds and 139 in a session earlier the same day. BoltLink stayed between 15.8 and 16.0 in both.

## Accuracy

A faster backend is only useful if it computes the same thing. Each model was scored against the same file running on the CPU, using `llama-perplexity --kl-divergence`. Lower KL divergence is closer to the CPU. "Same top token" is how often the most likely next token agrees. Batch 1 is ordinary generation, batch 4 is generation with drafting and batch 512 is prompt processing.

| Model | Batch | KL, release | KL, stock | Same top token, release | Stock |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B UD-Q4_K_XL | 4 | 0.02956 ± 0.00105 | 0.03172 ± 0.00138 | 91.1% | 90.9% |
| Qwen4-35B-A3B UD-Q4_K_XL | 1 | 0.03247 ± 0.00155 | 0.03155 ± 0.00136 | 91.0% | 90.7% |
| Muse Glimmer 1.5 30B Q4_K_M | 512 | 0.00210 ± 0.00009 | 0.00570 ± 0.00018 | 98.1% | 97.1% |
| Muse Glimmer 1.5 30B Q4_K_M | 1 | 0.00211 ± 0.00009 | 0.00213 ± 0.00009 | 98.0% | 98.0% |
| Muse Glimmer 1.5 30B Q8_0 | 512 | 0.00083 ± 0.00006 | 0.00455 ± 0.00020 | 98.7% | 96.7% |
| Muse Glimmer 1.5 30B Q8_0 | 1 | 0.00083 ± 0.00006 | 0.00083 ± 0.00006 | 98.7% | 98.7% |
| Qwen3.6-35B-A3B Q4_K_M | 512 | 0.00662 ± 0.00039 | 0.00960 ± 0.00037 | 95.5% | 93.4% |
| Qwen3.6-35B-A3B Q4_K_M | 1 | 0.00651 ± 0.00041 | 0.00662 ± 0.00038 | 95.5% | 95.5% |
| Qwen3.6-35B-A3B Q8_0 | 512 | 0.00566 ± 0.00020 | 0.00935 ± 0.00035 | 96.3% | 93.6% |
| Qwen3.6-35B-A3B Q8_0 | 1 | 0.00566 ± 0.00019 | 0.00565 ± 0.00019 | 96.0% | 96.1% |
| Llama 3.3 70B Q4_K_M | 512 | 0.00124 ± 0.00004 | 0.01228 ± 0.00035 | 97.7% | 91.4% |
| Llama 3.3 70B Q4_K_M | 1 | 0.00124 ± 0.00004 | 0.00125 ± 0.00004 | 97.7% | 97.7% |

The pass rule was fixed before measuring: the release must be within the combined standard error of stock (the two errors added in quadrature). 6 of 12 rows are. The other 6, which are Qwen4 at batch 4 and every other model at batch 512, fall outside them because the release is closer to the CPU than stock. We have not looked into why stock differs more there. No row is worse than stock by more than the error bars.

- **Replies are not word-for-word identical to stock**, or between drafting on and off. When two words are almost equally likely, tiny rounding differences can pick the other one, and the text goes its own way from there. Stock does this too.
- The backend uses lighter GPU barriers than usual on the M1 Pro. An earlier build scored the same to every printed digit with full barriers.
- Sample sizes: 4,080 scored positions for Qwen, 2,040 for Muse and 1,020 for Llama.

## Reproduce

Follow the [hardware guide](HARDWARE.md) for obtaining the model shards,
setting up the Thunderbolt link and addresses, and starting the processes in
order. Add `--ctx-size 4096` to `solo` and `client`. On two 10-core M1 Pros,
the six Qwen4 prompts ran at 39 tokens/s with the CPU ranges below and 32
without pinning. The launcher now selects these ranges automatically on
that layout. Check them with `--dry-run`. We have not measured the effect
on other chips.

| Process | CPUs on a 10-core M1 Pro |
| --- | --- |
| Solo | `2-9` |
| Rank 0 | `6-9` |
| Rank 1 | `2-9` |
| Client on rank 0's Mac | `2-5` |

Use `--no-pin` on every process for the unpinned comparison or `--cpus`
to override the range for one process.

For each configuration, wait for a healthy server. From the `agx-mesh`
directory in another terminal on the coordinator, run the short warmup and
then the benchmark. The default HTTP port is 8095. For a different port,
change the URL and pass `--port` to the helper.

```sh
curl --noproxy '*' -fsS http://127.0.0.1:8095/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Count from one to ten in English."}],"temperature":0,"cache_prompt":false,"ignore_eos":true,"stream":false,"max_tokens":12}' \
  -o /dev/null &&
  ./benchmark.py measurements/library.txt
```

`library.txt` is a short example prompt. It will not reproduce the tables above,
which use the six prompts in `varied.json` and one longer prompt.

The helper uses greedy decoding, disables prompt caching, ignores EOS and
rejects incomplete replies. It reports hashes and timings without printing the
prompt or reply. To measure prompt sensitivity, test multiple varied prompts
rather than relying on a single prompt. The optional `--sampled` protocol uses
two five-seed blocks at temperature 1 and reports the lower block median; keep
those results separate from greedy decoding.

Check `build/g13s/BUILDINFO` (written by `./build.sh plugin g13s`) and the
`[agx-mesh] plugin=... sha256=...` line printed to `stderr` at launch to confirm
which build produced a measurement. For communication and host-overlap traces,
see [recording a diagnostic trace](HARDWARE.md#record-a-diagnostic-trace).
