# agx-mesh

![MacBooks joined by a Thunderbolt cable, each showing its share of one calculation](docs/images/macs.png)

**agx-mesh** is an experimental project that allows distributed inference to run across 2+ Macs running Linux. It uses a custom GPU backend and a Thunderbolt driver that skips the TCP networking stack.

Using Linux instead of macOS can have two main benefits: one is increased available RAM by trimming the install, and the other is allowing DMA over Thunderbolt 4 which macOS [does not support](https://developer.apple.com/documentation/technotes/tn3205-low-latency-communication-with-rdma-over-thunderbolt).

On two 32 GB M1 Pros, `Qwen4-35B-A3B` runs at **40 tokens/s** across six different prompts (34 to 52 depending on the prompt). Stock llama.cpp on the same two Macs manages 19 tok/s at its best setting. With the opt-in `--fast-dense` option on the same pair, `Muse Glimmer 1.5 30B` (`Q4_K_M`, 512-token replies, no drafting) rises from **10.2 to 15.8 tokens/s** and prompt processing from **53 to 84 tokens/s**. With this project, two linked Macs can also run files too big for one, such as `Qwen3.6-35B-A3B` at Q8 (36.9 GB), at 36 tok/s.

Accuracy was checked against a CPU run on six model files and is level with stock or better on all of them. [Method, all numbers, the comparison with macOS and how to repeat them](docs/BENCHMARKS.md).

**Start here** · [Build it](docs/BUILDING.md) · [Run it](docs/HARDWARE.md) · [Benchmarks and accuracy](docs/BENCHMARKS.md) · [Known issues](docs/KNOWN-ISSUES.md) · [FAQ](docs/FAQ.md)

## How the work is split

This project uses tensor parallelism, a standard way to run one model on several GPUs. Each GPU holds part of a layer's weights and computes a partial result. When the next step needs the full value, the machines swap their partial results and add them. This happens many times per token, so even small delays matter.

The technique isn't new, and llama.cpp already has an experimental mode for it (`-sm tensor`). What this project adds is the pieces needed to use it between Macs on Linux: a GPU backend for Apple's chips, changes that make that mode work well across machines, and a driver named [boltlink](https://github.com/zachcolem/boltlink), which carries the swaps straight over Thunderbolt.

## What was added

![Three additions to existing software. The Linux Thunderbolt core gains a DMA driver that exchanges partial results without TCP. The Aurora GPU driver gains a native AGX backend that runs custom kernels on Apple GPUs. llama.cpp gains a patched RPC client that sends small read requests in batches.](docs/images/what-was-added.png)

These live in three repositories:

| Repository | What it does | Tied to the GPU? |
| --- | --- | --- |
| `agx-mesh` | This repository. The GPU backend, plus everything that builds, launches and checks it | |
| ↳ [`ggml-agx/`](ggml-agx) | llama.cpp GPU backend and its kernels | **Yes** |
| ↳ [`agx-runtime/`](agx-runtime) | Sends work to the GPU | **Yes** |
| [`llama.cpp`](https://github.com/zachcolem/llama.cpp) | Fork that splits layers and batches its network requests. See `AGX-MESH.md` in the fork | No |
| [`boltlink`](https://github.com/zachcolem/boltlink) | Thunderbolt driver, library and benchmarks | No |

Supporting a new chip takes one pull request to this repository. Start with [the chip list](agx-runtime/chips.def).

`agx-runtime` does not depend on llama.cpp, so it could also support an MLX backend later.

The work builds on llama.cpp and ggml, Mesa, and the Aurora DRM driver. It does not use macOS, Metal or Apple's RDMA.

## Chip support

Run `./mesh.py capabilities` to list the chips or `./mesh.py capabilities --chip t6040`
to see the M4 Pro's defaults and [test evidence](docs/CHIPS.md). GPU-direct
requires agreement from every Mac in the group.

| Chip | Status |
| --- | --- |
| M1 Pro | Tested extensively. |
| M1, M1 Max, M2, M2 Pro, M2 Max | Testing required. Refused unless you set `AGX_ALLOW_UNVALIDATED=1` |
| M3 Pro | **Never run on hardware.** Opt-in [`g15s` build](docs/CHIPS.md#m3-pro) for testing only. |
| M4 Pro | Experimental (`g16s`). |
| M4, M4 Max | Never run (`g16s`). Refused unless you set `AGX_ALLOW_UNVALIDATED=1` |
| M1 Ultra, M2 Ultra, base M3, M3 Max, M3 Ultra, M5, M6 | Unsupported for now |

On never-run chips, startup runs a check against CPU references before opening. That still does not replace checking real model output against a CPU run before relying on it.

### Help test your Mac

Have a chip that isn't fully tested? [Testing your Mac](docs/TESTING-YOUR-MAC.md) starts with a read-only report that needs nothing installed or built, and has separate notes for the M3.

## License

This repository uses the [MIT License](LICENSE). The other two carry their own license notices.

The MacBook renders use keyboard and lid geometry adapted from [Macbook Pro 14 Space Gray](https://sketchfab.com/3d-models/macbook-pro-14-space-gray-95b968f6e3054642be42093ea56f90b8) by appleyss, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
