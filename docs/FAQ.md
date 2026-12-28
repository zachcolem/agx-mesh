# Questions people ask

## Why not give each Mac different layers?

You can, and stock llama.cpp already does it. The first Mac runs its layers, passes the result on and waits while the next Mac runs the rest. A bigger model fits, but a single chat doesn't get faster, because only one Mac is working at a time.

This project splits every layer instead, so all the Macs work on it together. They have to combine their results many times per token, which is why the link needs such low delay. On two M1 Pros, stock llama.cpp with layers split ran Qwen4 at 19 tokens/s and this project ran it at 40, each at its best setting. The split, the GPU backend and drafting all differ, so not all of that gain comes from the split. See [the benchmarks](BENCHMARKS.md#speed).

## Do I need Thunderbolt 5?

No. The M1 Pros in the benchmarks have Thunderbolt 4. Apple's own low-latency link, RDMA over Thunderbolt, [needs Thunderbolt 5](https://developer.apple.com/documentation/technotes/tn3205-low-latency-communication-with-rdma-over-thunderbolt). That is why this project has its own driver and runs on Linux.

## Would a second cable make it faster?

We haven't measured a model over two cables, and don't expect much. Generating text sends small messages, mostly a few KiB each, so the delay per message matters more than bandwidth. The driver and launcher accept two cables between a pair of Macs, but that mode [copies through the CPU](CHIPS.md#direct-mode-is-a-group-decision) instead of letting the GPU use the link's buffers directly.

## Is it faster than one Mac running macOS?

It depends on the software and the model. On our six Qwen4 prompts, two linked Macs were about 1.2× one Mac running llama.cpp on macOS, and level with one Mac running oMLX. The clearest reason to link Macs is a model that doesn't fit on one. [Full comparison](BENCHMARKS.md#one-mac-on-macos).

## How many Macs can I link?

Three is the most we have run. On Qwen4, three were slower than two (33 against 40 tokens/s), so add a third for its memory, not for speed. The code has a layout for four, which has never run on hardware. [How to connect them](HARDWARE.md#more-than-two-macs).

## Can I mix different chips?

Two M1 Pros and an M4 Pro have [run a model together](CHIPS.md#mixed-model-run). The model is divided equally unless you pass `--split`, so give the faster Mac or the one with more memory a bigger share. Run the same build on every Mac.

## Does it work on macOS?

No. Both the Thunderbolt driver and the GPU backend are written for Linux. The Omarchy installer keeps macOS on the disk, so you can still start it when you need it.

## How does it use the GPU without Vulkan?

The GPU programs are written in GLSL, a language Vulkan also uses. They are compiled ahead of time into Apple GPU machine code with Mesa's compiler. When a model runs, `agx-runtime` hands that code straight to the Linux GPU driver. Vulkan's tools are used to build it, but no Vulkan driver runs.

## Does it work with MLX?

Yes, on the [experimental MLX branch](https://github.com/zachcolem/agx-mesh/tree/6d9a84733a71419d3337cc9314be36983183e552/mlx-agx). The single-Mac tests use an M1 Pro on Linux with a patched Omarchy MLX backend. The [measurements](MLX.md) cover Qwen3-4B and Qwen3.6-35B-A3B. The main launcher and its chip policies apply to llama.cpp.

## Will I get the same replies as stock llama.cpp?

Not word for word. When two words are almost equally likely, tiny rounding differences can pick the other one, and the reply goes its own way from there. We compare the probabilities with a CPU run instead. [Accuracy results](BENCHMARKS.md#accuracy).

## My Mac isn't on the tested list. Can I help?

Yes, please. Start with [Testing your Mac](TESTING-YOUR-MAC.md). The first step only reads information and needs nothing installed.
