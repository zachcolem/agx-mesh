# MLX on a single M1 Pro

On 28 December 2026, the [experimental AGX backend](https://github.com/zachcolem/agx-mesh/tree/6d9a84733a71419d3337cc9314be36983183e552/mlx-agx) decoded Qwen3-4B 4-bit **18.1% faster** than the Omarchy v0.7.58 release library. Median time to first token fell **5.7%**. The machine was a 32 GB M1 Pro with 16 GPU cores running Linux. These measurements used one GPU and no Thunderbolt traffic.

[Per-run timings, prediction checks and hashes](../measurements/mlx-m1-pro.json) · [Build and test notes](https://github.com/zachcolem/agx-mesh/blob/6d9a84733a71419d3337cc9314be36983183e552/mlx-agx/README.md)

## Qwen3-4B against the release library

The release control used the original MLX runtime from the v0.7.58 wheel. The test checked the loaded library and Python extension paths and matched 126 runtime files to the wheel. Both configurations used the same Omarchy patches to `mlx-lm` 0.31.3. Each cell is the median of two runs. Higher decode throughput and lower first-token latency are better.

| Case | Release tok/s | AGX tok/s | Release first token, ms | AGX first token, ms |
| --- | ---: | ---: | ---: | ---: |
| Chat | 41.59 | 48.55 | 546 | 494 |
| 1K | 39.79 | 47.08 | 3,308 | 3,119 |
| 4K | 35.02 | 41.41 | 14,563 | 14,000 |
| 8K | 30.68 | 35.94 | 36,371 | 35,507 |
| Cached follow-up | 39.70 | 46.89 | 758 | 653 |

The gain survived a separate comparison against the release runtime's default greedy path. AGX decoded 17.5% faster across the five cases. That baseline ran once.

## Both models with the same MLX build

In the initial experiment, the baseline was the experimental build with AGX switched off. Enabling AGX gave the following changes.

| 4-bit model | Median decode gain | Median first-token time saved | Chat tok/s, off → on | 8K tok/s, off → on |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-4B | 17.9% | 5.5% | 41.59 → 48.62 | 30.65 → 36.02 |
| Qwen3.6-35B-A3B | 2.8% | 3.8% | 45.07 → 46.32 | 41.17 → 41.05 |

Only Qwen3-4B with the patched language-model package passed the speed test, so only that model advanced to the release comparison. On 35B the 4K first-token improvement was 1.2%. At 8K the baseline used 512-token prefill steps because a previous trial ran out of memory at the default. AGX used 1,024. That case compares different chunk sizes.

## Prediction agreement

The two backends saw identical prior tokens at each of 512 positions per model. For each disagreement we classified the difference between the scores the AGX candidate assigned to the two choices. An exact tie has a zero gap. A near tie has a positive gap of at most 0.25 logit.

| Model and input | Same top choice | Exact ties | Near ties | Larger differences | Mean KL divergence |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4B, 1K prose | 253/256 | 2 | 1 | 0 | 0.000631 |
| 4B, 4K Python | 253/256 | 2 | 1 | 0 | 0.000363 |
| 35B, 1K prose | 240/256 | 2 | 5 | 9 | 0.030085 |
| 35B, 4K Python | 254/256 | 2 | 0 | 0 | 0.006436 |

The 4B results were identical in both experiments. On 35B all nine larger differences came from the prose case. Both models produced finite logits throughout this check.

**Replies can diverge.** In free generation each configuration reproduced its own answers across repeats. The two backends gave identical complete replies on zero of five 4B cases and one of five 35B cases. The prediction check used separate inputs, so it cannot explain individual divergences in the timed replies.

A separate test of transitions from AGX back to Vulkan still has one unexplained result. Every 4B repeat reported one extra `Synchronize` transition beyond the expected sampling work. The 35B repeats met the transition target. Neither model reported `RoPE` or `GdnConvDeltaUpdate` transitions.

## How to read the measurements

- **A** used Vulkan with the control library indicated for that experiment. **C** used the experimental MLX build with AGX, DMA-BUF, layer operations and barrier elision enabled. Both used Omarchy-patched `mlx-lm` 0.31.3, a zero-temperature sampler and synchronous token delivery. **B** used AGX with plain `mlx-lm` 0.32.2 and a 256-token prefill step. B missed the long-context latency target.
- Each model ran in the order A B C C B A, followed by one default control with the sampler omitted and deferred delivery left at its default. The data file lists measurements in that order. Model revisions belong to the `mlx-community` repositories. All timed cases produced 256 tokens after an eight-token warm-up per configuration. The cached follow-up reused a 32-token first reply.
- Decode throughput divides 255 by the elapsed seconds after the first token. The default control uses token-ready timestamps to account for deferred delivery. For each case, divide median candidate throughput by median baseline throughput. Take the median of those five ratios and subtract one. For time saved, subtract the median candidate-to-baseline latency ratio from one.
- The preset speed test required either a median decode ratio of at least 1.05 or first-token speedups of at least 1.05 at both 4K and 8K. The other metric had to reach 0.98 at the median and at both long lengths. First-token speedup here divides baseline time by candidate time. Prediction agreement is reported separately.
- The prediction inputs used Python 3.14.10 documentation topics sorted by key and source from `argparse`, `difflib` and `inspect`. The candidate consumed the reference token sequence. KL divergence compares the reference distribution to the candidate distribution.
- These are warm measurements on one machine with two repeats. They do not predict cold-start latency, performance on other chips or scaling across machines.
