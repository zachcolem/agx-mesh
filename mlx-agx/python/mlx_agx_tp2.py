# SPDX-License-Identifier: MIT
"""Two-Mac BoltLink TP2 helpers for MLX generation.

When running tensor-parallel generation with `mlx-lm` across two Linux Macs,
each rank must enter prefill with identical prompt length, KV-cache offset,
and `prefill_step_size`. Without cross-rank agreement, `omarchy-mlx`'s
memory-aware `_omarchy_prefill_step()` can choose different chunk sizes on two
Macs with different free memory or chip caps, causing a collective mismatch or
timeout on Layer 0.

All two-Mac `mlx-lm` generation must either call `generate_step_tp2(...)` or
call `prepare_tp2_prefill_step(...)` and pass the returned `agreed_step`
explicitly to `mlx_lm.generate.generate_step(..., prefill_step_size=agreed_step)`.
"""
from __future__ import annotations

import inspect
from typing import Any, Optional


_MAX_EXACT_F32_INT = (1 << 24) - 1


def prompt_cache_offset(prompt_cache: Optional[Any]) -> int:
    """Return the KV-cache offset matching `mlx_lm.generate.generate_step`."""
    if not prompt_cache:
        return 0
    return max((int(getattr(c, "offset", 0) or 0) for c in prompt_cache), default=0)


def resolve_local_prefill_step_size(
    model: Any,
    prompt_tokens: int,
    *,
    prompt_cache: Optional[Any] = None,
    requested: Optional[int] = None,
    generate_mod: Any = None,
) -> tuple[int, int]:
    """Compute `(local_step, cache_offset)` for this rank without starting prefill.

    Matches `mlx_lm.generate.generate_step`: explicit positive `requested` wins;
    otherwise uses `omarchy-mlx`'s `_omarchy_prefill_step` on
    `prompt_tokens + cache_offset` (memory ladder + device fence cap) when
    present, falling back to `generate_step`'s default parameter.
    """
    cache_offset = prompt_cache_offset(prompt_cache)
    if cache_offset < 0:
        raise ValueError(f"Invalid negative prompt_cache offset={cache_offset}")
    if int(prompt_tokens) < 0:
        raise ValueError(f"Invalid negative prompt_tokens={prompt_tokens}")

    if requested is not None and int(requested) > 0:
        return int(requested), cache_offset

    if generate_mod is None:
        import mlx_lm.generate as generate_mod  # type: ignore[no-redef]

    context_tokens = int(prompt_tokens) + cache_offset
    if hasattr(generate_mod, "_omarchy_prefill_step"):
        headroom = (
            generate_mod._omarchy_prefill_headroom_bytes()
            if hasattr(generate_mod, "_omarchy_prefill_headroom_bytes")
            else None
        )
        retained = (
            generate_mod._omarchy_prefill_retained_layers(model)
            if hasattr(generate_mod, "_omarchy_prefill_retained_layers")
            else 0
        )
        step = generate_mod._omarchy_prefill_step(
            None, context_tokens, headroom, retained
        )
        return int(step), cache_offset

    default_p = inspect.signature(generate_mod.generate_step).parameters[
        "prefill_step_size"
    ].default
    step = int(default_p) if isinstance(default_p, int) and default_p > 0 else 2048
    return step, cache_offset


def agree_prefill_step_size(
    group: Any,
    local_step: int,
    *,
    prompt_tokens: int,
    cache_offset: int = 0,
    explicit: bool = False,
    all_sum_fn: Any = None,
) -> tuple[int, list[int]]:
    """Agree on one common `prefill_step_size` across all TP ranks before prefill.

    Exchanges `[local_step, explicit_flag, prompt_tokens, cache_offset]` for
    every rank in one `world_size x 4` one-hot `float32` `all_sum` (compatible
    with `_mlx_agx_group`, which implements `all_sum`/`all_gather` only, and
    stock MLX distributed groups). Every rank receives the exact same matrix
    and reaches the exact same accept/reject decision:

      - Mismatched `prompt_tokens` across ranks -> `ValueError` on all ranks.
      - Mismatched `cache_offset` across ranks -> `ValueError` on all ranks.
      - Mixed explicit/default flags or mismatched explicit steps across ranks
        -> `ValueError` on all ranks (no rank enters prefill alone).
      - All ranks on default (`explicit=False`) -> all ranks adopt
        `min(per_rank_steps)`.
    """
    step_i = int(local_step)
    pt_i = int(prompt_tokens)
    co_i = int(cache_offset)
    exp_i = 1 if explicit else 0

    for name, val, lo in (
        ("local_step", step_i, 1),
        ("prompt_tokens", pt_i, 0),
        ("cache_offset", co_i, 0),
    ):
        if val < lo or val > _MAX_EXACT_F32_INT:
            raise ValueError(f"Invalid {name}={val} (must be in {lo}..{_MAX_EXACT_F32_INT})")

    if group is None or int(group.size()) <= 1:
        return step_i, [step_i]

    world = int(group.size())
    rank = int(group.rank())
    if not (0 <= rank < world):
        raise ValueError(f"Invalid rank {rank} for world_size {world}")

    # Flat world * 4 one-hot float32 payload: exact integer transport via all_sum.
    vec_vals = [0.0] * (world * 4)
    base = rank * 4
    vec_vals[base + 0] = float(step_i)
    vec_vals[base + 1] = float(exp_i)
    vec_vals[base + 2] = float(pt_i)
    vec_vals[base + 3] = float(co_i)

    if all_sum_fn is not None:
        summed = list(all_sum_fn(vec_vals, group))
    else:
        import mlx.core as mx

        vec = mx.array(vec_vals, dtype=mx.float32)
        total = mx.distributed.all_sum(vec, group=group)
        mx.eval(total)
        summed = [float(x) for x in total.tolist()]

    if len(summed) != world * 4:
        raise RuntimeError(
            f"Unexpected all_sum length {len(summed)} != expected {world * 4}"
        )

    per_rank_steps: list[int] = []
    per_rank_explicit: list[int] = []
    per_rank_prompts: list[int] = []
    per_rank_offsets: list[int] = []
    for r in range(world):
        off = r * 4
        s_r = int(round(summed[off + 0]))
        e_r = int(round(summed[off + 1]))
        p_r = int(round(summed[off + 2]))
        c_r = int(round(summed[off + 3]))
        if s_r <= 0 or e_r not in (0, 1) or p_r < 0 or c_r < 0:
            raise RuntimeError(
                f"Corrupted prefill agreement payload from rank {r}: "
                f"step={s_r}, explicit={e_r}, prompt_tokens={p_r}, cache_offset={c_r}"
            )
        per_rank_steps.append(s_r)
        per_rank_explicit.append(e_r)
        per_rank_prompts.append(p_r)
        per_rank_offsets.append(c_r)

    if len(set(per_rank_prompts)) != 1:
        raise ValueError(
            f"TP2 prompt token count mismatch across ranks before prefill: {per_rank_prompts}"
        )
    if len(set(per_rank_offsets)) != 1:
        raise ValueError(
            f"TP2 prompt cache offset mismatch across ranks before prefill: {per_rank_offsets}"
        )
    if len(set(per_rank_explicit)) != 1:
        raise ValueError(
            f"TP2 prefill_step_size explicit/default mismatch across ranks before prefill: "
            f"explicit={per_rank_explicit}, steps={per_rank_steps}"
        )
    if per_rank_explicit[0] == 1 and len(set(per_rank_steps)) != 1:
        raise ValueError(
            f"TP2 explicit prefill_step_size mismatch across ranks before prefill: {per_rank_steps}"
        )

    return min(per_rank_steps), per_rank_steps


def prepare_tp2_prefill_step(
    model: Any,
    group: Any,
    prompt_tokens: int,
    *,
    prompt_cache: Optional[Any] = None,
    requested: Optional[int] = None,
    generate_mod: Any = None,
    all_sum_fn: Any = None,
) -> tuple[int, int, list[int]]:
    """Resolve and agree on `(agreed_step, local_step, per_rank_steps)` before prefill."""
    local_step, cache_offset = resolve_local_prefill_step_size(
        model,
        int(prompt_tokens),
        prompt_cache=prompt_cache,
        requested=requested,
        generate_mod=generate_mod,
    )
    agreed_step, per_rank_steps = agree_prefill_step_size(
        group,
        local_step,
        prompt_tokens=int(prompt_tokens),
        cache_offset=cache_offset,
        explicit=(requested is not None and int(requested) > 0),
        all_sum_fn=all_sum_fn,
    )
    return agreed_step, local_step, per_rank_steps


def generate_step_tp2(
    prompt: Any,
    model: Any,
    *,
    group: Any,
    prompt_cache: Optional[Any] = None,
    prefill_step_size: Optional[int] = None,
    generate_mod: Any = None,
    all_sum_fn: Any = None,
    **kwargs: Any,
) -> Any:
    """Wrapper around `mlx_lm.generate.generate_step` that enforces cross-rank prefill agreement."""
    if generate_mod is None:
        import mlx_lm.generate as generate_mod  # type: ignore[no-redef]
    n_prompt = int(getattr(prompt, "size", len(prompt)))
    agreed_step, _, _ = prepare_tp2_prefill_step(
        model,
        group,
        n_prompt,
        prompt_cache=prompt_cache,
        requested=prefill_step_size,
        generate_mod=generate_mod,
        all_sum_fn=all_sum_fn,
    )
    return generate_mod.generate_step(
        prompt,
        model,
        prompt_cache=prompt_cache,
        prefill_step_size=agreed_step,
        **kwargs,
    )
