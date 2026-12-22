#!/usr/bin/env python3
"""Measure one local llama-server without writing the prompt or reply to a log."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import time
import urllib.request


def measure(port, prompt, seed):
    body = dict(messages=[{"role": "user", "content": prompt}], stream=False,
                cache_prompt=False, ignore_eos=True, temperature=0, max_tokens=1024)
    if seed is not None:
        body.update(seed=seed, temperature=1.0, top_p=0.95, top_k=20, min_p=0.0,
                    presence_penalty=0.0, repeat_penalty=1.0)
    request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                     data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    start = time.monotonic()
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=600) as response:
        result = json.load(response)
    elapsed = time.monotonic() - start
    timings = result["timings"]
    message = result["choices"][0]["message"]
    text = (message.get("reasoning_content") or "") + "\0" + (message.get("content") or "")
    count, rate = timings["predicted_n"], timings["predicted_per_second"]
    if count != body["max_tokens"] or not math.isfinite(rate) or rate <= 0:
        raise SystemExit(f"Expected 1,024 generated tokens and a valid rate, got {count} at {rate}. No summary.")
    return dict(seed=seed, prompt_tokens=timings["prompt_n"], generated=timings["predicted_n"],
                prompt_ms=timings["prompt_ms"], prefill_tok_s=timings["prompt_per_second"],
                decode_ms=timings["predicted_ms"], decode_tok_s=rate, elapsed_s=round(elapsed, 3),
                draft_n=timings.get("draft_n"), draft_accepted=timings.get("draft_n_accepted"),
                prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                response_sha256=hashlib.sha256(text.encode()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Measure 1,024 generated tokens on a local llama-server.")
    parser.add_argument("prompt", type=Path)
    parser.add_argument("--port", type=int, default=8095)
    parser.add_argument("--sampled", action="store_true", help="generate ten 1,024-token responses")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("invalid port")
    prompt = args.prompt.read_text(encoding="utf-8")
    blocks = (range(1001, 1006), range(1101, 1106)) if args.sampled else ([None],)
    medians = []
    for block in blocks:
        rates = []
        for seed in block:
            row = measure(args.port, prompt, seed)
            print(json.dumps(row), flush=True)
            rates.append(row["decode_tok_s"])
        medians.append(statistics.median(rates))
    print(json.dumps({"block_medians": medians, "reported_tok_s": min(medians)}))
