#!/usr/bin/env python3
"""Summarize one rank's GGML_AGX_TIMELINE and GGML_AGX_COMM_STATS=2 stderr."""
import argparse
from decimal import Decimal
from pathlib import Path
import re


PREFIX = "[ggml-agx comm direct] "
SMALL_BYTES = 64 * 1024


def interval(start, end):
    if start < 0 or end < start:
        raise ValueError("invalid monotonic interval")
    return start, end


def read_timeline(path):
    widths = {"compute": 5, "submit": 4, "drain": 3, "queue": 6}
    events = {kind: [] for kind in ("compute", "submit", "drain")}
    with path.open() as stream:
        for number, line in enumerate(stream, 1):
            fields = line.split()
            if not fields or fields[0] == "slice":
                continue
            kind = fields[0]
            try:
                if widths.get(kind) != len(fields) or not line.endswith("\n"):
                    raise ValueError("unknown or incomplete timeline record")
                start, *values = map(int, fields[1:])
                if kind in events:
                    events[kind].append(interval(start, values[0]))
            except ValueError as error:
                raise ValueError(f"timeline line {number}: {error}") from error
    if not any(events.values()):
        raise ValueError("timeline has no timed events")
    return events


def read_exchanges(path):
    rank = base = expected = last_seq = None
    rows = []
    with path.open(errors="replace") as stream:
        for number, line in enumerate(stream, 1):
            if not line.startswith(PREFIX):
                continue
            data = line[len(PREFIX):]
            try:
                if match := re.fullmatch(r"trace base rank=(\d+) mono_ns=(\d+)\n", data):
                    if base is not None or expected is not None:
                        raise ValueError("use exactly one rank and one stats block per report")
                    rank, base = map(int, match.groups())
                elif data.startswith("trace "):
                    fields = dict(item.split("=", 1) for item in data.split()[1:])
                    if not line.endswith("\n") or base is None or expected is not None:
                        raise ValueError("missing trace base or incomplete trace row")
                    seq = int(fields["seq"])
                    if int(fields["rank"]) != rank or (last_seq is not None and seq <= last_seq):
                        raise ValueError("mixed ranks, duplicate or out-of-order sequence")
                    last_seq = seq
                    times = []
                    for key in ("xchg_start", "xchg_end"):
                        if not re.fullmatch(r"-?\d+\.\d", fields[key]):
                            raise ValueError("invalid exchange timestamp")
                        times.append(base + int(Decimal(fields[key]) * 1000))
                    size = int(fields["bytes"])
                    if size < 0:
                        raise ValueError("negative exchange byte count")
                    rows.append((interval(*times), size))
                elif match := re.match(r"rank=(\d+) exchanges=(\d+) ", data):
                    summary_rank, count = map(int, match.groups())
                    if not line.endswith("\n") or summary_rank != rank or expected is not None:
                        raise ValueError("missing trace, incomplete summary or mixed stats blocks")
                    expected = count
            except (KeyError, ValueError) as error:
                raise ValueError(f"stderr line {number}: {error}") from error
    if not rows or expected is None:
        raise ValueError("missing exchange rows or final stats summary")
    if expected != len(rows):
        raise ValueError(f"exchange trace incomplete: {len(rows)} rows, {expected} exchanges reported")
    return rank, rows


def merge(intervals):
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = merged[-1][0], max(end, merged[-1][1])
        else:
            merged.append((start, end))
    return merged


def duration(intervals):
    return sum(end - start for start, end in intervals)


def milliseconds(ns):
    return f"{ns / 1_000_000:.4f} ms"


def report(timeline, stderr):
    events = read_timeline(timeline)
    rank, rows = read_exchanges(stderr)
    exchange = [span for span, _ in rows]
    exchange_ns = duration(merge(exchange))
    output = [f"Rank {rank} · observed intervals on this host",
              f"All exchanges: {len(rows)} records, {sum(size for _, size in rows)} recorded bytes,"
              f" {milliseconds(exchange_ns)} union wall time"]
    for small, label in ((True, "Small (≤64 KiB)"), (False, "Large (>64 KiB)")):
        group = [(span, size) for span, size in rows if (size <= SMALL_BYTES) == small]
        output.append(f"  {label}: {len(group)} records, {sum(size for _, size in group)} recorded bytes,"
                      f" {milliseconds(duration(merge(span for span, _ in group)))} union wall time")

    for kind, intervals in events.items():
        host_ns = duration(merge(intervals))
        overlap = host_ns + exchange_ns - duration(merge(intervals + exchange))
        if intervals:
            output.append(f"{kind}: {len(intervals)} intervals, {milliseconds(host_ns)} union wall time,"
                          f" {milliseconds(overlap)} overlapping exchange")
        else:
            output.append(f"{kind}: no intervals recorded")
    output.extend([
        "Exchange times span the traced host exchange calls. Recorded bytes are payload sizes, not wire traffic.",
        "Compute is the host graph callback; submit is the host ioctl; drain waits for fences.",
        "Intervals and overlaps can nest. They are not additive or exclusive GPU timings.",
        "Size buckets do not identify inference phases. Compare ranks separately.",
        "Timeline data has no completeness marker. Use fresh paired files from the same rank and run.",
    ])
    return "\n".join(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("timeline", type=Path)
    parser.add_argument("stderr", type=Path)
    args = parser.parse_args()
    try:
        print(report(args.timeline, args.stderr))
    except (OSError, ValueError) as error:
        parser.exit(1, f"trace_report: {error}\n")


if __name__ == "__main__":
    main()
