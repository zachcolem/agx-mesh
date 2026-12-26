# SPDX-License-Identifier: MIT
"""Kernels of the GPU-direct reduction. pack.py calls build() when GGML_AGX_COMM=1."""
import shutil
from pathlib import Path

KERNELS = ("copy", "mark", "wait", "add")


def build(root, add):
    """root: the private shader directory (or None when listing kernels); add(name, filename, defs, spec) as in pack.py."""
    if root is not None:
        shutil.copyfile(Path(__file__).with_name("comm.comp"), root / "comm.comp")
    for op in KERNELS:
        add("comm_" + op, "comm.comp", "COMM_" + op.upper() + "=1")
    # The wait with the host heartbeat (pause.w). A kernel of its own, so that a pack extended with
    # GGML_AGX_PACK_BASE gets it although the base already holds a comm_wait built before the heartbeat;
    # comm_direct.cpp uses it when the pack has it. In a pack built from scratch the two are the same code.
    add("comm_wait_hb", "comm.comp", "COMM_WAIT=1")
    # GGML_AGX_COMM_COHERENT=1 at run time selects these for the slot data.
    for op in ("copy", "add"):
        add("comm_" + op + "_c", "comm.comp", "COMM_" + op.upper() + "=1 DATA=coherent")
    # Experiment: cache-pressure kernels for GGML_AGX_COMM_EVICT_KB (comm_direct.cpp).
    add("comm_evict_r", "comm.comp", "COMM_EVICT=1")
    add("comm_evict_w", "comm.comp", "COMM_EVICT=1 EVICT_WRITE=1")


# Kernels added after the first packs were measured. pack.py calls this at the very end, so that every older
# kernel keeps its code offset; with GGML_AGX_PACK_BASE they are appended to an existing pack.
LATE_KERNELS = (
    # GGML_AGX_COMM_FUSE_MARK=1: the copy that also stores the mark, and its GGML_AGX_COMM_COHERENT=1 variant.
    ("comm_copy_mark", "COMM_COPY=1 COPY_MARK=1"),
    ("comm_copy_mark_c", "COMM_COPY=1 COPY_MARK=1 DATA=coherent"),
)


def build_late(root, add):
    for name, defs in LATE_KERNELS:
        add(name, "comm.comp", defs)


def build_last(add):
    """Kernels added after the pack's order was fixed. pack.py calls this at its very end."""
    # GGML_AGX_COMM_COHERENT_WAIT=1: comm_wait_hb, but polling one doorbell line in its idle loop.
    add("comm_wait_c", "comm.comp", "COMM_WAIT=1 POLL_ONE=1")
    # GGML_AGX_COMM_FAST_WAIT: comm_wait_hb whose first lines keep a short, fixed pause.
    add("comm_wait_f", "comm.comp", "COMM_WAIT=1 WAIT_FINE=1")
