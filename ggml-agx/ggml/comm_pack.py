# SPDX-License-Identifier: MIT
"""Kernels of the GPU-direct reduction. pack.py calls build() when GGML_AGX_COMM=1."""
import shutil
from pathlib import Path

KERNELS = ("copy", "mark", "wait", "add")


def build(root, add):
    """root: the private shader directory; add(name, filename, defs, spec) as in pack.py."""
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
