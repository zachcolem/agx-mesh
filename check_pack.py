"""Check target-specific pack records and full expected kernel inventory before embedding in a plugin."""
import argparse
import functools
import importlib.util
import re
import struct
import sys
from pathlib import Path

import chip_caps

ROOT = Path(__file__).resolve().parent
FORMATS = {name: (int(magic, 16), int(header)) for name, magic, header in re.findall(
    r"^TARGET\((\w+), (0x\w+), (\d+)\)",
    (ROOT / "agx-runtime" / "chips.def").read_text(), re.M)}

# Exact G13S build switches exported by `./build.sh pack g13s` (verified against build.sh in test_build_inputs.py).
G13S_BASE_ENV = {
    "GGML_AGX_Q8_U1": "1",
    "GGML_AGX_MM_TILES": "kq:128:64:32:32:16:k kqw:256:64:64:32:16:k",
    "GGML_AGX_REGCMAT": "1",
    "GGML_AGX_Q8OCC": "1",
    "GGML_AGX_Q8OCC2": "1",
    "GGML_AGX_Q8OCC3": "1",
}
G13S_OPT_IN_FLAGS = (
    "DENSE_FUSE", "Q4K_V3", "FAST_Q56K", "ID_Q8_FAST", "TILE_Q4_0", "SOLO3",
    "FAST_PREFILL", "ID_Q4K_V3", "DFLASH_TURBO", "Q36_TURBO", "ATTN_BATCH", "DEQUANT_GEMM",
)


@functools.lru_cache(maxsize=1)
def _load_pack_module():
    path = ROOT / "ggml-agx" / "ggml" / "pack.py"
    spec = importlib.util.spec_from_file_location("agx_ggml_pack", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _resolve_g13s_full(target, *, base_only=False, require_fast_dense=None):
    if target not in FORMATS:
        raise KeyError(target)
    if base_only and require_fast_dense:
        raise ValueError("--base-only and --require-fast-dense cannot both be set")
    if require_fast_dense is True and target != "g13s":
        raise ValueError("--require-fast-dense applies only to g13s")
    if base_only and target != "g13s":
        raise ValueError("--base-only applies only to g13s")
    if target != "g13s":
        return False
    if require_fast_dense is not None:
        return bool(require_fast_dense)
    return not base_only


def pack_env(target, *, base_only=False, require_fast_dense=None):
    full_g13s = _resolve_g13s_full(target, base_only=base_only, require_fast_dense=require_fast_dense)
    env = {"GGML_AGX_TARGET": target, "GGML_AGX_COMM": "1"}
    for flag in chip_caps.ALGORITHMS:
        env["GGML_AGX_" + flag] = "1"
    if target == "g13s":
        env.update(G13S_BASE_ENV)
        if full_g13s:
            for flag in G13S_OPT_IN_FLAGS:
                env["GGML_AGX_" + flag] = "1"
    return env


@functools.lru_cache(maxsize=None)
def expected_kernels(target, *, base_only=False, require_fast_dense=None):
    """Derive the full expected kernel name inventory directly from ggml-agx/ggml/pack.py."""
    return _load_pack_module().list_kernels(
        target, pack_env(target, base_only=base_only, require_fast_dense=require_fast_dense)
    )


def validate(target, data, *, base_only=False, require_fast_dense=None):
    magic, header = FORMATS[target]
    _resolve_g13s_full(target, base_only=base_only, require_fast_dense=require_fast_dense)
    offset = 0
    names = set()
    while offset < len(data):
        if len(data) - offset < 32 + header:
            raise ValueError(f"truncated header at byte {offset}")
        name = data[offset:offset + 32].split(b"\0", 1)[0].decode("ascii")
        tag, size = struct.unpack_from("<II", data, offset + 32)
        if tag != magic:
            raise ValueError(f"{name} has the wrong ABI for {target}")
        if not name or name in names or not 0 < size <= (1 << 20):
            raise ValueError(f"invalid or duplicate kernel at byte {offset}")
        offset += 32 + header + size
        if offset > len(data):
            raise ValueError(f"truncated code for {name}")
        names.add(name)
    required = {"comm_copy", "comm_mark", "comm_wait", "comm_add"}
    if required - names:
        raise ValueError("missing communication kernels. Rebuild with GGML_AGX_COMM=1")
    expected = set(expected_kernels(target, base_only=base_only, require_fast_dense=require_fast_dense))
    missing = sorted(expected - names)
    if missing:
        sample = ", ".join(missing[:5]) + ("..." if len(missing) > 5 else "")
        raise ValueError(
            f"missing {len(missing)} expected {target} kernel(s) ({sample}). "
            f"Rebuild with ./build.sh pack {target}"
        )
    return len(names)


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--require-fast-dense", action="store_true",
                      help="backwards-compatible alias (the full g13s inventory is checked by default)")
    mode.add_argument("--base-only", action="store_true",
                      help="validate a legacy 322-kernel base g13s pack without the 12 opt-in families")
    parser.add_argument("target")
    parser.add_argument("pack", type=Path)
    return parser.parse_args(argv)


if __name__ == "__main__":
    try:
        parsed = parse_args(sys.argv[1:])
        print(validate(parsed.target, parsed.pack.read_bytes(),
                       base_only=parsed.base_only,
                       require_fast_dense=True if parsed.require_fast_dense else None),
              "kernels verified")
    except (OSError, KeyError, IndexError, ValueError) as error:
        sys.exit(f"Invalid pack: {error}")
