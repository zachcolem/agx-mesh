"""Check target-specific pack records before embedding them in a plugin."""
import re
import struct
import sys
from pathlib import Path

FORMATS = {name: (int(magic, 16), int(header)) for name, magic, header in re.findall(
    r"^TARGET\((\w+), (0x\w+), (\d+)\)",
    (Path(__file__).resolve().parent / "agx-runtime" / "chips.def").read_text(), re.M)}


def validate(target, data):
    magic, header = FORMATS[target]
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
    return len(names)


if __name__ == "__main__":
    try:
        print(validate(sys.argv[1], Path(sys.argv[2]).read_bytes()), "kernels verified")
    except (OSError, KeyError, IndexError, ValueError) as error:
        sys.exit(f"Invalid pack: {error}")
