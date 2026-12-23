"""Read selected scalar metadata from a GGUF v2/v3 file with the standard library."""
import mmap
import struct


# ggml/include/gguf.h. Bound the work on an unfamiliar file, including the
# number of length-prefixed tokenizer strings we may have to walk.
_STRING, _ARRAY = 8, 9
_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_MAX_METADATA = 128 << 20


def read_fields(path, keys):
    """Return requested string and uint32 fields. Never load the tensor data."""
    with path.open("rb") as stream:
        length = min(stream.seek(0, 2), _MAX_METADATA)
        if length < 24:
            raise ValueError("truncated GGUF header")
        with mmap.mmap(stream.fileno(), length, access=mmap.ACCESS_READ) as data:
            return _read(data, keys)


def _read(data, keys):
    magic, version, _, count = struct.unpack_from("<4sIQQ", data)
    if magic != b"GGUF" or version not in (2, 3) or count > 65536:
        raise ValueError("expected a little-endian GGUF v2 or v3 header")
    pos = 24

    def take(size):
        nonlocal pos
        start = pos
        pos += size
        if pos > len(data):
            raise ValueError("truncated or oversized GGUF metadata")
        return start

    def u32():
        return struct.unpack_from("<I", data, take(4))[0]

    def u64():
        return struct.unpack_from("<Q", data, take(8))[0]

    def string(limit):
        size = u64()
        if size > limit:
            raise ValueError("oversized GGUF metadata string")
        start = take(size)
        return data[start:pos].decode("utf-8")

    result = {}
    strings_left = 1 << 20
    for _ in range(count):
        key = string(65535)
        kind = u32()
        if key in keys:
            if key in result:
                raise ValueError(f"duplicate GGUF field {key}")
            if kind == _STRING:
                result[key] = string(256)
                continue
            if kind == 4:
                result[key] = u32()
                continue
        n = 1
        if kind == _ARRAY:
            kind, n = u32(), u64()
        if kind == _STRING:
            strings_left -= n
            if strings_left < 0:
                raise ValueError("too many GGUF strings")
            for _ in range(n):
                take(u64())
        elif kind in _SIZES:
            take(n * _SIZES[kind])
        else:
            raise ValueError(f"unsupported GGUF field type {kind}")
    return result
