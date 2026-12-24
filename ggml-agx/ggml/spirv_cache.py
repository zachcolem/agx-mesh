# SPDX-License-Identifier: MIT
"""Keep glslc's output between pack builds.

glslc is about nine tenths of a pack build, and its output does not depend on the target chip or the checkout. The
key covers everything glslc reads: the compiler, its options, the shader and all the files it includes. The AGX
compiler always runs, so nothing in a pack comes from an older Mesa.

AGX_SPIRV_CACHE sets the directory (default ~/.cache/agx-mesh/spirv). Set it to an empty string to turn this off.
"""
import hashlib
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

INCLUDE = re.compile(rb'#[ \t]*include\b[ \t]*(?:"([^"\n]+)")?')
KEEP_SECONDS = 30 * 24 * 3600


def directory():
    path = os.environ.get("AGX_SPIRV_CACHE")
    if path is None:
        base = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
        path = Path(base) / "agx-mesh" / "spirv"
    return Path(path) if str(path) else None


class SpirvCache:
    def __init__(self, glslc="glslc"):
        self.glslc = glslc
        self.hits = self.misses = 0
        self.dir = directory()
        if not self.dir:
            return
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            compiler = hashlib.sha256(Path(shutil.which(glslc)).read_bytes()).digest()
            # The version names the shaderc, SPIRV-Tools and glslang builds, which can be separate libraries.
            self.compiler = compiler + subprocess.check_output([glslc, "--version"])
        except (OSError, TypeError, subprocess.CalledProcessError):
            self.dir = None

    def sources(self, path, seen):
        """Add the hash of path and of everything it includes to seen. Conditions are ignored: files behind a false
        #if count too, and a missing one is recorded as missing. Without -I, glslc looks only beside the including
        file. Return False if an include does not name a file directly."""
        if path in seen:
            return True
        if not path.is_file():
            seen[path] = b"missing"
            return True
        data = path.read_bytes()
        seen[path] = hashlib.sha256(data).digest()
        for match in INCLUDE.finditer(data):
            if not match[1]:
                return False
            child = Path(os.path.normpath(path.parent / os.fsdecode(match[1])))
            if not self.sources(child, seen):
                return False
        return True

    def key(self, root, filename, options):
        seen = {}
        if not self.sources(root / filename, seen):
            return None
        parts = [b"1", self.compiler, filename.encode(), *(o.encode() for o in options)]
        for path, digest in sorted(seen.items()):
            parts += [os.fsencode(os.path.relpath(path, root)), digest]
        h = hashlib.sha256()
        for part in parts:
            h.update(len(part).to_bytes(8, "little") + part)
        return h.hexdigest()

    def compile(self, root, filename, options, out):
        key = self.key(root, filename, options) if self.dir else None
        entry = self.dir / key if key else None
        if entry:
            try:
                data = entry.read_bytes()
                if len(data) > 32 and hashlib.sha256(data[32:]).digest() == data[:32]:
                    os.utime(entry)
                    out.write_bytes(data[32:])
                    self.hits += 1
                    return
            except OSError:
                pass
        subprocess.run([self.glslc, *options, str(root / filename), "-o", str(out)], check=True)
        self.misses += 1
        if entry:
            try:
                data = out.read_bytes()
                with tempfile.NamedTemporaryFile(dir=self.dir, prefix=".tmp", delete=False) as f:
                    f.write(hashlib.sha256(data).digest() + data)
                os.replace(f.name, entry)
            except OSError:
                self.dir = None  # full or read-only: carry on without it

    def finish(self):
        """Drop entries no build has used for a month."""
        if not self.dir:
            return
        for entry in self.dir.iterdir():
            try:
                if time.time() - entry.stat().st_mtime > KEEP_SECONDS:
                    entry.unlink()
            except OSError:
                pass
        print(f"SPIR-V cache: {self.hits} reused, {self.misses} compiled")
