import contextlib
import io
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "ggml-agx/ggml"))
from spirv_cache import KEEP_SECONDS, SpirvCache  # noqa: E402

# Writes its options and source, and logs each compile.
GLSLC = """#!/bin/sh
[ "$1" = --version ] && { echo "fake $FAKE_VERSION"; exit; }
echo run >> "$FAKE_LOG"
for last; do :; done
{ echo "$@" | sed 's/ *[^ ]* -o .*//'; cat "$(dirname "$last")/a.comp"; } > "$last"
"""


class SpirvCacheTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.glslc = self.tmp / "glslc"
        self.glslc.write_text(GLSLC)
        self.glslc.chmod(0o755)
        env = mock.patch.dict(os.environ, {
            "AGX_SPIRV_CACHE": str(self.tmp / "cache"), "FAKE_LOG": str(self.tmp / "log"), "FAKE_VERSION": "1"})
        env.start()
        self.addCleanup(env.stop)
        self.root = self.checkout("one")

    def checkout(self, name):
        root = self.tmp / name
        root.mkdir()
        (root / "a.comp").write_text('#version 450\n#include "b.glsl"\n')
        (root / "b.glsl").write_text('#ifdef HOOK\n# include "c.glsl"\n#endif\n')
        return root

    def compile(self, *options, root=None):
        """Compile a.comp in a new build. Return whether glslc ran."""
        root = root or self.root
        log = self.tmp / "log"
        before = log.stat().st_size if log.exists() else 0
        out = root / "out.spv"
        out.unlink(missing_ok=True)
        cache = SpirvCache(str(self.glslc))
        cache.compile(root, "a.comp", list(options), out)
        self.assertEqual(out.read_text(), " ".join(options) + "\n" + (root / "a.comp").read_text())
        return log.stat().st_size > before

    def test_reuses_across_checkouts(self):
        self.assertTrue(self.compile("-DX=1"))
        self.assertFalse(self.compile("-DX=1"))
        self.assertFalse(self.compile("-DX=1", root=self.checkout("two")))

    def test_every_input_counts(self):
        self.compile("-DX=1")
        self.assertTrue(self.compile("-DX=2"))
        (self.root / "a.comp").write_text('#version 460\n#include "b.glsl"\n')
        self.assertTrue(self.compile("-DX=1"))
        (self.root / "b.glsl").write_text('#include "c.glsl"\n')
        self.assertTrue(self.compile("-DX=1"))
        (self.root / "c.glsl").write_text("int c;\n")  # was missing
        self.assertTrue(self.compile("-DX=1"))
        (self.root / "c.glsl").write_text("int d;\n")
        self.assertTrue(self.compile("-DX=1"))
        self.assertFalse(self.compile("-DX=1"))

    def test_compiler_counts(self):
        self.compile()
        with mock.patch.dict(os.environ, FAKE_VERSION="2"):
            self.assertTrue(self.compile())
        self.glslc.write_text(GLSLC + "# rebuilt\n")
        self.assertTrue(self.compile())

    def test_unclear_include_is_not_cached(self):
        (self.root / "b.glsl").write_text("#include NAME\n")
        self.assertTrue(self.compile())
        self.assertTrue(self.compile())

    def test_damaged_entry_is_replaced(self):
        self.compile()
        entry, = (self.tmp / "cache").iterdir()
        for damaged in (b"", entry.read_bytes()[:-1], entry.read_bytes() + b"x"):
            entry.write_bytes(damaged)
            self.assertTrue(self.compile())
            self.assertFalse(self.compile())

    def test_failed_compile_is_not_cached(self):
        self.glslc.write_text(GLSLC + "exit 1\n")
        for _ in range(2):
            with self.assertRaises(subprocess.CalledProcessError):
                self.compile()
        self.assertEqual(list((self.tmp / "cache").iterdir()), [])

    def test_empty_setting_turns_it_off(self):
        with mock.patch.dict(os.environ, AGX_SPIRV_CACHE=""):
            self.assertTrue(self.compile())
            self.assertTrue(self.compile())
        self.assertFalse((self.tmp / "cache").exists())

    @unittest.skipIf(os.geteuid() == 0, "root ignores permissions")
    def test_unwritable_directory_still_builds(self):
        cache = self.tmp / "cache"
        cache.mkdir()
        cache.chmod(stat.S_IRUSR | stat.S_IXUSR)
        self.addCleanup(cache.chmod, 0o755)
        self.assertTrue(self.compile())
        self.assertTrue(self.compile())

    def test_finish_drops_old_entries(self):
        self.compile("-DOLD")
        old, = (self.tmp / "cache").iterdir()
        os.utime(old, (0, old.stat().st_mtime - KEEP_SECONDS - 60))
        self.compile("-DNEW")
        with contextlib.redirect_stdout(io.StringIO()):
            SpirvCache(str(self.glslc)).finish()
        self.assertFalse(old.exists())
        self.assertFalse(self.compile("-DNEW"))


if __name__ == "__main__":
    unittest.main()
