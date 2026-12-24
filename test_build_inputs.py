"""Exercise the integrated build's offline checks with tiny local caches."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class BuildInputs(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="mesh inputs ")
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.mesh = root / "agx-mesh"
        self.runtime = self.mesh / "agx-runtime"
        self.runtime.mkdir(parents=True)
        src = Path(__file__).resolve().parent
        shutil.copy2(src / "build.sh", self.mesh)
        for name in ("chips.def", "mesa.sh"):
            shutil.copy2(src / "agx-runtime" / name, self.runtime)
        self.env = dict(os.environ, MESH_ROOT=str(root))
        lock = []
        for name in ("boltlink", "llama.cpp"):
            path = root / name
            subprocess.run(["git", "init", "-q", "--template=", str(path)], check=True)
            subprocess.run(["git", "-C", str(path), "-c", "user.name=Test", "-c", "user.email=test@example.org",
                            "commit", "-q", "--no-gpg-sign", "--allow-empty", "-m", "Input"], check=True)
            rev = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
            lock.append(f"{name} {rev}\n")
        (self.mesh / "components.lock").write_text("".join(lock))
        self.rev = "a" * 40
        self.archive = b"test archive"
        digest = hashlib.sha256(self.archive).hexdigest()
        (self.runtime / "mesa.lock").write_text(f"{self.rev} {digest}\n")
        self.headers = ["asahi_drm.h", "drm.h", "drm_mode.h"]
        self.manifest = self.runtime / "uapi.sha256"
        self.manifest.write_text("".join(f"{hashlib.sha256(h.encode()).hexdigest()}  {h}\n" for h in self.headers))

    def verify(self, error=None):
        res = subprocess.run(["bash", "build.sh", "verify"], cwd=self.mesh, env=self.env,
                             text=True, capture_output=True, timeout=10)
        if error is None:
            self.assertEqual(res.returncode, 0, res.stderr)
        else:
            self.assertNotEqual(res.returncode, 0)
            self.assertIn(error, res.stdout + res.stderr)

    def test_no_cache_and_incomplete_manifest(self):
        self.verify()
        lines = self.manifest.read_text().splitlines(keepends=True)
        for invalid in (lines[1:], lines[:2] + lines[:1], lines + ["bad\n"]):
            self.manifest.write_text("".join(invalid))
            self.verify("uapi.sha256")

    def test_check_skips_a_simulator_that_passed(self):
        boltlink = self.mesh.parent / "boltlink"
        bin_dir = self.mesh.parent / "bin"
        bin_dir.mkdir()
        log = self.mesh.parent / "log"
        for name in ("python3", "ctest", "make"):
            (bin_dir / name).write_text(f'#!/bin/sh\necho "{name} $*" >> "$LOG"\n[ "$FAIL" != "{name} $3" ]\n')
            (bin_dir / name).chmod(0o755)
        env = dict(self.env, PATH=f"{bin_dir}:{os.environ['PATH']}", LOG=str(log), FAIL="",
                   XDG_CACHE_HOME=str(self.mesh.parent / "cache"))
        env.pop("RERUN_SIM", None)

        def commit(name, text):
            (boltlink / name).parent.mkdir(exist_ok=True)
            (boltlink / name).write_text(text)
            subprocess.run(["git", "-C", str(boltlink), "add", "."], check=True)
            subprocess.run(["git", "-C", str(boltlink), "-c", "user.name=Test", "-c", "user.email=test@example.org",
                            "commit", "-q", "--no-gpg-sign", "-m", name], check=True)

        def ran(ok=True, **extra):
            log.write_text("")
            result = subprocess.run(["bash", "build.sh", "check"], cwd=self.mesh, env=dict(env, **extra),
                                    text=True, capture_output=True, timeout=10)
            self.assertEqual(result.returncode == 0, ok, result.stderr)
            sim = "sim-quick" in log.read_text()
            self.assertEqual("skipped" in result.stdout, not sim)
            self.assertEqual(f"make -C {self.mesh}/ggml-agx test" in log.read_text(), ok)
            return sim

        self.assertTrue(ran())
        self.assertTrue(ran())  # no sources to identify yet
        for name in ("driver/tb_xdma.c", "include/uapi.h", "sim/sim_test.c", "Makefile", "README.md"):
            commit(name, "one\n")
        self.assertTrue(ran(ok=False, FAIL="make sim-quick"))  # a failure is not recorded
        self.assertTrue(ran())
        self.assertFalse(ran())
        self.assertTrue(ran(RERUN_SIM="1"))
        commit("README.md", "two\n")
        self.assertFalse(ran())
        self.assertTrue(ran(CFLAGS="-O0"))
        (boltlink / "sim" / "new.c").write_text("untracked\n")
        self.assertTrue(ran())
        self.assertTrue(ran())
        commit("sim/new.c", "three\n")
        self.assertTrue(ran())
        self.assertFalse(ran())
        (boltlink / "driver" / "tb_xdma.c").write_text("changed\n")
        self.assertTrue(ran())

    def test_generator_rejects_a_conflicting_revision_before_fetching(self):
        generator = self.runtime / "generator"
        generator.mkdir()
        shutil.copy2(Path(__file__).resolve().parent / "agx-runtime/generator/generate.sh", generator)
        out = self.runtime / "output"
        result = subprocess.run(["sh", generator / "generate.sh", "b" * 40, out], cwd=self.runtime,
                                text=True, capture_output=True, timeout=10)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("mesa.lock", result.stderr)
        self.assertFalse(out.exists())

    def test_both_generators_and_runtime_must_agree(self):
        runtime = self.runtime / "build"
        dirs = [runtime / "uapi"]
        for cache in (runtime / "native", self.mesh / "ggml-agx" / "build"):
            cache.mkdir(parents=True)
            archive = cache / f"mesa-{self.rev}.tar.gz"
            archive.write_bytes(b"stale")
            self.verify("mesa.lock")
            archive.write_bytes(self.archive)
            dirs.append(cache / f"mesa-{self.rev}" / "include" / "drm-uapi")
        for path in dirs:
            path.mkdir(parents=True)
            for h in self.headers:
                (path / h).write_text(h)
        self.verify()
        for path in dirs:
            with self.subTest(path=path):
                (path / "drm.h").write_text("stale")
                self.verify("drm.h")
                (path / "drm.h").write_text("drm.h")
