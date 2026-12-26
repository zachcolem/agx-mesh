"""Exercise the integrated build's offline checks with tiny local caches."""
import hashlib
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

import check_pack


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

    def test_pack_exports_and_inputs_for_g13s_and_other_targets(self):
        src = Path(__file__).resolve().parent
        shutil.copy2(src / "chip_caps.py", self.mesh)
        plugin = self.mesh / "ggml-agx"
        (plugin / "build").mkdir(parents=True)
        captured = plugin / "build" / "captured.env"
        generator = plugin / "generate.sh"
        generator.write_text(
            "#!/bin/sh\n"
            "set -eu\n"
            f"env | grep '^GGML_AGX_' | sort > '{captured}'\n"
            f"printf 'pack-%s' \"$1\" > '{plugin / 'build'}/pack-'\"$1\"'.bin'\n"
        )
        generator.chmod(0o755)
        g13s_opt_in = (
            "DENSE_FUSE", "Q4K_V3", "FAST_Q56K", "ID_Q8_FAST", "TILE_Q4_0", "SOLO3",
            "FAST_PREFILL", "ID_Q4K_V3", "DFLASH_TURBO", "Q36_TURBO", "ATTN_BATCH", "DEQUANT_GEMM",
        )
        # g13s exports all 12 opt-in families + standard G13S tuning + algorithms and stamps them in .sha256.
        clean_env = {k: v for k, v in self.env.items() if not k.startswith("GGML_AGX_")}
        subprocess.run(["bash", "build.sh", "pack", "g13s"], cwd=self.mesh, env=clean_env, check=True, timeout=10)
        exported = dict(line.split("=", 1) for line in captured.read_text().splitlines())
        self.assertEqual(exported["GGML_AGX_TARGET"], "g13s")
        self.assertEqual(exported["GGML_AGX_COMM"], "1")
        for flag in g13s_opt_in:
            self.assertEqual(exported.get("GGML_AGX_" + flag), "1", flag)
        self.assertEqual(exported, check_pack.pack_env("g13s"))
        stamp_lines = (plugin / "build" / "pack-g13s.bin.sha256").read_text().splitlines()
        self.assertEqual(len(stamp_lines), 5)
        self.assertEqual(stamp_lines[1], " ".join(g13s_opt_in))
        # A legacy 4-line stamp (without the g13s opt-in families line) must be rejected as stale.
        (plugin / "build" / "pack-g13s.bin.sha256").write_text("\n".join([stamp_lines[0], *stamp_lines[2:]]) + "\n")
        res = subprocess.run(["bash", "build.sh", "buildinfo", "g13s"], cwd=self.mesh, env=clean_env,
                             text=True, capture_output=True, timeout=10)
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("stale kernel pack", res.stderr)
        # Non-G13S targets export none of the G13S-only switches and keep the 4-line stamp.
        for target in ("g14x", "g15s", "g16s"):
            with self.subTest(target=target):
                subprocess.run(["bash", "build.sh", "pack", target], cwd=self.mesh, env=clean_env,
                               check=True, timeout=10)
                exported = dict(line.split("=", 1) for line in captured.read_text().splitlines())
                self.assertEqual(exported, check_pack.pack_env(target))
                for flag in (*g13s_opt_in, "Q8_U1", "MM_TILES", "REGCMAT", "Q8OCC", "Q8OCC2", "Q8OCC3"):
                    self.assertNotIn("GGML_AGX_" + flag, exported)
                other_stamp = (plugin / "build" / f"pack-{target}.bin.sha256").read_text().splitlines()
                self.assertEqual(len(other_stamp), 4)

    def test_check_pack_rejects_omitting_any_expected_kernel(self):
        counts = {"g13s": 417, "g14x": 207, "g15s": 186, "g16s": 186}
        for target, expected_count in counts.items():
            names = check_pack.expected_kernels(target)
            self.assertEqual(len(names), expected_count, target)
            self.assertEqual(len(set(names)), expected_count, target)
        base_names = check_pack.expected_kernels("g13s", base_only=True)
        self.assertEqual(len(base_names), 322)
        self.assertEqual(len(set(base_names)), 322)

        # Stripping ANY single kernel from the default expected inventory (417 g13s, 207 g14x,
        # 186 g15s, 186 g16s) must fail default check_pack.validate() with no extra flags.
        for target in ("g13s", "g14x", "g15s", "g16s"):
            tag, hdr = check_pack.FORMATS[target]
            names = check_pack.expected_kernels(target)
            records = [struct.pack("<32sII", n.encode(), tag, 4) + bytes(hdr - 8) + b"test" for n in names]
            full_pack = b"".join(records)
            self.assertEqual(check_pack.validate(target, full_pack), len(names))
            for idx, omitted in enumerate(names):
                stripped = b"".join(records[:idx] + records[idx + 1:])
                with self.assertRaises(ValueError) as ctx:
                    check_pack.validate(target, stripped)
                if omitted not in ("comm_copy", "comm_mark", "comm_wait", "comm_add"):
                    self.assertIn(omitted, str(ctx.exception))

        # Plain CLI `check_pack.py g13s <pack>` must validate all 417 kernels by default,
        # reject a 416-kernel pack missing merge128_g (or any other expected kernel) with NO flags,
        # keep `--require-fast-dense` working as a backwards-compatible alias, and accept a legacy
        # 322-kernel base pack only when `--base-only` is passed.
        src = Path(__file__).resolve().parent
        tag, hdr = check_pack.FORMATS["g13s"]
        g13_names = check_pack.expected_kernels("g13s")
        g13_records = {n: struct.pack("<32sII", n.encode(), tag, 4) + bytes(hdr - 8) + b"test" for n in g13_names}
        pack_file = self.mesh / "pack-g13s.bin"
        pack_file.write_bytes(b"".join(g13_records[n] for n in g13_names))
        for cli_args in (["g13s", str(pack_file)],
                         ["g13s", str(pack_file), "--require-fast-dense"],
                         ["--require-fast-dense", "g13s", str(pack_file)]):
            res = subprocess.run([sys.executable, "-B", str(src / "check_pack.py"), *cli_args],
                                 capture_output=True, text=True, timeout=10)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("417 kernels verified", res.stdout)
        for omitted in ("comm_wait_hb", "add_rms_reduce8k", "merge128_g", "dqg_gemm_32x32"):
            self.assertIn(omitted, g13_records)
            pack_file.write_bytes(b"".join(g13_records[n] for n in g13_names if n != omitted))
            # Plain CLI (no flags) MUST reject the 416-kernel pack!
            res = subprocess.run(
                [sys.executable, "-B", str(src / "check_pack.py"), "g13s", str(pack_file)],
                capture_output=True, text=True, timeout=10,
            )
            self.assertNotEqual(res.returncode, 0, omitted)
            self.assertIn(omitted, res.stderr)
        # Legacy 322-kernel base pack: rejected by plain CLI, accepted only with --base-only.
        pack_file.write_bytes(b"".join(g13_records[n] for n in base_names))
        res = subprocess.run(
            [sys.executable, "-B", str(src / "check_pack.py"), "g13s", str(pack_file)],
            capture_output=True, text=True, timeout=10,
        )
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("missing 95 expected g13s kernel", res.stderr)
        res_base = subprocess.run(
            [sys.executable, "-B", str(src / "check_pack.py"), "--base-only", "g13s", str(pack_file)],
            capture_output=True, text=True, timeout=10,
        )
        self.assertEqual(res_base.returncode, 0, res_base.stderr)
        self.assertIn("322 kernels verified", res_base.stdout)
