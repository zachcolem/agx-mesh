"""Launcher tests with metadata-only GGUF files. No weights or GPU needed."""
import contextlib
import io
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import gguf_meta
import mesh


def string(value):
    raw = value.encode()
    return struct.pack("<Q", len(raw)) + raw


def gguf(fields, version=3):
    data = struct.pack("<4sIQQ", b"GGUF", version, 0, len(fields))
    for key, value in fields:
        data += string(key)
        if isinstance(value, str):
            data += struct.pack("<I", 8) + string(value)
        elif isinstance(value, int):
            data += struct.pack("<II", 4, value)
        else:
            data += value  # encoded array or malformed fixture
    return data


class Profiles(unittest.TestCase):
    hosts = ["--hosts", "10.0.0.1", "10.0.0.2"]
    rank = ["rank", *hosts, "--index", "0", "--link", "/dev/tb_xdma0"]
    qwen = {
        "general.architecture": "qwen4exp",
        "qwen4exp.block_count": 41,
        "qwen4exp.embedding_length": 2048,
        "qwen4exp.expert_count": 256,
        "qwen4exp.expert_used_count": 8,
        "qwen4exp.hyper_connection.count": 4,
        "qwen4exp.nextn_predict_layers": 1,
    }

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.model = Path(tmp.name) / "unrelated name.gguf"
        dt = patch.object(mesh, "DT_COMPAT", Path(tmp.name) / "missing")
        dt.start()
        self.addCleanup(dt.stop)
        render = patch.object(mesh, "RENDER", Path(tmp.name) / "render")
        render.start()
        self.addCleanup(render.stop)

    def plan(self, role, *extra):
        options = self.hosts if role == "client" else ["--target", "g13s"]
        return mesh.plan(mesh.parse([role, "--model", str(self.model), "--dry-run", *options, *extra]))

    def test_tuned_profile_with_mixed_metadata_in_any_order(self):
        fields = [("tokenizer.ggml.tokens", struct.pack("<IIQ", 9, 8, 2) + string("") + string("word")),
                  ("numeric", struct.pack("<IIQ3d", 9, 12, 3, 0.5, 1, 2)),
                  ("split.no", struct.pack("<IH", 2, 0)), *reversed(self.qwen.items())]
        for version in (2, 3):
            self.model.write_bytes(gguf(fields, version))
            for role in ("solo", "client"):
                env, cmd = self.plan(role, *(["--target", "g13s"] if role == "solo" else []))
                self.assertEqual(cmd[cmd.index("--spec-type") + 1], "draft-mtp")
                self.assertEqual(cmd[cmd.index("--spec-draft-n-max") + 1], "3")
                self.assertEqual(cmd[cmd.index("--spec-draft-sampling") + 1], "probabilistic")
                self.assertEqual(cmd[cmd.index("--spec-draft-p-min") + 1], "0")
                self.assertEqual([env[k] for k in ("LLAMA_MTP_REUSE", "LLAMA_WIDTH_SLOTS", "LLAMA_KV_ALIGN")],
                                 ["1", "4", "1"])
                gpu = {k: v for k, v in env.items() if k.startswith("GGML_AGX_")}
                if role == "solo":
                    self.assertEqual(len(gpu), 26)
                    self.assertEqual(gpu["GGML_AGX_VERIFY_FUSE3"], "1")
                    self.assertEqual(gpu["GGML_AGX_VF3_Q8"], "uk4f4")
                else:
                    self.assertFalse(gpu)
        for chip in ("g14x", "g16s"):
            env, cmd = self.plan("solo", "--target", chip)
            self.assertIn("draft-mtp", cmd)
            gpu = {k: v for k, v in env.items() if k.startswith("GGML_AGX_")}
            expected = {"GGML_AGX_" + flag: "1" for flag in mesh.chip_caps.ALGORITHMS if flag != "SHARED_GATE"}
            self.assertEqual(gpu, {"GGML_AGX_DISABLE_FUSIONS": "1"} if chip == "g14x" else expected)

    def assert_generic(self, *extra):
        for role in ("solo", "client"):
            env, cmd = self.plan(role, *extra)
            self.assertFalse(any(k.startswith(("GGML_AGX_", "LLAMA_")) for k in env))
            self.assertFalse(any(x.startswith("--spec-") for x in cmd))
            if role == "client":
                self.assertEqual(env["GGML_RPC_REQUIRE_COMM"], "1")
                self.assertIn("--rpc", cmd)
            else:
                self.assertIn("GGML_BACKEND_PATH", env)

    def test_safe_default_for_missing_or_different_metadata(self):
        self.model = self.model.with_name("Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")
        self.assert_generic("--dry-run")
        for key in self.qwen:
            fields = self.qwen.copy()
            del fields[key]
            with self.subTest(missing=key):
                self.model.write_bytes(gguf(fields.items()))
                self.assert_generic()
        for key, value in [("general.architecture", "muse-glimmer"), ("general.architecture", "qwen35moe"),
                           ("qwen4exp.nextn_predict_layers", 0), ("qwen4exp.nextn_predict_layers", 2),
                           ("qwen4exp.embedding_length", 256), ("qwen4exp.expert_count", 4)]:
            with self.subTest(changed=key, value=value):
                self.model.write_bytes(gguf((self.qwen | {key: value}).items()))
                self.assert_generic()
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    self.plan("solo", "--profile", "qwen4")

    def test_muse_auto_profile_only_adds_the_requested_kernel_switch(self):
        self.model.write_bytes(gguf([("general.architecture", "muse-glimmer")]))
        self.assert_generic()
        env, cmd = self.plan("solo")
        expected = (dict(env, GGML_AGX_FAST_DENSE="1"), cmd)
        self.assertEqual(self.plan("solo", "--tune", "FAST_DENSE=1"), expected)
        self.assertEqual(self.plan("solo", "--profile", "generic", "--tune", "FAST_DENSE=1"), expected)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.plan("solo", "--tune", "FAST_DENSE=1", "--tune", "Q8_PAIR=1")

    def test_fast_dense_profile_auto_detection(self):
        self.model.write_bytes(gguf([("general.architecture", "muse-glimmer")]))
        env_auto, cmd_auto = self.plan("solo", "--fast-dense")
        env_gen, cmd_gen = self.plan("solo", "--profile", "generic", "--fast-dense")
        self.assertEqual((env_auto, cmd_auto), (env_gen, cmd_gen))
        self.assertEqual(env_auto["GGML_AGX_QUEUE_DEPTH"], "4")
        self.assertEqual(env_auto["GGML_AGX_FAST_PREFILL"], "1,gu")
        self.assertFalse(any(k.startswith("GGML_AGX_COMM_") for k in env_auto))
        self.model.write_bytes(gguf(self.qwen.items()))
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.plan("solo", "--fast-dense")
        env_forced, _ = self.plan("solo", "--profile", "generic", "--fast-dense")
        self.assertEqual(env_forced["GGML_AGX_FAST_DENSE"], "1")

    def test_generic_override_keeps_transport(self):
        self.model.write_bytes(gguf(self.qwen.items()))
        self.assert_generic("--profile", "generic")
        for target in mesh.TARGETS:
            args = [*self.rank, "--target", target, "--dry-run"]
            env, cmd = mesh.plan(mesh.parse(args))
            plain, plain_cmd = mesh.plan(mesh.parse([*args, "--profile", "generic"]))
            self.assertEqual(plain_cmd, cmd)
            tuning = mesh.gpu_settings("qwen4", mesh.chip_caps.preview_chip(target))
            self.assertEqual(plain, {k: v for k, v in env.items() if k not in tuning})
            self.assertIn("GGML_AGX_XDMA_DEV", plain)
            self.assertNotIn("GGML_AGX_BARRIER", plain)
            self.assertEqual("GGML_AGX_COMM_DIRECT" in plain, target == "g13s")

    def test_fusion_comparison_changes_only_the_gpu_switch(self):
        self.model.write_bytes(gguf(self.qwen.items()))
        for role in (self.rank, ["solo", "--model", str(self.model)], ["probe"]):
            for profile in ("qwen4", "generic"):
                args = [*role, "--target", "g13s", "--profile", profile, "--dry-run"]
                env, cmd = mesh.plan(mesh.parse(args))
                self.assertNotIn("GGML_AGX_DISABLE_FUSIONS", env)
                self.assertEqual(mesh.plan(mesh.parse([*args, "--no-fusions"])),
                                 (dict(env, GGML_AGX_DISABLE_FUSIONS="1"), cmd))

    def test_tuning_overrides_stay_within_selected_profile(self):
        args = [*self.rank, "--target", "g13s", "--dry-run"]
        env, cmd = mesh.plan(mesh.parse(args))
        changed, same_cmd = mesh.plan(mesh.parse([*args, "--tune", "Q8_PAIR=0", "--tune", "EXPERT_GU=",
                                                "--tune", "VERIFY_FUSE=chain,router",
                                                "--tune", "VERIFY_FUSE2=", "--tune", "VERIFY_FUSE3="]))
        self.assertEqual(same_cmd, cmd)
        expected = env | {"GGML_AGX_Q8_PAIR": "0", "GGML_AGX_VERIFY_FUSE": "chain,router"}
        for name in ("EXPERT_GU", "VERIFY_FUSE2", "VERIFY_FUSE3"):
            del expected["GGML_AGX_" + name]
        self.assertEqual(changed, expected)
        self.assertEqual(mesh.plan(mesh.parse(args)), (env, cmd))
        for extra in (["--tune", "Q8_PAIR"], ["--tune", "XDMA_DEV=bad"], ["--tune", "UNKNOWN=1"],
                      ["--profile", "generic", "--tune", "Q8_PAIR=1"],
                      ["--target", "g14x", "--tune", "Q8_PAIR=1"]):
            with self.subTest(extra=extra), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                mesh.parse([*args, *extra])

    def test_malformed_metadata_is_bounded(self):
        full = gguf(self.qwen.items())
        for bad in (b"", b"xxxx" + full[4:], full[:-1], gguf([], 9),
                    gguf([*self.qwen.items(), *self.qwen.items()]),
                    gguf([("array", struct.pack("<IIQ", 9, 8, 2**63))]),
                    gguf([("array", struct.pack("<IIQ", 9, 10, 2**63))]),
                    gguf([("string", struct.pack("<IQ", 8, 2**63))]),
                    gguf([("invalid", struct.pack("<I", 99))])):
            self.model.write_bytes(bad)
            with self.subTest(bad=bad[:32]), self.assertRaises(ValueError):
                gguf_meta.read_fields(self.model, set(self.qwen))
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.plan("client")
