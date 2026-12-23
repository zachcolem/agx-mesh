"""Exercise chip policy without a render node, a network or a model."""
import contextlib
import io
import os
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest.mock import patch

import chip_caps
import mesh


class Capabilities(unittest.TestCase):
    rank = ["rank", "--hosts", "10.0.0.1", "10.0.0.2", "--index", "0", "--link", "/dev/tb_xdma0"]

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.compat = Path(tmp.name) / "compatible"
        for change in (patch.object(mesh, "DT_COMPAT", self.compat),
                       patch.object(mesh, "RENDER", self.compat.parent / "render"),
                       patch.dict(os.environ)):
            change.start()
            self.addCleanup(change.stop)
        os.environ.pop("AGX_ALLOW_UNVALIDATED", None)

    def launch(self, *args, error=None):
        out, err = io.StringIO(), io.StringIO()
        with patch.object(sys, "argv", ["mesh.py", *args]), contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            if error:
                with self.assertRaises(SystemExit) as done:
                    mesh.main()
                self.assertEqual(done.exception.code, 2)
                self.assertIn(error, err.getvalue())
                self.assertEqual(out.getvalue(), "")
            else:
                mesh.main()
        return out.getvalue(), err.getvalue()

    def test_missing_device_only_allows_explicit_offline_previews(self):
        self.launch("probe", "--dry-run", error="cannot detect")
        self.launch("probe", "--target", "g13s", error="cannot detect")
        for target in mesh.TARGETS:
            cmd, err = self.launch("probe", "--dry-run", "--target", target)
            self.assertIn("offline --target preview", err)
            self.assertIn(f"/{target}/libggml-agx.so", cmd)
        mesh.RENDER.touch()
        with patch.object(mesh.platform, "machine", return_value="aarch64"):
            self.launch("probe", "--dry-run", "--target", "g13s", error="cannot detect")

    def test_unknown_and_ambiguous_chips_fail_even_with_both_overrides(self):
        os.environ["AGX_ALLOW_UNVALIDATED"] = "1"
        for data in (b"apple,t6002\0", b"apple,t9999\0apple,t6000\0", b"apple,t6000\0apple,t6040\0",
                     b"apple,arm-platform\0", b"apple,t60\xff00\0", b""):
            self.compat.write_bytes(data)
            for extra in ([], ["--target", "g13s"]):
                with self.subTest(data=data, extra=extra):
                    self.launch("probe", "--dry-run", *extra, error="error:")

    def test_explicit_target_cannot_override_the_chip(self):
        self.compat.write_bytes(b"apple,j614s\0apple,t6040\0apple,arm-platform\0")
        for extra in ([], ["--dry-run"]):
            self.launch("probe", "--target", "g13s", *extra, error="conflicts with detected M4 Pro")
        auto, err = self.launch("probe", "--dry-run")
        self.assertIn("detected M4 Pro", err)
        self.assertEqual(auto, self.launch("probe", "--dry-run", "--target", "g16s")[0])

    def test_all_opt_in_chips_are_conservative_even_with_matching_target(self):
        for chip in mesh.CHIPS.values():
            if chip.access != "OPT_IN":
                continue
            self.compat.write_text("apple," + chip.soc + "\0")
            args = [*self.rank, "--dry-run", "--target", chip.target]
            with self.subTest(soc=chip.soc):
                for value in (None, "0", "yes"):
                    os.environ.pop("AGX_ALLOW_UNVALIDATED", None)
                    if value:
                        os.environ["AGX_ALLOW_UNVALIDATED"] = value
                    self.launch(*args, error="AGX_ALLOW_UNVALIDATED=1")
                os.environ["AGX_ALLOW_UNVALIDATED"] = "1"
                cmd, err = self.launch(*args)
                self.assertIn("untested", err)
                self.assertIn("host staging", err)
                settings, _ = mesh.plan(mesh.parse(args))
                gpu = {k: v for k, v in settings.items() if k.startswith("GGML_AGX_")}
                self.assertEqual(gpu, {"GGML_AGX_COMM_STATS": "1", "GGML_AGX_XDMA_DEV": "/dev/tb_xdma0",
                                       "GGML_AGX_DISABLE_FUSIONS": "1"})
                self.assertEqual(cmd, self.launch(*args, "--gpu-direct", "off")[0])
                self.launch(*args, "--gpu-direct", "on", error="unavailable")

    def test_g15s_requires_t6030_and_cannot_borrow_a_tested_policy(self):
        os.environ["AGX_ALLOW_UNVALIDATED"] = "1"
        args = [*self.rank, "--dry-run"]
        for soc in ("t8122", "t6031", "t6034", "t6032"):
            self.compat.write_text("apple," + soc + "\0")
            self.launch(*args, "--target", "g15s", error="error:")
        self.compat.write_bytes(b"apple,j516s\0apple,t6030\0")
        chip = mesh.detect_chip()
        self.assertEqual((chip.target, chip.access, chip.evidence.coverage), ("g15s", "OPT_IN", "UNTESTED"))
        self.assertTrue(all(chip.policy(f) == "OFF" for f in chip_caps.FEATURES))
        cmd, err = self.launch(*args)
        self.assertIn("Kernel overrides are disabled", err)
        self.assertIn("GGML_AGX_DISABLE_FUSIONS=1", cmd)
        self.assertEqual(cmd, self.launch(*args, "--target", "g15s", "--no-fusions", "--gpu-direct", "off")[0])
        self.launch(*args, "--target", "g16s", error="conflicts with detected M3 Pro")
        self.launch(*args, "--gpu-direct", "on", error="unavailable")
        for flag in ("VERIFY_FUSE=1", "ELIDE_BARRIERS=1", "Q8_VERIFY=1", "SHARED_GATE=1"):
            self.launch(*args, "--tune", flag, error="--tune needs")

    def test_override_is_honoured_or_explained(self):
        self.compat.write_bytes(b"apple,t6001\0")
        args = [*self.rank, "--dry-run", "--tune", "Q8_VERIFY=1"]
        self.launch(*args, error="AGX_ALLOW_UNVALIDATED=1")
        os.environ["AGX_ALLOW_UNVALIDATED"] = "1"
        cmd, err = self.launch(*args)
        self.assertIn("untested on this chip", err)
        self.assertIn("GGML_AGX_Q8_VERIFY=1 ", cmd)
        self.assertNotIn("GGML_AGX_JOIN_CDM", cmd)
        self.assertNotIn("GGML_AGX_Q8_VERIFY", self.launch(*args, "--tune", "Q8_VERIFY=")[0])
        for flag in ("BARRIER=0x174", "ELIDE_BARRIERS=1", "JOIN_CDM=1", "CACHE=1", "Q8_PAIR=1"):
            self.launch(*args, "--tune", flag, error="disabled on M1 Max")
        self.launch(*args, "--target", "g16s", error="conflicts with detected M1 Max")

    def test_offer_and_group_outcome_are_distinct(self):
        for soc, choice, direct in (("t6000", "auto", True), ("t6000", "off", False),
                                    ("t6040", "auto", False), ("t6040", "on", True)):
            self.compat.write_text("apple," + soc + "\0")
            cmd, err = self.launch(*self.rank, "--gpu-direct", choice, "--dry-run")
            self.assertEqual("GGML_AGX_COMM_DIRECT=1" in cmd, direct)
            self.assertEqual("GGML_AGX_COMM_DEFER=1" in cmd, direct)
            self.assertIn("All ranks must agree" if direct else "group uses host staging", err)
            self.assertIn("mode=host-staged", err)
        self.assertIn("experimental", err)
        cmd, err = self.launch(*self.rank, "/dev/tb_xdma1", "--gpu-direct", "on", "--dry-run")
        self.assertIn("GGML_AGX_COMM_DIRECT=1", cmd)
        self.assertIn("striped two-cable pair", err)

    def test_matrix_is_available_offline_with_a_source_for_each_state(self):
        out, _ = self.launch("capabilities")
        for soc, chip in mesh.CHIPS.items():
            self.assertIn(soc, out)
            self.assertEqual(set(chip.features), set(chip_caps.FEATURES))
            for proof in [chip.evidence, *(p for cap in chip.features.values() for p in cap.evidence)]:
                filename, anchor = proof.source.split("#")
                doc = (Path(mesh.__file__).parent / filename).read_text()
                self.assertIn("## " + anchor.replace("-", " "), doc.lower())
        out, _ = self.launch("capabilities", "--chip", "t6040")
        for label in chip_caps.COVERAGE.values():
            self.assertIn(label, out)
        for flag in chip_caps.ALGORITHMS:
            proofs = mesh.CHIPS["t6040"].features[flag].evidence
            self.assertEqual({proof.coverage for proof in proofs}, {"MODEL", "NO_MODEL"}, flag)
        self.assertIn("EXPERIMENTAL", out)
        self.assertIn("group", out)

    def test_m4_general_algorithms_are_independent_of_m1_tuning(self):
        self.compat.write_bytes(b"apple,t6040\0")
        args = ["probe", "--dry-run"]
        cmd, err = self.launch(*args)
        self.assertNotIn("pending validation", err)
        expected = {"WEIGHTED8", "PREFILL_HC", "PREFILL_SHARED", "FAST_SEL",
                    "VERIFY_FUSE", "VERIFY_FUSE2", "VERIFY_FUSE3"}
        self.assertEqual(expected | {"SHARED_GATE"}, set(chip_caps.ALGORITHMS))
        self.assertEqual({k.removeprefix("GGML_AGX_") for k in mesh.parse(args).tuning}, expected)
        for flag in expected:
            self.assertEqual(mesh.CHIPS["t6040"].policy(flag), "AUTO")
            self.assertIn(f"GGML_AGX_{flag}=1 ", cmd)
            self.assertNotIn(f"GGML_AGX_{flag}=", self.launch(*args, "--tune", flag + "=")[0])
        for flag in ("BARRIER", "JOIN_CDM", "CACHE", "ELIDE_BARRIERS", "REGCMAT", "Q8V_SEL"):
            self.launch(*args, "--tune", flag + "=1", error="--tune needs")
        self.assertNotIn("GGML_AGX_", self.launch(*args, "--profile", "generic")[0])

    def test_fast_dense_is_an_explicit_m1_pro_switch(self):
        self.compat.write_bytes(b"apple,t6000\0")
        feature = mesh.CHIPS["t6000"].features["FAST_DENSE"]
        self.assertEqual(feature.policy, "EXPERIMENTAL")
        self.assertEqual(feature.evidence[0].coverage, "MODEL")
        self.assertIn("#m1-pro-dense-kernels", feature.evidence[0].source)
        for profile in ("generic", "qwen4"):
            args = [*self.rank, "--profile", profile, "--dry-run"]
            default, err = self.launch(*args)
            self.assertNotIn("FAST_DENSE", default + err)
            enabled, err = self.launch(*args, "--tune", "FAST_DENSE=1")
            self.assertIn("experimental (FAST_DENSE)", err)
            self.assertIn("GGML_AGX_FAST_DENSE=1 ", enabled)
            self.assertEqual(enabled.replace("GGML_AGX_FAST_DENSE=1 ", ""), default)
            for value in ("0", ""):
                cmd, err = self.launch(*args, "--tune", "FAST_DENSE=1", "--tune", "FAST_DENSE=" + value)
                self.assertNotIn("FAST_DENSE", err)
                expected = "GGML_AGX_FAST_DENSE=0 " if value else ""
                self.assertEqual(cmd, enabled.replace("GGML_AGX_FAST_DENSE=1 ", expected))
            self.launch(*args, "--tune", "FAST_DENSE=true", error="FAST_DENSE expects")

    def test_fast_dense_cannot_be_enabled_by_a_shared_pack_or_opt_in(self):
        os.environ["AGX_ALLOW_UNVALIDATED"] = "1"
        for chip in mesh.CHIPS.values():
            if chip.soc == "t6000":
                continue
            self.compat.write_text("apple," + chip.soc + "\0")
            with self.subTest(soc=chip.soc):
                self.assertEqual(chip.policy("FAST_DENSE"), "OFF")
                for profile in ("generic", "qwen4"):
                    self.launch(*self.rank, "--dry-run", "--target", chip.target, "--profile", profile,
                                "--tune", "FAST_DENSE=1", error=f"FAST_DENSE is disabled on {chip.name}")

    def test_m4_shared_gate_is_independent(self):
        self.compat.write_bytes(b"apple,t6040\0")
        args = [*self.rank, "--gpu-direct", "on", "--dry-run"]
        self.assertEqual(mesh.CHIPS["t6040"].policy("SHARED_GATE"), "EXPERIMENTAL")
        default, err = self.launch(*args)
        self.assertNotIn("SHARED_GATE", default + err)
        enabled, err = self.launch(*args, "--tune", "SHARED_GATE=1")
        self.assertIn("experimental (SHARED_GATE)", err)
        self.assertIn("GGML_AGX_SHARED_GATE=1 ", enabled)
        self.assertEqual(default, enabled.replace("GGML_AGX_SHARED_GATE=1 ", ""))
        for value in ("0", ""):
            disabled, err = self.launch(*args, "--tune", "SHARED_GATE=" + value)
            self.assertNotIn("SHARED_GATE", err)
            self.assertEqual(disabled, enabled.replace("GGML_AGX_SHARED_GATE=1 ",
                                                       "GGML_AGX_SHARED_GATE=0 " if value else ""))
            self.assertEqual(enabled, self.launch(*args, "--tune", "SHARED_GATE=" + value,
                                                  "--tune", "SHARED_GATE=1")[0])
        self.launch(*args, "--profile", "generic", "--tune", "SHARED_GATE=1", error="--tune needs")
        self.compat.write_bytes(b"apple,t6000\0")
        cmd, err = self.launch(*args)
        self.assertIn("GGML_AGX_SHARED_GATE=1 ", cmd)
        self.assertNotIn("SHARED_GATE", err)
        self.compat.write_bytes(b"apple,t6041\0")
        os.environ["AGX_ALLOW_UNVALIDATED"] = "1"
        self.launch(*self.rank, "--dry-run", "--tune", "SHARED_GATE=1", error="--tune needs")

    def test_changing_one_policy_does_not_move_other_settings(self):
        self.compat.write_bytes(b"apple,t6040\0")
        args = ["probe", "--dry-run"]
        baseline, _ = self.launch(*args)
        enabled, _ = self.launch(*args, "--tune", "SHARED_GATE=1")
        features = mesh.CHIPS["t6040"].features
        for policy in ("OFF", "PENDING", "AUTO"):
            gate = chip_caps.Capability(policy, features["SHARED_GATE"].evidence)
            with self.subTest(policy=policy), patch.dict(features, SHARED_GATE=gate):
                cmd, err = self.launch(*args)
                self.assertEqual(cmd, baseline if policy == "OFF" else enabled)
                self.assertEqual("SHARED_GATE" in err, policy == "PENDING")
                if policy == "OFF":
                    self.launch(*args, "--tune", "SHARED_GATE=1", error="--tune needs")
                else:
                    self.assertEqual(self.launch(*args, "--tune", "SHARED_GATE=")[0], baseline)

    def test_bad_table_changes_fail_closed(self):
        text = chip_caps.TABLE.read_text()
        for entry in ("CAP(0x6000, GPU_DIRECT, OFF, NO_TEST)", "CAP(0x6001, GPU_DIRECT, AUTO, M1_PAIR)",
                      "CAP(0x6040, FAST_DENSE, AUTO, M4_RUN)",
                      "CAP(0x6040, CACHE, AUTO, TYPO)", "CAP(0x6040, CACHE, AUTO, NO_TEST)",
                      "CAP(0x6040, GUP_DIRECT, AUTO, M1_PAIR)", "CAP(0x06000, CACHE, AUTO, M1_PAIR)",
                      "CAP(0xffff, CACHE, AUTO, M1_PAIR)", 'CHIP(0x6000, 13, \'S\', 0, g13s, TESTED, "M1", M1_PAIR)'):
            with self.subTest(entry=entry), self.assertRaisesRegex(ValueError, "invalid or duplicate"):
                self.compat.write_text(text + entry + "\n")
                chip_caps.read_table(self.compat)

    def test_runtime_and_launcher_cover_the_same_features(self):
        header = chip_caps.TABLE.parent / "include/agx-runtime/runtime.h"
        members = header.read_text().split("enum ba_feature {", 1)[1].split("BA_FEATURE_COUNT", 1)[0]
        self.assertEqual(set(re.findall(r"BA_(\w+)", members)), set(chip_caps.FEATURES))
        for chip in mesh.CHIPS.values():
            settings = mesh.gpu_settings("qwen4", chip)
            for flag in chip_caps.ALGORITHMS:
                with self.subTest(soc=chip.soc, flag=flag):
                    self.assertEqual(chip.enabled(flag), "GGML_AGX_" + flag in settings)
