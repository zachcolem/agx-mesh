"""Offline tests for per-device tuning, local reports and the shader fixtures."""
import contextlib
import io
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import chip_caps as caps
import chip_report as report


class ChipSupport(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.table = self.root / "agx-runtime/chips.def"
        self.table.parent.mkdir()
        self.text = caps.TABLE.read_text()

    def test_exact_chip_only(self):
        self.assertIsNone(caps.CHIPS["t6020"].setting("WORK", allow_seed=True))
        for chip in caps.CHIPS.values():
            for key, row in chip.tuning.items():
                self.assertEqual(chip.setting(key, allow_seed=True), row)
                if not row.tested:
                    self.assertIsNone(chip.setting(key))
                    self.assertIn("omarchy-mlx v0.7.58", row.source)
        self.assertEqual(caps.CHIPS["t6021"].setting("WORK", allow_seed=True).value, 200000)
        self.assertFalse(any(c.generation >= 17 for c in caps.CHIPS.values()))
        self.table.write_text(self.text.replace(
            next(line for line in self.text.splitlines() if "QMM_STEP_K" in line), ""))
        with self.assertRaises(ValueError):
            caps.read_table(self.table)

    def test_duplicate_unknown_or_unbacked(self):
        row = next(line for line in self.text.splitlines() if line.startswith("TUNE("))
        for bad in (row, row.replace("6000", "9999"), row.replace("WORK", "OTHER"),
                    row.replace("SEED", "TESTED"), row.replace("10000", "0")):
            self.table.write_text(self.text.replace(row, bad) if bad != row else self.text + row)
            with self.assertRaises(ValueError):
                caps.read_table(self.table)

    def test_promotion_requires_matching_report(self):
        path = "measurements/chips/test.json"
        self.table.write_text(self.text.replace(
            '10000, SEED, "omarchy-mlx v0.7.58 encoder.h#kBatchWorkCalibration"',
            f'10000, TESTED, "{path}"'))
        data = dict(schema=1, result="pass", soc="t6000", target="g13s", trials={"WORK": 10000},
                    passed=list(caps.REPORT_OPS), stage="complete")
        (self.root / path).parent.mkdir(parents=True)
        for wrong in (dict(result="fail"), dict(soc="t6001"), dict(trials={"WORK": 9999}),
                      dict(passed=["add"]), dict(stage="build"), dict(target="g14x")):
            (self.root / path).write_text(json.dumps(data | wrong))
            with self.assertRaises(ValueError):
                caps.read_table(self.table)
        (self.root / path).write_text(json.dumps(data))
        chip = caps.read_table(self.table)[1]["t6000"]
        self.assertTrue(chip.setting("WORK").tested)

    def run_report(self, soc=0x6030, fail=False, allow="1"):
        values = [0] * len(report.PARAMS.unpack(bytes(report.PARAMS.size)))
        values[:9] = [1 << 47, 15, ord("S"), 0x11, soc, 1, 2, 10, 0]
        values[9:11] = [0x7f, 0x7f]
        values[79:81] = [3, 0]
        path = self.root / "report.json"
        calls = []

        def execute(cmd, **kw):
            if cmd[0] == "runner":
                self.assertEqual(kw["env"]["AGX_RENDER_NODE"], "/dev/dri/renderD130")
                calls.append(cmd)
                if fail:
                    raise OSError("private diagnostics")
            return subprocess.CompletedProcess(cmd, 0, stdout="private output")

        with patch.object(Path, "home", return_value=self.root), \
             patch.object(Path, "resolve", return_value=Path("aurora")), \
             patch.object(report, "render_nodes", return_value=[Path("/dev/dri/renderD130")]), \
             patch.object(os, "access", return_value=True), \
             patch.object(report, "gpu_params", return_value=values), \
             patch.object(report, "build_check", return_value=("runner", "compiler")), \
             patch.object(subprocess, "run", side_effect=execute), \
             patch.dict(os.environ, AGX_ALLOW_UNVALIDATED=allow, AGX_RENDER_NODE="/dev/dri/renderD130"), \
             contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            rc = report.self_check(path)
        self.assertNotIn("private", path.read_text())
        self.assertNotIn(str(self.root), path.read_text())
        data = json.loads(path.read_text())
        self.assertEqual(rc, int(data["result"] != "pass"))
        return data, calls

    def test_local_report(self):
        data, calls = self.run_report()
        self.assertEqual(data["passed"], list(caps.REPORT_OPS))
        self.assertEqual(data["trials"], {"WORK": 15000, "MOE_Q4_WORK": 30000})
        self.assertEqual([cmd[4] for cmd in calls[-2:]], ["15000", "30000"])
        self.assertEqual(data["enabled_cores"], 14)
        self.assertTrue(data["spill_launch"])
        self.assertEqual(data["result"], "pass")
        self.assertEqual(self.run_report(fail=True)[0]["result"], "fail")
        for kwargs in ({"soc": 0x8152}, {"soc": 0x6040}, {"allow": "0"}):
            data, calls = self.run_report(**kwargs)
            self.assertEqual((data["result"], calls), ("fail", []))

    def test_tile_trial(self):
        data = {"passed": [], "trials": {}}
        with patch.object(report, "build_check", return_value=("runner", "compiler")), \
             patch.object(subprocess, "run") as execute:
            report.run_checks(data, caps.CHIPS["t6040"], self.root)
        self.assertEqual(execute.call_args.args[0][2:6], ["5", "64", "0", "32"])
        self.assertEqual(data["trials"]["QMM_STEP_K"], 32)
        self.assertEqual(len(data["kernel_sha256"]), 7)

    def test_cpu_reference(self):
        exe = self.root / "check"
        subprocess.run(["c++", "-std=c++17", "-O2", "-DCPU_ONLY", "-DBA_G13",
                        "-I", report.ROOT / "agx-runtime/include", report.GENERAL / "check.cpp",
                        "-o", exe], check=True)
        subprocess.run([exe], check=True)

    @unittest.skipUnless(os.getenv("AGX_TEST_COMPILER"), "set AGX_TEST_COMPILER to an agx-spirv build")
    def test_wrapper(self):
        def compile_shader(source, *flags):
            spv = self.root / "test.spv"
            subprocess.run(["glslc", "-O", "--target-env=vulkan1.3", *flags, source, "-o", spv], check=True)
            return subprocess.run([os.environ["AGX_TEST_COMPILER"], "--views", spv], capture_output=True)

        for op in range(6):
            r = compile_shader(report.GENERAL / "general.comp", "-DLANES=32", f"-DOP={op}")
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(struct.unpack_from("<I", r.stdout, 8)[0], 0x88000001 | (2 if op == 5 else 0))
        source = report.GENERAL / "indexed.comp"
        self.assertEqual(compile_shader(source).returncode, 0)
        self.assertEqual(compile_shader(source, "-DCOLS=16").returncode, 1)
        bad = self.root / "bad.comp"
        text = (report.GENERAL / "general.comp").read_text()
        bad.write_text(text.replace("binding = 27", "binding = 7"))
        for op, mask in [(0, 0x80000081), (1, 0x81)]:
            r = compile_shader(bad, "-I" + str(report.GENERAL), "-DLANES=32", f"-DOP={op}")
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(struct.unpack_from("<I", r.stdout, 8)[0], mask)
        for edit in (text.replace("binding = 27", "binding = 31"), text.replace("stride[4]", "stride[32]")):
            bad.write_text(edit)
            self.assertEqual(compile_shader(bad, "-I" + str(report.GENERAL), "-DLANES=32", "-DOP=0").returncode, 1)
