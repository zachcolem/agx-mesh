"""Run with python3 -B -m unittest. No hardware or network required."""
import argparse
import contextlib
import http.server
import io
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

import benchmark
import check_pack
import mesh


class Commands(unittest.TestCase):
    hosts = ["--hosts", "10.0.0.1", "10.0.0.2"]

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.compat = Path(tmp.name) / "compatible"
        self.compat.write_bytes(b"apple,t6000\0")
        dt = patch.object(mesh, "DT_COMPAT", self.compat)
        dt.start()
        self.addCleanup(dt.stop)
        render = patch.object(mesh, "DRI", self.compat.parent / "render")
        render.start()
        self.addCleanup(render.stop)
        cpu_root = patch.object(mesh, "CPU_ROOT", self.compat.parent / "cpu")
        cpu_root.start()
        self.addCleanup(cpu_root.stop)

    @contextlib.contextmanager
    def fake_cpus(self, slow, fast, metric="cpu_capacity"):
        for cpu in range(slow + fast):
            path = mesh.CPU_ROOT / f"cpu{cpu}" / metric
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("512" if cpu < slow else "1024")
        with patch.object(os, "sched_getaffinity", create=True, return_value=set(range(slow + fast))) as affinity, \
                patch.object(shutil, "which", return_value="taskset"):
            yield affinity

    def test_cpu_layouts(self):
        rank = ["rank", *self.hosts, "--link", "link", "--index"]
        modes = [rank + ["0"], rank + ["1"], ["client", *self.hosts, "--model", "m.gguf"],
                 ["solo", "--model", "m.gguf"], ["probe"]]
        for name, slow, fast, first, other, client in (
                ("10-core M1 Pro", 2, 8, "6-9", "2-9", "2-5"),
                ("8-core M1 Pro", 2, 6, "2-7", "2-7", "2-7"),
                ("M1", 4, 4, "4-7", "4-7", "4-7"),
                ("12-core M4 Pro", 4, 8, "8-11", "4-11", "4-7"),
                ("14-core M4 Pro", 4, 10, "9-13", "4-13", "4-8"),
                ("uniform x86", 0, 8, None, None, None)):
            with self.subTest(name=name), patch.object(mesh, "CPU_ROOT", mesh.CPU_ROOT / name), \
                    self.fake_cpus(slow, fast):
                for mode, cpus in zip(modes, (first, other, client, other, other)):
                    _, cmd = mesh.plan(mesh.parse(mode))
                    if cpus:
                        self.assertEqual(cmd[:3], ["taskset", "-c", cpus])
                    else:
                        self.assertNotIn("taskset", cmd)

    def test_cpu_limits_and_fallbacks(self):
        with self.fake_cpus(2, 8, "cpufreq/cpuinfo_max_freq") as affinity:
            self.assertEqual(mesh.parse(["probe"]).cpus, "2-9")
            (mesh.CPU_ROOT / "cpu6/online").write_text("0")
            affinity.return_value = {2, 3, 5, 6, 7}
            self.assertEqual(mesh.parse(["probe"]).cpus, "2,3,5,7")
            affinity.return_value = {0, 1, 2, 3}
            self.assertIsNone(mesh.parse(["probe"]).cpus)
            affinity.return_value = set(range(10))
            with patch.object(shutil, "which", return_value=None):
                self.assertIsNone(mesh.parse(["probe"]).cpus)
            (mesh.CPU_ROOT / "cpu3/cpufreq/cpuinfo_max_freq").unlink()
            self.assertIsNone(mesh.parse(["probe"]).cpus)

    def test_cpu_dry_run(self):
        for extra, expected in (([], "2-9"), (["--no-pin"], None), (["--cpus", "0,3"], "0,3"),
                                (["--cpus", "1-2", "--no-pin"], "1-2")):
            out, err = io.StringIO(), io.StringIO()
            with self.fake_cpus(2, 8), patch.object(sys, "argv", ["mesh.py", "probe", "--dry-run", *extra]), \
                    contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                mesh.main()
            self.assertIn(f"CPUs: {expected or 'inherited affinity'}", err.getvalue())
            if expected:
                self.assertIn(f"taskset -c {expected} {mesh.BIN}/check-rms AGX0", out.getvalue())
            else:
                self.assertNotIn("taskset", out.getvalue())

    def test_pair(self):
        for rank in (0, 1):
            env, cmd = mesh.plan(mesh.parse(["rank", *self.hosts, "--index", str(rank),
                                             "--link", "/dev/tb_xdma0"]))
            self.assertEqual(cmd[cmd.index("-H") + 1], self.hosts[rank + 1])
            self.assertEqual(env["GGML_AGX_COMM_DIRECT"], "1")
            self.assertEqual(env["GGML_AGX_XDMA_DEV"], "/dev/tb_xdma0")
            self.assertEqual("-c" in cmd, bool(rank))
        env, cmd = mesh.plan(mesh.parse(["client", *self.hosts, "--model", "two parts.gguf"]))
        self.assertNotIn("GGML_BACKEND_PATH", env)
        self.assertEqual(env["GGML_RPC_PIPELINE_GETS"], "1")
        self.assertIn("10.0.0.1:50055,10.0.0.2:50055", cmd)
        self.assertIn("tensor", cmd)
        self.assertIn("--jinja", cmd)
        self.assertEqual(cmd[cmd.index("-c") + 1], "32768")
        self.assertIn("127.0.0.1", cmd)
        self.assertTrue(cmd[cmd.index("-m") + 1].endswith("/two parts.gguf"))

    def test_any_number_of_hosts(self):
        for count in (3, 4, 5):
            ips = [f"10.0.0.{i + 1}" for i in range(count)]
            for index in range(count):
                env, cmd = mesh.plan(mesh.parse(["rank", "--hosts", *ips, "--index", str(index),
                                                 "--link", "/dev/tb_xdma0", "/dev/tb_xdma1"]))
                self.assertEqual(cmd[cmd.index("-H") + 1], ips[index])
                self.assertEqual(env["GGML_AGX_XDMA_DEV"], "/dev/tb_xdma0,/dev/tb_xdma1")
                self.assertEqual("-c" in cmd, index > 0)
            _, cmd = mesh.plan(mesh.parse(["client", "--hosts", *ips, "--model", "m.gguf"]))
            self.assertEqual(cmd[cmd.index("--rpc") + 1], ",".join(f"{ip}:50055" for ip in ips))
            self.assertNotIn("-ts", cmd)
        _, cmd = mesh.plan(mesh.parse(["client", "--hosts", *ips[:3], "--model", "m.gguf",
                                       "--split", "3", "3", "5"]))
        self.assertEqual(cmd[cmd.index("-ts") + 1], "3,3,5")

    def test_gpu_direct(self):
        for target, choice, direct in (("g13s", "auto", True), ("g16s", "auto", False),
                                       ("g16s", "on", True), ("g13s", "off", False)):
            self.compat.write_bytes(b"apple,t6000\0" if target == "g13s" else b"apple,t6040\0")
            env, _ = mesh.plan(mesh.parse(["rank", *self.hosts, "--index", "0", "--link", "/dev/tb_xdma0",
                                           "--target", target, "--gpu-direct", choice]))
            self.assertEqual("GGML_AGX_COMM_DIRECT" in env, direct)

    def test_rejects_wrong_counts(self):
        ips = [f"10.0.0.{i + 1}" for i in range(5)]
        dev = [f"/dev/tb_xdma{i}" for i in range(4)]
        def rank(hosts, index, links):
            return ["rank", "--hosts", *ips[:hosts], "--index", str(index), "--link", *links]
        for good in (rank(2, 1, dev[:1]), rank(2, 0, dev[:2]), rank(4, 3, dev[:3])):
            mesh.parse(good)
        for bad in (rank(1, 0, dev[:1]), rank(2, 2, dev[:1]), rank(3, -1, dev[:2]), rank(2, 0, dev[:3]),
                    rank(3, 0, dev[:1]), rank(3, 0, dev[:3]), rank(4, 0, dev[:4]), rank(5, 0, dev[:3]),
                    rank(3, 0, [dev[0], dev[0]]), rank(3, 0, ["/dev/a,b", dev[0]]),
                    ["client", "--model", "m.gguf", "--hosts", *ips[:3], "--split", "1", "1"],
                    ["client", "--model", "m.gguf", "--hosts", *ips[:3], "--split", "1", "0", "1"],
                    ["client", "--model", "m.gguf", "--hosts", ips[0], ips[1], ips[0]]):
            with self.subTest(bad), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                mesh.parse(bad)

    def test_solo(self):
        env, cmd = mesh.plan(mesh.parse(["solo", "--model", "model.gguf"]))
        self.assertIn("GGML_BACKEND_PATH", env)
        self.assertNotIn("--rpc", cmd)
        for option, value in (("--load-mode", "mmap"), ("--lazy-mode", "on"),
                              ("--ctx-checkpoints", "8"), ("--cache-ram", "0")):
            self.assertEqual(cmd[cmd.index(option) + 1], value)

    def test_fast_dense_rank_and_solo(self):
        expected_compute = {
            "GGML_AGX_PLAN_CACHE": "1",
            "GGML_AGX_BARRIER": "0x174",
            "GGML_AGX_JOIN_CDM": "1",
            "GGML_AGX_ELIDE_BARRIERS": "1",
            "GGML_AGX_CACHE": "1",
            "GGML_AGX_EARLY_CUT": "1",
            "GGML_AGX_PREFILL_SHARED": "1",
            "GGML_AGX_FAST_DENSE": "1",
            "GGML_AGX_Q4K_V3": "r8",
            "GGML_AGX_DENSE_FUSE": "1",
            "GGML_AGX_FAST_Q56K": "1",
            "GGML_AGX_SOLO3": "1",
            "GGML_AGX_FAST_PREFILL": "1,gu",
            "GGML_AGX_ATTN_BATCH": "1",
            "GGML_AGX_DEQUANT_GEMM": "1",
        }
        rank_base = ["rank", *self.hosts, "--index", "0", "--link", "/dev/tb_xdma0"]
        # Both implicit profile and explicit --profile generic produce the deferred M1 Pro --fast-dense rank stack (no chaining).
        for extra in (["--fast-dense"], ["--profile", "generic", "--fast-dense"]):
            env, _ = mesh.plan(mesh.parse([*rank_base, *extra]))
            gpu = {k: v for k, v in env.items() if k.startswith("GGML_AGX_")}
            self.assertEqual(gpu, {
                **expected_compute,
                "GGML_AGX_XDMA_DEV": "/dev/tb_xdma0",
                "GGML_AGX_COMM_STATS": "1",
                "GGML_AGX_COMM_DIRECT": "1",
                "GGML_AGX_COMM_DEFER": "1",
            })
            for forbidden in ("GGML_AGX_COMM_FAST_CHAIN", "GGML_AGX_COMM_ONE_SUBMIT",
                              "GGML_AGX_COMM_RING", "GGML_AGX_QUEUE_DEPTH"):
                self.assertNotIn(forbidden, env)
        # Host-staged rank (--gpu-direct off) omits all direct-mode link switches cleanly.
        env_host, _ = mesh.plan(mesh.parse([*rank_base, "--fast-dense", "--gpu-direct", "off"]))
        gpu_host = {k: v for k, v in env_host.items() if k.startswith("GGML_AGX_")}
        self.assertEqual(gpu_host, {
            **expected_compute,
            "GGML_AGX_XDMA_DEV": "/dev/tb_xdma0",
            "GGML_AGX_COMM_STATS": "1",
        })
        for k in ("GGML_AGX_COMM_DIRECT", "GGML_AGX_COMM_DEFER", "GGML_AGX_COMM_FAST_CHAIN", "GGML_AGX_COMM_RING"):
            self.assertNotIn(k, env_host)
        # --no-fusions preserves GGML_AGX_DISABLE_FUSIONS=1.
        env_nf, _ = mesh.plan(mesh.parse([*rank_base, "--fast-dense", "--no-fusions"]))
        self.assertEqual(env_nf["GGML_AGX_DISABLE_FUSIONS"], "1")
        self.assertEqual(env_nf["GGML_AGX_FAST_DENSE"], "1")
        # Explicit --tune overrides and unsets individual switches cleanly.
        env_ov, _ = mesh.plan(mesh.parse([
            *rank_base, "--fast-dense",
            "--tune", "Q4K_V3=1", "--tune", "FAST_PREFILL=1",
            "--tune", "DEQUANT_GEMM=", "--tune", "COMM_FUSE_MARK=1",
            "--tune", "BARRIER=", "--tune", "COMM_DEFER=",
        ]))
        self.assertEqual(env_ov["GGML_AGX_Q4K_V3"], "1")
        self.assertEqual(env_ov["GGML_AGX_FAST_PREFILL"], "1")
        self.assertEqual(env_ov["GGML_AGX_COMM_FUSE_MARK"], "1")
        for unset_key in ("GGML_AGX_DEQUANT_GEMM", "GGML_AGX_BARRIER", "GGML_AGX_COMM_DEFER"):
            self.assertNotIn(unset_key, env_ov)
        # Solo emits the exact Solo subset (compute switches + QUEUE_DEPTH=4, NO COMM_* switches).
        env_solo, cmd_solo = mesh.plan(mesh.parse(["solo", "--model", "model.gguf", "--fast-dense"]))
        gpu_solo = {k: v for k, v in env_solo.items() if k.startswith("GGML_AGX_")}
        self.assertEqual(gpu_solo, {**expected_compute, "GGML_AGX_QUEUE_DEPTH": "4"})
        self.assertFalse(any(k.startswith("GGML_AGX_COMM_") for k in env_solo))
        self.assertNotIn("--rpc", cmd_solo)
        # Solo --no-fusions and --tune override.
        env_solo_ov, _ = mesh.plan(mesh.parse([
            "solo", "--model", "model.gguf", "--fast-dense", "--no-fusions",
            "--tune", "QUEUE_DEPTH=2", "--tune", "SOLO3=", "--tune", "PLAN_CACHE=verify",
        ]))
        self.assertEqual(env_solo_ov["GGML_AGX_DISABLE_FUSIONS"], "1")
        self.assertEqual(env_solo_ov["GGML_AGX_QUEUE_DEPTH"], "2")
        self.assertEqual(env_solo_ov["GGML_AGX_PLAN_CACHE"], "verify")
        self.assertNotIn("GGML_AGX_SOLO3", env_solo_ov)
        # Default (no --fast-dense) emits no --fast-dense switches on rank or solo.
        env_def_rank, _ = mesh.plan(mesh.parse([*rank_base, "--profile", "generic"]))
        self.assertEqual({k: v for k, v in env_def_rank.items() if k.startswith("GGML_AGX_")}, {
            "GGML_AGX_XDMA_DEV": "/dev/tb_xdma0",
            "GGML_AGX_COMM_STATS": "1",
            "GGML_AGX_COMM_DIRECT": "1",
            "GGML_AGX_COMM_DEFER": "1",
        })
        env_def_solo, _ = mesh.plan(mesh.parse(["solo", "--model", "model.gguf"]))
        self.assertFalse(any(k.startswith("GGML_AGX_") for k in env_def_solo))

    def test_probe(self):
        env, cmd = mesh.plan(mesh.parse(["probe"]))
        self.assertEqual(cmd, [str(mesh.BIN / "check-rms"), "AGX0"])
        self.assertEqual(env["GGML_BACKEND_PATH"], str(mesh.PLUGIN))
        self.assertNotIn("GGML_AGX_XDMA_DEV", env)

    def test_rank_trace_is_opt_in(self):
        args = ["rank", *self.hosts, "--index", "0", "--link", "/dev/tb_xdma0"]
        env, _ = mesh.plan(mesh.parse(args))
        self.assertNotIn("GGML_AGX_TIMELINE", env)
        with tempfile.TemporaryDirectory() as d:
            target = Path(d) / "new run"
            env, _ = mesh.plan(mesh.parse(args + ["--trace-dir", str(target)]))
            self.assertEqual(env["GGML_AGX_COMM_STATS"], "2")
            self.assertEqual(env["GGML_AGX_TIMELINE"], str(target.resolve() / "timeline.txt"))
            self.assertFalse(target.exists())

    def test_bootstrap_port(self):
        for mode in (["rank", "--index", "0", "--link", "/dev/tb_xdma0"],
                     ["client", "--model", "test.gguf"]):
            args = [*mode, *self.hosts, "--rpc-port"]
            self.assertEqual(mesh.parse([*args, "64535"]).rpc_port, 64535)
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                mesh.parse([*args, "64536"])

    def test_trace_capture_with_stub_worker(self):
        # Exercise exec and stderr redirection without replacing the test process.
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            trace = home / "new trace"
            launcher = """
import os, sys, mesh
from pathlib import Path
mesh.preflight = lambda args: Path("/dev/dri/renderD130")
mesh.detect_chip = lambda: mesh.CHIPS["t6000"]
mesh.PLUGIN = Path("/nonexistent/libggml-agx.so")
original_plan = mesh.plan
def stub(args):
    settings, _ = original_plan(args)
    code = "import os,sys; print(os.environ['AGX_RENDER_NODE'], os.environ['GGML_AGX_COMM_STATS'], os.environ['GGML_AGX_TIMELINE'], file=sys.stderr)"
    return settings, [sys.executable, '-c', code]
mesh.plan = stub
mesh.main()
"""
            command = [sys.executable, "-B", "-c", launcher, "rank", *self.hosts,
                       "--index", "1", "--link", "/dev/tb_xdma0", "--trace-dir", str(trace)]
            env = dict(os.environ, HOME=str(home), GGML_AGX_COMM_STATS="0")
            def run(*extra):
                return subprocess.run(command + list(extra), env=env, cwd=Path(mesh.__file__).parent,
                                      timeout=10, capture_output=True, text=True)
            self.assertEqual(run("--dry-run").returncode, 0)
            self.assertFalse(trace.exists())
            result = run()
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(trace.stat().st_mode & 0o077, 0)
            log = trace / "worker.log"
            expected = f"/dev/dri/renderD130 2 {trace.resolve() / 'timeline.txt'}"
            self.assertEqual(log.read_text().strip(), expected)
            self.assertNotEqual(run().returncode, 0)
            self.assertEqual(log.read_text().strip(), expected)

    def test_runtime_selects_render_node(self):
        def probe(path, size):
            self.assertGreaterEqual(size, 64)
            path.value = b"/dev/dri/renderD130"
            return 0

        with patch.object(mesh.ctypes, "CDLL") as library:
            library.return_value.ba_probe.side_effect = probe
            self.assertEqual(mesh.render_node(mesh.PLUGIN), Path("/dev/dri/renderD130"))
            library.return_value.ba_probe.side_effect = None
            library.return_value.ba_probe.return_value = -1
            with self.assertRaisesRegex(SystemExit, "AGX_RENDER_NODE"):
                mesh.render_node(mesh.PLUGIN)

    def test_gpu_lock(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "reservation"
            fd = mesh.reserve_gpu(path)
            try:
                self.assertTrue(os.get_inheritable(fd))
                with self.assertRaisesRegex(SystemExit, "reserved"):
                    mesh.reserve_gpu(path)
            finally:
                os.close(fd)
            os.close(mesh.reserve_gpu(path))

    def test_validation(self):
        for ip in ("0.0.0.0", "127.0.0.1", "224.0.0.1"):
            with self.assertRaises(argparse.ArgumentTypeError):
                mesh.private_ip(ip)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            mesh.parse(["client", "--model", "m.gguf", "--hosts", "10.0.0.1", "10.0.0.1"])

    def test_link_must_be_thunderbolt(self):
        owner = {"10.0.0.1": "thunderbolt0", "10.0.0.2": "wlan0"}
        def ip(*args):
            if args[0] == "addr":
                return [{"ifname": dev, "addr_info": [{"local": host}]} for host, dev in owner.items()]
            return [{"dev": "lo" if args[2] == local else owner[args[2]]}]
        def check(role, *extra):
            mesh.check_link(mesh.parse([role, *self.hosts, *extra]))
        with tempfile.TemporaryDirectory() as d, patch.object(mesh, "ip_json", ip):
            for dev, driver in (("thunderbolt0", "thunderbolt-net"), ("wlan0", "brcmfmac")):
                (Path(d) / "drivers" / driver).mkdir(parents=True)
                (Path(d) / dev / "device").mkdir(parents=True)
                (Path(d) / dev / "device" / "driver").symlink_to(Path(d) / "drivers" / driver)
            real = mesh.is_thunderbolt
            with patch.object(mesh, "is_thunderbolt", lambda dev: real(dev, Path(d))):
                rank = lambda i: check("rank", "--index", i, "--link", "/dev/tb_xdma0")
                rank("0")
                with self.assertRaisesRegex(SystemExit, "wlan0 is not a Thunderbolt link"):
                    rank("1")
                local = "10.0.0.1"
                with self.assertRaisesRegex(SystemExit, "wlan0 is not a Thunderbolt link"):
                    check("client", "--model", "m.gguf")
                owner["10.0.0.2"] = "thunderbolt0"
                check("client", "--model", "m.gguf")
                # One wireless hop anywhere in a longer list is still refused.
                owner["10.0.0.3"] = "wlan0"
                with self.assertRaisesRegex(SystemExit, "wlan0 is not a Thunderbolt link"):
                    mesh.check_link(mesh.parse(["client", *self.hosts, "10.0.0.3", "--model", "m.gguf"]))
                del owner["10.0.0.1"]
                with self.assertRaisesRegex(SystemExit, "not an address on this Mac"):
                    rank("0")

    def test_loopback_route_still_needs_a_thunderbolt_address(self):
        args = mesh.parse(["client", *self.hosts, "--model", "m.gguf"])
        def ip(*cmd):
            if cmd[0] == "addr":
                return [{"ifname": "wlan0", "addr_info": [{"local": args.hosts[0]}]}]
            return [{"dev": "lo" if cmd[2] == args.hosts[0] else "thunderbolt1"}]
        with patch.object(mesh, "ip_json", ip), patch.object(mesh, "is_thunderbolt", lambda dev: dev == "thunderbolt1"):
            with self.assertRaisesRegex(SystemExit, "wlan0 is not a Thunderbolt link"):
                mesh.check_link(args)

    def test_worker_bootstrap_cannot_use_wifi(self):
        args = mesh.parse(["rank", *self.hosts, "--index", "1", "--link", "/dev/tb_xdma0"])
        own = [{"ifname": "thunderbolt2", "addr_info": [{"local": args.hosts[1]}]}]
        for route in ([], [{"dev": "wlan0"}]):
            with patch.object(mesh, "ip_json", side_effect=[own, route]), \
                 patch.object(mesh, "is_thunderbolt", lambda dev: dev == "thunderbolt2"), \
                 self.assertRaisesRegex(SystemExit, "ip -br"):
                mesh.check_link(args)

    def test_worker_ports_after_reboot(self):
        options = ["client", *self.hosts, "--model", "m.gguf", "--rpc-port", "50200"]
        args = mesh.parse(options)
        routes = {host: "thunderbolt2" for host in args.hosts}
        with patch("socket.create_connection") as connect:
            mesh.check_workers(args, routes)
            self.assertEqual([call.args[0] for call in connect.call_args_list],
                             [(host, 50200) for host in args.hosts])
            self.assertTrue(all(0 < call.kwargs["timeout"] <= 5 for call in connect.call_args_list))
            connect.side_effect = TimeoutError("timed out")
            with self.assertRaises(SystemExit) as error:
                mesh.check_workers(args, routes)
            for word in (args.hosts[0], "50200", "51200", "thunderbolt2", "firewall", "ip -br"):
                self.assertIn(word, str(error.exception))

    def test_slow_startup_gets_advice_but_is_never_stopped(self):
        # The real launcher path: fork the watcher, then exec a stand-in server.
        harness = """
import mesh, os, sys
args = mesh.parse(["client", "--model", "m.gguf", "--rpc-port", "50200", "--port", os.environ["PORT"], *sys.argv[1:]])
mesh.watch_startup(args, delay=0.5, poll=0.05)
os.execv(sys.executable, [sys.executable, "-c", os.environ["SERVER"]])
"""
        def run(code, port):
            return subprocess.run([sys.executable, "-B", "-c", harness, *self.hosts], timeout=20,
                                  env=dict(os.environ, SERVER=code, PORT=str(port)), capture_output=True, text=True)
        class Health(http.server.BaseHTTPRequestHandler):
            status = 503
            def do_GET(self):
                self.send_response(self.status)
                self.end_headers()
            def log_message(self, *args):
                pass
        finish = "import time; time.sleep(1.5); print('served'); raise SystemExit(17)"
        with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Health) as server:
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                # Still loading: advice once, and the server runs on to its own exit status.
                result = run(finish, server.server_port)
                self.assertEqual((result.returncode, result.stdout), (17, "served\n"))
                self.assertEqual(result.stderr.count("Still loading"), 1)
                for word in ("50200", "51200", "firewall", "ip -br", "Thunderbolt"):
                    self.assertIn(word, result.stderr)
                Health.status = 200
                result = run(finish, server.server_port)
                self.assertEqual((result.returncode, result.stdout, result.stderr), (17, "served\n", ""))
            finally:
                server.shutdown()
        # A server that fails at once takes its watcher with it: run() returns only when stderr closes.
        result = run("raise SystemExit(3)", server.server_port)
        self.assertEqual((result.returncode, result.stderr), (3, ""))

    def test_chip_table_parses_every_entry(self):
        table = Path(mesh.__file__).parent / "agx-runtime" / "chips.def"
        lines = table.read_text().splitlines()
        self.assertEqual(len(mesh.TARGETS), sum(line.startswith("TARGET(") for line in lines))
        self.assertEqual(len(mesh.CHIPS), sum(line.startswith("CHIP(") for line in lines))
        self.assertEqual(set(check_pack.FORMATS), set(mesh.TARGETS))
        self.assertLessEqual({c.target for c in mesh.CHIPS.values()}, set(mesh.TARGETS))

    def test_target_selection_and_m4_autodetect(self):
        with tempfile.TemporaryDirectory() as d:
            for compat, expected in (
                (b"apple,j614s\x00apple,t6040\x00apple,arm-platform\x00", "g16s"),
                (b"apple,j616c\x00apple,t6041\x00apple,arm-platform\x00", "g16s"),
                (b"apple,j604\x00apple,t8132\x00apple,arm-platform\x00", "g16s"),
                (b"apple,j516s\x00apple,t6030\x00apple,arm-platform\x00", "g15s"),
                (b"apple,j414s\x00apple,t6020\x00apple,arm-platform\x00", "g14x"),
                (b"apple,j416c\x00apple,t6021\x00apple,arm-platform\x00", "g14x"),
                (b"apple,j413\x00apple,t8112\x00apple,arm-platform\x00", "g13s"),
                (b"apple,j314s\x00apple,t6000\x00apple,arm-platform\x00", "g13s"),
                (b"apple,j314c\x00apple,t6001\x00apple,arm-platform\x00", "g13s"),
            ):
                p = Path(d) / "compatible"
                p.write_bytes(compat)
                self.assertEqual(mesh.detect_chip(p).target, expected)
            self.assertIsNone(mesh.detect_chip(Path(d) / "missing"))

        # On a build host, preview the plugin without G13S-only flags.
        self.compat.unlink()
        for tgt in ("g14x", "g15s", "g16s"):
            env, cmd = mesh.plan(mesh.parse(["probe", "--target", tgt, "--dry-run"]))
            self.assertEqual(env["GGML_BACKEND_PATH"], str(mesh.BUILD / tgt / "libggml-agx.so"))
            self.assertNotIn("GGML_AGX_BARRIER", env)
            self.assertNotIn("GGML_AGX_ELIDE_BARRIERS", env)
            self.assertNotIn("GGML_AGX_JOIN_CDM", env)
            self.assertEqual(cmd, [str(mesh.BIN / "check-rms"), "AGX0"])

            env_rank, _ = mesh.plan(mesh.parse(["rank", *self.hosts, "--index", "0",
                                                "--link", "/dev/tb_xdma0", "--target", tgt, "--dry-run"]))
            self.assertEqual(env_rank["GGML_BACKEND_PATH"], str(mesh.BUILD / tgt / "libggml-agx.so"))
            self.assertEqual(env_rank["GGML_AGX_XDMA_DEV"], "/dev/tb_xdma0")
            self.assertNotIn("GGML_AGX_COMM_DIRECT", env_rank)
            self.assertNotIn("GGML_AGX_COMM_DEFER", env_rank)

        self.compat.write_bytes(b"apple,t6040\0")
        preview = ["solo", "--model", "model.gguf", "--profile", "qwen4", "--dry-run"]
        env_auto, _ = mesh.plan(mesh.parse(preview))
        self.assertEqual(env_auto["GGML_BACKEND_PATH"], str(mesh.BUILD / "g16s" / "libggml-agx.so"))
        self.assertNotIn("GGML_AGX_BARRIER", env_auto)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            mesh.parse([*preview, "--target", "g13s"])

    def test_launch_prints_plugin_hash(self):
        import hashlib
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            fake_plugin = home / "libggml-agx.so"
            fake_plugin.write_bytes(b"fake-agx-plugin-bytes")
            want_sha = hashlib.sha256(b"fake-agx-plugin-bytes").hexdigest()
            launcher = f"""
import sys, mesh
from pathlib import Path
mesh.preflight = lambda args: None
mesh.detect_chip = lambda: mesh.CHIPS["t6000"]
mesh.PLUGIN = Path({str(fake_plugin)!r})
orig = mesh.plan
def stub(args):
    settings, _ = orig(args)
    return settings, [sys.executable, '-c', 'pass']
mesh.plan = stub
mesh.main()
"""
            env = dict(os.environ, HOME=str(home))
            res = subprocess.run([sys.executable, "-B", "-c", launcher, "probe", "--target", "g13s"],
                                 env=env, cwd=Path(mesh.__file__).parent, timeout=10,
                                 capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn(f"sha256={want_sha}", res.stderr)

            trace = home / "trace"
            res_rank = subprocess.run(
                [sys.executable, "-B", "-c", launcher, "rank", *self.hosts, "--index", "0",
                 "--link", "/dev/tb_xdma0", "--target", "g13s", "--trace-dir", str(trace)],
                env=env, cwd=Path(mesh.__file__).parent, timeout=10, capture_output=True, text=True,
            )
            self.assertEqual(res_rank.returncode, 0, res_rank.stderr)
            self.assertIn(f"sha256={want_sha}", (trace / "worker.log").read_text())

    def test_buildinfo_without_git(self):
        import hashlib
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            mesh_dir = root / "agx-mesh"
            mesh_dir.mkdir()
            shutil.copy2(Path(mesh.__file__).parent / "build.sh", mesh_dir / "build.sh")
            shutil.copy2(Path(mesh.__file__).parent / "chip_caps.py", mesh_dir / "chip_caps.py")
            for sibling in ("boltlink", "llama.cpp"):
                (root / sibling).mkdir()
            (mesh_dir / "ggml-agx").mkdir()
            (mesh_dir / "agx-runtime").mkdir()
            for name in ("chips.def", "mesa.sh", "uapi.sha256"):
                shutil.copy2(Path(mesh.__file__).parent / "agx-runtime" / name, mesh_dir / "agx-runtime")
            rev, digest = "1" * 40, "2" * 64
            lock = mesh_dir / "agx-runtime" / "mesa.lock"
            lock.write_text(f"{rev} {digest}\n")
            pack_file = mesh_dir / "ggml-agx" / "build" / "pack-g13s.bin"
            pack_file.parent.mkdir(parents=True)
            pack_file.write_bytes(b"pack-bytes")
            plug_file = mesh_dir / "build" / "g13s" / "libggml-agx.so"
            plug_file.parent.mkdir(parents=True)
            plug_file.write_bytes(b"plugin-bytes")
            # Stub only the expensive Mesa compile. Exercise the real pack stamp.
            generator = mesh_dir / "ggml-agx" / "generate.sh"
            generator.write_text("#!/bin/sh\nexit 0\n")
            generator.chmod(0o755)
            subprocess.run(["bash", "build.sh", "pack"], cwd=mesh_dir, check=True, timeout=10)
            res = subprocess.run(["bash", str(mesh_dir / "build.sh"), "buildinfo", "g13s"],
                                 cwd=mesh_dir, capture_output=True, text=True, timeout=10)
            self.assertEqual(res.returncode, 0, res.stderr)
            info = dict(line.split("=", 1) for line in (plug_file.parent / "BUILDINFO").read_text().splitlines())
            self.assertEqual(info["target"], "g13s")
            self.assertEqual(info["agx_mesh"], "unknown")
            self.assertEqual(info["mesa_rev"], rev)
            self.assertEqual(info["mesa_archive_sha256"], digest)
            self.assertEqual(info["uapi_manifest_sha256"], hashlib.sha256(
                (mesh_dir / "agx-runtime" / "uapi.sha256").read_bytes()).hexdigest())
            self.assertEqual(info["pack_sha256"], hashlib.sha256(b"pack-bytes").hexdigest())
            self.assertEqual(info["plugin_sha256"], hashlib.sha256(b"plugin-bytes").hexdigest())
            for key in ("built_utc", "glslc", "llvm", "gcc", "cxx"):
                self.assertIn(key, info)
            for file in (lock, lock.with_name("uapi.sha256"), pack_file):
                data = file.read_bytes()
                first = b"1" if data[:1] != b"1" else b"2"
                file.write_bytes(first + data[1:])
                res = subprocess.run(["bash", "build.sh", "plugin"], cwd=mesh_dir,
                                     capture_output=True, text=True, timeout=10)
                self.assertNotEqual(res.returncode, 0)
                self.assertIn("stale kernel pack", res.stderr)
                file.write_bytes(data)
            for bad in ("", f"HEAD {digest}", f"{rev} short", f"{rev} {digest}\n{rev} {digest}"):
                lock.write_text(bad + "\n")
                res = subprocess.run(["bash", "build.sh", "buildinfo"], cwd=mesh_dir,
                                     capture_output=True, text=True, timeout=10)
                self.assertNotEqual(res.returncode, 0)
                self.assertIn("mesa.lock", res.stderr)


class Packs(unittest.TestCase):
    def test_valid_and_mismatched(self):
        for target, tag, length in (("g13s", 0x1300AB01, 156), ("g14x", 0x1400AB01, 156),
                                    ("g15s", 0x1500AB01, 1248), ("g16s", 0x1600AB01, 1232)):
            def record(name):
                return struct.pack("<32sII", name.encode(), tag, 4) + bytes(length - 8) + b"test"
            expected = check_pack.expected_kernels(target)
            data = b"".join(record(name) for name in expected)
            self.assertEqual(check_pack.validate(target, data), len(expected))
            comm_only = b"".join(record("comm_" + name) for name in ("copy", "mark", "wait", "add"))
            for bad in (data[:-1], data + data, b"", data[:32] + bytes(4) + data[36:], comm_only):
                with self.assertRaises(ValueError):
                    check_pack.validate(target, bad)

    def test_require_fast_dense(self):
        def record(name, tag=0x1300AB01, length=156):
            return struct.pack("<32sII", name.encode(), tag, 4) + bytes(length - 8) + b"test"
        base_names = check_pack.expected_kernels("g13s", base_only=True)
        full_names = check_pack.expected_kernels("g13s")
        self.assertEqual(len(base_names), 322)
        self.assertEqual(len(full_names), 417)
        self.assertEqual(full_names, check_pack.expected_kernels("g13s", require_fast_dense=True))
        base_pack = b"".join(record(n) for n in base_names)
        # Full 417-kernel inventory is enforced by default for g13s; legacy 322-kernel pack requires --base-only.
        with self.assertRaisesRegex(ValueError, "missing 95 expected g13s kernel"):
            check_pack.validate("g13s", base_pack)
        self.assertEqual(check_pack.validate("g13s", base_pack, base_only=True), 322)
        with self.assertRaisesRegex(ValueError, "missing 95 expected g13s kernel"):
            check_pack.validate("g13s", base_pack, require_fast_dense=True)
        full = b"".join(record(n) for n in full_names)
        self.assertEqual(check_pack.validate("g13s", full), 417)
        self.assertEqual(check_pack.validate("g13s", full, require_fast_dense=True), 417)
        for target, tag, length in (("g14x", 0x1400AB01, 156), ("g15s", 0x1500AB01, 1248), ("g16s", 0x1600AB01, 1232)):
            other = b"".join(record(n, tag, length) for n in check_pack.expected_kernels(target))
            with self.assertRaisesRegex(ValueError, "only to g13s"):
                check_pack.validate(target, other, require_fast_dense=True)
            with self.assertRaisesRegex(ValueError, "only to g13s"):
                check_pack.validate(target, other, base_only=True)


class Benchmarks(unittest.TestCase):
    @patch("benchmark.urllib.request.build_opener")
    def test_no_prompt_or_completion_in_summary(self, opener):
        reply = {"choices": [{"message": {"content": "sample output"}}],
                 "timings": {"predicted_n": 1024, "prompt_n": 7, "predicted_per_second": 8.25,
                             "prompt_ms": 100, "prompt_per_second": 70, "predicted_ms": 124121.2}}
        client = opener.return_value
        client.open.return_value.__enter__.return_value.read.return_value = json.dumps(reply).encode()
        row = benchmark.measure(8095, "sample input", None)
        self.assertEqual(row["decode_tok_s"], 8.25)
        self.assertEqual(row["prefill_tok_s"], 70)
        self.assertEqual(row["prompt_ms"], 100)
        self.assertNotIn("sample", json.dumps(row))
        request = client.open.call_args.args[0]
        self.assertEqual(json.loads(request.data)["temperature"], 0)
        self.assertEqual(json.loads(request.data)["max_tokens"], 1024)
        self.assertEqual(request.host, "127.0.0.1:8095")
        for seed in (None, 1001):
            for length in (16, 32, 256, 1023):
                reply["timings"]["predicted_n"] = length
                client.open.return_value.__enter__.return_value.read.return_value = json.dumps(reply).encode()
                with self.assertRaises(SystemExit):
                    benchmark.measure(8095, "sample input", seed)
                self.assertEqual(json.loads(client.open.call_args.args[0].data)["max_tokens"], 1024)

    def test_rejects_invalid_rate(self):
        with patch("benchmark.urllib.request.build_opener") as opener:
            for rate in (0, -1, float("nan"), float("inf")):
                reply = {"choices": [{"message": {"content": "example"}}],
                         "timings": {"predicted_n": 1024, "predicted_per_second": rate}}
                opener.return_value.open.return_value.__enter__.return_value.read.return_value = json.dumps(reply).encode()
                with self.assertRaises(SystemExit):
                    benchmark.measure(8095, "test", None)
