#!/usr/bin/env python3
"""Compare deterministic llama-server CPU and loopback RPC completions."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import tempfile
import time
from urllib.request import ProxyHandler, Request, build_opener


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@contextmanager
def running(command, log, env=None):
    with log.open("wb") as output:
        proc = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT, env=env)
        try:
            yield proc
        except Exception:
            print(log.read_text(errors="replace")[-8000:])
            raise
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def await_ready(proc, probe, seconds=30):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline and proc.poll() is None:
        try:
            probe()
            return
        except OSError:
            time.sleep(0.1)
    raise RuntimeError(f"Process not ready, exit status {proc.poll()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("bin_dir", type=Path)
    args = parser.parse_args()
    model, bins = args.model.resolve(strict=True), args.bin_dir.resolve(strict=True)
    server, worker = bins / "llama-server", bins / "ggml-rpc-server"
    opener = build_opener(ProxyHandler({}))
    subprocess.run([server, "--version"], check=True, timeout=5)

    def completion(log, rpc_options=(), env=None):
        port = free_port()
        url = f"http://127.0.0.1:{port}"
        command = [server, "-m", model, "--host", "127.0.0.1", "--port", str(port),
                   "-t", "1", "-tb", "1", "-np", "1", "-c", "128", "--no-warmup", "-lv", "5",
                   *rpc_options]
        with running(command, log, env) as proc:
            def health():
                with opener.open(url + "/health", timeout=0.5):
                    pass
            await_ready(proc, health)
            payload = {"prompt": "Once upon a time", "n_predict": 16, "temperature": 0,
                       "seed": 42, "return_tokens": True, "cache_prompt": False}
            request = Request(url + "/completion", data=json.dumps(payload).encode(),
                              headers={"Content-Type": "application/json"})
            with opener.open(request, timeout=20) as response:
                result = json.load(response)
            if len(result.get("tokens") or []) != 16 or not result.get("content"):
                raise RuntimeError(f"Missing completion data: {result}")
            return result["tokens"], result["content"]

    with tempfile.TemporaryDirectory(prefix="llama-cpu-smoke-") as scratch:
        logs = Path(scratch)
        local = completion(logs / "local.log", ("-ngl", "0"))
        rpc_port = free_port()
        endpoint = f"127.0.0.1:{rpc_port}"
        worker_log, client_log = logs / "worker.log", logs / "rpc.log"
        env = dict(os.environ, GGML_RPC_PIPELINE_GETS="1", GGML_RPC_COALESCE="2")
        with running([worker, "-H", "127.0.0.1", "-p", str(rpc_port),
                      "-t", "1", "-d", "CPU"], worker_log) as proc:
            def listening():
                with socket.create_connection(("127.0.0.1", rpc_port), timeout=0.5):
                    pass
            await_ready(proc, listening)
            remote = completion(client_log, ("--rpc", endpoint, "--device", "RPC0", "-ngl", "99"), env)
            client = client_log.read_text(errors="replace")
            remote_lines = [line for line in client.splitlines()
                            if "RPC0" in line and "buffer size" in line]
            offload = re.search(r"offloaded ([1-9][0-9]*)/[0-9]+ layers", client)
            if not (remote_lines and offload and local == remote):
                raise RuntimeError(f"RPC proof or parity failed: local={local}, remote={remote}\n{client[-8000:]}")
            print(offload.group(0), *remote_lines, sep="\n")
            print(f"CPU and RPC completions match on {len(local[0])} tokens: {local[0]}")


if __name__ == "__main__":
    main()
