#!/usr/bin/env python3
"""Start one foreground process on a Linux Apple Silicon Mac. No SSH or host changes."""
import argparse
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import platform
import re
import shlex
import subprocess
import sys

import gguf_meta

BUILD = Path(__file__).resolve().parent / "build"
BIN = BUILD / "llama" / "bin"
PLUGIN = BUILD / "g13s" / "libggml-agx.so"
RENDER = Path("/dev/dri/renderD128")
DT_COMPAT = Path("/proc/device-tree/compatible")
# The measured 35B graph has 40 main blocks and one MTP block. Smaller
# models can share the same architecture and prediction-layer count.
MODEL_PROFILES = {
    "qwen4": {
        "general.architecture": "qwen4exp",
        "qwen4exp.nextn_predict_layers": 1,
        "qwen4exp.block_count": 41,
        "qwen4exp.embedding_length": 2048,
        "qwen4exp.expert_count": 256,
        "qwen4exp.expert_used_count": 8,
        "qwen4exp.hyper_connection.count": 4,
    },
}
NETWORKS = [ipaddress.ip_network(s) for s in
            ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "169.254.0.0/16")]


def chip_table(path=Path(__file__).resolve().parent / "agx-runtime" / "chips.def"):
    """Targets in order, and the target for each SoC name Linux reports."""
    text = path.read_text()
    targets = re.findall(r"^TARGET\((\w+),", text, re.M)
    chips = re.findall(r"^CHIP\(0x(\w+), \d+, '\w', \d+, (\w+),", text, re.M)
    return targets, {f"apple,t{chip}": target for chip, target in chips}


TARGETS, SOC_TARGETS = chip_table()


def detect_target(path=DT_COMPAT):
    """Unknown chips get g13s, whose runtime then refuses them with a reason."""
    try:
        names = path.read_bytes().split(b"\x00")
    except OSError:
        return "g13s"
    for name in names:
        target = SOC_TARGETS.get(name.decode("ascii", errors="ignore"))
        if target:
            return target
    return "g13s"


def resolve_target(a):
    choice = getattr(a, "target", "auto")
    return detect_target() if choice == "auto" else choice


def model_profile(model, choice):
    if choice == "generic":
        return choice
    # Allow previews before downloading the model. Preflight still requires a
    # readable file on a real launch.
    if not model.is_file():
        return "generic" if choice == "auto" else choice
    keys = {key for fields in MODEL_PROFILES.values() for key in fields}
    fields = gguf_meta.read_fields(model, keys)
    for name, required in MODEL_PROFILES.items():
        if required.items() <= fields.items() and choice in ("auto", name):
            return name
    if choice != "auto":
        raise ValueError(f"model metadata does not match --profile {choice}. Use --profile generic.")
    return "generic"


def plugin_for(target):
    return PLUGIN if target == "g13s" else BUILD / target / "libggml-agx.so"


def plugin_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def private_ip(value):
    address = ipaddress.IPv4Address(value)
    if not any(address in network for network in NETWORKS):
        raise argparse.ArgumentTypeError("use the private IPv4 address of the Thunderbolt interface")
    return str(address)


def ip_json(*args):
    try:
        out = subprocess.run(["ip", "-j", "-4", *args], capture_output=True, text=True, check=True, timeout=10)
        return json.loads(out.stdout or "[]")
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        raise SystemExit(f"Could not check the network with `ip {' '.join(args)}`: {error}") from None


def is_thunderbolt(interface, sysfs=Path("/sys/class/net")):
    return (sysfs / interface / "device" / "driver").resolve().name == "thunderbolt-net"


def check_link(a):
    """RPC has no password or encryption, so refuse to serve or send it over Wi-Fi or a LAN."""
    if a.role == "rank":
        host = a.hosts[a.index]
        interfaces = [i["ifname"] for i in ip_json("addr", "show")
                      if any(x.get("local") == host for x in i.get("addr_info", []))]
        if not interfaces:
            raise SystemExit(f"{host} is not an address on this Mac. Check --hosts and --index.")
    else:
        # The coordinator's own address routes through loopback.
        interfaces = [i["dev"] for host in a.hosts for i in ip_json("route", "get", host) if i["dev"] != "lo"]
    for interface in interfaces:
        if not is_thunderbolt(interface):
            raise SystemExit(f"{interface} is not a Thunderbolt link. The workers have no password or encryption, "
                             "so --hosts must be the Thunderbolt addresses.")


def parse(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="role", required=True)
    for role in ("rank", "client", "solo", "probe"):
        mode = modes.add_parser(role)
        mode.add_argument("--dry-run", action="store_true", help="print this process's settings and command")
        mode.add_argument("--cpus", help="optional CPU list for taskset, e.g. 2-5")
        if role in ("solo", "client"):
            mode.add_argument("--profile", choices=("auto", "generic", *MODEL_PROFILES), default="auto",
                              help="model settings (default: detect from the first GGUF shard)")
        else:
            mode.add_argument("--profile", choices=("generic", *MODEL_PROFILES), default="qwen4",
                              help="GPU settings (default: qwen4, workers do not read the model)")
        if role in ("rank", "solo", "probe"):
            mode.add_argument("--tune", action="append", default=[], metavar="NAME=VALUE",
                              help="override a profile's GGML_AGX_NAME setting (repeatable, empty value unsets)")
            mode.add_argument("--no-fusions", action="store_true",
                              help="compare with separate GPU operations, keeping other tuning unchanged")
            mode.add_argument("--target", choices=("auto", *TARGETS), default="auto",
                              help="backend plugin target (default: detected from this Mac's chip)")
        if role in ("rank", "client"):
            mode.add_argument("--hosts", nargs="+", metavar="HOST", type=private_ip, required=True,
                              help="every worker's Thunderbolt address, in the same order on every Mac")
            mode.add_argument("--rpc-port", type=int, default=50055)
        if role == "rank":
            mode.add_argument("--index", type=int, required=True, help="this Mac's position in --hosts, from 0")
            mode.add_argument("--link", nargs="+", type=Path, required=True,
                              help="local BoltLink character device for each cable used, in any order")
            mode.add_argument("--gpu-direct", choices=("auto", "on", "off"), default="auto",
                              help="let the GPU use the link's buffers directly (default: only on g13s, where it is tested)")
            mode.add_argument("--trace-dir", type=Path, help="create a new private directory for one diagnostic run")
        elif role != "probe":
            mode.add_argument("--model", type=Path, required=True, help="GGUF model or first shard")
            mode.add_argument("--port", type=int, default=8095)
            mode.add_argument("--ctx-size", type=int, default=32768, help="context length in tokens")
        if role == "client":
            mode.add_argument("--split", nargs="+", type=int, metavar="SHARE",
                              help="relative share of the model for each host (default: equal)")
    args = parser.parse_args(argv)
    if args.role in ("rank", "client"):
        count = len(args.hosts)
        if count < 2:
            parser.error("--hosts needs an address for every Mac; use solo to run on one")
        if len(set(args.hosts)) != count:
            parser.error("the ranks need different addresses")
    if args.role == "rank":
        if not 0 <= args.index < count:
            parser.error(f"--index must be between 0 and {count - 1} for {count} hosts")
        # The backend's own rule: a pair takes one or two cables, a ring two, a full mesh of four three.
        allowed = {2: (1, 2), 4: (2, 3)}.get(count, (2,))
        if len(args.link) not in allowed:
            parser.error(f"{count} hosts need {' or '.join(map(str, allowed))} --link device(s) on each Mac")
        if len(set(args.link)) != len(args.link) or any("," in str(link) for link in args.link):
            parser.error("--link needs a different device for each cable")
    if getattr(args, "split", None) and (len(args.split) != count or min(args.split) <= 0):
        parser.error("--split needs one positive number per host")
    if getattr(args, "ctx_size", 1) <= 0:
        parser.error("context length must be positive")
    for key in ("port", "rpc_port"):
        if not 1 <= getattr(args, key, 1) <= 65535:
            parser.error("port must be between 1 and 65535")
    # The fork opens the bootstrap listener 1,000 ports above rank zero's RPC port.
    if args.role in ("rank", "client") and args.rpc_port > 65535 - 1000:
        parser.error("RPC port must leave room for the bootstrap listener (maximum 64535)")
    if args.cpus and not all(x.isdigit() or x in ",-" for x in args.cpus):
        parser.error("expected a CPU list")
    if args.role in ("solo", "client"):
        try:
            args.profile = model_profile(args.model, args.profile)
        except (OSError, ValueError) as error:
            parser.error(f"cannot select a profile for {args.model}: {error}")
    if args.role != "client":
        args.target = resolve_target(args)
        args.tuning = gpu_settings(args.profile, args.target)
        # Accept explicit profile overrides only. Transport, plugin paths
        # and inherited GGML_* variables stay under the launcher's control.
        for override in args.tune:
            name, sep, value = override.partition("=")
            key = "GGML_AGX_" + name
            if not sep or key not in args.tuning:
                parser.error(f"--tune needs NAME=VALUE from the {args.profile} profile for {args.target}")
            args.tuning[key] = value
    return args


def gpu_settings(profile, target):
    """Keep measured tuning separate from the transport and server options."""
    settings = {}
    match profile, target:
        case "qwen4", "g13s":
            for flag in ("JOIN_CDM Q8_VERIFY Q8_PAIR EXPERTS_W4 CACHE EARLY_CUT WEIGHTED8 "
                         "PREFILL_HC PREFILL_SHARED VERIFY_FUSE FAST_SEL VERIFY_FUSE2 VERIFY_FUSE3 "
                         "ELIDE_BARRIERS SHARED_GATE RMS8192 F32_VERIFY BF16_VERIFY").split():
                settings["GGML_AGX_" + flag] = "1"
            settings.update(GGML_AGX_BARRIER="0x174", GGML_AGX_MM_TILE="kq:64:32:id,kqw:64:64:mm",
                            GGML_AGX_REGCMAT="hfma4", GGML_AGX_VF3_Q8="uk4f4", GGML_AGX_EXPERT_GU="pf32",
                            GGML_AGX_Q8_GU="uk2f32", GGML_AGX_Q6_DOWN_OCC="phfma",
                            GGML_AGX_Q8V_SEL="2048:32:k4h1:1:4,2048:2048:uvh2:2:4,2048:6144:uvh4:4:4")
    return settings


def plan(a):
    settings = {"LD_LIBRARY_PATH": str(BIN)}
    target = getattr(a, "target", None)
    if target is not None:
        settings["GGML_BACKEND_PATH"] = str(plugin_for(target))
        settings.update((k, v) for k, v in a.tuning.items() if v)
        if a.no_fusions:
            settings["GGML_AGX_DISABLE_FUSIONS"] = "1"
    if a.role == "probe":
        cmd = [str(BIN / "check-rms"), "AGX0"]
    elif a.role == "rank":
        settings.update(GGML_AGX_XDMA_DEV=",".join(map(str, a.link)), GGML_AGX_COMM_STATS="1")
        if a.gpu_direct == "on" or (a.gpu_direct == "auto" and target == "g13s"):
            settings.update(GGML_AGX_COMM_DIRECT="1", GGML_AGX_COMM_DEFER="1")
        if a.trace_dir:
            settings.update(GGML_AGX_COMM_STATS="2",
                            GGML_AGX_TIMELINE=str(a.trace_dir.resolve() / "timeline.txt"))
        cmd = [str(BIN / "ggml-rpc-server"), "-H", a.hosts[a.index], "-p", str(a.rpc_port),
               "-d", "AGX0", "-t", "4" if a.index == 0 else "8"]
        # Rank 0 shares a disk with the coordinator, which already has the weights.
        if a.index > 0:
            cmd.append("-c")
    else:
        cmd = [str(BIN / "llama-server"), "-m", str(a.model.resolve()), "-fa", "on", "-ctk", "f16",
               "-ctv", "f16", "-ngl", "99", "--host", "127.0.0.1", "--port", str(a.port)]
        batch = ["-np", "1", "-b", "2048", "-ub", "1024", "--backend-sampling"]
        if a.profile == "qwen4":
            settings.update(LLAMA_MTP_REUSE="1", LLAMA_WIDTH_SLOTS="4", LLAMA_KV_ALIGN="1")
            cmd += ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3", *batch,
                    "--spec-draft-sampling", "probabilistic", "--spec-draft-p-min", "0"]
        else:
            cmd += batch
        cmd += ["--jinja", "-c", str(a.ctx_size)]
        if a.role == "client":
            # Without REQUIRE_COMM a failed link falls back to TCP reductions, which work but are slow.
            settings.update(GGML_META_PLAN_SLOTS="12", GGML_META_REMOTE_FIRST="1", GGML_RPC_REQUIRE_COMM="1")
            for flag in ("GRAPH_INPUTS", "PACK_COMMANDS", "FAST_KEYS", "COALESCE", "PIPELINE_GETS"):
                settings["GGML_RPC_" + flag] = "1"
            peers = ",".join(f"{host}:{a.rpc_port}" for host in a.hosts)
            cmd += ["-sm", "tensor", "--rpc", peers, "-t", "4",
                    "--load-mode", "none", "--lazy-mode", "auto"]
            if a.split:
                cmd += ["-ts", ",".join(map(str, a.split))]
        else:
            cmd += ["-dev", "AGX0", "-t", "8", "--load-mode", "mmap",
                    "--lazy-mode", "on", "--ctx-checkpoints", "8", "--cache-ram", "0"]
    if a.cpus:
        cmd = ["taskset", "-c", a.cpus, *cmd]
    return settings, cmd


def preflight(a):
    if sys.platform != "linux" or platform.machine() != "aarch64":
        raise SystemExit("Hardware launch requires Apple Silicon running Linux")
    if a.role != "client":
        target = resolve_target(a)
        if not plugin_for(target).is_file():
            raise SystemExit(f"Build the {target} plugin first")
        devices = [RENDER] + (a.link if a.role == "rank" else [])
        for dev in devices:
            if not dev.is_absolute() or not dev.is_char_device() or not os.access(dev, os.R_OK | os.W_OK):
                raise SystemExit(f"Expected an accessible character device at {dev}")
    if a.role in ("client", "solo") and not (a.model.is_file() and os.access(a.model, os.R_OK)):
        raise SystemExit("Pass a readable model or its first GGUF shard")
    if a.role in ("rank", "client"):
        check_link(a)
    program = BIN / {"rank": "ggml-rpc-server", "probe": "check-rms"}.get(a.role, "llama-server")
    if not os.access(program, os.X_OK):
        raise SystemExit(f"Build the executable at {program} first")


def reserve_gpu(path):
    import fcntl
    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        raise SystemExit("GPU reserved by another job. Wait for it to finish.") from None
    # The exec'd worker owns the reservation until it exits.
    os.set_inheritable(fd, True)
    return fd


def main():
    args = parse(sys.argv[1:])
    settings, cmd = plan(args)
    if args.role == "client" and args.profile != "qwen4":
        print(f"[agx-mesh] Use --profile {args.profile} on every rank.", file=sys.stderr)
    if args.dry_run:
        command = shlex.join([f"{k}={v}" for k, v in sorted(settings.items())] + cmd)
        if args.role == "rank" and args.trace_dir:
            command += " 2> " + shlex.quote(str(args.trace_dir.resolve() / "worker.log"))
        print(command)
        return
    preflight(args)
    if args.role != "client":
        reserve_gpu(Path.home() / ".hw.lock")
    if args.role == "rank" and args.trace_dir:
        args.trace_dir.mkdir(mode=0o700, exist_ok=False)
        log = args.trace_dir / "worker.log"
        print(f"Writing worker diagnostics to {log}", flush=True)
        with log.open("xb") as stream:
            os.dup2(stream.fileno(), 2)
    if "GGML_BACKEND_PATH" in settings:
        plugin_path = Path(settings["GGML_BACKEND_PATH"])
        if plugin_path.is_file():
            print(f"[agx-mesh] plugin={plugin_path} sha256={plugin_sha256(plugin_path)}",
                  file=sys.stderr, flush=True)
    # The control process must not pick up a local GPU in addition to its RPC devices.
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("GGML_", "LLAMA_")) and k != "LD_PRELOAD"}
    env.update(settings)
    os.execvpe(cmd[0], cmd, env)


if __name__ == "__main__":
    main()
