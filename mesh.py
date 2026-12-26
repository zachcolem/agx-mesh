#!/usr/bin/env python3
"""Start one foreground process on a Linux Apple Silicon Mac. No SSH or host changes."""
import argparse
import ctypes
import hashlib
import http.client
import ipaddress
import json
import os
from pathlib import Path
import platform
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time

import chip_caps
from chip_caps import CHIPS, TARGETS
import gguf_meta

BUILD = Path(__file__).resolve().parent / "build"
BIN = BUILD / "llama" / "bin"
PLUGIN = BUILD / "g13s" / "libggml-agx.so"
DRI = Path("/dev/dri")
CPU_ROOT = Path("/sys/devices/system/cpu")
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


def detect_chip(path=None):
    try:
        names = (path or DT_COMPAT).read_bytes().decode("ascii").split("\0")
    except FileNotFoundError:
        return None
    # Never let a second, compatible family ID hide an unsupported chip.
    socs = {name.removeprefix("apple,") for name in names if name.startswith("apple,t")}
    if len(socs) != 1 or not socs.issubset(CHIPS):
        raise ValueError(f"unsupported or ambiguous Apple chip ({', '.join(sorted(socs)) or 'missing SoC ID'})")
    return CHIPS[socs.pop()]


def resolve_chip(args):
    chip = detect_chip()
    args.preview = chip is None
    if args.preview:
        if not args.dry_run or args.target == "auto" or (platform.machine() == "aarch64" and any(DRI.glob("renderD*"))):
            raise ValueError("cannot detect this Mac's chip. On a build host use --dry-run with an explicit --target.")
        return chip_caps.preview_chip(args.target)
    if args.target not in ("auto", chip.target):
        raise ValueError(f"--target {args.target} conflicts with detected {chip.name} ({chip.soc}), which uses {chip.target}")
    if chip.access == "OPT_IN" and os.environ.get("AGX_ALLOW_UNVALIDATED") != "1":
        raise ValueError(f"{chip.name} ({chip.soc}) is untested. Set AGX_ALLOW_UNVALIDATED=1 to try it with self-checks.")
    return chip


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


LINK_HINT = ("After a reboot, check ip -br link and ip -br -4 addr on every Mac. "
             "Thunderbolt interface numbers can change and temporary addresses disappear.")


def check_link(a):
    """Validate all routes before making any unauthenticated connections."""
    addresses = ip_json("addr", "show")

    def local(host):
        devices = [i["ifname"] for i in addresses if any(x.get("local") == host for x in i.get("addr_info", []))]
        if not devices:
            raise SystemExit(f"{host} is not an address on this Mac. Check --hosts and --index. {LINK_HINT}")
        return devices

    def check(host, devices):
        for dev in devices:
            if not is_thunderbolt(dev):
                raise SystemExit(f"{dev} is not a Thunderbolt link for {host}. The workers have no password or "
                                 f"encryption, so --hosts must be the Thunderbolt addresses. {LINK_HINT}")
        return devices[0]

    if a.role == "rank":
        host = a.hosts[a.index]
        check(host, local(host))
        # Other ranks connect back to rank zero for bootstrap.
        peers = a.hosts[:1] if a.index else []
    else:
        peers = a.hosts
    routes = {}
    for host in peers:
        try:
            route = ip_json("route", "get", host)
        except SystemExit as error:
            raise SystemExit(f"{error}. {LINK_HINT}") from None
        if not route or any(not entry.get("dev") for entry in route):
            raise SystemExit(f"No route to {host}. {LINK_HINT}")
        # A local destination routes through lo even when it belongs to Wi-Fi.
        devices = []
        for entry in route:
            dev = entry["dev"]
            devices.extend(local(host) if dev == "lo" else [dev])
        routes[host] = check(host, devices)
    return routes


def network_hint(a):
    return (f"{LINK_HINT} Check the firewall on the current Thunderbolt interfaces for TCP {a.rpc_port} "
            f"on every worker and bootstrap TCP {a.rpc_port + 1000} on rank 0 ({a.hosts[0]}).")


def check_workers(a, routes):
    # The RPC server accepts a disconnect before HELLO. Never probe the
    # bootstrap listener: it only accepts one connection per other rank.
    for index, host in enumerate(a.hosts):
        try:
            with socket.create_connection((host, a.rpc_port), timeout=5):
                pass
        except OSError as error:
            raise SystemExit(f"Cannot reach rank {index} at {host}:{a.rpc_port} via {routes[host]} ({error}). "
                             f"Start all workers first. {network_hint(a)}") from None


def watch_startup(a, delay=180, poll=1.0):
    """Print network advice if the server is still loading after a while. Never stop it:
    a large model can load slowly, and the server's log does not show the worker handshake."""
    server = os.getpid()
    if os.fork():
        return
    # The parent becomes the server, so this child goes away when it is ready or gone.
    try:
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, signal.SIG_DFL)
        deadline = time.monotonic() + delay
        while os.getppid() == server:
            try:
                health = http.client.HTTPConnection("127.0.0.1", a.port, timeout=2)
                health.request("GET", "/health")
                if health.getresponse().status == 200:
                    break
            except (OSError, http.client.HTTPException):
                pass
            if time.monotonic() >= deadline:
                os.write(2, (f"[agx-mesh] Still loading after {delay}s. A large model can take longer. If the GPUs "
                             "and Thunderbolt links are idle, the workers may not reach each other. "
                             f"{network_hint(a)} Restart all workers before retrying.\n").encode())
                break
            time.sleep(poll)
    finally:
        os._exit(0)


def performance_cpus():
    """Identify both CPU classes before applying a possibly restricted affinity mask."""
    try:
        allowed = os.sched_getaffinity(0)
        online = {}
        for path in CPU_ROOT.glob("cpu[0-9]*"):
            status = path / "online"
            if not status.exists() or status.read_text().strip() == "1":
                online[int(path.name[3:])] = path
    except (AttributeError, OSError, ValueError):
        return []

    for metric in ("cpu_capacity", "cpufreq/cpuinfo_max_freq"):
        try:
            scores = {cpu: int((path / metric).read_text()) for cpu, path in online.items()}
        except (OSError, ValueError):
            continue
        if len(set(scores.values())) == 2 and min(scores.values()) > 0:
            best = max(scores.values())
            return sorted(cpu for cpu in allowed if scores.get(cpu) == best)
    return []


def default_cpus(args):
    if not shutil.which("taskset"):
        return None
    cpus = performance_cpus()
    # The client and rank 0 each use four threads. Assume the documented
    # layout (same Mac) and share the whole pool if a split would starve one.
    if len(cpus) < 4:
        return None
    if len(cpus) >= 8:
        half = len(cpus) // 2
        if args.role == "client":
            cpus = cpus[:half]
        elif args.role == "rank" and args.index == 0:
            cpus = cpus[half:]
    if cpus[-1] - cpus[0] + 1 == len(cpus):
        return f"{cpus[0]}-{cpus[-1]}"
    return ",".join(map(str, cpus))


def parse(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="role", required=True)
    caps = modes.add_parser("capabilities", help="show per-chip defaults and test evidence without opening a GPU")
    caps.add_argument("--chip", choices=CHIPS, help="show all capabilities of one SoC, e.g. t6040")
    for role in ("rank", "client", "solo", "probe"):
        mode = modes.add_parser(role)
        mode.add_argument("--dry-run", action="store_true", help="print this process's settings and command")
        mode.add_argument("--cpus", help="override automatic pinning with a taskset CPU list, e.g. 2-5")
        mode.add_argument("--no-pin", action="store_true", help="keep inherited CPU affinity unless --cpus is set")
        if role in ("solo", "client"):
            mode.add_argument("--profile", choices=("auto", "generic", *MODEL_PROFILES), default="auto",
                              help="model settings (default: detect from the first GGUF shard)")
        else:
            mode.add_argument("--profile", choices=("generic", *MODEL_PROFILES),
                              default=None if role == "rank" else "qwen4",
                              help="GPU settings (default: qwen4, or generic with --fast-dense; "
                                   "workers do not read the model)" if role == "rank" else
                                   "GPU settings (default: qwen4, workers do not read the model)")
        if role in ("rank", "solo"):
            mode.add_argument("--fast-dense", action="store_true",
                              help="opt-in M1 Pro dense model stack (g13s)")
        if role in ("rank", "solo", "probe"):
            mode.add_argument("--tune", action="append", default=[], metavar="NAME=VALUE",
                              help="override a profile setting, or try FAST_DENSE=1 or another "
                                   "opt-in kernel, link or runtime switch "
                                   "(omit GGML_AGX_, repeatable, empty value unsets)")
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
                              help="offer direct link buffers (auto on M1 Pro). All ranks must agree")
            mode.add_argument("--trace-dir", type=Path, help="create a new private directory for one diagnostic run")
        elif role != "probe":
            mode.add_argument("--model", type=Path, required=True, help="GGUF model or first shard")
            mode.add_argument("--port", type=int, default=8095)
            mode.add_argument("--ctx-size", type=int, default=32768, help="context length in tokens")
        if role == "client":
            mode.add_argument("--split", nargs="+", type=int, metavar="SHARE",
                              help="relative share of the model for each host (default: equal)")
    args = parser.parse_args(argv)
    if args.role == "capabilities":
        return args
    if args.cpus is None and not args.no_pin:
        args.cpus = default_cpus(args)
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
    if args.role == "rank" and args.profile is None:
        args.profile = "generic" if args.fast_dense else "qwen4"
    if args.role in ("solo", "client"):
        try:
            args.profile = model_profile(args.model, args.profile)
        except (OSError, ValueError) as error:
            parser.error(f"cannot select a profile for {args.model}: {error}")
    if args.role != "client":
        try:
            args.chip = resolve_chip(args)
            args.target = args.chip.target
            if getattr(args, "fast_dense", False):
                if args.chip.target != "g13s" or args.chip.policy("FAST_DENSE") == "OFF":
                    raise ValueError(f"--fast-dense is only available on tested M1 Pro (g13s), "
                                     f"not {args.chip.name} ({args.chip.soc})")
                if args.profile != "generic":
                    raise ValueError(f"--fast-dense is for dense models (--profile generic), "
                                     f"not --profile {args.profile}")
            if args.role == "rank" and args.gpu_direct == "on" and args.chip.policy("GPU_DIRECT") == "OFF":
                raise ValueError(f"--gpu-direct on is unavailable on {args.chip.name}. "
                                 "The runtime requires tested GPU access to CPU-written link buffers.")
            args.tuning = gpu_settings(args.profile, args.chip, args.tune, role=args.role,
                                       fast_dense=getattr(args, "fast_dense", False))
        except (OSError, ValueError) as error:
            parser.error(str(error))
    return args


# Measured choices for particular kernels and command encodings. A shared
# pack makes kernel variants available for manual testing on opt-in chips.
TUNING = {
    ("qwen4", "g13s"): {
        "BARRIER": {"BARRIER": "0x174"},
        "JOIN_CDM": {"JOIN_CDM": "1"},
        "ELIDE_BARRIERS": {"ELIDE_BARRIERS": "1"},
        "CACHE": {"CACHE": "1", "EARLY_CUT": "1"},
        "FUSIONS": {"Q8_PAIR": "1", "VF3_Q8": "uk4f4", "EXPERT_GU": "pf32", "Q8_GU": "uk2f32"},
        "KERNEL_TUNING": {
            "Q8_VERIFY": "1", "EXPERTS_W4": "1", "RMS8192": "1",
            "F32_VERIFY": "1", "BF16_VERIFY": "1", "MM_TILE": "kq:64:32:id,kqw:64:64:mm",
            "REGCMAT": "hfma4", "Q6_DOWN_OCC": "phfma",
            "Q8V_SEL": "2048:32:k4h1:1:4,2048:2048:uvh2:2:4,2048:6144:uvh4:4:4",
        },
    },
}


def _int_in(value, low, high):
    return (value.isascii() and value.isdecimal() and (value == "0" or not value.startswith("0"))
            and low <= int(value) <= high)


def _valid_fast_prefill(value):
    if value == "0":
        return True
    simple = {"1", "all", "all=q4k", "all=q8", "mm", "mm=q4k", "mm=q8",
              "fixed", "gu", "split", "half", "c8", "swap", "noswap"}
    for part in value.split(","):
        if part in simple:
            continue
        if part.startswith("min="):
            if not _int_in(part[4:], 2, 1 << 30):
                return False
            continue
        key, sep, rest = part.partition("=")
        if sep and key in ("q4k", "q8", "q40", "gu"):
            rows, x, cols = rest.partition("x")
            if x and _int_in(rows, 1, 1 << 30) and cols in ("8", "16"):
                continue
        return False
    return True


def _valid_dequant_gemm(value):
    if value == "0":
        return True
    simple = {"1", "auto", "all", "force", "fused", "slab",
              "q4k", "q8", "swap", "noswap", "x32", "tile=32x16", "tile=32x32"}
    bounds = {
        "min": (1, 1 << 30),
        "rows": (1, 1 << 30),
        "mb": (1, 8),
        "strips": (1, 1 << 30),
        "chunk": (16, 1 << 30),
        "kslab": (1, 1 << 30),
        "srows": (32, 1 << 30),
    }
    for part in value.split(","):
        if part in simple or _int_in(part, 2, 1 << 30):
            continue
        key, sep, rest = part.partition("=")
        if sep and key in bounds and _int_in(rest, *bounds[key]):
            continue
        return False
    return True


# Opt-in G13S kernels behind a switch of their own. Only M1 Pro has run them, so a switch is passed on
# only where the chip table allows that chip's kind of experiment (FAST_DENSE), and only when --tune
# or --fast-dense asks. Each entry says which values its switch takes: an empty one unsets it.
EXPERIMENTS = {
    "DENSE_FUSE": lambda value: value in ("0", "1"),
    "DENSE_FUSE_FFN": lambda value: value in ("0", "1"),
    # Single-token Q4_K v3/r8 kernels where FAST_DENSE=1 applies.
    "Q4K_V3": lambda value: value in ("0", "1", "2", "r8"),
    # Single-token Q6_K and Q5_K fast decode kernels.
    "FAST_Q56K": lambda value: value in ("0", "1"),
    # Routed Q8_0 expert kernels (1, or gu for fused gate+up+SwiGLU).
    "ID_Q8_FAST": lambda value: value in ("0", "1", "gu"),
    # Four-column tile for dense Q4_0 products.
    "TILE_Q4_0": lambda value: value in ("0", "1"),
    # The decode kernels on top of DENSE_FUSE: all of them, or a list of their parts.
    "SOLO3": lambda value: value in ("0", "1") or set(value.split(",")) <= {"post", "norm", "attn", "block"},
    # Batched Q4_K, Q8_0 and Q4_0 products on the register-fed matrix-unit kernels of mmr.comp.
    "FAST_PREFILL": _valid_fast_prefill,
    # Decode-once dense kernels (dqg.comp) for wide batches.
    "DEQUANT_GEMM": _valid_dequant_gemm,
    # Routed Q4_K experts. The dense K=4096 route follows them unless Q36_FAST says otherwise: 0 keeps it
    # off, 1 enables it alone.
    "ID_Q4K_V3": lambda value: value in ("0", "1"),
    "Q36_FAST": lambda value: value in ("0", "1"),
    # Kernels for the DFlash drafter and Muse, and operations the backend otherwise leaves to the CPU.
    "DFLASH_TURBO": lambda value: value in ("0", "1"),
    # Kernels for Qwen3.6-35B-A3B: on, with the routed matrix-unit kernels also at the halved widths of a
    # Pair (pair_id_mmr, or all), or without them (noidmmr).
    "Q36_TURBO": lambda value: value == "0" or set(value.split(",")) <= {"1", "pair_id_mmr", "all", "noidmmr"},
    # Batched attention for heads of 128: on, or a list of its options (bn8, bn16, nosplit, split, min=<n>).
    "ATTN_BATCH": lambda value: value == "0" or all(
        part in ("1", "bn8", "bn16", "nosplit", "split") or
        (part.startswith("min=") and _int_in(part[4:], 1, 1 << 30))
        for part in value.split(",")),
}

# GPU-direct link switches (rank only). Each entry lists the chip capabilities that must not be OFF
# and a validator for non-empty values. Empty value unsets the switch.
# Multi-reduction chaining and fast-wait overrides are intentionally omitted so the launcher keeps
# GPU-direct ranks on deferred submission (at most one GPU wait per job).
COMM_SWITCHES = {
    "COMM_FUSE_MARK": (("GPU_DIRECT",), lambda value: value in ("0", "1")),
    "COMM_COHERENT_WAIT": (("GPU_DIRECT",), lambda value: value in ("0", "1")),
    "COMM_DEFER": (("GPU_DIRECT", "DEFER"), lambda value: value in ("0", "1")),
}

# Chip-neutral runtime switches (rank, solo and probe). Empty value unsets the switch.
RUNTIME_SWITCHES = {
    "PLAN_CACHE": lambda value: value in ("0", "1", "verify"),
    "QUEUE_DEPTH": lambda value: _int_in(value, 0, 64),
    "COMMAND_BUDGET_MB": lambda value: _int_in(value, 1, 65536),
    "FENCE_WAIT_MS": lambda value: _int_in(value, 1, 600000),
}

# Opt-in M1 Pro (g13s) dense compute/cache/plan-cache/prefill/fusion stack.
# Opt-in via --fast-dense. Each switch maps to (value, required chip features).
FAST_DENSE_COMPUTE = {
    "PLAN_CACHE": ("1", ()),
    "BARRIER": ("0x174", ("BARRIER",)),
    "JOIN_CDM": ("1", ("JOIN_CDM",)),
    "ELIDE_BARRIERS": ("1", ("ELIDE_BARRIERS",)),
    "CACHE": ("1", ("CACHE",)),
    "EARLY_CUT": ("1", ("CACHE",)),
    "PREFILL_SHARED": ("1", ("PREFILL_SHARED",)),
    "FAST_DENSE": ("1", ("FAST_DENSE",)),
    "Q4K_V3": ("r8", ("FAST_DENSE",)),
    "DENSE_FUSE": ("1", ("FAST_DENSE",)),
    "FAST_Q56K": ("1", ("FAST_DENSE",)),
    "SOLO3": ("1", ("FAST_DENSE",)),
    "FAST_PREFILL": ("1,gu", ("FAST_DENSE",)),
    "ATTN_BATCH": ("1", ("FAST_DENSE",)),
    "DEQUANT_GEMM": ("1", ("FAST_DENSE",)),
}


def gpu_settings(profile, chip, overrides=(), *, role="rank", fast_dense=False):
    if fast_dense:
        if chip.target != "g13s" or chip.policy("FAST_DENSE") == "OFF":
            raise ValueError(f"--fast-dense is only available on tested M1 Pro (g13s), "
                             f"not {chip.name} ({chip.soc})")
        if profile != "generic":
            raise ValueError(f"--fast-dense is for dense models (--profile generic), "
                             f"not --profile {profile}")
    # The generic profile remains the control. Algorithm eligibility is
    # independent of shader tiles, precision and per-chip parameter choices.
    groups = {}
    if profile == "qwen4":
        # Experimental algorithms are selectable with --tune but never automatic.
        groups = {flag: {flag: "1"} for flag in chip_caps.ALGORITHMS if chip.policy(flag) != "OFF"}
    groups.update(TUNING.get((profile, chip.target), {}))
    settings = {}
    for feature, flags in groups.items():
        if chip.enabled(feature) and (feature != "FUSIONS" or chip.enabled("KERNEL_TUNING")):
            settings.update(flags)
    # Only explicit requests may add a kernel, link or runtime switch to the generic profile.
    allowed = {name: (feature,) for feature, flags in groups.items() for name in flags}
    allowed.update({name: (name,) for name in chip_caps.MANUAL_KERNELS})
    allowed.update({name: () for name in RUNTIME_SWITCHES})
    if role == "rank":
        allowed.update({name: features for name, (features, _) in COMM_SWITCHES.items()})
    if chip.target == "g13s":
        allowed.update({name: ("FAST_DENSE",) for name in EXPERIMENTS})
    if fast_dense:
        for name, (value, features) in FAST_DENSE_COMPUTE.items():
            for feature in features:
                if chip.policy(feature) == "OFF":
                    raise ValueError(f"--fast-dense requires {feature}, which is OFF on {chip.name}")
            settings[name] = value
            allowed[name] = features
        if role == "solo":
            settings["QUEUE_DEPTH"] = "4"
    for override in overrides:
        name, sep, value = override.partition("=")
        features = allowed.get(name)
        if not sep or features is None:
            raise ValueError(f"--tune needs NAME=VALUE from the {profile} profile for {chip.target}")
        if name in chip_caps.MANUAL_KERNELS and value not in ("", "0", "1"):
            raise ValueError(f"--tune {name} expects 0, 1 or an empty value")
        validator = (EXPERIMENTS.get(name) or RUNTIME_SWITCHES.get(name)
                     or (COMM_SWITCHES[name][1] if name in COMM_SWITCHES else None))
        if validator is not None and value and not validator(value):
            raise ValueError(f"--tune {name} does not take the value {value}")
        # An opt-in chip may try individual kernel choices. It may never
        # override a native restriction on synchronization, caching or fusing.
        if value:
            for feature in features:
                if chip.policy(feature) == "OFF":
                    raise ValueError(f"--tune {name} is disabled on {chip.name} ({feature} is OFF)")
        settings[name] = value
    return {"GGML_AGX_" + key: value for key, value in settings.items() if value}


def plan(a):
    settings = {"LD_LIBRARY_PATH": str(BIN)}
    target = getattr(a, "target", None)
    if target is not None:
        settings["GGML_BACKEND_PATH"] = str(plugin_for(target))
        settings.update(a.tuning)
        if a.no_fusions or not a.chip.enabled("FUSIONS"):
            settings["GGML_AGX_DISABLE_FUSIONS"] = "1"
    if a.role == "probe":
        cmd = [str(BIN / "check-rms"), "AGX0"]
    elif a.role == "rank":
        settings.update(GGML_AGX_XDMA_DEV=",".join(map(str, a.link)), GGML_AGX_COMM_STATS="1")
        tuned_names = {item.partition("=")[0] for item in a.tune}
        if a.gpu_direct == "on" or (a.gpu_direct == "auto" and a.chip.policy("GPU_DIRECT") == "AUTO"):
            settings["GGML_AGX_COMM_DIRECT"] = "1"
            defer = a.chip.policy("DEFER")
            if ("COMM_DEFER" not in tuned_names and
                    (defer == "AUTO" or (a.gpu_direct == "on" and defer == "EXPERIMENTAL"))):
                settings["GGML_AGX_COMM_DEFER"] = "1"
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


def render_node(plugin):
    # Ask the linked runtime so the launcher and ggml use the same DRM check.
    try:
        ctypes.CDLL(str(BIN / "libggml-base.so"))
        probe = ctypes.CDLL(str(plugin)).ba_probe
    except (OSError, AttributeError) as error:
        raise SystemExit(f"Cannot query {plugin}. Rebuild the runtime and plugin. {error}") from None
    probe.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
    path = ctypes.create_string_buffer(256)
    if probe(path, len(path)):
        raise SystemExit("No usable Apple GPU render node. Check the driver, permissions and AGX_RENDER_NODE.")
    return Path(os.fsdecode(path.value))


def preflight(a):
    render = None
    if sys.platform != "linux" or platform.machine() != "aarch64":
        raise SystemExit("Hardware launch requires Apple Silicon running Linux")
    if a.role != "client":
        target = a.target
        if not plugin_for(target).is_file():
            raise SystemExit(f"Build the {target} plugin first")
        render = render_node(plugin_for(target))
        devices = [render] + (a.link if a.role == "rank" else [])
        for dev in devices:
            if not dev.is_absolute() or not dev.is_char_device() or not os.access(dev, os.R_OK | os.W_OK):
                raise SystemExit(f"Expected an accessible character device at {dev}")
    if a.role in ("client", "solo") and not (a.model.is_file() and os.access(a.model, os.R_OK)):
        raise SystemExit("Pass a readable model or its first GGUF shard")
    program = BIN / {"rank": "ggml-rpc-server", "probe": "check-rms"}.get(a.role, "llama-server")
    if not os.access(program, os.X_OK):
        raise SystemExit(f"Build the executable at {program} first")
    if a.role in ("rank", "client"):
        routes = check_link(a)
        if a.role == "client":
            check_workers(a, routes)
    return render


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


def explain_gpu(args, settings):
    chip = args.chip
    if args.dry_run:
        source = "offline --target preview" if args.preview else "detected"
        print(f"[agx-mesh] {source} {chip.name} ({chip.soc}, {chip.target})", file=sys.stderr)
    if chip.access == "OPT_IN":
        overrides = ("Explicit kernel overrides are untested on this chip."
                     if chip.policy("KERNEL_TUNING") == "EXPERIMENTAL" else "Kernel overrides are disabled.")
        print(f"[agx-mesh] WARNING {chip.name} is untested. Automatic tuning is off. {overrides}", file=sys.stderr)
    for policy, notice in (("PENDING", "pending validation on this build"), ("EXPERIMENTAL", "experimental")):
        active = [flag for flag in (*chip_caps.ALGORITHMS, *chip_caps.MANUAL_KERNELS, *EXPERIMENTS)
                  if chip.policy("FAST_DENSE" if flag in EXPERIMENTS else flag) == policy
                  and settings.get("GGML_AGX_" + flag, "0") != "0"]
        if active:
            print(f"[agx-mesh] {chip.name} settings are {notice} ({', '.join(active)}).", file=sys.stderr)
    if args.role != "rank":
        return
    if len(args.hosts) == 2 and len(args.link) == 2:
        decision = "a striped two-cable pair always uses host staging"
    elif "GGML_AGX_COMM_DIRECT" in settings:
        decision = (f"this rank offers GPU-direct ({chip.policy('GPU_DIRECT').lower()}). "
                    "All ranks must agree on direct mode and buffer sizes or the group uses host staging")
    else:
        decision = f"GPU-direct is off on this rank ({chip.name}, --gpu-direct {args.gpu_direct}). The group uses host staging"
    print(f"[agx-mesh] {decision}. Check worker logs for mode=direct or mode=host-staged.", file=sys.stderr)


def main():
    args = parse(sys.argv[1:])
    if args.role == "capabilities":
        chip_caps.describe(args.chip)
        return
    settings, cmd = plan(args)
    print(f"[agx-mesh] CPUs: {args.cpus or 'inherited affinity'}", file=sys.stderr)
    if args.role != "client":
        explain_gpu(args, settings)
    if args.role == "client" and args.profile != "qwen4":
        print(f"[agx-mesh] Use --profile {args.profile} on every rank.", file=sys.stderr)
    if args.dry_run:
        command = shlex.join([f"{k}={v}" for k, v in sorted(settings.items())] + cmd)
        if args.role == "rank" and args.trace_dir:
            command += " 2> " + shlex.quote(str(args.trace_dir.resolve() / "worker.log"))
        print(command)
        return
    render = preflight(args)
    if args.role != "client":
        if render:
            settings["AGX_RENDER_NODE"] = str(render)
            print(f"[agx-mesh] render node {render}", file=sys.stderr)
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
    if args.role == "client":
        watch_startup(args)
    os.execvpe(cmd[0], cmd, env)


if __name__ == "__main__":
    main()
