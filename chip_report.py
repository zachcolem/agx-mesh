#!/usr/bin/env python3
"""Print what this Mac's chip and drivers support, for a chip support report.

By default it asks the GPU driver for its parameters and reads a few system files. It runs no GPU
work, needs no root and prints no serial numbers, host names or addresses.
Run it with: python3 chip_report.py
"""
import argparse, hashlib, json, tempfile
import ctypes, fcntl, gzip, os, platform, struct, subprocess, sys
from pathlib import Path

# drm_asahi_params_global. Older kernels fill only the first part and leave the rest untouched.
PARAMS = struct.Struct("=Q8I64Q3Q2IQ2I2Q2I")
GET_PARAMS = 1 << 30 | 24 << 16 | ord("d") << 8 | 0x40


def show(name, value):
    print(f"{name + ':':<22}{value}")


def read(path):
    try:
        return Path(path).read_bytes().replace(b"\0", b" ").decode(errors="replace").strip()
    except OSError:
        return ""


def render_nodes():
    # The inventory also works as a standalone download, before any build.
    nodes = [p for p in Path("/dev/dri").glob("renderD*") if p.name[7:].isdigit()]
    return sorted(nodes, key=lambda p: (p.name != "renderD128", int(p.name[7:])))


def gpu_params(node):
    reply = bytearray(b"\xff" * PARAMS.size)
    pinned = (ctypes.c_char * len(reply)).from_buffer(reply)
    request = struct.pack("=IIQQ", 0, 0, ctypes.addressof(pinned), len(reply))
    fd = os.open(node, os.O_RDWR | os.O_CLOEXEC)
    try:
        # Check the opened file too, before issuing the private ioctl.
        version = struct.Struct("@iiiNPNPNP")
        name = ctypes.create_string_buffer(32)
        arg = version.pack(0, 0, 0, len(name) - 1, ctypes.addressof(name), 0, 0, 0, 0)
        fcntl.ioctl(fd, 3 << 30 | version.size << 16 | ord("d") << 8, arg)
        if name.value not in (b"aurora", b"asahi"):
            raise OSError("Unsupported DRM driver")
        fcntl.ioctl(fd, GET_PARAMS, request)
    finally:
        os.close(fd)
    del pinned
    return PARAMS.unpack(reply)


def report_gpu():
    found = False
    for node in render_nodes():
        device = Path("/sys/class/drm") / node.name / "device"
        driver = (device / "driver").resolve().name
        if driver not in ("aurora", "asahi"):
            continue
        found = True
        show("GPU driver", f"{driver} ({node.name})")
        try:
            v = gpu_params(node)
        except OSError as e:
            show("GPU parameters", f"failed: {e}")
            continue
        features, gen, variant, revision, chip, dies, clusters, per_cluster, khz = v[:9]
        usc, hal, limit = v[79], v[80], v[81]
        missing = 0xffffffff
        letter = chr(variant) if 32 < variant < 127 else f"?{variant}"
        show("GPU", f"G{gen}{letter} revision 0x{revision:02x}, chip 0x{chip:x}, {dies} die(s)")
        show("GPU cores", f"{sum(m.bit_count() for m in v[9:9 + min(clusters, 64)])} in {clusters} clusters "
                          f"(up to {per_cluster} each), {khz // 1000} MHz")
        show("GPU features", f"0x{features:016x}")
        if gen == 15:  # M3: the firmware decides which of two launch formats the GPU accepts
            show("M3 launch format", "new" if features >> 47 & 1 else "old")
        show("GPU interface", "not reported by this kernel" if usc == missing else f"usc {usc}, hal {hal}")
        show("GPU memory limit", "not reported" if limit == 2**64 - 1 else
             f"{limit / 2**30:.1f} GiB" if limit else "none set by the driver")
        show("GPU memory percent", read(device / "gpu_mem_limit_pct") or "not reported")
    if not found:
        show("GPU driver", "no aurora or asahi render device found")


def report_link(release):
    domains = sorted(Path("/sys/bus/thunderbolt/devices").glob("domain*"))
    show("Thunderbolt", f"{len(domains)} controller(s) active")
    header = read(f"/lib/modules/{release}/build/include/linux/thunderbolt.h")
    show("Kernel headers", "not installed" if not header else
         "installed, RING_FLAG_NO_INTERRUPT " + ("yes" if "RING_FLAG_NO_INTERRUPT" in header else "no"))


def ask_for_report():
    print("\nPlease send us this output, even if something looks wrong. Paste it into:")
    print("https://github.com/zachcolem/agx-mesh/issues/new?template=mac-report.yml")


ROOT = Path(__file__).resolve().parent
GENERAL = ROOT / "agx-runtime/tests/general"
# Build names only. Eligibility always comes from chips.def and ba_open.
TOOLS = {"g13s": ("BA_G13", "agx-spirv"), "g14x": ("BA_G14X", "agx-spirv-g14x"),
         "g15s": ("BA_G15S", "agx-spirv-g15s"), "g16s": ("BA_G16", "agx-spirv-m4")}


def gpu_facts(v):
    # Whitelist numeric fields only. Never record arbitrary kernel or process text.
    features, gen, variant, revision, chip, dies, clusters, per_cluster = v[:8]
    return dict(soc=f"t{chip:04x}", generation=gen, variant=variant, revision=revision,
                dies=dies, clusters=clusters, slots=per_cluster,
                enabled_cores=sum(m.bit_count() for m in v[9:9 + min(clusters, 64)]),
                usc=v[79], hal=v[80], spill_launch=bool(features & (1 << 47)))


def build_check(target, directory, compiler=None):
    runtime = ROOT / "agx-runtime"
    macro, name = TOOLS[target]
    if compiler is None:
        rev = (runtime / "mesa.lock").read_text().split()[0]
        build = ROOT / "ggml-agx/build"
        if not (build / f"mesa-{rev}.tar.gz").is_file():
            raise ValueError("Prepare the pinned Mesa cache with ggml-agx/generate.sh compiler first")
        subprocess.run([ROOT / "ggml-agx/generate.sh", "compiler"], check=True,
                       env=dict(os.environ, AGX_RUNTIME=str(runtime)))
        compiler = build / f"mesa-build-{rev}/src/asahi/agxmesh" / name
        uapi = build / f"mesa-{rev}/include/drm-uapi"
    else:
        uapi = runtime / "build/uapi"
        for line in (runtime / "uapi.sha256").read_text().splitlines():
            digest, header = line.split()
            if hashlib.sha256((uapi / header).read_bytes()).hexdigest() != digest:
                raise ValueError("Prebuilt compiler requires the pinned UAPI headers")
    subprocess.run(["make", "-C", runtime, f"TARGET={target}", f"UAPI={uapi}",
                    f"OUT={directory}", "all"], check=True)
    exe = directory / "check"
    subprocess.run(["c++", "-std=c++17", "-O2", "-D" + macro, "-I", runtime / "include",
                    GENERAL / "check.cpp", directory / target / "libagx-runtime.a", "-o", exe],
                   check=True)
    return exe, compiler


def run_checks(report, chip, directory, compiler=None, node=None):
    from chip_caps import REPORT_OPS
    exe, compiler = build_check(chip.target, directory, compiler)
    compiled = {}

    def trial(op, lanes=32, budget=0, step=16):
        key = (op, lanes)
        if key not in compiled:
            spv = directory / "test.spv"
            blob = directory / f"kernel-{op}-{lanes}"
            subprocess.run(["glslc", "-O", "--target-env=vulkan1.3", f"-DOP={op}", f"-DLANES={lanes}",
                            GENERAL / "general.comp", "-o", spv], check=True)
            with blob.open("wb") as out:
                subprocess.run([compiler, "--views", spv], stdout=out, check=True, timeout=120,
                               env=dict(os.environ, BA_CODE_OFFSET="0"))
            report.setdefault("kernel_sha256", {})[f"{REPORT_OPS[op]}-{lanes}"] = hashlib.sha256(blob.read_bytes()).hexdigest()
            compiled[key] = blob
        subprocess.run([exe, chip.soc[1:], str(op), str(lanes), str(budget), str(step), compiled[key]],
                       check=True, timeout=120, env=dict(os.environ, AGX_RENDER_NODE=str(node)) if node else None)

    for op, name in enumerate(REPORT_OPS):
        report["stage"] = name
        trial(op)
        report["passed"].append(name)
    for key, row in chip.tuning.items():
        if key.endswith("WORK"):
            report["stage"] = key
            trial(0, budget=row.value)
            report["trials"][key] = row.value
    if "QMM_ROWS" in chip.tuning:
        report["stage"] = "tile"
        tile = {key: chip.tuning[key].value for key in ("QMM_ROWS", "QMM_STEP_K")}
        trial(5, lanes=tile["QMM_ROWS"], step=tile["QMM_STEP_K"])
        report["trials"].update(tile)


def self_check(path, compiler=None):
    from chip_caps import CHIPS
    report = dict(schema=1, result="fail", stage="identify", passed=[], trials={})
    try:
        override = os.getenv("AGX_RENDER_NODE")
        for node in render_nodes():
            if override is not None and str(node) != override:
                continue
            driver = (Path("/sys/class/drm") / node.name / "device/driver").resolve().name
            if driver in ("asahi", "aurora") and os.access(node, os.R_OK | os.W_OK):
                break
        else:
            raise ValueError("No accessible Apple GPU render node. Check AGX_RENDER_NODE and permissions.")
        report["driver"] = driver
        report.update(gpu_facts(gpu_params(node)))
        chip = CHIPS.get(report["soc"])
        if (not chip or chip.generation != report["generation"] or ord(chip.variant) != report["variant"]
                or report["dies"] != 1 or (chip.clusters and chip.clusters != report["clusters"])):
            raise ValueError("Unsupported GPU or topology")
        report["target"] = chip.target
        if chip.access != "TESTED" and os.getenv("AGX_ALLOW_UNVALIDATED") != "1":
            raise ValueError("This self-check needs AGX_ALLOW_UNVALIDATED=1 on an unvalidated chip")
        report["stage"] = "reserve"
        # Share mesh.py's lock, but release it when the last trial finishes.
        fd = os.open(Path.home() / ".hw.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            report["stage"] = "build"
            with tempfile.TemporaryDirectory() as tmp:
                run_checks(report, chip, Path(tmp), compiler, node)
        finally:
            os.close(fd)
        report.update(result="pass", stage="complete")
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        if isinstance(exc, subprocess.CalledProcessError):
            report["return_code"] = exc.returncode
        print(exc, file=sys.stderr)
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(report["result"], path)
    return int(report["result"] != "pass")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-check", type=Path, metavar="REPORT.json",
                        help="Run GPU correctness and seed trials and save a private local report")
    parser.add_argument("--compiler", type=Path, help="Use a matching prebuilt agx-spirv and local UAPI")
    args = parser.parse_args()
    if args.self_check:
        return self_check(args.self_check, args.compiler.resolve() if args.compiler else None)
    if args.compiler:
        parser.error("--compiler requires --self-check")
    if platform.system() == "Darwin":
        for name in ("hw.model", "machdep.cpu.brand_string", "hw.memsize"):
            show(name, subprocess.run(["sysctl", "-n", name], capture_output=True, text=True).stdout.strip())
        show("macOS", platform.mac_ver()[0])
        print("Run this again in Linux on the same Mac for the GPU details.")
        ask_for_report()
        return
    tree = Path("/proc/device-tree")
    show("Mac", read(tree / "model") or "no device tree: not Apple Silicon Linux?")
    show("Compatible", read(tree / "compatible"))
    show("Memory", next((l.split(":")[1].strip() for l in read("/proc/meminfo").splitlines()
                         if l.startswith("MemTotal")), "unknown"))
    release = platform.release()
    show("Kernel", f"{release}, {os.sysconf('SC_PAGE_SIZE')} byte pages")
    try:
        config = gzip.open("/proc/config.gz", "rt").read()
        show("Kernel compiler", "Clang" if "CONFIG_CC_IS_CLANG=y" in config else "GCC")
    except OSError:
        show("Kernel compiler", "unknown")
    for key in ("os-fw-version", "system-fw-version", "iboot2-version"):
        value = next((v for p in ("aurora", "asahi") if (v := read(tree / "chosen" / f"{p},{key}"))), "")
        show(key, value or "not reported")
    report_gpu()
    report_link(release)
    ask_for_report()


if __name__ == "__main__":
    sys.exit(main())
