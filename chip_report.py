#!/usr/bin/env python3
"""Print what this Mac's chip and drivers support, for a chip support report.

Read-only: it asks the GPU driver for its parameters and reads a few system files. It runs no GPU
work, needs no root and prints no serial numbers, host names or addresses.
Run it with: python3 chip_report.py
"""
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


def gpu_params(node):
    reply = bytearray(b"\xff" * PARAMS.size)
    pinned = (ctypes.c_char * len(reply)).from_buffer(reply)
    request = struct.pack("=IIQQ", 0, 0, ctypes.addressof(pinned), len(reply))
    fd = os.open(node, os.O_RDWR | os.O_CLOEXEC)
    try:
        fcntl.ioctl(fd, GET_PARAMS, request)
    finally:
        os.close(fd)
    del pinned
    return PARAMS.unpack(reply)


def report_gpu():
    found = False
    for node in sorted(Path("/dev/dri").glob("renderD*")):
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


def main():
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
