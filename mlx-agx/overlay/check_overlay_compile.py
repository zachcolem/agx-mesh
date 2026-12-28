#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Apply the omarchy-mlx v0.7.58 overlay patch to a clean base copy and compile
every touched overlay translation unit (+ agx_bridge_hook.cpp) with real MLX
and Vulkan headers.

Used by `make test-overlay` (and `make test` when OMARCHY_MLX_DIR is available)
so compile errors in overlay/agx_bridge_hook.cpp or any patched omarchy file are
caught offline before deploying to a Mac.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

TOUCHED_CPP = [
    "device_exts.cpp",
    "device.cpp",
    "allocator.cpp",
    "compiled.cpp",
    "copy.cpp",
    "encoder.cpp",
    "eval.cpp",
    "event.cpp",
    "fused_chain.cpp",
    "slicing.cpp",
    "primitives.cpp",
    "agx_bridge_hook.cpp",
]

STRICT_WERROR_CPP = {"agx_bridge_hook.cpp"}


def generate_shader_header_stubs(omarchy_dir: Path, gen_dir: Path) -> int:
    """Create minimal compile-time stubs matching embed_spirv.cmake for all
    `#include "<shader>.h"` headers referenced by patched overlay .cpp files."""
    gen_dir.mkdir(parents=True, exist_ok=True)
    names: set[str] = set()
    inc_re = re.compile(r'^\s*#include\s+"([^/"]+\.h)"', re.MULTILINE)
    for cpp in TOUCHED_CPP:
        p = omarchy_dir / cpp
        if not p.exists():
            continue
        for m in inc_re.finditer(p.read_text(errors="replace")):
            hdr = m.group(1)
            if not (omarchy_dir / hdr).exists():
                names.add(hdr[:-2])
    for name in sorted(names):
        if name == "kernel_names":
            (gen_dir / f"{name}.h").write_text(
                "#pragma once\n"
                '#include "mlx/backend/omarchy/compute.h"\n'
                "namespace mlx::core::omarchy {\n"
                'inline const char* compute_kernel_name(ComputeKernel) { return ""; }\n'
                "} // namespace mlx::core::omarchy\n"
            )
            continue
        (gen_dir / f"{name}.h").write_text(
            "#pragma once\n"
            "#include <cstddef>\n"
            "namespace mlx::core::omarchy::shaders {\n"
            f"alignas(4) inline constexpr unsigned char {name}[] = {{0x00, 0x00, 0x00, 0x00}};\n"
            f"inline constexpr size_t {name}_size = sizeof({name});\n"
            "} // namespace mlx::core::omarchy::shaders\n"
        )
    return len(names)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mlx-agx-dir", type=Path, required=True)
    ap.add_argument("--omarchy-dir", type=Path, required=True)
    ap.add_argument("--mlx-include", type=Path, required=True)
    ap.add_argument("--vulkan-include", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--cxx", default="c++")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument(
        "--sanitizers",
        choices=["none", "asan", "tsan"],
        default="none",
        help="Run overlay hook/scalar-copy unit tests under ASan/UBSan or TSan.",
    )
    args = ap.parse_args()

    src_omarchy = args.omarchy_dir / "overlay" / "mlx" / "backend" / "omarchy"
    if not src_omarchy.is_dir():
        print(f"ERROR: omarchy overlay dir not found: {src_omarchy}", file=sys.stderr)
        return 2
    if not (args.mlx_include / "mlx" / "array.h").is_file():
        print(f"ERROR: MLX headers not found under: {args.mlx_include}", file=sys.stderr)
        return 2
    if not (args.vulkan_include / "vulkan" / "vulkan.h").is_file():
        print(f"ERROR: vulkan/vulkan.h not found under: {args.vulkan_include}", file=sys.stderr)
        return 2

    if args.out_dir.exists():
        shutil.rmtree(args.out_dir)
    stage_omarchy = args.out_dir / "overlay" / "mlx" / "backend" / "omarchy"
    stage_omarchy.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src_omarchy, stage_omarchy)

    patch_file = args.mlx_agx_dir / "overlay" / "omarchy-mlx-v0.7.58-agx-hook.patch"
    res = subprocess.run(
        ["patch", "-d", str(args.out_dir), "-p1", "--fuzz=0"],
        input=patch_file.read_bytes(),
        capture_output=True,
    )
    if res.returncode != 0:
        sys.stderr.write(res.stdout.decode(errors="replace"))
        sys.stderr.write(res.stderr.decode(errors="replace"))
        print(f"ERROR: patch failed ({patch_file})", file=sys.stderr)
        return 3

    for src in (
        args.mlx_agx_dir / "overlay" / "agx_bridge_hook.h",
        args.mlx_agx_dir / "overlay" / "agx_bridge_hook.cpp",
        args.mlx_agx_dir / "mlx" / "mlx_agx_bridge_abi.h",
    ):
        shutil.copy2(src, stage_omarchy / src.name)

    gen_dir = args.out_dir / "gen_shaders"
    n_stubs = generate_shader_header_stubs(stage_omarchy, gen_dir)
    obj_dir = args.out_dir / "obj"
    obj_dir.mkdir(parents=True, exist_ok=True)

    def compile_one(cpp: str) -> tuple[str, int, str]:
        cmd = [
            args.cxx,
            "-std=c++20",
            "-O0",
            "-I" + str(args.out_dir / "overlay"),
            "-I" + str(gen_dir),
            "-isystem",
            str(args.mlx_include),
            "-isystem",
            str(args.vulkan_include),
        ]
        if cpp in STRICT_WERROR_CPP:
            cmd += ["-Wall"]
        cmd += [
            "-c",
            str(stage_omarchy / cpp),
            "-o",
            str(obj_dir / (cpp[:-4] + ".o")),
        ]
        p = subprocess.run(cmd, capture_output=True, text=True)
        return cpp, p.returncode, p.stdout + p.stderr

    failed = False
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as ex:
        for cpp, rc, out in ex.map(compile_one, TOUCHED_CPP):
            if rc != 0:
                failed = True
                print(f"[FAIL] {cpp} (rc={rc})", file=sys.stderr)
                sys.stderr.write(out)
            else:
                obj_sz = (obj_dir / (cpp[:-4] + ".o")).stat().st_size
                print(f"[OK]   {cpp} -> {obj_sz} B")

    if failed:
        return 1
    # Link just the hook paths exercised by the test. Unused MLX / Vulkan
    # operations need no implementation on the offline build machine.
    san_flags: list[str] = []
    san_env = dict(os.environ)
    if args.sanitizers == "asan":
        san_flags = [
            "-g",
            "-fsanitize=address,undefined",
            "-fno-sanitize-recover=all",
            "-fno-omit-frame-pointer",
        ]
        san_env["ASAN_OPTIONS"] = "detect_leaks=1:halt_on_error=1"
        san_env["UBSAN_OPTIONS"] = "halt_on_error=1"
    elif args.sanitizers == "tsan":
        san_flags = ["-g", "-fsanitize=thread", "-fno-omit-frame-pointer"]
        san_env["TSAN_OPTIONS"] = "halt_on_error=1"

    test = args.out_dir / f"test_hook_{args.sanitizers}"
    subprocess.run([
        args.cxx, "-std=c++20", "-O1", "-pthread", *san_flags,
        "-ffunction-sections", "-fdata-sections", "-Wl,--gc-sections",
        "-I" + str(args.out_dir / "overlay"), "-I" + str(gen_dir),
        "-isystem", str(args.mlx_include), "-isystem", str(args.vulkan_include),
        str(args.mlx_agx_dir / "overlay" / "test_hook.cpp"), "-ldl", "-o", str(test),
    ], check=True)
    subprocess.run([str(test)], check=True, timeout=30, env=san_env)
    test_scalar = args.out_dir / f"test_scalar_copy_{args.sanitizers}"
    subprocess.run([
        args.cxx, "-std=c++20", "-O1", "-pthread", *san_flags,
        "-ffunction-sections", "-fdata-sections", "-Wl,--gc-sections",
        "-I" + str(args.out_dir / "overlay"), "-I" + str(gen_dir),
        "-isystem", str(args.mlx_include), "-isystem", str(args.vulkan_include),
        str(args.mlx_agx_dir / "overlay" / "test_scalar_copy.cpp"),
        "-o", str(test_scalar),
    ], check=True)
    subprocess.run([str(test_scalar)], check=True, timeout=30, env=san_env)
    test_slicing = args.out_dir / f"test_slicing_sync_{args.sanitizers}"
    subprocess.run([
        args.cxx, "-std=c++20", "-O1", "-pthread", *san_flags,
        "-ffunction-sections", "-fdata-sections", "-Wl,--gc-sections",
        "-I" + str(args.out_dir / "overlay"), "-I" + str(gen_dir),
        "-isystem", str(args.mlx_include), "-isystem", str(args.vulkan_include),
        str(args.mlx_agx_dir / "overlay" / "test_slicing_sync.cpp"),
        "-o", str(test_slicing),
    ], check=True)
    subprocess.run([str(test_slicing)], check=True, timeout=30, env=san_env)
    test_unload = args.out_dir / f"test_unload_clear_cache_{args.sanitizers}"
    subprocess.run([
        args.cxx, "-std=c++20", "-O1", "-pthread", *san_flags,
        "-ffunction-sections", "-fdata-sections", "-Wl,--gc-sections",
        "-I" + str(args.out_dir / "overlay"), "-I" + str(gen_dir),
        "-isystem", str(args.mlx_include), "-isystem", str(args.vulkan_include),
        str(args.mlx_agx_dir / "overlay" / "test_unload_clear_cache.cpp"),
        "-o", str(test_unload),
    ], check=True)
    subprocess.run([str(test_unload)], check=True, timeout=30, env=san_env)
    test_fused = args.out_dir / f"test_fused_hooks_{args.sanitizers}"
    subprocess.run([
        args.cxx, "-std=c++20", "-O1", "-pthread", *san_flags,
        "-ffunction-sections", "-fdata-sections", "-Wl,--gc-sections",
        "-I" + str(args.out_dir / "overlay"), "-I" + str(gen_dir),
        "-isystem", str(args.mlx_include), "-isystem", str(args.vulkan_include),
        str(args.mlx_agx_dir / "overlay" / "test_fused_hooks.cpp"), "-ldl",
        "-o", str(test_fused),
    ], check=True)
    subprocess.run([str(test_fused)], check=True, timeout=30, env=san_env)
    print(
        f"PASS: patched and compiled all {len(TOUCHED_CPP)} overlay translation units "
        f"(+{n_stubs} shader header stubs, sanitizers={args.sanitizers})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
