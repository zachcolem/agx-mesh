#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Verify ELF RPATH/RUNPATH hygiene and LD_LIBRARY_PATH-free loading for mlx-agx.

Publish gate checks:
  1. Rejects any absolute path, non-$ORIGIN relative path, or empty entry
     (e.g. trailing ':') in DT_RPATH / DT_RUNPATH across libmlx.so,
     libmlx-agx.so, and _mlx_agx_group*.so.
  2. When libmlx.so declares a vendored libopenblas*.so* DT_NEEDED (or when
     --require-origin is set), requires $ORIGIN in its DT_RUNPATH / DT_RPATH so
     the sibling BLAS library loads without LD_LIBRARY_PATH.
  3. Optional --load-test loads the libraries in a fresh subprocess with
     LD_LIBRARY_PATH and MLX_* unset and HOME/cwd pointed at an empty temporary
     directory different from the builder's HOME.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

ELF_MAGIC = b"\x7fELF"
ELFCLASS64 = 2
ELFDATA2LSB = 1
ELFDATA2MSB = 2

PT_LOAD = 1
PT_DYNAMIC = 2

DT_NULL = 0
DT_NEEDED = 1
DT_STRTAB = 5
DT_RPATH = 15
DT_RUNPATH = 29


@dataclass(frozen=True)
class ElfDynamicInfo:
    path: Path
    needed: tuple[str, ...]
    rpath: str | None
    runpath: str | None


def _vaddr_to_offset(loads: list[tuple[int, int, int]], vaddr: int) -> int:
    for p_vaddr, p_offset, p_filesz in loads:
        if p_vaddr <= vaddr < p_vaddr + p_filesz:
            return p_offset + (vaddr - p_vaddr)
    raise ValueError(f"virtual address 0x{vaddr:x} not mapped in PT_LOAD segments")


def _read_cstr(data: bytes, offset: int) -> str:
    end = data.find(b"\x00", offset)
    if end < 0:
        raise ValueError(f"unterminated string at file offset 0x{offset:x}")
    return data[offset:end].decode("utf-8", errors="surrogateescape")


def parse_elf_dynamic(path: Path) -> ElfDynamicInfo:
    """Parse DT_NEEDED, DT_RPATH, and DT_RUNPATH directly from an ELF64 binary."""
    data = path.read_bytes()
    if len(data) < 64 or data[:4] != ELF_MAGIC:
        raise ValueError(f"{path}: not an ELF binary")
    if data[4] != ELFCLASS64:
        raise ValueError(f"{path}: unsupported ELF class {data[4]} (expected ELF64)")
    if data[5] == ELFDATA2LSB:
        endian = "<"
    elif data[5] == ELFDATA2MSB:
        endian = ">"
    else:
        raise ValueError(f"{path}: unsupported ELF endianness {data[5]}")

    e_phoff = struct.unpack_from(f"{endian}Q", data, 32)[0]
    e_phentsize, e_phnum = struct.unpack_from(f"{endian}HH", data, 54)
    if e_phentsize < 56 or e_phoff + e_phentsize * e_phnum > len(data):
        raise ValueError(f"{path}: invalid program header table")

    loads: list[tuple[int, int, int]] = []
    dyn_off: int | None = None
    dyn_filesz = 0
    for i in range(e_phnum):
        off = e_phoff + i * e_phentsize
        p_type, _p_flags, p_offset, p_vaddr, _p_paddr, p_filesz = struct.unpack_from(
            f"{endian}IIQQQQ", data, off
        )
        if p_type == PT_LOAD and p_filesz > 0:
            loads.append((p_vaddr, p_offset, p_filesz))
        elif p_type == PT_DYNAMIC:
            dyn_off = p_offset
            dyn_filesz = p_filesz

    if dyn_off is None:
        return ElfDynamicInfo(path=path, needed=(), rpath=None, runpath=None)

    strtab_vaddr: int | None = None
    needed_idx: list[int] = []
    rpath_idx: int | None = None
    runpath_idx: int | None = None

    pos = dyn_off
    end = dyn_off + dyn_filesz
    while pos + 16 <= end:
        d_tag, d_val = struct.unpack_from(f"{endian}qQ", data, pos)
        pos += 16
        if d_tag == DT_NULL:
            break
        if d_tag == DT_STRTAB:
            strtab_vaddr = d_val
        elif d_tag == DT_NEEDED:
            needed_idx.append(d_val)
        elif d_tag == DT_RPATH:
            rpath_idx = d_val
        elif d_tag == DT_RUNPATH:
            runpath_idx = d_val

    if strtab_vaddr is None:
        return ElfDynamicInfo(path=path, needed=(), rpath=None, runpath=None)

    strtab_off = _vaddr_to_offset(loads, strtab_vaddr)
    needed = tuple(_read_cstr(data, strtab_off + idx) for idx in needed_idx)
    rpath = _read_cstr(data, strtab_off + rpath_idx) if rpath_idx is not None else None
    runpath = _read_cstr(data, strtab_off + runpath_idx) if runpath_idx is not None else None
    return ElfDynamicInfo(path=path, needed=needed, rpath=rpath, runpath=runpath)


def _is_origin_relative(entry: str) -> bool:
    return (
        entry in ("$ORIGIN", "${ORIGIN}")
        or entry.startswith("$ORIGIN/")
        or entry.startswith("${ORIGIN}/")
    )


def validate_elf_rpath(
    info: ElfDynamicInfo,
    *,
    role: str = "library",
    require_origin: bool = False,
) -> list[str]:
    """Return a list of violation strings (empty means PASS)."""
    errors: list[str] = []
    all_entries: list[str] = []

    for tag_name, raw in (("DT_RPATH", info.rpath), ("DT_RUNPATH", info.runpath)):
        if raw is None:
            continue
        if raw == "":
            errors.append(f"{info.path} ({role}): empty {tag_name} tag")
            continue
        entries = raw.split(":")
        for entry in entries:
            if entry == "":
                errors.append(
                    f"{info.path} ({role}): {tag_name}={raw!r} contains an empty path element (resolves CWD)"
                )
            elif entry.startswith("/"):
                errors.append(
                    f"{info.path} ({role}): {tag_name}={raw!r} contains absolute path {entry!r}"
                )
            elif not _is_origin_relative(entry):
                errors.append(
                    f"{info.path} ({role}): {tag_name}={raw!r} contains non-$ORIGIN entry {entry!r}"
                )
            else:
                all_entries.append(entry)

    needs_origin = require_origin or (
        role == "libmlx" and any(n.startswith("libopenblas") for n in info.needed)
    )
    if needs_origin and not any(e in ("$ORIGIN", "${ORIGIN}") for e in all_entries):
        errors.append(
            f"{info.path} ({role}): requires $ORIGIN in DT_RUNPATH/DT_RPATH "
            f"(needed={list(info.needed)}, rpath={info.rpath!r}, runpath={info.runpath!r})"
        )

    return errors


def run_clean_load_test(
    *,
    python_exe: str,
    libmlx: Path | None,
    libmlx_agx: Path | None,
    group_so: Path | None,
    mlx_pkg_dir: Path | None,
) -> None:
    """Load the artifacts in a clean subprocess with LD_LIBRARY_PATH unset and a fresh HOME."""
    script = r"""
import ctypes, importlib, os, sys
from pathlib import Path

assert "LD_LIBRARY_PATH" not in os.environ, f"LD_LIBRARY_PATH leaked: {os.environ['LD_LIBRARY_PATH']!r}"
assert os.environ["HOME"] == sys.argv[1], f"HOME mismatch: {os.environ['HOME']!r}"

mlx_pkg_dir = sys.argv[2]
libmlx = sys.argv[3]
libmlx_agx = sys.argv[4]
group_so = sys.argv[5]

if mlx_pkg_dir:
    sys.path.insert(0, mlx_pkg_dir)
    import mlx.core as mx
    mx_file = Path(mx.__file__).resolve()
    expected_root = Path(mlx_pkg_dir).resolve()
    if not str(mx_file).startswith(str(expected_root) + os.sep):
        raise SystemExit(f"mlx.core imported from unexpected path {mx_file} (expected under {expected_root})")
    val = float(mx.array([1.0]).item())
    if val != 1.0:
        raise SystemExit(f"unexpected mlx.core scalar value {val!r}")
    print(f"LOAD_OK mlx.core={mx_file}")
elif libmlx:
    ctypes.CDLL(libmlx, mode=ctypes.RTLD_LOCAL)
    print(f"LOAD_OK libmlx={libmlx}")

if libmlx_agx:
    h = ctypes.CDLL(libmlx_agx, mode=ctypes.RTLD_LOCAL)
    sym = getattr(h, "mlx_agx_bridge_v1", None)
    if sym is None:
        raise SystemExit(f"libmlx-agx missing mlx_agx_bridge_v1 symbol: {libmlx_agx}")
    print(f"LOAD_OK libmlx_agx={libmlx_agx}")

if group_so:
    gp = Path(group_so).resolve()
    if mlx_pkg_dir:
        sys.path.insert(0, str(gp.parent))
        mod = importlib.import_module("_mlx_agx_group")
        if Path(mod.__file__).resolve() != gp:
            raise SystemExit(f"_mlx_agx_group imported from {mod.__file__}, expected {gp}")
        print(f"LOAD_OK group_import={mod.__file__}")
    else:
        ctypes.CDLL(str(gp), mode=ctypes.RTLD_LOCAL)
        print(f"LOAD_OK group_cdll={gp}")
"""
    with tempfile.TemporaryDirectory(prefix="mlx_agx_clean_home_") as tmp_home:
        if os.path.realpath(tmp_home) == os.path.realpath(os.environ.get("HOME", "")):
            raise RuntimeError("clean HOME unexpectedly equals builder HOME")
        env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("LD_LIBRARY_PATH", "LD_PRELOAD", "PYTHONPATH")
            and not k.startswith("MLX_")
        }
        env["HOME"] = tmp_home
        cmd = [
            python_exe,
            "-I",
            "-c",
            script,
            tmp_home,
            str(mlx_pkg_dir.resolve()) if mlx_pkg_dir else "",
            str(libmlx.resolve()) if libmlx else "",
            str(libmlx_agx.resolve()) if libmlx_agx else "",
            str(group_so.resolve()) if group_so else "",
        ]
        # Note: -I isolates user site-packages while keeping venv site-packages;
        # avoid -I if running inside a venv where site.py relies on sys.prefix.
        cmd.remove("-I")
        res = subprocess.run(
            cmd,
            cwd=tmp_home,
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
        )
        if res.stdout:
            sys.stdout.write(res.stdout)
        if res.returncode != 0:
            if res.stderr:
                sys.stderr.write(res.stderr)
            raise RuntimeError(
                f"clean-HOME load test failed (rc={res.returncode}) with LD_LIBRARY_PATH unset"
            )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--libmlx", type=Path, help="Path to libmlx.so")
    ap.add_argument("--libmlx-agx", type=Path, help="Path to libmlx-agx.so (or mock)")
    ap.add_argument("--group", type=Path, help="Path to _mlx_agx_group*.so")
    ap.add_argument(
        "--mlx-pkg-dir",
        type=Path,
        help="Parent directory containing mlx/ package for --load-test",
    )
    ap.add_argument(
        "--require-origin",
        action="store_true",
        help="Require $ORIGIN in --libmlx even if libopenblas is not in DT_NEEDED",
    )
    ap.add_argument(
        "--load-test",
        action="store_true",
        help="Load specified artifacts in a subprocess with LD_LIBRARY_PATH unset and a fresh HOME",
    )
    ap.add_argument("--python", default=sys.executable, help="Python executable for --load-test")
    ap.add_argument("extra", nargs="*", type=Path, help="Additional ELF shared libraries to check")
    args = ap.parse_args(argv)

    targets: list[tuple[str, Path]] = []
    if args.libmlx:
        targets.append(("libmlx", args.libmlx))
    if args.libmlx_agx:
        targets.append(("libmlx-agx", args.libmlx_agx))
    if args.group:
        targets.append(("group", args.group))
    for p in args.extra:
        targets.append(("extra", p))

    if not targets:
        ap.error("specify at least one of --libmlx, --libmlx-agx, --group, or extra paths")

    all_errors: list[str] = []
    for role, path in targets:
        if not path.is_file():
            all_errors.append(f"{path} ({role}): file not found")
            continue
        try:
            info = parse_elf_dynamic(path)
        except Exception as exc:
            all_errors.append(f"{path} ({role}): ELF parse error: {exc}")
            continue
        errs = validate_elf_rpath(
            info,
            role=role,
            require_origin=(args.require_origin and role == "libmlx"),
        )
        if errs:
            all_errors.extend(errs)
        else:
            print(
                f"RPATH_OK role={role} path={path} "
                f"rpath={info.rpath!r} runpath={info.runpath!r} needed={len(info.needed)}"
            )

    if all_errors:
        for err in all_errors:
            print(f"RPATH_FAIL: {err}", file=sys.stderr)
        return 1

    if args.load_test:
        try:
            run_clean_load_test(
                python_exe=args.python,
                libmlx=args.libmlx,
                libmlx_agx=args.libmlx_agx,
                group_so=args.group,
                mlx_pkg_dir=args.mlx_pkg_dir,
            )
        except Exception as exc:
            print(f"LOAD_FAIL: {exc}", file=sys.stderr)
            return 1

    print(f"CHECK_RPATH_PASS checked={len(targets)} load_test={int(args.load_test)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
