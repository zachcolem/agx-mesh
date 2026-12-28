# SPDX-License-Identifier: MIT
"""Unit and integration tests for overlay/check_rpath.py."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

MLX_AGX_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(MLX_AGX_DIR / "overlay"))

import check_rpath as cr  # noqa: E402


def _cc() -> str:
    return os.environ.get("CC", shutil.which("cc") or "gcc")


def _compile_so(src: str, out: Path, extra_flags: list[str] | None = None) -> None:
    c_file = out.with_suffix(".c")
    c_file.write_text(src, encoding="utf-8")
    cmd = [_cc(), "-shared", "-fPIC", str(c_file), *(extra_flags or []), "-o", str(out)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"compile failed ({cmd}): {res.stderr}")


class CheckRpathTests(unittest.TestCase):
    def test_rejects_absolute_trailing_colon_mixed_and_relative_runpaths(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test_rpath_bad_") as td:
            d = Path(td)
            cases = [
                ("bad_abs.so", ["-Wl,-rpath,/home/private/mlx/lib"], "absolute path"),
                ("bad_colon.so", ["-Wl,-rpath,/home/private/mlx/lib:"], "empty path element"),
                ("bad_mixed.so", ["-Wl,-rpath,$ORIGIN:/usr/local/lib"], "absolute path"),
                ("bad_rel.so", ["-Wl,-rpath,./lib"], "non-$ORIGIN"),
            ]
            for name, flags, expect_substr in cases:
                so = d / name
                _compile_so("int f(void) { return 42; }\n", so, flags)
                info = cr.parse_elf_dynamic(so)
                errs = cr.validate_elf_rpath(info, role="group")
                self.assertTrue(errs, f"expected failure for {name}, got none (info={info})")
                self.assertTrue(
                    any(expect_substr in e for e in errs),
                    f"expected {expect_substr!r} in {errs}",
                )
                rc = cr.main(["--group", str(so)])
                self.assertNotEqual(rc, 0, f"CLI must fail on {name}")

    def test_libmlx_openblas_requires_origin_and_loads_without_ld_library_path(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test_rpath_blas_") as td:
            d = Path(td)
            blas = d / "libopenblas-test1234.so.0"
            _compile_so(
                "int blas_sym(void) { return 7; }\n",
                blas,
                ["-Wl,-soname,libopenblas-test1234.so.0"],
            )

            # 1. Missing $ORIGIN must fail BOTH static check and clean-HOME load test.
            bad_mlx = d / "libmlx_bad.so"
            _compile_so(
                "extern int blas_sym(void); int mlx_sym(void) { return blas_sym(); }\n",
                bad_mlx,
                [f"-L{d}", "-l:libopenblas-test1234.so.0"],
            )
            bad_errs = cr.validate_elf_rpath(cr.parse_elf_dynamic(bad_mlx), role="libmlx")
            self.assertTrue(
                any("requires $ORIGIN" in e for e in bad_errs),
                f"expected missing $ORIGIN error, got {bad_errs}",
            )
            with self.assertRaises(RuntimeError):
                cr.run_clean_load_test(
                    python_exe=sys.executable,
                    libmlx=bad_mlx,
                    libmlx_agx=None,
                    group_so=None,
                    mlx_pkg_dir=None,
                )

            # 2. Proper $ORIGIN must pass static check AND load with LD_LIBRARY_PATH unset
            #    from a different HOME directory.
            good_mlx = d / "libmlx_good.so"
            _compile_so(
                "extern int blas_sym(void); int mlx_sym(void) { return blas_sym(); }\n",
                good_mlx,
                [f"-L{d}", "-l:libopenblas-test1234.so.0", "-Wl,-rpath,$ORIGIN"],
            )
            rc = cr.main(["--libmlx", str(good_mlx), "--load-test"])
            self.assertEqual(rc, 0)

    def test_group_origin_rpath_loads_standalone_and_after_libmlx(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test_rpath_grp_") as td:
            d = Path(td)
            pkg = d / "pkg"
            lib_dir = pkg / "mlx/lib"
            bld_dir = d / "separate_build"
            lib_dir.mkdir(parents=True)
            bld_dir.mkdir(parents=True)

            blas = lib_dir / "libopenblas-test5678.so.0"
            _compile_so(
                "int blas_sym(void) { return 11; }\n",
                blas,
                ["-Wl,-soname,libopenblas-test5678.so.0"],
            )
            libmlx = lib_dir / "libmlx.so"
            _compile_so(
                "extern int blas_sym(void); int mlx_sym(void) { return blas_sym() + 1; }\n",
                libmlx,
                [
                    "-Wl,-soname,libmlx.so",
                    f"-L{lib_dir}",
                    "-l:libopenblas-test5678.so.0",
                    "-Wl,-rpath,$ORIGIN",
                ],
            )
            grp = bld_dir / "_mlx_agx_group.so"
            _compile_so(
                "extern int mlx_sym(void); int grp_sym(void) { return mlx_sym() + 2; }\n",
                grp,
                [
                    f"-L{lib_dir}",
                    "-Wl,-rpath,$ORIGIN:$ORIGIN/lib:$ORIGIN/mlx/lib",
                    "-lmlx",
                ],
            )
            # 1. Loaded from a separate build/ dir after libmlx.so (matching import mlx.core -> import _mlx_agx_group).
            rc = cr.main(["--libmlx", str(libmlx), "--group", str(grp), "--load-test"])
            self.assertEqual(rc, 0)

            # 2. Installed directly inside mlx/ (next to lib/libmlx.so) and loaded standalone via $ORIGIN/lib.
            grp_in_mlx = pkg / "mlx/_mlx_agx_group.so"
            shutil.copy2(grp, grp_in_mlx)
            rc2 = cr.main(["--group", str(grp_in_mlx), "--load-test"])
            self.assertEqual(rc2, 0)

    def test_built_mock_bridge_has_clean_rpath_and_loads_from_clean_home(self) -> None:
        mock_so = MLX_AGX_DIR / "build/libmlx-agx-mock.so"
        if not mock_so.is_file():
            self.skipTest(f"{mock_so} not built yet")
        rc = cr.main(["--libmlx-agx", str(mock_so), "--load-test"])
        self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
