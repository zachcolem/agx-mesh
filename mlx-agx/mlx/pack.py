#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Build the mlx-agx kernel pack offline with glslc and Mesa agx-spirv."""
import argparse
import os
import subprocess
import tempfile
from pathlib import Path


KERNELS = [
    # (pack_name, shader_file, defines, agx_spirv_flags)
    ("affine4_qmv_f32",        "affine4_qmv.comp", "DTYPE_F32 ROWS=4",              []),
    ("affine4_qmv_bf16",       "affine4_qmv.comp", "DTYPE_BF16 ROWS=4",             []),
    ("affine4_qmv_bf16_hoist", "affine4_qmv.comp", "DTYPE_BF16 ROWS=4 HOIST_1024",  []),
    ("affine4_qmv_f16",        "affine4_qmv.comp", "DTYPE_F16 ROWS=4",              []),
    ("affine4_qmv_bf16_r8",    "affine4_qmv.comp", "DTYPE_BF16 ROWS=8",             []),
    ("affine4_qmv_f16_r8",     "affine4_qmv.comp", "DTYPE_F16 ROWS=8",              []),
    ("affine4_gather_qmv_f32", "affine4_qmv.comp", "DTYPE_F32 ROWS=4 GATHER_QMM",   []),
    ("affine4_gather_qmv_bf16","affine4_qmv.comp", "DTYPE_BF16 ROWS=4 GATHER_QMM",  []),
    ("affine4_gather_qmv_f16", "affine4_qmv.comp", "DTYPE_F16 ROWS=4 GATHER_QMM",   []),
    ("affine4_gather_qmv_bf16_k256", "affine4_qmv.comp", "DTYPE_BF16 ROWS=4 GATHER_QMM HALF_K256", []),
    ("affine4_gather_qmv_f16_k256",  "affine4_qmv.comp", "DTYPE_F16 ROWS=4 GATHER_QMM HALF_K256",  []),
    ("comm_copy_words",     "comm_mlx.comp",    "COMM_COPY",                     ["--words"]),
    ("comm_copy_tx",        "comm_mlx.comp",    "COMM_COPY_TX",                  ["--words"]),
    ("comm_copy_raw",       "comm_mlx.comp",    "COMM_COPY_RAW",                 ["--words"]),
    ("comm_mark",           "comm_mlx.comp",    "COMM_MARK",                     ["--words"]),
    ("comm_wait",           "comm_mlx.comp",    "COMM_WAIT",                     ["--words"]),
    ("comm_add_f32",           "comm_mlx.comp",    "COMM_ADD DTYPE_F32",            ["--words"]),
    ("comm_add_bf16",          "comm_mlx.comp",    "COMM_ADD DTYPE_BF16",           ["--words"]),
    ("comm_add_f16",           "comm_mlx.comp",    "COMM_ADD DTYPE_F16",            ["--words"]),
    # Whole-layer decode residency kernels (RMSNorm, elemwise/SwiGLU, RoPE, streaming GQA SDPA)
    ("rms_norm_f32",           "rms_norm.comp",    "DTYPE_F32",                     []),
    ("rms_norm_bf16",          "rms_norm.comp",    "DTYPE_BF16",                    []),
    ("rms_norm_f16",           "rms_norm.comp",    "DTYPE_F16",                     []),
    ("rms_norm_d128_bf16",     "rms_norm.comp",    "DTYPE_BF16 DIM128_VEC4",        []),
    ("rms_norm_d128_f16",      "rms_norm.comp",    "DTYPE_F16 DIM128_VEC4",         []),
    ("rms_norm_vec4_bf16",     "rms_norm.comp",    "DTYPE_BF16 VEC4",               []),
    ("rms_norm_vec4_f16",      "rms_norm.comp",    "DTYPE_F16 VEC4",                []),
    ("elemwise_f32",           "elemwise.comp",    "DTYPE_F32",                     []),
    ("elemwise_bf16",          "elemwise.comp",    "DTYPE_BF16",                    []),
    ("elemwise_f16",           "elemwise.comp",    "DTYPE_F16",                     []),
    ("elemwise_vec4_bf16",     "elemwise.comp",    "DTYPE_BF16 VEC4",               []),
    ("elemwise_vec4_f16",      "elemwise.comp",    "DTYPE_F16 VEC4",                []),
    ("rope_f32",               "rope.comp",        "DTYPE_F32",                     []),
    ("rope_bf16",              "rope.comp",        "DTYPE_BF16",                    []),
    ("rope_f16",               "rope.comp",        "DTYPE_F16",                     []),
    ("sdpa_d128_f32",          "sdpa_decode.comp", "DTYPE_F32 HEAD_DIM=128",        []),
    ("sdpa_d128_bf16",         "sdpa_decode.comp", "DTYPE_BF16 HEAD_DIM=128",       []),
    ("sdpa_d128_f16",          "sdpa_decode.comp", "DTYPE_F16 HEAD_DIM=128",        []),
    ("sdpa_d128_p1_f32",       "sdpa_decode.comp", "DTYPE_F32 HEAD_DIM=128 SPLIT_PARTIAL", []),
    ("sdpa_d128_p1_bf16",      "sdpa_decode.comp", "DTYPE_BF16 HEAD_DIM=128 SPLIT_PARTIAL", []),
    ("sdpa_d128_p1_f16",       "sdpa_decode.comp", "DTYPE_F16 HEAD_DIM=128 SPLIT_PARTIAL", []),
    ("sdpa_d128_p1_gqa4_bf16", "sdpa_decode.comp", "DTYPE_BF16 HEAD_DIM=128 SPLIT_PARTIAL GQA_GROUP4", []),
    ("sdpa_d128_p1_gqa4_f16",  "sdpa_decode.comp", "DTYPE_F16 HEAD_DIM=128 SPLIT_PARTIAL GQA_GROUP4", []),
    ("sdpa_d128_merge_f32",    "sdpa_decode.comp", "DTYPE_F32 HEAD_DIM=128 SPLIT_MERGE", []),
    ("sdpa_d128_merge_bf16",   "sdpa_decode.comp", "DTYPE_BF16 HEAD_DIM=128 SPLIT_MERGE", []),
    ("sdpa_d128_merge_f16",    "sdpa_decode.comp", "DTYPE_F16 HEAD_DIM=128 SPLIT_MERGE", []),
    ("sdpa_d64_bf16",          "sdpa_decode.comp", "DTYPE_BF16 HEAD_DIM=64",        []),
    ("sdpa_d256_bf16",         "sdpa_decode.comp", "DTYPE_BF16 HEAD_DIM=256",       []),
    ("sdpa_d256_f16",          "sdpa_decode.comp", "DTYPE_F16 HEAD_DIM=256",        []),
    ("sdpa_d256_p1_bf16",      "sdpa_decode.comp", "DTYPE_BF16 HEAD_DIM=256 SPLIT_PARTIAL", []),
    ("sdpa_d256_p1_f16",       "sdpa_decode.comp", "DTYPE_F16 HEAD_DIM=256 SPLIT_PARTIAL", []),
    ("sdpa_d256_merge_bf16",   "sdpa_decode.comp", "DTYPE_BF16 HEAD_DIM=256 SPLIT_MERGE", []),
    ("sdpa_d256_merge_f16",    "sdpa_decode.comp", "DTYPE_F16 HEAD_DIM=256 SPLIT_MERGE", []),
    ("kv_append_u16",          "kv_append.comp",   "ELEM_U16",                      []),
    ("kv_append_u32",          "kv_append.comp",   "",                              []),
    # Generic 8-bit affine QMV + MoE/hybrid residency ops (Cast, CopyStrided, ReduceSum, Softmax, ArgPartition, GatherAxis, ConvDW1D)
    ("affine8_qmv_f32",        "affine8_qmv.comp", "DTYPE_F32 ROWS=4",              []),
    ("affine8_qmv_bf16",       "affine8_qmv.comp", "DTYPE_BF16 ROWS=4",             []),
    ("affine8_qmv_f16",        "affine8_qmv.comp", "DTYPE_F16 ROWS=4",              []),
    ("copy_strided_u16",       "cast_copy.comp",   "COPY_STRIDED_U16",              []),
    ("copy_strided_u32",       "cast_copy.comp",   "COPY_STRIDED_U32",              []),
    ("cast_f32_bf16",          "cast_copy.comp",   "SRC_F32 DST_BF16",              []),
    ("cast_bf16_f32",          "cast_copy.comp",   "SRC_BF16 DST_F32",              []),
    ("cast_f32_f16",           "cast_copy.comp",   "SRC_F32 DST_F16",               []),
    ("cast_f16_f32",           "cast_copy.comp",   "SRC_F16 DST_F32",               []),
    ("cast_bf16_f16",          "cast_copy.comp",   "SRC_BF16 DST_F16",              []),
    ("cast_f16_bf16",          "cast_copy.comp",   "SRC_F16 DST_BF16",              []),
    ("reduce_sum_row_f32",     "reduce_router.comp", "REDUCE_SUM_ROW DTYPE_F32",    []),
    ("reduce_sum_row_bf16",    "reduce_router.comp", "REDUCE_SUM_ROW DTYPE_BF16",   []),
    ("reduce_sum_row_f16",     "reduce_router.comp", "REDUCE_SUM_ROW DTYPE_F16",    []),
    ("reduce_sum_axis_f32",    "reduce_router.comp", "REDUCE_SUM_AXIS DTYPE_F32",   []),
    ("reduce_sum_axis_bf16",   "reduce_router.comp", "REDUCE_SUM_AXIS DTYPE_BF16",  []),
    ("reduce_sum_axis_f16",    "reduce_router.comp", "REDUCE_SUM_AXIS DTYPE_F16",   []),
    ("softmax_f32",            "reduce_router.comp", "SOFTMAX DTYPE_F32",           []),
    ("softmax_bf16",           "reduce_router.comp", "SOFTMAX DTYPE_BF16",          []),
    ("softmax_f16",            "reduce_router.comp", "SOFTMAX DTYPE_F16",           []),
    ("argpartition_f32",       "reduce_router.comp", "ARGPARTITION DTYPE_F32",      []),
    ("argpartition_bf16",      "reduce_router.comp", "ARGPARTITION DTYPE_BF16",     []),
    ("argpartition_f16",       "reduce_router.comp", "ARGPARTITION DTYPE_F16",      []),
    ("gather_axis_f32",        "reduce_router.comp", "GATHER_AXIS DTYPE_F32",       []),
    ("gather_axis_bf16",       "reduce_router.comp", "GATHER_AXIS DTYPE_BF16",      []),
    ("gather_axis_f16",        "reduce_router.comp", "GATHER_AXIS DTYPE_F16",       []),
    ("conv_dw1d_f32",          "reduce_router.comp", "CONV_DW1D DTYPE_F32",         []),
    ("conv_dw1d_bf16",         "reduce_router.comp", "CONV_DW1D DTYPE_BF16",        []),
    ("conv_dw1d_f16",          "reduce_router.comp", "CONV_DW1D DTYPE_F16",         []),
    ("gdn_raw_gates_bf16",     "gdn_decode.comp",    "GDN_RAW_GATES",               []),
    ("gdn_raw_gates_f32",      "gdn_decode.comp",    "GDN_RAW_GATES ALOG_F32",      []),
    ("gdn_decode_d128_bf16",   "gdn_decode.comp",    "GDN_DECODE_D128",             []),
    ("gdn_decode_d128_sbf16",  "gdn_decode.comp",    "GDN_DECODE_D128 STATE_BF16",  []),
]


def build(shader_dir: Path, compiler: Path, out_path: Path) -> None:
    cursor = 0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmpdir, open(out_path, "wb") as out:
        tmp = Path(tmpdir)
        for name, filename, defs, extra_flags in KERNELS:
            assert 0 < len(name) < 32
            spv = tmp / f"{name}.spv"
            cmd = [
                "glslc",
                "--target-env=vulkan1.2",
                "-O",
                *(f"-D{d}" for d in defs.split() if d),
                str(shader_dir / filename),
                "-o",
                str(spv),
            ]
            subprocess.run(cmd, check=True)
            env = dict(os.environ, BA_CODE_OFFSET=str(cursor))
            blob = subprocess.check_output([str(compiler), *extra_flags, str(spv)], env=env)
            code_size = int.from_bytes(blob[4:8], "little")
            assert code_size > 0, f"empty binary for {name}"
            print(f"{name:20s} code_size={code_size:5d} offset={cursor}", flush=True)
            cursor += (code_size + 127) & ~127
            out.write(name.encode().ljust(32, b"\0") + blob)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("compiler", type=Path, help="Path to agx-spirv binary")
    parser.add_argument("output", type=Path, help="Output pack binary path")
    parser.add_argument(
        "--shaders",
        type=Path,
        default=Path(__file__).resolve().parent / "shaders",
        help="Directory containing .comp shaders",
    )
    args = parser.parse_args()
    build(args.shaders, args.compiler, args.output)


if __name__ == "__main__":
    main()
