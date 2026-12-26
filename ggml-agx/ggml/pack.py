#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Build the kernel pack offline with the selected shader compiler. No Vulkan SDK or target GPU required."""
import argparse
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path


def build(root, out, compiler):
    # Mirror e922afc ggml-vulkan's f32 subgroup-no-shmem variants. Leave
    # shader files in the llama.cpp checkout untouched.
    cursor = 0
    g13 = agx3 = None
    # GGML_AGX_PACK_BASE=<pack>: start from an existing pack and append only the kernels it does not hold yet.
    # The output then begins with the base pack byte for byte, so a pack whose build switches are not at hand
    # can be extended without changing any kernel that was gated with it. G13S record layout only
    # (32-byte name, 156-byte ba_kernel header, code).
    have = set()
    base_pack = os.environ.get("GGML_AGX_PACK_BASE")
    if base_pack:
        data = Path(base_pack).read_bytes()
        at = 0
        base_magic = None
        while at < len(data):
            name = data[at:at + 32].split(b"\0")[0].decode()
            magic = int.from_bytes(data[at + 32:at + 36], "little")
            size = int.from_bytes(data[at + 36:at + 40], "little")
            if base_magic is None:
                base_magic = magic
            assert name and magic in (0x1300ab01, 0x1400ab01) and magic == base_magic and size, f"unexpected record at {at}"
            have.add(name)
            cursor += (size + 127) & ~127
            at += 32 + 156 + size
        assert at == len(data)
        g13 = base_magic == 0x1300ab01
        agx3 = False
        out.write(data)
    def add(name, filename, defs="", spec=()):
        nonlocal cursor, g13, agx3
        if name in have:
            return
        print(name, flush=True)
        spv = root / "tmp.spv"
        subprocess.run(["glslc", "--target-env=vulkan1.2", "-O", *("-D"+d for d in defs.split()),
                        str(root / filename), "-o", str(spv)], check=True)
        flags = [] if name.startswith(("mv_", "tile_", "id_", "paired256", "mmr_", "attn128_batch", "split128_batch", "dqg_")) else ["--views"]
        if name in ("ffn_gate_up_glu_q4k", "ffn_gate_up_glu_q4k_r4", "gdn128_direct") or name.startswith("q36_"):
            flags = []
        # Doorbells must be coherent words. Generic half-aligned views
        # would turn control loads and stores into pairs of halfwords.
        if name.startswith("comm_"):
            flags = ["--words"]
        blob = subprocess.check_output([compiler, *flags, spv, *map(str, spec)],
                                       env=dict(os.environ, BA_CODE_OFFSET=str(cursor)))
        # Use the actual compiler target from abi.h, independent of path.
        if agx3 is None:
            magic = int.from_bytes(blob[:4], "little")
            g13 = magic == 0x1300ab01
            agx3 = magic in (0x1500ab01, 0x1600ab01)
        # AGX3 loaders embed the shader VA. Mirror ba_upload's code alignment.
        cursor += (int.from_bytes(blob[4:8], "little") + 127) & ~127
        assert 0 < len(name) < 32
        out.write(name.encode().ljust(32, b"\0") + blob)

    # ggml-vulkan records one indexed matvec per token. Flatten the token
    # and expert into y instead. The two per-token offsets in its push block
    # now carry the expert count and the ID row stride. Do this only in the
    # private shader copy and reject unexpected upstream changes.
    base = root / "mul_mat_vec_base.glsl"
    text = base.read_text()
    for old, new, count in (
        ("const uint expert_i0 = gl_WorkGroupID.y;",
         "const uint expert_i0 = gl_WorkGroupID.y % p.nei0;\n"
         "    const uint token = gl_WorkGroupID.y / p.nei0;", 1),
        ("p.ids_row_offset + expert_i0", "token * p.ids_row_offset + expert_i0", 1),
        ("expert_skip = expert == -1;", "expert_skip = uint(expert) >= p.expert_i1;", 1),
        ("p.expert_i1 * p.batch_stride", "token * p.batch_stride", 2),
    ):
        if text.count(old) != count:
            raise ValueError(f"unexpected upstream shader layout near {old}")
        text = text.replace(old, new)
    # ggml normally issues a separate dispatch for each tile of columns.
    # Give each workgroup in Y a disjoint tile, using the same inner loops.
    expr = "gl_WorkGroupID.y + p.base_work_group_y"
    if text.count(expr) != 1:
        raise ValueError("unexpected dense batch indexing")
    text = text.replace(expr, "DENSE_COLS * gl_WorkGroupID.y + p.base_work_group_y")
    base.write_text(text)

    # Mirror the zero-fill policy of tensor.comp for invalid row IDs.
    # Cast to uint in the original shader catches negative IDs as well.
    rows = root / "get_rows_quant.comp"
    text = rows.read_text()
    first = "vec2 v = dequantize(ib, iqs, 0);"
    last = "v = v * dm.x + dm.y;"
    if text.count(first) != 1 or text.count(last) != 1:
        raise ValueError("unexpected quantized row gather layout")
    text = text.replace(first, "vec2 v = vec2(0); if (i01 < p.ne01) { v = dequantize(ib, iqs, 0);")
    rows.write_text(text.replace(last, last + " }"))

    common = "FLOAT_TYPE=float FLOAT_TYPEV2=vec2"
    mv = common + " DENSE_COLS=1 B_TYPE=float B_TYPEV2=vec2 B_TYPEV4=vec4 D_TYPE=float USE_SUBGROUP_ADD_NO_SHMEM=1"
    for ty in ("q4_k", "q5_k", "q6_k", "q8_0", "q4_0", "f32", "f16", "bf16"):
        fmt = " DATA_A_" + ty.upper() + "=1"
        kquant = ty.endswith("_k")
        src = "mul_mat_vec" + ("_"+ty if kquant else "") + ".comp"
        spec = (32, 2 if kquant else 1, 1)
        add("mv_"+ty, src, mv+fmt, spec)
        add("id_"+ty, src, mv+fmt+" MUL_MAT_ID=1", spec)
        if ty in ("q4_k", "q6_k", "q8_0", "f32"):
            add("tile_"+ty, src, mv.replace("DENSE_COLS=1", "DENSE_COLS=4")+fmt, (32, 1, 4))
        if ty.startswith("q"):
            add("rows_"+ty, "get_rows_quant.comp", common+fmt+" B_TYPE=int D_TYPE=float TEMP_TYPE=FLOAT_TYPE")
    add("rows_iq4_nl", "get_rows_quant.comp", common+" DATA_A_IQ4_NL=1 B_TYPE=int D_TYPE=float TEMP_TYPE=FLOAT_TYPE")
    # ggml-vulkan matmul_quant_f32_cm1: 4 full subgroups, each
    # computing 32 x 16 with FP16 inputs and FP32 accumulators.
    mm = ("ACC_TYPE=float ACC_TYPEV2=vec2 ACC_TYPE_VEC4=vec4 "
          "B_TYPE=mat2x4 B_TYPEV4=vec4 B_TYPE_SCALAR=float COOPMAT=1 "
          "D_TYPE=float FLOAT16=1 FLOAT_TYPE=float16_t FLOAT_TYPEV2=f16vec2 "
          "FLOAT_TYPEV4=f16vec4 FLOAT_TYPEV8=f16mat2x4 LOAD_VEC_B=8 MULMAT_QUANT=1")
    for ty, enum_id in (("q4_k", 12), ("q6_k", 14), ("q8_0", 8)):
        add("mm_"+ty, "mul_mm.comp", mm,
            (128, 64, 32, 32, 32, 16, 1, 8, 8, 8, 32, 1, enum_id, 8, 0, 0))
    # Dense prefill. Redirect padded input rows to row zero of their
    # own tile. Upstream already bounds the destination fragment stores.
    # Keep the existing aligned and indexed shader sources unchanged.
    src = (root / "mul_mm.comp").read_text()
    for buf, tile, group, size in (("a", "BM", "ir", "M"), ("b", "BN", "ic", "N")):
        load = f"load_{buf}_to_shmem(pos_{buf}, loadr_{buf}, loadc_{buf} + l, {group} * {tile} + loadc_{buf} + l,"
        if src.count(load) != 1:
            raise ValueError("unexpected dense input addressing")
        pos = (f"pos_{buf} - ({group} * {tile} + loadc_{buf} + l >= p.{size} ? "
               f"(loadc_{buf} + l) * (p.stride_{buf} / LOAD_VEC_{buf.upper()}_EFF) : 0u)")
        src = src.replace(load, load.replace(f"pos_{buf}", pos))
    src = src.replace('#include "types.glsl"', """#include "types.glsl"
#ifdef DATA_A_BF16
float dense_input(float v) { return v; }
float dense_input(uint16_t v) { return bf16_to_fp32(uint(v)); }
vec4 dense_input(u16vec4 v) { return bf16_to_fp32(uvec4(v)); }
#endif""")
    (root / "dense.comp").write_text(src)
    for ty, enum_id in (("q5_k", 13), ("q8_0", 8)):
        add("dense_"+ty, "dense.comp", mm,
            (128, 64, 32, 32, 32, 16, 1, 8, 8, 8, 32, 1, enum_id, 8, 0, 0))
    # Scalar FMA tiles keep both inputs and accumulators in FP32. BF16
    # conversion applies only to the weight loads, never to F32 activations.
    fp = ("ACC_TYPE=float ACC_TYPEV2=vec2 ACC_TYPE_VEC4=vec4 "
          "B_TYPE=vec4 B_TYPEV4=vec4 B_TYPE_SCALAR=float D_TYPE=float "
          "FLOAT_TYPE=float FLOAT_TYPEV2=vec2 FLOAT_TYPEV4=vec4 FLOAT_TYPEV8=mat2x4 "
          "LOAD_VEC_A=4 LOAD_VEC_B=4")
    for ty in ("f32", "bf16"):
        defs = " DATA_A_" + ty.upper() + "=1"
        if ty == "bf16":
            defs += " TO_FLOAT_TYPE=dense_input"
        add("dense_"+ty, "dense.comp", fp+defs,
            (128, 64, 32, 32, 32, 16, 1, 4, 4, 1, 32, 1))
    # Indexed cooperative matmul. Only edit the temporary shader copies
    # after compiling the dense entry points. The count shader flattens
    # eight slots per token and zeros every out-of-range routing ID.
    def specialize(file, changes):
        path = root / file
        text = path.read_text()
        for old, new, count in changes:
            if text.count(old) != count:
                raise ValueError(f"unexpected {file} version at {old}")
            text = text.replace(old, new)
        path.write_text(text)

    specialize("count_experts.comp", [
        ("fastdiv(idx, p.ne00mp, p.ne00L)", "idx / 8u", 3),
        ("int(data_a[p.a_offset + i01 * p.nb01 + i00 * p.nb00]) == -1",
         "data_a[p.a_offset + i01 * p.nb01 + i00 * p.nb00] >= p.n_experts", 1),
        ("int(id) == -1", "id >= p.n_experts", 1),
    ])
    add("prep8", "count_experts.comp", "USE_SUBGROUPS=1")
    # Z is always one. A continue masks the same monotonically increasing
    # tail rows as break and lets Asahi unroll the fragment stores.
    specialize("mul_mm.comp", [
        ("gl_WorkGroupID.y + gl_WorkGroupID.z * gl_NumWorkGroups.y", "gl_WorkGroupID.y", 1),
        ("if (row_i >= _ne1) break;", "if (row_i >= _ne1) continue;", 2),
    ])
    for ty, enum_id in (("q4_k", 12), ("q5_k", 13), ("q6_k", 14)):
        add("id_mm_"+ty, "mul_mm.comp", mm+" MUL_MAT_ID=1 MUL_MAT_ID_USE_SUBGROUPS=1",
            (128, 64, 32, 32, 32, 16, 1, 8, 8, 8, 32, 1, enum_id, 8, 0, 0))
    # Kept for GGML_AGX_ID_MM_Q8 at the end: later switches may rewrite mul_mm.comp again.
    shutil.copyfile(root / "mul_mm.comp", root / "mul_mm_id.comp")
    for prefix, mode in (("pre", "gated"), ("post", "comb")):
        src = "dsv4_hc_" + prefix + ".comp"
        add("hc_" + prefix, src, spec=(256, 0))
        add("hc_" + prefix + "_" + mode, src, spec=(256, 1))
    for mode in ("norm", "neox", "multi"):
        add("rope_"+mode, "rope_"+mode+".comp", "A_TYPE=float ROPE_D_TYPE=float")
    for file in ("tensor.comp", "attention.comp", "selection.comp", "top.comp", "rms.comp", "expert.comp", "q8.comp"):
        shutil.copyfile(Path(__file__).with_name(file), root / file)
    # One half-subgroup per K block. Each target chooses a tile at dispatch.
    for bits, widths in ((4, (2048,)), (5, (256, 512, 2048)), (6, (256, 512))):
        for k in widths:
            for rows in {256: (2, 8), 512: (2, 4), 2048: (1, 2)}[k]:
                add(f"id_q{bits}_k_{k}_p{rows}", "expert.comp",
                    f"BITS={bits} BLOCKS={k // 256} ROWS={rows}")
            # A 32-lane ballot covers up to four sets of eight selections.
            rows = 2 if k == 256 else 1
            add(f"id_q{bits}_k_{k}_group", "expert.comp",
                f"BITS={bits} BLOCKS={k // 256} ROWS={rows} GROUPED=1 COLS=4")
            for rows in {256: (2, 8), 512: (2, 4), 2048: (1, 2)}[k]:
                add(f"id_q{bits}_k_{k}_b{rows}", "expert.comp",
                    f"BITS={bits} BLOCKS={k // 256} ROWS={rows} BATCH=1")
    # Q8_0 tiles consume a whole 256 weights per iteration and lane group.
    for rows, unroll in ((2, 1), (4, 2)):
        add(f"mv_q8_0_tile4_{rows}", "q8.comp", f"COLS=4 ROWS={rows} UNROLL={unroll}")
    for cols in range(1, 5):
        add(f"mv_q6_k_2048_c{cols}", "expert.comp",
            f"BITS=6 BLOCKS=8 ROWS=2 DENSE=1 COLS={cols}")
    # The FP16 bit-insertion variant exceeds G16S register capacity at
    # 4 x 4. Both forms decode exactly before the FP32 dot product.
    r4 = "BITS=6 BLOCKS=8 ROWS=4 DENSE=1"
    add("mv_q6_k_2048_c4_r4", "expert.comp", r4 + " COLS=4" + (" BYTE_UNPACK=1" if agx3 else ""))
    if not agx3:
        add("mv_q6_k_2048_c1_r4", "expert.comp", r4 + " COLS=1")
    # Small dense Q5_K batches reuse the same weights across columns.
    # K=256 uses two rows per subgroup, larger K loops over pairs of blocks.
    for cols in (1, 4):
        defs = f"BITS=5 DENSE=1 BATCH=1 COLS={cols}"
        add(f"mv_q5_k_short_c{cols}", "expert.comp", defs + " BLOCKS=1 ROWS=2")
        for rows in ((1, 4) if cols == 1 else (1, 2)):
            add(f"mv_q5_k_r{rows}_c{cols}", "expert.comp",
                defs + f" BLOCKS=2 VARIABLE_BLOCKS=1 ROWS={rows}")
    # L4 width-1 draft ablations/variants: GGML_AGX_DRAFTV="tag:DEF,DEF ..."
    # Selected at runtime with GGML_AGX_DRAFTV_SEL=<tag> (backend.cpp).
    for entry in os.environ.get("GGML_AGX_DRAFTV", "").split():
        tag, _, defs = entry.partition(":")
        extra = (" " + " ".join(d if "=" in d else d + "=1" for d in defs.split(",") if d)) if defs else ""
        add(f"mv_q5_k_short_c1_{tag}", "expert.comp", "BITS=5 DENSE=1 BATCH=1 COLS=1 BLOCKS=1 ROWS=2" + extra)
        add(f"mv_q5_k_r1_c1_{tag}", "expert.comp", "BITS=5 DENSE=1 BATCH=1 COLS=1 BLOCKS=2 VARIABLE_BLOCKS=1 ROWS=1" + extra)
        add(f"mv_q5_k_r4_c1_{tag}", "expert.comp", "BITS=5 DENSE=1 BATCH=1 COLS=1 BLOCKS=2 VARIABLE_BLOCKS=1 ROWS=4" + extra)
        add(f"mv_q5_k_r2_c4_{tag}", "expert.comp", "BITS=5 DENSE=1 BATCH=1 COLS=4 BLOCKS=2 VARIABLE_BLOCKS=1 ROWS=2" + extra)
        add(f"id_q5_k_2048_p1_{tag}", "expert.comp", "BITS=5 BLOCKS=8 ROWS=1" + extra)
        pdown = 2 if agx3 else 8
        add(f"id_q5_k_256_p{pdown}_{tag}", "expert.comp", f"BITS=5 BLOCKS=1 ROWS={pdown}" + extra)
        add(f"mv_q6_k_2048_c1_{tag}", "expert.comp", "BITS=6 BLOCKS=8 ROWS=2 DENSE=1 COLS=1" + extra)
        add(f"mv_q6_k_2048_c1_r4_{tag}", "expert.comp", "BITS=6 BLOCKS=8 ROWS=4 DENSE=1 COLS=1" + extra)
    # Whole-row expert kernels retain ggml's routing and reduction code.
    # Folding K removes the general row-group branches on narrow experts.
    for ty, widths in (("q4_k", (256, 512, 2048)), ("q5_k", (256, 2048)), ("q6_k", (256,))):
        src = (root / f"mul_mat_vec_{ty}.comp").read_text()
        if src.count("void main()") != 1 or src.count("p.ncols") != 1:
            raise ValueError(f"unexpected {ty} entry point")
        src = src.split("void main()")[0].replace("p.ncols", "K")
        (root / "fixed.comp").write_text(src + "void main() { compute_outputs(gl_WorkGroupID.x*NUM_ROWS, NUM_ROWS); }")
        for k in widths:
            rows = 2 if (ty, k) == ("q4_k", 2048) else 4
            add(f"id_{ty}_{k}_{rows}", "fixed.comp", mv + f" DATA_A_{ty.upper()}=1 MUL_MAT_ID=1 K={k}u",
                (32, rows, 1))
    # Decode matvecs with no partial rows. Specializing the width removes
    # tail arithmetic inside the upstream Q8_0 dequantization loop.
    dense = (root / "mul_mat_vec.comp").read_text()
    if dense.count("void main()") != 1 or dense.count("p.ncols") != 14:
        raise ValueError("unexpected dense matvec entry point")
    dense = dense.split("void main()")[0].replace("p.ncols", "K")
    (root / "dense8.comp").write_text(dense + "void main() { compute_outputs(gl_WorkGroupID.x*NUM_ROWS, NUM_ROWS); }")
    for k, rows in ((256, 4), (512, 4), (2048, 1), (2048, 2)):
        add(f"mv_q8_0_{k}_{rows}", "dense8.comp", mv + f" DATA_A_Q8_0=1 K={k}u", (32, rows, 1))
    # Two rows per subgroup amortize the activation loads. Keep K
    # dynamic for long rows to avoid excessive unrolling in the compiler.
    for cols in (2, 3, 4):
        defs = mv.replace("DENSE_COLS=1", f"DENSE_COLS={cols}") + " DATA_A_Q8_0=1"
        add(f"mv_q8_0_c{cols}", "mul_mat_vec.comp", defs, (32, 2, cols))
        for k in (256, 512):
            add(f"mv_q8_0_{k}_c{cols}", "dense8.comp", defs + f" K={k}u", (32, 2, cols))
    # Halve the indexer tile size, preserving the upstream lane mapping
    # and FP32 dot products within the 32 KiB G13S shared-memory limit.
    li = root / "lightning_indexer.comp"
    text = li.read_text()
    for old, new in (("#define WG_SIZE   256", "#define WG_SIZE   128"),
                     ("#define BK        64", "#define BK        32")):
        if text.count(old) != 1:
            raise ValueError("unexpected lightning indexer layout")
        text = text.replace(old, new)
    li.write_text(text)
    for name, code, size in (("f32", 0, 16), ("f16", 1, 2)):
        add("index_" + name, li.name, "DATA_A_IQ4_NL=1 FLOAT_TYPE=float FLOAT_TYPEV4=vec4", (code, size))
    for name, ty in (("f16", "uint16_t"), ("f32", "uint")):
        add("mask_" + name, "top_k_mask.comp", "MASK_TYPE=" + ty, (256,))
    add("selection", "selection.comp")
    add("top", "top.comp")
    add("pad_rows", "tensor.comp", "LINEAR=1 PAD_ROWS=1 A_TYPE=float B_TYPE=float D_TYPE=float")
    add("get_rows_i", "tensor.comp", "GET_ROWS=1 A_TYPE=uint B_TYPE=uint D_TYPE=uint")
    add("rms2048", "rms.comp")
    add("get_rows_h", "tensor.comp", "GET_ROWS=1 A_TYPE=float16_t B_TYPE=uint D_TYPE=float")
    add("fill_h", "tensor.comp", "FILL=1 A_TYPE=float16_t B_TYPE=uint D_TYPE=float16_t")
    for name, ty in (("f", "float"), ("h", "float16_t")):
        add("dw_"+name, "tensor.comp", "DW=1 A_TYPE="+ty+" B_TYPE=float D_TYPE=float")
    add("sum8", "tensor.comp", "SUM8=1 LINEAR=1 A_TYPE=float B_TYPE=float D_TYPE=float")
    for op in ("copy","element"):
        add("linear_"+op, "tensor.comp", f"{op.upper()}=1 LINEAR=1 A_TYPE=float B_TYPE=float D_TYPE=float")
    for op in ("element", "reduce", "concat", "conv", "sort", "get_rows"):
        b = "uint" if op == "get_rows" else "float"
        d = "int" if op == "sort" else "float"
        add(op, "tensor.comp", f"{op.upper()}=1 A_TYPE=float B_TYPE={b} D_TYPE={d}")
    for a, a_type in (("f", "float"), ("h", "float16_t")):
        for d, d_type in (("f", "float"), ("h", "float16_t")):
            types = f"A_TYPE={a_type} B_TYPE=uint D_TYPE={d_type}"
            add("copy_"+a+d, "tensor.comp", "COPY=1 "+types)
            add("set_"+a+d, "tensor.comp", "SET_ROWS=1 "+types)
    for n in (64, 128, 256):
        add("attn"+str(n), "attention.comp", f"HEAD={n}")
        add("split"+str(n), "attention.comp", f"HEAD={n} SPLIT=1")
        add("merge"+str(n), "attention.comp", f"HEAD={n} MERGE=1")
    shutil.copyfile(Path(__file__).with_name("paired.comp"), root / "paired.comp")
    add("paired256", "paired.comp")
    # GDN with speculative rollback has eleven buffers. Keep the eight
    # descriptor ABI by passing the three contiguous pending arrays as
    # buffer references in place of their nine redundant strides.
    gdn = (root / "gated_delta_net.comp").read_text()
    gdn = gdn.replace("#version 450", """#version 450
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_buffer_reference_uvec2 : require""")
    first = gdn.index("    uint spk1,")
    last = gdn.index("};", first)
    gdn = gdn[:first] + "    uvec2 pk, pv, pgb;\n" + gdn[last:]
    first = gdn.index("layout(binding = 7)")
    last = gdn.index("readonly buffer NRepBuf", first)
    gdn = gdn[:first] + """layout(buffer_reference, std430, buffer_reference_align=4) readonly buffer Pending {
    float data[];
};
#define data_pk Pending(pk).data
#define data_pv Pending(pv).data
#define data_pgb Pending(pgb).data
layout(binding = 7) """ + gdn[last:]
    gdn = gdn.replace("void main() {", """void main() {
    const uint spk1 = S_V, spk2 = S_V * neq1, spk3 = spk2 * n_pend;
    const uint spv1 = S_V, spv2 = S_V * H, spv3 = spv2 * n_pend;
    const uint spg1 = 1, spg2 = H, spg3 = H * 2 * n_pend;""")
    (root / "pending.comp").write_text(gdn)
    for n in (128, 64, 32):
        add("replay"+str(n), "pending.comp", common+" USE_SUBGROUP_ADD=1", (n, 0, 32, 32, 0, 1))
        add("gdn"+str(n), "gated_delta_net.comp", common+" USE_SUBGROUP_ADD=1", (n, 0, 32, 32, 0, 0))


    if os.environ.get("GGML_AGX_COMM") == "1":
        from comm_pack import build as build_comm
        build_comm(root, add)


    # Keep every existing code offset stable, including the comm kernels.
    if not agx3:
        add("mv_q8_0_verify_256", "q8.comp", "Q8_K=256 ROWS=4 COLS=4 UNROLL=1")
        for k in (512, 2048):
            add(f"mv_q8_0_verify_{k}", "q8.comp", f"Q8_K={k} ROWS=4 COLS=4 UNROLL=2 Q8_BIAS=1")
        add("mv_q8_0_verify_8192", "q8.comp", "Q8_K=8192 ROWS=2 COLS=2 UNROLL=4 Q8_SHIFT=1")
        add("rms2048_mul", "rms.comp", "SCALE_ROWS=1")
        # Experiments: GGML_AGX_Q8V="tag:K:ROWS:COLS:UNROLL[:DEF,DEF...] ..." adds mv_q8_0_verify_<K>_<tag>,
        # selected at run time with GGML_AGX_Q8V_SEL (backend.cpp). ABL_* defines are timing-only ablations.
        for entry in os.environ.get("GGML_AGX_Q8V", "").split():
            f = entry.split(":")
            extra = " ".join(d if "=" in d else d + "=1" for d in f[5].split(",")) if len(f) > 5 and f[5] else ""
            add(f"mv_q8_0_verify_{f[1]}_{f[0]}", "q8.comp",
                f"Q8_K={f[1]} ROWS={f[2]} COLS={f[3]} UNROLL={f[4]} {extra}".strip())
        add("mv_q8_0_pair_256", "q8.comp", "Q8_PAIR=1 Q8_K=2048 ROWS=2 COLS=4 UNROLL=1")
        add("mv_q8_0_pair_512", "q8.comp", "Q8_PAIR=1 Q8_K=2048 ROWS=4 COLS=4 UNROLL=1 Q8_BIAS=1")
        pair = "BATCH=1 PAIR_W4=1 COLS=2"
        add("id_q4_k_2048_w4", "expert.comp", "BATCH=1 BITS=4 BLOCKS=8 ROWS=4")
        add("id_q5_k_2048_w4", "expert.comp", pair + " BITS=5 BLOCKS=8 ROWS=4 HALF_W4=1")
        add("id_q6_k_256_w4", "expert.comp", "BATCH=1 BITS=6 BLOCKS=1 ROWS=8 HALF_W4=1")
        # Experiments: GGML_AGX_IDV="tag:DEF,DEF ..." adds a copy of each four-token expert kernel and of the
        # four-column Q6_K head with extra defines, selected with GGML_AGX_IDV_SEL=<tag> (backend.cpp).
        for entry in os.environ.get("GGML_AGX_IDV", "").split():
            tag, _, defs = entry.partition(":")
            extra = " " + " ".join(d if "=" in d else d + "=1" for d in defs.split(",") if d)
            add(f"id_q4_k_2048_w4_{tag}", "expert.comp", "BATCH=1 BITS=4 BLOCKS=8 ROWS=4" + extra)
            add(f"id_q5_k_2048_w4_{tag}", "expert.comp", pair + " BITS=5 BLOCKS=8 ROWS=4 HALF_W4=1" + extra)
            add(f"id_q6_k_256_w4_{tag}", "expert.comp", "BATCH=1 BITS=6 BLOCKS=1 ROWS=8 HALF_W4=1" + extra)
            for rows in (2, 8):
                add(f"id_q5_k_256_b{rows}_{tag}", "expert.comp", f"BITS=5 BLOCKS=1 ROWS={rows} BATCH=1" + extra)
            add(f"mv_q6_k_2048_c4_r4_{tag}", "expert.comp", "BITS=6 BLOCKS=8 ROWS=4 DENSE=1 COLS=4" + extra)
        # GGML_AGX_HEADV="tag:ROWS[:DEF,DEF] ...": variants of the four-column Q6_K head, selected with
        # GGML_AGX_HEADV_SEL=tag:ROWS.
        for entry in os.environ.get("GGML_AGX_HEADV", "").split():
            f = entry.split(":")
            extra = " " + " ".join(d if "=" in d else d + "=1" for d in f[2].split(",") if d) if len(f) > 2 else ""
            add(f"mv_q6_k_2048_c4_h{f[0]}", "expert.comp", f"BITS=6 BLOCKS=8 ROWS={f[1]} DENSE=1 COLS=4" + extra)
        add("id_q4_k_2048_adaptive", "expert.comp", pair + " BITS=4 BLOCKS=8 ROWS=4 LIMIT_W4=24")
        add("id_q6_k_256_adaptive", "expert.comp",
            pair + " BITS=6 BLOCKS=1 ROWS=16 HALF_W4=1 BALANCE_W4=1 LIMIT_W4=28")

    if os.environ.get("GGML_AGX_WEIGHTED8") == "1":
        add("weighted8", "tensor.comp", "WEIGHTED8=1 LINEAR=1 A_TYPE=float B_TYPE=float D_TYPE=float")

    if os.environ.get("GGML_AGX_PREFILL_HC") == "1":
        add("prefill_gain", "rms.comp", "SCALE_ROWS=1")
    if os.environ.get("GGML_AGX_PREFILL_SHARED") == "1":
        file = "prefill-shared.comp"
        shutil.copyfile(Path(__file__).with_name(file), root / file)
        add("prefill_shared", file)

    # Fused verify-width chains (GGML_AGX_VERIFY_FUSE in the plugin). Appended
    # last so that every existing code offset stays the same.
    if os.environ.get("GGML_AGX_VERIFY_FUSE") == "1":
        file = "verify.comp"
        shutil.copyfile(Path(__file__).with_name(file), root / file)
        for name, define in (("vf_chain", "CHAIN"), ("vf_router", "ROUTER"),
                             ("vf_scale_silu", "SCALE_SILU"), ("vf_norm", "NORM")):
            add(name, file, define + "=1")
        # The hc, shared and weighted patterns reuse the prefill kernels.
        if os.environ.get("GGML_AGX_WEIGHTED8") != "1":
            add("weighted8", "tensor.comp", "WEIGHTED8=1 LINEAR=1 A_TYPE=float B_TYPE=float D_TYPE=float")
        if os.environ.get("GGML_AGX_PREFILL_HC") != "1":
            add("prefill_gain", "rms.comp", "SCALE_ROWS=1")
        if os.environ.get("GGML_AGX_PREFILL_SHARED") != "1":
            shutil.copyfile(Path(__file__).with_name("prefill-shared.comp"), root / "prefill-shared.comp")
            add("prefill_shared", "prefill-shared.comp")

    # Radix-select TOP_K (GGML_AGX_FAST_SEL in the plugin). Appended last and
    # gated, so packs built without it keep their hashes and code offsets.
    if os.environ.get("GGML_AGX_FAST_SEL") == "1":
        shutil.copyfile(Path(__file__).with_name("selection_radix.comp"), root / "selection_radix.comp")
        add("selection_radix", "selection_radix.comp")

    # Byte-equal lower-unroll Q8_0 verify tiles (GGML_AGX_Q8_U1 in the plugin).
    # Appended last and gated so packs without it keep their hashes and offsets.
    if os.environ.get("GGML_AGX_Q8_U1") == "1":
        add("mv_q8_0_verify_2048_u1", "q8.comp", "Q8_K=2048 ROWS=4 COLS=4 UNROLL=1 Q8_BIAS=1")
        add("mv_q8_0_verify_8192_u2", "q8.comp", "Q8_K=8192 ROWS=2 COLS=2 UNROLL=2 Q8_BIAS=1")

    # Experimental cooperative tiles for large prefill batches (GGML_AGX_MM_TILE=<tag> in the plugin).
    # Appended after every other kernel, so a pack built without them is a byte prefix of one built with them.
    # "name:threads:BM:BN:WM:WN" entries; fragments stay 8 x 8 x 8 with FP32 accumulators, so every
    # output element sums the same products in the same order as the default 128:64:32:32:16 tile.
    # A seventh field is a timing ablation, never a usable kernel: "a" and "b" stage the weight or the
    # activation tile only for the first 32 columns of K, "m" multiplies only there, "ab" both stages.
    for entry in os.environ.get("GGML_AGX_MM_TILES", "").split():
        tag, wg, bm, bn, wm, wn, *cut = entry.split(":")
        shape = (int(wg), int(bm), int(bn), 32, int(wm), int(wn), 1, 8, 8, 8, 32, 1)
        src = "mul_mm.comp"
        dense_src = None if cut else "dense.comp"
        if cut:
            text = (root / src).read_text()
            edits = {"a": [("            load_a_to_shmem(pos_a", 1)],
                     "b": [("            load_b_to_shmem(pos_b", 2)],
                     "m": [("        [[unroll]] for (uint i = 0; i < BK; i += TK) {", 1)]}
            if "h" in cut[0]:
                # Not an ablation: load each activation fragment once per K fragment, not once per row
                # fragment. Same products, same order.
                hoist = [
                    ("    coopmat<FLOAT_TYPE, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cache_b;\n",
                     "    coopmat<FLOAT_TYPE, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cache_b;\n"
                     "    coopmat<FLOAT_TYPE, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cache_bs[cms_per_col];\n"),
                    ("                    coopMatLoad(cache_b, buf_b, (warp_c * WN + cm_col * TN) * SHMEM_STRIDE + i / 2, SHMEM_STRIDE, gl_CooperativeMatrixLayoutColumnMajor);\n", ""),
                    ("coopMatMulAdd(cache_a, cache_b, sums", "coopMatMulAdd(cache_a, cache_bs[cm_col], sums"),
                    ("            [[unroll]] for (uint cm_row = 0; cm_row < cms_per_row; cm_row++) {\n                // Load from shared into cache\n",
                     "            [[unroll]] for (uint cm_col = 0; cm_col < cms_per_col; cm_col++) {\n"
                     "                coopMatLoad(cache_bs[cm_col], buf_b, (warp_c * WN + cm_col * TN) * SHMEM_STRIDE + i / 2, SHMEM_STRIDE, gl_CooperativeMatrixLayoutColumnMajor);\n"
                     "            }\n"
                     "            [[unroll]] for (uint cm_row = 0; cm_row < cms_per_row; cm_row++) {\n"),
                ]
                for old, new in hoist:
                    if text.count(old) != 1:
                        raise ValueError("unexpected mul_mm layout for the hoisted load: " + old[:60])
                    text = text.replace(old, new)
            # Ablation: x, y, z keep 8, 16 or 32 extra FP32 values live through the K loop, to see what
            # register use alone costs.
            pad = {"x": 8, "y": 16, "z": 32}
            for key in cut[0]:
                if key in pad:
                    pads = [
                        ("    for (uint block = start_k; block < end_k; block += BK) {\n",
                         "    float pad_regs[PADN];\n"
                         "    [[unroll]] for (uint q = 0; q < PADN; q++) pad_regs[q] = float(p.M + q);\n"
                         "    for (uint block = start_k; block < end_k; block += BK) {\n"
                         "        [[unroll]] for (uint q = 0; q < PADN; q++) pad_regs[q] += float(block + q);\n"),
                        ("    const uint dr = ir * BM + warp_r * WM;\n",
                         "    float pad_sum = 0.0;\n"
                         "    [[unroll]] for (uint q = 0; q < PADN; q++) pad_sum += pad_regs[q];\n"
                         "    if (pad_sum == -1234.5) return;\n"
                         "    const uint dr = ir * BM + warp_r * WM;\n"),
                    ]
                    for old, new in pads:
                        if text.count(old) != 1:
                            raise ValueError("unexpected mul_mm layout for register padding")
                        text = text.replace(old, new.replace("PADN", str(pad[key])))
                    cut[0] = cut[0].replace(key, "")
            if "k" in cut[0]:
                # Not an ablation: kq-tile.glsl stages the weight tile (see that file). The dense twin
                # is built from the edge-clamped source with the same replacement.
                loop = re.compile(r"        \[\[unroll\]\] for \(uint l = 0; l < BM; l \+= loadstride_a\) \{\n"
                                  r"            load_a_to_shmem\([^\n]*\n        \}\n")
                glsl = Path(__file__).with_name("kq-tile.glsl").read_text()
                for name in ("mul_mm.comp", "dense.comp"):
                    t = (root / name).read_text()
                    if len(loop.findall(t)) != 1 or t.count("\nvoid main() {") != 1:
                        raise ValueError("unexpected " + name + " layout for the tile loader")
                    t = loop.sub("        load_a_tile(pos_a * mm_load_vec_a(), ir * BM);\n", t)
                    t = t.replace("\nvoid main() {", "\n" + glsl + "\nvoid main() {")
                    (root / name.replace(".comp", "_kq.comp")).write_text(t)
                text = (root / "mul_mm_kq.comp").read_text()
                cut[0] = cut[0].replace("k", "")
                dense_src = "dense_kq.comp"
            if "n" in cut[0]:
                # Not an ablation. Upstream maps a routed slot to its input row with a modulo by a push
                # constant, a full integer division per load. The plugin only emits this kernel with 1 or
                # 8 inputs per token, so a mask selects the same row. The loader lives in an included file.
                funcs = (root / "mul_mm_funcs.glsl").read_text()
                if funcs.count("(row_idx.x % p.ne11)") != 4:
                    raise ValueError("unexpected activation loader layout")
                (root / "mul_mm_funcs_mask.glsl").write_text(funcs.replace("(row_idx.x % p.ne11)", "(row_idx.x & (p.ne11 - 1u))"))
                if text.count('#include "mul_mm_funcs.glsl"') != 1:
                    raise ValueError("unexpected mul_mm include layout")
                text = text.replace('#include "mul_mm_funcs.glsl"', '#include "mul_mm_funcs_mask.glsl"')
                cut[0] = cut[0].replace("n", "")
            # Compile-only probes of register use: A and B delete the weight or activation staging.
            if "A" in cut[0]:
                assert text.count("        load_a_tile(pos_a * mm_load_vec_a(), ir * BM);\n") == 1
                text = text.replace("        load_a_tile(pos_a * mm_load_vec_a(), ir * BM);\n", "")
                cut[0] = cut[0].replace("A", "")
            if "B" in cut[0]:
                assert text.count("            load_b_to_shmem(pos_b") == 2
                text = text.replace("            load_b_to_shmem(pos_b", "            //load_b_to_shmem(pos_b")
                cut[0] = cut[0].replace("B", "")
            if "r" in cut[0]:
                # Ablation: fragments are loaded from shared memory only in the first K block.
                if text.count("                coopMatLoad(cache_") != 2:
                    raise ValueError("unexpected mul_mm layout for the load ablation")
                text = text.replace("                coopMatLoad(cache_", "                if (block == start_k) coopMatLoad(cache_")
                cut[0] = cut[0].replace("r", "")
            for key in cut[0].replace("h", ""):
                for old, count in edits[key]:
                    if text.count(old) != count:
                        raise ValueError("unexpected mul_mm layout for ablation " + key)
                    indent = old[:len(old) - len(old.lstrip())]
                    text = text.replace(old, indent + "if (block == start_k) " + old.lstrip())
            src = "mul_mm_cut_" + cut[0] + ".comp"
            (root / src).write_text(text)
        # The edge-clamped dense source has the same loop; only real tiles get a dense twin.
        if dense_src:
            add("dense_q8_0_" + tag, dense_src, mm, shape + (8, 8, 0, 0))
        add("mm_q8_0_" + tag, src, mm, shape + (8, 8, 0, 0))
        if int(wg) != 2 * int(bm) and cut and "k" in entry.split(":")[6]:
            continue  # the K-quant loader needs two threads a row
        for ty, enum_id in (("q4_k", 12), ("q5_k", 13), ("q6_k", 14)):
            add("id_mm_" + ty + "_" + tag, src, mm + " MUL_MAT_ID=1 MUL_MAT_ID_USE_SUBGROUPS=1",
                shape + (enum_id, 8, 0, 0))

    # Wave-2 fused verify/draft chains (GGML_AGX_VERIFY_FUSE2 in the plugin).
    # Appended last and gated so packs built without it keep their hashes.
    if os.environ.get("GGML_AGX_VERIFY_FUSE2") == "1":
        shutil.copyfile(Path(__file__).with_name("verify2.comp"), root / "verify2.comp")
        for name, define in (
            ("vf2_router", "VF2_ROUTER"),
            ("vf2_conv_silu", "VF2_CONV_SILU"),
            ("vf2_copy4", "VF2_COPY4"),
            ("vf2_get_rows3", "VF2_GET_ROWS3"),
            ("vf2_concat_cpy", "VF2_CONCAT_CPY"),
            ("vf2_chain5", "VF2_CHAIN5"),
            ("vf2_set_rows2", "VF2_SET_ROWS2"),
        ):
            add(name, "verify2.comp", define + "=1")

    # Wave-3 fused verify/draft chains (GGML_AGX_VERIFY_FUSE3 in the plugin):
    # HC post + gain, norm + gain + rope, and the four-token Q8_0 HC pre
    # projection with its scale and SiLU (a new Q8_SCALE_SILU define, so every
    # existing q8.comp variant keeps its bytes). Appended last and gated so
    # packs built without it keep their hashes and code offsets.
    if os.environ.get("GGML_AGX_VERIFY_FUSE3") == "1":
        shutil.copyfile(Path(__file__).with_name("verify3.comp"), root / "verify3.comp")
        add("vf3_hc_post_gain", "verify3.comp", "VF3_HC_POST_GAIN=1")
        add("vf3_norm_rope", "verify3.comp", "VF3_NORM_ROPE=1")
        add("mv_q8_0_vf3_hc_silu", "q8.comp",
            "Q8_K=8192 ROWS=2 COLS=2 UNROLL=4 Q8_SHIFT=1 Q8_SCALE_SILU=1")

    # Register-fed 8x8x8 cooperative-matrix & fast verify kernels (GGML_AGX_REGCMAT in plugin).
    # Appended last and gated so packs built without it keep exact byte prefix.
    if os.environ.get("GGML_AGX_REGCMAT") == "1":
        shutil.copyfile(Path(__file__).with_name("regcmat.comp"), root / "regcmat.comp")
        for name, defs in (
            ("mv_rc_q8_256_r2",        "BITS=8 FIXED_K=256 MR=2"),
            ("mv_rc_q8_256_r1_sk2",    "BITS=8 FIXED_K=256 MR=1 SK=2"),
            ("mv_rc_q8_512_r1_sk4",    "BITS=8 FIXED_K=512 MR=1 SK=4"),
            ("mv_rc_q8_2048_r1_sk4",   "BITS=8 FIXED_K=2048 MR=1 SK=4"),
            ("mv_rc_q8_2048_r1_sk8",   "BITS=8 FIXED_K=2048 MR=1 SK=8"),
            ("mv_rc_q8_2048_r1_sk16",  "BITS=8 FIXED_K=2048 MR=1 SK=16"),
            ("mv_rc_q8_2048_r2_sk4",   "BITS=8 FIXED_K=2048 MR=2 SK=4"),
            ("mv_rc_q8_2048_pair_sk8", "BITS=8 FIXED_K=2048 MR=1 SK=8 Q8_PAIR=1"),
            ("mv_rc_q8_2048_pair_sk16","BITS=8 FIXED_K=2048 MR=1 SK=16 Q8_PAIR=1"),
            ("mv_rc_q8_8192_sk8",      "BITS=8 FIXED_K=8192 MR=1 SK=8"),
            ("mv_rc_q8_8192_sk16",     "BITS=8 FIXED_K=8192 MR=1 SK=16"),
            ("mv_rc_q6_head_r2",       "BITS=6 BLOCKS=8 MR=2 USE_BIAS=1"),
            ("mv_rc_q6_head_r2_sk2",   "BITS=6 BLOCKS=8 MR=2 SK=2 USE_BIAS=1"),
            ("mv_rc_q6_head_r1_sk4",   "BITS=6 BLOCKS=8 MR=1 SK=4 USE_BIAS=1"),
        ):
            add(name, "regcmat.comp", defs)
        for name, defs in (
            ("mv_q6_k_2048_c4_hfma4",  "BITS=6 BLOCKS=8 ROWS=4 DENSE=1 COLS=4 HFMA=1 HFMA_BIAS=1"),
            ("mv_q6_k_2048_c4_hfma2",  "BITS=6 BLOCKS=8 ROWS=2 DENSE=1 COLS=4 HFMA=1 HFMA_BIAS=1"),
            ("id_q4_k_2048_w4_half",   "BATCH=1 BITS=4 BLOCKS=8 ROWS=4 HALF_W4=1"),
            ("id_q5_k_256_b8_half",    "BITS=5 BLOCKS=1 ROWS=8 BATCH=1 HALF_W4=1"),
        ):
            add(name, "expert.comp", defs)

    # Occupancy-first Q8_0 verify kernels (GGML_AGX_Q8OCC=1, selected via GGML_AGX_Q8V_SEL).
    if os.environ.get("GGML_AGX_Q8OCC") == "1":
        shutil.copyfile(Path(__file__).with_name("q8_occ.comp"), root / "q8_occ.comp")
        for name, defs in (
            # K=2048
            ("mv_q8_0_verify_2048_s4f2", "Q8_K=2048 Q8_SHX=1 SG=4 ROWS=2"),
            ("mv_q8_0_verify_2048_s4h1", "Q8_K=2048 Q8_SHX=1 SG=4 ROWS=1 USE_HFMA=1"),
            ("mv_q8_0_verify_2048_s4h2", "Q8_K=2048 Q8_SHX=1 SG=4 ROWS=2 USE_HFMA=1"),
            ("mv_q8_0_verify_2048_s4h4", "Q8_K=2048 Q8_SHX=1 SG=4 ROWS=4 USE_HFMA=1"),
            ("mv_q8_0_verify_2048_s8h2", "Q8_K=2048 Q8_SHX=1 SG=8 ROWS=2 USE_HFMA=1"),
            ("mv_q8_0_verify_2048_vf2",  "Q8_K=2048 ROWS=2 COLS=4"),
            ("mv_q8_0_verify_2048_vh2",  "Q8_K=2048 ROWS=2 COLS=4 USE_HFMA=1"),
            ("mv_q8_0_verify_2048_vh4",  "Q8_K=2048 ROWS=4 COLS=4 USE_HFMA=1"),
            ("mv_q8_0_verify_2048_k4f1", "Q8_K=2048 Q8_SK=1 K_SPLIT=4 ROWS=1 COLS=4"),
            ("mv_q8_0_verify_2048_k4h1", "Q8_K=2048 Q8_SK=1 K_SPLIT=4 ROWS=1 COLS=4 USE_HFMA=1"),
            ("mv_q8_0_verify_2048_k4h2", "Q8_K=2048 Q8_SK=1 K_SPLIT=4 ROWS=2 COLS=4 USE_HFMA=1"),
            # K=8192
            ("mv_q8_0_verify_8192_k4f2", "Q8_K=8192 Q8_SK=1 K_SPLIT=4 ROWS=2 COLS=4"),
            ("mv_q8_0_verify_8192_k4f4", "Q8_K=8192 Q8_SK=1 K_SPLIT=4 ROWS=4 COLS=4"),
            ("mv_q8_0_verify_8192_k4h2", "Q8_K=8192 Q8_SK=1 K_SPLIT=4 ROWS=2 COLS=4 USE_HFMA=1"),
            ("mv_q8_0_verify_8192_k4h4", "Q8_K=8192 Q8_SK=1 K_SPLIT=4 ROWS=4 COLS=4 USE_HFMA=1"),
            ("mv_q8_0_verify_8192_k4h1", "Q8_K=8192 Q8_SK=1 K_SPLIT=4 ROWS=1 COLS=4 USE_HFMA=1"),
            ("mv_q8_0_verify_8192_k8h1", "Q8_K=8192 Q8_SK=1 K_SPLIT=8 ROWS=1 COLS=4 USE_HFMA=1"),
            ("mv_q8_0_verify_8192_s4h1", "Q8_K=8192 Q8_SHX=1 SG=4 ROWS=1 USE_HFMA=1"),
            # K=256
            ("mv_q8_0_verify_256_s4f2",  "Q8_K=256 Q8_SHX=1 SG=4 ROWS=2"),
            ("mv_q8_0_verify_256_s4h2",  "Q8_K=256 Q8_SHX=1 SG=4 ROWS=2 USE_HFMA=1"),
            ("mv_q8_0_verify_256_s4h4",  "Q8_K=256 Q8_SHX=1 SG=4 ROWS=4 USE_HFMA=1"),
            ("mv_q8_0_verify_256_s8h2",  "Q8_K=256 Q8_SHX=1 SG=8 ROWS=2 USE_HFMA=1"),
            ("mv_q8_0_verify_256_vf4",   "Q8_K=256 ROWS=4 COLS=4"),
            ("mv_q8_0_verify_256_vh4",   "Q8_K=256 ROWS=4 COLS=4 USE_HFMA=1"),
            # K=512
            ("mv_q8_0_verify_512_s4h2",  "Q8_K=512 Q8_SHX=1 SG=4 ROWS=2 USE_HFMA=1"),
            ("mv_q8_0_verify_512_s4h4",  "Q8_K=512 Q8_SHX=1 SG=4 ROWS=4 USE_HFMA=1"),
            ("mv_q8_0_verify_512_vf4",   "Q8_K=512 ROWS=4 COLS=4"),
            ("mv_q8_0_verify_512_vh4",   "Q8_K=512 ROWS=4 COLS=4 USE_HFMA=1"),
        ):
            add(name, "q8_occ.comp", defs)
        shutil.copyfile(Path(__file__).with_name("expert_gu.comp"), root / "expert_gu.comp")
        for name, defs in (
            ("id_gu_q4_k_f32_r2",   "BITS=4 ROWS=2"),
            ("id_gu_q4_k_f32_r4",   "BITS=4 ROWS=4"),
            ("id_gu_q4_k_hfma_r2",  "BITS=4 ROWS=2 USE_HFMA=1"),
            ("id_gu_q4_k_pf32_r2",  "BITS=4 ROWS=2 PAIR_W4=1"),
            ("id_gu_q4_k_phfma_r2", "BITS=4 ROWS=2 PAIR_W4=1 USE_HFMA=1"),
            ("id_gu_q5_k_f32_r2",   "BITS=5 ROWS=2"),
            ("id_gu_q5_k_f32_r4",   "BITS=5 ROWS=4"),
            ("id_gu_q5_k_hfma_r2",  "BITS=5 ROWS=2 USE_HFMA=1"),
            ("id_gu_q5_k_pf32_r2",  "BITS=5 ROWS=2 PAIR_W4=1"),
            ("id_gu_q5_k_phfma_r2", "BITS=5 ROWS=2 PAIR_W4=1 USE_HFMA=1"),
        ):
            add(name, "expert_gu.comp", defs)
        shutil.copyfile(Path(__file__).with_name("q6_occ.comp"), root / "q6_occ.comp")
        for name, defs in (
            ("mv_q6_k_2048_c4_hs4r1",  "Q6_HEAD_SHX=1 SG=4 ROWS=1"),
            ("mv_q6_k_2048_c4_hs4r2",  "Q6_HEAD_SHX=1 SG=4 ROWS=2"),
            ("mv_q6_k_2048_c4_hs4r2b", "Q6_HEAD_SHX=1 SG=4 ROWS=2 B4=1"),
            ("mv_q6_k_2048_c4_hs8r2",  "Q6_HEAD_SHX=1 SG=8 ROWS=2"),
            ("mv_q6_k_2048_c4_hs4r4",  "Q6_HEAD_SHX=1 SG=4 ROWS=4"),
            ("id_q6_k_256_occ_f32",    "Q6_ID_DOWN=1 ROWS=8"),
            ("id_q6_k_256_occ_hfma",   "Q6_ID_DOWN=1 ROWS=8 USE_HFMA=1"),
            ("id_q6_k_256_occ_phfma",  "Q6_ID_DOWN=1 ROWS=8 USE_HFMA=1 PAIR_W4=1"),
        ):
            add(name, "q6_occ.comp", defs)
        shutil.copyfile(Path(__file__).with_name("q8_gu.comp"), root / "q8_gu.comp")
        for name, defs in (
            ("q8_gu_2048_f32_r2",    "ROWS=2 COLS=4"),
            ("q8_gu_2048_hfma_r2",   "ROWS=2 COLS=4 USE_HFMA=1"),
            ("q8_gu_2048_k2f32_r2",  "ROWS=2 COLS=4 K_SPLIT=2"),
            ("q8_gu_2048_k2hfma_r2", "ROWS=2 COLS=4 K_SPLIT=2 USE_HFMA=1"),
            ("q8_gu_2048_k4hfma_r2", "ROWS=2 COLS=4 K_SPLIT=4 USE_HFMA=1"),
        ):
            add(name, "q8_gu.comp", defs)
        shutil.copyfile(Path(__file__).with_name("f32_occ.comp"), root / "f32_occ.comp")
        for name, defs in (
            ("mv_f32_2048_c4_r2_sk2", "ROWS=2 COLS=4 K_SPLIT=2"),
            ("mv_f32_2048_c4_r1_sk8", "ROWS=1 COLS=4 K_SPLIT=8"),
            ("mv_f32_2048_c1_r2_sk2", "ROWS=2 COLS=1 K_SPLIT=2"),
            ("mv_f32_2048_c1_r1_sk8", "ROWS=1 COLS=1 K_SPLIT=8"),
        ):
            add(name, "f32_occ.comp", defs)
    if os.environ.get("GGML_AGX_Q8OCC2") == "1":
        shutil.copyfile(Path(__file__).with_name("q8_occ2.comp"), root / "q8_occ2.comp")
        for name, defs in (
            ("mv_q8_0_verify_2048_uvf2",  "Q8_K=2048 ROWS=2 COLS=4"),
            ("mv_q8_0_verify_2048_uvh2",  "Q8_K=2048 ROWS=2 COLS=4 USE_HFMA=1"),
            ("mv_q8_0_verify_2048_uvh4",  "Q8_K=2048 ROWS=4 COLS=4 USE_HFMA=1"),
            ("mv_q8_0_verify_4096_uvf2",  "Q8_K=4096 ROWS=2 COLS=4"),
            ("mv_q8_0_verify_4096_uvh2",  "Q8_K=4096 ROWS=2 COLS=4 USE_HFMA=1"),
            ("mv_q8_0_verify_4096_uvh4",  "Q8_K=4096 ROWS=4 COLS=4 USE_HFMA=1"),
            ("mv_q8_0_verify_512_uvf4",   "Q8_K=512 ROWS=4 COLS=4"),
            ("mv_q8_0_verify_512_uvh4",   "Q8_K=512 ROWS=4 COLS=4 USE_HFMA=1"),
            ("mv_q8_0_verify_256_uvf4",   "Q8_K=256 ROWS=4 COLS=4"),
            ("mv_q8_0_verify_256_uvh4",   "Q8_K=256 ROWS=4 COLS=4 USE_HFMA=1"),
            ("mv_q8_0_verify_8192_uk4f4", "Q8_K=8192 K_SPLIT=4 ROWS=4 COLS=4"),
            ("mv_q8_0_verify_8192_uk4h4", "Q8_K=8192 K_SPLIT=4 ROWS=4 COLS=4 USE_HFMA=1"),
            ("mv_q8_0_vf3_uk4f4",         "Q8_K=8192 K_SPLIT=4 ROWS=4 COLS=4 Q8_SCALE_SILU=1"),
            ("mv_q8_0_vf3_uk4h4",         "Q8_K=8192 K_SPLIT=4 ROWS=4 COLS=4 Q8_SCALE_SILU=1 USE_HFMA=1"),
        ):
            add(name, "q8_occ2.comp", defs)
        shutil.copyfile(Path(__file__).with_name("expert_gu2.comp"), root / "expert_gu2.comp")
        for name, defs in (
            ("id_gu_q4_k_l1_f32_r1",  "BITS=4 ROWS=1"),
            ("id_gu_q4_k_l1_f32_r2",  "BITS=4 ROWS=2"),
            ("id_gu_q4_k_l1_pf32_r1", "BITS=4 ROWS=1 PAIR_W4=1"),
            ("id_gu_q4_k_l1_pf32_r2", "BITS=4 ROWS=2 PAIR_W4=1"),
            ("id_gu_q5_k_l1_f32_r1",  "BITS=5 ROWS=1"),
            ("id_gu_q5_k_l1_f32_r2",  "BITS=5 ROWS=2"),
            ("id_gu_q5_k_l1_pf32_r1", "BITS=5 ROWS=1 PAIR_W4=1"),
            ("id_gu_q5_k_l1_pf32_r2", "BITS=5 ROWS=2 PAIR_W4=1"),
        ):
            add(name, "expert_gu2.comp", defs)
        shutil.copyfile(Path(__file__).with_name("q8_gu2.comp"), root / "q8_gu2.comp")
        for name, defs in (
            ("q8_gu_2048_c4_uk2f32",  "ROWS=2 COLS=4 K_SPLIT=2"),
            ("q8_gu_2048_c4_uk2hfma", "ROWS=2 COLS=4 K_SPLIT=2 USE_HFMA=1"),
            ("q8_gu_2048_c1_uk2f32",  "ROWS=2 COLS=1 K_SPLIT=2"),
        ):
            add(name, "q8_gu2.comp", defs)
        shutil.copyfile(Path(__file__).with_name("bf16_occ.comp"), root / "bf16_occ.comp")
        for name, defs in (
            ("mv_bf16_2048_c4_r2_sk2", "ROWS=2 COLS=4 K_SPLIT=2"),
            ("mv_bf16_2048_c1_r2_sk2", "ROWS=2 COLS=1 K_SPLIT=2"),
        ):
            add(name, "bf16_occ.comp", defs)
        # GDN replay writing state directly to cache_s_l* (eliminates 30x 1-2 MB linear_copy).
        gdnd = (root / "pending.comp").read_text()
        assert gdnd.count("uvec2 pk, pv, pgb;") == 1
        gdnd = gdnd.replace("uvec2 pk, pv, pgb;", "uvec2 pk, pv, pgb, state_dst;")
        gdnd = gdnd.replace(
            "#define data_pgb Pending(pgb).data",
            "#define data_pgb Pending(pgb).data\n"
            "layout(buffer_reference, std430, buffer_reference_align=4) writeonly buffer StateDst {\n"
            "    float data[];\n"
            "};\n"
            "#define data_state_dst StateDst(state_dst).data",
        )
        old_store = "data_dst[s_off + state_out_base + col * S_V + row_index(r, lane)] = s_shard[r];"
        new_store = "data_state_dst[state_out_base + col * S_V + row_index(r, lane)] = s_shard[r];"
        assert gdnd.count(old_store) == 2, f"unexpected state store count {gdnd.count(old_store)}"
        gdnd = gdnd.replace(old_store, new_store)
        (root / "pending_direct.comp").write_text(gdnd)
        add("replay128_direct", "pending_direct.comp", common + " USE_SUBGROUP_ADD=1", (128, 0, 32, 32, 0, 1))
    # Keep the original record position and default for standalone Q8OCC2 builds.
    if os.environ.get("GGML_AGX_SHARED_GATE", os.environ.get("GGML_AGX_Q8OCC2")) == "1":
        shutil.copyfile(Path(__file__).with_name("shared_gate.comp"), root / "shared_gate.comp")
        add("prefill_shared_gate", "shared_gate.comp")
    if os.environ.get("GGML_AGX_Q8OCC3") == "1":
        shutil.copyfile(Path(__file__).with_name("rms8192.comp"), root / "rms8192.comp")
        add("rms8192", "rms8192.comp")

    # Short dense batches (GGML_AGX_SMALL_DENSE on the ranks): the clamped 64 x 32 tile for the two K-quant
    # types that so far only had the whole-tile kernel. Appended last so earlier packs stay an exact prefix.
    if os.environ.get("GGML_AGX_SMALL_DENSE") == "1":
        for ty, enum_id in (("q4_k", 12), ("q6_k", 14)):
            add("dense_"+ty, "dense.comp", mm,
                (128, 64, 32, 32, 32, 16, 1, 8, 8, 8, 32, 1, enum_id, 8, 0, 0))

    # Q8_0 experts on the tiled routed path (GGML_AGX_ID_MM_Q8 on the ranks): the same source and tile as
    # id_mm_q4_k/q5_k/q6_k, with the Q8_0 loader selected. Appended last so earlier packs stay an exact prefix.
    if os.environ.get("GGML_AGX_ID_MM_Q8") == "1":
        add("id_mm_q8_0", "mul_mm_id.comp", mm+" MUL_MAT_ID=1 MUL_MAT_ID_USE_SUBGROUPS=1",
            (128, 64, 32, 32, 32, 16, 1, 8, 8, 8, 32, 1, 8, 8, 0, 0))

    # One-token products for dense models of any width that is a multiple of 256. The generic kernels are about
    # 1.5 times slower there. Appended last so earlier packs stay an exact prefix.
    if not agx3:
        for rows in (2, 4):
            for bits in (4, 6):
                add(f"mv_q{bits}_k_r{rows}_c1", "expert.comp",
                    f"BITS={bits} DENSE=1 BATCH=1 COLS=1 BLOCKS=2 VARIABLE_BLOCKS=1 ROWS={rows}")
            add(f"mv_q8_0_r{rows}_c1", "q8.comp", f"COLS=1 ROWS={rows} UNROLL=1")
        shutil.copyfile(Path(__file__).with_name("rms_wide.comp"), root / "rms_wide.comp")
        add("rms_wide", "rms_wide.comp")
        add("rms_wide_mul", "rms_wide.comp", "SCALE_ROWS=1")

    # Separate names keep TANH available when extending a pack with pre-TANH element kernels.
    add("tanh", "tensor.comp", "TANH=1 A_TYPE=float B_TYPE=float D_TYPE=float")
    add("linear_tanh", "tensor.comp", "TANH=1 LINEAR=1 A_TYPE=float B_TYPE=float D_TYPE=float")

    # Append last. The runtime also checks the chip before honoring GGML_AGX_FAST_DENSE=1.
    if g13:
        for fmt, defs in (("q4k", "HALF_W4=1"), ("q8", "")):
            filename = fmt + "_fast.comp"
            shutil.copyfile(Path(__file__).with_name(filename), root / filename)
            for rows in (2, 4):
                add(f"mv_{fmt}_fast_r{rows}", filename, f"ROWS={rows} {defs}")
        if os.environ.get("GGML_AGX_DENSE_FUSE") == "1":
            for filename in ("add_rms_mul.comp", "norm_rope.comp"):
                shutil.copyfile(Path(__file__).with_name(filename), root / filename)
            add("add_rms_mul", "add_rms_mul.comp")
            add("add_rms_mul8k", "add_rms_mul.comp", "VEC8K=1")
            add("add_rms_reduce8k", "add_rms_mul.comp", "REDUCE8K=1")
            add("post_add_rms_mul", "add_rms_mul.comp", "POST=1 KEEP26=1")
            add("norm_rope", "norm_rope.comp")
            add("norm_rope_set_rows", "norm_rope.comp", "CACHE=1")
            add("mv_q8_kv", "q8_fast.comp", "ROWS=4 KV_PAIR=1")
            add("mv_q8_sigmul", "q8_fast.comp", "ROWS=4 SIGMUL=1")
            add("mv_q4k_swiglu", "q4k_fast.comp", "ROWS=4 HEADER_LANES=2 HALF_W4=1 DENSE_GU=1")
        if os.environ.get("GGML_AGX_Q4K_V3") == "1":
            for src in ("q4k_v3.comp", "q4k_v3_r8.comp", "ffn_gate_up_glu_q4k_r4.comp"):
                shutil.copyfile(Path(__file__).with_name(src), root / src)
            add("mv_q4k_v3", "q4k_v3.comp", "UNIFORM_MASKS=1")
            add("mv_q4k_v3_r8", "q4k_v3_r8.comp")
            add("ffn_gate_up_glu_q4k", "q4k_v3.comp", "UNIFORM_MASKS=1 FUSED=1")
            add("ffn_gate_up_glu_q4k_r4", "ffn_gate_up_glu_q4k_r4.comp")
        if os.environ.get("GGML_AGX_FAST_Q56K") == "1":
            for fmt in ("q6k", "q5k"):
                filename = fmt + "_fast.comp"
                shutil.copyfile(Path(__file__).with_name(filename), root / filename)
                for rows in (2, 4):
                    add(f"mv_{fmt}_fast_r{rows}", filename, f"ROWS={rows}")
    # Append last, after every kernel above: these were added later and must not move an older code offset.
    if os.environ.get("GGML_AGX_COMM") == "1":
        from comm_pack import build_late as build_comm_late
        build_comm_late(root, add)

    # G13S kernels added after the late comm kernels. Every block below is appended after all of the above,
    # in the order the blocks were added, so each older pack stays an exact prefix of a newer one.
    if g13:
        # Single-token decode kernels selected by GGML_AGX_SOLO3 at runtime. Append last.
        if os.environ.get("GGML_AGX_SOLO3") == "1":
            for src in ("solo3_post.comp", "solo3_norm.comp", "solo3_attn.comp", "solo3_q8_qgkv.comp"):
                shutil.copyfile(Path(__file__).with_name(src), root / src)
            add("post_add_rms_mul_w3", "solo3_post.comp")
            add("norm_rope_w3", "solo3_norm.comp")
            add("norm_rope_set_rows_w3", "solo3_norm.comp", "CACHE=1")
            add("attn128_w3", "solo3_attn.comp", "HEAD=128")
            add("split128_w3", "solo3_attn.comp", "HEAD=128 SPLIT=1")
            add("attn128_w3g", "solo3_attn.comp", "HEAD=128 GATE=1")
            add("attn128_g", "attention.comp", "HEAD=128 GATE=1")
            add("merge128_g", "attention.comp", "HEAD=128 MERGE=1 GATE=1")
            add("mv_q8_qgkv", "solo3_q8_qgkv.comp")
        # Batched dense matmul for 2..N columns: register-fed matrix-unit kernels, named by weight
        # format, matrix operands and the rows x columns one subgroup computes (8 MR x 8 MC).
        # GGML_AGX_FAST_PREFILL selects them at runtime. f32 is the default; split and half use only
        # FP16 matrix operands, the form every other kernel here uses.
        if os.environ.get("GGML_AGX_FAST_PREFILL") == "1":
            for filename in ("mmr.comp", "mmr_body.glsl", "mmr_push.glsl"):
                shutil.copyfile(Path(__file__).with_name(filename), root / filename)
            for fmt, tag, mr, mc in (
                    (4, "f32", 2, 1), (4, "f32", 4, 1), (4, "f32", 1, 2), (4, "f32", 2, 2),
                    (4, "split", 2, 1), (4, "half", 2, 1),
                    (8, "f32", 4, 1), (8, "f32", 2, 2), (8, "f32", 4, 2),
                    (8, "split", 4, 1), (8, "half", 4, 1)):
                add(f"mmr_q{'4k' if fmt == 4 else '8'}_{tag}_{8 * mr}x{8 * mc}", "mmr.comp",
                    f"FMT={fmt} MR={mr} MC={mc} PREC={('f32', 'split', 'half').index(tag)}")
            # Appended, so that a pack built before them is the first bytes of this one: two Q8_0 tiles
            # for short matrices, Q4_0 (FMT 40), and gate, up and SwiGLU of an FFN in one kernel (GU:
            # MR row groups of each of the two matrices). FP32 operands.
            for fmt, mr, mc, gu in (
                    (8, 2, 1, 0), (8, 1, 1, 0),
                    (40, 1, 1, 0), (40, 2, 1, 0), (40, 4, 1, 0), (40, 2, 2, 0),
                    (4, 1, 1, 1), (4, 2, 1, 1), (4, 1, 2, 1),
                    (40, 1, 1, 1), (40, 2, 1, 1), (40, 1, 2, 1)):
                add(f"mmr_{ {4: 'q4k', 8: 'q8', 40: 'q40'}[fmt]}_f32_{'gate_up_glu_' if gu else ''}{8 * mr}x{8 * mc}",
                    "mmr.comp", f"FMT={fmt} MR={mr} MC={mc} PREC=0" + (" GU=1" if gu else ""))
        # Routed Q4_K experts, selected at runtime by GGML_AGX_ID_Q4K_V3=1: eight rows of one expert per
        # workgroup, and gate + up + SwiGLU in one launch.
        if os.environ.get("GGML_AGX_ID_Q4K_V3") == "1":
            shutil.copyfile(Path(__file__).with_name("id_q4k_v3.comp"), root / "id_q4k_v3.comp")
            add("id_q4k_v3", "id_q4k_v3.comp")
            add("id_gu_q4k_v3", "id_q4k_v3.comp", "GATE_UP=1")
        # Opt-in DFlash2 pipeline kernels (GGML_AGX_DFLASH_TURBO=1 in pack.py and plugin).
        # Appended last so every existing pack stays an exact byte prefix.
        if os.environ.get("GGML_AGX_DFLASH_TURBO") == "1":
            for filename in ("mm_f32_batched.comp", "dflash2_conv.comp", "dflash_norm_rope.comp",
                             "q40_fast.comp", "add_rms_mul.comp"):
                shutil.copyfile(Path(__file__).with_name(filename), root / filename)
            add("copy_ii", "tensor.comp", "COPY=1 COPY_RAW=1 A_TYPE=uint B_TYPE=uint D_TYPE=uint")
            add("copy_if", "tensor.comp", "COPY=1 A_TYPE=int B_TYPE=uint D_TYPE=float")
            add("pad_f32", "tensor.comp", "PAD4D=1 A_TYPE=float B_TYPE=float D_TYPE=float")
            add("mm_f32_batched", "mm_f32_batched.comp")
            add("dflash2_conv", "dflash2_conv.comp", "CONV_FULL=1")
            add("dflash2_conv_prep", "dflash2_conv.comp", "CONV_PREP=1")
            add("dflash2_conv_apply", "dflash2_conv.comp", "CONV_APPLY=1")
            add("dflash_norm_rope_norm", "dflash_norm_rope.comp", "MODE_NORM=1")
            add("dflash_norm_rope_neox", "dflash_norm_rope.comp", "MODE_NEOX=1")
            add("post_add_rms_mul_b", "add_rms_mul.comp", "POST=1 KEEP26=1 BATCHED=1")
            add("mv_q40_fast_r4", "q40_fast.comp")
        # Batched GQA head_dim=128 FlashAttention using register-fed 8x8x8 FP32 matrix-unit ops
        # (GGML_AGX_ATTN_BATCH=1 at runtime). Appended last so earlier packs stay an exact prefix.
        if os.environ.get("GGML_AGX_ATTN_BATCH") == "1":
            for filename in ("attn_batch.comp", "attn_batch_body.glsl"):
                shutil.copyfile(Path(__file__).with_name(filename), root / filename)
            add("attn128_batch", "attn_batch.comp", "BN=16")
            add("split128_batch", "attn_batch.comp", "BN=16 SPLIT=1")
            add("attn128_batch_g", "attn_batch.comp", "BN=16 GATE=1")
            add("attn128_batch8", "attn_batch.comp", "BN=8")
            add("split128_batch8", "attn_batch.comp", "BN=8 SPLIT=1")
            add("attn128_batch8_g", "attn_batch.comp", "BN=8 GATE=1")
        # Routed Q8_0 experts with the mv_q8_fast_r4 inner loop (GGML_AGX_ID_Q8_FAST=1|gu at runtime).
        if os.environ.get("GGML_AGX_ID_Q8_FAST") == "1":
            shutil.copyfile(Path(__file__).with_name("id_q8_fast.comp"), root / "id_q8_fast.comp")
            add("id_q8_fast_r4", "id_q8_fast.comp", "ROWS=4")
            add("id_gu_q8_fast_r2", "id_q8_fast.comp", "ROWS=4 GATE_UP=1")
        # The four-column tile of the generic product for Q4_0, built like tile_q4_k and tile_q8_0
        # (GGML_AGX_TILE_Q4_0=1 at runtime). DFlash drafts are Q4_0 and multiply n_max + 1 columns at once.
        if os.environ.get("GGML_AGX_TILE_Q4_0") == "1":
            add("tile_q4_0", "mul_mat_vec.comp", mv.replace("DENSE_COLS=1", "DENSE_COLS=4") + " DATA_A_Q4_0=1", (32, 1, 4))
        # Qwen3.6-35B-A3B turbo kernels, selected at runtime by GGML_AGX_Q36_TURBO=1.
        # Appended last so existing packs remain byte-exact prefixes.
        if os.environ.get("GGML_AGX_Q36_TURBO") == "1":
            for filename in ("q36_gdn.comp", "q36_gdn_conv_norm.comp", "q36_gdn_ba.comp",
                             "q36_fused_ops.comp", "q36_id_mmr.comp"):
                shutil.copyfile(Path(__file__).with_name(filename), root / filename)
            add("gdn128_direct", "q36_gdn.comp")
            add("q36_gdn_conv_norm", "q36_gdn_conv_norm.comp")
            add("q36_gdn_ba_q8", "q36_gdn_ba.comp")
            add("mv_q8_silumul", "q8_fast.comp", "ROWS=4 SILUMUL=1")
            add("q36_shared_gate_add_rms_mul", "q36_fused_ops.comp", "SHARED_GATE_RMS=1")
            add("q36_add_rms_mul_2048", "q36_fused_ops.comp", "ADD_RMS_2048=1")
            add("attn256_gate", "attention.comp", "HEAD=256 STRIDED_GATE=1")
            add("merge256_gate", "attention.comp", "HEAD=256 MERGE=1 STRIDED_GATE=1")
            add("id_mmr_q4k_16x8", "q36_id_mmr.comp", "FMT=4 MR=2 FUSED_GU=0")
            add("id_mmr_gu_q4k_8x8", "q36_id_mmr.comp", "FMT=4 MR=1 FUSED_GU=1")
            add("id_mmr_q8_32x8", "q36_id_mmr.comp", "FMT=8 MR=4 FUSED_GU=0")
            add("id_mmr_gu_q8_16x8", "q36_id_mmr.comp", "FMT=8 MR=2 FUSED_GU=1")

    # Appended last so earlier packs stay an exact prefix.
    if os.environ.get("GGML_AGX_COMM") == "1":
        from comm_pack import build_last
        build_last(add)

    # Decode-once dense matmul for wide batches: the weights of a 256-wide block become FP16 once and
    # a dense FP16 loop multiplies them with every column (dqg.comp). GGML_AGX_DEQUANT_GEMM selects
    # them at runtime. They come after everything else, the kernels of the GPU-direct link included, so
    # that a pack built without them is the first bytes of this one.
    if g13 and os.environ.get("GGML_AGX_DEQUANT_GEMM") == "1":
        for filename in ("dqg.comp", "dqg_body.glsl", "dqg_push.glsl"):
            shutil.copyfile(Path(__file__).with_name(filename), root / filename)
        # The conversion of the activations to FP16 pairs, the slab multiply (and the same from FP32
        # activations, for comparison), the two decodes into a slab, the multiply over a matrix
        # that is FP16 already (for measuring it alone), and decode and multiply in one kernel.
        add("dqg_xh", "dqg.comp", "KIND=3")
        add("dqg_gemm_32x32", "dqg.comp", "KIND=0")
        add("dqg_gemm_x32_32x32", "dqg.comp", "KIND=0 XH=0")
        add("dqg_q4k_slab", "dqg.comp", "KIND=1 FMT=4")
        add("dqg_q8_slab", "dqg.comp", "KIND=1 FMT=8")
        add("dqg_f16_32x32", "dqg.comp", "KIND=2 FMT=16")
        add("dqg_q4k_32x32", "dqg.comp", "KIND=2 FMT=4")
        add("dqg_q8_32x32", "dqg.comp", "KIND=2 FMT=8")
        # The same multiply 16 columns a pass instead of 32: 104 half-registers instead of 160.
        add("dqg_gemm_32x16", "dqg.comp", "KIND=0 MC=2")
        add("dqg_f16_32x16", "dqg.comp", "KIND=2 FMT=16 MC=2")
        add("dqg_q4k_32x16", "dqg.comp", "KIND=2 FMT=4 MC=2")
        add("dqg_q8_32x16", "dqg.comp", "KIND=2 FMT=8 MC=2")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("llama", type=Path)
    parser.add_argument("compiler", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "shaders"
        shutil.copytree(args.llama / "ggml/src/ggml-vulkan/vulkan-shaders", root)
        with (root / "pack").open("wb") as f:
            build(root, f, args.compiler.resolve())
        shutil.copyfile(root / "pack", args.output)
