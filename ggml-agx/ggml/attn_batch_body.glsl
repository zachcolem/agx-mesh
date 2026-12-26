// SPDX-License-Identifier: MIT
// Body of the G13S batched GQA head_dim=128 FlashAttention kernels (see attn_batch.comp).
// Compiled both by glslc for G13S and as C++ by the 128-lane CPU emulator (attn_batch_emu.h).
// Keep to the common subset: UNI/UNIF for workgroup-uniform values, SEL for per-lane selection,
// component access by .x .y .z .w, and STORE_* macros for predicated writes.
//
// AGX 8x8 cooperative-matrix layout (agx_nir_lower_cmat.c, layout_8):
//   lane l in 0..31 holds elements (lrow, lcol) and (lrow, lcol + 1) with
//     lrow = ((l >> 1) & 3) | ((l >> 2) & 4)       (0..7)
//     lcol = ((l & 1) << 1) | ((l >> 1) & 4)       (0, 2, 4, 6)
//     ks   = lcol >> 1 = (l & 1) | ((l >> 2) & 2)  (0..3)
// Subgroup sg in 0..3 owns head dimensions [32*sg .. 32*sg + 31].
//   Q @ K^T uses a 4-way dimension permutation within each 32-dim slice (as in mmr_body.glsl),
//   yielding coalesced vec4 Q loads and coalesced f16vec4 K loads with zero transpose.
//   P @ V maps V[key=lrow, 32*sg + 16*g + 4*ks + {0..3}] into two 8x8 B matrices per 16 dims,
//   yielding coalesced 8-byte V loads and coalesced 16-byte vec4 D stores.

void main() {
    const float NINF = -1.0 / 0.0;
    const float LOG2E = 1.4426950408889634;
#ifdef SPLIT
    const float LN2 = 0.6931471805599453;
#endif

    uint lid = LID;
    uint sg = lid >> 5u;
    uint lane = lid & 31u;
    uint lrow = ((lane >> 1u) & 3u) | ((lane >> 2u) & 4u);
    uint ks_idx = (lane & 1u) | ((lane >> 2u) & 2u);

    UNI G = qn.z / kn.z;
    UNI total_q = G * qn.y;
    UNI hk = WG_X;
    UNI qtile = WG_Y;
    UNI seq = WG_Z;
#ifdef SPLIT
    UNI part = seq % parts;
    seq = seq / parts;
    UNI start = part * kn.y / parts;
    UNI end = (part + 1u) * kn.y / parts;
#else
    UNI start = 0u;
    UNI end = kn.y;
#endif

    uint q_raw = qtile * 8u + lrow;
    uint q_cl = min(q_raw, total_q - 1u);
    uint t_q = q_cl / G;
    uint h_q = hk * G + (q_cl - t_q * G);
    uint row = h_q + qn.z * (t_q + qn.y * seq);
#ifdef SPLIT
    uint slot_init = row * parts + part;
#else
    uint slot_init = row;
#endif
    STORE_SH_OUT((sg == 0u) && (ks_idx == 0u), lrow,
                 SEL(q_raw < total_q, slot_init | 0x80000000u, 0u));
    uint mi_row = mn.x * (t_q + mn.y * (h_q % mn.z + mn.z * (seq % mn.w)));

    // Pre-scale Q by scale * LOG2E once before the loop so exp2 uses scores directly.
    UNIF qscale = scale * LOG2E;
    uint qi = ((t_q * qs.y + h_q * qs.z + seq * qs.w) >> 2u) + sg * 8u + ks_idx * 2u;
    vec4 q0 = q[qi] * qscale;
    vec4 q1 = q[qi + 1u] * qscale;
    CMA qf0, qf1, qf2, qf3;
    qf0[0] = q0.x; qf0[1] = q1.x;
    qf1[0] = q0.y; qf1[1] = q1.y;
    qf2[0] = q0.z; qf2[1] = q1.z;
    qf3[0] = q0.w; qf3[1] = q1.w;

    // 4-subgroup cooperative 4-wide union mask scan over [start, end): 64 keys/step per query row.
    // Guarantees identical [lo, hi) across all 4 subgroups; handles any L >= 1 and mn.x >= L.
    UNI lo = start;
    UNI hi = end;
    if (masked != 0u) {
        uint first = 0xffffffffu;
        uint last = 0xffffffffu;
        UNI end1_scan = kn.y - 1u;
        [[dont_unroll]] for (UNI base = start; base < end; base += 64u) {
            uint i0 = base + sg * 16u + ks_idx * 4u;
            uint i1 = i0 + 1u;
            uint i2 = i0 + 2u;
            uint i3 = i0 + 3u;
            float m0 = TO_F32(mask[mi_row + min(i0, end1_scan)]);
            float m1 = TO_F32(mask[mi_row + min(i1, end1_scan)]);
            float m2 = TO_F32(mask[mi_row + min(i2, end1_scan)]);
            float m3 = TO_F32(mask[mi_row + min(i3, end1_scan)]);
            bool v0 = (i0 < end) && (m0 != NINF);
            bool v1 = (i1 < end) && (m1 != NINF);
            bool v2 = (i2 < end) && (m2 != NINF);
            bool v3 = (i3 < end) && (m3 != NINF);
            first = SEL(v0, min(first, i0), first);
            last  = SEL(v0, min(last, ~i0), last);
            first = SEL(v1, min(first, i1), first);
            last  = SEL(v1, min(last, ~i1), last);
            first = SEL(v2, min(first, i2), first);
            last  = SEL(v2, min(last, ~i2), last);
            first = SEL(v3, min(first, i3), first);
            last  = SEL(v3, min(last, ~i3), last);
        }
        first = subgroupMin(first);
        last = subgroupMin(last);
        STORE_SH_RNG(lane == 0u, sg * 2u,      first);
        STORE_SH_RNG(lane == 0u, sg * 2u + 1u, last);
        WG_BARRIER();
        UNI g_first = min(min(sh_rng[0], sh_rng[2]), min(sh_rng[4], sh_rng[6]));
        UNI g_last  = ~min(min(sh_rng[1], sh_rng[3]), min(sh_rng[5], sh_rng[7]));
        if (g_first > g_last) {
            lo = start;
            hi = start;
        } else {
            lo = start + ((g_first - start) & ~UNI(BN - 1));
            hi = g_last + 1u;
        }
    }

    CMC o0 = CMC(0.0), o1 = CMC(0.0), o2 = CMC(0.0), o3 = CMC(0.0);
    float peak = NINF;
    float sum = 0.0;

    uint ki_base = ((hk * ks.z + seq * ks.w) >> 2u) + sg * 8u + lrow;
    uint vi_base = ((hk * vs.z + seq * vs.w) >> 2u) + sg * 8u + ks_idx;

    [[dont_unroll]] for (UNI b = lo; b < hi; b += UNI(BN)) {
        UNI buf = (b >> BN_SHIFT) & 1u;
        uint l_id = LID;
        uint l_ln = l_id & 31u;
        uint l_rw = ((l_ln >> 1u) & 3u) | ((l_ln >> 2u) & 4u);
        uint l_cl = ((l_ln & 1u) << 1u) | ((l_ln >> 1u) & 4u);
        UNI kstep = ks.y >> 2u;
        UNI end1 = kn.y - 1u;

        // 1. K + mask loads and partial S = Q @ K^T -> sh_s[buf]
        //    Poisoned (NaN/Inf) K in hidden columns only affects those columns of S, which step 2
        //    replaces with NINF via bias == NINF before softmax.
        f16vec2 bh[NBLK];
        uint v_vis_mask = 0u;
        uint col_m = 0x00550055u << (((l_rw & 2u) >> 1u) | ((l_rw & 4u) << 1u));
        [[unroll]] for (UNI nb = 0u; nb < UNI(NBLK); ++nb) {
            uint k0 = b + nb * 8u + l_cl;
            uint k1 = k0 + 1u;
            uint c0 = min(k0, end1);
            uint c1 = min(k1, end1);
            f16vec4 kh0 = k[ki_base + c0 * kstep];
            f16vec4 kh1 = k[ki_base + c1 * kstep];
            float16_t m0 = (masked != 0u) ? mask[mi_row + c0] : F16(0.0);
            float16_t m1 = (masked != 0u) ? mask[mi_row + c1] : F16(0.0);
            m0 = SEL(k0 >= hi, F16(NINF), m0);
            m1 = SEL(k1 >= hi, F16(NINF), m1);
            bh[nb].x = m0;
            bh[nb].y = m1;

            // Single-instruction subgroup ballot gives per-key visibility across all 8 rows for V.
            uint b0 = BALLOT_X(TO_F32(m0) != NINF);
            uint b1 = BALLOT_X(TO_F32(m1) != NINF);
            uint chosen = SEL((l_rw & 1u) == 0u, b0, b1);
            v_vis_mask = SEL((chosen & col_m) != 0u, v_vis_mask | (1u << nb), v_vis_mask);

            vec4 kv0 = TO_VEC4(kh0);
            vec4 kv1 = TO_VEC4(kh1);
            CMC s = CMC(0.0);
            CMB kb;
            kb[0] = kv0.x; kb[1] = kv1.x; s = coopMatMulAdd(qf0, kb, s);
            kb[0] = kv0.y; kb[1] = kv1.y; s = coopMatMulAdd(qf1, kb, s);
            kb[0] = kv0.z; kb[1] = kv1.z; s = coopMatMulAdd(qf2, kb, s);
            kb[0] = kv0.w; kb[1] = kv1.w; s = coopMatMulAdd(qf3, kb, s);
            STORE_SH_S(buf, nb, l_id * 2u,      s[0]);
            STORE_SH_S(buf, nb, l_id * 2u + 1u, s[1]);
        }

        WG_BARRIER();

        // 2. Reduce partial S across all 4 subgroups and compute per-row running max.
        float m = peak;
        float sc0[NBLK], sc1[NBLK];
        [[unroll]] for (UNI nb = 0u; nb < UNI(NBLK); ++nb) {
            uint si = l_ln * 2u;
            float d0 = (LOAD_SH_S(buf, nb, si)        + LOAD_SH_S(buf, nb, si + 64u)) +
                       (LOAD_SH_S(buf, nb, si + 128u) + LOAD_SH_S(buf, nb, si + 192u));
            float d1 = (LOAD_SH_S(buf, nb, si + 1u)   + LOAD_SH_S(buf, nb, si + 65u)) +
                       (LOAD_SH_S(buf, nb, si + 129u) + LOAD_SH_S(buf, nb, si + 193u));
            float f0 = TO_F32(bh[nb].x);
            float f1 = TO_F32(bh[nb].y);
            sc0[nb] = SEL(f0 == NINF, NINF, fma(f0, LOG2E, d0));
            sc1[nb] = SEL(f1 == NINF, NINF, fma(f1, LOG2E, d1));
            m = max(m, max(sc0[nb], sc1[nb]));
        }
        m = max(m, subgroupShuffleXor(m, 1u));
        m = max(m, subgroupShuffleXor(m, 8u));

        // 3. Subgroup-uniform guard: keeps all 32 lanes active in shuffles and coopMatMulAdd.
        if (subgroupAny(m != NINF)) {
            float old = SEL(peak == NINF, 0.0, exp2(peak - m));
            float l_add = 0.0;
            CMA pmat[NBLK];
            [[unroll]] for (UNI nb = 0u; nb < UNI(NBLK); ++nb) {
                float w0 = SEL(sc0[nb] == NINF, 0.0, exp2(sc0[nb] - m));
                float w1 = SEL(sc1[nb] == NINF, 0.0, exp2(sc1[nb] - m));
                pmat[nb][0] = w0;
                pmat[nb][1] = w1;
                l_add = l_add + (w0 + w1);
            }
            l_add = l_add + subgroupShuffleXor(l_add, 1u);
            l_add = l_add + subgroupShuffleXor(l_add, 8u);
            sum = sum * old + l_add;
            peak = m;

            o0[0] = o0[0] * old; o0[1] = o0[1] * old;
            o1[0] = o1[0] * old; o1[1] = o1[1] * old;
            o2[0] = o2[0] * old; o2[1] = o2[1] * old;
            o3[0] = o3[0] * old; o3[1] = o3[1] * old;

            UNI vstep = vs.y >> 2u;
            [[unroll]] for (UNI nb = 0u; nb < UNI(NBLK); ++nb) {
                uint vr = vi_base + min(b + nb * 8u + l_rw, end1) * vstep;
                uvec2 vh0 = v[vr];
                uvec2 vh1 = v[vr + 4u];
                // Bitwise-zero fully hidden V rows before unpack so NaN/Inf poison becomes +0.0.
                uint vmask = SEL(((v_vis_mask >> nb) & 1u) != 0u, 0xffffffffu, 0u);
                vh0.x = vh0.x & vmask;
                vh0.y = vh0.y & vmask;
                vh1.x = vh1.x & vmask;
                vh1.y = vh1.y & vmask;
                CMB vb;
                vec2 p0 = unpackHalf2x16(vh0.x);
                vb[0] = p0.x; vb[1] = p0.y; o0 = coopMatMulAdd(pmat[nb], vb, o0);
                vec2 p1 = unpackHalf2x16(vh0.y);
                vb[0] = p1.x; vb[1] = p1.y; o1 = coopMatMulAdd(pmat[nb], vb, o1);
                vec2 p2 = unpackHalf2x16(vh1.x);
                vb[0] = p2.x; vb[1] = p2.y; o2 = coopMatMulAdd(pmat[nb], vb, o2);
                vec2 p3 = unpackHalf2x16(vh1.y);
                vb[0] = p3.x; vb[1] = p3.y; o3 = coopMatMulAdd(pmat[nb], vb, o3);
            }
        }
    }

    if (masked == 0u && lo >= hi)
        WG_BARRIER();
    uint l_id = LID;
    uint l_sg = l_id >> 5u;
    uint l_ln = l_id & 31u;
    uint l_rw = ((l_ln >> 1u) & 3u) | ((l_ln >> 2u) & 4u);
    uint l_ks = (l_ln & 1u) | ((l_ln >> 2u) & 2u);
    uint out_r = sh_out[l_rw];
    bool valid_out = (out_r & 0x80000000u) != 0u;
    uint slot = out_r & 0x7fffffffu;
#ifdef SPLIT
    uint base = slot * 130u;
    STORE_TEMP(valid_out && (l_sg == 0u) && (l_ks == 0u), base + 128u,
               SEL(peak == NINF, NINF, peak * LN2));
    STORE_TEMP(valid_out && (l_sg == 0u) && (l_ks == 0u), base + 129u, sum);
    uint ob = base + l_sg * 32u + l_ks * 4u;
    STORE_TEMP(valid_out, ob +  0u, o0[0]);
    STORE_TEMP(valid_out, ob +  1u, o0[1]);
    STORE_TEMP(valid_out, ob +  2u, o1[0]);
    STORE_TEMP(valid_out, ob +  3u, o1[1]);
    STORE_TEMP(valid_out, ob + 16u, o2[0]);
    STORE_TEMP(valid_out, ob + 17u, o2[1]);
    STORE_TEMP(valid_out, ob + 18u, o3[0]);
    STORE_TEMP(valid_out, ob + 19u, o3[1]);
#else
    float inv = SEL(sum > 0.0, 1.0 / sum, 0.0);
    uint ob = slot * 32u + l_sg * 8u + l_ks;
    vec4 y0 = vec4(o0[0], o0[1], o1[0], o1[1]) * inv;
    vec4 y1 = vec4(o2[0], o2[1], o3[0], o3[1]) * inv;
#ifdef GATE
    // Only read gate for valid rows so padding lanes never read past the Gate buffer.
    uint gb = SEL(valid_out, ob, 0u);
    y0 = GATED_MUL(y0, gate[gb]);
    y1 = GATED_MUL(y1, gate[gb + 4u]);
#endif
    STORE_D(valid_out, ob,      y0);
    STORE_D(valid_out, ob + 4u, y1);
#endif
}
