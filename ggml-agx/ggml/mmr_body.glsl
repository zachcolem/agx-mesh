// SPDX-License-Identifier: MIT
// Body of the register-fed matrix-unit kernels (see mmr.comp). This text is compiled twice: by glslc
// for the GPU, and as C++ by the CPU lane emulator (mmr_emu.h), which runs all 32 lanes of a subgroup
// in lockstep with the layout below. Keep to the common subset: UNI for values that are the same in
// every lane of a subgroup, component access by .x .y .z .w only, STORE_IF for predicated stores.
//
// AGX 8x8 layout (agx_nir_lower_cmat.c, layout_8), the same for the A, B and accumulator uses: lane l
// holds elements (row, col) and (row, col + 1) with
//     row = ((l >> 1) & 3) | ((l >> 2) & 4)        col = ((l & 1) << 1) | ((l >> 1) & 4)
// A is rows x K, B is K x columns. Product j of a 32-wide K step takes K = 4 kk + j for fragment
// index kk: a lane's A pair is weights 8 ks + j and 8 ks + 4 + j of its row (ks = col / 2), and its
// B pair is activation 4 row + j of its two columns, which is component j of one vec4 per column.

// Weights of row group r. With GU the first MR row groups are rows of gate and the rest the same
// rows of up; r is a constant once the row group loops are unrolled, so each use is one load.
#if GU
#define MMR_HEADER(r, i) ((r) < MR ? header[i] : header_up[i])
#define MMR_Q2(r, i) ((r) < MR ? q2[i] : q2_up[i])
#define MMR_D40(r, i) ((r) < MR ? w40[i].d : w40_up[i].d)
#define MMR_Q40(r, i, g) ((r) < MR ? w40[i].q[g] : w40_up[i].q[g])
#define MMR_RG(r) ((r) % MR)
#else
#define MMR_HEADER(r, i) header[i]
#define MMR_Q2(r, i) q2[i]
#define MMR_D40(r, i) w40[i].d
#define MMR_Q40(r, i, g) w40[i].q[g]
#define MMR_RG(r) r
#endif

// B fragments o .. o + 3 of one 32-wide K step from the lane's vec4 of each of its two columns.
#if PREC == 0
// Q4_K and Q4_0 weights come out of the fused dequantization scaled by 2^-24 (low nibbles) or
// 2^-20 (high nibbles, read directly from bits 4..7 without a >> 4 shift). The activations take
// the reciprocal factor (2^24 or 2^20) here, fused into the unavoidable register-pair transpose
// for simd_matrix_fmadd32: moving the factor onto the weights turns every fmul here into a mov
// (bitop) of the same or slightly higher cost while adding scale multiplies and register churn.
#if FMT == 4 || FMT == 40
#define MMR_XS(v, sc) ((v) * (sc))
#else
#define MMR_XS(v, sc) (v)
#endif
#define MMR_B(mb, ml, o, a, b, sc) \
    mb[o][0] = MMR_XS(a.x, sc); mb[o][1] = MMR_XS(b.x, sc); mb[o + 1u][0] = MMR_XS(a.y, sc); mb[o + 1u][1] = MMR_XS(b.y, sc); \
    mb[o + 2u][0] = MMR_XS(a.z, sc); mb[o + 2u][1] = MMR_XS(b.z, sc); mb[o + 3u][0] = MMR_XS(a.w, sc); mb[o + 3u][1] = MMR_XS(b.w, sc)
#elif PREC == 2
#define MMR_B(mb, ml, o, a, b, sc) { \
    OPT4 ha = OPT4(a), hb = OPT4(b); \
    mb[o][0] = ha.x; mb[o][1] = hb.x; mb[o + 1u][0] = ha.y; mb[o + 1u][1] = hb.y; \
    mb[o + 2u][0] = ha.z; mb[o + 2u][1] = hb.z; mb[o + 3u][0] = ha.w; mb[o + 3u][1] = hb.w; }
#else
// Each activation v goes in as two FP16 numbers, hi = round16(v) and lo = round16((v - hi) * 2^11).
// v - hi is exact in FP32 and at most half an FP16 ulp of v, so hi + 2^-11 lo is v to about 2^-22
// relative. The compiler takes float(float16_t(v)) for v itself, which would make every lo zero;
// adding a zero it cannot see (p.zero) keeps the rounded number.
#define MMR_HI(v) (OPT(v) + OPT(p.zero))
#define MMR_B(mb, ml, o, a, b, sc) { \
    OPT4 ha = OPT4(a) + OPT(p.zero), hb = OPT4(b) + OPT(p.zero); \
    OPT4 la = OPT4((a - vec4(ha)) * 2048.0), lb = OPT4((b - vec4(hb)) * 2048.0); \
    mb[o][0] = ha.x; mb[o][1] = hb.x; mb[o + 1u][0] = ha.y; mb[o + 1u][1] = hb.y; \
    mb[o + 2u][0] = ha.z; mb[o + 2u][1] = hb.z; mb[o + 3u][0] = ha.w; mb[o + 3u][1] = hb.w; \
    ml[o][0] = la.x; ml[o][1] = lb.x; ml[o + 1u][0] = la.y; ml[o + 1u][1] = lb.y; \
    ml[o + 2u][0] = la.z; ml[o + 2u][1] = lb.z; ml[o + 3u][0] = la.w; ml[o + 3u][1] = lb.w; }
#endif

// Product j of a K step, whose A pair is (a0, a1): t[o + c] += A B for every column group c. The
// column groups share the A fragment, which is what a wider tile saves.
#define MMR_MUL(t, o, mb, j, a0, a1) { \
    CMA ma; \
    ma[0] = a0; \
    ma[1] = a1; \
    [[unroll]] for (UNI mc = 0u; mc < MC; ++mc) \
        t[o + mc] = coopMatMulAdd(ma, mb[4u * mc + j], t[o + mc]); }

void main() {
    uint lane = LANE;
    UNI wr = p.swap != 0u ? WG_Y : WG_X;
    UNI wc = p.swap != 0u ? WG_X : WG_Y;
    UNI cbase = wc * (8u * MC);
    if (cbase >= p.cols)
        return;
    uint lrow = ((lane >> 1) & 3u) | ((lane >> 2) & 4u);
    uint lcol = ((lane & 1u) << 1) | ((lane >> 1) & 4u);
    uint ks = (lane & 1u) | ((lane >> 2) & 2u);
    // The lane's first column in each column group, and where its vec4 of that column and of the next
    // one start. Columns past the end read the last column. Their results are never stored.
    uint c0[MC], xi0[MC], xi1[MC];
    [[unroll]] for (UNI c = 0u; c < MC; ++c) {
        c0[c] = cbase + 8u * c + lcol;
        xi0[c] = min(c0[c], p.cols - 1u) * p.xs + lrow;
        xi1[c] = min(c0[c] + 1u, p.cols - 1u) * p.xs + lrow;
    }
    uint row = wr * (8u * MR) + lrow;

    // Row group r, column group c: acc[r * MC + c]. With GU, row groups MR .. 2 MR - 1 are the rows of
    // the first MR in the up matrix.
    CMC acc[MRT * MC];
    [[unroll]] for (UNI i = 0u; i < MRT * MC; ++i)
        acc[i] = CMC(0.0);

#if FMT == 4
    // Q4_K. A 256-weight block is a 16-byte header (d, dmin, twelve bytes of 6-bit scales and mins)
    // and 128 bytes of nibbles in four 32-byte groups; byte l of group g holds weight 64 g + l in its
    // low nibble and 64 g + 32 + l in its high one. Each 32-wide K step loads its activations once
    // and visits the MR row groups in turn; a row group keeps its header for half a block and its
    // two payload words for the two K steps of a group.
    //
    // Nibbles, scales and mins are read as binary16: a small integer v is the subnormal v * 2^-24,
    // which FP32 arithmetic takes without a conversion instruction.
    UNI blocks = p.k >> 8;
    UNI rstep = blocks * 72u;
    // The lane's block header in 16-byte units, and its first payload words in 8-byte units.
    uint hi = row * blocks * 9u;
    uint qi = 2u * hi + 2u + ks;
#if PREC != 0
    CMA ones;
    ones[0] = OPT(1.0);
    ones[1] = OPT(1.0);
#endif
    [[dont_unroll]] for (UNI b = 0u; b < blocks; ++b) {
        [[unroll]] for (UNI hf = 0u; hf < 2u; ++hf) {
            // d and dmin, and the four scales and four mins of this half block, one per byte.
            uint hd[MRT], hs[MRT], hm[MRT];
            [[unroll]] for (UNI r = 0u; r < MRT; ++r) {
                uvec4 h = MMR_HEADER(r, hi + MMR_RG(r) * rstep);
                hd[r] = h.x;
                if (hf == 0u) {
                    hs[r] = h.y;
                    hm[r] = h.z;
                } else {
                    hs[r] = (h.w & p.low4) | ((h.y >> 2) & p.top2);
                    hm[r] = ((h.w >> 4) & p.low4) | ((h.z >> 2) & p.top2);
                }
            }
            [[unroll]] for (UNI g = 0u; g < 2u; ++g) {
                uvec2 q[MRT];
                [[unroll]] for (UNI r = 0u; r < MRT; ++r)
                    q[r] = MMR_Q2(r, qi + 4u * (2u * hf + g) + MMR_RG(r) * (2u * rstep));
                [[unroll]] for (UNI pl = 0u; pl < 2u; ++pl) {
                    CMB mb[4 * MC];
#if PREC == 1
                    CMB ml[4 * MC];
#endif
#if PREC != 0
                    CMC sx[MC];
#endif
                    [[unroll]] for (UNI c = 0u; c < MC; ++c) {
                        vec4 v0 = x[xi0[c]], v1 = x[xi1[c]];
                        xi0[c] += 8u;
                        xi1[c] += 8u;
                        MMR_B(mb, ml, 4u * c, v0, v1, pl == 0u ? p.xscale : p.xscale4);
#if PREC != 0
                        // FP16 operands cannot hold a dequantized weight, so the nibbles go in as they
                        // are and the min term needs the column sums of the K step: a product with an
                        // all-ones A gives every lane the sums of its own two columns.
                        float s0 = (v0.x + v0.y) + (v0.z + v0.w), s1 = (v1.x + v1.y) + (v1.z + v1.w);
                        CMB pb;
#if PREC == 1
                        pb[0] = MMR_HI(s0); pb[1] = MMR_HI(s1);
#else
                        pb[0] = OPT(s0); pb[1] = OPT(s1);
#endif
                        sx[c] = CMC(0.0);
                        sx[c] = coopMatMulAdd(ones, pb, sx[c]);
#if PREC == 1
                        {
                            CMB pq;
                            CMC sq = CMC(0.0);
                            pq[0] = OPT((s0 - float(pb[0])) * 2048.0);
                            pq[1] = OPT((s1 - float(pb[1])) * 2048.0);
                            sq = coopMatMulAdd(ones, pq, sq);
                            sx[c][0] = fma(p.split, sq[0], sx[c][0]);
                            sx[c][1] = fma(p.split, sq[1], sx[c][1]);
                        }
#endif
#endif
                    }
                    UNI sh = 8u * (2u * g + pl);
                    [[unroll]] for (UNI r = 0u; r < MRT; ++r) {
                        vec2 dd = unpackHalf2x16(hd[r]);
#if PREC == 0
                        // Nibbles of bytes (0, 2) and (1, 3) of each payload word. For pl == 1 the
                        // high nibbles stay in bits 4..7 (0x00f000f0 -> q * 2^-20 subnormals, exact,
                        // avoiding the >> 4 shift), and 6-bit mins shift into bits 4..9 (0x03f0 ->
                        // min * 2^-20 subnormals, exact since 63 * 16 = 1008 < 1024). Activations of
                        // pl == 1 carry 2^20 (p.xscale4), so ds = d * scale is shared across pl = 0,1
                        // and every weight is bit-exact against dequantize().
                        uint m0 = pl == 0u ? (q[r].x & p.lo) : (q[r].x & p.lo4);
                        uint m1 = pl == 0u ? ((q[r].x >> 8) & p.lo) : ((q[r].x & p.hi4) >> 8);
                        uint m2 = pl == 0u ? (q[r].y & p.lo) : (q[r].y & p.lo4);
                        uint m3 = pl == 0u ? ((q[r].y >> 8) & p.lo) : ((q[r].y & p.hi4) >> 8);
                        uint msub = pl == 0u ? ((hm[r] >> sh) & 63u) : ((hm[r] >> (16u * g + 4u)) & p.mask3f0);
                        float dm = dd.y * unpackHalf2x16(msub).x;
                        float ds = (dd.x * unpackHalf2x16((hs[r] >> sh) & 63u).x) * p.xscale;
                        vec2 a0 = unpackHalf2x16(m0), a1 = unpackHalf2x16(m1);
                        vec2 a2 = unpackHalf2x16(m2), a3 = unpackHalf2x16(m3);
                        MMR_MUL(acc, r * MC, mb, 0u, fma(ds, a0.x, -dm), fma(ds, a2.x, -dm));
                        MMR_MUL(acc, r * MC, mb, 1u, fma(ds, a1.x, -dm), fma(ds, a3.x, -dm));
                        MMR_MUL(acc, r * MC, mb, 2u, fma(ds, a0.y, -dm), fma(ds, a2.y, -dm));
                        MMR_MUL(acc, r * MC, mb, 3u, fma(ds, a1.y, -dm), fma(ds, a3.y, -dm));
#else
                        // Nibbles of bytes (0, 2) and (1, 3) of each payload word.
                        uint w0 = q[r].x >> (4u * pl), w1 = q[r].y >> (4u * pl);
                        uint m0 = w0 & p.lo, m1 = (w0 >> 8) & p.lo, m2 = w1 & p.lo, m3 = (w1 >> 8) & p.lo;
                        float dm = dd.y * unpackHalf2x16((hm[r] >> sh) & 63u).x;
                        // Nibbles as ordinary FP16 numbers; d scale and dmin min both times 2^-24.
                        float ds = dd.x * unpackHalf2x16((hs[r] >> sh) & 63u).x;
                        OPT a0x = OPT(uint16_t(m0)), a0y = OPT(uint16_t(m0 >> 16));
                        OPT a1x = OPT(uint16_t(m1)), a1y = OPT(uint16_t(m1 >> 16));
                        OPT a2x = OPT(uint16_t(m2)), a2y = OPT(uint16_t(m2 >> 16));
                        OPT a3x = OPT(uint16_t(m3)), a3y = OPT(uint16_t(m3 >> 16));
                        CMC t[MC];
                        [[unroll]] for (UNI c = 0u; c < MC; ++c)
                            t[c] = CMC(0.0);
                        MMR_MUL(t, 0u, mb, 0u, a0x, a2x); MMR_MUL(t, 0u, mb, 1u, a1x, a3x);
                        MMR_MUL(t, 0u, mb, 2u, a0y, a2y); MMR_MUL(t, 0u, mb, 3u, a1y, a3y);
#if PREC == 1
                        CMC tq[MC];
                        [[unroll]] for (UNI c = 0u; c < MC; ++c)
                            tq[c] = CMC(0.0);
                        MMR_MUL(tq, 0u, ml, 0u, a0x, a2x); MMR_MUL(tq, 0u, ml, 1u, a1x, a3x);
                        MMR_MUL(tq, 0u, ml, 2u, a0y, a2y); MMR_MUL(tq, 0u, ml, 3u, a1y, a3y);
#endif
                        [[unroll]] for (UNI c = 0u; c < MC; ++c) {
#if PREC == 1
                            t[c][0] = fma(p.split, tq[c][0], t[c][0]);
                            t[c][1] = fma(p.split, tq[c][1], t[c][1]);
#endif
                            acc[r * MC + c][0] = fma(ds, t[c][0], fma(-dm, sx[c][0], acc[r * MC + c][0]));
                            acc[r * MC + c][1] = fma(ds, t[c][1], fma(-dm, sx[c][1], acc[r * MC + c][1]));
                        }
#endif
                    }
                }
            }
        }
        hi += 9u;
        qi += 18u;
    }
#if GU == 0
    [[unroll]] for (UNI i = 0u; i < MR * MC; ++i) {
        uint yr = row + (i / MC) * 8u, yc = c0[i % MC];
#if PREC == 0
        STORE_IF(yc < p.cols, y, yc * p.ys + yr, acc[i][0]);
        STORE_IF(yc + 1u < p.cols, y, (yc + 1u) * p.ys + yr, acc[i][1]);
#else
        STORE_IF(yc < p.cols, y, yc * p.ys + yr, acc[i][0] * p.scale);
        STORE_IF(yc + 1u < p.cols, y, (yc + 1u) * p.ys + yr, acc[i][1] * p.scale);
#endif
    }
#endif
#elif FMT == 40
    // Q4_0. A 32-weight block is a half-precision d and 16 bytes; byte l holds weight l in its low
    // nibble and weight 16 + l in its high one, and a weight is d (q - 8). Two blocks make two K
    // steps: the first takes the low nibbles of both blocks and the second the high ones, so a lane
    // loads its d and its 8 bytes once per pair of blocks and uses every nibble it loaded. A lane's
    // block is the first of the pair for ks < 2 and the second otherwise, and its bytes are 8 (ks & 1)
    // onwards. That reorders K within the pair, which the activations follow: fragment kk of step s
    // is weights 16 s + 4 kk onwards for kk < 4 and 16 s + 4 kk + 16 onwards for the rest.
    //
    // The nibbles are read as binary16 like those of Q4_K: q is the subnormal q 2^-24. With dm = d 2^-21
    // one FMA per weight gives d (q - 8) 2^-24, which is exact: the number the reference dequantizer
    // stores, at the scale the activations take back.
    UNI pairs = p.k >> 6;
    UNI rstep = (p.k >> 5) * 8u;
    uint wb = row * (p.k >> 5) + (ks >> 1);
    [[unroll]] for (UNI c = 0u; c < MC; ++c) {
        xi0[c] += lrow & 4u;
        xi1[c] += lrow & 4u;
    }
    [[dont_unroll]] for (UNI b = 0u; b < pairs; ++b) {
        uint q0[MRT], q1[MRT];
        float ds[MRT];
        [[unroll]] for (UNI r = 0u; r < MRT; ++r) {
            uint blk = wb + MMR_RG(r) * rstep;
            // Four halfwords land in two registers, which are the two words of the lane's 8 bytes.
            u16vec4 h = MMR_Q40(r, blk, ks & 1u);
            q0[r] = pack32(u16vec2(h.x, h.y));
            q1[r] = pack32(u16vec2(h.z, h.w));
            ds[r] = unpackHalf2x16(uint(MMR_D40(r, blk))).x;
        }
        [[unroll]] for (UNI s = 0u; s < 2u; ++s) {
            CMB mb[4 * MC];
            [[unroll]] for (UNI c = 0u; c < MC; ++c) {
                vec4 v0 = x[xi0[c] + 4u * s], v1 = x[xi1[c] + 4u * s];
                MMR_B(mb, ml, 4u * c, v0, v1, s == 0u ? p.xscale : p.xscale4);
            }
            [[unroll]] for (UNI r = 0u; r < MRT; ++r) {
                // Nibbles of bytes (0, 2) and (1, 3) of each word, as in Q4_K: for s == 1 high
                // nibbles stay in bits 4..7 (2^-20 subnormals), avoiding the >> 4 shift.
                uint m0 = s == 0u ? (q0[r] & p.lo) : (q0[r] & p.lo4);
                uint m1 = s == 0u ? ((q0[r] >> 8) & p.lo) : ((q0[r] & p.hi4) >> 8);
                uint m2 = s == 0u ? (q1[r] & p.lo) : (q1[r] & p.lo4);
                uint m3 = s == 0u ? ((q1[r] >> 8) & p.lo) : ((q1[r] & p.hi4) >> 8);
                float dmr = ds[r] * (s == 0u ? p.eight : p.eight4);
                vec2 a0 = unpackHalf2x16(m0), a1 = unpackHalf2x16(m1);
                vec2 a2 = unpackHalf2x16(m2), a3 = unpackHalf2x16(m3);
                MMR_MUL(acc, r * MC, mb, 0u, fma(ds[r], a0.x, -dmr), fma(ds[r], a2.x, -dmr));
                MMR_MUL(acc, r * MC, mb, 1u, fma(ds[r], a1.x, -dmr), fma(ds[r], a3.x, -dmr));
                MMR_MUL(acc, r * MC, mb, 2u, fma(ds[r], a0.y, -dmr), fma(ds[r], a2.y, -dmr));
                MMR_MUL(acc, r * MC, mb, 3u, fma(ds[r], a1.y, -dmr), fma(ds[r], a3.y, -dmr));
            }
        }
        [[unroll]] for (UNI c = 0u; c < MC; ++c) {
            xi0[c] += 16u;
            xi1[c] += 16u;
        }
        wb += 2u;
    }
#if GU == 0
    [[unroll]] for (UNI i = 0u; i < MR * MC; ++i) {
        uint yr = row + (i / MC) * 8u, yc = c0[i % MC];
        STORE_IF(yc < p.cols, y, yc * p.ys + yr, acc[i][0]);
        STORE_IF(yc + 1u < p.cols, y, (yc + 1u) * p.ys + yr, acc[i][1]);
    }
#endif
#else
    // Q8_0. A 32-weight block is a half-precision d and 32 signed bytes; the lane's 8 bytes come in
    // one four-halfword load, the even ones in the low bytes.
    UNI blocks = p.k >> 5;
    UNI rstep = blocks * 8u;
    uint wb = row * blocks;
    [[dont_unroll]] for (UNI b = 0u; b < blocks; ++b) {
        CMB mb[4 * MC];
#if PREC == 1
        CMB ml[4 * MC];
#endif
        [[unroll]] for (UNI c = 0u; c < MC; ++c) {
            vec4 v0 = x[xi0[c]], v1 = x[xi1[c]];
            xi0[c] += 8u;
            xi1[c] += 8u;
            MMR_B(mb, ml, 4u * c, v0, v1, p.xscale);
        }
        [[unroll]] for (UNI r = 0u; r < MR; ++r) {
            uint blk = wb + r * rstep;
            float d = unpackHalf2x16(uint(w[blk].d)).x;
            i16vec4 q = w[blk].q[ks];
            OPT4 lo = OPT4(i8vec4(q)), up = OPT4(i8vec4(q >> 8));
            CMC t[MC];
            [[unroll]] for (UNI c = 0u; c < MC; ++c)
                t[c] = CMC(0.0);
            MMR_MUL(t, 0u, mb, 0u, lo.x, lo.z); MMR_MUL(t, 0u, mb, 1u, up.x, up.z);
            MMR_MUL(t, 0u, mb, 2u, lo.y, lo.w); MMR_MUL(t, 0u, mb, 3u, up.y, up.w);
#if PREC == 1
            CMC tlo[MC];
            [[unroll]] for (UNI c = 0u; c < MC; ++c)
                tlo[c] = CMC(0.0);
            MMR_MUL(tlo, 0u, ml, 0u, lo.x, lo.z); MMR_MUL(tlo, 0u, ml, 1u, up.x, up.z);
            MMR_MUL(tlo, 0u, ml, 2u, lo.y, lo.w); MMR_MUL(tlo, 0u, ml, 3u, up.y, up.w);
#endif
            [[unroll]] for (UNI c = 0u; c < MC; ++c) {
#if PREC == 1
                t[c][0] = fma(p.split, tlo[c][0], t[c][0]);
                t[c][1] = fma(p.split, tlo[c][1], t[c][1]);
#endif
                acc[r * MC + c][0] = fma(d, t[c][0], acc[r * MC + c][0]);
                acc[r * MC + c][1] = fma(d, t[c][1], acc[r * MC + c][1]);
            }
        }
        wb += 1u;
    }
    [[unroll]] for (UNI i = 0u; i < MR * MC; ++i) {
        uint yr = row + (i / MC) * 8u, yc = c0[i % MC];
        STORE_IF(yc < p.cols, y, yc * p.ys + yr, acc[i][0]);
        STORE_IF(yc + 1u < p.cols, y, (yc + 1u) * p.ys + yr, acc[i][1]);
    }
#endif
#if GU
    // SwiGLU of the two sums, the expression of the element kernel (tensor.comp, operation 8). p.glu
    // 1 and 2 store the gate and the up products instead, which a check can compare bit for bit.
    [[unroll]] for (UNI i = 0u; i < MR * MC; ++i) {
        uint yr = row + (i / MC) * 8u, yc = c0[i % MC];
        float g0 = acc[i][0], g1 = acc[i][1], u0 = acc[MR * MC + i][0], u1 = acc[MR * MC + i][1];
        float o0 = p.glu == 0u ? (g0 / (1.0 + exp(-g0))) * u0 : (p.glu == 1u ? g0 : u0);
        float o1 = p.glu == 0u ? (g1 / (1.0 + exp(-g1))) * u1 : (p.glu == 1u ? g1 : u1);
        STORE_IF(yc < p.cols, y, yc * p.ys + yr, o0);
        STORE_IF(yc + 1u < p.cols, y, (yc + 1u) * p.ys + yr, o1);
    }
#endif
}

// The emulator includes this text once per kernel.
#undef MMR_HEADER
#undef MMR_Q2
#undef MMR_D40
#undef MMR_Q40
#undef MMR_RG
#undef MMR_XS
#undef MMR_HI
#undef MMR_B
#undef MMR_MUL
