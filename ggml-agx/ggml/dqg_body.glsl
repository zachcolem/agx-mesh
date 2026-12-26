// SPDX-License-Identifier: MIT
// Body of the decode-once dense kernels (see dqg.comp). This text is compiled twice: by glslc for the
// GPU, and as C++ by the CPU lane emulator (dqg_emu.h), which runs all 32 lanes of a subgroup in
// lockstep. Keep to the common subset: UNI for values that are the same in every lane of a subgroup,
// component access by .x .y .z .w only, STORE1 and STORE4 for stores.
//
// AGX 8x8 layout (agx_nir_lower_cmat.c, layout_8), the same for the A, B and accumulator uses: lane l
// holds elements (row, col) and (row, col + 1) with
//     row = ((l >> 1) & 3) | ((l >> 2) & 4)        col = ((l & 1) << 1) | ((l >> 1) & 4)
// A is rows x K, B is K x columns. Product j of a 32-wide K step takes K = 4 kk + j for fragment
// index kk: a lane's A pair is weights 8 ks + j and 8 ks + 4 + j of its row (ks = col / 2), and its
// B pair is activation 4 row + j of its two columns.
//
// Slab layout. A slab row is one row of the matrix, 16 bytes for every 8 weights: group 4 s + ks
// holds weights 32 s + 8 ks .. + 7 of the row as four words, word j = FP16 of weight j in the low
// half and of weight 4 + j in the high half. A lane (row, ks) of row group r therefore loads its four
// A pairs of K step s with one 16-byte load at
//     (first row of the tile + 8 r + row) * srow + 4 s + ks
// and stores them with one 16-byte store when it decodes. No lane reads a group another lane of its
// subgroup wrote, and in KIND 2 none that another subgroup wrote.
//
// Activation pairs (XH). Columns 2 P and 2 P + 1 share 16 bytes for every 4 consecutive K: word j
// holds FP16 of K = 4 q + j of the even column in its low half and of the odd column in its high
// half, at P * xs + q. A lane (row, col) loads its four B pairs of a K step with one 16-byte load.

// B fragments o .. o + 3 of one 32-wide K step.
#if XH
// FP16 activations in pairs of columns: the lane's 16 bytes are 4 K of its two columns.
#define DQG_B(mb, o, i0, i1) { \
    uvec4 bw = xh[i0]; \
    DQG_PAIR(mb[o], bw.x); DQG_PAIR(mb[o + 1u], bw.y); DQG_PAIR(mb[o + 2u], bw.z); DQG_PAIR(mb[o + 3u], bw.w); }
#else
// FP32 activations, rounded to FP16 here: the lane's vec4 of each of its two columns.
#define DQG_B(mb, o, i0, i1) { \
    vec4 v0 = x[i0], v1 = x[i1]; \
    f16vec4 ha = f16vec4(v0), hb = f16vec4(v1); \
    mb[o][0] = ha.x; mb[o][1] = hb.x; mb[o + 1u][0] = ha.y; mb[o + 1u][1] = hb.y; \
    mb[o + 2u][0] = ha.z; mb[o + 2u][1] = hb.z; mb[o + 3u][0] = ha.w; mb[o + 3u][1] = hb.w; }
#endif

// Product j of a K step, whose A pair is the two halves of a slab word: t[o + c] += A B for every
// column group c.
#define DQG_MUL(t, o, mb, j, word) { \
    CMA ma; \
    DQG_PAIR(ma, word); \
    [[unroll]] for (UNI mc = 0u; mc < MC; ++mc) \
        t[o + mc] = coopMatMulAdd(ma, mb[4u * mc + j], t[o + mc]); }

#if KIND == 3
// Activations to FP16 pairs: the subgroup's pair of columns, 128 K a turn (one vec4 of each column
// per lane). p.xs is the column stride of both buffers in 16-byte units, K / 4.
void main() {
    uint lane = LANE;
    uint xo = WG_X * p.xs + lane;
    uint xa = xo + WG_X * p.xs;
    [[dont_unroll]] for (UNI i = 0u; i < p.blocks; ++i) {
        vec4 a = x[xa], b = x[xa + p.xs];
        STORE4(xh, xo, DQG_PACK(a.x, b.x), DQG_PACK(a.y, b.y), DQG_PACK(a.z, b.z), DQG_PACK(a.w, b.w));
        xa += 32u;
        xo += 32u;
    }
}
#else
void main() {
    uint lane = LANE;
    uint lrow = ((lane >> 1) & 3u) | ((lane >> 2) & 4u);
    uint ks = (lane & 1u) | ((lane >> 2) & 2u);
#if KIND != 1
    uint lcol = ((lane & 1u) << 1) | ((lane >> 1) & 4u);
#endif
#if KIND == 0
    UNI wr = p.swap != 0u ? WG_Y : WG_X;
    UNI wc = p.swap != 0u ? WG_X : WG_Y;
    if (wc * (8u * MC) >= p.cols)
        return;
    UNI srow = p.srow;
#elif KIND == 1
    UNI wr = WG_X;
    UNI srow = p.srow;
#elif FMT == 16
    // The whole matrix is the slab.
    UNI wr = WG_X;
    UNI srow = p.k >> 3;
#else
    // The subgroup's own piece of the scratch: its 8 MR rows of one 256-wide block.
    UNI wr = WG_X;
    UNI srow = 32u;
#endif
    // The lane's first group of the slab, in row group 0.
#if KIND == 2 && FMT == 16
    uint sb = (p.wrow + wr * (8u * MR) + lrow) * srow + p.wblk * 32u + ks;
#else
    uint sb = (wr * (8u * MR) + lrow) * srow + ks;
#endif
#if KIND == 2 && FMT != 16
    // The multiply takes the row stride from the push block (32 here as well). With the constant,
    // the 32 addresses of the decode's stores would be kept in registers for its loads, across the
    // whole multiply.
    UNI mrow = p.srow;
    uint mb0 = (wr * (8u * MR) + lrow) * mrow + ks;
#else
#define mrow srow
#define mb0 sb
#endif
#if KIND != 1
    // Its row of the results in row group 0, and its vec4 of a column in K step 0.
    uint yrow = wr * (8u * MR) + lrow;
    uint xk = lrow;
#endif

#if KIND != 0 && FMT != 16
#if FMT == 4
    // Q4_K. A 256-weight block is a 16-byte header (d, dmin, twelve bytes of 6-bit scales and mins)
    // and 128 bytes of nibbles in four 32-byte groups; byte l of group g holds weight 64 g + l in its
    // low nibble and 64 g + 32 + l in its high one. The lane's block header is counted in 16-byte
    // units and its payload words in 8-byte units.
    UNI wblocks = p.k >> 8;
    UNI rstep = wblocks * 72u;
    uint hi = ((p.wrow + wr * (8u * MR) + lrow) * wblocks + p.wblk) * 9u;
    uint qi = 2u * hi + 2u + ks;
#else
    // Q8_0. A 32-weight block is a half-precision d and 32 signed bytes; the lane's 8 bytes come in
    // one four-halfword load, the even ones in the low bytes.
    UNI wblocks = p.k >> 5;
    UNI rstep = wblocks * 8u;
    uint wb = (p.wrow + wr * (8u * MR) + lrow) * wblocks + p.wblk * 8u;
#endif
#endif

#if KIND != 1
    // Sums that start in this dispatch start from zero: the results take the zeros first, and every
    // block then continues from what the results hold.
    if (p.first != 0u) {
        float none = 0.0;
#if KIND == 2
        [[dont_unroll]] for (UNI cfirst = 0u; cfirst < p.cols; cfirst += 8u * MC) {
#else
        UNI cfirst = wc * (8u * MC);
        {
#endif
            uint yi = (cfirst + lcol) * p.yt + yrow;
            [[unroll]] for (UNI i = 0u; i < MR * MC; ++i) {
                UNI yo = (i / MC) * 8u;
                STORE1(y, yi + (8u * (i % MC)) * p.yt + yo, none);
                STORE1(y, yi + (8u * (i % MC) + 1u) * p.yt + yo, none);
            }
        }
    }
#endif

    [[dont_unroll]] for (UNI b = 0u; b < p.blocks; ++b) {
#if KIND == 2 && FMT != 16
        UNI so = 0u;
#else
        UNI so = 32u * b;
#endif

#if KIND != 0 && FMT != 16
        // Decode: the lane's 8 weights of every K step of the block, in each of its MR row groups.
#if FMT == 4
        // Nibbles, scales and mins are read as binary16: a small integer v is the subnormal v * 2^-24,
        // which FP32 arithmetic takes without a conversion instruction. With ds = d scale 2^24 and
        // dm = dmin min, one FMA per weight gives d scale q - dmin min rounded to FP32, the number the
        // stock dequantizer stores (its product d scale q is exact). DQG_PACK rounds that to FP16.
        [[unroll]] for (UNI hf = 0u; hf < 2u; ++hf) {
            // d and dmin, and the four scales and four mins of this half block, one per byte.
            uint hd[MR], hs[MR], hm[MR];
            [[unroll]] for (UNI r = 0u; r < MR; ++r) {
                uvec4 h = header[hi + r * rstep];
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
                [[unroll]] for (UNI r = 0u; r < MR; ++r) {
                    uvec2 q = q2[qi + 4u * (2u * hf + g) + r * (2u * rstep)];
                    vec2 dd = unpackHalf2x16(hd[r]);
                    [[unroll]] for (UNI pl = 0u; pl < 2u; ++pl) {
                        UNI sh = 8u * (2u * g + pl);
                        UNI st = 4u * hf + 2u * g + pl;
                        // Nibbles of bytes (0, 2) and (1, 3) of each payload word.
                        uint w0 = q.x >> (4u * pl), w1 = q.y >> (4u * pl);
                        uint m0 = w0 & p.lo, m1 = (w0 >> 8) & p.lo, m2 = w1 & p.lo, m3 = (w1 >> 8) & p.lo;
                        float dm = (dd.y * unpackHalf2x16((hm[r] >> sh) & 63u).x) * p.s24;
                        float ds = (dd.x * unpackHalf2x16((hs[r] >> sh) & 63u).x) * p.s48;
                        vec2 a0 = unpackHalf2x16(m0), a1 = unpackHalf2x16(m1);
                        vec2 a2 = unpackHalf2x16(m2), a3 = unpackHalf2x16(m3);
                        STORE4(slab, sb + so + r * (8u * srow) + 4u * st,
                               DQG_PACK(fma(ds, a0.x, -dm), fma(ds, a2.x, -dm)),
                               DQG_PACK(fma(ds, a1.x, -dm), fma(ds, a3.x, -dm)),
                               DQG_PACK(fma(ds, a0.y, -dm), fma(ds, a2.y, -dm)),
                               DQG_PACK(fma(ds, a1.y, -dm), fma(ds, a3.y, -dm)));
                    }
                }
            }
        }
        hi += 9u;
        qi += 18u;
#else
        // d q is exact in FP32 (11 by 7 bits), so one rounding to FP16 is all there is.
        [[unroll]] for (UNI st = 0u; st < 8u; ++st) {
            [[unroll]] for (UNI r = 0u; r < MR; ++r) {
                uint blk = wb + r * rstep + st;
                float d = unpackHalf2x16(uint(w[blk].d)).x;
                i16vec4 q = w[blk].q[ks];
                vec4 lo = vec4(i8vec4(q)) * d, up = vec4(i8vec4(q >> 8)) * d;
                STORE4(slab, sb + so + r * (8u * srow) + 4u * st,
                       DQG_PACK(lo.x, lo.z), DQG_PACK(up.x, up.z), DQG_PACK(lo.y, lo.w), DQG_PACK(up.y, up.w));
            }
        }
        wb += 8u;
#endif
#endif

#if KIND != 1
        // Multiply: the 8 K steps of the block for one group of 8 MC columns, straight through. The
        // sums come from the results and go back there, so nothing but indices is carried round a
        // loop, and every address is the lane's one index plus a multiple of a stride.
#if KIND == 2
        [[dont_unroll]] for (UNI cfirst = 0u; cfirst < p.cols; cfirst += 8u * MC) {
#else
        UNI cfirst = wc * (8u * MC);
        {
#endif
            // The lane's first column of the group: its result in row group 0 and its activations
            // of K step 0.
            uint yi = (cfirst + lcol) * p.ys + yrow;
#if XH
            uint xi = ((cfirst + lcol) >> 1) * p.xs + xk;
#else
            uint xi = (cfirst + lcol) * p.xs + xk;
#endif
            CMC acc[MR * MC];
            [[unroll]] for (UNI i = 0u; i < MR * MC; ++i) {
                UNI yo = (i / MC) * 8u;
                acc[i][0] = y[yi + (8u * (i % MC)) * p.ys + yo];
                acc[i][1] = y[yi + (8u * (i % MC) + 1u) * p.ys + yo];
            }
            [[unroll]] for (UNI st = 0u; st < 8u; ++st) {
                CMB mb[4 * MC];
                [[unroll]] for (UNI c = 0u; c < MC; ++c) {
#if XH
                    DQG_B(mb, 4u * c, xi + (4u * c) * p.xs + 8u * st, 0u);
#else
                    DQG_B(mb, 4u * c, xi + (8u * c) * p.xs + 8u * st, xi + (8u * c + 1u) * p.xs + 8u * st);
#endif
                }
                [[unroll]] for (UNI r = 0u; r < MR; ++r) {
                    uvec4 aw = slab[mb0 + so + r * (8u * mrow) + 4u * st];
                    DQG_MUL(acc, r * MC, mb, 0u, aw.x);
                    DQG_MUL(acc, r * MC, mb, 1u, aw.y);
                    DQG_MUL(acc, r * MC, mb, 2u, aw.z);
                    DQG_MUL(acc, r * MC, mb, 3u, aw.w);
                }
            }
            // p.yt is p.ys again. Written with p.ys, the 32 addresses of the loads above would be
            // kept in registers for these stores, across all the matrix instructions.
            [[unroll]] for (UNI i = 0u; i < MR * MC; ++i) {
                UNI yo = (i / MC) * 8u;
                STORE1(y, yi + (8u * (i % MC)) * p.yt + yo, acc[i][0]);
                STORE1(y, yi + (8u * (i % MC) + 1u) * p.yt + yo, acc[i][1]);
            }
        }
        xk += 64u;
#endif
    }
}

#undef mrow
#undef mb0
#endif

// The emulator includes this text once per kernel.
#undef DQG_B
#undef DQG_MUL
