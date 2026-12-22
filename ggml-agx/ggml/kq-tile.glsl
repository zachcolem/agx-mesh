// SPDX-License-Identifier: MIT
// Weight staging for the K-quant cooperative expert tile. Upstream's loader decodes four (Q4_K, Q5_K) or two
// (Q6_K) weights per call and repeats the block header and scale work each time. Here two threads share
// a row: each decodes 16 consecutive weights of the row's current 32-wide K block, which lie under one
// scale. The expressions that produce each half value are upstream's, so the staged tile is the same.
// K-quants need BLOCK_SIZE == 2 * BM, BK == 32 and K a multiple of 256. Q8_0 takes 2 or 4 threads a row.
// w_tile is the weight index of the tile's first row at the current K block. A row past the end of the
// matrix (dense edge tiles) reads the tile's first row, as the edge-clamped upstream source does.
void load_a_tile(const uint w_tile, const uint first_row)
{
    const uint per_row = BLOCK_SIZE / BM;
    const uint r = gl_LocalInvocationID.x / per_row, h = gl_LocalInvocationID.x % per_row;
    const uint w0 = w_tile + (first_row + r < p.M ? r : 0u) * p.stride_a;
    if (MmTypeA == GGML_TYPE_Q8_0) {
        const uint ib = w0 / 32;
        const float d = float(a_q8_0_p16.data[ib].d);
        [[unroll]] for (uint g = 0; g < 8 / per_row; g++) {
            const uint iqs = h * (8 / per_row) + g; // four weights
            const i8vec2 v0 = unpack8(int32_t(a_q8_0_p16.data[ib].qs[2 * iqs])).xy;
            const i8vec2 v1 = unpack8(int32_t(a_q8_0_p16.data[ib].qs[2 * iqs + 1])).xy;
            const vec4 v = vec4(v0.x, v0.y, v1.x, v1.y) * d;
            store_a(r, iqs * 2, FLOAT_TYPEV2(v.xy));
            store_a(r, iqs * 2 + 1, FLOAT_TYPEV2(v.zw));
        }
        return;
    }
    const uint ib = w0 / 256;
    if (MmTypeA == GGML_TYPE_Q6_K) {
        const uint sub = (w0 % 256) / 32; // 0..7
        const uint n = sub / 4, c = sub % 4;
        const uint b = (c / 2) * 4, qhshift = c * 2;
        const uint is = 8 * n + qhshift + h;
        const float dscale = float(a_q6_k.data[ib].d) * float(a_q6_k.data[ib].scales[is]);
        [[unroll]] for (uint g = 0; g < 8; g++) {
            const uint qsi = n * 32 + (c % 2) * 16 + h * 8 + g;
            const uint qhi = n * 16 + h * 8 + g;
            const uint ql = (uint(a_q6_k_p16.data[ib].ql[qsi]) >> b) & 0x0F0F;
            const uint qh = (uint(a_q6_k_p16.data[ib].qh[qhi]) >> qhshift) & 0x0303;
            const vec2 q = (vec2(unpack8(ql | (qh << 4)).xy) - 32) * dscale;
            store_a(r, h * 8 + g, FLOAT_TYPEV2(q.x, q.y));
        }
        return;
    }
    const uint is = (w0 % 256) / 32; // 0..7
    const uint n = is / 2, b = is % 2;
    const bool q5 = MmTypeA == GGML_TYPE_Q5_K;
    const vec2 loadd = q5 ? vec2(a_q5_k.data[ib].dm) : vec2(a_q4_k.data[ib].dm);
    const uvec3 scales = q5 ? uvec3(a_q5_k_p32.data[ib].scales[0], a_q5_k_p32.data[ib].scales[1],
                                    a_q5_k_p32.data[ib].scales[2])
                            : uvec3(a_q4_k_p32.data[ib].scales[0], a_q4_k_p32.data[ib].scales[1],
                                    a_q4_k_p32.data[ib].scales[2]);
    const uint scalesoffs = (is & 3) * 8;
    const uint scidx0 = (is < 4) ? 0 : 2;
    const uint scidxshift0 = scalesoffs;
    const uint scidxshift1 = (is < 4) ? scalesoffs : scalesoffs + 2;
    const uint mbidx0 = (is < 4) ? 1 : 2;
    const uint mbidxshift0 = (is < 4) ? scalesoffs : scalesoffs + 4;
    const uint mbidxshift1 = (is < 4) ? scalesoffs : scalesoffs + 2;
    const uint8_t sc    = uint8_t(((scales[scidx0] >> scidxshift0) & 0xF) | ((scales[0] >> scidxshift1) & 0x30));
    const uint8_t mbyte = uint8_t(((scales[mbidx0] >> mbidxshift0) & 0xF) | ((scales[1] >> mbidxshift1) & 0x30));
    const float d = loadd.x * sc;
    const float m = -loadd.y * mbyte;
    [[unroll]] for (uint g = 0; g < 4; g++) {
        const uint l = h * 16 + g * 4; // first of four weights within the 32-wide block
        uint qs;
        if (q5) {
            qs = (a_q5_k_p32.data[ib].qs[(n * 32 + l) / 4] >> (b * 4)) & 0x0F0F0F0F;
            qs |= ((a_q5_k_p32.data[ib].qh[l / 4] >> is) & 0x01010101) << 4;
        } else {
            qs = (a_q4_k_p32.data[ib].qs[(n * 32 + l) / 4] >> (b * 4)) & 0x0F0F0F0F;
        }
        const vec4 q = vec4(unpack8(qs));
        store_a(r, l / 2, FLOAT_TYPEV2(fma(d, q.x, m), fma(d, q.y, m)));
        store_a(r, l / 2 + 1, FLOAT_TYPEV2(fma(d, q.z, m), fma(d, q.w, m)));
    }
}
