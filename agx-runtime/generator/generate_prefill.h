/* SPDX-License-Identifier: MIT
 * Generate prefill programs using Mesa's native 8x8 simdgroup matrix operation.
 * A and B are four adjacent 8x8 tiles per K step. Lane bits [1,2,4] select
 * the row, [0,3] the adjacent column pair. Each lane reads four packed
 * FP16 pairs in one vector transaction. All accumulators stay FP32. */

static val *mm_row(nir_builder *b, val *lane)
{
    return nir_ior(b, nir_iand_imm(b, nir_ushr_imm(b, lane, 1), 3),
                   nir_iand_imm(b, nir_ushr_imm(b, lane, 2), 4));
}

static val *mm_pair(nir_builder *b, val *lane)
{
    return nir_ior(b, nir_iand_imm(b, lane, 1), nir_iand_imm(b, nir_ushr_imm(b, lane, 2), 2));
}

static val *mm_lane(nir_builder *b, val *row, val *pair)
{
    val *lo = nir_ior(b, nir_ishl_imm(b, nir_iand_imm(b, row, 3), 1), nir_iand_imm(b, pair, 1));
    val *hi = nir_ishl_imm(b, nir_ior(b, nir_iand_imm(b, row, 4), nir_iand_imm(b, pair, 2)), 2);
    return nir_ior(b, lo, hi);
}

static val *tile_offset(nir_builder *b, val *block, val *step, val *lane, unsigned k)
{
    val *tile = nir_iadd(b, nir_imul_imm(b, block, k / 8), step);
    return nir_iadd(b, nir_ishl_imm(b, tile, 7), nir_ishl_imm(b, lane, 2));
}

static val *activation_index(nir_builder *b, val *row, val *pair, unsigned width)
{
    val *tile = tile_offset(b, nir_ushr_imm(b, row, 5), nir_ushr_imm(b, pair, 2),
                            mm_lane(b, row, pair), width);
    return nir_iadd(b, tile, nir_iand_imm(b, nir_ushr_imm(b, row, 3), 3));
}

/* One lane converts two 8-element Q4 words, transposing the weights into B
 * as it goes. Scale and offset are BF16. Round once to FP16 after the FMA. */
static void expand_q4(nir_builder *b, val *w, val *sb, val *mat, val *i, unsigned k)
{
    val *pair = nir_iadd(b, nir_imul_imm(b, nir_udiv_imm(b, i, 16 * (k / 8)), 16),
                         nir_iand_imm(b, i, 15));
    val *step = nir_umod_imm(b, nir_ushr_imm(b, i, 4), k / 8);
    val *idx = nir_iadd(b, nir_imul_imm(b, pair, k / 4), step);
    val *q[2], *bias[2], *scale[2];
    for (unsigned n = 0; n < 2; ++n) {
        val *at = nir_iadd_imm(b, idx, n * (k / 8));
        q[n] = read_word(b, w, at);
        val *param = read_word(b, sb, nir_ushr_imm(b, at, 3));
        scale[n] = nir_iand_imm(b, param, 0xffff0000u);
        bias[n] = nir_ishl_imm(b, param, 16);
    }
    val *base = tile_offset(b, nir_ushr_imm(b, pair, 4), step,
                            mm_lane(b, nir_imm_int(b, 0), pair), k);
    base = nir_iadd(b, base, nir_iand_imm(b, nir_ushr_imm(b, pair, 2), 3));
    for (unsigned j = 0; j < 8; ++j) {
        val *v[2];
        for (unsigned n = 0; n < 2; ++n) {
            val *u = nir_iand_imm(b, nir_ushr_imm(b, q[n], 4 * j), 15);
            v[n] = nir_ffma(b, nir_u2f32(b, u), scale[n], bias[n]);
        }
        unsigned off = (j & 3) * 8 + (j >> 2) * 64;
        write_word(b, mat, nir_iadd_imm(b, base, off), nir_pack_half_2x16(b, nir_vec2(b, v[0], v[1])));
    }
}

static val *mma(nir_builder *b, val *a, val *w, val *c)
{
    return nir_cmat_muladd_agx(b, a, w, c, .src_type = nir_type_float16, .src_type2 = nir_type_float16);
}

static nir_phi_instr *pair_phi(nir_builder *b, nir_loop *loop, val *zero)
{
    nir_phi_instr *p = nir_phi_instr_create(b->shader);
    nir_def_init(&p->instr, &p->def, 2, 32);
    nir_phi_instr_add_src(p, nir_loop_predecessor_block(loop), zero);
    return p;
}

static void gemm(nir_builder *b, val *act, val *mat, val *dst, val *i, unsigned k, unsigned n)
{
    val *lane = nir_iand_imm(b, i, 31);
    val *group = nir_ushr_imm(b, i, 5);
    val *m0 = nir_iand_imm(b, group, D_BATCH / 32 - 1);
    val *n0 = nir_udiv_imm(b, group, D_BATCH / 32);
    val *zero = nir_imm_int(b, 0), *zero2 = nir_vec2(b, zero, zero);
    val *a0 = tile_offset(b, m0, zero, lane, k);
    val *b0 = tile_offset(b, n0, zero, lane, k);
    nir_loop *loop = nir_push_loop(b);
    nir_phi_instr *p[17] = { loop_phi(b, loop, zero) };
    for (unsigned j = 1; j <= 16; ++j)
        p[j] = pair_phi(b, loop, zero2);
    val *off = &p[0]->def;
    stop_at(b, off, nir_imm_int(b, k / 8 * 128));
    val *x = nir_load_global(b, 4, 32, element(b, act, nir_iadd(b, a0, off)), .align_mul = 16);
    val *w = nir_load_global(b, 4, 32, element(b, mat, nir_iadd(b, b0, off)), .align_mul = 16);
    val *next[17] = {nir_iadd_imm(b, off, 128)};
    for (unsigned r = 0; r < 4; ++r) {
        val *a = nir_unpack_32_2x16(b, nir_channel(b, x, r));
        for (unsigned c = 0; c < 4; ++c) {
            unsigned j = 1 + r * 4 + c;
            next[j] = mma(b, a, nir_unpack_32_2x16(b, nir_channel(b, w, c)), &p[j]->def);
        }
    }
    seal(b, loop, 17, p, next);
    val *m = nir_iadd(b, nir_ishl_imm(b, m0, 5), mm_row(b, lane));
    val *col = nir_iadd(b, nir_ishl_imm(b, n0, 5), nir_ishl_imm(b, mm_pair(b, lane), 1));
    val *base = nir_iadd(b, nir_imul_imm(b, m, n), col);
    for (unsigned r = 0; r < 4; ++r) {
        for (unsigned c = 0; c < 4; ++c) {
            val *pair = &p[1 + r*4 + c]->def;
            val *v = nir_vec2(b, bf16(b, nir_channel(b, pair, 0)), bf16(b, nir_channel(b, pair, 1)));
            nir_store_global(b, v, element(b, dst, nir_iadd_imm(b, base, (r*n + c)*8)), .align_mul = 8);
        }
    }
}

/* Reorder a layer's active cache for prefill only. K is transposed, V is
 * not. The persistent cache remains exactly the decode BF16 layout. */
static val *cache_value(nir_builder *b, val *buf, val *idx)
{
    val *addr = nir_iadd(b, buf, nir_u2u64(b, nir_ishl_imm(b, idx, 1)));
    val *v = nir_load_global(b, 1, 16, addr, .align_mul = 2);
    return nir_ishl_imm(b, nir_u2u32(b, v), 16);
}

static void tile_cache(nir_builder *b, val *d, val *keys, val *vals, val *end, val *i)
{
    val *k = load_u64(b, d, offsetof(struct layer_desc, k_cache));
    val *v = load_u64(b, d, offsetof(struct layer_desc, v_cache));
    val *lane = nir_iand_imm(b, i, 31);
    val *r = mm_row(b, lane), *c = nir_ishl_imm(b, mm_pair(b, lane), 1);
    val *sub = nir_iand_imm(b, nir_ushr_imm(b, i, 5), 15);
    val *head = nir_iand_imm(b, nir_ushr_imm(b, i, 9), 7);
    val *dim = nir_iadd(b, nir_ishl_imm(b, head, 7), nir_ishl_imm(b, sub, 3));
    val *last = nir_iadd_imm(b, end, -1);
    val *first = nir_ishl_imm(b, nir_ushr_imm(b, i, 12), 3);
    nir_loop *loop = nir_push_loop(b);
    nir_phi_instr *p = loop_phi(b, loop, first);
    val *pos = &p->def;
    stop_at(b, pos, end);
    val *to = nir_iadd(b, nir_imul_imm(b, head, D_CONTEXT * 64), nir_imul_imm(b, pos, 64));
    to = nir_iadd(b, to, nir_iadd(b, nir_ishl_imm(b, lane, 4), sub));
    val *ks[2];
    for (unsigned j = 0; j < 2; ++j) {
        val *t = nir_umin(b, last, nir_iadd_imm(b, nir_iadd(b, pos, c), j));
        ks[j] = cache_value(b, k, nir_iadd(b, nir_imul_imm(b, t, D_KV), nir_iadd(b, dim, r)));
    }
    val *t = nir_umin(b, last, nir_iadd(b, pos, r));
    val *addr = nir_iadd(b, nir_imul_imm(b, t, D_KV), nir_iadd(b, dim, c));
    val *vs = read_word(b, v, nir_ushr_imm(b, addr, 1));
    write_word(b, keys, to, nir_pack_half_2x16(b, nir_vec2(b, ks[0], ks[1])));
    write_word(b, vals, to, nir_pack_half_2x16(b, nir_vec2(b, nir_ishl_imm(b, vs, 16),
                                                           nir_iand_imm(b, vs, 0xffff0000u))));
    val *next = nir_iadd_imm(b, pos, D_BATCH);
    seal(b, loop, 1, &p, &next);
}

static val *row_reduce(nir_builder *b, val *v, bool max)
{
    for (unsigned xor_bit = 1; xor_bit <= 8; xor_bit *= 8) {
        val *x = nir_shuffle_xor(b, v, nir_imm_int(b, xor_bit));
        v = max ? nir_fmax(b, v, x) : nir_fadd(b, v, x);
    }
    return v;
}

/* One subgroup per eight queries. Online softmax tiles never include future
 * tokens. Padding in the last tile is masked even after a cache reset. */
static void prompt_attention(nir_builder *b, val *q, val *keys, val *vals, val *act,
                             val *pos, val *count, val *i)
{
    val *lane = nir_iand_imm(b, i, 31);
    val *r = mm_row(b, lane), *c = nir_ishl_imm(b, mm_pair(b, lane), 1);
    val *head = nir_iand_imm(b, nir_ushr_imm(b, i, 5), 63);
    val *tile = nir_ishl_imm(b, nir_ushr_imm(b, i, 11), 3);
    val *row = nir_iadd(b, tile, r);
    val *limit = nir_iadd(b, pos, nir_umin(b, count, nir_iadd_imm(b, tile, 8)));
    val *qpos = nir_iadd(b, pos, row);
    val *col = nir_iadd(b, nir_imul_imm(b, head, 128), c);
    val *idx = nir_iadd(b, nir_imul_imm(b, row, D_QUERY), col);
    val *base = nir_iadd(b, nir_imul_imm(b, nir_ushr_imm(b, head, 3), D_CONTEXT * 64),
                         nir_ishl_imm(b, lane, 4));
    val *query[16];
    for (unsigned k = 0; k < 16; ++k) {
        val *v = nir_load_global(b, 2, 32, element(b, q, nir_iadd_imm(b, idx, k * 8)), .align_mul = 8);
        query[k] = nir_f2f16(b, v);
    }
    val *zero = nir_imm_int(b, 0), *zero2 = nir_vec2(b, zero, zero);
    val *bottom = nir_imm_float(b, -3.4e38f);
    nir_loop *loop = nir_push_loop(b);
    nir_phi_instr *p[19] = {loop_phi(b, loop, zero), loop_phi(b, loop, bottom), loop_phi(b, loop, zero)};
    for (unsigned k = 0; k < 16; ++k)
        p[k+3] = pair_phi(b, loop, zero2);
    val *j = &p[0]->def;
    stop_at(b, j, limit);
    val *src = nir_iadd(b, base, nir_imul_imm(b, j, 64));
    val *s = zero2;
    for (unsigned k = 0; k < 16; k += 4) {
        val *x = nir_load_global(b, 4, 32, element(b, keys, nir_iadd_imm(b, src, k)), .align_mul = 16);
        for (unsigned t = 0; t < 4; ++t)
            s = mma(b, query[k+t], nir_unpack_32_2x16(b, nir_channel(b, x, t)), s);
    }
    val *v[2], *prob[2];
    for (unsigned t = 0; t < 2; ++t) {
        val *kt = nir_iadd_imm(b, nir_iadd(b, j, c), t);
        val *mask = nir_ult(b, kt, nir_umin(b, limit, nir_iadd_imm(b, qpos, 1)));
        val *score = bf16(b, nir_channel(b, s, t));
        v[t] = nir_bcsel(b, mask, score, bottom);
    }
    val *peak = row_reduce(b, nir_fmax(b, v[0], v[1]), true);
    val *top = nir_fmax(b, peak, &p[1]->def);
    val *old = exponential(b, nir_fsub(b, &p[1]->def, top));
    for (unsigned t = 0; t < 2; ++t)
        prob[t] = exponential(b, nir_fsub(b, v[t], top));
    val *mass = row_reduce(b, nir_fadd(b, prob[0], prob[1]), false);
    val *p16 = nir_f2f16(b, nir_vec2(b, prob[0], prob[1]));
    val *next[19] = {nir_iadd_imm(b, j, 8), top, nir_ffma(b, old, &p[2]->def, mass)};
    for (unsigned k = 0; k < 16; k += 4) {
        val *x = nir_load_global(b, 4, 32, element(b, vals, nir_iadd_imm(b, src, k)), .align_mul = 16);
        for (unsigned t = 0; t < 4; ++t) {
            val *acc = nir_fmul(b, &p[3+k+t]->def, old);
            next[3+k+t] = mma(b, p16, nir_unpack_32_2x16(b, nir_channel(b, x, t)), acc);
        }
    }
    seal(b, loop, 19, p, next);
    val *inv = nir_frcp(b, &p[2]->def);
    for (unsigned k = 0; k < 16; ++k) {
        val *part = &p[3+k]->def;
        val *lo = bf16(b, nir_fmul(b, inv, nir_channel(b, part, 0)));
        val *hi = bf16(b, nir_fmul(b, inv, nir_channel(b, part, 1)));
        val *pair = nir_ushr_imm(b, nir_iadd_imm(b, col, 8 * k), 1);
        write_word(b, act, activation_index(b, row, pair, D_QUERY), nir_pack_half_2x16(b, nir_vec2(b, lo, hi)));
    }
}

#define PB(f) nir_iadd_imm(b, scratch, offsetof(struct prompt_buffers, f))
#define STATE(f) nir_iadd_imm(b, state, offsetof(struct decode_state, f))
static void prefill_shader(nir_builder *b, enum decode_op op, val *a, val *x, val *scratch, val *i)
{
    val *state = nir_load_preamble(b, 1, 64, .base = first_uniform + 12);
    val *pos = read_word(b, STATE(position), nir_imm_int(b, 0));
    val *count = read_word(b, STATE(batch), nir_imm_int(b, 0));
    switch (op) {
#define MM_CASE(name, k, n, dst) \
    case D_PACK_##name: expand_q4(b, a, x, PB(mat), i, k); break; \
    case D_MM_##name: gemm(b, PB(act), PB(mat), PB(dst), i, k, n); break;
    MM_CASE(Q, D_MODEL, D_QUERY, q)
    MM_CASE(K, D_MODEL, D_KV, k)
    MM_CASE(V, D_MODEL, D_KV, v)
    MM_CASE(O, D_QUERY, D_MODEL, proj)
    MM_CASE(GATE, D_MODEL, D_HIDDEN, gate)
    MM_CASE(UP, D_MODEL, D_HIDDEN, up)
    MM_CASE(DOWN, D_HIDDEN, D_MODEL, proj)
#undef MM_CASE
    case D_P_EMBED: case D_P_RES1: case D_P_RES2: {
        val *row = nir_udiv_imm(b, i, D_MODEL);
        val *col = nir_umod_imm(b, i, D_MODEL);
        val *v;
        if (op == D_P_EMBED) {
            val *id = read_word(b, STATE(ids), row);
            val *j = nir_iadd(b, nir_imul_imm(b, id, D_MODEL), col);
            val *word = read_word(b, a, nir_ushr_imm(b, j, 3));
            val *sb = read_word(b, x, nir_ushr_imm(b, j, 6));
            val *shift = nir_ishl_imm(b, nir_iand_imm(b, j, 7), 2);
            val *q = nir_u2f32(b, nir_iand_imm(b, nir_ushr(b, word, shift), 15));
            val *scaled = bf16(b, nir_fmul(b, q, nir_iand_imm(b, sb, 0xffff0000u)));
            v = bf16(b, nir_fadd(b, scaled, nir_ishl_imm(b, sb, 16)));
        } else {
            v = bf16(b, nir_fadd(b, read_word(b, PB(h), i), read_word(b, PB(proj), i)));
        }
        write_word(b, PB(h), i, v);
        write_rms_part(b, PB(rms), v, i);
        if (op == D_P_RES2) {
            nir_push_if(b, nir_ieq(b, nir_iadd_imm(b, row, 1), count));
            write_word(b, load_u64(b, state, offsetof(struct decode_state, last_hidden)), col, v);
            nir_pop_if(b, NULL);
            nir_push_if(b, nir_ieq_imm(b, i, 0));
            val *layer = load_u32(b, state, offsetof(struct decode_state, layer));
            write_word(b, STATE(residual), nir_imm_int(b, 0), nir_iadd_imm(b, layer, 1));
            nir_pop_if(b, NULL);
        }
        break;
    }
    case D_P_IN: case D_P_POST: {
        val *row = nir_udiv_imm(b, i, D_MODEL / 2);
        val *col = nir_umod_imm(b, i, D_MODEL / 2);
        val *w = load_u64(b, layer_ptr(b, a, state), op == D_P_IN ?
                          offsetof(struct layer_desc, in_norm) : offsetof(struct layer_desc, post_norm));
        val *rms_buf = element(b, PB(rms), nir_imul_imm(b, row, D_RMS_GROUPS));
        val *h = element(b, PB(h), nir_imul_imm(b, row, D_MODEL));
        norm_pack(b, h, w, PB(act), rms_buf, col, activation_index(b, row, col, D_MODEL));
        break;
    }
    case D_P_ROPE: {
        val *g = nir_ushr_imm(b, i, 5);
        val *row = nir_udiv_imm(b, g, 72);
        val *h = nir_umod_imm(b, g, 72);
        val *is_q = nir_ult(b, h, nir_imm_int(b, 64));
        val *head = nir_bcsel(b, is_q, h, nir_iadd_imm(b, h, -64));
        val *d = layer_ptr(b, a, state);
        val *w = nir_bcsel(b, is_q, load_u64(b, d, offsetof(struct layer_desc, q_norm)),
                           load_u64(b, d, offsetof(struct layer_desc, k_norm)));
        val *qoff = nir_imul_imm(b, row, D_QUERY);
        val *in = nir_bcsel(b, is_q, element(b, PB(q), qoff), element(b, PB(k), nir_imul_imm(b, row, D_KV)));
        val *t = nir_iadd(b, pos, row);
        val *dest = nir_iadd(b, load_u64(b, d, offsetof(struct layer_desc, k_cache)),
                             nir_u2u64(b, nir_imul_imm(b, t, D_KV * 2)));
        val *out = nir_bcsel(b, is_q, element(b, PB(rotated), qoff), dest);
        nir_push_if(b, nir_ult(b, row, count));
        rotate_head(b, in, w, out, STATE(freq), t, head, nir_iand_imm(b, i, 31), is_q, true);
        nir_pop_if(b, NULL);
        break;
    }
    case D_P_STORE: {
        val *v = load_u64(b, layer_ptr(b, a, state), offsetof(struct layer_desc, v_cache));
        nir_push_if(b, nir_ult(b, i, nir_imul_imm(b, count, D_KV / 2)));
        val *lo = nir_ishl_imm(b, i, 1);
        val *pair = pack_bf16_pair(b, read_word(b, PB(v), lo), read_word(b, PB(v), nir_iadd_imm(b, lo, 1)));
        write_word(b, v, nir_iadd(b, nir_imul_imm(b, pos, D_KV / 2), i), pair);
        nir_pop_if(b, NULL);
        break;
    }
    case D_P_CACHE:
        tile_cache(b, layer_ptr(b, a, state), PB(keys), PB(vals), nir_iadd(b, pos, count), i);
        break;
    case D_P_ATTEND:
        prompt_attention(b, PB(rotated), PB(keys), PB(vals), PB(act), pos, count, i);
        break;
    case D_P_SWIGLU: {
        val *row = nir_udiv_imm(b, i, D_HIDDEN / 2);
        val *col = nir_umod_imm(b, i, D_HIDDEN / 2);
        val *v[2];
        for (unsigned t = 0; t < 2; ++t) {
            val *j = nir_iadd_imm(b, nir_ishl_imm(b, i, 1), t);
            v[t] = eval_swiglu(b, read_word(b, PB(gate), j), read_word(b, PB(up), j));
        }
        write_word(b, PB(act), activation_index(b, row, col, D_HIDDEN), nir_pack_half_2x16(b, nir_vec2(b, v[0], v[1])));
        break;
    }
    default: abort();
    }
}
#undef STATE
#undef PB
