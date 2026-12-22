/* SPDX-License-Identifier: MIT
 * Decoder-only NIR helpers. Keep BF16 boundaries explicit; matvec inputs
 * (normalized, attn, post, activation, final) are stored as packed BF16 pairs
 * (2x uint16 in uint32) for single 128-bit uint4 loads per 8 activations. */
typedef nir_def val;

static val *bf16(nir_builder *b, val *x)
{
    val *lsb = nir_iand_imm(b, nir_ushr_imm(b, x, 16), 1);
    return nir_iand_imm(b, nir_iadd(b, x, nir_iadd_imm(b, lsb, 0x7fff)), 0xffff0000u);
}

static val *pack_bf16_pair(nir_builder *b, val *lo, val *hi)
{
    return nir_ior(b, nir_ushr_imm(b, lo, 16), hi);
}

static val *sum32(nir_builder *b, val *x)
{
    return nir_reduce(b, x, .reduction_op = nir_op_fadd);
}

static void write_word(nir_builder *b, val *buf, val *i, val *x)
{
    nir_store_global(b, x, element(b, buf, i), .align_mul = 4);
}

static val *load_u32(nir_builder *b, val *base, unsigned off)
{
    return nir_load_global(b, 1, 32, off ? nir_iadd_imm(b, base, off) : base, .align_mul = 4);
}

static val *load_u64(nir_builder *b, val *base, unsigned off)
{
    return nir_load_global(b, 1, 64, off ? nir_iadd_imm(b, base, off) : base, .align_mul = 8);
}

static val *layer_ptr(nir_builder *b, val *desc, val *state)
{
    val *layer = load_u32(b, state, offsetof(struct decode_state, layer));
    return nir_iadd(b, desc, nir_u2u64(b, nir_imul_imm(b, layer, sizeof(struct layer_desc))));
}

/* Seal the loop's back edges after the new values have been constructed. */
static void seal(nir_builder *b, nir_loop *loop, unsigned n, nir_phi_instr **phis, val **next)
{
    nir_block *latch = nir_cursor_current_block(b->cursor);
    for (unsigned i = 0; i < n; ++i)
        nir_phi_instr_add_src(phis[i], latch, next[i]);
    b->cursor = nir_before_block(nir_loop_first_block(loop));
    for (unsigned i = 0; i < n; ++i)
        nir_builder_instr_insert(b, &phis[i]->instr);
    nir_pop_loop(b, loop);
}

static void stop_at(nir_builder *b, val *i, val *n)
{
    nir_push_if(b, nir_uge(b, i, n));
    nir_jump(b, nir_jump_break);
    nir_pop_if(b, NULL);
}

static val *rms(nir_builder *b, val *sum, unsigned width)
{
    return nir_frsq(b, nir_ffma(b, sum32(b, sum), nir_imm_float(b, 1.0f / width),
                                nir_imm_float(b, 1e-6f)));
}

/* Store subgroup partial sum of squares into state->rms_part[sg]. */
static void write_rms_part(nir_builder *b, val *part, val *v, val *id)
{
    val *sq = sum32(b, nir_fmul(b, v, v));
    nir_push_if(b, nir_ieq_imm(b, nir_iand_imm(b, id, 31), 0));
    write_word(b, part, nir_ushr_imm(b, id, 5), sq);
    nir_pop_if(b, NULL);
}

/* Reduce state->rms_part[0..159] (5 elements per lane) and pack 2 normalized BF16s. */
static void norm_pack(nir_builder *b, val *a, val *weights, val *y, val *part, val *id, val *tile)
{
    val *lane = nir_iand_imm(b, id, 31);
    val *sum = read_word(b, part, lane);
    for (unsigned k = 1; k < D_RMS_GROUPS / 32; ++k)
        sum = nir_fadd(b, sum, read_word(b, part, nir_iadd_imm(b, lane, 32 * k)));
    val *scale = rms(b, sum, D_MODEL);
    val *off = nir_u2u64(b, nir_ishl_imm(b, id, 3)); /* 2 floats = 8 bytes */
    val *av = nir_load_global(b, 2, 32, nir_iadd(b, a, off), .align_mul = 8);
    val *wv = nir_load_global(b, 2, 32, nir_iadd(b, weights, off), .align_mul = 8);
    val *v0 = bf16(b, nir_fmul(b, bf16(b, nir_fmul(b, scale, nir_channel(b, av, 0))), nir_channel(b, wv, 0)));
    val *v1 = bf16(b, nir_fmul(b, bf16(b, nir_fmul(b, scale, nir_channel(b, av, 1))), nir_channel(b, wv, 1)));
    if (tile)
        write_word(b, y, tile, nir_pack_half_2x16(b, nir_vec2(b, v0, v1)));
    else
        write_word(b, y, id, pack_bf16_pair(b, v0, v1));
}

/* Cache inputs are already rounded to BF16 by RoPE and the V projection. */
static void store_half(nir_builder *b, val *buf, val *i, val *v)
{
    val *addr = nir_iadd(b, buf, nir_u2u64(b, nir_ishl_imm(b, i, 1)));
    nir_store_global(b, nir_u2u16(b, nir_ushr_imm(b, v, 16)), addr, .align_mul = 2);
}

/* Each lane owns two pairs (i, i+64) in one non-interleaved RoPE head. */
static void rotate_head(nir_builder *b, val *a, val *weights, val *y, val *freq, val *pos,
                        val *head, val *lane, val *is_q, bool prescale)
{
    val *base = nir_iadd(b, nir_ishl_imm(b, head, 7), lane);
    val *v[4], *sum = nir_imm_float(b, 0);
    for (unsigned k = 0; k < 4; ++k) {
        v[k] = read_word(b, a, nir_iadd_imm(b, base, 32 * k));
        sum = nir_ffma(b, v[k], v[k], sum);
    }
    val *scale = rms(b, sum, D_HEAD_DIM);
    for (unsigned k = 0; k < 4; ++k) {
        val *w = read_word(b, weights, nir_iadd_imm(b, lane, 32 * k));
        v[k] = bf16(b, nir_fmul(b, bf16(b, nir_fmul(b, v[k], scale)), w));
    }
    for (unsigned k = 0; k < 2; ++k) {
        val *f = read_word(b, freq, nir_iadd_imm(b, lane, 32 * k));
        val *angle = nir_fmul(b, nir_u2f32(b, pos), f);
        val *c = bf16(b, nir_fcos(b, angle)), *s = bf16(b, nir_fsin(b, angle));
        val *lo = nir_fsub(b, bf16(b, nir_fmul(b, v[k], c)), bf16(b, nir_fmul(b, v[k+2], s)));
        val *hi = nir_fadd(b, bf16(b, nir_fmul(b, v[k], s)), bf16(b, nir_fmul(b, v[k+2], c)));
        val *idx = nir_iadd_imm(b, base, 32 * k);
        val *idx_hi = nir_iadd_imm(b, idx, 64);
        lo = bf16(b, lo);
        hi = bf16(b, hi);
        nir_push_if(b, is_q);
        /* Prefill feeds these directly to MMA. Match the decode query
         * scaling and BF16 rounding before taking the dot product. */
        write_word(b, y, idx, prescale ? bf16(b, nir_fmul_imm(b, lo, 0.08837890625f)) : lo);
        write_word(b, y, idx_hi, prescale ? bf16(b, nir_fmul_imm(b, hi, 0.08837890625f)) : hi);
        nir_push_else(b, NULL);
        store_half(b, y, idx, lo);
        store_half(b, y, idx_hi, hi);
        nir_pop_if(b, NULL);
    }
}

static val *exponential(nir_builder *b, val *x)
{
    return nir_fexp2(b, nir_fmul_imm(b, x, 1.44269504f));
}

/* GQA. Each subgroup loads a K/V pair once per position for adjacent
 * queries of the same KV head. Each query keeps its original split order,
 * FP32 online softmax and partial output. The merge format is unchanged. */
static void attend(nir_builder *b, val *q, val *keys, val *y, val *values, val *length, val *id)
{
    const unsigned log_heads = attention_log_heads(), heads = 1u << log_heads;
    const unsigned groups_log = 3 - log_heads; /* eight queries per KV head */
    val *lane = nir_iand_imm(b, id, 31);
    val *g = nir_ushr_imm(b, id, 5);
    val *split = nir_iand_imm(b, nir_ushr_imm(b, g, groups_log), D_SPLITS - 1);
    val *kv_head = nir_ushr_imm(b, g, groups_log + D_SPLIT_LOG);
    val *local = nir_iand_imm(b, g, (1u << groups_log) - 1);
    val *head = nir_iadd(b, nir_ishl_imm(b, kv_head, 3), nir_ishl_imm(b, local, log_heads));
    val *base = nir_iadd(b, nir_ishl_imm(b, head, 7), nir_ishl_imm(b, lane, 1));
    val *kv = nir_iadd(b, nir_ishl_imm(b, kv_head, 6), lane);
    val *out = nir_imul_imm(b, nir_iadd(b, nir_imul_imm(b, head, D_SPLITS), split), D_PART);
    nir_push_if(b, nir_ult(b, split, length));
    val *query[4][4];
    for (unsigned h = 0; h < heads; ++h) {
        for (unsigned k = 0; k < 4; ++k) {
            unsigned i = h * D_HEAD_DIM + (k / 2) * 64 + (k & 1);
            val *v = read_word(b, q, nir_iadd_imm(b, base, i));
            query[h][k] = bf16(b, nir_fmul_imm(b, v, 0.08837890625f));
        }
    }
    val *zero = nir_imm_int(b, 0), *bottom = nir_imm_float(b, -3.4e38f);
    /* G16S overlaps the next read with this iteration's four dot products.
     * The split guard above also protects the initial preload after reset. */
    val *init[4];
    if (heads > 1) {
        val *first = nir_iadd(b, kv, nir_imul_imm(b, split, D_KV / 2));
        for (unsigned k = 0; k < 4; k += 2) {
            val *ix = nir_iadd_imm(b, first, k * 16);
            init[k] = read_word(b, keys, ix);
            init[k+1] = read_word(b, values, ix);
        }
    }
    nir_loop *loop = nir_push_loop(b);
    /* Position, then max, denominator and four accumulators for each query,
     * then (on G16S) two packed K/V pairs for the next iteration. */
    nir_phi_instr *p[1 + 4 * 6 + 4];
    const unsigned stage = 1 + heads * 6;
    p[0] = loop_phi(b, loop, split);
    for (unsigned k = 0; k < heads * 6; ++k)
        p[k+1] = loop_phi(b, loop, k % 6 == 0 ? bottom : zero);
    if (heads > 1) {
        for (unsigned k = 0; k < 4; ++k)
            p[stage+k] = loop_phi(b, loop, init[k]);
    }
    val *j = &p[0]->def;
    stop_at(b, j, length);
    val *next[1 + 4 * 6 + 4];
    next[0] = nir_iadd_imm(b, j, D_SPLITS);
    /* On the last iteration repeat the current valid read, never go past KV. */
    val *pos = heads > 1 ? nir_bcsel(b, nir_ult(b, next[0], length), next[0], j) : j;
    val *off = nir_iadd(b, kv, nir_imul_imm(b, pos, D_KV / 2));
    val *key[4], *v[4];
    for (unsigned k = 0; k < 4; k += 2) {
        val *ix = nir_iadd_imm(b, off, k * 16);
        val *packed = read_word(b, keys, ix), *value = read_word(b, values, ix);
        if (heads > 1) {
            next[stage+k] = packed;
            next[stage+k+1] = value;
            packed = &p[stage+k]->def;
            value = &p[stage+k+1]->def;
        }
        key[k] = nir_ishl_imm(b, packed, 16);
        key[k+1] = nir_iand_imm(b, packed, 0xffff0000u);
        v[k] = nir_ishl_imm(b, value, 16);
        v[k+1] = nir_iand_imm(b, value, 0xffff0000u);
    }
    for (unsigned h = 0; h < heads; ++h) {
        const unsigned a = 1 + h * 6;
        val *dot = zero;
        for (unsigned k = 0; k < 4; ++k)
            dot = nir_ffma(b, query[h][k], key[k], dot);
        val *s = bf16(b, sum32(b, dot));
        val *max = nir_fmax(b, &p[a]->def, s);
        val *old, *cur;
        if (heads > 1) {
            /* The larger term scales by exp(0). Only evaluate the other one. */
            val *larger = nir_flt(b, &p[a]->def, s);
            val *factor = exponential(b, nir_fneg(b, nir_fabs(b, nir_fsub(b, &p[a]->def, s))));
            old = nir_bcsel(b, larger, factor, nir_imm_float(b, 1.0f));
            cur = nir_bcsel(b, larger, nir_imm_float(b, 1.0f), factor);
        } else {
            old = exponential(b, nir_fsub(b, &p[a]->def, max));
            cur = exponential(b, nir_fsub(b, s, max));
        }
        next[a] = max;
        next[a+1] = nir_ffma(b, old, &p[a+1]->def, cur);
        for (unsigned k = 0; k < 4; ++k)
            next[a+2+k] = nir_ffma(b, old, &p[a+2+k]->def, nir_fmul(b, cur, v[k]));
    }
    seal(b, loop, stage + (heads > 1 ? 4 : 0), p, next);
    for (unsigned h = 0; h < heads; ++h) {
        const unsigned a = 1 + h * 6;
        val *dst = nir_iadd_imm(b, out, h * D_SPLITS * D_PART);
        for (unsigned k = 0; k < 4; ++k)
            write_word(b, y, nir_iadd_imm(b, nir_iadd(b, dst, lane), k * 32), &p[a+2+k]->def);
        nir_push_if(b, nir_ieq_imm(b, lane, 0));
        write_word(b, y, nir_iadd_imm(b, dst, 128), &p[a]->def);
        write_word(b, y, nir_iadd_imm(b, dst, 129), &p[a+1]->def);
        nir_pop_if(b, NULL);
    }
    nir_pop_if(b, NULL);
}

static void merge_attention(nir_builder *b, val *a, val *y, val *length, val *i)
{
    val *lane = nir_iand_imm(b, i, 31);
    val *head = nir_ushr_imm(b, i, 5);
    val *src = nir_imul_imm(b, head, D_SPLITS * D_PART);
    val *end = nir_umin(b, length, nir_imm_int(b, D_SPLITS));
    val *zero = nir_imm_int(b, 0), *bottom = nir_imm_float(b, -3.4e38f);
    nir_loop *loop = nir_push_loop(b);
    nir_phi_instr *p[7];
    for (unsigned k = 0; k < 7; ++k)
        p[k] = loop_phi(b, loop, k == 1 ? bottom : zero);
    val *j = &p[0]->def;
    stop_at(b, j, end); /* Never consume a stale partition after reset. */
    val *off = nir_iadd(b, src, nir_imul_imm(b, j, D_PART));
    val *s = read_word(b, a, nir_iadd_imm(b, off, 128));
    val *den = read_word(b, a, nir_iadd_imm(b, off, 129));
    val *max = nir_fmax(b, &p[1]->def, s);
    val *old = exponential(b, nir_fsub(b, &p[1]->def, max));
    val *cur = exponential(b, nir_fsub(b, s, max));
    val *next[7] = {nir_iadd_imm(b, j, 1), max,
                    nir_ffma(b, old, &p[2]->def, nir_fmul(b, cur, den))};
    for (unsigned k = 0; k < 4; ++k) {
        val *part = read_word(b, a, nir_iadd_imm(b, nir_iadd(b, off, lane), 32 * k));
        next[k+3] = nir_ffma(b, old, &p[k+3]->def, nir_fmul(b, cur, part));
    }
    seal(b, loop, 7, p, next);
    val *inv = nir_frcp(b, &p[2]->def);
    val *dst = nir_iadd(b, nir_imul_imm(b, head, 64), lane);
    for (unsigned k = 0; k < 4; k += 2) {
        val *lo = bf16(b, nir_fmul(b, inv, &p[k+3]->def));
        val *hi = bf16(b, nir_fmul(b, inv, &p[k+4]->def));
        write_word(b, y, nir_iadd_imm(b, dst, k * 16), pack_bf16_pair(b, lo, hi));
    }
}

static void pick(nir_builder *b, val *a, val *ids, val *y, val *id, bool final)
{
    val *best = id;
    if (final) {
        val *limit = nir_load_preamble(b, 1, 32, .base = first_uniform + 16);
        val *initial = nir_umin(b, read_word(b, ids, id), nir_imm_int(b, D_VOCAB - 1));
        val *start = nir_iadd_imm(b, id, 32);
        nir_loop *loop = nir_push_loop(b);
        nir_phi_instr *p[] = {loop_phi(b, loop, start), loop_phi(b, loop, initial)};
        val *j = &p[0]->def;
        stop_at(b, j, limit);
        val *winner = &p[1]->def;
        val *candidate = nir_umin(b, read_word(b, ids, j), nir_imm_int(b, D_VOCAB - 1));
        val *higher = nir_flt(b, read_word(b, a, winner), read_word(b, a, candidate));
        val *next[] = {nir_iadd_imm(b, j, 32), nir_bcsel(b, higher, candidate, winner)};
        seal(b, loop, 2, p, next);
        best = &p[1]->def;
    }
    val *value = read_word(b, a, best);
    val *max = nir_reduce(b, value, .reduction_op = nir_op_fmax);
    val *index = nir_bcsel(b, nir_feq(b, value, max), best, nir_imm_int(b, -1));
    val *min = nir_reduce(b, index, .reduction_op = nir_op_umin);
    nir_push_if(b, nir_ieq_imm(b, nir_iand_imm(b, id, 31), 0));
    write_word(b, y, nir_ushr_imm(b, id, 5), min);
    nir_pop_if(b, NULL);
}

static val *eval_swiglu(nir_builder *b, val *gate, val *up)
{
    gate = bf16(b, gate);
    up = bf16(b, up);
    val *e = bf16(b, nir_fexp2(b, nir_fmul_imm(b, nir_fabs(b, gate), 1.44269504f)));
    val *low = nir_frcp(b, nir_fadd_imm(b, e, 1.0f));
    val *high = nir_fsub(b, nir_imm_float(b, 1.0f), low);
    val *sigmoid = bf16(b, nir_bcsel(b, nir_flt(b, gate, nir_imm_float(b, 0)), low, high));
    val *silu = bf16(b, nir_fmul(b, gate, sigmoid));
    return bf16(b, nir_fmul(b, silu, up));
}

/* Standalone 4-row factored Q4 matvec with FP32 x (supports words % 32 == 0). */
static void q4_matvec_4row(nir_builder *b, val *weights, val *params, val *words,
                           val *x, val *y, val *local_row0, val *lane)
{
    val *base0 = nir_imul(b, local_row0, words);
    val *zero = nir_imm_float(b, 0.0f);
    nir_loop *loop = nir_push_loop(b);
    nir_phi_instr *p[5] = {
        loop_phi(b, loop, lane),
        loop_phi(b, loop, zero), loop_phi(b, loop, zero),
        loop_phi(b, loop, zero), loop_phi(b, loop, zero),
    };
    val *j = &p[0]->def;
    stop_at(b, j, words);

    val *q[4], *sb[4];
    for (unsigned r = 0; r < 4; ++r) {
        val *off = nir_iadd(b, r ? nir_iadd(b, base0, nir_imul_imm(b, words, r)) : base0, j);
        q[r] = read_word(b, weights, off);
        sb[r] = read_word(b, params, nir_ushr_imm(b, off, 3));
    }

    val *col = nir_ishl_imm(b, j, 3);
    val *xaddr = element(b, x, col);
    val *x0 = nir_load_global(b, 4, 32, xaddr, .align_mul = 16);
    val *x1 = nir_load_global(b, 4, 32, nir_iadd_imm(b, xaddr, 16), .align_mul = 16);
    val *s0 = nir_fadd(b, nir_fadd(b, nir_channel(b, x0, 0), nir_channel(b, x0, 1)),
                          nir_fadd(b, nir_channel(b, x0, 2), nir_channel(b, x0, 3)));
    val *s1 = nir_fadd(b, nir_fadd(b, nir_channel(b, x1, 0), nir_channel(b, x1, 1)),
                          nir_fadd(b, nir_channel(b, x1, 2), nir_channel(b, x1, 3)));
    val *sum_x = nir_fadd(b, s0, s1);

    val *next[5] = { nir_iadd_imm(b, j, Q4_LANES) };
    for (unsigned r = 0; r < 4; ++r) {
        val *dot = zero;
        for (unsigned k = 0; k < 8; ++k) {
            val *nibble = nir_iand_imm(b, k ? nir_ushr_imm(b, q[r], 4 * k) : q[r], 15);
            val *xk = nir_channel(b, k < 4 ? x0 : x1, k & 3);
            dot = nir_ffma(b, nir_u2f32(b, nibble), xk, dot);
        }
        val *scale = nir_iand_imm(b, sb[r], 0xffff0000u);
        val *bias = nir_ishl_imm(b, sb[r], 16);
        val *t = nir_ffma(b, bias, sum_x, &p[1 + r]->def);
        next[1 + r] = nir_ffma(b, scale, dot, t);
    }
    seal(b, loop, 5, p, next);

    val *res[4];
    for (unsigned r = 0; r < 4; ++r)
        res[r] = sum32(b, &p[1 + r]->def);
    nir_push_if(b, nir_ieq_imm(b, lane, 0));
    for (unsigned r = 0; r < 4; ++r)
        write_word(b, y, nir_iadd_imm(b, local_row0, r), res[r]);
    nir_pop_if(b, NULL);
}

/* Decoder 2-row Q4 matvec: uint2 (64-bit) weight loads, 1 sb per 16 weights,
 * and 128-bit uint4 packed-BF16 x loads (~80 half-regs on G17P).
 * Requires words_per_row % 64 == 0 (true for all Qwen3-32B projections & TP2). */
static void q4_matvec_bf16x_2row(nir_builder *b, val *weights, val *params, val *words,
                                 val *x, val *y, val *local_row0, val *lane,
                                 int round_mode, val *skip_bf16)
{
    val *base0 = nir_imul(b, local_row0, words);
    val *j0 = nir_ishl_imm(b, lane, 1);
    val *zero = nir_imm_float(b, 0.0f);
    nir_loop *loop = nir_push_loop(b);
    nir_phi_instr *p[3] = {
        loop_phi(b, loop, j0),
        loop_phi(b, loop, zero), loop_phi(b, loop, zero),
    };
    val *j = &p[0]->def;
    stop_at(b, j, words);

    val *q[2], *sb[2];
    for (unsigned r = 0; r < 2; ++r) {
        val *off = nir_iadd(b, r ? nir_iadd(b, base0, words) : base0, j);
        q[r] = nir_load_global(b, 2, 32, element(b, weights, off), .align_mul = 8);
        sb[r] = read_word(b, params, nir_ushr_imm(b, off, 3));
    }

    val *dot[2] = { zero, zero };
    val *sum_x = zero;
    for (unsigned w = 0; w < 2; ++w) {
        val *jw = w ? nir_iadd_imm(b, j, 1) : j;
        /* 8 packed BF16s = 16 bytes = one 128-bit uint4 load. */
        val *xaddr = nir_iadd(b, x, nir_u2u64(b, nir_ishl_imm(b, jw, 4)));
        val *xp = nir_load_global(b, 4, 32, xaddr, .align_mul = 16);
        val *xf[8];
        for (unsigned c = 0; c < 4; ++c) {
            val *pair = nir_channel(b, xp, c);
            xf[2 * c]     = nir_ishl_imm(b, pair, 16);
            xf[2 * c + 1] = nir_iand_imm(b, pair, 0xffff0000u);
        }
        val *s0 = nir_fadd(b, nir_fadd(b, xf[0], xf[1]), nir_fadd(b, xf[2], xf[3]));
        val *s1 = nir_fadd(b, nir_fadd(b, xf[4], xf[5]), nir_fadd(b, xf[6], xf[7]));
        sum_x = w ? nir_fadd(b, sum_x, nir_fadd(b, s0, s1)) : nir_fadd(b, s0, s1);
        for (unsigned r = 0; r < 2; ++r) {
            val *qw = nir_channel(b, q[r], w);
            for (unsigned k = 0; k < 8; ++k) {
                val *nibble = nir_iand_imm(b, k ? nir_ushr_imm(b, qw, 4 * k) : qw, 15);
                dot[r] = nir_ffma(b, nir_u2f32(b, nibble), xf[k], dot[r]);
            }
        }
    }

    val *next[3] = { nir_iadd_imm(b, j, 64) };
    for (unsigned r = 0; r < 2; ++r) {
        val *scale = nir_iand_imm(b, sb[r], 0xffff0000u);
        val *bias = nir_ishl_imm(b, sb[r], 16);
        next[1 + r] = nir_ffma(b, scale, dot[r], nir_ffma(b, bias, sum_x, &p[1 + r]->def));
    }
    seal(b, loop, 3, p, next);

    val *res[2] = { sum32(b, &p[1]->def), sum32(b, &p[2]->def) };
    nir_push_if(b, nir_ieq_imm(b, lane, 0));
    for (unsigned r = 0; r < 2; ++r) {
        val *v = res[r];
        if (round_mode == 3) {
            nir_push_if(b, skip_bf16); /* Q or K scratch */
            write_word(b, y, nir_iadd_imm(b, local_row0, r), bf16(b, v));
            nir_push_else(b, NULL);
            store_half(b, y, nir_iadd_imm(b, local_row0, r), bf16(b, v));
            nir_pop_if(b, NULL);
            continue;
        }
        if (round_mode == 1)
            v = bf16(b, v);
        else if (round_mode == 2)
            v = nir_bcsel(b, skip_bf16, v, bf16(b, v));
        write_word(b, y, nir_iadd_imm(b, local_row0, r), v);
    }
    nir_pop_if(b, NULL);
}

/* Fused GATE + UP + SWIGLU with uint2 weights & packed BF16 x -> packed BF16 pair output. */
static void mlp_up_bf16x_2row(nir_builder *b, val *gate_w, val *gate_p, val *up_w, val *up_p,
                              val *words, val *x, val *y, val *id)
{
    val *sg = nir_ushr_imm(b, id, 5);
    val *lane = nir_iand_imm(b, id, Q4_LANES - 1);
    val *row0 = nir_ishl_imm(b, sg, 1);
    val *base0 = nir_imul(b, row0, words);
    val *j0 = nir_ishl_imm(b, lane, 1);
    val *zero = nir_imm_float(b, 0.0f);
    nir_loop *loop = nir_push_loop(b);
    nir_phi_instr *p[5] = {
        loop_phi(b, loop, j0),
        loop_phi(b, loop, zero), loop_phi(b, loop, zero),
        loop_phi(b, loop, zero), loop_phi(b, loop, zero),
    };
    val *j = &p[0]->def;
    stop_at(b, j, words);

    val *off0 = nir_iadd(b, base0, j);
    val *off1 = nir_iadd(b, off0, words);
    val *poff0 = nir_ushr_imm(b, off0, 3);
    val *poff1 = nir_ushr_imm(b, off1, 3);
    val *q[4] = {
        nir_load_global(b, 2, 32, element(b, gate_w, off0), .align_mul = 8),
        nir_load_global(b, 2, 32, element(b, gate_w, off1), .align_mul = 8),
        nir_load_global(b, 2, 32, element(b, up_w,   off0), .align_mul = 8),
        nir_load_global(b, 2, 32, element(b, up_w,   off1), .align_mul = 8),
    };
    val *sb[4] = {
        read_word(b, gate_p, poff0), read_word(b, gate_p, poff1),
        read_word(b, up_p,   poff0), read_word(b, up_p,   poff1),
    };

    val *dot[4] = { zero, zero, zero, zero };
    val *sum_x = zero;
    for (unsigned w = 0; w < 2; ++w) {
        val *jw = w ? nir_iadd_imm(b, j, 1) : j;
        val *xaddr = nir_iadd(b, x, nir_u2u64(b, nir_ishl_imm(b, jw, 4)));
        val *xp = nir_load_global(b, 4, 32, xaddr, .align_mul = 16);
        val *xf[8];
        for (unsigned c = 0; c < 4; ++c) {
            val *pair = nir_channel(b, xp, c);
            xf[2 * c]     = nir_ishl_imm(b, pair, 16);
            xf[2 * c + 1] = nir_iand_imm(b, pair, 0xffff0000u);
        }
        val *s0 = nir_fadd(b, nir_fadd(b, xf[0], xf[1]), nir_fadd(b, xf[2], xf[3]));
        val *s1 = nir_fadd(b, nir_fadd(b, xf[4], xf[5]), nir_fadd(b, xf[6], xf[7]));
        sum_x = w ? nir_fadd(b, sum_x, nir_fadd(b, s0, s1)) : nir_fadd(b, s0, s1);
        for (unsigned r = 0; r < 4; ++r) {
            val *qw = nir_channel(b, q[r], w);
            for (unsigned k = 0; k < 8; ++k) {
                val *nibble = nir_iand_imm(b, k ? nir_ushr_imm(b, qw, 4 * k) : qw, 15);
                dot[r] = nir_ffma(b, nir_u2f32(b, nibble), xf[k], dot[r]);
            }
        }
    }

    val *next[5] = { nir_iadd_imm(b, j, 64) };
    for (unsigned r = 0; r < 4; ++r) {
        val *scale = nir_iand_imm(b, sb[r], 0xffff0000u);
        val *bias = nir_ishl_imm(b, sb[r], 16);
        next[1 + r] = nir_ffma(b, scale, dot[r], nir_ffma(b, bias, sum_x, &p[1 + r]->def));
    }
    seal(b, loop, 5, p, next);

    val *g0 = sum32(b, &p[1]->def);
    val *g1 = sum32(b, &p[2]->def);
    val *u0 = sum32(b, &p[3]->def);
    val *u1 = sum32(b, &p[4]->def);
    nir_push_if(b, nir_ieq_imm(b, lane, 0));
    val *a0 = eval_swiglu(b, g0, u0);
    val *a1 = eval_swiglu(b, g1, u1);
    write_word(b, y, sg, pack_bf16_pair(b, a0, a1));
    nir_pop_if(b, NULL);
}

static val *is_direct(nir_builder *b, val *state)
{
    return nir_ine_imm(b, nir_iand_imm(b, load_u32(b, state, offsetof(struct decode_state, flags)), 2), 0);
}

/* Address of one reduction's slice in the transmit or receive buffer. */
static val *slice(nir_builder *b, val *state, unsigned base, unsigned index)
{
    val *s = load_u32(b, state, index);
    return nir_iadd(b, load_u64(b, state, base), nir_u2u64(b, nir_imul_imm(b, s, D_SLICE_BYTES)));
}

static void store_u32(nir_builder *b, val *state, unsigned off, val *x)
{
    nir_store_global(b, x, nir_iadd_imm(b, state, off), .align_mul = 4);
}

/* One lane waits for the host to ring reduction sync_next, reading a fresh
 * doorbell line each time and pausing longer as it goes: about 0.5 us for
 * the first 48 lines up to about 1 ms for the last 16. After a failure
 * every later wait returns at once so the stream still ends. */
static void wait_bell(nir_builder *b, val *state)
{
    val *s = load_u32(b, state, offsetof(struct decode_state, sync_next));
    val *expected = nir_iadd(b, load_u32(b, state, offsetof(struct decode_state, epoch)), s);
    val *bells = nir_iadd(b, load_u64(b, state, offsetof(struct decode_state, bells)),
                          nir_u2u64(b, nir_imul_imm(b, s, D_BELL_LINES * D_BELL_STRIDE)));
    val *zero = nir_imm_int(b, 0);
    nir_push_if(b, nir_ieq_imm(b, load_u32(b, state, offsetof(struct decode_state, wait_fail)), 0));
    {
        nir_loop *loop = nir_push_loop(b);
        nir_phi_instr *p[] = {loop_phi(b, loop, zero)};
        val *k = &p[0]->def;
        stop_at(b, k, nir_imm_int(b, D_BELL_LINES));
        val *line = nir_iadd(b, bells, nir_u2u64(b, nir_imul_imm(b, k, D_BELL_STRIDE)));
        val *seen = nir_load_global(b, 1, 32, line, .align_mul = 4);
        nir_push_if(b, nir_ieq(b, seen, expected));
        nir_jump(b, nir_jump_break);
        nir_pop_if(b, NULL);
        val *pause = nir_bcsel(b, nir_ult_imm(b, k, 48), nir_imm_int(b, 128),
                     nir_bcsel(b, nir_ult_imm(b, k, 80), nir_imm_int(b, 1024),
                     nir_bcsel(b, nir_ult_imm(b, k, 112), nir_imm_int(b, 16384),
                               nir_imm_int(b, 262144))));
        nir_loop *inner = nir_push_loop(b);
        nir_phi_instr *q[] = {loop_phi(b, inner, zero), loop_phi(b, inner, zero)};
        stop_at(b, &q[0]->def, pause);
        val *hot = load_u32(b, state, offsetof(struct decode_state, epoch));
        val *step[] = {nir_iadd_imm(b, &q[0]->def, 1), nir_iadd(b, &q[1]->def, hot)};
        seal(b, inner, 2, q, step);
        store_u32(b, state, offsetof(struct decode_state, scratch), &q[1]->def);
        val *next[] = {nir_iadd_imm(b, k, 1)};
        seal(b, loop, 1, p, next);
        store_u32(b, state, offsetof(struct decode_state, spin), k);
        nir_push_if(b, nir_uge_imm(b, k, D_BELL_LINES));
        store_u32(b, state, offsetof(struct decode_state, wait_fail), nir_iadd_imm(b, s, 1));
        nir_pop_if(b, NULL);
    }
    nir_pop_if(b, NULL);
    store_u32(b, state, offsetof(struct decode_state, sync), s);
    store_u32(b, state, offsetof(struct decode_state, sync_next), nir_iadd_imm(b, s, 1));
}

static void decode_shader(nir_builder *b, enum decode_op stage, val *a, val *x, val *y, val *i)
{
    val *aux = nir_load_preamble(b, 1, 64, .base = first_uniform + 12);
    switch (stage) {
    case D_EMBED: {
        val *tok = load_u32(b, aux, offsetof(struct decode_state, token));
        val *j = nir_iadd(b, nir_imul_imm(b, tok, D_MODEL), i);
        val *word = read_word(b, a, nir_ushr_imm(b, j, 3));
        val *sb = read_word(b, x, nir_ushr_imm(b, j, 6));
        val *shift = nir_ishl_imm(b, nir_iand_imm(b, j, 7), 2);
        val *q = nir_u2f32(b, nir_iand_imm(b, nir_ushr(b, word, shift), 15));
        val *scaled = bf16(b, nir_fmul(b, q, nir_iand_imm(b, sb, 0xffff0000u)));
        val *v = bf16(b, nir_fadd(b, scaled, nir_ishl_imm(b, sb, 16)));
        write_word(b, y, i, v);
        write_rms_part(b, nir_iadd_imm(b, aux, offsetof(struct decode_state, rms_part)), v, i);
        break;
    }
    case D_IN_NORM: case D_POST_NORM: case D_FINAL_NORM: {
        val *w_ptr = x;
        if (stage != D_FINAL_NORM) {
            val *d = layer_ptr(b, x, aux);
            unsigned off = stage == D_IN_NORM ? offsetof(struct layer_desc, in_norm)
                                              : offsetof(struct layer_desc, post_norm);
            w_ptr = load_u64(b, d, off);
        }
        norm_pack(b, a, w_ptr, y, nir_iadd_imm(b, aux, offsetof(struct decode_state, rms_part)), i, NULL);
        break;
    }
    case D_QKV: {
        val *d = layer_ptr(b, a, aux);
        val *sg = nir_ushr_imm(b, i, 5);
        val *lane = nir_iand_imm(b, i, Q4_LANES - 1);
        val *row0 = nir_ishl_imm(b, sg, 1);
        val *q_rows = load_u32(b, aux, offsetof(struct decode_state, q_rows));
        val *kv_rows = load_u32(b, aux, offsetof(struct decode_state, kv_rows));
        val *qk_rows = nir_iadd(b, q_rows, kv_rows);
        val *is_q = nir_ult(b, row0, q_rows);
        val *is_k = nir_ult(b, row0, qk_rows);
        val *w_kv = nir_bcsel(b, is_k,
                              load_u64(b, d, offsetof(struct layer_desc, k_w)),
                              load_u64(b, d, offsetof(struct layer_desc, v_w)));
        val *p_kv = nir_bcsel(b, is_k,
                              load_u64(b, d, offsetof(struct layer_desc, k_p)),
                              load_u64(b, d, offsetof(struct layer_desc, v_p)));
        val *kv_stride = nir_u2u64(b, load_u32(b, aux, offsetof(struct decode_state, kv_stride)));
        val *v_out = nir_iadd(b, load_u64(b, d, offsetof(struct layer_desc, v_cache)), kv_stride);
        val *k_out = nir_iadd_imm(b, y, D_QUERY * sizeof(float));
        val *y_kv = nir_bcsel(b, is_k, k_out, v_out);
        val *r_kv = nir_bcsel(b, is_k, nir_isub(b, row0, q_rows), nir_isub(b, row0, qk_rows));
        val *w_ptr = nir_bcsel(b, is_q, load_u64(b, d, offsetof(struct layer_desc, q_w)), w_kv);
        val *p_ptr = nir_bcsel(b, is_q, load_u64(b, d, offsetof(struct layer_desc, q_p)), p_kv);
        val *y_ptr = nir_bcsel(b, is_q, y, y_kv);
        val *lrow0 = nir_bcsel(b, is_q, row0, r_kv);
        val *words = load_u32(b, d, offsetof(struct layer_desc, words_qkv));
        q4_matvec_bf16x_2row(b, w_ptr, p_ptr, words, x, y_ptr, lrow0, lane, 3, is_k);
        break;
    }
    case D_QK_ROPE: {
        val *d = layer_ptr(b, x, aux);
        val *sg = nir_ushr_imm(b, i, 5);
        val *lane = nir_iand_imm(b, i, 31);
        val *pos = load_u32(b, aux, offsetof(struct decode_state, position));
        val *freq = nir_iadd_imm(b, aux, offsetof(struct decode_state, freq));
        val *q_heads = nir_ushr_imm(b, load_u32(b, aux, offsetof(struct decode_state, q_rows)), 7);
        val *is_q = nir_ult(b, sg, q_heads);
        val *head = nir_bcsel(b, is_q, sg, nir_isub(b, sg, q_heads));
        val *in_ptr = nir_bcsel(b, is_q, a, nir_iadd_imm(b, a, D_QUERY * sizeof(float)));
        val *w_ptr = nir_bcsel(b, is_q,
                               load_u64(b, d, offsetof(struct layer_desc, q_norm)),
                               load_u64(b, d, offsetof(struct layer_desc, k_norm)));
        val *kv_stride = nir_u2u64(b, load_u32(b, aux, offsetof(struct decode_state, kv_stride)));
        val *k_out = nir_iadd(b, load_u64(b, d, offsetof(struct layer_desc, k_cache)), kv_stride);
        val *out_ptr = nir_bcsel(b, is_q, y, k_out);
        rotate_head(b, in_ptr, w_ptr, out_ptr, freq, pos, head, lane, is_q, false);
        break;
    }
    case D_ATTEND: {
        val *d = layer_ptr(b, x, aux);
        val *keys = load_u64(b, d, offsetof(struct layer_desc, k_cache));
        val *values = load_u64(b, d, offsetof(struct layer_desc, v_cache));
        val *len = nir_iadd_imm(b, load_u32(b, aux, offsetof(struct decode_state, position)), 1);
        attend(b, a, keys, y, values, len, i);
        break;
    }
    case D_MERGE:
        merge_attention(b, a, y, nir_iadd_imm(b, load_u32(b, aux, offsetof(struct decode_state, position)), 1), i);
        break;
    case D_O: case D_DOWN: {
        val *d = layer_ptr(b, a, aux);
        val *w_ptr = load_u64(b, d, stage == D_O ? offsetof(struct layer_desc, o_w)
                                                 : offsetof(struct layer_desc, down_w));
        val *p_ptr = load_u64(b, d, stage == D_O ? offsetof(struct layer_desc, o_p)
                                                 : offsetof(struct layer_desc, down_p));
        val *words = load_u32(b, d, stage == D_O ? offsetof(struct layer_desc, words_o)
                                                 : offsetof(struct layer_desc, words_down));
        val *flags = load_u32(b, aux, offsetof(struct decode_state, flags));
        val *is_tp = nir_ine_imm(b, nir_iand_imm(b, flags, 1), 0);
        val *lane = nir_iand_imm(b, i, Q4_LANES - 1);
        val *row0 = nir_ishl_imm(b, nir_ushr_imm(b, i, 5), 1);
        y = nir_bcsel(b, is_direct(b, aux), slice(b, aux, offsetof(struct decode_state, link_tx),
                                                  offsetof(struct decode_state, sync_next)), y);
        q4_matvec_bf16x_2row(b, w_ptr, p_ptr, words, x, y, row0, lane, 2, is_tp);
        break;
    }
    case D_MLP_UP: {
        val *d = layer_ptr(b, a, aux);
        val *gw = load_u64(b, d, offsetof(struct layer_desc, gate_w));
        val *gp = load_u64(b, d, offsetof(struct layer_desc, gate_p));
        val *uw = load_u64(b, d, offsetof(struct layer_desc, up_w));
        val *up = load_u64(b, d, offsetof(struct layer_desc, up_p));
        val *words = load_u32(b, d, offsetof(struct layer_desc, words_mlp));
        mlp_up_bf16x_2row(b, gw, gp, uw, up, words, x, y, i);
        break;
    }
    case D_RES1: case D_RES2: {
        /* Direct: both shards of the projection, summed and rounded to
         * BF16 here as the host reduction did before. */
        nir_push_if(b, is_direct(b, aux));
        val *own = slice(b, aux, offsetof(struct decode_state, link_tx), offsetof(struct decode_state, sync));
        val *peer = slice(b, aux, offsetof(struct decode_state, link_rx), offsetof(struct decode_state, sync));
        val *reduced = bf16(b, nir_fadd(b, read_word(b, own, i), read_word(b, peer, i)));
        nir_push_else(b, NULL);
        val *local = read_word(b, x, i);
        nir_pop_if(b, NULL);
        val *v = bf16(b, nir_fadd(b, read_word(b, a, i), nir_if_phi(b, reduced, local)));
        write_word(b, y, i, v);
        write_rms_part(b, nir_iadd_imm(b, aux, offsetof(struct decode_state, rms_part)), v, i);
        if (stage == D_RES2) {
            nir_push_if(b, nir_ieq_imm(b, i, 0));
            val *next = nir_iadd_imm(b, load_u32(b, aux, offsetof(struct decode_state, layer)), 1);
            nir_store_global(b, next, nir_iadd_imm(b, aux, offsetof(struct decode_state, layer)), .align_mul = 4);
            nir_store_global(b, next, nir_iadd_imm(b, aux, offsetof(struct decode_state, residual)), .align_mul = 4);
            nir_pop_if(b, NULL);
        }
        break;
    }
    case D_HEAD: {
        val *words = nir_load_preamble(b, 1, 32, .base = first_uniform + 16);
        val *lane = nir_iand_imm(b, i, Q4_LANES - 1);
        val *row0 = nir_ishl_imm(b, nir_ushr_imm(b, i, 5), 1);
        q4_matvec_bf16x_2row(b, a, aux, words, x, y, row0, lane, 1, NULL);
        break;
    }
    case D_MAX_PART: case D_MAX_ID:
        pick(b, a, x, y, i, stage == D_MAX_ID);
        break;
    case D_WAIT:
        nir_push_if(b, nir_ieq_imm(b, i, 0));
        wait_bell(b, aux);
        nir_pop_if(b, NULL);
        break;
    case D_MARK: {
        /* The transmit slice of reduction sync_next is complete. */
        nir_push_if(b, nir_ieq_imm(b, i, 0));
        val *next = load_u32(b, aux, offsetof(struct decode_state, sync_next));
        nir_store_global(b, nir_iadd_imm(b, next, 1), y, .align_mul = 4);
        nir_pop_if(b, NULL);
        break;
    }
    default:
        abort();
    }
}
