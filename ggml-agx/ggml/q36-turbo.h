// SPDX-License-Identifier: MIT
// Opt-in Qwen3.6-35B-A3B turbo fusions and routed matrix-unit dispatch for G13S.
// Enabled ONLY when GGML_AGX_Q36_TURBO=1 (default OFF = byte-exact unchanged behavior).
// Included once by backend.cpp after dense-fuse.h and before barrier-elide.h.
// Hidden intermediates follow df_hidden() of dense-fuse.h: the VIEW nodes these matchers walk over are judged
// by their own use count, and every computed node keeps ggml's guard for in-place views.
#ifdef BA_G13

static bool q36_turbo_kernels(const Device *dev)
{
    static constexpr const char *kRequired[] = {
        "gdn128_direct",
        "q36_gdn_conv_norm",
        "q36_gdn_ba_q8",
        "mv_q8_silumul",
        "q36_shared_gate_add_rms_mul",
        "q36_add_rms_mul_2048",
        "attn256_gate",
        "merge256_gate",
        "id_mmr_q4k_16x8",
        "id_mmr_gu_q4k_8x8",
        "id_mmr_q8_32x8",
        "id_mmr_gu_q8_16x8",
        "mv_q8_fast_r4",
        "mv_q8_fast_r2",
        "prep8",
        "rms2048_mul",
    };
    for (const char *name : kRequired) {
        if (!dev->shaders.count(name)) {
            fprintf(stderr, "[ggml-agx] GGML_AGX_Q36_TURBO=1, but the kernel pack is missing %s: "
                            "build the pack with GGML_AGX_Q36_TURBO=1\n", name);
            return false;
        }
    }
    return true;
}

static bool q36_f32_contig(Tensor t)
{
    return t && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t);
}

static bool q36_f32_2048_mat(Tensor t, int64_t tokens)
{
    return q36_f32_contig(t) && t->ne[0] == 2048 && t->ne[1] == tokens && t->ne[2] == 1 && t->ne[3] == 1;
}

// Push block for q36_id_mmr.comp: k, n, slots, inputs, ids_offset, lo, low4, top2, xscale (2^24).
static ba_args q36_id_mmr_args(u32 k, u32 n, u32 slots, u32 inputs, u32 ids_offset)
{
    return {{},
            {k, n, slots, inputs, ids_offset, 0x000f000fu, 0x0f0f0f0fu, 0x30303030u, 0x4b800000u},
            {},
            0};
}

// 1) Fused GDN conv-state update + 4-tap depthwise conv1d + SiLU + Q/K L2 norm (RMS + scale).
// Replaces CONCAT + CPY(cache_r) + SSM_CONV + SILU + Q(RMS+SCALE) + K(RMS+SCALE)
// (4 launches at b=1, 8 launches + 1.02 GB DRAM at b=128) with one launch per GDN layer.
static bool q36_gdn_conv_norm(Plan &p, const ggml_cgraph *g, int &j)
{
    Tensor cat = g->nodes[j];
    if (cat->op != GGML_OP_CONCAT || cat->op_params[0] != 0 || !df_hidden(g, j, 2))
        return false;
    Tensor state_in = cat->src[0], qkv_t = cat->src[1];
    if (!state_in || !qkv_t || state_in->type != GGML_TYPE_F32 || qkv_t->type != GGML_TYPE_F32 ||
        cat->type != GGML_TYPE_F32 || !ggml_is_contiguous(state_in) || !ggml_is_contiguous(cat) ||
        state_in->ne[0] != 3 || state_in->ne[2] != 1 || state_in->ne[3] != 1 ||
        cat->ne[2] != 1 || cat->ne[3] != 1 || qkv_t->ne[2] != 1 || qkv_t->ne[3] != 1)
        return false;
    const int64_t n_tokens = qkv_t->ne[0], conv_channels = state_in->ne[1];
    if (n_tokens < 1 || n_tokens > 1024 || conv_channels < 384 || conv_channels % 128 != 0 ||
        conv_channels > int64_t(UINT32_MAX / uint64_t(3 + n_tokens)) ||
        qkv_t->ne[1] != conv_channels || cat->ne[0] != 3 + n_tokens || cat->ne[1] != conv_channels ||
        qkv_t->nb[1] != 4 || qkv_t->nb[0] != size_t(conv_channels) * 4)
        return false;

    const int j_cpy = vf_next_compute(g, j, 4);
    if (j_cpy < 0)
        return false;
    Tensor cpy = g->nodes[j_cpy];
    if (cpy->op != GGML_OP_CPY || !vf_computed(cpy) || !q36_f32_contig(cpy) ||
        ggml_nelements(cpy) != 3 * conv_channels)
        return false;
    Tensor cpy_view = cpy->src[0];
    if (!cpy_view || cpy_view->op != GGML_OP_VIEW || cpy_view->src[0] != cat || cpy_view->view_src != cat ||
        cpy_view->type != GGML_TYPE_F32 || cpy_view->view_offs != size_t(n_tokens) * 4 ||
        cpy_view->ne[0] != 3 || cpy_view->ne[1] != conv_channels || cpy_view->ne[2] != 1 || cpy_view->ne[3] != 1 ||
        cpy_view->nb[0] != 4 || cpy_view->nb[1] != cat->nb[1])
        return false;
    const int j_cview = vf_find_node(g, cpy_view, j + 1, j_cpy - 1);
    if (j_cview < 0 || !df_hidden(g, j_cview, 1))
        return false;

    const int j_conv = vf_next_compute(g, j_cpy, 20);
    if (j_conv < 0)
        return false;
    Tensor conv = g->nodes[j_conv];
    if (conv->op != GGML_OP_SSM_CONV || conv->src[0] != cat || !df_hidden(g, j_conv, 1) || !q36_f32_contig(conv) ||
        conv->ne[0] != conv_channels || conv->ne[1] != n_tokens || conv->ne[2] != 1 || conv->ne[3] != 1)
        return false;
    Tensor kernel = conv->src[1];
    if (!q36_f32_contig(kernel) || kernel->ne[0] != 4 || kernel->ne[1] != conv_channels ||
        kernel->ne[2] != 1 || kernel->ne[3] != 1)
        return false;

    const int j_silu = vf_next_compute(g, j_conv, 2);
    if (j_silu < 0)
        return false;
    Tensor silu = g->nodes[j_silu];
    if (silu->op != GGML_OP_UNARY || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU || silu->src[0] != conv ||
        !df_hidden(g, j_silu, 3) || !q36_f32_contig(silu) || !ggml_are_same_shape(silu, conv) ||
        ggml_nelements(silu) > UINT32_MAX)
        return false;

    const int j_qrms = vf_next_compute(g, j_silu, 3);
    if (j_qrms < 0)
        return false;
    const int j_qscale = vf_next_compute(g, j_qrms, 2);
    if (j_qscale < 0)
        return false;
    const int j_krms = vf_next_compute(g, j_qscale, 3);
    if (j_krms < 0)
        return false;
    const int j_kscale = vf_next_compute(g, j_krms, 2);
    if (j_kscale < 0)
        return false;

    Tensor qrms = g->nodes[j_qrms], qscale = g->nodes[j_qscale];
    Tensor krms = g->nodes[j_krms], kscale = g->nodes[j_kscale];
    if (qrms->op != GGML_OP_RMS_NORM || qscale->op != GGML_OP_SCALE ||
        krms->op != GGML_OP_RMS_NORM || kscale->op != GGML_OP_SCALE ||
        !df_hidden(g, j_qrms, 1) || !df_hidden(g, j_krms, 1) ||
        !vf_computed(qscale) || !vf_computed(kscale) ||
        qscale->src[0] != qrms || kscale->src[0] != krms || qrms->src[1] || krms->src[1] ||
        qrms->op_params[0] != krms->op_params[0] || qscale->op_params[0] != kscale->op_params[0] ||
        qscale->op_params[1] != 0 || kscale->op_params[1] != 0)
        return false;

    Tensor qv = qrms->src[0], kv = krms->src[0];
    if (!qv || !kv || qv->op != GGML_OP_VIEW || kv->op != GGML_OP_VIEW ||
        qv->src[0] != silu || kv->src[0] != silu || qv->view_src != silu || kv->view_src != silu ||
        qv->type != GGML_TYPE_F32 || kv->type != GGML_TYPE_F32 ||
        qv->ne[0] != 128 || kv->ne[0] != 128 || qv->ne[1] != kv->ne[1] ||
        qv->ne[2] != n_tokens || kv->ne[2] != n_tokens || qv->ne[3] != 1 || kv->ne[3] != 1 ||
        qv->nb[0] != 4 || qv->nb[1] != 512 || qv->nb[2] != size_t(conv_channels) * 4 ||
        kv->nb[0] != 4 || kv->nb[1] != 512 || kv->nb[2] != size_t(conv_channels) * 4)
        return false;
    const int64_t H_k = qv->ne[1];
    const int64_t total_heads = conv_channels / 128;
    const int64_t H_v = total_heads - 2 * H_k;
    if (H_k < 1 || H_v < 1 || qv->view_offs != 0 || kv->view_offs != size_t(H_k) * 128 * 4)
        return false;
    const int j_qv = vf_find_node(g, qv, j_silu + 1, j_qrms - 1);
    const int j_kv = vf_find_node(g, kv, j_qscale + 1, j_krms - 1);
    if (j_qv < 0 || j_kv < 0 || !df_hidden(g, j_qv, 1) || !df_hidden(g, j_kv, 1))
        return false;

    for (Tensor out : {qrms, qscale, krms, kscale})
        if (!q36_f32_contig(out) || out->ne[0] != 128 || out->ne[1] != H_k ||
            out->ne[2] != n_tokens || out->ne[3] != 1)
            return false;

    // Confirm the third use of silu is the V view at offset 2 * H_k * 128 * 4.
    bool found_v = false;
    for (int i = j_kscale + 1; i < g->n_nodes && i <= j_kscale + 4; ++i) {
        Tensor vv = g->nodes[i];
        if (vv->op == GGML_OP_VIEW && vv->src[0] == silu && vv->view_src == silu &&
            vv->type == GGML_TYPE_F32 && vv->view_offs == size_t(2 * H_k) * 128 * 4 &&
            vv->ne[0] == 128 && vv->ne[1] == H_v && vv->ne[2] == n_tokens && vv->ne[3] == 1 &&
            vv->nb[0] == 4 && vv->nb[1] == 512 && vv->nb[2] == size_t(conv_channels) * 4) {
            found_v = true;
            break;
        }
    }
    if (!found_v)
        return false;

    // Memory safety: state_out may alias state_in identically (per-channel disjoint) and v_out (silu)
    // may alias qkv_t identically (each thread reads qkv_in[t*C+c] before writing v_out[t*C+c] for its
    // own channel c). All other outputs must be disjoint from every input and from each other.
    const u64 a_si = p.addr(state_in), a_qkv = p.addr(qkv_t), a_ker = p.addr(kernel);
    const u64 a_so = p.addr(cpy), a_qo = p.addr(qscale), a_ko = p.addr(kscale), a_vo = p.addr(silu);
    if (!p.valid || (a_ker % 16) != 0)
        return false;
    if (!safe_output(p, cpy, state_in, true) || !safe_output(p, cpy, qkv_t) || !safe_output(p, cpy, kernel))
        return false;
    for (Tensor out : {qscale, kscale, silu})
        for (Tensor in : {state_in, qkv_t, kernel})
            if (!safe_output(p, out, in, out == silu && in == qkv_t))
                return false;
    Tensor outs[4] = {cpy, qscale, kscale, silu};
    for (int a = 0; a < 4; ++a)
        for (int b = a + 1; b < 4; ++b)
            if (!safe_output(p, outs[a], outs[b]))
                return false;

    ba_args args = {{a_si, a_qkv, a_ker, a_so, a_qo, a_ko, a_vo},
                    {u32(n_tokens), u32(H_k), u32(H_v), u32(conv_channels),
                     u32(qrms->op_params[0]), u32(qscale->op_params[0])},
                    {u32(total_heads), 1u, 1u},
                    0};
    if (!p.emit("q36_gdn_conv_norm", args))
        return false;
    j = j_kscale;
    return true;
}

// 2) Fused 1-token GDN alpha + beta Q8_0 projections + dt_bias + softplus + ssm_a + sigmoid(beta).
// Replaces 2x generic mv_q8_0 + vf2_chain5 + linear_element (4 launches, 3 barriers -> 1 launch).
static bool q36_gdn_ba_q8(Plan &p, const ggml_cgraph *g, int &j)
{
    Tensor ma = g->nodes[j];
    if (ma->op != GGML_OP_MUL_MAT || !df_hidden(g, j, 1) || has_matmul_scales(ma))
        return false;
    Tensor wa = ma->src[0], x = ma->src[1];
    if (!wa || !x || wa->type != GGML_TYPE_Q8_0 || !ggml_is_matrix(wa) || !ggml_is_contiguous(wa) ||
        wa->ne[0] < 256 || wa->ne[0] % 256 != 0 || wa->ne[1] < 1 || wa->ne[1] > 128 ||
        !df_vector(x, wa->ne[0]) || !df_vector(ma, wa->ne[1]) || ggml_nbytes(wa) > UINT32_MAX)
        return false;
    const int64_t k = wa->ne[0], n = wa->ne[1];

    const int j_add = vf_next_compute(g, j, 2);
    if (j_add < 0)
        return false;
    const int j_sp = vf_next_compute(g, j_add, 2);
    if (j_sp < 0)
        return false;
    const int j_mul = vf_next_compute(g, j_sp, 2);
    if (j_mul < 0)
        return false;
    const int j_mb = vf_next_compute(g, j_mul, 3);
    if (j_mb < 0)
        return false;
    const int j_sig = vf_next_compute(g, j_mb, 2);
    if (j_sig < 0)
        return false;

    Tensor add = g->nodes[j_add], sp = g->nodes[j_sp], mul = g->nodes[j_mul];
    Tensor mb = g->nodes[j_mb], sig = g->nodes[j_sig];
    if (add->op != GGML_OP_ADD || sp->op != GGML_OP_UNARY ||
        ggml_get_unary_op(sp) != GGML_UNARY_OP_SOFTPLUS || mul->op != GGML_OP_MUL ||
        mb->op != GGML_OP_MUL_MAT || sig->op != GGML_OP_UNARY ||
        ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID)
        return false;
    if (!df_hidden(g, j_add, 1) || !df_hidden(g, j_sp, 1) || !vf_computed(mul) ||
        !df_hidden(g, j_mb, 1) || !vf_computed(sig))
        return false;

    // Optional RESHAPE between ma and add.
    Tensor a_in = ma;
    if (add->src[0] != ma && add->src[1] != ma) {
        Tensor r = (add->src[0] && add->src[0]->op == GGML_OP_RESHAPE && add->src[0]->src[0] == ma)
                       ? add->src[0]
                       : ((add->src[1] && add->src[1]->op == GGML_OP_RESHAPE && add->src[1]->src[0] == ma)
                              ? add->src[1]
                              : nullptr);
        const int j_r = r ? vf_find_node(g, r, j + 1, j_add - 1) : -1;
        if (j_r < 0 || !df_hidden(g, j_r, 1) || !q36_f32_contig(r) || r->view_offs != 0 || ggml_nelements(r) != n)
            return false;
        a_in = r;
    }
    Tensor dt = (add->src[0] == a_in) ? add->src[1] : ((add->src[1] == a_in) ? add->src[0] : nullptr);
    if (!dt || add->src[2] || !q36_f32_contig(dt) || !ggml_are_same_shape(dt, a_in) ||
        sp->src[0] != add || sp->src[1])
        return false;
    Tensor ssm_a = (mul->src[0] == sp) ? mul->src[1] : ((mul->src[1] == sp) ? mul->src[0] : nullptr);
    if (!ssm_a || mul->src[2] || !q36_f32_contig(ssm_a) || !ggml_are_same_shape(ssm_a, sp))
        return false;
    if (!q36_f32_contig(add) || !q36_f32_contig(sp) || !q36_f32_contig(mul) ||
        !ggml_are_same_shape(add, a_in) || !ggml_are_same_shape(sp, add) || !ggml_are_same_shape(mul, sp))
        return false;

    Tensor wb = mb->src[0];
    if (!wb || mb->src[1] != x || has_matmul_scales(mb) || wb->type != GGML_TYPE_Q8_0 || !ggml_is_matrix(wb) ||
        !ggml_is_contiguous(wb) || wb->ne[0] != k || wb->ne[1] != n || !df_vector(mb, n) ||
        ggml_nbytes(wb) > UINT32_MAX)
        return false;
    Tensor b_in = mb;
    if (sig->src[0] != mb) {
        Tensor r = sig->src[0];
        const int j_r = (r && r->op == GGML_OP_RESHAPE && r->src[0] == mb) ? vf_find_node(g, r, j_mb + 1, j_sig - 1) : -1;
        if (j_r < 0 || !df_hidden(g, j_r, 1) || !q36_f32_contig(r) || r->view_offs != 0 || ggml_nelements(r) != n)
            return false;
        b_in = r;
    }
    if (sig->src[0] != b_in || sig->src[1] || !q36_f32_contig(sig) || !ggml_are_same_shape(sig, b_in))
        return false;

    const u64 awa = p.addr(wa), ax = p.addr(x), awb = p.addr(wb);
    const u64 adt = p.addr(dt), asa = p.addr(ssm_a), ag = p.addr(mul), ab = p.addr(sig);
    if (!p.valid || (awa | ax | awb) % 16 != 0)
        return false;
    for (Tensor out : {mul, sig})
        for (Tensor in : {wa, x, wb, dt, ssm_a})
            if (!safe_output(p, out, in))
                return false;
    if (!safe_output(p, mul, sig))
        return false;

    ba_args args = {{awa, ax, awb, adt, asa, ag, ab}, {u32(k)}, {u32(n), 1u, 1u}, 0};
    if (!p.emit("q36_gdn_ba_q8", args, ggml_nbytes(wa) + ggml_nbytes(wb)))
        return false;
    j = j_sig;
    return true;
}

// 3) Vectorized direct-state-store Gated DeltaNet (S_V = 128, K = 1, non-replay).
// Writes the updated recurrent state directly to cache_s_l* (binding 7), eliminating 30x linear_copy.
static bool q36_gdn_direct(Plan &p, const ggml_cgraph *g, int &j)
{
    Tensor t = g->nodes[j];
    if (t->op != GGML_OP_GATED_DELTA_NET || t->type != GGML_TYPE_F32 || t->src[6] ||
        t->op_params[0] != 1 || !ggml_is_contiguous(t) || ggml_nelements(t) > UINT32_MAX)
        return false;
    Tensor a = t->src[0], b = t->src[1], c = t->src[2], gv = t->src[3], beta = t->src[4], s = t->src[5];
    if (!a || !b || !c || !gv || !beta || !s)
        return false;
    if (a->ne[0] != 128 || a->ne[1] <= 0 || a->ne[2] <= 0 || a->ne[3] <= 0 ||
        c->ne[0] != 128 || c->ne[1] <= 0 || c->ne[2] != a->ne[2] || c->ne[3] != a->ne[3] ||
        gv->ne[0] != 1 || beta->ne[0] != 1 || !ggml_are_same_shape(a, b) ||
        !ggml_are_same_stride(gv, beta) || !ggml_is_contiguous(s) || c->ne[1] % a->ne[1] != 0)
        return false;
    const u32 k = u32(a->ne[0]), n = u32(a->ne[1]), h = u32(c->ne[1]), tokens = u32(c->ne[2]), seq = u32(c->ne[3]);
    for (Tensor x : {a, b, c, gv, beta, s})
        if (x->type != GGML_TYPE_F32 || x->nb[0] != 4)
            return false;
    if ((a->nb[1] | a->nb[2] | a->nb[3] | b->nb[1] | b->nb[2] | b->nb[3]) % 16 != 0 ||
        (c->nb[1] | c->nb[2] | c->nb[3] | beta->nb[1] | beta->nb[2] | beta->nb[3]) % 4 != 0)
        return false;

    const int j_cpy = vf_next_compute(g, j, 6);
    if (j_cpy < 0)
        return false;
    Tensor cpy = g->nodes[j_cpy];
    if (cpy->op != GGML_OP_CPY || !q36_f32_contig(cpy) || !vf_computed(cpy))
        return false;
    Tensor ns = cpy->src[0];
    const size_t s_off_bytes = size_t(k) * h * tokens * seq * sizeof(float);
    const int64_t state_elems = int64_t(k) * k * h * seq;
    if (!ns || ns->op != GGML_OP_VIEW || ns->view_src != t || ns->type != GGML_TYPE_F32 ||
        (ns->flags & GGML_TENSOR_FLAG_OUTPUT) || (t->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        !ggml_is_contiguous(ns) || ns->view_offs != s_off_bytes ||
        ggml_nelements(s) != state_elems || ggml_nelements(ns) != state_elems || ggml_nelements(cpy) != state_elems)
        return false;
    int ns_refs = 0;
    for (int i = j + 1; i < g->n_nodes; ++i) {
        Tensor u = g->nodes[i];
        if (u == ns)
            continue;
        if (u->view_src == ns)
            return false;
        if (u->view_src == t && u->view_offs + ggml_nbytes(u) > s_off_bytes)
            return false;
        for (int m = 0; m < GGML_MAX_SRC; ++m) {
            if (u->src[m] == ns) {
                if (u != cpy || m != 0)
                    return false;
                ++ns_refs;
            }
            if (u->src[m] == t && u->op != GGML_OP_VIEW)
                return false;
        }
    }
    if (ns_refs != 1)
        return false;

    for (Tensor x : {a, b, c, gv, beta, s, t})
        if (!safe_output(p, cpy, x, x == s))
            return false;
    const u64 aa = p.addr(a), ab = p.addr(b), ac = p.addr(c), ag = p.addr(gv);
    const u64 abeta = p.addr(beta), as = p.addr(s), at = p.addr(t), adst = p.addr(cpy);
    if (!p.valid || (aa | ab | as | adst) % 16 != 0)
        return false;

    ba_args args = {{aa, ab, ac, ag, abeta, as, at, adst},
                    {h, tokens, seq,
                     u32(a->nb[1] / 16), u32(a->nb[2] / 16), u32(a->nb[3] / 16),
                     u32(b->nb[1] / 16), u32(b->nb[2] / 16), u32(b->nb[3] / 16),
                     u32(c->nb[1] / 4), u32(c->nb[2] / 4), u32(c->nb[3] / 4),
                     u32(beta->nb[1] / 4), u32(beta->nb[2] / 4), u32(beta->nb[3] / 4),
                     n, seq / u32(a->ne[3]), bits(1.f / sqrtf(float(k)))},
                    {h, seq, k},
                    0};
    if (!p.emit("gdn128_direct", args))
        return false;
    j = j_cpy;
    return true;
}

// 4) Fused 1-token GDN Z gate projection (Q8_0) + [VIEW] + SiLU + MUL(normed_gdn_out).
// Replaces mv_q8_0_2048_1/2 + SILU + MUL with one mv_q8_silumul launch.
static bool q36_z_silumul(Plan &p, const ggml_cgraph *g, int &j)
{
    Tensor mm = g->nodes[j];
    if (!df_mm(p, mm, GGML_TYPE_Q8_0) || !df_hidden(g, j, 1))
        return false;
    Tensor w = mm->src[0], x = mm->src[1];
    const u32 k = u32(w->ne[0]), n = u32(w->ne[1]);
    if (n % 8 != 0)
        return false;

    const int j_silu = vf_next_compute(g, j, 2);
    if (j_silu < 0)
        return false;
    const int j_mul = vf_next_compute(g, j_silu, 2);
    if (j_mul < 0)
        return false;
    Tensor silu = g->nodes[j_silu], mul = g->nodes[j_mul];
    if (silu->op != GGML_OP_UNARY || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU ||
        mul->op != GGML_OP_MUL || !df_hidden(g, j_silu, 1) || !vf_computed(mul) ||
        silu->src[1] || mul->src[2] || !q36_f32_contig(silu) || !q36_f32_contig(mul) ||
        ggml_nelements(silu) != n || !ggml_are_same_shape(mul, silu))
        return false;

    Tensor z_in = mm;
    if (silu->src[0] != mm) {
        Tensor zv = silu->src[0];
        const int j_zv = (zv && (zv->op == GGML_OP_VIEW || zv->op == GGML_OP_RESHAPE) &&
                          zv->src[0] == mm && zv->view_offs == 0 && q36_f32_contig(zv) &&
                          ggml_nelements(zv) == n)
                             ? vf_find_node(g, zv, j + 1, j_silu - 1)
                             : -1;
        if (j_zv < 0 || !df_hidden(g, j_zv, 1))
            return false;
        z_in = zv;
    }
    if (silu->src[0] != z_in)
        return false;

    Tensor att = (mul->src[0] == silu) ? mul->src[1] : ((mul->src[1] == silu) ? mul->src[0] : nullptr);
    if (!att || !q36_f32_contig(att) || !ggml_are_same_shape(att, mul))
        return false;
    const u64 aw = p.addr(w), ax = p.addr(x), ay = p.addr(mul), aatt = p.addr(att);
    if (!p.valid || (aw | ax) % 16 != 0 || !safe_output(p, mul, w) || !safe_output(p, mul, x) ||
        !safe_output(p, mul, att, true))
        return false;

    ba_args args = {{aw, ax, ay, aatt}, {k, k, k, n}, {n / 8u, 1u, 1u}, 0};
    if (!p.emit("mv_q8_silumul", args, ggml_nbytes(w)))
        return false;
    j = j_mul;
    return true;
}

// 5) Fused 1-token V + [RESHAPE] + K Q8_0 projections into existing mv_q8_kv.
static bool q36_kv_pair(Plan &p, const ggml_cgraph *g, int &j)
{
    if (!p.dev->shaders.count("mv_q8_kv"))
        return false;
    Tensor m0 = g->nodes[j];
    if (!df_mm(p, m0, GGML_TYPE_Q8_0))
        return false;
    const int j1 = vf_next_compute(g, j, 2);
    if (j1 < 0)
        return false;
    Tensor m1 = g->nodes[j1];
    if (!df_mm(p, m1, GGML_TYPE_Q8_0) || m1->src[1] != m0->src[1] || !ggml_are_same_shape(m0, m1))
        return false;
    Tensor w0 = m0->src[0], w1 = m1->src[0], x = m0->src[1];
    const u32 k = u32(w0->ne[0]), n = u32(w0->ne[1]);
    if (n % 4 != 0 || n > 1024)
        return false;
    // Leave gate + up + GLU pairs (e.g. shared expert) for q8_gu_swiglu so the GLU fuses too.
    if (j1 + 1 < g->n_nodes && g->nodes[j1 + 1]->op == GGML_OP_GLU)
        return false;
    // Do not steal if m1 depends on m0 or any intermediate between j and j1 is not a no-op.
    if (vf_depends(w1, m0) || vf_depends(x, m0) || !safe_output(p, m0, m1))
        return false;
    for (Tensor out : {m0, m1})
        for (Tensor in : {w0, w1, x})
            if (!safe_output(p, out, in))
                return false;
    ba_args args = {{p.addr(w0), p.addr(x), p.addr(m0), p.addr(w1), p.addr(m1)},
                    {k, k, k, n},
                    {n / 4u, 1u, 1u},
                    0};
    if (!p.emit("mv_q8_kv", args, ggml_nbytes(w0) + ggml_nbytes(w1)))
        return false;
    j = j1;
    return true;
}

// 6) Fused Attention + strided Gate Sigmoid + Mul (attn256_gate / split256 + merge256_gate).
// Replaces attn256 + copy_ff + sigmoid + mul (or attn256 + vf2_chain5) with one attention epilogue.
static bool q36_attn_gate(Plan &p, const ggml_cgraph *g, int &j)
{
    Tensor t = g->nodes[j];
    if (t->op != GGML_OP_FLASH_ATTN_EXT || !df_hidden(g, j, 1))
        return false;
    Tensor a = t->src[0], b = t->src[1], c = t->src[2], m = t->src[3];
    if (!a || !b || !c || a->type != GGML_TYPE_F32 || t->type != GGML_TYPE_F32 || a->ne[0] != 256 ||
        t->src[4] || t->src[5] || t->src[6] || t->src[7] || param(t, 1) != 0 || param(t, 2) != 0 ||
        b->type != GGML_TYPE_F16 || c->type != GGML_TYPE_F16 || a->nb[0] != 4 || b->nb[0] != 2 ||
        c->nb[0] != 2 || !ggml_are_same_shape(b, c) || b->ne[0] != 256 || !ggml_is_contiguous(t) ||
        (m && (m->type != GGML_TYPE_F16 || m->ne[0] < b->ne[1] || m->ne[1] < a->ne[1] || !ggml_is_contiguous(m))))
        return false;
    if (a->ne[1] <= 0 || a->ne[2] <= 0 || a->ne[3] <= 0 || ggml_nelements(a) > UINT32_MAX)
        return false;
    const u32 n_tokens = u32(a->ne[1]), n_head = u32(a->ne[2]), n_seq = u32(a->ne[3]);
    const int64_t flat_elems = int64_t(256) * n_head * n_tokens * n_seq;
    if (flat_elems > UINT32_MAX || ggml_nelements(t) != flat_elems)
        return false;

    // Expected pattern: FLASH_ATTN_EXT -> [RESHAPE attn_pregate] -> [VIEW gate_view] -> CONT -> SIGMOID -> MUL
    const int j_cont = vf_next_compute(g, j, 4);
    if (j_cont < 0)
        return false;
    Tensor cont = g->nodes[j_cont];
    if (cont->op != GGML_OP_CONT || !df_hidden(g, j_cont, 1) || !q36_f32_contig(cont) ||
        ggml_nelements(cont) != flat_elems)
        return false;
    Tensor gv = cont->src[0];
    if (!gv || gv->op != GGML_OP_VIEW || gv->type != GGML_TYPE_F32 ||
        gv->ne[0] != 256 || gv->ne[1] != n_head || gv->ne[2] != n_tokens || gv->ne[3] != n_seq ||
        gv->nb[0] != 4 || gv->nb[1] % 4 != 0 || gv->nb[2] % 4 != 0 ||
        gv->nb[1] / 4 > UINT32_MAX || gv->nb[2] / 4 > UINT32_MAX ||
        (n_seq > 1 && gv->nb[3] != size_t(n_tokens) * gv->nb[2]))
        return false;
    const int j_gv = vf_find_node(g, gv, j + 1, j_cont - 1);
    if (j_gv < 0 || !df_hidden(g, j_gv, 1))
        return false;

    const int j_sig = vf_next_compute(g, j_cont, 2);
    if (j_sig < 0)
        return false;
    const int j_mul = vf_next_compute(g, j_sig, 2);
    if (j_mul < 0)
        return false;
    Tensor sig = g->nodes[j_sig], mul = g->nodes[j_mul];
    if (sig->op != GGML_OP_UNARY || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID ||
        sig->src[0] != cont || sig->src[1] || !df_hidden(g, j_sig, 1) || !q36_f32_contig(sig) ||
        !ggml_are_same_shape(sig, cont) ||
        mul->op != GGML_OP_MUL || mul->src[2] || !vf_computed(mul) || !q36_f32_contig(mul) ||
        ggml_nelements(mul) != flat_elems)
        return false;

    Tensor att_in = (mul->src[0] == sig) ? mul->src[1] : ((mul->src[1] == sig) ? mul->src[0] : nullptr);
    if (!att_in || !ggml_are_same_shape(att_in, sig) || !ggml_are_same_shape(mul, att_in))
        return false;
    if (att_in != t) {
        const int j_ar = (att_in->op == GGML_OP_RESHAPE && att_in->src[0] == t && att_in->view_offs == 0 &&
                          q36_f32_contig(att_in) && ggml_nelements(att_in) == flat_elems)
                             ? vf_find_node(g, att_in, j + 1, j_mul - 1)
                             : -1;
        if (j_ar < 0 || !df_hidden(g, j_ar, 1))
            return false;
    }

    for (Tensor in : {a, b, c, m, gv})
        if (in && !safe_output(p, mul, in))
            return false;

    ba_args args = {{p.addr(a), p.addr(b), p.addr(c), p.addr(m ? m : b), p.addr(mul), 0, p.addr(gv)},
                    {},
                    {n_head, n_tokens, n_seq},
                    0};
    u32 *pp = args.push;
    unsigned index = 0;
    for (Tensor x : {a, b, c}) {
        if (index++ < 2)
            for (auto e : x->ne)
                *pp++ = u32(e);
        for (auto s : x->nb)
            *pp++ = u32(s / ggml_type_size(x->type));
    }
    for (auto e : (m ? m : b)->ne)
        *pp++ = u32(e);
    *pp++ = u32(t->op_params[0]);
    *pp++ = m != nullptr;
    u32 *parts_ptr = pp++;
    *parts_ptr = 0;
    *pp++ = u32(gv->nb[1] / 4);
    *pp++ = u32(gv->nb[2] / 4);

    const size_t work = size_t(ggml_nelements(a)) * b->ne[1] * 4;
    static const bool batch_split = getenv("GGML_AGX_DISABLE_BATCH_ATTN") == nullptr;
    if ((n_tokens == 1 || (n_tokens <= 4 && batch_split)) && b->ne[1] >= 512) {
        static const bool pair = getenv("GGML_AGX_DISABLE_PAIR_ATTN") == nullptr;
        auto aligned = [](Tensor x) { return (x->nb[1] | x->nb[2] | x->nb[3]) % 8 == 0; };
        const bool paired = pair && n_tokens == 4 && aligned(b) && aligned(c) &&
                            (args.buffers[0] | args.buffers[1] | args.buffers[2] | args.buffers[3]) % 16 == 0;
        u32 parts = std::min(64u, ceildiv(u32(b->ne[1]), paired ? 80u : 128u));
        const size_t per_part = ggml_nrows(a) * (256u + 2u) * sizeof(float);
        if (n_tokens > 1)
            parts = std::min(parts, u32(BA_SCRATCH_BYTES / per_part));
        if (parts >= 2 && parts * per_part <= BA_SCRATCH_BYTES && ba_prepare_scratch(p.dev->dev) == 0) {
            *parts_ptr = parts;
            args.buffers[5] = BA_SCRATCH_VA;
            args.groups[2] *= parts;
            if (paired)
                args.groups[1] /= 2;
            if (!p.emit(paired ? "paired256" : "split256", args, work))
                return false;
            args.groups[1] = n_tokens;
            args.groups[2] /= parts;
            if (!p.emit("merge256_gate", args)) {
                p.steps.pop_back();
                return false;
            }
            j = j_mul;
            return true;
        }
    }
    if (!p.emit("attn256_gate", args, work))
        return false;
    j = j_mul;
    return true;
}

// 7) Fused shared_expert_gate (F32 2048x1) + SIGMOID + MUL + ADD(moe) + ADD(residual) + RMS_NORM + MUL(gain).
// Works for both b=1 decode and b>1 prefill (1..1024 tokens) across all 40 layers.
static bool q36_shared_gate_add_rms_mul(Plan &p, const ggml_cgraph *g, int &j)
{
    if (j + 6 >= g->n_nodes)
        return false;
    Tensor mm = g->nodes[j], sig = g->nodes[j + 1], mul = g->nodes[j + 2], add_moe = g->nodes[j + 3];
    Tensor add_res = g->nodes[j + 4], norm = g->nodes[j + 5], gain_mul = g->nodes[j + 6];
    if (mm->op != GGML_OP_MUL_MAT || sig->op != GGML_OP_UNARY || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID ||
        mul->op != GGML_OP_MUL || add_moe->op != GGML_OP_ADD || add_res->op != GGML_OP_ADD ||
        norm->op != GGML_OP_RMS_NORM || gain_mul->op != GGML_OP_MUL)
        return false;
    if (!df_hidden(g, j, 1) || !df_hidden(g, j + 1, 1) || !df_hidden(g, j + 2, 1) ||
        !df_hidden(g, j + 3, 1) || !vf_computed(add_res) || !df_hidden(g, j + 5, 1) || !vf_computed(gain_mul))
        return false;
    if (sig->src[0] != mm || sig->src[1] || mul->src[2] || add_moe->src[2] || add_res->src[2] ||
        norm->src[0] != add_res || norm->src[1] || gain_mul->src[0] != norm || gain_mul->src[2])
        return false;

    Tensor wg = mm->src[0], x = mm->src[1];
    Tensor sv = (mul->src[1] == sig) ? mul->src[0] : ((mul->src[0] == sig) ? mul->src[1] : nullptr);
    Tensor rt = (add_moe->src[1] == mul) ? add_moe->src[0] : ((add_moe->src[0] == mul) ? add_moe->src[1] : nullptr);
    Tensor res = (add_res->src[0] == add_moe) ? add_res->src[1] : ((add_res->src[1] == add_moe) ? add_res->src[0] : nullptr);
    Tensor nw = gain_mul->src[1];
    if (!wg || !x || !sv || !rt || !res || !nw || has_matmul_scales(mm))
        return false;
    const int64_t tokens = x->ne[1];
    if (tokens < 1 || tokens > 1024)
        return false;
    if (!q36_f32_2048_mat(wg, 1) || !q36_f32_2048_mat(nw, 1) ||
        !q36_f32_contig(mm) || mm->ne[0] != 1 || mm->ne[1] != tokens || mm->ne[2] != 1 || mm->ne[3] != 1 ||
        !q36_f32_contig(sig) || !ggml_are_same_shape(sig, mm))
        return false;
    for (Tensor t : {x, sv, rt, res, mul, add_moe, add_res, norm, gain_mul})
        if (!q36_f32_2048_mat(t, tokens))
            return false;

    if (!safe_output(p, add_res, gain_mul, ggml_node_has_n_uses(g, j + 4, 1)))
        return false;
    for (Tensor out : {add_res, gain_mul})
        if (!safe_output(p, out, wg) || !safe_output(p, out, nw) ||
            !safe_output(p, out, x, true) || !safe_output(p, out, sv, true) ||
            !safe_output(p, out, rt, true) || !safe_output(p, out, res, true))
            return false;

    const u64 awg = p.addr(wg), ax = p.addr(x), asv = p.addr(sv), art = p.addr(rt);
    const u64 ares = p.addr(res), anw = p.addr(nw), aup = p.addr(add_res), ano = p.addr(gain_mul);
    if (!p.valid || (awg | ax | asv | art | ares | anw | aup | ano) % 16 != 0)
        return false;

    ba_args args = {{awg, ax, asv, art, ares, anw, aup, ano}, {u32(norm->op_params[0])}, {u32(tokens), 1u, 1u}, 0};
    if (!p.emit("q36_shared_gate_add_rms_mul", args))
        return false;
    j += 6;
    return true;
}

// 8) Vectorized 2048-wide ADD + RMS_NORM + MUL(gain) for 1..1024 tokens.
static bool q36_add_rms_mul(Plan &p, const ggml_cgraph *g, int &j)
{
    if (j + 2 >= g->n_nodes || g->nodes[j]->op != GGML_OP_ADD ||
        !ggml_can_fuse(g, j + 1, {GGML_OP_RMS_NORM, GGML_OP_MUL}))
        return false;
    Tensor sum = g->nodes[j], norm = g->nodes[j + 1], dst = g->nodes[j + 2];
    Tensor x = sum->src[0], res = sum->src[1], nw = dst->src[1];
    if (!x || !res || !nw || sum->src[2] || norm->src[0] != sum || norm->src[1] ||
        dst->src[0] != norm || dst->src[2] || !vf_computed(sum) || !vf_computed(dst))
        return false;
    const int64_t tokens = sum->ne[1];
    if (sum->ne[0] != 2048 || tokens < 1 || tokens > 1024 || !q36_f32_2048_mat(nw, 1))
        return false;
    for (Tensor t : {x, res, sum, norm, dst})
        if (!q36_f32_2048_mat(t, tokens))
            return false;

    if (!safe_output(p, sum, dst, ggml_node_has_n_uses(g, j, 1)))
        return false;
    for (Tensor out : {sum, dst})
        if (!safe_output(p, out, x, true) || !safe_output(p, out, res, true) || !safe_output(p, out, nw))
            return false;

    const u64 ax = p.addr(x), ares = p.addr(res), anw = p.addr(nw), asum = p.addr(sum), adst = p.addr(dst);
    if (!p.valid || (ax | ares | anw | asum | adst) % 16 != 0)
        return false;

    ba_args args = {{ax, ares, anw, asum, adst}, {u32(norm->op_params[0])}, {u32(tokens), 1u, 1u}, 0};
    if (!p.emit("q36_add_rms_mul_2048", args))
        return false;
    j += 2;
    return true;
}

// 9) Medium-batch (32..255 tokens, or Q8_0 up to 1024 when !id_mm_q8) grouped BN=8
// register-fed matrix-unit routed Gate + Up + SwiGLU (id_mmr_gu_q4k_8x8 / id_mmr_gu_q8_16x8).
static bool q36_id_mmr_gu(Plan &p, const ggml_cgraph *g, int &j)
{
    if (j + 2 >= g->n_nodes)
        return false;
    Tensor n0 = g->nodes[j], n1 = g->nodes[j + 1], glu = g->nodes[j + 2];
    if (n0->op != GGML_OP_MUL_MAT_ID || n1->op != GGML_OP_MUL_MAT_ID || glu->op != GGML_OP_GLU ||
        has_matmul_scales(n0) || has_matmul_scales(n1) ||
        ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || glu->op_params[1] != 0 ||
        !df_hidden(g, j, 1) || !df_hidden(g, j + 1, 1) || !vf_computed(glu))
        return false;
    Tensor gate = glu->src[0], up = glu->src[1];
    if (!((gate == n0 && up == n1) || (gate == n1 && up == n0)))
        return false;
    Tensor wg = gate->src[0], wu = up->src[0], x = gate->src[1], ids = gate->src[2];
    if (!wg || !wu || !x || !ids || up->src[1] != x || up->src[2] != ids ||
        gate->src[3] || up->src[3] || glu->src[2] ||
        wg->type != wu->type || (wg->type != GGML_TYPE_Q4_K && wg->type != GGML_TYPE_Q8_0) ||
        x->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 ||
        gate->type != GGML_TYPE_F32 || up->type != GGML_TYPE_F32 || glu->type != GGML_TYPE_F32 ||
        wg->ne[0] <= 0 || wg->ne[1] <= 0 || wg->ne[2] <= 0 ||
        wg->ne[0] != wu->ne[0] || wg->ne[1] != wu->ne[1] || wg->ne[2] != wu->ne[2] ||
        wg->ne[3] != 1 || wu->ne[3] != 1 || x->ne[0] != wg->ne[0] || x->ne[2] != ids->ne[1] || x->ne[3] != 1 ||
        ids->ne[0] != 8 || ids->ne[1] < 32 || ids->ne[1] > 1024 || ids->ne[2] != 1 || ids->ne[3] != 1 ||
        (x->ne[1] != 1 && x->ne[1] != ids->ne[0]) ||
        glu->ne[0] != wg->ne[1] || glu->ne[1] != ids->ne[0] || glu->ne[2] != ids->ne[1] || glu->ne[3] != 1 ||
        !ggml_is_contiguous(wg) || !ggml_is_contiguous(wu) || !ggml_is_contiguous(x) ||
        !ggml_is_contiguous(glu) || ids->nb[0] != 4 || ids->nb[1] % 4 != 0 ||
        (wg->view_offs | wu->view_offs | x->view_offs | ids->view_offs | glu->view_offs) % 16 != 0)
        return false;

    const bool is_q4k = wg->type == GGML_TYPE_Q4_K;
    const u32 k = u32(wg->ne[0]), n = u32(wg->ne[1]), experts = u32(wg->ne[2]);
    const u32 slots = u32(ids->ne[0]), tokens = u32(ids->ne[1]);
    static const bool id_mm_q8 = [] {
        const char *e = getenv("GGML_AGX_ID_MM_Q8");
        return e && !strcmp(e, "1");
    }();
    const Q36TurboCfg &cfg = q36_turbo_cfg();
    // Gate Q4_K and Q8_0 id_mmr on k >= 512 && n >= 512 by default (opt-in override via pair_id_mmr/all).
    // On TP2-halved Pair pp128 (N=256 gate/up, K=256 down), 78 synchronous 1 MiB host_reduce cuts +
    // shorter MoE GPU bursts collapse Apple PMP DVFS to idle P-state; keeping Pair on id_*_q4k_v3 /
    // id_q8_fast_r4 preserves Solo pp128 while recovering Pair pp128 on both Q4_K_M and Q8_0.
    if (!cfg.allow_id_mmr || tokens < 32 || tokens > 1024 || (!cfg.pair_id_mmr && (k < 512 || n < 512)))
        return false;
    if (is_q4k) {
        if (tokens >= experts || k % 256 != 0 || n % 8 != 0)
            return false;
    } else {
        if ((tokens >= experts && id_mm_q8) || k % 32 != 0 || n % 16 != 0)
            return false;
    }
    if (ggml_nbytes(wg) > UINT32_MAX || ggml_nbytes(wu) > UINT32_MAX || ggml_nbytes(x) > UINT32_MAX ||
        ggml_nbytes(glu) > UINT32_MAX || ggml_nbytes(ids) / 4 > UINT32_MAX)
        return false;

    const u32 active_max = std::min(experts, slots * tokens);
    const u32 tiles = active_max + (slots * tokens - active_max) / 8u;
    const u32 ids_offset = 1u + 2u * tiles;
    if ((ids_offset + tiles * 8u) * sizeof(u32) > BA_SCRATCH_BYTES)
        return false;
    const size_t work = ggml_row_size(wg->type, k) * n * tiles * 2;
    if (work > command_budget || ba_prepare_scratch(p.dev->dev) != 0)
        return false;

    const u64 awg = p.addr(wg), awu = p.addr(wu), ax = p.addr(x), aids = p.addr(ids), adst = p.addr(glu);
    if (!p.valid || (awg | awu | ax | aids | adst) % 16 != 0 ||
        !safe_output(p, glu, wg) || !safe_output(p, glu, wu) ||
        !safe_output(p, glu, x) || !safe_output(p, glu, ids))
        return false;

    ba_args prep = {{aids, BA_SCRATCH_VA, adst},
                    {slots, tokens, 1u, u32(ids->nb[1] / 4), 0u, experts, 0u, 0u, 8u, ids_offset,
                     n, n, n * slots},
                    {1u, 1u, 1u},
                    0};
    ba_args mm = q36_id_mmr_args(k, n, slots, u32(x->ne[1]), ids_offset);
    mm.buffers[0] = awg;
    mm.buffers[1] = ax;
    mm.buffers[2] = adst;
    mm.buffers[3] = awu;
    mm.buffers[4] = BA_SCRATCH_VA;
    mm.groups[0] = n / (is_q4k ? 8u : 16u);
    mm.groups[1] = tiles;
    mm.groups[2] = 1u;
    if (!p.emit("prep8", prep))
        return false;
    if (!p.emit(is_q4k ? "id_mmr_gu_q4k_8x8" : "id_mmr_gu_q8_16x8", mm, work)) {
        p.steps.pop_back();
        return false;
    }
    j += 2;
    return true;
}

static bool q36_turbo_fuse(Plan &p, const ggml_cgraph *g, int &j)
{
    if (!q36_turbo_enabled() || !g->use_counts || !g->visited_hash_set.size || !p.dev->experiments())
        return false;
    switch (g->nodes[j]->op) {
    case GGML_OP_CONCAT:
        return q36_gdn_conv_norm(p, g, j);
    case GGML_OP_GATED_DELTA_NET:
        return q36_gdn_direct(p, g, j);
    case GGML_OP_FLASH_ATTN_EXT:
        return q36_attn_gate(p, g, j);
    case GGML_OP_MUL_MAT:
        return q36_shared_gate_add_rms_mul(p, g, j) || q36_gdn_ba_q8(p, g, j) ||
               q36_z_silumul(p, g, j) || q36_kv_pair(p, g, j);
    case GGML_OP_ADD:
        return q36_add_rms_mul(p, g, j);
    case GGML_OP_MUL_MAT_ID:
        return q36_id_mmr_gu(p, g, j);
    default:
        return false;
    }
}
#endif
