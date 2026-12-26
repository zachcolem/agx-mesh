// SPDX-License-Identifier: MIT
// Included after verify-fuse.h. One token only. No scheduling across a graph
// boundary. The caller records the entire consumed range in BeFootprint.
#ifdef BA_G13
// vf_hidden() for matchers that also walk over the VIEW, PERMUTE and TRANSPOSE nodes between the operations
// they fuse. Such a node computes nothing and its producer is part of the same match, so its own use count
// decides, as for a reshape in vf_hidden(). A computed in-place view keeps ggml's guard.
static bool df_hidden(const ggml_cgraph *g, int j, int uses)
{
    Tensor t = g->nodes[j];
    if (t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE)
        return (t->flags & GGML_TENSOR_FLAG_COMPUTE) && !(t->flags & GGML_TENSOR_FLAG_OUTPUT) &&
               ggml_node_get_use_count(g, j) == uses;
    return vf_hidden(g, j, uses);
}

static bool df_vector(Tensor t, int64_t width)
{
    return t && t->type == GGML_TYPE_F32 && t->ne[0] == width && ggml_is_vector(t) && ggml_is_contiguous(t);
}

// GGML_AGX_SOLO3 variant of a kernel: same bindings, push block and grid, and
// the same output bits. Only its load and wait arrangement differs.
static const char *df_variant(Plan &p, const char *name, const char *variant, unsigned feature)
{
    return (solo3() & feature) && p.dev->shaders.count(variant) ? variant : name;
}

// Keep the ADD result even when the residual also feeds a later block.
// A single-use ADD may share its storage with the final scaled output.
static bool df_residual(Plan &p, const ggml_cgraph *g, int &j, bool post)
{
    int a = j + (post ? 2 : 0);
    if (a + 2 >= g->n_nodes || g->nodes[a]->op != GGML_OP_ADD ||
        !ggml_can_fuse(g, a + 1, {GGML_OP_RMS_NORM, GGML_OP_MUL}))
        return false;
    Tensor sum = g->nodes[a], norm = g->nodes[a + 1], dst = g->nodes[a + 2];
    Tensor x = sum->src[0], skip = sum->src[1], w = dst->src[1], pw = nullptr;
    const auto k = sum->ne[0];
    if (k < 512 || k > 65536 || k % 256 || !vf_computed(sum) || sum->src[2] ||
        norm->src[0] != sum || norm->src[1] || dst->src[0] != norm || dst->src[2])
        return false;
    if (post) {
        if (k != 6656 || !ggml_can_fuse(g, j, {GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD}) ||
            x != g->nodes[j + 1] || x->src[0] != g->nodes[j] || x->src[2] || g->nodes[j]->src[1])
            return false;
        pw = x->src[1];
        x = g->nodes[j]->src[0];
        if (!df_vector(pw, k) || !df_vector(g->nodes[j], k) || !df_vector(g->nodes[j + 1], k))
            return false;
    }
    for (Tensor t : {x, skip, w, sum, norm, dst})
        if (!df_vector(t, k))
            return false;
    if (!safe_output(p, sum, dst, ggml_node_has_n_uses(g, a, 1)))
        return false;
    for (Tensor out : {sum, dst})
        if (!safe_output(p, out, x, true) || !safe_output(p, out, skip, true) ||
            !safe_output(p, out, w) || (pw && !safe_output(p, out, pw)))
            return false;
    ba_args args = {{p.addr(x), p.addr(skip), p.addr(w), p.addr(sum), p.addr(dst), pw ? p.addr(pw) : 0},
                    {u32(k), u32(norm->op_params[0]), post ? u32(g->nodes[j]->op_params[0]) : 0u},
                    {1, 1, 1}, 0};
    const char *name = post ? df_variant(p, "post_add_rms_mul", "post_add_rms_mul_w3", S3_POST) : "add_rms_mul";
    if (k == 8192) {
        const char *flag = getenv("GGML_AGX_RMS8192");
        bool vec = flag && !strcmp(flag, "1") && p.dev->shaders.count("rms8192") &&
                   ((p.addr(sum) | p.addr(norm)) % 16 == 0);
        name = vec ? "add_rms_mul8k" : "add_rms_reduce8k";
    }
    if (!p.emit(name, args))
        return false;
    j = a + 2;
    return true;
}

// Head dimension 128, contiguous, one token. vf_width sees [128,32,1]
// as 32 tokens and misses the broadcast gain on the Q side.
struct DfHead {
    Tensor src, gain, dst, pos;
    int last;
    ba_args args;
};

static bool df_head(const ggml_cgraph *g, int j, DfHead &h)
{
    if (!ggml_can_fuse(g, j, {GGML_OP_RMS_NORM, GGML_OP_MUL}))
        return false;
    Tensor norm = g->nodes[j], mul = g->nodes[j + 1];
    Tensor x = norm->src[0], gain = mul->src[1];
    if (!x || x->ne[0] != 128 || x->ne[1] < 1 || x->ne[1] > 1024 || !ggml_is_matrix(x) ||
        !df_vector(gain, 128) || norm->src[1] || mul->src[0] != norm || mul->src[2])
        return false;
    for (Tensor t : {x, norm, mul})
        if (t->type != GGML_TYPE_F32 || !ggml_are_same_shape(t, x) || !ggml_is_contiguous(t))
            return false;
    h = {x, gain, mul, nullptr, j + 1, {}};
    h.args.groups[0] = u32(x->ne[1]);
    h.args.groups[1] = h.args.groups[2] = 1;
    u32 *s = h.args.push;
    s[0] = norm->op_params[0];
    if (j + 2 == g->n_nodes || g->nodes[j + 2]->op != GGML_OP_ROPE)
        return true;
    Tensor r = g->nodes[j + 2], pos = r->src[1];
    const auto *op = r->op_params;
    int nd = op[1];
    if (!ggml_node_has_n_uses(g, j + 1, 1) || !vf_computed(r) || r->src[0] != mul || r->src[2] ||
        !pos || pos->type != GGML_TYPE_I32 || !ggml_is_scalar(pos) || r->type != GGML_TYPE_F32 ||
        !ggml_are_same_shape(r, x) || !ggml_is_contiguous(r) || op[2] != GGML_ROPE_TYPE_NORMAL ||
        op[15] != 0 || nd <= 0 || nd > 128 || nd % 2)
        return false;
    float corr[2] = {};
    if (param(r, 7) != 0)
        ggml_rope_yarn_corr_dims(nd, op[4], param(r, 5), param(r, 9), param(r, 10), ggml_rope_get_truncate(r), corr);
    s[1] = nd;
    s[2] = op[6];
    s[3] = op[7];
    s[4] = op[8];
    s[5] = bits(corr[0]);
    s[6] = bits(corr[1]);
    s[7] = bits(powf(param(r, 5), -2.f / nd));
    h.pos = pos;
    h.dst = r;
    ++h.last;
    return true;
}

static bool df_norm_plan(Plan &p, const ggml_cgraph *g, int j, DfHead &h)
{
    if (!df_head(g, j, h) || (!h.pos && h.src->ne[1] <= VF_MAX_TOKENS) ||
        !safe_output(p, h.dst, h.src, true) ||
        !safe_output(p, h.dst, h.gain) || (h.pos && !safe_output(p, h.dst, h.pos)))
        return false;
    auto *b = h.args.buffers;
    b[0] = p.addr(h.src);
    b[1] = p.addr(h.gain);
    b[2] = h.pos ? p.addr(h.pos) : b[1];
    b[3] = p.addr(h.dst);
    return p.valid;
}

static bool df_norm(Plan &p, const ggml_cgraph *g, int &j)
{
    DfHead h{};
    if (!df_norm_plan(p, g, j, h) || !p.emit(df_variant(p, "norm_rope", "norm_rope_w3", S3_NORM), h.args))
        return false;
    j = h.last;
    return true;
}

static bool df_mm(Plan &p, Tensor t, ggml_type fmt)
{
    if (t->op != GGML_OP_MUL_MAT || !vf_computed(t) || t->src[2] || t->src[3] || t->src[4])
        return false;
    Tensor w = t->src[0], x = t->src[1];
    if (!w || w->type != fmt || !ggml_is_matrix(w) || !ggml_is_contiguous(w) ||
        w->ne[0] < 512 || w->ne[0] % 256 || w->ne[1] % 4 || ggml_nelements(w) > UINT32_MAX ||
        ggml_nbytes(w) > UINT32_MAX || !df_vector(x, w->ne[0]) || !df_vector(t, w->ne[1]))
        return false;
    return (p.addr(w) | p.addr(x) | p.addr(t)) % 16 == 0 && p.valid;
}

// K -> reshape -> norm -> gain -> [RoPE] -> V -> reshape ->
// view K -> set K -> view V -> set V. Produce raw K in the otherwise
// hidden final K slot. Both projections must survive into the second launch.
// The cache writer stays opaque, including the mandatory K/V dependency.
struct DfCache {
    DfHead h;            // normalize, rotate and store K; store V
    ba_args kv;          // mv_q8_kv
    Tensor k, v, kc, vc; // raw K lands in h.dst, raw V in v
    size_t work;
    int last;
};

static bool df_cache_plan(Plan &p, const ggml_cgraph *g, int j, DfCache &out)
{
    if (j + 9 >= g->n_nodes || g->nodes[j + 1]->op != GGML_OP_RESHAPE ||
        !p.dev->shaders.count("mv_q8_kv") || !p.dev->shaders.count("norm_rope_set_rows"))
        return false;
    DfHead h{};
    if (!df_head(g, j + 2, h) || h.last + 6 >= g->n_nodes)
        return false;
    auto *n = g->nodes + h.last + 1;
    Tensor k = g->nodes[j], v = n[0], vr = n[1], kf = n[2], kc = n[3], vf = n[4], vc = n[5];
    if (!df_mm(p, k, GGML_TYPE_Q8_0) || !df_mm(p, v, GGML_TYPE_Q8_0) || v->src[1] != k->src[1] ||
        !ggml_are_same_shape(k, v) || h.src != g->nodes[j + 1] || h.src->src[0] != k ||
        ggml_nelements(h.src) != k->ne[0] || vr->op != GGML_OP_RESHAPE || vr->src[0] != v ||
        h.src->view_offs || vr->view_offs || kf->view_offs || vf->view_offs ||
        !ggml_are_same_shape(vr, h.src) || !ggml_is_contiguous(vr) || vr->type != GGML_TYPE_F32 ||
        kf->op != GGML_OP_VIEW || vf->op != GGML_OP_VIEW || kf->src[0] != h.dst || vf->src[0] != vr ||
        !df_vector(kf, k->ne[0]) || !df_vector(vf, v->ne[0]) || p.addr(kf) != p.addr(h.dst) ||
        p.addr(vf) != p.addr(v) || p.addr(h.src) != p.addr(k) || p.addr(vr) != p.addr(v))
        return false;
    for (int i = j; i <= h.last + 5; ++i)
        if (i != h.last + 4 && !df_hidden(g, i, 1))
            return false;
    if (h.dst->view_src || k->view_src || v->view_src || kc == vc || (p.addr(h.dst) % 16) || !ggml_are_same_shape(kc, vc))
        return false;
    Tensor ki = kc->src[1], vi = vc->src[1];
    for (Tensor t : {kc, vc}) {
        Tensor idx = t->src[1];
        if (t->op != GGML_OP_SET_ROWS || !vf_computed(t) || t->src[0] != (t == kc ? kf : vf) ||
            !idx || (idx->type != GGML_TYPE_I64 && idx->type != GGML_TYPE_I32) || !ggml_is_scalar(idx) ||
            !t->src[2] || p.addr(t) != p.addr(t->src[2]) || t->type != GGML_TYPE_F16 ||
            t->ne[0] != k->ne[0] || !ggml_is_matrix(t) || !ggml_is_contiguous(t) ||
            ggml_nelements(t) > UINT32_MAX)
            return false;
    }
    Tensor wk = k->src[0], wv = v->src[0], x = k->src[1];
    // Reordering V must not clobber a later read (including either index).
    for (Tensor out : {h.dst, v, kc, vc}) {
        for (Tensor src : {wk, wv, x, h.gain, h.pos, ki, vi})
            if (src && !safe_output(p, out, src))
                return false;
        for (Tensor other : {h.dst, v, kc, vc})
            if (out != other && !safe_output(p, out, other))
                return false;
    }
    u32 width = u32(k->ne[0]);
    ba_args kv = {{p.addr(wk), p.addr(x), p.addr(h.dst), p.addr(wv), p.addr(v)},
                  {u32(x->ne[0])}, {width / 4, 1, 1}, 0};
    auto *b = h.args.buffers;
    b[0] = kv.buffers[2];
    b[1] = p.addr(h.gain);
    b[2] = h.pos ? p.addr(h.pos) : b[1];
    b[3] = p.addr(kc);
    b[4] = kv.buffers[4];
    b[5] = p.addr(vc);
    b[6] = p.addr(ki);
    b[7] = p.addr(vi);
    h.args.push[9] = width;
    h.args.push[10] = u32(kc->ne[1]);
    out = {h, kv, k, v, kc, vc, ggml_nbytes(wk) + ggml_nbytes(wv), h.last + 6};
    return p.valid;
}

static bool df_cache(Plan &p, const ggml_cgraph *g, int &j)
{
    DfCache c{};
    // Both names, all tensor mappings and all dependencies checked before emission.
    if (!df_cache_plan(p, g, j, c) || !p.emit("mv_q8_kv", c.kv, c.work))
        return false;
    if (!p.emit(df_variant(p, "norm_rope_set_rows", "norm_rope_set_rows_w3", S3_NORM), c.h.args)) {
        p.steps.pop_back();
        return false;
    }
    j = c.last;
    return true;
}

static bool df_gate(Plan &p, const ggml_cgraph *g, int &j)
{
    if (j + 2 >= g->n_nodes || !ggml_node_has_n_uses(g, j, 1) || !ggml_node_has_n_uses(g, j + 1, 1))
        return false;
    Tensor a = g->nodes[j], b = g->nodes[j + 1], y = g->nodes[j + 2];
    if (!vf_computed(b) || !vf_computed(y) || y->src[2] || !df_vector(y, a->ne[0]))
        return false;
    u32 n = u32(y->ne[0]);
    if (y->op == GGML_OP_GLU && !y->op_params[1] &&
        (ggml_get_glu_op(y) == GGML_GLU_OP_SWIGLU || ggml_get_glu_op(y) == GGML_GLU_OP_GEGLU) &&
        df_mm(p, a, GGML_TYPE_Q4_K) && df_mm(p, b, GGML_TYPE_Q4_K)) {
        // Isolate the high-bandwidth FFN projection for A/B runs.
        static const char *ffn = getenv("GGML_AGX_DENSE_FUSE_FFN");
        if (ffn && !strcmp(ffn, "0"))
            return false;
        if (y->src[0] == b)
            std::swap(a, b);
        if (y->src[0] != a || y->src[1] != b || a->src[1] != b->src[1] || !ggml_are_same_shape(a, b))
            return false;
        Tensor w = a->src[0], u = b->src[0], x = a->src[1];
        if (!safe_output(p, y, w) || !safe_output(p, y, u) || !safe_output(p, y, x) || p.addr(y) % 16)
            return false;
        const u32 k = u32(x->ne[0]);
        const u32 glu_op = ggml_get_glu_op(y) == GGML_GLU_OP_GEGLU ? 1u : 0u;
        static const char *v3 = getenv("GGML_AGX_Q4K_V3");
        const bool use_v3_r4 = v3 && (!strcmp(v3, "1") || !strcmp(v3, "r8"));
        const bool use_v3_r2 = v3 && !strcmp(v3, "2");
        if ((use_v3_r4 && k % 256 == 0) || (use_v3_r2 && k % 512 == 0)) {
            const char *kname = use_v3_r4 ? "ffn_gate_up_glu_q4k_r4" : "ffn_gate_up_glu_q4k";
            const u32 rows = use_v3_r4 ? 4u : 2u;
            if (n % rows == 0 && p.dev->shaders.count(kname)) {
                ba_args args = {{p.addr(w), p.addr(x), p.addr(y), p.addr(u)},
                                {k, k, k, n, 0x000f000fu, 0x00f000f0u, 0x003f003fu, 0x33800000u, 0x35800000u, glu_op},
                                {n / rows, 1, 1}, 0};
                if (p.emit(kname, args, ggml_nbytes(w) + ggml_nbytes(u))) {
                    j += 2;
                    return true;
                }
            }
        }
        if (glu_op != 0u)
            return false;
        ba_args args = {{p.addr(w), p.addr(x), p.addr(y), p.addr(u)}, {k}, {n / 4, 1, 1}, 0};
        if (!p.emit("mv_q4k_swiglu", args, ggml_nbytes(w) + ggml_nbytes(u)))
            return false;
    } else if (y->op == GGML_OP_MUL && b->op == GGML_OP_UNARY && ggml_get_unary_op(b) == GGML_UNARY_OP_SIGMOID &&
               b->src[0] == a && !b->src[1] && y->src[1] == b && df_mm(p, a, GGML_TYPE_Q8_0) && n % 8 == 0) {
        Tensor w = a->src[0], x = a->src[1], att = y->src[0];
        if (!df_vector(b, n) || !df_vector(att, n) || !safe_output(p, y, w) || !safe_output(p, y, x) ||
            !safe_output(p, y, att, true) || (p.addr(y) | p.addr(att)) % 16)
            return false;
        ba_args args = {{p.addr(w), p.addr(x), p.addr(y), p.addr(att)}, {u32(x->ne[0])}, {n / 8, 1, 1}, 0};
        if (!p.emit("mv_q8_sigmul", args, ggml_nbytes(w)))
            return false;
    } else {
        return false;
    }
    j += 2;
    return true;
}

static bool dense_fuse(Plan &p, const ggml_cgraph *g, int &j)
{
    static const bool enabled = [] {
        const char *v = getenv("GGML_AGX_DENSE_FUSE");
        return v && !strcmp(v, "1");
    }();
    if (!enabled || !g->use_counts || !g->visited_hash_set.size || !p.dev->experiments())
        return false;
    switch (g->nodes[j]->op) {
    case GGML_OP_ADD: return df_residual(p, g, j, false);
    case GGML_OP_RMS_NORM: return df_residual(p, g, j, true) || df_norm(p, g, j);
    case GGML_OP_MUL_MAT: return df_cache(p, g, j) || df_gate(p, g, j);
    default: return false;
    }
}
#endif
