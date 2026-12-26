// SPDX-License-Identifier: MIT
// Included once by backend.cpp after barrier-elide.h. One decode token on G13S.
//
// GGML_AGX_SOLO3=block (or =1), on top of GGML_AGX_DENSE_FUSE=1: one gated
// attention block
//
//     Q = Wq x -> reshape -> norm -> gain -> [RoPE]
//     K = Wk x -> reshape -> norm -> gain -> [RoPE],  V = Wv x -> reshape
//     view K -> set K -> view V -> set V -> views... -> attention -> reshape
//     G = Wg x -> sigmoid -> attention * sigmoid(G)
//
// becomes four launches and three barriers where dense-fuse.h alone needs six
// and five:
//
//     mv_q8_qgkv            Wq x, Wg x, Wk x and Wv x          | barrier
//     norm_rope             normalize and rotate Q   (no barrier: independent)
//     norm_rope_set_rows    normalize, rotate, store K; store V | barrier
//     attn128_g / _w3g      attention times sigmoid(G)          | barrier
//
// The four projections share only their input, so nothing orders them. The
// gate is needed long before its own graph node, though, and no tensor of the
// graph can hold it until then: the allocator lends the gate node's storage to
// the live query, and the attention node's storage to the key and value
// projections. It is therefore parked at the top of the device scratch, which
// only this block's own launches touch between the projection and the
// attention kernel that folds the multiply in. Raw K and raw V are written
// one launch earlier than dense-fuse.h writes them, so they are checked
// against everything the query side reads or writes; an overlap falls back to
// the unfused path. The last layer (gate of a row copy) is left to it too.
#ifdef BA_G13
// Split attention keeps its partial sums at the bottom of the same scratch.
constexpr u64 S3_PARK_BYTES = 64 << 10;
constexpr u64 S3_PARK_VA = BA_SCRATCH_VA + BA_SCRATCH_BYTES - S3_PARK_BYTES;

static bool s3_overlap(const BeInterval &a, const BeInterval &b)
{
    return a.lo < b.hi && b.lo < a.hi;
}

// GGML_AGX_SOLO3_LOG=1: say once per reason why a block stayed unfused.
static bool s3_no(const char *why)
{
    static const bool on = [] {
        const char *v = getenv("GGML_AGX_SOLO3_LOG");
        return v && !strcmp(v, "1");
    }();
    static std::set<std::string> seen;
    if (on && seen.insert(why).second)
        fprintf(stderr, "AGX solo3 block: not fused, %s\n", why);
    return false;
}

static bool s3_block(Plan &p, const ggml_cgraph *g, int &j, std::vector<BeFootprint> *fps)
{
    static const bool dense = [] {
        const char *v = getenv("GGML_AGX_DENSE_FUSE");
        return v && !strcmp(v, "1");
    }();
    Tensor q = g->nodes[j];
    if (!(solo3() & S3_BLOCK) || !dense || !p.dev || q->op != GGML_OP_MUL_MAT || !g->use_counts ||
        !g->visited_hash_set.size || !p.dev->experiments() || !p.dev->shaders.count("mv_q8_qgkv") ||
        j + 3 >= g->n_nodes || g->nodes[j + 1]->op != GGML_OP_RESHAPE)
        return false;

    // Query side, then df_cache's window directly behind it.
    DfHead hq{};
    DfCache kv{};
    if (!df_mm(p, q, GGML_TYPE_Q8_0) || q->ne[0] % 8 || !df_norm_plan(p, g, j + 2, hq) ||
        hq.src != g->nodes[j + 1] || hq.src->src[0] != q || hq.src->view_offs || p.addr(hq.src) != p.addr(q) ||
        ggml_nelements(hq.src) != q->ne[0])
        return false; // not a query projection at all: say nothing
    if (!df_cache_plan(p, g, hq.last + 1, kv) || kv.k->src[1] != q->src[1])
        return s3_no("no key and value window behind the query");

    // Views of the query and of both caches, the attention, then its gate.
    int f = kv.last + 1;
    while (f < g->n_nodes && f <= kv.last + 12 && vf_noop(g->nodes[f]))
        ++f;
    if (f + 4 >= g->n_nodes || g->nodes[f]->op != GGML_OP_FLASH_ATTN_EXT)
        return s3_no("no attention behind the cache writes");
    Tensor att = g->nodes[f], cur = g->nodes[f + 1], gate = g->nodes[f + 2], sig = g->nodes[f + 3];
    Tensor y = g->nodes[f + 4], x = q->src[1];
    const int64_t n = gate->ne[0];
    // Neither the ungated attention nor the gate or its sigmoid ever exist.
    for (int i = f; i < f + 4; ++i)
        if (!vf_hidden(g, i, 1))
            return s3_no("the attention or its gate is observable or shared");
    if (!vf_computed(att) || att->type != GGML_TYPE_F32 || !ggml_is_contiguous(att) || att->ne[2] != 1 ||
        att->ne[3] != 1 || ggml_nelements(att) != n || att->view_src || cur->op != GGML_OP_RESHAPE ||
        cur->src[0] != att || cur->view_offs || !df_vector(cur, n) || !df_mm(p, gate, GGML_TYPE_Q8_0) ||
        gate->src[1] != x || n % 8 || sig->op != GGML_OP_UNARY ||
        ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || sig->src[0] != gate || sig->src[1] ||
        !df_vector(sig, n) || !vf_computed(y) || y->op != GGML_OP_MUL || y->src[0] != cur || y->src[1] != sig ||
        y->src[2] || !df_vector(y, n) || size_t(n) * sizeof(float) > S3_PARK_BYTES || !p.valid)
        return s3_no("the attention is not followed by its sigmoid gate");

    Tensor wq = q->src[0], wg = gate->src[0], wk = kv.k->src[0], wv = kv.v->src[0];
    Tensor ki = kv.kc->src[1], vi = kv.vc->src[1], mask = att->src[3];
    BeInterval iq, ikraw, ivraw, iqd, ikc, ivc, iy, ia, ib, ic;
    if (!be_tensor_interval(p, q, iq) || !be_tensor_interval(p, kv.h.dst, ikraw) || !be_tensor_interval(p, kv.v, ivraw) ||
        !be_tensor_interval(p, hq.dst, iqd) || !be_tensor_interval(p, kv.kc, ikc) ||
        !be_tensor_interval(p, kv.vc, ivc) || !be_tensor_interval(p, y, iy) ||
        !be_tensor_interval(p, att->src[0], ia) || !be_tensor_interval(p, att->src[1], ib) ||
        !be_tensor_interval(p, att->src[2], ic))
        return s3_no("a tensor has no address range");
    // The attention must read exactly what this block produces.
    auto inside = [](const BeInterval &a, const BeInterval &b) { return a.lo >= b.lo && a.hi <= b.hi; };
    if (!inside(ia, iqd) || !inside(ib, ikc) || !inside(ic, ivc))
        return s3_no("the attention reads another query or cache");
    // No launch may write a tensor the block only reads.
    std::vector<BeInterval> inputs;
    for (Tensor t : {wq, wg, wk, wv, x, hq.gain, hq.pos, kv.h.gain, kv.h.pos, ki, vi, mask}) {
        if (!t)
            continue;
        if (!be_tensor_interval(p, t, inputs.emplace_back()))
            return s3_no("an input has no address range");
    }
    for (const BeInterval &w : {iq, ikraw, ivraw, iqd, ikc, ivc, iy})
        for (const BeInterval &r : inputs)
            if (s3_overlap(w, r))
                return s3_no("an output overlaps an input");
    // Raw Q, raw K and raw V are written by the first launch, and with the
    // final Q and both caches all of them are live at once. The rotated Q may
    // be the raw Q's words (df_norm_plan), nothing else may overlap.
    const BeInterval live[] = {iq, ikraw, ivraw, ikc, ivc, iqd};
    for (size_t a = 0; a < std::size(live); ++a)
        for (size_t b = a + 1; b < std::size(live); ++b)
            if (s3_overlap(live[a], live[b]) && !(a == 0 && b + 1 == std::size(live)))
                return s3_no("an early key or value projection overlaps a live tensor");
    // The product replaces the attention's own output, whose storage the
    // allocator may have taken from the raw K and V (dead by then). It must
    // leave everything the attention reads alone.
    if (s3_overlap(iy, iqd) || s3_overlap(iy, ikc) || s3_overlap(iy, ivc))
        return s3_no("the product overlaps something the attention reads");

    // Three outputs through one binding: offsets from the lowest address.
    const u64 outs[] = {p.addr(q), kv.kv.buffers[2], kv.kv.buffers[4]};
    const u64 anchor = *std::min_element(std::begin(outs), std::end(outs));
    u32 at[3];
    for (int i = 0; i < 3; ++i) {
        if (outs[i] % 16 || (outs[i] - anchor) / sizeof(float) > (1u << 30))
            return s3_no("the projections are misaligned or too far apart");
        at[i] = u32((outs[i] - anchor) / sizeof(float));
    }
    if (ba_prepare_scratch(p.dev->dev))
        return s3_no("no scratch");
    const u32 nq = u32(q->ne[0]), ng = u32(n), nk = u32(kv.k->ne[0]);
    ba_args proj = {{p.addr(wq), p.addr(x), anchor, p.addr(wg), p.addr(wk), p.addr(wv), S3_PARK_VA},
                    {u32(x->ne[0]), nq / 8, ng / 8, at[0], at[1], at[2]},
                    {nq / 8 + ng / 8 + nk / 4, 1, 1},
                    0};
    const size_t first = p.steps.size();
    auto undo = [&] {
        p.steps.erase(p.steps.begin() + first, p.steps.end());
        return s3_no("a kernel is missing or the attention took another path");
    };
    if (!p.valid || !p.emit("mv_q8_qgkv", proj, ggml_nbytes(wq) + ggml_nbytes(wg) + kv.work))
        return false;
    if (!p.emit(df_variant(p, "norm_rope", "norm_rope_w3", S3_NORM), hq.args) ||
        !p.emit(df_variant(p, "norm_rope_set_rows", "norm_rope_set_rows_w3", S3_NORM), kv.h.args))
        return undo();
    // Plan the attention as usual, then swap in the kernel that also gates.
    const size_t attention = p.steps.size();
    if (!p.node(att) || p.steps.size() == attention || p.steps.size() > attention + 2)
        return undo();
    auto is = [&](const Step &s, const char *name) {
        auto it = p.dev->shaders.find(name);
        return it != p.dev->shaders.end() && s.kernel == &it->second;
    };
    Step &last = p.steps.back();
    const u64 ay = p.addr(y);
    const bool split = p.steps.size() == attention + 2;
    const char *gated = (ay % 4 != 0) ? nullptr
                        : split       ? (is(last, "merge128") ? "merge128_g" : nullptr)
                        : is(last, "attn128") ? "attn128_g"
                        : is(last, "attn128_w3") ? (ay % 16 == 0 ? "attn128_w3g" : "attn128_g")
                                                 : nullptr;
    // The partial sums of a split attention must end below the parked gate.
    if (split && ((!is(p.steps[attention], "split128") && !is(p.steps[attention], "split128_w3")) ||
                  u64(last.args.push[26]) * ggml_nrows(att->src[0]) * (128 + 2) * sizeof(float) >
                      BA_SCRATCH_BYTES - S3_PARK_BYTES))
        gated = nullptr;
    auto kernel = gated ? p.dev->shaders.find(gated) : p.dev->shaders.end();
    if (kernel == p.dev->shaders.end())
        return undo();
    last.kernel = &kernel->second;
    last.args.buffers[4] = ay;
    last.args.buffers[6] = S3_PARK_VA;

    if (fps) {
        BeFootprint a, b, c;
        // The parked gate is private to this block: no other launch can name it.
        a.writes = {iq, ikraw, ivraw, {S3_PARK_VA, S3_PARK_VA + S3_PARK_BYTES}};
        for (Tensor t : {wq, wg, wk, wv, x})
            be_tensor_interval(p, t, a.reads.emplace_back());
        b.writes = {iqd};
        b.reads = {iq};
        c.writes = {ikc, ivc};
        c.reads = {ikraw, ivraw};
        for (Tensor t : {hq.gain, hq.pos})
            if (t)
                be_tensor_interval(p, t, b.reads.emplace_back());
        for (Tensor t : {kv.h.gain, kv.h.pos, ki, vi})
            if (t)
                be_tensor_interval(p, t, c.reads.emplace_back());
        fps->push_back(std::move(a));
        fps->push_back(std::move(b));
        fps->push_back(std::move(c));
        // The attention keeps both of its barriers, as it does unfused.
        for (size_t s = attention; s < p.steps.size(); ++s)
            fps->emplace_back().opaque = true;
    }
    j = f + 4;
    return true;
}
#endif
