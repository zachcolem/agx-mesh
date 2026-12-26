// SPDX-License-Identifier: MIT
// Fused small-op chains for verify and decode widths (1 to 16 tokens).
// Included once by backend.cpp after Plan and the prefill fusions.
//
// GGML_AGX_VERIFY_FUSE=1, 2 or 3 enables groups through that number.
// A comma list selects individual patterns by the names in vf_mask().
// GGML_AGX_VERIFY_FUSE2 and GGML_AGX_VERIFY_FUSE3 add entire groups, so
// leave both unset when testing a subset. Every pattern keeps
// the unfused per-element expressions and their FP32 rounding (see
// verify.comp), refuses observable intermediates and checks that no
// output overlaps an input another workgroup still reads.

enum : unsigned {
    VF_HC = 1,
    VF_SHARED = 2,
    VF_WEIGHTED = 4,
    VF_ROUTER = 8,
    VF_HCPRE = 16,
    VF_NORM = 32,
    VF_CHAIN = 64,
    VF_ALL = 127,
    VF2_ROUTER = 128,
    VF2_CONV_SILU = 256,
    VF2_COPY4 = 512,
    VF2_GET_ROWS3 = 1024,
    VF2_CONCAT_CPY = 2048,
    VF2_CHAIN5 = 4096,
    VF2_SET_ROWS2 = 8192,
    VF2_ALL = 128 | 256 | 512 | 1024 | 2048 | 4096 | 8192,
    VF3_HC_POST_GAIN = 16384,
    VF3_NORM_ROPE = 32768,
    VF3_Q8_HC_SILU = 65536,
    VF3_ALL = 16384 | 32768 | 65536,
};
static constexpr int64_t VF_MAX_TOKENS = 16;

static unsigned vf_mask()
{
    static const unsigned mask = [] {
        const char *v = getenv("GGML_AGX_VERIFY_FUSE");
        const char *v2 = getenv("GGML_AGX_VERIFY_FUSE2");
        const char *v3 = getenv("GGML_AGX_VERIFY_FUSE3");
        const bool w2 = v2 && *v2 && strcmp(v2, "0") != 0;
        const bool w3 = v3 && *v3 && strcmp(v3, "0") != 0;
        if ((!v || !*v || !strcmp(v, "0")) && !w2 && !w3)
            return 0u;
        unsigned m = 0;
        if (w3 && (!v || !*v))
            return unsigned(VF_ALL | VF2_ALL | VF3_ALL);
        if (w2 && (!v || !*v))
            return unsigned(VF_ALL | VF2_ALL);
        if (v && (!strcmp(v, "1") || !strcmp(v, "all"))) {
            m = unsigned(VF_ALL);
        } else if (v && (!strcmp(v, "2") || !strcmp(v, "all2"))) {
            m = unsigned(VF_ALL | VF2_ALL);
        } else if (v && (!strcmp(v, "3") || !strcmp(v, "all3"))) {
            m = unsigned(VF_ALL | VF2_ALL | VF3_ALL);
        } else if (v && *v && strcmp(v, "0") != 0) {
            static const std::pair<const char *, unsigned> names[] = {
                {"hc", VF_HC},                   {"shared", VF_SHARED},         {"weighted", VF_WEIGHTED},
                {"router", VF_ROUTER},           {"hcpre", VF_HCPRE},           {"norm", VF_NORM},
                {"chain", VF_CHAIN},             {"router2", VF2_ROUTER},       {"conv_silu", VF2_CONV_SILU},
                {"copy4", VF2_COPY4},            {"getrows3", VF2_GET_ROWS3},   {"concat_cpy", VF2_CONCAT_CPY},
                {"chain2", VF2_CHAIN5},          {"setrows2", VF2_SET_ROWS2},   {"hc_post_gain", VF3_HC_POST_GAIN},
                {"norm_rope", VF3_NORM_ROPE},    {"q8_hc_silu", VF3_Q8_HC_SILU},
            };
            std::string list(v);
            size_t pos = 0;
            while (pos <= list.size()) {
                size_t end = list.find(',', pos);
                if (end == std::string::npos)
                    end = list.size();
                std::string item = list.substr(pos, end - pos);
                bool known = false;
                for (auto &n : names)
                    if (item == n.first) {
                        m |= n.second;
                        known = true;
                    }
                if (!known && !item.empty())
                    fprintf(stderr, "AGX: unknown GGML_AGX_VERIFY_FUSE item '%s'\n", item.c_str());
                pos = end + 1;
            }
        }
        if (w2)
            m |= unsigned(VF2_ALL);
        if (w3)
            m |= unsigned(VF3_ALL);
        return m;
    }();
    return mask;
}

// Intersect the requested groups with the opened chip once. A group can
// never be enabled indirectly by a comma list or a higher-numbered wave.
static unsigned permitted_verify_mask(const ba_device *dev)
{
    unsigned allowed = 0;
    if (ba_feature_policy(dev, BA_VERIFY_FUSE) != BA_OFF)
        allowed |= VF_ALL;
    if (ba_feature_policy(dev, BA_VERIFY_FUSE2) != BA_OFF)
        allowed |= VF2_ALL;
    if (ba_feature_policy(dev, BA_VERIFY_FUSE3) != BA_OFF)
        allowed |= VF3_ALL;
    return vf_mask() & allowed;
}

static bool vf_tokens(int64_t n)
{
    if (q36_turbo_enabled())
        return n >= 1 && n <= 1024;
    return n >= 1 && n <= VF_MAX_TOKENS;
}

// Token count of an activation: [d, tokens], [d, h, tokens] or [d, h, s, tokens].
static int64_t vf_width(Tensor t)
{
    return t->ne[3] > 1 ? t->ne[3] : t->ne[2] > 1 ? t->ne[2] : t->ne[1];
}

// An intermediate the fused kernel never writes: computed here, not a
// graph output, and read only by the given number of nodes.
static bool vf_hidden(const ggml_cgraph *graph, int j, int uses)
{
    Tensor t = graph->nodes[j];
    if (!(t->flags & GGML_TENSOR_FLAG_COMPUTE))
        return false;
    // The router and RoPE matchers also cover the producer of a reshape.
    // A computed in-place view, however, can be read through its original
    // tensor without adding a use of the view. Keep ggml's guard for it.
    if (t->op == GGML_OP_RESHAPE)
        return !(t->flags & GGML_TENSOR_FLAG_OUTPUT) && ggml_node_get_use_count(graph, j) == uses;
    return ggml_node_has_n_uses(graph, j, uses);
}

static bool vf_computed(Tensor t)
{
    return (t->flags & GGML_TENSOR_FLAG_COMPUTE) && !ggml_is_empty(t);
}

static bool vf_noop(Tensor t)
{
    return t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE ||
           t->op == GGML_OP_TRANSPOSE || t->op == GGML_OP_NONE;
}

// Byte range of a view, from its first to one past its last element.
static u64 vf_span(Tensor t)
{
    size_t bytes = ggml_type_size(t->type);
    for (int i = 0; i < GGML_MAX_DIMS; ++i)
        if (t->ne[i] > 1)
            bytes += size_t(t->ne[i] - 1) * t->nb[i];
    return bytes;
}

// dst must not overlap src unless both are the same contiguous layout and
// each element is read and written by the same thread (pointwise).
static bool vf_safe(Plan &p, Tensor dst, Tensor src, bool pointwise)
{
    const u64 d = p.addr(dst), s = p.addr(src);
    if (!p.valid)
        return false;
    if (pointwise && d == s && ggml_is_contiguous(src) && ggml_is_contiguous(dst) && ggml_are_same_shape(src, dst))
        return true;
    return d + vf_span(dst) <= s || s + vf_span(src) <= d;
}

// Element operation codes of tensor.comp, or -1.
static int vf_elem_op(Tensor t)
{
    switch (t->op) {
    case GGML_OP_ADD:
        return 0;
    case GGML_OP_MUL:
        return 1;
    case GGML_OP_DIV:
        return 2;
    case GGML_OP_SCALE:
        return 3;
    case GGML_OP_CLAMP:
        return 4;
    case GGML_OP_SQRT:
        return 14;
    case GGML_OP_UNARY:
        switch (ggml_get_unary_op(t)) {
        case GGML_UNARY_OP_ABS:
            return 12;
        case GGML_UNARY_OP_SGN:
            return 13;
        case GGML_UNARY_OP_SILU:
            return 5;
        case GGML_UNARY_OP_SIGMOID:
            return 6;
        case GGML_UNARY_OP_SOFTPLUS:
            return 7;
        case GGML_UNARY_OP_EXP:
            return 9;
        default:
            return -1;
        }
    default:
        return -1;
    }
}

static bool vf_binary(int op)
{
    return op == 0 || op == 1 || op == 2;
}

// A right-hand side the fused kernels index as rhs[i % mod]: contiguous
// FP32, either the output's shape or one repeated row.
static bool vf_rhs(Tensor rhs, Tensor out, u32 &mod)
{
    if (!rhs || rhs->type != GGML_TYPE_F32 || !ggml_is_contiguous(rhs))
        return false;
    if (ggml_are_same_shape(rhs, out)) {
        mod = u32(ggml_nelements(out));
        return true;
    }
    if (ggml_is_vector(rhs) && (rhs->ne[0] == out->ne[0] || rhs->ne[0] == 1)) {
        mod = u32(rhs->ne[0]);
        return true;
    }
    return false;
}

static void vf_step(u32 *s, int op, u32 mod, Tensor t)
{
    s[0] = op;
    s[1] = mod;
    s[2] = op == 3 || op == 4 ? t->op_params[0] : 0;
    s[3] = op == 3 || op == 4 ? t->op_params[1] : 0;
}

// GET_ROWS of selected expert probabilities, then SUM_ROWS, CLAMP and DIV.
static bool vf_router(Plan &p, const ggml_cgraph *graph, int &j)
{
    if (j + 4 >= graph->n_nodes || !p.dev->shaders.count("vf_router"))
        return false;
    Tensor rows = graph->nodes[j], shaped = graph->nodes[j + 1], sum = graph->nodes[j + 2],
           clamp = graph->nodes[j + 3], div = graph->nodes[j + 4];
    Tensor probs = rows->src[0], ids = rows->src[1];
    if (shaped->op != GGML_OP_RESHAPE || shaped->src[0] != rows || sum->op != GGML_OP_SUM_ROWS ||
        sum->src[0] != shaped || clamp->op != GGML_OP_CLAMP || clamp->src[0] != sum || div->op != GGML_OP_DIV ||
        div->src[0] != shaped || div->src[1] != clamp)
        return false;
    const int64_t slots = rows->ne[1], tokens = rows->ne[2];
    if (!probs || !ids || probs->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 ||
        rows->type != GGML_TYPE_F32 || rows->ne[0] != 1 || rows->ne[3] != 1 || slots < 1 || slots > 32 ||
        !vf_tokens(tokens) || probs->ne[0] != 1 || probs->ne[2] != tokens || probs->ne[3] != 1 ||
        ids->ne[0] != slots || ids->ne[1] != tokens || ids->ne[2] != 1 || ids->ne[3] != 1 || ids->nb[0] != 4 ||
        probs->nb[1] % 4 || probs->nb[2] % 4 || ids->nb[1] % 4)
        return false;
    for (Tensor t : {sum, clamp, div})
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t))
            return false;
    if (shaped->ne[0] != slots || shaped->ne[1] != tokens || sum->ne[0] != 1 || sum->ne[1] != tokens ||
        !ggml_are_same_shape(sum, clamp) || !ggml_are_same_shape(div, shaped) || !vf_computed(div))
        return false;
    if (!vf_hidden(graph, j, 1) || !vf_hidden(graph, j + 1, 2) || !vf_hidden(graph, j + 2, 1) ||
        !vf_hidden(graph, j + 3, 1) || (shaped->flags & GGML_TENSOR_FLAG_OUTPUT))
        return false;
    if (!vf_safe(p, div, probs, false) || !vf_safe(p, div, ids, false))
        return false;
    ba_args args = {{p.addr(probs), p.addr(ids), p.addr(div)}, {}, {u32(tokens), 1, 1}, 0};
    u32 *a = args.push;
    a[0] = slots;
    a[1] = ids->nb[0] / 4;
    a[2] = ids->nb[1] / 4;
    a[3] = probs->ne[1];
    a[4] = probs->nb[1] / 4;
    a[5] = probs->nb[2] / 4;
    a[6] = 2; // reduce: SUM_ROWS
    a[7] = sum->op_params[0];
    a[8] = clamp->op_params[0];
    a[9] = clamp->op_params[1];
    a[10] = 4; // element: CLAMP
    a[11] = 2; // element: DIV
    a[12] = 0;
    if (!p.emit("vf_router", args))
        return false;
    j += 4;
    return true;
}

// SCALE of a projection, then SiLU of a column range of the scaled result.
// Both results stay observable.
static bool vf_scale_silu(Plan &p, const ggml_cgraph *graph, int &j)
{
    if (j + 2 >= graph->n_nodes || !p.dev->shaders.count("vf_scale_silu"))
        return false;
    Tensor scale = graph->nodes[j], view = graph->nodes[j + 1], silu = graph->nodes[j + 2];
    Tensor a = scale->src[0];
    if (view->op != GGML_OP_VIEW || view->view_src != scale || silu->op != GGML_OP_UNARY ||
        ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU || silu->src[0] != view || !vf_computed(silu))
        return false;
    for (Tensor t : {a, scale, view, silu})
        if (t->type != GGML_TYPE_F32 || !ggml_is_matrix(t))
            return false;
    const int64_t width = scale->ne[0], tokens = scale->ne[1];
    if (!vf_tokens(tokens) || !ggml_is_contiguous(a) || !ggml_is_contiguous(scale) ||
        !ggml_are_same_shape(a, scale) || !ggml_is_contiguous(silu) || view->ne[1] != tokens ||
        view->nb[0] != 4 || view->nb[1] != scale->nb[1] || view->view_offs % 4 ||
        view->view_offs / 4 + view->ne[0] > size_t(width) || !ggml_are_same_shape(view, silu))
        return false;
    if (!vf_safe(p, scale, a, true) || !vf_safe(p, silu, a, false) || !vf_safe(p, silu, scale, false))
        return false;
    const u32 count = width * tokens;
    ba_args args = {{p.addr(a), p.addr(scale), p.addr(silu)}, {}, {ceildiv(count, 32), 1, 1}, 0};
    u32 *s = args.push;
    s[0] = count;
    s[1] = width;
    s[2] = view->view_offs / 4;
    s[3] = view->ne[0];
    s[4] = 3;
    s[5] = scale->op_params[0];
    s[6] = scale->op_params[1];
    s[7] = 5;
    s[8] = 0;
    if (!p.emit("vf_scale_silu", args))
        return false;
    j += 2;
    return true;
}

// Rows the unfused graph normalizes with the reduce kernel (not rms2048):
// FP32 [n, h, tokens] with unit element stride.
static bool vf_rows(Tensor norm)
{
    Tensor x = norm->src[0];
    if (!x || norm->op != GGML_OP_RMS_NORM || norm->src[1] || x->type != GGML_TYPE_F32 ||
        norm->type != GGML_TYPE_F32 || !ggml_are_same_shape(x, norm) || !ggml_is_contiguous(norm) ||
        x->nb[0] != 4 || x->ne[3] != 1 || x->nb[1] % 4 || x->nb[2] % 4 || !vf_tokens(vf_width(x)))
        return false;
    return !(x->ne[0] == 2048 && ggml_is_contiguous(x));
}

struct VfJob {
    Tensor norm, op, out;
    int first, last;
    u32 code, mod;
};

static constexpr int64_t VF_NORM_MAX = 2048;

// RMS_NORM at j followed by one element operation that reads it.
static bool vf_norm_job(const ggml_cgraph *graph, int j, VfJob &job)
{
    if (j + 1 >= graph->n_nodes)
        return false;
    Tensor norm = graph->nodes[j], op = graph->nodes[j + 1];
    // One 32-lane workgroup per row does the element work serially: a long
    // row ([8192, 1] in the MTP draft head) is slower than the separate
    // element launch spread over n/32 workgroups.
    if (!vf_rows(norm) || norm->ne[0] > VF_NORM_MAX || !vf_hidden(graph, j, 1) || op->src[0] != norm ||
        op->type != GGML_TYPE_F32 ||
        !ggml_are_same_shape(op, norm) || !ggml_is_contiguous(op) || !vf_computed(op))
        return false;
    const int code = vf_elem_op(op);
    if (code < 0)
        return false;
    u32 mod = 0;
    if (vf_binary(code) ? !vf_rhs(op->src[1], op, mod) : op->src[1] != nullptr)
        return false;
    job = {norm, op, op, j, j + 1, u32(code), mod};
    return true;
}

static bool vf_norm(Plan &p, const ggml_cgraph *graph, int &j)
{
    if (!p.dev->shaders.count("vf_norm"))
        return false;
    VfJob a, b{};
    if (!vf_norm_job(graph, j, a))
        return false;
    bool pair = false, gate = false;
    Tensor zview = nullptr, gated = nullptr;
    int last = a.last;
    // Job 0 may continue with MUL(result, SIGMOID(view)).
    {
        int k = last + 1;
        while (k < graph->n_nodes && vf_noop(graph->nodes[k]) && k - last <= 3)
            ++k;
        if (k + 1 < graph->n_nodes) {
            Tensor sig = graph->nodes[k], mul = graph->nodes[k + 1];
            if (sig->op == GGML_OP_UNARY && ggml_get_unary_op(sig) == GGML_UNARY_OP_SIGMOID &&
                mul->op == GGML_OP_MUL && mul->src[0] == a.out && mul->src[1] == sig && vf_computed(mul) &&
                mul->type == GGML_TYPE_F32 && ggml_is_contiguous(mul) && ggml_are_same_shape(mul, a.out) &&
                vf_hidden(graph, a.last, 1) && vf_hidden(graph, k, 1) && sig->src[0] &&
                sig->src[0]->type == GGML_TYPE_F32 && ggml_are_same_shape(sig->src[0], a.out) &&
                sig->src[0]->nb[0] == 4 && sig->src[0]->nb[1] % 4 == 0 && sig->src[0]->nb[2] % 4 == 0 &&
                sig->src[0]->ne[3] == 1) {
                bool between = true;
                for (int i = last + 1; i < k; ++i)
                    if (graph->nodes[i]->op != GGML_OP_VIEW && graph->nodes[i]->op != GGML_OP_RESHAPE)
                        between = false;
                if (between) {
                    gate = true;
                    zview = sig->src[0];
                    gated = mul;
                    last = k + 1;
                }
            }
        }
    }
    // Otherwise pair with an independent second job of the same row length.
    if (!gate) {
        int k = last + 1;
        while (k < graph->n_nodes && vf_noop(graph->nodes[k]) && k - last <= 3)
            ++k;
        bool between = true;
        for (int i = last + 1; i < k; ++i)
            if (graph->nodes[i]->op != GGML_OP_VIEW && graph->nodes[i]->op != GGML_OP_RESHAPE)
                between = false;
        if (between && k < graph->n_nodes && vf_norm_job(graph, k, b) &&
            b.norm->src[0]->ne[0] == a.norm->src[0]->ne[0]) {
            pair = true;
            for (Tensor x : {b.norm->src[0], b.op->src[1]})
                for (Tensor y : {a.norm, a.op})
                    if (x == y || (x && x->view_src == y))
                        pair = false;
            if (pair)
                last = b.last;
        }
    }
    // A job's output may replace its own rows in place: each workgroup reads
    // its row completely before the reduction, then each lane reads and
    // writes the same elements. Nothing else may overlap.
    Tensor out0 = gate ? gated : a.out;
    struct In {
        Tensor t;
        int job;
    };
    std::vector<In> ins = {{a.norm->src[0], 0}};
    if (a.op->src[1])
        ins.push_back({a.op->src[1], a.mod == ggml_nelements(a.out) ? 0 : -1});
    if (gate)
        ins.push_back({zview, -1});
    if (pair) {
        ins.push_back({b.norm->src[0], 1});
        if (b.op->src[1])
            ins.push_back({b.op->src[1], b.mod == ggml_nelements(b.out) ? 1 : -1});
    }
    Tensor outs[2] = {out0, pair ? b.out : nullptr};
    for (int o = 0; o < (pair ? 2 : 1); ++o)
        for (auto &in : ins)
            if (!vf_safe(p, outs[o], in.t, in.job == o))
                return false;
    if (pair && !vf_safe(p, outs[0], outs[1], false))
        return false;
    Tensor x0 = a.norm->src[0], x1 = pair ? b.norm->src[0] : x0;
    const u32 n = x0->ne[0], rows0 = x0->ne[1] * x0->ne[2], rows1 = pair ? x1->ne[1] * x1->ne[2] : 0;
    ba_args args = {{p.addr(x0), p.addr(x1), a.op->src[1] ? p.addr(a.op->src[1]) : p.addr(x0),
                     pair && b.op->src[1] ? p.addr(b.op->src[1]) : p.addr(x0), gate ? p.addr(zview) : p.addr(x0),
                     p.addr(out0), pair ? p.addr(b.out) : p.addr(out0)},
                    {},
                    {rows0 + rows1, 1, 1},
                    0};
    u32 *s = args.push;
    s[0] = n;
    s[1] = rows0;
    s[2] = 0; // reduce: RMS_NORM
    s[3] = x0->ne[1];
    s[4] = 0;
    s[5] = x0->nb[1] / 4;
    s[6] = x0->nb[2] / 4;
    s[7] = a.norm->op_params[0];
    s[8] = x1->ne[1];
    s[9] = 0;
    s[10] = x1->nb[1] / 4;
    s[11] = x1->nb[2] / 4;
    s[12] = pair ? b.norm->op_params[0] : 0;
    s[13] = gate;
    s[14] = 0;
    s[15] = gate ? zview->nb[1] / 4 : 0;
    s[16] = gate ? zview->nb[2] / 4 : 0;
    s[17] = 6; // element: SIGMOID
    s[18] = 1; // element: MUL
    s[19] = 0;
    vf_step(s + 20, a.code, a.mod, a.op);
    if (pair)
        vf_step(s + 24, b.code, b.mod, b.op);
    if (!p.emit("vf_norm", args))
        return false;
    j = last;
    return true;
}

// Two or three element operations, each reading the previous result.
static bool vf_chain(Plan &p, const ggml_cgraph *graph, int &j)
{
    if (!p.dev->shaders.count("vf_chain"))
        return false;
    Tensor first = graph->nodes[j], a = first->src[0];
    int code = vf_elem_op(first);
    if (code < 0 || !a || a->type != GGML_TYPE_F32 || first->type != GGML_TYPE_F32 ||
        !ggml_are_same_shape(a, first) || ggml_nelements(first) > UINT32_MAX || !vf_tokens(vf_width(first)))
        return false;
    for (size_t nb : a->nb)
        if (nb % 4)
            return false;
    Tensor steps[3] = {first};
    u32 codes[3] = {u32(code)}, mods[3] = {};
    if (vf_binary(code) ? !vf_rhs(first->src[1], first, mods[0]) : first->src[1] != nullptr)
        return false;
    int count = 1;
    while (count < 3 && j + count < graph->n_nodes) {
        Tensor prev = steps[count - 1], next = graph->nodes[j + count];
        int c = vf_elem_op(next);
        u32 mod = 0;
        if (c < 0 || next->src[0] != prev || next->type != GGML_TYPE_F32 || !ggml_are_same_shape(next, first) ||
            !vf_computed(next) || !vf_hidden(graph, j + count - 1, 1) ||
            (vf_binary(c) ? !vf_rhs(next->src[1], next, mod) : next->src[1] != nullptr))
            break;
        steps[count] = next;
        codes[count] = c;
        mods[count] = mod;
        ++count;
    }
    Tensor out = steps[count - 1];
    if (count < 2 || !ggml_is_contiguous(out))
        return false;
    if (!vf_safe(p, out, a, true))
        return false;
    for (int i = 0; i < count; ++i)
        if (mods[i] && !vf_safe(p, out, steps[i]->src[1], mods[i] == ggml_nelements(out)))
            return false;
    const u32 total = ggml_nelements(out);
    ba_args args = {{p.addr(a), p.addr(a), p.addr(a), p.addr(a), p.addr(out)}, {}, {ceildiv(total, 32), 1, 1}, 0};
    for (int i = 0; i < count; ++i)
        if (mods[i])
            args.buffers[1 + i] = p.addr(steps[i]->src[1]);
    u32 *s = args.push;
    for (int i = 0; i < 4; ++i) {
        s[i] = a->ne[i];
        s[4 + i] = a->nb[i] / 4;
        s[8 + i] = out->ne[i];
    }
    s[12] = total;
    s[13] = count;
    s[14] = 0;
    for (int i = 0; i < count; ++i)
        vf_step(s + 16 + 4 * i, codes[i], mods[i], steps[i]);
    if (!p.emit("vf_chain", args))
        return false;
    j += count - 1;
    return true;
}

static bool vf_depends(Tensor t, Tensor target)
{
    return t == target || (t && t->view_src == target);
}

// Next real compute node after idx, skipping non-emitting views and empty ops.
static int vf_next_compute(const ggml_cgraph *graph, int idx, int max_skip = 12)
{
    for (int k = idx + 1; k < graph->n_nodes && k - idx <= max_skip; ++k) {
        Tensor t = graph->nodes[k];
        if (!(t->flags & GGML_TENSOR_FLAG_COMPUTE) || ggml_is_empty(t) || vf_noop(t))
            continue;
        return k;
    }
    return -1;
}

static int vf_find_node(const ggml_cgraph *graph, Tensor target, int from, int to)
{
    for (int k = from; k <= to && k < graph->n_nodes; ++k)
        if (graph->nodes[k] == target)
            return k;
    return -1;
}

// Wave-2: full MoE router (SOFT_MAX + ARGSORT/TOP_K + GET_ROWS + RESHAPE + SUM_ROWS + CLAMP + DIV).
static bool vf2_router(Plan &p, const ggml_cgraph *graph, int &j)
{
    if (!p.dev->shaders.count("vf2_router"))
        return false;
    Tensor sm = graph->nodes[j];
    Tensor logits = sm->src[0];
    float max_bias = 0.0f;
    memcpy(&max_bias, &sm->op_params[1], sizeof(max_bias));
    if (sm->op != GGML_OP_SOFT_MAX || !logits || sm->src[1] || sm->src[2] || max_bias != 0.0f ||
        sm->type != GGML_TYPE_F32 || logits->type != GGML_TYPE_F32 || !ggml_is_contiguous(sm) ||
        !ggml_is_contiguous(logits) || !ggml_are_same_shape(sm, logits) || sm->ne[2] != 1 || sm->ne[3] != 1 ||
        sm->ne[0] < 1 || sm->ne[0] > 256 || !vf_tokens(sm->ne[1]) || !vf_hidden(graph, j, 2))
        return false;
    const int64_t n = sm->ne[0], tokens = sm->ne[1];
    const int j_sort = vf_next_compute(graph, j, 6);
    if (j_sort < 0)
        return false;
    Tensor sort = graph->nodes[j_sort];
    const bool is_argsort = sort->op == GGML_OP_ARGSORT && sort->op_params[0] == GGML_SORT_ORDER_DESC;
    const bool is_topk = sort->op == GGML_OP_TOP_K;
    if ((!is_argsort && !is_topk) || sort->src[0] != sm || sort->type != GGML_TYPE_I32 ||
        !ggml_is_contiguous(sort) || sort->ne[1] != tokens || sort->ne[2] != 1 || sort->ne[3] != 1)
        return false;
    const int j_rows = vf_next_compute(graph, j_sort, 6);
    if (j_rows < 0 || j_rows + 4 >= graph->n_nodes)
        return false;
    Tensor rows = graph->nodes[j_rows], shaped = graph->nodes[j_rows + 1], sum = graph->nodes[j_rows + 2],
           clamp = graph->nodes[j_rows + 3], div = graph->nodes[j_rows + 4];
    if (rows->op != GGML_OP_GET_ROWS || shaped->op != GGML_OP_RESHAPE || shaped->src[0] != rows ||
        sum->op != GGML_OP_SUM_ROWS || sum->src[0] != shaped || clamp->op != GGML_OP_CLAMP ||
        clamp->src[0] != sum || div->op != GGML_OP_DIV || div->src[0] != shaped || div->src[1] != clamp)
        return false;
    Tensor probs_in = rows->src[0], ids_in = rows->src[1];
    if (!probs_in || !ids_in || probs_in->type != GGML_TYPE_F32 || ids_in->type != GGML_TYPE_I32)
        return false;
    // probs_in must be a reshape of sm used solely by GET_ROWS.
    if (probs_in != sm) {
        int j_pin = vf_find_node(graph, probs_in, j + 1, j_rows - 1);
        if (j_pin < 0 || probs_in->op != GGML_OP_RESHAPE || probs_in->src[0] != sm ||
            probs_in->view_offs != 0 || !ggml_is_contiguous(probs_in) || !vf_hidden(graph, j_pin, 1))
            return false;
    }
    const int64_t slots = rows->ne[1];
    if (rows->type != GGML_TYPE_F32 || rows->ne[0] != 1 || rows->ne[2] != tokens || rows->ne[3] != 1 ||
        slots < 1 || slots > 32 || slots > n || probs_in->ne[0] != 1 || probs_in->ne[1] != n ||
        probs_in->ne[2] != tokens || probs_in->ne[3] != 1 || probs_in->nb[1] != 4 ||
        probs_in->nb[2] != size_t(n) * 4)
        return false;
    if (is_argsort) {
        if (!vf_hidden(graph, j_sort, 1) || ids_in->op != GGML_OP_VIEW || ids_in->src[0] != sort ||
            ids_in->view_src != sort || ids_in->view_offs != 0 || ids_in->ne[0] != slots ||
            ids_in->ne[1] != tokens || ids_in->ne[2] != 1 || ids_in->ne[3] != 1 || ids_in->nb[0] != 4 ||
            ids_in->nb[1] != sort->nb[1])
            return false;
    } else {
        if (ids_in != sort || ids_in->ne[0] != slots || ids_in->ne[1] != tokens || ids_in->nb[0] != 4 ||
            ids_in->nb[1] % 4 != 0)
            return false;
    }
    for (Tensor t : {sum, clamp, div})
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t))
            return false;
    if (shaped->type != GGML_TYPE_F32 || !ggml_is_contiguous(shaped) || shaped->view_offs != 0 ||
        shaped->ne[0] != slots || shaped->ne[1] != tokens || shaped->ne[2] != 1 || shaped->ne[3] != 1 ||
        sum->ne[0] != 1 || sum->ne[1] != tokens ||
        !ggml_are_same_shape(sum, clamp) || !ggml_are_same_shape(div, shaped) || !vf_computed(div) ||
        !vf_hidden(graph, j_rows, 1) || !vf_hidden(graph, j_rows + 1, 2) || !vf_hidden(graph, j_rows + 2, 1) ||
        !vf_hidden(graph, j_rows + 3, 1) || (shaped->flags & GGML_TENSOR_FLAG_OUTPUT))
        return false;
    if (!vf_safe(p, ids_in, logits, false) || !vf_safe(p, div, logits, false) || !vf_safe(p, div, ids_in, false))
        return false;
    ba_args args = {{p.addr(logits), p.addr(ids_in), p.addr(div)}, {}, {u32(tokens), 1, 1}, 0};
    u32 *a = args.push;
    a[0] = u32(n);
    a[1] = u32(slots);
    a[2] = u32(ids_in->nb[1] / 4);
    a[3] = 3; // reduce: SOFT_MAX
    a[4] = sm->op_params[0];
    a[5] = 2; // reduce: SUM_ROWS
    a[6] = clamp->op_params[0];
    a[7] = clamp->op_params[1];
    a[8] = 4; // element: CLAMP
    a[9] = 2; // element: DIV
    a[10] = 0;
    a[11] = 0;
    if (!p.emit("vf2_router", args))
        return false;
    j = j_rows + 4;
    return true;
}

// Wave-2: (optional CONT of strided/transposed input) + SSM_CONV + SILU.
static bool vf2_conv_silu(Plan &p, const ggml_cgraph *graph, int &j)
{
    if (!p.dev->shaders.count("vf2_conv_silu"))
        return false;
    int j_conv = j;
    Tensor orig = nullptr;
    if (graph->nodes[j]->op == GGML_OP_CONT) {
        Tensor cont = graph->nodes[j];
        orig = cont->src[0];
        if (!orig || cont->type != GGML_TYPE_F32 || orig->type != GGML_TYPE_F32 || !ggml_is_contiguous(cont) ||
            !ggml_are_same_shape(orig, cont) || orig->ne[3] != 1 || orig->nb[0] % 4 || orig->nb[1] % 4 ||
            orig->nb[2] % 4 || !vf_hidden(graph, j, 1))
            return false;
        j_conv = vf_next_compute(graph, j, 4);
        if (j_conv < 0 || graph->nodes[j_conv]->op != GGML_OP_SSM_CONV || graph->nodes[j_conv]->src[0] != cont)
            return false;
    } else if (graph->nodes[j]->op == GGML_OP_SSM_CONV) {
        orig = graph->nodes[j]->src[0];
        if (!orig || orig->type != GGML_TYPE_F32 || orig->ne[3] != 1 || orig->nb[0] % 4 || orig->nb[1] % 4 ||
            orig->nb[2] % 4)
            return false;
    } else {
        return false;
    }
    Tensor conv = graph->nodes[j_conv], kernel = conv->src[1];
    if (!kernel || conv->type != GGML_TYPE_F32 || kernel->type != GGML_TYPE_F32 || !ggml_is_contiguous(conv) ||
        conv->ne[3] != 1 || kernel->ne[2] != 1 || kernel->ne[3] != 1 || kernel->nb[0] % 4 || kernel->nb[1] % 4 ||
        !vf_tokens(conv->ne[1]) || !vf_hidden(graph, j_conv, 1))
        return false;
    const int j_silu = vf_next_compute(graph, j_conv, 4);
    if (j_silu < 0)
        return false;
    Tensor silu = graph->nodes[j_silu];
    if (silu->op != GGML_OP_UNARY || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU || silu->src[0] != conv ||
        silu->type != GGML_TYPE_F32 || !ggml_is_contiguous(silu) || !ggml_are_same_shape(silu, conv) ||
        !vf_computed(silu) || ggml_nelements(silu) > UINT32_MAX)
        return false;
    if (!vf_safe(p, silu, orig, false) || !vf_safe(p, silu, kernel, false))
        return false;
    const u32 count = u32(ggml_nelements(silu));
    ba_args args = {{p.addr(orig), p.addr(kernel), p.addr(silu)}, {}, {ceildiv(count, 32), 1, 1}, 0};
    u32 *s = args.push;
    for (int i = 0; i < 4; ++i) {
        s[i] = u32(silu->ne[i]);
        s[4 + i] = u32(orig->nb[i] / 4);
    }
    s[8] = u32(kernel->nb[0] / 4);
    s[9] = u32(kernel->nb[1] / 4);
    s[10] = u32(kernel->ne[0]);
    s[11] = count;
    s[12] = 5; // element: SILU
    s[13] = 0;
    if (!p.emit("vf2_conv_silu", args))
        return false;
    j = j_silu;
    return true;
}

static bool vf2_is_f32_copy(Tensor t, bool &linear)
{
    if (!t || (t->op != GGML_OP_CPY && t->op != GGML_OP_CONT && t->op != GGML_OP_DUP))
        return false;
    Tensor a = t->src[0];
    if (!a || a->type != GGML_TYPE_F32 || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) ||
        ggml_nelements(t) == 0 || ggml_nelements(t) > UINT32_MAX || !vf_computed(t))
        return false;
    linear = ggml_is_contiguous(a);
    if (!linear) {
        for (size_t nb : a->nb)
            if (nb % 4)
                return false;
    }
    return vf_tokens(vf_width(t)) || (t->ne[1] == 1 && t->ne[2] == 1 && t->ne[3] == 1);
}

// Wave-2: batch 2-4 consecutive independent F32 copies (at most one strided source).
static bool vf2_copy4(Plan &p, const ggml_cgraph *graph, int &j)
{
    if (!p.dev->shaders.count("vf2_copy4"))
        return false;
    bool lin0 = false;
    if (!vf2_is_f32_copy(graph->nodes[j], lin0))
        return false;
    // If copy 0 is a huge state copy (>= 512 KiB) followed by 4 smaller copies,
    // leave copy 0 as linear_copy so the 4 small copies batch cleanly into one launch.
    if (lin0 && ggml_nelements(graph->nodes[j]) >= 131072) {
        int k = j;
        int after = 0;
        for (int n = 0; n < 4; ++n) {
            k = vf_next_compute(graph, k, 6);
            bool lk = false;
            if (k < 0 || !vf2_is_f32_copy(graph->nodes[k], lk))
                break;
            ++after;
        }
        if (after == 4)
            return false;
    }
    Tensor dsts[4] = {graph->nodes[j]};
    Tensor srcs[4] = {dsts[0]->src[0]};
    int idxs[4] = {j};
    int count = 1;
    int strided = lin0 ? 4 : 0;
    uint64_t total = ggml_nelements(dsts[0]);
    if (!vf_safe(p, dsts[0], srcs[0], lin0))
        return false;
    int cur = j;
    while (count < 4) {
        int nxt = vf_next_compute(graph, cur, 6);
        bool ln = false;
        if (nxt < 0 || !vf2_is_f32_copy(graph->nodes[nxt], ln))
            break;
        if (!ln && strided < 4)
            break;
        Tensor dt = graph->nodes[nxt], st = dt->src[0];
        if (total + ggml_nelements(dt) > UINT32_MAX || !vf_safe(p, dt, st, ln))
            break;
        bool ok = true;
        for (int i = 0; i < count; ++i) {
            if (vf_depends(st, dsts[i]) || vf_depends(srcs[i], dt) ||
                !vf_safe(p, dt, dsts[i], false) || !vf_safe(p, dt, srcs[i], false) ||
                !vf_safe(p, dsts[i], st, false)) {
                ok = false;
                break;
            }
        }
        if (!ok)
            break;
        dsts[count] = dt;
        srcs[count] = st;
        idxs[count] = nxt;
        if (!ln)
            strided = count;
        total += ggml_nelements(dt);
        ++count;
        cur = nxt;
    }
    if (count < 2)
        return false;
    ba_args args = {{p.addr(srcs[0]), p.addr(srcs[count > 1 ? 1 : 0]), p.addr(srcs[count > 2 ? 2 : 0]),
                     p.addr(srcs[count > 3 ? 3 : 0]), p.addr(dsts[0]), p.addr(dsts[count > 1 ? 1 : 0]),
                     p.addr(dsts[count > 2 ? 2 : 0]), p.addr(dsts[count > 3 ? 3 : 0])},
                    {},
                    {ceildiv(u32(total), 32), 1, 1},
                    0};
    u32 *s = args.push;
    for (int i = 0; i < 4; ++i)
        s[i] = i < count ? u32(ggml_nelements(dsts[i])) : 0u;
    s[4] = u32(strided);
    if (strided < 4) {
        Tensor st = srcs[strided];
        for (int i = 0; i < 4; ++i) {
            s[8 + i] = u32(st->ne[i]);
            s[12 + i] = u32(st->nb[i] / 4);
        }
    }
    if (!p.emit("vf2_copy4", args))
        return false;
    j = idxs[count - 1];
    return true;
}

static bool vf2_is_f32_get_rows(Tensor t, Tensor &idx_ref)
{
    if (!t || t->op != GGML_OP_GET_ROWS || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || !vf_computed(t))
        return false;
    Tensor a = t->src[0], b = t->src[1];
    if (!a || !b || a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_I32 || !ggml_is_contiguous(a) ||
        a->ne[2] != 1 || a->ne[3] != 1 || b->ne[1] != 1 || b->ne[2] != 1 || b->ne[3] != 1 ||
        b->nb[0] % 4 != 0 || t->ne[0] != a->ne[0] || t->ne[1] != b->ne[0] || t->ne[2] != 1 || t->ne[3] != 1 ||
        !vf_tokens(b->ne[0]) || ggml_nelements(t) > UINT32_MAX)
        return false;
    if (idx_ref && b != idx_ref)
        return false;
    idx_ref = b;
    return true;
}

// Wave-2: batch 2-3 consecutive independent contiguous F32 GET_ROWS sharing one index tensor.
static bool vf2_get_rows3(Plan &p, const ggml_cgraph *graph, int &j)
{
    if (!p.dev->shaders.count("vf2_get_rows3"))
        return false;
    Tensor idx = nullptr;
    if (!vf2_is_f32_get_rows(graph->nodes[j], idx))
        return false;
    Tensor dsts[3] = {graph->nodes[j]};
    Tensor srcs[3] = {dsts[0]->src[0]};
    int idxs[3] = {j};
    int count = 1;
    uint64_t total = ggml_nelements(dsts[0]);
    if (!vf_safe(p, dsts[0], srcs[0], false) || !vf_safe(p, dsts[0], idx, false))
        return false;
    int cur = j;
    while (count < 3) {
        int nxt = vf_next_compute(graph, cur, 10);
        if (nxt < 0 || !vf2_is_f32_get_rows(graph->nodes[nxt], idx))
            break;
        Tensor dt = graph->nodes[nxt], st = dt->src[0];
        if (total + ggml_nelements(dt) > UINT32_MAX || !vf_safe(p, dt, st, false) || !vf_safe(p, dt, idx, false))
            break;
        bool ok = true;
        for (int i = 0; i < count; ++i) {
            if (vf_depends(st, dsts[i]) || vf_depends(srcs[i], dt) ||
                !vf_safe(p, dt, dsts[i], false) || !vf_safe(p, dt, srcs[i], false) ||
                !vf_safe(p, dsts[i], st, false)) {
                ok = false;
                break;
            }
        }
        if (!ok)
            break;
        dsts[count] = dt;
        srcs[count] = st;
        idxs[count] = nxt;
        total += ggml_nelements(dt);
        ++count;
        cur = nxt;
    }
    if (count < 2)
        return false;
    ba_args args = {{p.addr(srcs[0]), p.addr(srcs[1]), p.addr(srcs[count > 2 ? 2 : 0]), p.addr(idx),
                     p.addr(dsts[0]), p.addr(dsts[1]), p.addr(dsts[count > 2 ? 2 : 0])},
                    {},
                    {ceildiv(u32(total), 32), 1, 1},
                    0};
    u32 *s = args.push;
    for (int i = 0; i < 3; ++i) {
        s[i] = i < count ? u32(ggml_nelements(dsts[i])) : 0u;
        s[4 + i] = i < count ? u32(srcs[i]->ne[0]) : 1u;
        s[8 + i] = i < count ? u32(srcs[i]->ne[1]) : 0u;
    }
    s[3] = u32(idx->ne[0]);
    s[7] = u32(idx->nb[0] / 4);
    if (!p.emit("vf2_get_rows3", args))
        return false;
    j = idxs[count - 1];
    return true;
}

// Wave-2: CONCAT followed by a contiguous CPY of a slice of the concatenated result.
static bool vf2_concat_cpy(Plan &p, const ggml_cgraph *graph, int &j)
{
    if (!p.dev->shaders.count("vf2_concat_cpy"))
        return false;
    Tensor cat = graph->nodes[j], a = cat->src[0], b = cat->src[1];
    if (cat->op != GGML_OP_CONCAT || !a || !b || a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 ||
        cat->type != GGML_TYPE_F32 || !ggml_is_contiguous(cat) || !vf_computed(cat) ||
        ggml_nelements(cat) > UINT32_MAX || cat->ne[3] != 1 || !(vf_tokens(cat->ne[1]) || vf_tokens(cat->ne[2])))
        return false;
    for (int i = 0; i < 4; ++i)
        if (a->nb[i] % 4 || b->nb[i] % 4)
            return false;
    const int j_cpy = vf_next_compute(graph, j, 6);
    if (j_cpy < 0)
        return false;
    Tensor cpy = graph->nodes[j_cpy];
    if ((cpy->op != GGML_OP_CPY && cpy->op != GGML_OP_CONT && cpy->op != GGML_OP_DUP) ||
        cpy->type != GGML_TYPE_F32 || !ggml_is_contiguous(cpy) || !vf_computed(cpy))
        return false;
    Tensor src = cpy->src[0];
    if (!src || src->type != GGML_TYPE_F32 || !ggml_is_contiguous(src))
        return false;
    size_t off_bytes = 0;
    if (src == cat) {
        off_bytes = 0;
    } else if (src->op == GGML_OP_VIEW && src->view_src == cat && src->view_offs % 4 == 0) {
        off_bytes = src->view_offs;
    } else {
        return false;
    }
    const u64 cpy_off = off_bytes / 4, cpy_cnt = ggml_nelements(cpy), total = ggml_nelements(cat);
    if (cpy_off + cpy_cnt > total)
        return false;
    if (!vf_safe(p, cat, a, false) || !vf_safe(p, cat, b, false) || !vf_safe(p, cpy, a, false) ||
        !vf_safe(p, cpy, b, false) || !vf_safe(p, cpy, cat, false))
        return false;
    ba_args args = {{p.addr(a), p.addr(b), p.addr(cat), p.addr(cpy)}, {}, {ceildiv(u32(total), 32), 1, 1}, 0};
    u32 *s = args.push;
    for (int i = 0; i < 4; ++i) {
        s[i] = u32(a->ne[i]);
        s[4 + i] = u32(a->nb[i] / 4);
        s[8 + i] = u32(b->nb[i] / 4);
        s[12 + i] = u32(cat->ne[i]);
    }
    s[16] = u32(total);
    s[17] = u32(cat->op_params[0]);
    s[18] = u32(cpy_off);
    s[19] = u32(cpy_cnt);
    if (!p.emit("vf2_concat_cpy", args))
        return false;
    j = j_cpy;
    return true;
}

static bool vf2_rhs(Tensor rhs, Tensor out, u32 &mod)
{
    if (vf_rhs(rhs, out, mod))
        return true;
    // Allow a 2D strided FP32 view of the same shape (e.g. K-pool average slices).
    if (rhs && rhs->type == GGML_TYPE_F32 && ggml_are_same_shape(rhs, out) && rhs->ne[2] == 1 && rhs->ne[3] == 1 &&
        rhs->nb[0] == 4 && rhs->nb[1] % 4 == 0 && rhs->nb[1] / 4 < 0x80000000u) {
        mod = 0x80000000u | u32(rhs->nb[1] / 4);
        return true;
    }
    return false;
}

static bool vf2_rhs_same_shape(u32 mod, Tensor out)
{
    return (mod & 0x80000000u) == 0u && mod == ggml_nelements(out);
}

// Wave-2: extended element chain (optional CONT prefix, 1-4 element ops with
// commutative ADD/MUL and 2D strided RHS, plus optional paired unary op).
static bool vf2_chain5(Plan &p, const ggml_cgraph *graph, int &j)
{
    if (!p.dev->shaders.count("vf2_chain5"))
        return false;
    bool had_cont = false;
    Tensor a = nullptr;
    int cur = j;
    if (graph->nodes[j]->op == GGML_OP_CONT) {
        Tensor cont = graph->nodes[j];
        a = cont->src[0];
        if (!a || cont->type != GGML_TYPE_F32 || a->type != GGML_TYPE_F32 || !ggml_is_contiguous(cont) ||
            ggml_nelements(a) != ggml_nelements(cont) || ggml_nelements(cont) > UINT32_MAX ||
            !vf_tokens(vf_width(cont)) || !vf_hidden(graph, j, 1))
            return false;
        for (size_t nb : a->nb)
            if (nb % 4)
                return false;
        int nxt = vf_next_compute(graph, j, 4);
        if (nxt < 0)
            return false;
        had_cont = true;
        cur = nxt;
    }
    Tensor first = graph->nodes[cur];
    int code0 = vf_elem_op(first);
    if (code0 < 0 || first->type != GGML_TYPE_F32 || !vf_computed(first) || ggml_nelements(first) > UINT32_MAX ||
        !vf_tokens(vf_width(first)))
        return false;
    Tensor steps[4] = {};
    Tensor rhss[4] = {};
    u32 codes[4] = {}, mods[4] = {};
    int idxs[4] = {};
    auto bind_step = [&](int sidx, int node_idx, Tensor prev) -> bool {
        Tensor t = graph->nodes[node_idx];
        int c = vf_elem_op(t);
        if (c < 0 || t->type != GGML_TYPE_F32 || !vf_computed(t))
            return false;
        if (sidx == 0 && !had_cont) {
            a = t->src[0];
            if (!a || a->type != GGML_TYPE_F32 || !ggml_are_same_shape(a, t))
                return false;
            for (size_t nb : a->nb)
                if (nb % 4)
                    return false;
            u32 mod = 0;
            if (vf_binary(c) ? !vf2_rhs(t->src[1], t, mod) : t->src[1] != nullptr)
                return false;
            steps[0] = t;
            rhss[0] = vf_binary(c) ? t->src[1] : nullptr;
            codes[0] = u32(c);
            mods[0] = mod;
            idxs[0] = node_idx;
            return true;
        }
        // Must consume prev (either src[0] or, for commutative ADD/MUL, src[1]).
        Tensor other = nullptr;
        if (t->src[0] == prev) {
            other = t->src[1];
        } else if ((c == 0 || c == 1) && t->src[1] == prev) {
            other = t->src[0];
        } else {
            return false;
        }
        if (!ggml_are_same_shape(t, prev))
            return false;
        u32 mod = 0;
        if (vf_binary(c)) {
            if (sidx >= 3 || !other || !vf2_rhs(other, t, mod))
                return false;
            // If CONT reshaped a->ne != t->ne, only flat %mod RHS is safe (2D strided needs matching dn).
            if ((mod & 0x80000000u) && !ggml_are_same_shape(a, t))
                return false;
        } else if (other != nullptr) {
            return false;
        }
        steps[sidx] = t;
        rhss[sidx] = other;
        codes[sidx] = u32(c);
        mods[sidx] = mod;
        idxs[sidx] = node_idx;
        return true;
    };
    if (!bind_step(0, cur, had_cont ? graph->nodes[j] : nullptr))
        return false;
    int count = 1;
    while (count < 4) {
        if (!vf_hidden(graph, idxs[count - 1], 1))
            break;
        int nxt = vf_next_compute(graph, idxs[count - 1], 4);
        if (nxt < 0 || !bind_step(count, nxt, steps[count - 1]))
            break;
        ++count;
    }
    Tensor out = steps[count - 1];
    if (!ggml_is_contiguous(out))
        return false;
    const u32 total = u32(ggml_nelements(out));
    Tensor dn_ref = had_cont ? a : out;
    // Optional trailing independent unary op (e.g. GDN beta SIGMOID after alpha chain).
    bool has_pair = false;
    Tensor pair_node = nullptr, pair_in = nullptr;
    int pair_code = -1, pair_idx = -1;
    u32 pair_sx = 0, pair_sy = 0;
    if (count <= 3 && dn_ref->ne[2] == 1 && dn_ref->ne[3] == 1) {
        int nxt = vf_next_compute(graph, idxs[count - 1], 4);
        if (nxt >= 0) {
            Tensor pt = graph->nodes[nxt];
            int pc = vf_elem_op(pt);
            Tensor pa = pt->src[0];
            if (pc >= 0 && !vf_binary(pc) && pa && pa->type == GGML_TYPE_F32 && pt->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(pt) && !pt->src[1] && vf_computed(pt) && ggml_nelements(pt) == total &&
                ggml_are_same_shape(pa, pt) && pa->nb[0] % 4 == 0 && pa->nb[1] % 4 == 0 && pa->nb[2] % 4 == 0) {
                // Match [dn.x, dn.y, 1, 1] or [1, dn.x, dn.y, 1].
                bool shape_ok = false;
                if (pa->ne[0] == dn_ref->ne[0] && pa->ne[1] == dn_ref->ne[1] && pa->ne[2] == 1 && pa->ne[3] == 1) {
                    pair_sx = u32(pa->nb[0] / 4);
                    pair_sy = u32(pa->nb[1] / 4);
                    shape_ok = true;
                } else if (pa->ne[0] == 1 && pa->ne[1] == dn_ref->ne[0] && pa->ne[2] == dn_ref->ne[1] &&
                           pa->ne[3] == 1) {
                    pair_sx = u32(pa->nb[1] / 4);
                    pair_sy = u32(pa->nb[2] / 4);
                    shape_ok = true;
                }
                if (shape_ok) {
                    bool indep = !(had_cont && vf_depends(pa, graph->nodes[j]));
                    for (int i = 0; i < count; ++i)
                        if (vf_depends(pa, steps[i]))
                            indep = false;
                    if (indep) {
                        has_pair = true;
                        pair_node = pt;
                        pair_in = pa;
                        pair_code = pc;
                        pair_idx = nxt;
                    }
                }
            }
        }
    }
    // Safety / aliasing checks.
    if (!vf_safe(p, out, a, ggml_is_contiguous(a)))
        return false;
    for (int i = 0; i < count; ++i)
        if (rhss[i] && !vf_safe(p, out, rhss[i], vf2_rhs_same_shape(mods[i], out)))
            return false;
    if (has_pair) {
        bool pair_safe = vf_safe(p, out, pair_in, false) && vf_safe(p, pair_node, out, false) &&
                         vf_safe(p, pair_node, a, false) &&
                         vf_safe(p, pair_node, pair_in, ggml_is_contiguous(pair_in));
        for (int i = 0; i < count && pair_safe; ++i)
            if (rhss[i] && !vf_safe(p, pair_node, rhss[i], false))
                pair_safe = false;
        if (!pair_safe)
            has_pair = false;
    }
    if ((had_cont ? 1 : 0) + count + (has_pair ? 1 : 0) < 2)
        return false;
    ba_args args = {{p.addr(a), p.addr(a), p.addr(a), p.addr(a), p.addr(out),
                     has_pair ? p.addr(pair_in) : p.addr(a), has_pair ? p.addr(pair_node) : p.addr(out)},
                    {},
                    {ceildiv(total, 32), 1, 1},
                    0};
    for (int i = 0; i < count && i < 3; ++i)
        if (rhss[i])
            args.buffers[1 + i] = p.addr(rhss[i]);
    u32 *s = args.push;
    for (int i = 0; i < 4; ++i) {
        s[i] = u32(a->ne[i]);
        s[4 + i] = u32(a->nb[i] / 4);
        s[8 + i] = u32(dn_ref->ne[i]);
    }
    s[12] = total;
    s[13] = u32(count);
    s[14] = 0;
    s[15] = has_pair ? u32(pair_code) : 0xffffffffu;
    for (int i = 0; i < count; ++i)
        vf_step(s + 16 + 4 * i, int(codes[i]), mods[i], steps[i]);
    if (has_pair) {
        s[28] = pair_sx;
        s[29] = pair_sy;
        s[30] = pair_code == 3 || pair_code == 4 ? pair_node->op_params[0] : 0;
        s[31] = pair_code == 3 || pair_code == 4 ? pair_node->op_params[1] : 0;
    }
    if (!p.emit("vf2_chain5", args))
        return false;
    j = has_pair ? pair_idx : idxs[count - 1];
    return true;
}

// Wave-2: pair of consecutive independent F32->F16 SET_ROWS with matching shapes and index layouts.
static bool vf2_set_rows2(Plan &p, const ggml_cgraph *graph, int &j)
{
    if (!p.dev->shaders.count("vf2_set_rows2"))
        return false;
    Tensor t0 = graph->nodes[j];
    const int j1 = vf_next_compute(graph, j, 4);
    if (j1 < 0)
        return false;
    Tensor t1 = graph->nodes[j1];
    if (t0->op != GGML_OP_SET_ROWS || t1->op != GGML_OP_SET_ROWS || !vf_computed(t0) || !vf_computed(t1))
        return false;
    Tensor a0 = t0->src[0], b0 = t0->src[1], a1 = t1->src[0], b1 = t1->src[1];
    if (!a0 || !a1 || !b0 || !b1 || a0->type != GGML_TYPE_F32 || a1->type != GGML_TYPE_F32 ||
        t0->type != GGML_TYPE_F16 || t1->type != GGML_TYPE_F16 ||
        (b0->type != GGML_TYPE_I32 && b0->type != GGML_TYPE_I64) || b1->type != b0->type ||
        !ggml_are_same_shape(a0, a1) || !ggml_are_same_shape(b0, b1) || b0->nb[0] != b1->nb[0] ||
        b0->nb[1] != b1->nb[1] || b0->nb[2] != b1->nb[2] ||
        a0->ne[3] != 1 || t0->ne[1] != t1->ne[1] || t0->nb[0] != 2 || t1->nb[0] != 2 || t0->nb[1] % 2 ||
        t0->nb[2] % 2 || t1->nb[1] % 2 || t1->nb[2] % 2 || ggml_nelements(a0) > UINT32_MAX ||
        !vf_tokens(vf_width(a0)))
        return false;
    for (int i = 0; i < 4; ++i)
        if (a0->nb[i] % 4 || a1->nb[i] % 4)
            return false;
    const size_t ib = b0->type == GGML_TYPE_I64 ? 8 : 4;
    if (b0->nb[0] % ib || b0->nb[1] % ib || b0->nb[2] % ib)
        return false;
    if (vf_depends(a1, t0) || vf_depends(a0, t1) || vf_depends(b1, t0) || vf_depends(b0, t1) ||
        !vf_safe(p, t0, t1, false) || !vf_safe(p, t0, a0, false) || !vf_safe(p, t0, a1, false) ||
        !vf_safe(p, t0, b0, false) || !vf_safe(p, t0, b1, false) || !vf_safe(p, t1, a0, false) ||
        !vf_safe(p, t1, a1, false) || !vf_safe(p, t1, b0, false) || !vf_safe(p, t1, b1, false))
        return false;
    const u32 count = u32(ggml_nelements(a0));
    ba_args args = {{p.addr(a0), p.addr(a1), p.addr(b0), p.addr(b1), p.addr(t0), p.addr(t1)},
                    {},
                    {ceildiv(count, 32), 1, 1},
                    0};
    u32 *s = args.push;
    for (int i = 0; i < 4; ++i) {
        s[i] = u32(a0->ne[i]);
        s[4 + i] = u32(a0->nb[i] / 4);
        s[8 + i] = u32(a1->nb[i] / 4);
    }
    s[12] = u32(b0->ne[1]);
    s[13] = u32(b0->ne[2]);
    s[14] = u32(b0->nb[0] / ib);
    s[15] = u32(b0->nb[1] / ib);
    s[16] = u32(b0->nb[2] / ib);
    s[17] = u32(t0->nb[1] / 2);
    s[18] = u32(t0->nb[2] / 2);
    s[19] = u32(t1->nb[1] / 2);
    s[20] = u32(t1->nb[2] / 2);
    s[21] = u32(t0->ne[1]);
    s[22] = count;
    s[23] = b0->type == GGML_TYPE_I64 ? 2u : 1u;
    if (!p.emit("vf2_set_rows2", args))
        return false;
    j = j1;
    return true;
}

// Wave-3 (GGML_AGX_VERIFY_FUSE3): one launch where Wave-1 still needed two.
// Same rules as the earlier waves: per-element expressions copied from the
// kernels they replace, cut() at every value the unfused graph stores,
// hidden intermediates only, and no write that overlaps a value another
// workgroup still reads (exact same-layout in-place writes excepted).

// SIGMOID + SCALE(2) + DSV4_HC_POST (no comb) + RMS_NORM(2048) + MUL(gain):
// Wave-1 runs hc_post (with the gate folded in) and prefill_gain. One
// 256-lane workgroup per [2048] row of the HC output computes the row, keeps
// it in registers and normalizes it, writing both the HC output and the
// gained row. The x row is shared by four workgroups, so neither output may
// overlap it. Wave-1 keeps a dispatch boundary because the allocator often
// places the gained row over a shifted slice of the old residual; that case
// is refused here too and falls back to Wave-1.
static bool vf3_hc_post_gain(Plan &p, const ggml_cgraph *graph, int &j)
{
    if (!p.dev->shaders.count("vf3_hc_post_gain") || j + 4 >= graph->n_nodes)
        return false;
    auto *nodes = graph->nodes + j;
    Tensor sig = nodes[0], mid = nodes[1], dst = nodes[2];
    if (ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || !sig->src[0] || mid->op != GGML_OP_SCALE ||
        mid->src[0] != sig || dst->op != GGML_OP_DSV4_HC_POST || dst->src[2] != mid || dst->src[3])
        return false;
    Tensor raw = sig->src[0];
    // Not ggml_can_fuse: it also requires equal shapes, and [4, n] gates
    // never match the [2048, 4, n] HC output.
    if (!vf_hidden(graph, j, 1) || !vf_hidden(graph, j + 1, 1) || !vf_computed(dst) ||
        raw->type != GGML_TYPE_F32 || raw->ne[0] != 4 || raw->ne[2] != 1 || raw->ne[3] != 1 ||
        raw->nb[0] != 4 || raw->nb[1] % 4 || !vf_tokens(raw->ne[1]))
        return false;
    for (Tensor t : {sig, mid})
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t))
            return false;
    if (param(mid, 0) != 2.f || param(mid, 1) != 0.f)
        return false;
    // Some layers insert a shape-preserving alias before normalization.
    const int idx = nodes[3]->op == GGML_OP_RESHAPE && nodes[3]->src[0] == dst ? 4 : 3;
    if (j + idx + 1 >= graph->n_nodes || !ggml_can_fuse(graph, j + idx, {GGML_OP_RMS_NORM, GGML_OP_MUL}))
        return false;
    Tensor x = dst->src[0], residual = dst->src[1], norm = nodes[idx], scaled = nodes[idx + 1];
    Tensor gain = scaled->src[1];
    const int64_t n = raw->ne[1];
    auto shape = [](Tensor t, int64_t a, int64_t b, int64_t c) {
        return t && t->type == GGML_TYPE_F32 && t->ne[0] == a && t->ne[1] == b && t->ne[2] == c && t->ne[3] == 1 &&
               ggml_is_contiguous(t);
    };
    if (norm->src[0] != nodes[idx - 1] || norm->src[1] || scaled->src[0] != norm || scaled->src[2] ||
        !vf_computed(dst) || !vf_computed(scaled) || !shape(x, 2048, n, 1) || !shape(gain, 2048, 4, 1))
        return false;
    for (Tensor t : {residual, dst, Tensor(norm->src[0]), norm, scaled})
        if (!shape(t, 2048, 4, n))
            return false;
    for (Tensor out : {dst, scaled})
        if (!vf_safe(p, out, x, false) || !vf_safe(p, out, raw, false) || !vf_safe(p, out, gain, false) ||
            !vf_safe(p, out, residual, true))
            return false;
    if (!vf_safe(p, scaled, dst, false))
        return false;
    ba_args args = {{p.addr(x), p.addr(residual), p.addr(raw), p.addr(gain), p.addr(dst), p.addr(scaled)},
                    {},
                    {u32(4 * n), 1, 1},
                    0};
    u32 *s = args.push;
    s[0] = 1;                    // post stride per stream
    s[1] = u32(raw->nb[1] / 4);  // post stride per token
    s[2] = norm->op_params[0];   // epsilon
    s[3] = 3;                    // gain row = stream
    s[4] = 1;                    // gate on, as prefill_gate sets it on hc_post
    s[5] = 0x3f800000u;          // gate_scale_in = 1
    s[6] = 0x40000000u;          // gate_scale_out = 2
    s[7] = 0;                    // zero for cut()
    if (!p.emit("vf3_hc_post_gain", args))
        return false;
    j += idx + 1;
    return true;
}

// RMS_NORM + MUL(gain) (Wave-1 vf_norm) + ROPE multi/imrope (rope_multi), for
// rows of at most 256 elements: one 32-lane workgroup per row, which holds
// the row in registers, normalizes it and rotates the first n_dims elements
// in pairs (i, i + n_dims/2) owned by the same lane. A RESHAPE may sit between
// the multiply and the rope (the compressed-KV rope); rows are counted in the
// flat order both share.
static bool vf3_norm_rope(Plan &p, const ggml_cgraph *graph, int &j)
{
    if (!p.dev->shaders.count("vf3_norm_rope"))
        return false;
    VfJob job{};
    if (!vf_norm_job(graph, j, job) || job.code != 1 || !vf_hidden(graph, job.last, 1))
        return false;
    Tensor a = job.norm->src[0], gain = job.op->src[1];
    const int64_t n = a->ne[0];
    if (n <= 0 || n > 256 || n % 32)
        return false;
    const int j_rope = vf_next_compute(graph, job.last, 4);
    if (j_rope < 0)
        return false;
    Tensor rope = graph->nodes[j_rope], rin = rope->src[0];
    if (rope->op != GGML_OP_ROPE || !rin)
        return false;
    if (rin != job.op) {
        // One hidden RESHAPE of the contiguous product, read only by the rope.
        const int j_rin = vf_find_node(graph, rin, job.last + 1, j_rope - 1);
        if (j_rin < 0 || rin->op != GGML_OP_RESHAPE || rin->src[0] != job.op || !vf_hidden(graph, j_rin, 1))
            return false;
    }
    if (!vf_computed(rope) || rope->type != GGML_TYPE_F32 || rope->ne[0] != n || rope->ne[3] != 1 ||
        ggml_nrows(rope) != ggml_nrows(job.op) || rope->nb[0] != 4 || rope->nb[1] % 4 || rope->nb[2] % 4)
        return false;
    Tensor pos = rope->src[1], ff = rope->src[2];
    const int32_t *op = rope->op_params;
    const u32 mode = u32(op[2]), nd = u32(op[1]), n_offs = u32(op[15]);
    if ((mode != GGML_ROPE_TYPE_MROPE && mode != GGML_ROPE_TYPE_IMROPE) || n_offs != 0 || nd == 0 ||
        nd > u32(n) || nd % 64)
        return false;
    if (!pos || pos->type != GGML_TYPE_I32 || !ggml_is_contiguous(pos) || pos->ne[0] < 4 * rope->ne[2])
        return false;
    if (ff && (ff->type != GGML_TYPE_F32 || !ggml_is_contiguous(ff) || ff->ne[0] < int64_t(nd / 2)))
        return false;
    if (op[11] + op[12] + op[13] + op[14] <= 0)
        return false;
    // Each lane reads all of its elements before writing any, and every
    // element is written by the lane that read it: an exact in-place write
    // (same address, contiguous rows of the same length) is safe, even across
    // the reshape. The compressed-KV rope runs in place in the model.
    const bool same_rows = p.addr(rope) == p.addr(a) && ggml_is_contiguous(a) && ggml_is_contiguous(rope) &&
                           ggml_nelements(a) == ggml_nelements(rope);
    if (!(same_rows || vf_safe(p, rope, a, false)) || !vf_safe(p, rope, gain, false) || !vf_safe(p, rope, pos, false) ||
        (ff && !vf_safe(p, rope, ff, false)))
        return false;
    float corr[2];
    ggml_rope_yarn_corr_dims(int(nd), op[4], param(rope, 5), param(rope, 9), param(rope, 10),
                             ggml_rope_get_truncate(rope), corr);
    const u32 rows = u32(ggml_nrows(rope));
    ba_args args = {{p.addr(a), p.addr(gain), p.addr(pos), p.addr(ff ? ff : a), p.addr(rope)},
                    {},
                    {rows, 1, 1},
                    0};
    u32 *s = args.push;
    s[0] = u32(n);
    s[1] = u32(a->ne[1]);
    s[2] = u32(a->nb[1] / 4);
    s[3] = u32(a->nb[2] / 4);
    s[4] = job.norm->op_params[0];
    s[5] = job.mod;
    s[6] = 0; // zero for cut()
    s[7] = u32(rope->ne[1]);
    s[8] = u32(rope->nb[1] / 4);
    s[9] = u32(rope->nb[2] / 4);
    s[10] = u32(rope->ne[2]);
    s[11] = nd;
    s[12] = u32(op[6]); // freq_scale
    s[13] = u32(op[7]); // ext_factor
    s[14] = u32(op[8]); // attn_factor
    s[15] = bits(corr[0]);
    s[16] = bits(corr[1]);
    s[17] = bits(powf(param(rope, 5), -2.f / nd)); // as backend.cpp computes it for rope_multi
    s[18] = ff != nullptr;
    for (int i = 0; i < 4; ++i)
        s[19 + i] = u32(op[11 + i]);
    s[23] = mode == GGML_ROPE_TYPE_IMROPE;
    s[24] = 0; // reduce: RMS_NORM
    s[25] = job.code; // element: MUL
    if (!p.emit("vf3_norm_rope", args))
        return false;
    j = j_rope;
    return true;
}

// Four-token Q8_0 projection (K=8192) + SCALE + VIEW + SILU: the matvec tile
// of mv_q8_0_verify_8192 (two rows by two tokens per subgroup, same dot
// order as every four-token Q8_0 kernel) with vf_scale_silu as its store.
static bool vf3_q8_hc_silu(Plan &p, const ggml_cgraph *graph, int &j)
{
    static const char *vf3_q8 = getenv("GGML_AGX_VF3_Q8");
    static const bool experiment = getenv("GGML_AGX_Q8V_SEL") != nullptr;
    const bool use_uk = vf3_q8 && (!strcmp(vf3_q8, "uk4f4") || !strcmp(vf3_q8, "uk4h4"));
    const std::string kname = use_uk ? (std::string("mv_q8_0_vf3_") + vf3_q8) : std::string("mv_q8_0_vf3_hc_silu");
    if ((!use_uk && experiment) || !p.dev->shaders.count(kname) || j + 3 >= graph->n_nodes)
        return false;
    Tensor mm = graph->nodes[j], scale = graph->nodes[j + 1], view = graph->nodes[j + 2], silu = graph->nodes[j + 3];
    if (mm->op != GGML_OP_MUL_MAT || !mm->src[0] || !mm->src[1] || has_matmul_scales(mm) || !vf_hidden(graph, j, 1))
        return false;
    Tensor w = mm->src[0], x = mm->src[1];
    const int64_t n = w->ne[1];
    if (w->type != GGML_TYPE_Q8_0 || x->type != GGML_TYPE_F32 || mm->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(x) || !ggml_is_contiguous(mm) || w->ne[0] != 8192 ||
        n % (use_uk ? 4 : 2) || n > 4096 || !ggml_is_matrix(w) || x->ne[0] != 8192 || x->ne[1] != 4 || !ggml_is_matrix(x) ||
        mm->ne[0] != n || mm->ne[1] != 4 || !ggml_is_matrix(mm) || w->view_offs % 16 || x->view_offs % 16)
        return false;
    if (scale->op != GGML_OP_SCALE || scale->src[0] != mm || !vf_computed(scale) || view->op != GGML_OP_VIEW ||
        view->view_src != scale || silu->op != GGML_OP_UNARY || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU ||
        silu->src[0] != view || !vf_computed(silu))
        return false;
    for (Tensor t : {scale, view, silu})
        if (t->type != GGML_TYPE_F32 || !ggml_is_matrix(t))
            return false;
    if (!ggml_is_contiguous(scale) || !ggml_are_same_shape(mm, scale) || !ggml_is_contiguous(silu) ||
        view->ne[1] != 4 || view->nb[0] != 4 || view->nb[1] != scale->nb[1] || view->view_offs % 4 ||
        view->view_offs / 4 + view->ne[0] > size_t(n) || !ggml_are_same_shape(view, silu))
        return false;
    const u64 wa = p.addr(w), xa = p.addr(x);
    if (!p.valid || wa % 16 || xa % 16)
        return false;
    // vf_span() counts quantized rows per element; the weights are contiguous.
    for (Tensor out : {scale, silu}) {
        const u64 d = p.addr(out);
        if (!(d + vf_span(out) <= wa || wa + ggml_nbytes(w) <= d) || !vf_safe(p, out, x, false))
            return false;
    }
    if (!vf_safe(p, silu, scale, false))
        return false;
    ba_args args = {{wa, xa, p.addr(scale), p.addr(silu)},
                    {8192u, 8192u, 8192u, u32(n), 3u, u32(scale->op_params[0]), u32(scale->op_params[1]), 5u,
                     u32(view->view_offs / 4), u32(view->ne[0]), 0u, 0u},
                    {use_uk ? u32(n / 4) : u32(n), 1u, 1u},
                    0};
    if (!p.emit(kname, args, ggml_nbytes(w) * (use_uk ? 1 : 2)))
        return false;
    j += 3;
    return true;
}

static bool verify_fuse_match(Plan &p, const ggml_cgraph *graph, int &j);

// The single dispatch hook. On success j is the last node consumed.
// GGML_AGX_VERIFY_FUSE_LOG=1 (diagnostic) prints each fusion: kernel, the
// first and last node and the shape of the last.
static bool verify_fuse(Plan &p, const ggml_cgraph *graph, int &j)
{
    if (!p.dev->verify_mask || !graph->use_counts || !graph->visited_hash_set.size)
        return false;
    static const bool log = getenv("GGML_AGX_VERIFY_FUSE_LOG") != nullptr;
    const int first = j;
    if (!verify_fuse_match(p, graph, j))
        return false;
    if (log && !p.steps.empty()) {
        Tensor a = graph->nodes[first], b = graph->nodes[j];
        for (auto &v : p.dev->shaders)
            if (&v.second == p.steps.back().kernel)
                fprintf(stderr, "AGX vf %s nodes %d %s..%d %s [%lld %lld %lld %lld] of %d\n", v.first.c_str(), first,
                        ggml_op_desc(a), j, ggml_op_desc(b), (long long)b->ne[0], (long long)b->ne[1],
                        (long long)b->ne[2], (long long)b->ne[3], graph->n_nodes);
    }
    return true;
}

static bool verify_fuse_match(Plan &p, const ggml_cgraph *graph, int &j)
{
    const auto vf_on = [&](unsigned bit) { return (p.dev->verify_mask & bit) != 0; };
    Tensor t = graph->nodes[j];
    switch (t->op) {
    case GGML_OP_UNARY:
        if (vf_on(VF3_HC_POST_GAIN) && vf3_hc_post_gain(p, graph, j))
            return true;
        if (vf_on(VF_HC | VF_SHARED) && prefill_gate(p, graph, j, p.dev->verify_mask & (VF_HC | VF_SHARED)))
            return true;
        break;
    case GGML_OP_MUL_MAT:
        if (vf_on(VF3_Q8_HC_SILU) && vf3_q8_hc_silu(p, graph, j))
            return true;
        break;
    case GGML_OP_MUL:
        if (vf_on(VF_WEIGHTED) && j + 15 < graph->n_nodes && graph->nodes[j + 9]->op == GGML_OP_ADD &&
            sum_eight(p, graph, j + 9, true, true)) {
            j += 15;
            return true;
        }
        break;
    case GGML_OP_ADD:
        // Keep the eight-way expert sum ahead of a generic add chain.
        if (sum_eight(p, graph, j)) {
            j += 6;
            return true;
        }
        break;
    case GGML_OP_SOFT_MAX:
        if (vf_on(VF2_ROUTER) && vf2_router(p, graph, j))
            return true;
        break;
    case GGML_OP_GET_ROWS:
        if (vf_on(VF_ROUTER) && vf_router(p, graph, j))
            return true;
        if (vf_on(VF2_GET_ROWS3) && vf2_get_rows3(p, graph, j))
            return true;
        break;
    case GGML_OP_CONT:
        if (vf_on(VF2_CONV_SILU) && vf2_conv_silu(p, graph, j))
            return true;
        if (vf_on(VF2_CHAIN5) && vf2_chain5(p, graph, j))
            return true;
        if (vf_on(VF2_COPY4) && vf2_copy4(p, graph, j))
            return true;
        break;
    case GGML_OP_SSM_CONV:
        if (vf_on(VF2_CONV_SILU) && vf2_conv_silu(p, graph, j))
            return true;
        break;
    case GGML_OP_CPY:
    case GGML_OP_DUP:
        if (vf_on(VF2_COPY4) && vf2_copy4(p, graph, j))
            return true;
        break;
    case GGML_OP_CONCAT:
        if (vf_on(VF2_CONCAT_CPY) && vf2_concat_cpy(p, graph, j))
            return true;
        break;
    case GGML_OP_SET_ROWS:
        if (vf_on(VF2_SET_ROWS2) && vf2_set_rows2(p, graph, j))
            return true;
        break;
    case GGML_OP_SCALE:
        if (vf_on(VF_HCPRE) && vf_scale_silu(p, graph, j))
            return true;
        break;
    case GGML_OP_RMS_NORM:
        if (vf_on(VF3_NORM_ROPE) && vf3_norm_rope(p, graph, j))
            return true;
        if (vf_on(VF_NORM) && vf_norm(p, graph, j))
            return true;
        break;
    default:
        break;
    }
    if (vf_on(VF2_CHAIN5) && vf_elem_op(t) >= 0 && vf2_chain5(p, graph, j))
        return true;
    return vf_on(VF_CHAIN) && vf_elem_op(t) >= 0 && vf_chain(p, graph, j);
}
