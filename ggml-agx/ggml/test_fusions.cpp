// SPDX-License-Identifier: MIT
// Include the private planner to exercise production matchers without exporting
// a test API from the plugin. test-runtime.c supplies the mock address space.
#include "backend.cpp"
#include <cassert>
#ifdef TEST_AGX_GPU
#include "ggml-cpu.h"
#else
extern "C" void ba_mock_chip(uint32_t id);
#ifdef BA_G15S
extern "C" const uint32_t *ba_mock_g15_layout(int hal200);
#endif
#endif

namespace {
using T = ggml_tensor *;
using Matcher = bool (*)(Plan &, const ggml_cgraph *, int &);

#ifdef TEST_AGX_GPU
#include "test_fusion_results.h"
#endif

struct Graph {
    ggml_context *ctx = ggml_init({64 << 20, nullptr, false});
    ggml_cgraph *g = ggml_new_graph_custom(ctx, 128, false);
    Buffer mem{};
    ggml_backend_buffer buffer{};

    Graph()
    {
        mem.owner = acquire();
        assert(mem.owner);
        mem.va = BA_BUFFERS_VA;
        mem.base = ggml_get_mem_buffer(ctx);
        buffer.buft = &buft;
        buffer.context = &mem;
        buffer.size = ggml_get_mem_size(ctx);
    }
    ~Graph() { ggml_free(ctx); }

    T f(int n, int rows = 1, int batch = 1)
    {
        return ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n, rows, batch);
    }
    T ids(int n, int rows = 1) { return ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n, rows); }

    T add(T t)
    {
        ggml_build_forward_expand(g, t);
        for (T x = ggml_get_first_tensor(ctx); x; x = ggml_get_next_tensor(ctx, x))
            x->buffer = &buffer;
        return t;
    }

    Plan plan(bool fuse)
    {
        Plan p;
        p.dev = mem.owner.get();
        p.allow_fusion = fuse && allow_fusions(p.dev->dev);
        for (int j = 0; j < g->n_nodes; ++j) {
            if (!vf_computed(g->nodes[j]))
                continue;
            const int first = j;
            assert(plan_node(p, g, j) == GGML_STATUS_SUCCESS);
            // A match may consume a shorter prefix, never a skipped operation.
            for (int k = first + 1; k <= j; ++k)
                assert(vf_noop(g->nodes[k]) || vf_computed(g->nodes[k]));
        }
        assert(p.valid);
        return p;
    }
    void check(const char *kernel, Matcher match, T src, T dst, int64_t &dimension, T hidden)
    {
        printf("testing %s\n", kernel);
        auto &shaders = mem.owner->shaders;
        auto has = [&](const Plan &p) {
            return std::any_of(p.steps.begin(), p.steps.end(), [&](const Step &s) {
                return s.kernel == &shaders.at(kernel);
            });
        };
        const auto fused = plan(true);
        const auto plain = plan(false);
        assert(has(fused) && !has(plain) && fused.steps.size() < plain.steps.size());
#ifdef TEST_AGX_GPU
        compare_results(ctx, g, fused, plain);
#endif
        T last = g->nodes[g->n_nodes - 1];
        if (!vf_noop(last)) {
            assert(vf_computed(last));
            last->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
            plan(true);
            last->flags |= GGML_TENSOR_FLAG_COMPUTE;
        }

        // An unavailable specialization must still produce a complete plan.
        auto removed = shaders.extract(kernel);
        assert(!removed.empty());
        assert(plan(true).steps.size() >= fused.steps.size());
        shaders.insert(std::move(removed));

        // Perturb just the matcher inputs. Malformed shape/type combinations
        // need not be legal inputs to the standalone ggml operations.
        auto probe = [&](bool expected) {
            Plan p;
            p.dev = mem.owner.get();
            int j = 0;
            while (j < g->n_nodes && vf_noop(g->nodes[j]))
                ++j;
            assert(j < g->n_nodes);
            int start = j;
            assert(match(p, g, j) == expected);
            assert(p.valid);
            assert(expected ? has(p) : (p.steps.empty() && j == start));
        };
        probe(true);
        // ggml_mul_mat_ext and ggml_mul_mat_id_ext can specify a scale
        // for either input. A plain dot product would silently drop it.
        for (int j = 0; j < g->n_nodes; ++j) {
            T node = g->nodes[j];
            if (node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_MUL_MAT_ID)
                continue;
            const int first = node->op == GGML_OP_MUL_MAT_ID ? 3 : 2;
            for (int i : {first, first + 1}) {
                node->src[i] = f(1);
                assert(!Plan{}.node(node));
                probe(false);
                node->src[i] = nullptr;
            }
        }
        const auto type = src->type;
        src->type = GGML_TYPE_F16;
        probe(false);
        src->type = type;
        dimension += 17;
        probe(false);
        dimension -= 17;
        void *data = dst->data;
        dst->data = static_cast<char *>(src->data) + 16;
        probe(false);
        dst->data = data;
        // An elided value cannot be an output or have an extra consumer.
        // Batching kernels that write both results permit either.
        T observable = hidden ? hidden : dst;
        int flags = observable->flags;
        int source_flags = observable->view_src ? observable->view_src->flags : 0;
        ggml_set_output(observable);
        probe(!hidden);
        observable->flags = flags;
        if (observable->view_src)
            observable->view_src->flags = source_flags;
        add(ggml_dup(ctx, observable));
        probe(!hidden);
        assert(has(plan(true)) == !hidden);
    }
};

void chain(bool strided)
{
    Graph a;
    T x = a.f(64, 4), mid;
    if (strided) {
        T rows = a.f(80, 4);
        T rhs = ggml_view_2d(a.ctx, rows, 64, 4, rows->nb[1], 16);
        mid = ggml_add(a.ctx, x, rhs);
    } else {
        mid = ggml_scale(a.ctx, x, 0.5f);
    }
    T y = a.add(ggml_silu(a.ctx, mid));
    // Before disabling the final node, prove this exact graph fuses.
    assert(a.plan(true).steps.size() == 1 && a.plan(false).steps.size() == 2);
    y->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
    assert(a.plan(true).steps == a.plan(false).steps && a.plan(true).steps.size() == 1);
    y->flags |= GGML_TENSOR_FLAG_COMPUTE;
    a.check(strided ? "vf2_chain5" : "vf_chain", strided ? vf2_chain5 : vf_chain, x, y, x->ne[1], mid);
}

void inplace_reader()
{
    Graph a;
    T x = a.f(64, 4);
    T scaled = ggml_scale_inplace(a.ctx, x, 2.f);
    a.add(ggml_silu(a.ctx, scaled));
    // Reading x after the chain must see the write made through scaled.
    a.add(ggml_dup(a.ctx, x));
    assert(ggml_node_get_use_count(a.g, 0) == 1);
    assert(a.plan(true).steps == a.plan(false).steps);
}

void router(bool full)
{
    Graph a;
    T x = full ? a.f(32, 4) : a.f(1, 32, 4);
    T sm = full ? ggml_soft_max(a.ctx, x) : nullptr;
    T probs = full ? ggml_reshape_3d(a.ctx, sm, 1, 32, 4) : x;
    T ids = full ? ggml_top_k(a.ctx, sm, 8) : a.ids(8, 4);
    if (full)
        ggml_set_output(ids);
    T rows = ggml_get_rows(a.ctx, probs, ids);
    T shaped = ggml_reshape_2d(a.ctx, rows, 8, 4);
    T clamp = ggml_clamp(a.ctx, ggml_sum_rows(a.ctx, shaped), 1e-6f, 1.f);
    T y = a.add(ggml_div(a.ctx, shaped, clamp));
    a.check(full ? "vf2_router" : "vf_router", full ? vf2_router : vf_router,
            x, y, x->ne[full ? 1 : 2], full ? sm : rows);
}

void router_argsort_chained_view()
{
    for (bool chained : {false, true}) {
        Graph a;
        T x = a.f(32, 4);
        T sm = ggml_soft_max(a.ctx, x);
        T probs = ggml_reshape_3d(a.ctx, sm, 1, 32, 4);
        T sort = ggml_argsort(a.ctx, sm, GGML_SORT_ORDER_DESC);
        T sort_full = chained ? ggml_view_2d(a.ctx, sort, 32, 4, sort->nb[1], 0) : nullptr;
        T ids = ggml_view_2d(a.ctx, chained ? sort_full : sort, 8, 4, sort->nb[1], 0);
        T rows = ggml_get_rows(a.ctx, probs, ids);
        T shaped = ggml_reshape_2d(a.ctx, rows, 8, 4);
        T clamp = ggml_clamp(a.ctx, ggml_sum_rows(a.ctx, shaped), 1e-6f, 1.f);
        a.add(ggml_div(a.ctx, shaped, clamp));
        if (chained)
            a.add(ggml_cpy(a.ctx, sort_full, a.ids(32, 4)));
        Plan p;
        p.dev = a.mem.owner.get();
        int j = 0;
        while (j < a.g->n_nodes && a.g->nodes[j] != sm)
            ++j;
        assert(j < a.g->n_nodes);
        const int start = j;
        const bool fused = vf2_router(p, a.g, j);
        assert(fused == !chained);
        if (chained)
            assert(p.steps.empty() && j == start);
    }
}

void norm(int width, bool rope = false, int heads = 1)
{
    Graph a;
    T x = a.f(width, heads, 4);
    T rms = ggml_rms_norm(a.ctx, x, 1e-5f);
    T y = ggml_mul(a.ctx, rms, a.f(width));
    if (!heads) {
        a.add(y);
        assert(ggml_is_empty(y));
        assert(a.plan(true).steps.empty() && a.plan(false).steps.empty());
    } else if (rope) {
        int sections[] = {8, 8, 8, 8};
        y = ggml_rope_multi(a.ctx, y, a.ids(16), nullptr, 64, sections, GGML_ROPE_TYPE_MROPE,
                            2048, 10000.f, 1.f, 0.f, 1.f, 32.f, 1.f);
        a.check("vf3_norm_rope", vf3_norm_rope, x, a.add(y), x->ne[0], rms);
    } else if (width < 2048) {
        a.check("vf_norm", vf_norm, x, a.add(y), x->ne[0], rms);
    } else {
#ifdef BA_AGX3
        assert(false && "wide RMS kernels require the g13s pack");
#else
        auto match = [](Plan &p, const ggml_cgraph *g, int &j) { return rms_mul(p, g, j); };
        a.check(width == 2048 ? "rms2048_mul" : "rms_wide_mul", match, x, a.add(y), x->ne[0], rms);
#endif
    }
}

void uneven_thirds()
{
    // Whole-head thirds, before rotating the rank order between layers.
    // Qwen4 has two KV heads (0/1/1) and 32 recurrent value heads (10/11/11).
    for (int rank = 0; rank < 3; ++rank) {
        auto share = [rank](int heads) { return (rank + 1) * heads / 3 - rank * heads / 3; };
        printf("testing thirds rank=%d kv=%d recurrent=%d\n", rank, share(2), share(32));
        norm(256, false, share(2));
        norm(128, false, share(32));
    }
}

void radix_selection(int width)
{
    Graph a;
    a.add(ggml_top_k(a.ctx, a.f(width, 2), 2048));
    printf("testing selection_radix width=%d\n", width);
    auto &shaders = a.mem.owner->shaders;
    auto fast = a.plan(true);
    assert(fast.steps.size() == 1 && fast.steps[0].kernel == &shaders.at("selection_radix"));
    // --no-fusions intentionally leaves algorithm choices alone. Remove the
    // specialized shader temporarily to exercise the bitonic fallback.
    auto removed = shaders.extract("selection_radix");
    auto plain = a.plan(true);
    shaders.insert(std::move(removed));
    assert(plain.steps.size() == 1 && plain.steps[0].kernel == &shaders.at("selection"));
#ifdef TEST_AGX_GPU
    compare_results(a.ctx, a.g, fast, plain);
#endif
}

void scale_silu(bool q8)
{
    Graph a;
    T x = a.f(q8 ? 8192 : 32, 4);
    T mm = q8 ? ggml_mul_mat(a.ctx, ggml_new_tensor_2d(a.ctx, GGML_TYPE_Q8_0, 8192, 32), x) : nullptr;
    T scale = ggml_scale(a.ctx, q8 ? mm : x, 0.25f);
    ggml_set_output(scale);
    T view = ggml_view_2d(a.ctx, scale, 16, 4, scale->nb[1], 16);
    T y = a.add(ggml_silu(a.ctx, view));
#ifdef BA_AGX3
    const char *projection = "mv_q8_0_vf3_hc_silu";
#else
    const char *projection = "mv_q8_0_vf3_uk4f4";
#endif
    a.check(q8 ? projection : "vf_scale_silu", q8 ? vf3_q8_hc_silu : vf_scale_silu,
            x, y, x->ne[1], mm);
}

void conv()
{
    Graph a;
    T x = a.f(7, 32), c = ggml_ssm_conv(a.ctx, x, a.f(4, 32));
    T y = a.add(ggml_silu(a.ctx, c));
    a.check("vf2_conv_silu", vf2_conv_silu, x, y, c->ne[1], c);
}

void copies()
{
    Graph a;
    T x = a.f(32, 4), y = a.add(ggml_dup(a.ctx, x));
    a.add(ggml_dup(a.ctx, a.f(16, 4)));
    a.add(ggml_dup(a.ctx, a.f(64, 4)));
    T last = a.add(ggml_dup(a.ctx, a.f(8, 4)));
    assert(a.plan(true).steps.size() == 1);
    // The last copy cannot overwrite an earlier source in the same launch.
    void *data = last->data;
    last->data = x->data;
    assert(a.plan(true).steps.size() == 2);
    last->data = data;
    a.check("vf2_copy4", vf2_copy4, x, y, y->ne[1], nullptr);
}

void getrows()
{
    Graph a;
    T x = a.f(32, 8), ids = a.ids(4);
    T y = a.add(ggml_get_rows(a.ctx, x, ids));
    a.add(ggml_get_rows(a.ctx, a.f(64, 8), ids));
    T last = a.add(ggml_get_rows(a.ctx, a.f(16, 8), ids));
    assert(a.plan(true).steps.size() == 1);
    last->src[1] = a.ids(4);
    last->src[1]->buffer = &a.buffer;
    assert(a.plan(true).steps.size() == 2);
    last->src[1] = ids;
    a.check("vf2_get_rows3", vf2_get_rows3, x, y, ids->ne[0], nullptr);
}

void setrows()
{
    Graph a;
    T x = a.f(32, 4);
    auto set = [&](T src) {
        T dst = ggml_new_tensor_2d(a.ctx, GGML_TYPE_F16, 32, 8);
        return a.add(ggml_set_rows(a.ctx, dst, src, a.ids(4)));
    };
    T y = set(x);
    set(a.f(32, 4));
    a.check("vf2_set_rows2", vf2_set_rows2, x, y, x->ne[1], nullptr);
}

void concat()
{
    Graph a;
    T x = a.f(32, 4);
    T cat = ggml_concat(a.ctx, x, a.f(16, 4), 0);
    ggml_set_output(cat);
    T view = ggml_view_1d(a.ctx, cat, 64, 16);
    T y = a.add(ggml_cont(a.ctx, view));
    a.check("vf2_concat_cpy", vf2_concat_cpy, x, y, cat->ne[3], nullptr);
}
void hc(int tokens, bool combined)
{
    Graph a;
    T x = a.f(2048, tokens), sig = ggml_sigmoid(a.ctx, a.f(4, tokens));
    T mid = ggml_scale(a.ctx, sig, 2.f);
    T post = ggml_dsv4_hc_post(a.ctx, x, a.f(2048, 4, tokens), mid, nullptr);
    ggml_set_output(post);
    a.add(ggml_mul(a.ctx, ggml_rms_norm(a.ctx, post, 1e-5f), a.f(2048, 4)));
    auto match = [](Plan &p, const ggml_cgraph *g, int &j) {
        return prefill_gate(p, g, j, g->nodes[j]->ne[1] <= 16 ? VF_HC : 0u);
    };
    a.check(combined ? "vf3_hc_post_gain" : "prefill_gain",
            combined ? vf3_hc_post_gain : +match, x, post, x->ne[0], sig);
}

enum class Projection { Absent, Fused, Separate };

void shared(int tokens, Projection mode = Projection::Absent)
{
    Graph a;
    T x = a.f(2048, tokens);
    const bool projection = mode != Projection::Absent;
    T raw = projection ? ggml_mul_mat(a.ctx, a.f(2048), a.f(2048, tokens)) : a.f(1, tokens);
    T sig = ggml_sigmoid(a.ctx, raw);
    T product = ggml_mul(a.ctx, x, sig);
    T y = a.add(ggml_add(a.ctx, a.f(2048, tokens), product));
    if (mode == Projection::Separate) {
        // Turning the projection off must leave the three-op fusion available.
        auto &shaders = a.mem.owner->shaders;
        auto plan = a.plan(true);
        assert(plan.steps.size() == 2);
        assert(plan.steps[0].kernel != &shaders.at("prefill_shared_gate"));
        assert(plan.steps[1].kernel == &shaders.at("prefill_shared"));
#ifdef TEST_AGX_GPU
        compare_results(a.ctx, a.g, plan, a.plan(false));
#endif
        return;
    }
    auto match = [](Plan &p, const ggml_cgraph *g, int &j) {
        return prefill_gate(p, g, j, g->nodes[j]->ne[1] <= 16 ? VF_SHARED : 0u);
    };
    a.check(projection ? "prefill_shared_gate" : "prefill_shared",
            projection ? shared_gate_fused : +match, x, y, x->ne[0], projection ? raw : sig);
}

void sum8(int tokens, bool weighted)
{
    Graph a;
    T x = a.f(2048, 8, tokens);
    T root = weighted ? ggml_mul(a.ctx, x, a.f(1, 8, tokens)) : x;
    T views[8];
    for (int i = 0; i < 8; ++i)
        views[i] = a.add(ggml_view_2d(a.ctx, root, 2048, tokens, root->nb[2], i * root->nb[1]));
    T y = views[0], first = nullptr;
    for (int i = 1; i < 8; ++i) {
        y = ggml_add(a.ctx, y, views[i]);
        if (i == 1)
            first = y;
    }
    auto match = [](Plan &p, const ggml_cgraph *g, int &j) {
        if (g->nodes[j]->op == GGML_OP_MUL)
            return sum_eight(p, g, j + 9, true, g->nodes[j]->ne[2] <= 16);
        return sum_eight(p, g, j);
    };
    a.check(weighted ? "weighted8" : "sum8", match, x, a.add(y), x->ne[1], weighted ? root : first);
}

#ifndef BA_AGX3
void swiglu(bool routed)
{
    Graph a;
    T x = routed ? a.f(2048, 1, 4) : a.f(2048, 4);
    T ids = routed ? a.ids(8, 4) : nullptr;
    auto project = [&]() {
        if (routed)
            return ggml_mul_mat_id(a.ctx, ggml_new_tensor_3d(a.ctx, GGML_TYPE_Q4_K, 2048, 32, 8), x, ids);
        return ggml_mul_mat(a.ctx, ggml_new_tensor_2d(a.ctx, GGML_TYPE_Q8_0, 2048, 32), x);
    };
    T gate = project(), up = project();
    T y = a.add(ggml_swiglu_split(a.ctx, gate, up));
    a.check(routed ? "id_gu_q4_k_pf32_r2" : "q8_gu_2048_c4_uk2f32", routed ? expert_gu_swiglu : q8_gu_swiglu,
            x, y, x->ne[1], gate);
}

void q8_pair()
{
    Graph a;
    T x = a.f(2048, 4);
    auto project = [](Graph &g, T input, ggml_type type, int rows) {
        T w = ggml_new_tensor_2d(g.ctx, type, 2048, rows);
        return g.add(ggml_mul_mat(g.ctx, w, input));
    };
    T y = project(a, x, GGML_TYPE_Q8_0, 256);
    T z = project(a, x, GGML_TYPE_Q8_0, 256);
    printf("testing mv_q8_0_pair_256\n");
    auto paired = a.plan(true);
    assert(paired.steps.size() == 1 && paired.steps[0].kernel == &paired.dev->shaders.at("mv_q8_0_pair_256"));
    assert(a.plan(false).steps.size() == 2);
#ifdef TEST_AGX_GPU
    compare_results(a.ctx, a.g, paired, a.plan(false));
#endif
    ggml_set_output(y);
    assert(a.plan(true).steps.size() == 1);
    auto pair_kernel = paired.dev->shaders.extract("mv_q8_0_pair_256");
    assert(a.plan(true).steps == a.plan(false).steps);
    paired.dev->shaders.insert(std::move(pair_kernel));
    z->src[1] = a.f(2048, 4);
    z->src[1]->buffer = &a.buffer;
    assert(a.plan(true).steps.size() == 2);
    z->src[1] = x;
    z->data = y->data;
    assert(a.plan(true).steps.size() == 2);
    for (auto type : {GGML_TYPE_F32, GGML_TYPE_Q8_0}) {
        Graph b;
        T input = b.f(2048, 4);
        project(b, input, GGML_TYPE_Q8_0, 256);
        project(b, input, type, type == GGML_TYPE_Q8_0 ? 512 : 256);
        assert(b.plan(true).steps == b.plan(false).steps);
    }
}

void replay()
{
    Graph a;
    T q = a.f(128, 2, 4);
    T out = ggml_gated_delta_net_ext(a.ctx, q, a.f(128, 2, 4), a.f(128, 2, 4), a.f(1, 2, 4),
        a.f(1, 2, 4), a.f(128, 128, 2), a.f(128, 2, 3), a.f(128, 2, 3), a.f(1, 2, 6), a.ids(1), true);
    T state = ggml_view_1d(a.ctx, out, 128 * 128 * 2, ggml_nbytes(q));
    T write = a.add(ggml_cpy(a.ctx, state, a.f(128 * 128 * 2)));
    // The scores stay in the original output. Only the state moves.
    a.add(ggml_view_1d(a.ctx, out, ggml_nelements(q), 0));
    a.check("replay128_direct", gdn_replay_direct, q, write, q->ne[0], state);
}
#endif
#ifndef TEST_AGX_GPU
// Request the actual dispatch with fusion disabled. A silently ignored
// opt-in must fail the positive control even when the ordinary kernel works.
void dense_kernels(bool enabled)
{
    auto project = [enabled](ggml_type type, int k, int n, const char *ordinary,
                             const char *fast = nullptr, unsigned groups = 0) {
        Graph a;
        T weights = ggml_new_tensor_2d(a.ctx, type, k, n);
        a.add(ggml_mul_mat(a.ctx, weights, a.f(k)));
        auto &shaders = a.mem.owner->shaders;
        auto plan = a.plan(false);
        assert(plan.steps.size() == 1);
        if (enabled && fast) {
            assert(plan.steps[0].kernel == &shaders.at(fast));
            assert(plan.steps[0].args.groups[0] == groups);
            auto removed = shaders.extract(fast);
            plan = a.plan(false);
            shaders.insert(std::move(removed));
        }
        assert(plan.steps.size() == 1 && plan.steps[0].kernel == &shaders.at(ordinary));
    };
    project(GGML_TYPE_Q8_0, 4096, 2048, "mv_q8_0"); // Qwen4 boundary
#ifdef BA_AGX3
    project(GGML_TYPE_Q8_0, 4096, 6656, "mv_q8_0");
    project(GGML_TYPE_Q4_K, 6656, 512, "mv_q4_k");
#else
    project(GGML_TYPE_Q8_0, 4096, 6656, "mv_q8_0_r4_c1", "mv_q8_fast_r4", 832);
    project(GGML_TYPE_Q8_0, 6656, 512, "mv_q8_0_r2_c1", "mv_q8_fast_r2", 128);
    project(GGML_TYPE_Q4_K, 6656, 4096, "mv_q4_k_r4_c1", "mv_q4k_fast_r4", 512);
    project(GGML_TYPE_Q4_K, 6656, 512, "mv_q4_k_r2_c1", "mv_q4k_fast_r2", 128);
    project(GGML_TYPE_Q8_0, 4096, 2050, "mv_q8_0_r2_c1"); // incomplete output group
#endif
}
#endif
#if defined(BA_G15S) && !defined(TEST_AGX_GPU)
void check_g15s_pack(Device &device)
{
    for (unsigned f = 0; f < BA_FEATURE_COUNT; ++f)
        assert(!device.permits(static_cast<ba_feature>(f)));
    auto backend = create(buft.device, nullptr);
    ba_mapping mapping{};
    assert(backend && ba_async_enable(backend));
    assert(!ba_defer(backend, true) && !ba_staging_alloc(backend, PAGE_BYTES, &mapping));
    backend->iface.free(backend);

    // Encode every real shader in both layouts. No mock shader arithmetic.
    ba_args args{};
    for (auto &address : args.buffers)
        address = BA_BUFFERS_VA;
    for (int hal200 : {0, 1}) {
        const uint32_t *stream = ba_mock_g15_layout(hal200);
        for (const auto &entry : device.shaders) {
            const auto &k = entry.second;
            for (unsigned slot : {0u, (1u << BA_SLOT_BITS) - 1}) {
                args.groups[0] = 7;
                args.groups[1] = slot ? 1 : 3;
                args.groups[2] = slot ? 1 : 2;
                assert(!ba_begin(device.dev, slot));
                assert(ba_record_ex(device.dev, &k, &args, 0) < 0);
                assert(!ba_record(device.dev, &k, &args));
                const uint32_t *d = stream + slot * BA_LAUNCH_WORDS;
                const uint64_t va = BA_GRID_VA + slot * BA_USC_BYTES;
                const bool one_d = d[5] == 1 && d[6] == 1;
                const uint32_t expected = hal200 && one_d ? k.launch[0] & ~0xe0000u : k.launch[0];
                assert(d[0] == expected && d[2] == (uint32_t)(va >> 6));
                assert(d[3] == (hal200 ? 0x40000000u | (uint32_t)(va >> 40) : 0x40u));
                for (unsigned i = 0; i < 3; ++i)
                    assert(d[4 + i] == args.groups[i] * k.launch[7 + i]);
                assert(d[10] == 0x600215fe && d[11] == 0x40000000);
            }
        }
    }
    ba_reset(device.dev);
    printf("Checked %zu G15S kernels across both launch formats (mock GPU)\n", device.shaders.size());
}
#endif
} // namespace

int main(int argc, char **argv)
{
    assert(argc == 2);
    const std::string group = argv[1];
    const unsigned all = VF_ALL | VF2_ALL | VF3_ALL;
    if (group == "subset" || group == "qwen4") {
        assert(vf_mask() == (group == "subset" ? (VF_CHAIN | VF_ROUTER) : all));
        return 0;
    }
    setbuf(stdout, nullptr);
#ifndef TEST_AGX_GPU
    // Force a known match to stay separate even with the matcher requested.
    if (group == "chip-off") {
#ifdef BA_G15S
        ba_mock_chip(0x6030);
#elif defined(BA_G16)
        ba_mock_chip(0x6041);
#else
        ba_mock_chip(0x6001);
#endif
    }
#endif
    assert(registry());
    auto device = acquire();
    assert(device);
#ifndef TEST_AGX_GPU
    if (group == "dense-on" || group == "dense-off" || group == "chip-off") {
#ifdef BA_G13
        // The mock uses M1 Pro by default and M1 Max for chip-off.
        dense_kernels(group == "dense-on");
#else
        dense_kernels(false);
#endif
        if (group != "chip-off")
            return 0;
    }
#endif
    if (group == "chip-off" || group == "flag-off") {
#if defined(BA_G15S) && !defined(TEST_AGX_GPU)
        assert(vf_mask() == all);
        check_g15s_pack(*device);
#endif
        assert(!allow_fusions(device->dev));
        if (group == "chip-off")
            assert(!device->verify_mask);
        Graph a;
        a.add(ggml_mul(a.ctx, ggml_rms_norm(a.ctx, a.f(64, 1, 4), 1e-5f), a.f(64)));
        auto plan = a.plan(true);
        assert(plan.steps.size() == 2);
        assert(plan.steps[0].kernel != &device->shaders.at("vf_norm"));
        return 0;
    }
    assert(allow_fusions(device->dev) && device->verify_mask == vf_mask());
    if (group == "gate-off") {
        printf("testing separate projection with prefill_shared\n");
        shared(4, Projection::Separate);
        return 0;
    }
    inplace_reader();
    if (group == "3") {
        assert(vf_mask() == all);
        hc(4, true);
        norm(64, true);
        scale_silu(true);
    } else if (group == "2") {
        assert(vf_mask() == (VF_ALL | VF2_ALL));
        router(true);
        router_argsort_chained_view();
        chain(true);
        conv();
        copies();
        getrows();
        setrows();
        concat();
    } else {
        assert(group == "1" && vf_mask() == VF_ALL);
        chain(false);
        router(false);
        scale_silu(false);
        norm(64);
        uneven_thirds();
        radix_selection(2387);
        radix_selection(9998);
#ifndef BA_AGX3
        norm(2048);
        norm(3072);
#endif
        for (int n : {4, 256}) {
            hc(n, false);
            shared(n);
            sum8(n, true);
        }
        sum8(4, false);
        shared(4, Projection::Fused);
#ifndef BA_AGX3
        swiglu(true);
        swiglu(false);
        q8_pair();
        replay();
#endif
    }
}
