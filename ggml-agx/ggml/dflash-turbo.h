// SPDX-License-Identifier: MIT
// Opt-in DFlash2 / Muse speculative pipeline optimizations (GGML_AGX_DFLASH_TURBO=1).
// Included once by backend.cpp after dense-fuse.h.
//
// Fuses:
//   1. build_dflash2_conv() dynamic grouped causal depthwise conv (kernel_size=2):
//      - dflash2_conv       : full contiguous chain (attn_conv_in, 8 dispatches -> 1)
//      - dflash2_conv_prep  : Part A producing weight_all + tap0 (4 dispatches -> 1)
//      - dflash2_conv_apply : Part B applying tap0 + weight_all [+ residual ADD] (4..5 -> 1)
//   2. Batched QK-norm + RoPE (NORMAL or NEOX, head_dim=128, b=1..16):
//      - dflash_norm_rope_norm / dflash_norm_rope_neox (3 dispatches -> 1)
//   3. Batched post-norm + residual ADD + pre-norm (Muse verify K=6656, b=2..16):
//      - post_add_rms_mul_b (5 dispatches -> 1, writing both sum and scaled norm)
//
// Strictly opt-in via GGML_AGX_DFLASH_TURBO=1. Zero behavior change when unset.

#ifdef BA_G13

struct DtConvPartA {
    Tensor dyn = nullptr;        // [4*n_groups, T] contiguous F32
    Tensor base = nullptr;       // [H, 2, 2, 1] contiguous F32
    Tensor weight_all = nullptr; // [group_size, n_groups, 2, T] contiguous F32 (j+5)
    Tensor tap0 = nullptr;       // [group_size, n_groups, 1, T] contiguous F32 (j+7)
    Tensor tap0_2d = nullptr;    // [H, T] RESHAPE of tap0 (j+8)
    u32 hidden_size = 0;
    u32 n_tokens = 0;
    u32 group_size = 0;
    u32 n_groups = 0;
    u32 side = 0;
};

static bool dt_f32_contig(Tensor t)
{
    return t && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && ggml_nelements(t) <= UINT32_MAX;
}

static bool dt_unused_intermediate(const ggml_cgraph *g, int idx, int expected_uses = 1)
{
    Tensor t = g->nodes[idx];
    if (!t || (t->flags & GGML_TENSOR_FLAG_OUTPUT))
        return false;
    if (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE)
        return ggml_node_get_use_count(g, idx) == expected_uses;
    return ggml_node_has_n_uses(g, idx, expected_uses);
}

// Match Part A of build_dflash2_conv starting at j = CONT(coeffs_side):
//   j+0 CONT       coeff_all   [n_groups, 2, T]
//   j+1 RESHAPE                [1, n_groups, 2, T]
//   j+2 REPEAT                 [group_size, n_groups, 2, T]
//   j+3 VIEW       base_view   [H*2] (view_offs == side * base->nb[2])
//   j+4 RESHAPE    base_side   [group_size, n_groups, 2, 1]
//   j+5 ADD        weight_all  [group_size, n_groups, 2, T]
//   j+6 VIEW       tap0_view   [group_size, n_groups, 1, T] (view_offs == 0)
//   j+7 CONT       tap0        [group_size, n_groups, 1, T]
//   j+8 RESHAPE    tap0_2d     [H, T]
static bool dt_match_conv_part_a(const ggml_cgraph *g, int j, DtConvPartA &a, bool require_dead_outputs)
{
    if (!g->use_counts || !g->visited_hash_set.size || j + 8 >= g->n_nodes)
        return false;
    auto *n = g->nodes + j;
    if (n[0]->op != GGML_OP_CONT || n[1]->op != GGML_OP_RESHAPE || n[2]->op != GGML_OP_REPEAT ||
        n[3]->op != GGML_OP_VIEW || n[4]->op != GGML_OP_RESHAPE || n[5]->op != GGML_OP_ADD ||
        n[6]->op != GGML_OP_VIEW || n[7]->op != GGML_OP_CONT || n[8]->op != GGML_OP_RESHAPE)
        return false;
    for (int k : {0, 2, 5, 7})
        if (!(n[k]->flags & GGML_TENSOR_FLAG_COMPUTE))
            return false;

    Tensor coeffs_side = n[0]->src[0];
    if (!coeffs_side || coeffs_side->op != GGML_OP_VIEW || coeffs_side->type != GGML_TYPE_F32)
        return false;
    Tensor coeffs = coeffs_side->src[0];
    if (!coeffs || coeffs->op != GGML_OP_RESHAPE || coeffs->type != GGML_TYPE_F32 ||
        coeffs->view_offs != 0 || !ggml_is_contiguous(coeffs))
        return false;
    Tensor dyn = coeffs->src[0];
    if (!dt_f32_contig(dyn) || !ggml_is_matrix(dyn))
        return false;

    const int64_t n_groups = coeffs->ne[0];
    const int64_t kernel_size = coeffs->ne[1];
    const int64_t n_sides = coeffs->ne[2];
    const int64_t n_tokens = coeffs->ne[3];
    if (kernel_size != 2 || n_sides != 2 || n_groups <= 0 || n_tokens < 2 ||
        dyn->ne[0] != 4 * n_groups || dyn->ne[1] != n_tokens)
        return false;

    u32 side = 0;
    if (coeffs_side->view_offs == 0)
        side = 0;
    else if (coeffs_side->view_offs == coeffs->nb[2])
        side = 1;
    else
        return false;
    if (coeffs_side->ne[0] != n_groups || coeffs_side->ne[1] != 2 || coeffs_side->ne[2] != n_tokens ||
        coeffs_side->ne[3] != 1 || coeffs_side->nb[0] != 4 || coeffs_side->nb[1] != coeffs->nb[1] ||
        coeffs_side->nb[2] != coeffs->nb[3])
        return false;

    const int64_t group_size = n[2]->ne[0];
    const int64_t hidden_size = group_size * n_groups;
    if (group_size <= 0 || hidden_size > (1 << 20))
        return false;

    Tensor base = n[3]->src[0];
    if (!dt_f32_contig(base) || base->ne[0] != hidden_size || base->ne[1] != 2 || base->ne[2] != 2 ||
        base->ne[3] != 1 || n[3]->view_offs != size_t(side) * base->nb[2] ||
        n[3]->ne[0] != hidden_size * 2 || n[3]->ne[1] != 1 || n[3]->ne[2] != 1 || n[3]->ne[3] != 1)
        return false;

    if (n[1]->src[0] != n[0] || n[2]->src[0] != n[1] || n[4]->src[0] != n[3] ||
        n[5]->src[0] != n[2] || n[5]->src[1] != n[4] || n[5]->src[2] ||
        n[6]->src[0] != n[5] || n[7]->src[0] != n[6] || n[8]->src[0] != n[7])
        return false;

    if (!dt_f32_contig(n[0]) || !dt_f32_contig(n[1]) || !dt_f32_contig(n[2]) || !dt_f32_contig(n[3]) ||
        !dt_f32_contig(n[4]) || !dt_f32_contig(n[5]) || !dt_f32_contig(n[7]) || !dt_f32_contig(n[8]) ||
        n[1]->view_offs || n[4]->view_offs != n[3]->view_offs || n[6]->view_offs || n[8]->view_offs)
        return false;
    if (n[0]->ne[0] != n_groups || n[0]->ne[1] != 2 || n[0]->ne[2] != n_tokens || n[0]->ne[3] != 1 ||
        n[1]->ne[0] != 1 || n[1]->ne[1] != n_groups || n[1]->ne[2] != 2 || n[1]->ne[3] != n_tokens ||
        n[1]->nb[0] != 4 || n[1]->nb[1] != 4 ||
        n[1]->nb[2] != size_t(n_groups) * 4 || n[1]->nb[3] != size_t(n_groups) * 8 ||
        n[2]->ne[1] != n_groups || n[2]->ne[2] != 2 || n[2]->ne[3] != n_tokens ||
        n[3]->nb[0] != 4 ||
        n[4]->ne[0] != group_size || n[4]->ne[1] != n_groups || n[4]->ne[2] != 2 || n[4]->ne[3] != 1 ||
        n[4]->nb[0] != 4 || n[4]->nb[1] != size_t(group_size) * 4 ||
        n[4]->nb[2] != size_t(hidden_size) * 4 || n[4]->nb[3] != size_t(hidden_size) * 8 ||
        n[5]->ne[0] != group_size || n[5]->ne[1] != n_groups || n[5]->ne[2] != 2 || n[5]->ne[3] != n_tokens ||
        n[6]->type != GGML_TYPE_F32 ||
        n[6]->ne[0] != group_size || n[6]->ne[1] != n_groups || n[6]->ne[2] != 1 || n[6]->ne[3] != n_tokens ||
        n[6]->nb[0] != 4 || n[6]->nb[1] != n[5]->nb[1] || n[6]->nb[2] != n[5]->nb[2] || n[6]->nb[3] != n[5]->nb[3] ||
        n[7]->ne[0] != group_size || n[7]->ne[1] != n_groups || n[7]->ne[2] != 1 || n[7]->ne[3] != n_tokens ||
        n[8]->ne[0] != hidden_size || n[8]->ne[1] != n_tokens || n[8]->ne[2] != 1 || n[8]->ne[3] != 1)
        return false;

    // Intermediates j+0..j+4 and j+6 are never written when fused.
    for (int k : {0, 1, 2, 3, 4, 6})
        if (!dt_unused_intermediate(g, j + k, 1))
            return false;
    if (require_dead_outputs) {
        // Full fusion skips writing weight_all (used only by tap0 view + tap1 view) and tap0.
        if (!dt_unused_intermediate(g, j + 5, 2) || !dt_unused_intermediate(g, j + 7, 1) ||
            !dt_unused_intermediate(g, j + 8, 1))
            return false;
    }

    a = {dyn, base, n[5], n[7], n[8], u32(hidden_size), u32(n_tokens), u32(group_size), u32(n_groups), side};
    return true;
}

struct DtConvPartB {
    Tensor hidden = nullptr;     // [H, T] contiguous F32
    Tensor weight_all = nullptr; // [group_size, n_groups, 2, T] contiguous F32
    Tensor tap0 = nullptr;       // [group_size, n_groups, 1, T] contiguous F32
    Tensor skip = nullptr;       // optional residual [H, T] contiguous F32
    Tensor dst = nullptr;        // [H, T] contiguous F32
    u32 hidden_size = 0;
    u32 n_tokens = 0;
    u32 block_size = 0;
    int last = 0;                // index of final consumed node (conv ADD or residual ADD)
};

// Match Part B of build_dflash2_conv starting at m = MUL(tap0_2d, values0):
//   m+0 MUL     term0     [H, T] = tap0_2d * values0
//   m+1 VIEW    tap1_view [group_size, n_groups, 1, T] (view_offs == weight_all->nb[2])
//   m+2 CONT    tap1      [group_size, n_groups, 1, T]
//   m+3 RESHAPE tap1_2d   [H, T]
//   m+4 VIEW    previous  [H, block_size - 1, n_blocks] (src == blocks, view_offs == 0)
//   m+5 PAD     padded    [H, block_size, n_blocks] (lp1 == 1, all other pads 0)
//   m+6 RESHAPE values1   [H, T]
//   m+7 MUL     term1     [H, T] = tap1_2d * values1
//   m+8 ADD     conv_out  [H, T] = term0 + term1
//   m+9 (opt) ADD res_out [H, T] = conv_out + skip (only when conv_out has 1 use)
static bool dt_match_conv_part_b(const ggml_cgraph *g, int m, DtConvPartB &b, bool allow_skip)
{
    if (!g->use_counts || !g->visited_hash_set.size || m + 8 >= g->n_nodes)
        return false;
    auto *n = g->nodes + m;
    if (n[0]->op != GGML_OP_MUL || n[1]->op != GGML_OP_VIEW || n[2]->op != GGML_OP_CONT ||
        n[3]->op != GGML_OP_RESHAPE || n[4]->op != GGML_OP_VIEW || n[5]->op != GGML_OP_PAD ||
        n[6]->op != GGML_OP_RESHAPE || n[7]->op != GGML_OP_MUL || n[8]->op != GGML_OP_ADD)
        return false;
    for (int k : {0, 2, 5, 7, 8})
        if (!(n[k]->flags & GGML_TENSOR_FLAG_COMPUTE))
            return false;

    // Identify tap0_2d and values0 (either operand order on MUL).
    Tensor tap0_2d = n[0]->src[0], values0 = n[0]->src[1];
    if (!tap0_2d || !values0 || n[0]->src[2])
        return false;
    if (tap0_2d->op != GGML_OP_RESHAPE || !tap0_2d->src[0] || tap0_2d->src[0]->op != GGML_OP_CONT)
        std::swap(tap0_2d, values0);
    if (tap0_2d->op != GGML_OP_RESHAPE || tap0_2d->view_offs != 0 ||
        !tap0_2d->src[0] || tap0_2d->src[0]->op != GGML_OP_CONT)
        return false;
    Tensor tap0 = tap0_2d->src[0];
    Tensor tap0_view = tap0->src[0];
    if (!tap0_view || tap0_view->op != GGML_OP_VIEW || tap0_view->view_offs != 0)
        return false;
    Tensor weight_all = tap0_view->src[0];
    if (!dt_f32_contig(weight_all) || !dt_f32_contig(tap0) || weight_all->ne[2] != 2)
        return false;

    const int64_t group_size = weight_all->ne[0];
    const int64_t n_groups = weight_all->ne[1];
    const int64_t n_tokens = weight_all->ne[3];
    const int64_t hidden_size = group_size * n_groups;
    if (group_size <= 0 || n_groups <= 0 || n_tokens < 2 ||
        tap0->ne[0] != group_size || tap0->ne[1] != n_groups || tap0->ne[2] != 1 || tap0->ne[3] != n_tokens ||
        !dt_f32_contig(tap0_2d) || tap0_2d->ne[0] != hidden_size || tap0_2d->ne[1] != n_tokens ||
        tap0_2d->ne[2] != 1 || tap0_2d->ne[3] != 1)
        return false;

    // values0 = RESHAPE(blocks), blocks = RESHAPE(hidden).
    if (values0->op != GGML_OP_RESHAPE || values0->view_offs != 0 || !values0->src[0] ||
        !dt_f32_contig(values0) || values0->ne[0] != hidden_size || values0->ne[1] != n_tokens ||
        values0->ne[2] != 1 || values0->ne[3] != 1)
        return false;
    Tensor blocks = values0->src[0];
    if (blocks->op != GGML_OP_RESHAPE || blocks->view_offs != 0 || !blocks->src[0] || !dt_f32_contig(blocks))
        return false;
    Tensor hidden = blocks->src[0];
    if (!dt_f32_contig(hidden) || hidden->ne[0] != hidden_size || hidden->ne[1] != n_tokens ||
        !ggml_is_matrix(hidden))
        return false;

    const int64_t block_size = blocks->ne[1];
    const int64_t n_blocks = blocks->ne[2];
    if (blocks->ne[0] != hidden_size || block_size < 2 || n_blocks < 1 ||
        blocks->ne[3] != 1 || block_size * n_blocks != n_tokens)
        return false;

    // Check tap1 path (m+1..m+3).
    if (n[1]->src[0] != weight_all || n[1]->type != GGML_TYPE_F32 || n[1]->view_offs != weight_all->nb[2] ||
        n[1]->ne[0] != group_size || n[1]->ne[1] != n_groups || n[1]->ne[2] != 1 || n[1]->ne[3] != n_tokens ||
        n[1]->nb[0] != 4 || n[1]->nb[1] != weight_all->nb[1] || n[1]->nb[2] != weight_all->nb[2] ||
        n[1]->nb[3] != weight_all->nb[3] ||
        n[2]->src[0] != n[1] || !dt_f32_contig(n[2]) ||
        n[2]->ne[0] != group_size || n[2]->ne[1] != n_groups || n[2]->ne[2] != 1 || n[2]->ne[3] != n_tokens ||
        n[3]->src[0] != n[2] || n[3]->view_offs != 0 || !dt_f32_contig(n[3]) ||
        n[3]->ne[0] != hidden_size || n[3]->ne[1] != n_tokens || n[3]->ne[2] != 1 || n[3]->ne[3] != 1)
        return false;

    // Check shifted-block PAD path (m+4..m+6).
    if (n[4]->src[0] != blocks || n[4]->type != GGML_TYPE_F32 || n[4]->view_offs != 0 ||
        n[4]->ne[0] != hidden_size || n[4]->ne[1] != block_size - 1 || n[4]->ne[2] != n_blocks || n[4]->ne[3] != 1 ||
        n[4]->nb[0] != 4 || n[4]->nb[1] != blocks->nb[1] || n[4]->nb[2] != blocks->nb[2] ||
        n[5]->src[0] != n[4] || !dt_f32_contig(n[5]) ||
        n[5]->ne[0] != hidden_size || n[5]->ne[1] != block_size || n[5]->ne[2] != n_blocks || n[5]->ne[3] != 1 ||
        n[5]->op_params[0] != 0 || n[5]->op_params[1] != 0 || n[5]->op_params[2] != 1 ||
        n[5]->op_params[3] != 0 || n[5]->op_params[4] != 0 || n[5]->op_params[5] != 0 ||
        n[5]->op_params[6] != 0 || n[5]->op_params[7] != 0 || n[5]->op_params[8] != 0 ||
        n[6]->src[0] != n[5] || n[6]->view_offs != 0 || !dt_f32_contig(n[6]) ||
        n[6]->ne[0] != hidden_size || n[6]->ne[1] != n_tokens || n[6]->ne[2] != 1 || n[6]->ne[3] != 1)
        return false;

    // Check term1 MUL (m+7) and conv ADD (m+8).
    const bool m7_ok = !n[7]->src[2] &&
                       ((n[7]->src[0] == n[3] && n[7]->src[1] == n[6]) ||
                        (n[7]->src[0] == n[6] && n[7]->src[1] == n[3]));
    const bool m8_ok = !n[8]->src[2] &&
                       ((n[8]->src[0] == n[0] && n[8]->src[1] == n[7]) ||
                        (n[8]->src[0] == n[7] && n[8]->src[1] == n[0]));
    if (!m7_ok || !m8_ok || !dt_f32_contig(n[0]) || !dt_f32_contig(n[7]) || !dt_f32_contig(n[8]) ||
        n[8]->ne[0] != hidden_size || n[8]->ne[1] != n_tokens || !ggml_is_matrix(n[8]) ||
        !ggml_are_same_shape(n[0], n[8]) || !ggml_are_same_shape(n[7], n[8]))
        return false;

    for (int k = 0; k < 8; ++k)
        if (!dt_unused_intermediate(g, m + k, 1))
            return false;

    Tensor dst = n[8];
    Tensor skip = nullptr;
    int last = m + 8;

    // Optional residual ADD immediately following conv_out.
    if (allow_skip && m + 9 < g->n_nodes && dt_unused_intermediate(g, m + 8, 1)) {
        Tensor res = g->nodes[m + 9];
        if (res->op == GGML_OP_ADD && (res->flags & GGML_TENSOR_FLAG_COMPUTE) && !res->src[2] &&
            dt_f32_contig(res) && ggml_are_same_shape(res, n[8])) {
            Tensor other = res->src[0] == n[8] ? res->src[1] : (res->src[1] == n[8] ? res->src[0] : nullptr);
            if (other && dt_f32_contig(other) && ggml_are_same_shape(other, n[8])) {
                skip = other;
                dst = res;
                last = m + 9;
            }
        }
    }

    b = {hidden, weight_all, tap0, skip, dst, u32(hidden_size), u32(n_tokens), u32(block_size), last};
    return true;
}

static bool dt_conv_full_or_prep(Plan &p, const ggml_cgraph *g, int &j)
{
    if (g->nodes[j]->op != GGML_OP_CONT)
        return false;
    // Try full contiguous fusion first (Part A followed by 0..2 no-op RESHAPEs + Part B).
    if (p.dev->shaders.count("dflash2_conv")) {
        DtConvPartA a{};
        if (dt_match_conv_part_a(g, j, a, true)) {
            int m = j + 9;
            while (m < g->n_nodes && g->nodes[m]->op == GGML_OP_RESHAPE)
                ++m;
            DtConvPartB b{};
            if (dt_match_conv_part_b(g, m, b, false) && b.weight_all == a.weight_all && b.tap0 == a.tap0 &&
                b.hidden_size == a.hidden_size && b.n_tokens == a.n_tokens &&
                safe_output(p, b.dst, b.hidden) && safe_output(p, b.dst, a.dyn) && safe_output(p, b.dst, a.base)) {
                const u32 total = a.hidden_size * a.n_tokens;
                ba_args args = {{p.addr(b.hidden), p.addr(a.dyn), p.addr(a.base), p.addr(b.dst)},
                                {a.hidden_size, a.n_tokens, b.block_size, a.group_size, a.n_groups, a.side, 0u, 0u},
                                {ceildiv(total, 64u), 1u, 1u}, 0};
                if (p.emit("dflash2_conv", args)) {
                    j = b.last;
                    return true;
                }
            }
        }
    }
    // Otherwise emit Part A (dflash2_conv_prep), writing both weight_all and tap0.
    if (p.dev->shaders.count("dflash2_conv_prep")) {
        DtConvPartA a{};
        if (dt_match_conv_part_a(g, j, a, false) &&
            safe_output(p, a.weight_all, a.dyn) && safe_output(p, a.weight_all, a.base) &&
            safe_output(p, a.tap0, a.dyn) && safe_output(p, a.tap0, a.base) &&
            safe_output(p, a.weight_all, a.tap0)) {
            const u32 total = a.hidden_size * a.n_tokens;
            ba_args args = {{p.addr(a.dyn), p.addr(a.base), p.addr(a.weight_all), p.addr(a.tap0)},
                            {a.hidden_size, a.n_tokens, a.n_tokens, a.group_size, a.n_groups, a.side, 0u, 0u},
                            {ceildiv(total, 64u), 1u, 1u}, 0};
            if (p.emit("dflash2_conv_prep", args)) {
                j = j + 8;
                return true;
            }
        }
    }
    return false;
}

static bool dt_conv_apply(Plan &p, const ggml_cgraph *g, int &j)
{
    if (g->nodes[j]->op != GGML_OP_MUL || !p.dev->shaders.count("dflash2_conv_apply"))
        return false;
    DtConvPartB b{};
    if (!dt_match_conv_part_b(g, j, b, true))
        return false;
    if (!safe_output(p, b.dst, b.hidden) || !safe_output(p, b.dst, b.tap0, true) ||
        !safe_output(p, b.dst, b.weight_all) || (b.skip && !safe_output(p, b.dst, b.skip, true)))
        return false;
    const u32 total = b.hidden_size * b.n_tokens;
    const u64 skip_va = b.skip ? p.addr(b.skip) : p.addr(b.tap0);
    ba_args args = {{p.addr(b.hidden), p.addr(b.tap0), p.addr(b.weight_all), skip_va, p.addr(b.dst)},
                    {b.hidden_size, b.n_tokens, b.block_size, 1u, 1u, 0u, b.skip ? 1u : 0u, 0u},
                    {ceildiv(total, 64u), 1u, 1u}, 0};
    if (!p.emit("dflash2_conv_apply", args))
        return false;
    j = b.last;
    return true;
}

// Fused RMS_NORM + MUL(gain) + ROPE (NORMAL or NEOX) for head_dim == 128, b = 1..16.
static bool dt_norm_rope(Plan &p, const ggml_cgraph *g, int &j)
{
    if (!g->use_counts || !g->visited_hash_set.size || j + 2 >= g->n_nodes ||
        !ggml_can_fuse(g, j, {GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE}))
        return false;
    Tensor norm = g->nodes[j], mul = g->nodes[j + 1], rope = g->nodes[j + 2];
    Tensor x = norm->src[0], gain = mul->src[1], pos = rope->src[1], ff = rope->src[2];
    if (!x || !gain || !pos || norm->src[1] || mul->src[0] != norm || mul->src[2] || rope->src[0] != mul)
        return false;
    if (!dt_f32_contig(x) || !dt_f32_contig(norm) || !dt_f32_contig(mul) || !dt_f32_contig(rope) ||
        !df_vector(gain, 128) || x->ne[0] != 128 || x->ne[1] < 1 || x->ne[1] > 1024 ||
        x->ne[2] < 1 || x->ne[2] > 16 || x->ne[3] != 1 ||
        !ggml_are_same_shape(norm, x) || !ggml_are_same_shape(mul, x) || !ggml_are_same_shape(rope, x))
        return false;
    if (pos->type != GGML_TYPE_I32 || !ggml_is_contiguous(pos) || ggml_nelements(pos) != x->ne[2])
        return false;
    const auto *op = rope->op_params;
    const int nd = op[1], mode = op[2];
    const bool is_norm = mode == GGML_ROPE_TYPE_NORMAL;
    const bool is_neox = mode == GGML_ROPE_TYPE_NEOX;
    if ((!is_norm && !is_neox) || op[15] != 0 || nd <= 0 || nd > 128 || nd % 2)
        return false;
    if (is_neox && nd != 128 && nd != 64)
        return false;
    if (ff && (!dt_f32_contig(ff) || ggml_nelements(ff) != nd / 2))
        return false;
    const char *kname = is_neox ? "dflash_norm_rope_neox" : "dflash_norm_rope_norm";
    if (!p.dev->shaders.count(kname))
        return false;
    if (!safe_output(p, rope, x, true) || !safe_output(p, rope, gain) || !safe_output(p, rope, pos) ||
        (ff && !safe_output(p, rope, ff)))
        return false;

    float corr[2] = {};
    if (param(rope, 7) != 0.f)
        ggml_rope_yarn_corr_dims(nd, op[4], param(rope, 5), param(rope, 9), param(rope, 10),
                                 ggml_rope_get_truncate(rope), corr);

    const u32 n_head = u32(x->ne[1]);
    const u32 n_tok = u32(x->ne[2]);
    ba_args args = {{p.addr(x), p.addr(gain), p.addr(pos), ff ? p.addr(ff) : p.addr(gain), p.addr(rope)},
                    {n_head, u32(norm->op_params[0]), u32(nd), u32(op[6]), u32(op[7]), u32(op[8]),
                     bits(corr[0]), bits(corr[1]), bits(powf(param(rope, 5), -2.f / nd)), ff ? 1u : 0u, 0u},
                    {n_head * n_tok, 1u, 1u}, 0};
    if (!p.emit(kname, args))
        return false;
    j += 2;
    return true;
}

// Batched post-norm + residual ADD + pre-norm (Muse verify K=6656, b=2..16):
//   j+0 RMS_NORM(x) -> j+1 MUL(pw) -> j+2 ADD(skip) [= sum] -> j+3 RMS_NORM(sum) -> j+4 MUL(w) [= dst]
// Writes BOTH `sum` (preserving residual + tapped layer inputs) and `dst`.
static bool dt_post_add_rms_mul(Plan &p, const ggml_cgraph *g, int &j)
{
    if (!g->use_counts || !g->visited_hash_set.size || j + 4 >= g->n_nodes ||
        !p.dev->shaders.count("post_add_rms_mul_b"))
        return false;
    if (!ggml_can_fuse(g, j, {GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD}) ||
        !ggml_can_fuse(g, j + 3, {GGML_OP_RMS_NORM, GGML_OP_MUL}))
        return false;
    Tensor pnorm = g->nodes[j], pmul = g->nodes[j + 1], sum = g->nodes[j + 2];
    Tensor norm = g->nodes[j + 3], dst = g->nodes[j + 4];
    Tensor x = pnorm->src[0], pw = pmul->src[1], w = dst->src[1];
    Tensor skip = sum->src[0] == pmul ? sum->src[1] : (sum->src[1] == pmul ? sum->src[0] : nullptr);
    if (!x || !pw || !skip || !w || pnorm->src[1] || pmul->src[0] != pnorm || pmul->src[2] ||
        sum->src[2] || norm->src[0] != sum || norm->src[1] || dst->src[0] != norm || dst->src[2])
        return false;
    if (!vf_computed(sum) || !vf_computed(norm) || !vf_computed(dst))
        return false;
    const int64_t k = sum->ne[0], tokens = sum->ne[1];
    if (k != 6656 || tokens < 2 || tokens > 16 || !ggml_is_matrix(sum) ||
        !df_vector(pw, k) || !df_vector(w, k))
        return false;
    for (Tensor t : {x, pnorm, pmul, skip, sum, norm, dst})
        if (!dt_f32_contig(t) || !ggml_are_same_shape(t, sum))
            return false;
    if (!safe_output(p, sum, dst, ggml_node_has_n_uses(g, j + 2, 1)))
        return false;
    for (Tensor out : {sum, dst})
        if (!safe_output(p, out, x, true) || !safe_output(p, out, skip, true) ||
            !safe_output(p, out, w) || !safe_output(p, out, pw))
            return false;
    ba_args args = {{p.addr(x), p.addr(skip), p.addr(w), p.addr(sum), p.addr(dst), p.addr(pw)},
                    {u32(k), u32(norm->op_params[0]), u32(pnorm->op_params[0]), 0u},
                    {u32(tokens), 1u, 1u}, 0};
    if (!p.emit("post_add_rms_mul_b", args))
        return false;
    j += 4;
    return true;
}

static bool dflash_turbo_fuse(Plan &p, const ggml_cgraph *g, int &j)
{
    if (!dflash_turbo_enabled())
        return false;
    const ggml_op op = g->nodes[j]->op;
    if (op == GGML_OP_CONT && dt_conv_full_or_prep(p, g, j))
        return true;
    if (op == GGML_OP_MUL && dt_conv_apply(p, g, j))
        return true;
    if (op == GGML_OP_RMS_NORM) {
        if (dt_post_add_rms_mul(p, g, j))
            return true;
        if (dt_norm_rope(p, g, j))
            return true;
    }
    return false;
}

#else
static bool dflash_turbo_fuse(Plan &, const ggml_cgraph *, int &) { return false; }
#endif
