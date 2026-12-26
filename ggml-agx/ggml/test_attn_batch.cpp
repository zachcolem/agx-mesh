// SPDX-License-Identifier: MIT
// Exhaustive CPU numerical verification of attn_batch.comp (via attn_batch_emu.h executing the
// literal GLSL kernel body attn_batch_body.glsl) against an exact FP64 FlashAttention reference.
// Build with: c++ -std=c++17 -O2 -Wall -Wextra -Werror -ffp-contract=off test_attn_batch.cpp -o test_attn_batch
#include "attn_batch_emu.h"

#define ATTN_BATCH_KERNEL attn128_batch8
#define BN 8
#include "attn_batch_emu.h"

#define ATTN_BATCH_KERNEL split128_batch8
#define BN 8
#define SPLIT 1
#include "attn_batch_emu.h"

#define ATTN_BATCH_KERNEL attn128_batch8_g
#define BN 8
#define GATE 1
#include "attn_batch_emu.h"

#define ATTN_BATCH_KERNEL attn128_batch
#define BN 16
#include "attn_batch_emu.h"

#define ATTN_BATCH_KERNEL split128_batch
#define BN 16
#define SPLIT 1
#include "attn_batch_emu.h"

#define ATTN_BATCH_KERNEL attn128_batch_g
#define BN 16
#define GATE 1
#include "attn_batch_emu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {
using u16 = uint16_t;
using u32 = uint32_t;
using attn_batch_emu::f16_to_f32;
using attn_batch_emu::f32_to_f16;

constexpr u32 HEAD = 128;
constexpr double REL_LIMIT = 1e-5;

struct Rng {
    u32 s;
    u32 next()
    {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        return s;
    }
    float unit() { return float(next() >> 8) * 0x1p-24f; }
    float normal() { return (unit() + unit() + unit() + unit() - 2.0f) * 1.7320508f; }
};

enum MaskKind {
    MASK_NONE,
    MASK_CAUSAL,
    MASK_SWA,
    MASK_DFLASH_BLOCK,
    MASK_DFLASH_TREE,
    MASK_RANDOM_BIAS,
    MASK_ALL_HIDDEN,
    MASK_PER_HEAD,
};

struct Case {
    std::string name;
    u32 b, L, H_q, H_kv, seq;
    MaskKind mask_kind;
    u32 mn_x;          // mask stride (>= L; tests both exact and padded)
    u32 parts;         // 1 = non-split, >=2 = split + merge128
    bool gated;
    bool poison;       // put NaN, +-Inf, +-65504 in hidden KV rows
    float q_scale_mag; // test normal scale & extreme logits
    float k_scale_mag;
    bool permuted_q;   // true: ggml layout [128, b, H_q, seq] with qs.y = 128*H_q, qs.z = 128
};

// Exact FP64 reference over FP32 Q and FP16 K/V/Mask (exact IEEE f16->f64 values).
static void ref_fp64(const Case &c, const std::vector<float> &Q, const std::vector<u16> &K,
                     const std::vector<u16> &V, const std::vector<u16> &M, const std::vector<float> &G,
                     const attn_batch_emu::uvec4 &qs, const attn_batch_emu::uvec4 &ks,
                     const attn_batch_emu::uvec4 &vs, const attn_batch_emu::uvec4 &mn,
                     float scale, std::vector<double> &out)
{
    const u32 G_ratio = c.H_q / c.H_kv;
    const u32 rows = c.H_q * c.b * c.seq;
    out.assign(size_t(rows) * HEAD, 0.0);
    for (u32 s = 0; s < c.seq; ++s) {
        for (u32 t = 0; t < c.b; ++t) {
            for (u32 h = 0; h < c.H_q; ++h) {
                const u32 hk = h / G_ratio;
                const u32 qi = t * qs.y + h * qs.z + s * qs.w;
                const u32 ki = hk * ks.z + s * ks.w;
                const u32 vi = hk * vs.z + s * vs.w;
                const u32 mi = mn.x * (t + mn.y * (h % mn.z + mn.z * (s % mn.w)));
                const u32 row = h + c.H_q * (t + c.b * s);

                std::vector<double> scores(c.L, -INFINITY);
                double peak = -INFINITY;
                for (u32 i = 0; i < c.L; ++i) {
                    const double bias = (c.mask_kind != MASK_NONE) ? double(f16_to_f32(M[mi + i])) : 0.0;
                    if (std::isinf(bias) && bias < 0.0)
                        continue;
                    double dot = 0.0;
                    for (u32 d = 0; d < HEAD; ++d)
                        dot += double(Q[qi + d]) * double(f16_to_f32(K[ki + i * ks.y + d]));
                    const double sc = dot * double(scale) + bias;
                    scores[i] = sc;
                    if (sc > peak)
                        peak = sc;
                }
                double acc[HEAD] = {};
                double sum = 0.0;
                if (std::isfinite(peak) || peak > 0.0) {
                    for (u32 i = 0; i < c.L; ++i) {
                        if (std::isinf(scores[i]) && scores[i] < 0.0)
                            continue;
                        const double w = std::exp(scores[i] - peak);
                        sum += w;
                        for (u32 d = 0; d < HEAD; ++d)
                            acc[d] += w * double(f16_to_f32(V[vi + i * vs.y + d]));
                    }
                }
                for (u32 d = 0; d < HEAD; ++d) {
                    double y = sum > 0.0 ? acc[d] / sum : 0.0;
                    if (c.gated) {
                        const double g = 1.0 / (1.0 + std::exp(-double(G[size_t(row) * HEAD + d])));
                        y *= g;
                    }
                    out[size_t(row) * HEAD + d] = y;
                }
            }
        }
    }
}

static double rel_l2(const std::vector<float> &got, const std::vector<double> &ref, double &max_abs)
{
    double diff = 0.0, norm = 0.0;
    max_abs = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i]))
            return INFINITY;
        const double d = double(got[i]) - ref[i];
        max_abs = std::max(max_abs, std::fabs(d));
        diff += d * d;
        norm += ref[i] * ref[i];
    }
    return norm > 0.0 ? std::sqrt(diff / norm) : (diff > 0.0 ? INFINITY : 0.0);
}

static double worst_rel = 0.0;
static int total_checks = 0;

static void run_case(const Case &c, u32 seed)
{
    Rng r{seed};
    const u32 G_ratio = c.H_q / c.H_kv;
    const u32 rows = c.H_q * c.b * c.seq;
    const float scale = 1.0f / std::sqrt(float(HEAD));

    // Layout: permuted_q mimics ggml permute(0,2,1,3): [128, b, H_q, seq] with qs.y = 128*H_q, qs.z = 128
    attn_batch_emu::uvec4 qn = {HEAD, c.b, c.H_q, c.seq};
    attn_batch_emu::uvec4 qs = c.permuted_q
        ? attn_batch_emu::uvec4{1, HEAD * c.H_q, HEAD, HEAD * c.H_q * c.b}
        : attn_batch_emu::uvec4{1, HEAD, HEAD * c.b, HEAD * c.b * c.H_q};
    attn_batch_emu::uvec4 kn = {HEAD, c.L, c.H_kv, c.seq};
    attn_batch_emu::uvec4 ks = {1, HEAD * c.H_kv, HEAD, HEAD * c.H_kv * c.L};
    attn_batch_emu::uvec4 vs = ks;
    const u32 mn_z = (c.mask_kind == MASK_PER_HEAD) ? c.H_q : 1u;
    const u32 mn_w = (c.mask_kind == MASK_PER_HEAD && c.seq > 1) ? c.seq : 1u;
    attn_batch_emu::uvec4 mn = {c.mn_x, c.b, mn_z, mn_w};

    std::vector<float> Q(size_t(HEAD) * c.b * c.H_q * c.seq);
    for (float &x : Q)
        x = r.normal() * c.q_scale_mag;

    std::vector<u16> M(size_t(mn.x) * mn.y * mn.z * mn.w, 0u);
    std::vector<bool> key_ever_vis(size_t(c.L) * c.seq, false);
    const u16 h_ninf = 0xfc00u;

    for (u32 s = 0; s < mn.w; ++s) {
        for (u32 h = 0; h < mn.z; ++h) {
            for (u32 t = 0; t < c.b; ++t) {
                const u32 mi = mn.x * (t + mn.y * (h + mn.z * s));
                const u32 active_end = c.L > c.b + 16 ? (c.L - 13) : c.L;
                for (u32 i = 0; i < mn.x; ++i) {
                    u16 val = h_ninf;
                    if (i < c.L) {
                        switch (c.mask_kind) {
                        case MASK_NONE:
                            val = 0u;
                            break;
                        case MASK_CAUSAL: {
                            // Tokens sit at positions [active_end - b .. active_end - 1], padded tail masked.
                            const u32 pos = active_end > c.b ? (active_end - c.b + t) : t;
                            val = (i <= pos) ? 0u : h_ninf;
                            break;
                        }
                        case MASK_SWA: {
                            // Sliding window of 64 ending at pos (both prefix & suffix masked!)
                            const u32 pos = active_end > c.b ? (active_end - c.b + t) : t;
                            const u32 win = std::min(c.L, 64u);
                            const u32 lo_w = pos + 1 > win ? pos + 1 - win : 0u;
                            val = (i >= lo_w && i <= pos) ? 0u : h_ninf;
                            break;
                        }
                        case MASK_DFLASH_BLOCK: {
                            // Non-causal DFlash draft: all b tokens attend to [0 .. prefix + b - 1]
                            const u32 vis_end = std::min(c.L, active_end);
                            val = (i < vis_end) ? 0u : h_ninf;
                            break;
                        }
                        case MASK_DFLASH_TREE: {
                            // Speculative tree mask: prefix [0..pfx-1] visible + arbitrary tree ancestors in last b
                            const u32 pfx = active_end > c.b ? active_end - c.b : 0u;
                            if (i < pfx) {
                                val = 0u;
                            } else if (i < pfx + c.b) {
                                const u32 dt = i - pfx;
                                // Binary-tree ancestor relation: dt == 0 (root), dt == t, or dt == (t-1)/2
                                const bool anc = (dt == 0u) || (dt == t) || (t > 0 && dt == (t - 1u) / 2u);
                                val = anc ? 0u : h_ninf;
                            }
                            break;
                        }
                        case MASK_RANDOM_BIAS: {
                            // Arbitrary finite F16 additive bias + ~35% masked entries
                            if ((r.next() % 100u) < 65u)
                                val = f32_to_f16(r.normal() * 1.5f);
                            break;
                        }
                        case MASK_ALL_HIDDEN:
                            // Row 0..b/2 completely hidden, remaining rows see a few keys
                            if (t >= c.b / 2u && (i % 7u == 0u))
                                val = 0u;
                            break;
                        case MASK_PER_HEAD: {
                            // Different mask per head and seq!
                            const u32 stride = 2u + (h % 5u);
                            if (((i + t + s) % stride) == 0u)
                                val = f32_to_f16(-0.25f * float((i + h) % 4u));
                            break;
                        }
                        }
                    }
                    M[mi + i] = val;
                    if (i < c.L && val != h_ninf) {
                        if (mn.w == 1u) {
                            for (u32 ss = 0; ss < c.seq; ++ss)
                                key_ever_vis[size_t(ss) * c.L + i] = true;
                        } else {
                            key_ever_vis[size_t(s) * c.L + i] = true;
                        }
                    }
                }
            }
        }
    }

    static const u16 bad_vals[] = {0x7e00u, 0x7c00u, 0xfc00u, 0x7bffu, 0xfbffu}; // NaN, +Inf, -Inf, +65504, -65504
    std::vector<u16> K(size_t(HEAD) * c.H_kv * c.L * c.seq);
    std::vector<u16> V(size_t(HEAD) * c.H_kv * c.L * c.seq);
    for (u32 s = 0; s < c.seq; ++s) {
        for (u32 i = 0; i < c.L; ++i) {
            const bool vis = (c.mask_kind == MASK_NONE) || key_ever_vis[size_t(s) * c.L + i];
            for (u32 hk = 0; hk < c.H_kv; ++hk) {
                const u32 base = hk * ks.z + s * ks.w + i * ks.y;
                for (u32 d = 0; d < HEAD; ++d) {
                    if (vis || !c.poison) {
                        K[base + d] = f32_to_f16(r.normal() * c.k_scale_mag);
                        V[base + d] = f32_to_f16(r.normal() * 0.5f);
                    } else {
                        K[base + d] = bad_vals[(i + d + hk) % 5u];
                        V[base + d] = bad_vals[(i + d + hk + 2u) % 5u];
                    }
                }
            }
        }
    }

    std::vector<float> Gate(size_t(rows) * HEAD, 0.0f);
    if (c.gated) {
        for (float &g : Gate)
            g = r.normal() * 2.0f;
    }

    std::vector<double> ref;
    ref_fp64(c, Q, K, V, M, Gate, qs, ks, vs, mn, scale, ref);

    auto run_variant = [&](const char *vname, void (*fn)()) {
        std::vector<float> D(size_t(rows) * HEAD, -999.0f);
        std::vector<float> Temp;
        if (c.parts > 1)
            Temp.assign(size_t(rows) * c.parts * (HEAD + 2), -999.0f);

        auto &st = attn_batch_emu::st;
        st.qn = qn; st.qs = qs; st.kn = kn; st.ks = ks; st.vs = vs; st.mn = mn;
        st.scale = scale;
        st.masked = c.mask_kind != MASK_NONE ? 1u : 0u;
        st.parts = c.parts;
        st.q = {Q.data(), Q.size() / 4};
        st.k = {K.data(), K.size() / 4};
        st.v = {V.data(), V.size() / 4};
        st.mask = {M.data(), M.size()};
        st.gate = {Gate.data(), Gate.size() / 4};
        st.d = D.data();
        st.d_vec4 = D.size() / 4;
        st.temp = Temp.data();
        st.temp_f32 = Temp.size();

        const u32 q_tiles = (G_ratio * c.b + 7u) / 8u;
        for (u32 z = 0; z < c.seq * c.parts; ++z)
            for (u32 y = 0; y < q_tiles; ++y)
                for (u32 x = 0; x < c.H_kv; ++x) {
                    st.wg_x = x;
                    st.wg_y = y;
                    st.wg_z = z;
                    fn();
                }

        if (c.parts > 1)
            attn_batch_emu::run_merge128(Temp.data(), D.data(), c.gated ? Gate.data() : nullptr, rows, c.parts);

        double max_abs = 0.0;
        const double rel = rel_l2(D, ref, max_abs);
        worst_rel = std::max(worst_rel, rel);
        ++total_checks;
        if (!(rel < REL_LIMIT)) {
            std::fprintf(stderr, "FAIL [%s] %s: b=%u L=%u Q=%u KV=%u seq=%u parts=%u rel_l2=%.3e max_abs=%.3e\n",
                         vname, c.name.c_str(), c.b, c.L, c.H_q, c.H_kv, c.seq, c.parts, rel, max_abs);
            std::exit(1);
        }
        std::printf("PASS %-16s %-30s b=%2u L=%4u %2uQ/%uKV parts=%u rel_l2=%.3e max_abs=%.3e\n",
                    vname, c.name.c_str(), c.b, c.L, c.H_q, c.H_kv, c.parts, rel, max_abs);
    };

    if (c.parts > 1) {
        run_variant("split128_batch",  attn_batch_kernel::split128_batch::run);
        run_variant("split128_batch8", attn_batch_kernel::split128_batch8::run);
    } else if (c.gated) {
        run_variant("attn128_batch_g",  attn_batch_kernel::attn128_batch_g::run);
        run_variant("attn128_batch8_g", attn_batch_kernel::attn128_batch8_g::run);
    } else {
        run_variant("attn128_batch",  attn_batch_kernel::attn128_batch::run);
        run_variant("attn128_batch8", attn_batch_kernel::attn128_batch8::run);
    }
}
} // namespace

int main()
{
    const std::vector<Case> cases = {
        // Core Muse Solo (32Q/2KV, GQA 16:1) across b = 2, 4, 7, 8, 12, 16 and L = 1, 17, 64, 256, 448, 1024, 2048
        {"solo_b2_L1_causal",       2,    1, 32, 2, 1, MASK_CAUSAL,       1, 1, false, true,  2.0f, 1.0f, true},
        {"solo_b4_L17_causal",      4,   17, 32, 2, 1, MASK_CAUSAL,      17, 1, false, true,  2.0f, 1.0f, true},
        {"solo_b7_L64_causal",      7,   64, 32, 2, 1, MASK_CAUSAL,      64, 1, false, true,  2.0f, 1.0f, true},
        {"solo_b8_L256_causal",     8,  256, 32, 2, 1, MASK_CAUSAL,     256, 1, false, true,  4.0f, 1.0f, true},
        {"solo_b8_L448_swa",        8,  448, 32, 2, 1, MASK_SWA,        512, 1, false, true,  4.0f, 1.0f, true},
        {"solo_b12_L256_tree",     12,  256, 32, 2, 1, MASK_DFLASH_TREE,256, 1, false, true,  2.0f, 1.0f, true},
        {"solo_b16_L448_causal",   16,  448, 32, 2, 1, MASK_CAUSAL,     512, 1, false, true,  3.0f, 1.0f, true},
        {"solo_b8_L1024_split4",    8, 1024, 32, 2, 1, MASK_CAUSAL,    1024, 4, false, true,  3.0f, 1.0f, true},
        {"solo_b8_L2048_split8",    8, 2048, 32, 2, 1, MASK_SWA,       2048, 8, false, true,  3.0f, 1.0f, true},
        {"solo_b8_L1024_nosplit",   8, 1024, 32, 2, 1, MASK_CAUSAL,    1024, 1, false, true,  3.0f, 1.0f, true},

        // Muse Pair (16Q/1KV GQA 16:1 and 16Q/2KV GQA 8:1)
        {"pair16_1_b4_L256",        4,  256, 16, 1, 1, MASK_CAUSAL,     256, 1, false, true,  4.0f, 1.0f, true},
        {"pair16_1_b8_L448_sp4",    8,  448, 16, 1, 1, MASK_CAUSAL,     512, 4, false, true,  4.0f, 1.0f, true},
        {"pair16_1_b16_L1024_sp4", 16, 1024, 16, 1, 1, MASK_CAUSAL,    1024, 4, false, true,  3.0f, 1.0f, true},
        {"gqa8_1_b2_L17_tree",      2,   17, 16, 2, 1, MASK_DFLASH_TREE, 32, 1, false, true,  2.0f, 1.0f, true},
        {"gqa8_1_b7_L256_rand",     7,  256, 16, 2, 1, MASK_RANDOM_BIAS,256, 1, false, true,  2.0f, 1.0f, true},
        {"gqa8_1_b8_L2048_sp8",     8, 2048, 16, 2, 1, MASK_CAUSAL,    2048, 8, false, true,  2.0f, 1.0f, true},

        // DFlash draft (32Q/8KV, GQA 4:1) non-causal block attention & odd b tail padding
        {"dflash_b8_L256_block",    8,  256, 32, 8, 1, MASK_DFLASH_BLOCK,256, 1, false, true, 2.0f, 1.0f, true},
        {"dflash_b7_L448_block",    7,  448, 32, 8, 1, MASK_DFLASH_BLOCK,512, 1, false, true, 2.0f, 1.0f, true},
        {"dflash_b5_L64_tree",      5,   64, 32, 8, 1, MASK_DFLASH_TREE,  64, 1, false, true, 2.0f, 1.0f, true},

        // Unmasked, MHA (1:1), non-power-of-two GQA (3:1), batched seq=2, per-head masks, non-permuted Q
        {"unmasked_b8_L64",         8,   64, 32, 2, 1, MASK_NONE,         64, 1, false, false,2.0f, 1.0f, true},
        {"mha_b7_L35_causal",       7,   35,  4, 4, 1, MASK_CAUSAL,       35, 1, false, true, 2.0f, 1.0f, false},
        {"gqa3_b5_L50_sp3",         5,   50,  6, 2, 2, MASK_RANDOM_BIAS,  50, 3, false, true, 2.0f, 1.0f, true},
        {"per_head_seq2_b4_L64",    4,   64, 16, 2, 2, MASK_PER_HEAD,     64, 1, false, true, 2.0f, 1.0f, true},

        // All-hidden rows (exact 0.0, zero NaN) & gated variants (Muse attn_gate)
        {"all_hidden_b8_L64",       8,   64, 16, 2, 1, MASK_ALL_HIDDEN,   64, 1, false, true, 2.0f, 1.0f, true},
        {"all_hidden_split4",       8,  128, 16, 2, 1, MASK_ALL_HIDDEN,  128, 4, false, true, 2.0f, 1.0f, true},
        {"gated_b8_L256",           8,  256, 32, 2, 1, MASK_CAUSAL,      256, 1, true,  true, 3.0f, 1.0f, true},
        {"gated_split4_b8_L512",    8,  512, 32, 2, 1, MASK_CAUSAL,      512, 4, true,  true, 3.0f, 1.0f, true},

        // Extreme logits: overflow (+500) and underflow (-500) stability!
        {"extreme_hi_b8_L128",      8,  128, 16, 2, 1, MASK_CAUSAL,      128, 1, false, true, 40.0f, 8.0f, true},
        {"extreme_vhi_b4_L64",      4,   64,  8, 1, 1, MASK_RANDOM_BIAS,  64, 1, false, true, 90.0f, 12.0f, true},
        {"extreme_tiny_b8_L64",     8,   64, 16, 2, 1, MASK_CAUSAL,       64, 1, false, true, 1e-4f, 1e-3f, true},
        {"extreme_hi_split4",       8,  256, 16, 2, 1, MASK_CAUSAL,      256, 4, false, true, 50.0f, 8.0f, true},
    };

    u32 seed = 0xba7c4128u;
    for (const Case &c : cases) {
        run_case(c, seed);
        seed += 0x9e3779b9u;
    }
    std::printf("\nALL %d CHECKS PASSED (worst rel_l2 = %.3e < %.1e)\n", total_checks, worst_rel, REL_LIMIT);
    return 0;
}
