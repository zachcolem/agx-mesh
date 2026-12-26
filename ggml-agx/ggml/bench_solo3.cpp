// SPDX-License-Identifier: MIT
// A/B timing of the GGML_AGX_SOLO3 decode kernels against the kernels they
// replace, on the Muse Glimmer attention shapes. Trusted G13S packs only.
//
//   bench_solo3 PACK [--dry-run] [--trials N] [--layers N] [--sets N]
//                         [--only GROUP] [--poison]
//
// A group holds two or three variants of the same work. A variant is the
// launches of whole decode tokens (52 layers each) exactly as the planner
// emits them: kernels, bindings, push words, grids and barriers. The variants
// are submitted in turn, TRIALS times each after one warm-up, and the median
// submission is reported per token. All variants of a group start from the
// same memory and run equally often, so their outputs are compared at the
// end: byte for byte where the kernels claim the same bits, by relative L2
// where the attention kernel is the new one.
//
// Weights are synthetic Q8_0 with valid scales, SETS distinct copies taken in
// turn so that no launch finds its matrix in a cache. Cache rows the mask
// hides hold +-65504 (--poison: NaN and +-Inf, which must not matter either).
#include <agx-runtime/runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <string>
#include <vector>

using U = uint32_t;
using VA = uint64_t;
using Byte = uint8_t;

constexpr U K = 6656, NQ = 4096, NKV = 256, HEAD = 128, HEADS = 32, KV_HEADS = 2, TOKEN_LAYERS = 52;
constexpr size_t Q8_ROW = K / 32 * 34;
constexpr size_t BLOCK_WEIGHTS = 2 * size_t(NQ + NKV) * Q8_ROW; // Wq, Wg, Wk and Wv of one layer
// solo3-block.h parks the gate of a fused block at the top of the device scratch.
constexpr VA PARK_VA = BA_SCRATCH_VA + BA_SCRATCH_BYTES - (64u << 10);
// FP32 softmax sums in two orders: the limit for outputs behind solo3_attn.comp.
constexpr double CLOSE = 4e-6;
constexpr size_t NONE = SIZE_MAX;

static void require(bool ok, const char *what)
{
    if (!ok) {
        std::fprintf(stderr, "bench_solo3: %s\n", what);
        std::exit(1);
    }
}
static U bits(float f)
{
    U u;
    std::memcpy(&u, &f, 4);
    return u;
}

struct Rng {
    U s;
    U next()
    {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        return s;
    }
    float unit() { return float(next() >> 8) * 0x1p-24f; }
    // Four uniforms: close enough to a unit normal for test data.
    float normal() { return (unit() + unit() + unit() + unit() - 2.f) * 1.7320508f; }
};

struct Kernel {
    ba_kernel k;
    std::vector<Byte> code;
};
using Kernels = std::map<std::string, Kernel>;

static Kernels load(const char *path)
{
    static const char *const names[] = {
        "mv_q8_fast_r4", "mv_q8_kv", "mv_q8_sigmul", "mv_q8_qgkv", "norm_rope", "norm_rope_w3",
        "norm_rope_set_rows", "norm_rope_set_rows_w3", "attn128", "attn128_w3", "attn128_g", "attn128_w3g",
        "split128", "split128_w3", "merge128", "merge128_g", "post_add_rms_mul", "post_add_rms_mul_w3"};
    FILE *f = std::fopen(path, "rb");
    require(f, "cannot open the pack");
    Kernels kernels;
    for (;;) {
        char name[32];
        const size_t n = std::fread(name, 1, 32, f);
        if (!n && std::feof(f))
            break;
        Kernel kernel{};
        require(n == 32 && name[0] && !name[31] && std::fread(&kernel.k, sizeof kernel.k, 1, f) == 1 &&
                    kernel.k.magic == BA_MAGIC && kernel.k.code_size && kernel.k.code_size <= BA_CODE_LIMIT &&
                    kernel.k.launch_words == BA_DISPATCH_WORDS,
                "not a G13S pack record");
        kernel.code.resize(kernel.k.code_size);
        require(std::fread(kernel.code.data(), 1, kernel.code.size(), f) == kernel.code.size(), "truncated pack");
        for (const char *want : names)
            if (!std::strcmp(name, want))
                require(kernels.emplace(name, std::move(kernel)).second, "duplicate kernel");
    }
    std::fclose(f);
    require(kernels.size() == std::size(names), "kernels missing: build the pack with GGML_AGX_SOLO3=1 on top of the "
                                                "dense-fuse flags");
    return kernels;
}

// The planner's arguments, kernel by kernel (backend.cpp, dense-fuse.h, solo3-block.h).
static ba_args q8(VA w, VA x, VA y, U n)
{
    return {{w, x, y}, {K, K, K, n}, {n / 8, 1, 1}, 0};
}
static ba_args q8_kv(VA wk, VA x, VA yk, VA wv, VA yv)
{
    return {{wk, x, yk, wv, yv}, {K}, {NKV / 4, 1, 1}, 0};
}
static ba_args q8_sigmul(VA w, VA x, VA y, VA att)
{
    return {{w, x, y, att}, {K}, {NQ / 8, 1, 1}, 0};
}
static ba_args q8_qgkv(VA wq, VA x, VA q, VA k, VA v, VA wg, VA wk, VA wv)
{
    const VA anchor = std::min({q, k, v});
    return {{wq, x, anchor, wg, wk, wv, PARK_VA},
            {K, NQ / 8, NQ / 8, U((q - anchor) / 4), U((k - anchor) / 4), U((v - anchor) / 4)},
            {NQ / 8 + NQ / 8 + NKV / 4, 1, 1},
            0};
}
static ba_args head(VA src, VA gain, VA pos, VA dst, U heads)
{
    ba_args a = {{src, gain, pos, dst}, {}, {heads, 1, 1}, 0};
    a.push[0] = bits(1e-6f);
    a.push[1] = HEAD;       // rotated dimensions
    a.push[2] = bits(1.f);  // frequency scale
    a.push[3] = bits(0.f);  // no YaRN extension
    a.push[4] = bits(1.f);  // attention factor
    a.push[7] = bits(std::pow(500000.f, -2.f / HEAD));
    return a;
}
static ba_args cache_rows(VA k, VA gain, VA pos, VA kc, VA v, VA vc, VA ki, VA vi, U rows)
{
    ba_args a = head(k, gain, pos, kc, KV_HEADS);
    a.buffers[4] = v;
    a.buffers[5] = vc;
    a.buffers[6] = ki;
    a.buffers[7] = vi;
    a.push[9] = NKV;
    a.push[10] = rows;
    return a;
}
static ba_args attention(VA q, VA kc, VA vc, VA mask, VA y, U keys)
{
    return {{q, kc, vc, mask, y},
            {HEAD, 1, HEADS, 1, 1, NQ, HEAD, NQ,                // query: shape, strides in elements
             HEAD, keys, KV_HEADS, 1, 1, NKV, HEAD, NKV * keys, // keys: shape, strides
             1, NKV, HEAD, NKV * keys,                          // values: strides
             keys, 1, 1, 1,                                     // mask shape
             bits(1.f / std::sqrt(float(HEAD))), 1},
            {HEADS, 1, 1},
            0};
}

struct Launch {
    const char *kernel;
    ba_args args;
    bool barrier;
};
struct Variant {
    std::string name;
    bool new_attention;
    std::vector<Launch> stream;
};
// One output, at one offset per variant (NONE: this variant does not produce it).
struct Check {
    const char *what;
    bool after_attention, floats;
    size_t bytes;
    std::vector<size_t> at;
};
struct Group {
    std::string name;
    U reps; // decode tokens per submission
    size_t weights;
    std::vector<Variant> variants;
    std::vector<Check> checks;
};
struct Context {
    U keys, first, pos, parts;
    size_t mask, position, ki, vi;
};
using Grid = std::vector<std::vector<size_t>>; // [variant][set]

struct Bench {
    U layers, sets;
    bool poison;
    size_t used = 0;
    Byte *host = nullptr;
    std::vector<std::function<void()>> fills; // run once the memory exists
    std::vector<Group> groups;
    std::vector<size_t> wq, wg, wk, wv, x;
    size_t qgain = 0, kgain = 0;

    Bench(U layers, U sets, bool poison) : layers(layers), sets(sets), poison(poison) {}

    size_t take(size_t bytes)
    {
        const size_t at = used;
        used += (bytes + 63) & ~size_t(63);
        return at;
    }
    VA va(size_t at) const { return BA_BUFFERS_VA + at; }
    float *f32(size_t at) const { return reinterpret_cast<float *>(host + at); }
    uint16_t *f16(size_t at) const { return reinterpret_cast<uint16_t *>(host + at); }
    std::vector<size_t> row(size_t bytes)
    {
        std::vector<size_t> r;
        for (U s = 0; s < sets; ++s)
            r.push_back(take(bytes));
        return r;
    }
    Grid grid(size_t variants, size_t bytes)
    {
        Grid g;
        for (size_t v = 0; v < variants; ++v)
            g.push_back(row(bytes));
        return g;
    }
    // The same content for every variant, different for every set.
    void same(const Grid &g, size_t bytes, U seed, std::function<void(Byte *, Rng &)> generate)
    {
        fills.push_back([=] {
            for (U s = 0; s < sets; ++s) {
                Rng r{seed + 977 * s};
                generate(host + g[0][s], r);
                for (size_t v = 1; v < g.size(); ++v)
                    std::memcpy(host + g[v][s], host + g[0][s], bytes);
            }
        });
    }
    static void normals(float *p, size_t n, Rng &r, float scale)
    {
        for (size_t i = 0; i < n; ++i)
            p[i] = r.normal() * scale;
    }
    static void q8_matrix(Byte *p, size_t rows, Rng &r)
    {
        for (size_t b = 0; b < rows * (K / 32); ++b, p += 34) {
            U w[9];
            for (U &word : w)
                word = r.next();
            // A scale between 2^-12 and 2^-11, then 32 signed bytes.
            const uint16_t d = uint16_t(0x0c00 + (w[8] & 0x3ff));
            std::memcpy(p, &d, 2);
            std::memcpy(p + 2, w, 32);
        }
    }
    // Rows the mask shows hold ordinary values, the others must never matter.
    void cache(size_t kc, size_t vc, const Context &c, Rng &r) const
    {
        static const uint16_t bad[] = {0x7e00, 0x7c00, 0xfc00, 0x7bff, 0xfbff}; // NaN, +-Inf, +-65504
        for (U i = 0; i < c.keys; ++i)
            for (U j = 0; j < NKV; ++j) {
                const U w = r.next();
                const bool seen = i >= c.first && i <= c.pos;
                const uint16_t hidden = poison ? bad[(i + j) % 5] : bad[3 + (i + j) % 2];
                // Keys of magnitude 0.25 to 2, values of 0.06 to 0.5.
                const U key = (w & 0x8000) | ((13 + (w >> 16) % 3) << 10) | (w & 0x3ff);
                const U value = ((w >> 16) & 0x8000) | ((11 + (w >> 12) % 3) << 10) | ((w >> 20) & 0x3ff);
                f16(kc)[size_t(i) * NKV + j] = seen ? uint16_t(key) : hidden;
                f16(vc)[size_t(i) * NKV + j] = seen ? uint16_t(value) : hidden;
            }
    }

    void shared()
    {
        wq = row(NQ * Q8_ROW), wg = row(NQ * Q8_ROW), wk = row(NKV * Q8_ROW), wv = row(NKV * Q8_ROW);
        x = row(4 * K);
        qgain = take(4 * HEAD), kgain = take(4 * HEAD);
        fills.push_back([this] {
            Rng r{0x5010ab03u};
            for (U s = 0; s < sets; ++s) {
                q8_matrix(host + wq[s], NQ, r);
                q8_matrix(host + wg[s], NQ, r);
                q8_matrix(host + wk[s], NKV, r);
                q8_matrix(host + wv[s], NKV, r);
                normals(f32(x[s]), K, r, 1.f);
            }
            for (U i = 0; i < HEAD; ++i) {
                f32(qgain)[i] = 4.f + 0.4f * r.normal();
                f32(kgain)[i] = 1.f + 0.1f * r.normal();
            }
        });
    }
    // A cache of `keys` rows whose mask shows the last `window` rows up to `pos`.
    Context context(U keys, U pos, U window)
    {
        const Context c = {keys, pos + 1 > window ? pos + 1 - window : 0, pos,
                           keys >= 512 ? std::min(64u, (keys + 127) / 128) : 1,
                           take(2 * keys), take(4), take(8), take(8)};
        fills.push_back([=] {
            for (U i = 0; i < keys; ++i)
                f16(c.mask)[i] = i >= c.first && i <= c.pos ? 0 : 0xfc00;
            const int32_t at = int32_t(pos);
            const int64_t index = pos;
            std::memcpy(host + c.position, &at, 4);
            std::memcpy(host + c.ki, &index, 8);
            std::memcpy(host + c.vi, &index, 8);
        });
        return c;
    }
    template <class Layer> void build(Group g, Layer layer)
    {
        for (size_t v = 0; v < g.variants.size(); ++v)
            for (U r = 0; r < g.reps; ++r)
                for (U l = 0; l < layers; ++l)
                    layer(g.variants[v].stream, U(v), l % sets);
        groups.push_back(std::move(g));
    }

    // Both post-norms of a layer: sum over x, output over the residual, as planned for Muse.
    void post()
    {
        Group g{"post-norm", 4, 0, {{"post_add_rms_mul", false, {}}, {"post_add_rms_mul_w3", false, {}}}, {}};
        const size_t w = take(4 * K), pw = take(4 * K);
        const Grid a = grid(2, 4 * K), b = grid(2, 4 * K);
        fills.push_back([=] {
            Rng r{0x9057u};
            for (U i = 0; i < K; ++i) {
                f32(w)[i] = 1.f + 0.2f * r.normal();
                f32(pw)[i] = 1.f + 0.2f * r.normal();
            }
        });
        same(a, 4 * K, 0xa11ce, [](Byte *p, Rng &r) { normals(reinterpret_cast<float *>(p), K, r, 40.f); });
        same(b, 4 * K, 0xb0b, [](Byte *p, Rng &r) { normals(reinterpret_cast<float *>(p), K, r, 3.f); });
        for (U s = 0; s < sets; ++s) {
            g.checks.push_back({"residual stream", false, true, 4 * K, {a[0][s], a[1][s]}});
            g.checks.push_back({"next input", false, true, 4 * K, {b[0][s], b[1][s]}});
        }
        build(std::move(g), [=](std::vector<Launch> &out, U v, U s) {
            const ba_args args = {{va(a[v][s]), va(b[v][s]), va(w), va(a[v][s]), va(b[v][s]), va(pw)},
                                  {K, bits(1e-6f), bits(1e-6f)},
                                  {1, 1, 1},
                                  0};
            for (int twice = 0; twice < 2; ++twice)
                out.push_back({v ? "post_add_rms_mul_w3" : "post_add_rms_mul", args, true});
        });
    }
    // The 32 query heads, normalized and rotated in place.
    void query_heads(const Context &c)
    {
        Group g{"query-heads", 8, 0, {{"norm_rope", false, {}}, {"norm_rope_w3", false, {}}}, {}};
        const Grid q = grid(2, 4 * NQ);
        same(q, 4 * NQ, 0x9e3779b9u, [](Byte *p, Rng &r) { normals(reinterpret_cast<float *>(p), NQ, r, 2.f); });
        for (U s = 0; s < sets; ++s)
            g.checks.push_back({"rotated query", false, true, 4 * NQ, {q[0][s], q[1][s]}});
        build(std::move(g), [=](std::vector<Launch> &out, U v, U s) {
            out.push_back({v ? "norm_rope_w3" : "norm_rope",
                           head(va(q[v][s]), va(qgain), va(c.position), va(q[v][s]), HEADS), true});
        });
    }
    // The key heads into their cache row, the value row beside them.
    void cache_heads(const Context &c)
    {
        Group g{"cache-rows", 8, 0, {{"norm_rope_set_rows", false, {}}, {"norm_rope_set_rows_w3", false, {}}}, {}};
        const std::vector<size_t> k = row(4 * NKV), v = row(4 * NKV);
        const size_t bytes = 2 * size_t(NKV) * c.keys;
        const Grid kc = grid(2, bytes), vc = grid(2, bytes);
        fills.push_back([=] {
            Rng r{0xcac4eu};
            for (U s = 0; s < sets; ++s) {
                normals(f32(k[s]), NKV, r, 2.f);
                normals(f32(v[s]), NKV, r, 0.4f);
            }
        });
        for (U s = 0; s < sets; ++s) {
            g.checks.push_back({"key cache", false, false, bytes, {kc[0][s], kc[1][s]}});
            g.checks.push_back({"value cache", false, false, bytes, {vc[0][s], vc[1][s]}});
        }
        build(std::move(g), [=](std::vector<Launch> &out, U variant, U s) {
            out.push_back({variant ? "norm_rope_set_rows_w3" : "norm_rope_set_rows",
                           cache_rows(va(k[s]), va(kgain), va(c.position), va(kc[variant][s]), va(v[s]),
                                      va(vc[variant][s]), va(c.ki), va(c.vi), c.keys),
                           true});
        });
    }
    // One attention, or its split and merge for a long cache.
    void attend(std::vector<Launch> &out, const Context &c, ba_args args, bool quads, bool gated) const
    {
        if (gated)
            args.buffers[6] = PARK_VA;
        if (c.parts == 1) {
            out.push_back({quads ? (gated ? "attn128_w3g" : "attn128_w3") : (gated ? "attn128_g" : "attn128"), args, true});
            return;
        }
        args.push[26] = c.parts;
        args.buffers[5] = BA_SCRATCH_VA;
        args.groups[2] = c.parts;
        out.push_back({quads ? "split128_w3" : "split128", args, true});
        args.groups[2] = 1;
        out.push_back({gated ? "merge128_g" : "merge128", args, true});
    }
    void attention_alone(const Context &c, const char *name = nullptr)
    {
        const bool split = c.parts > 1;
        Group g{name ? name : "attention-" + std::to_string(c.keys), split ? 4u : 8u, 0,
                {{split ? "split128 merge128" : "attn128", false, {}},
                 {split ? "split128_w3 merge128" : "attn128_w3", true, {}}},
                {}};
        const std::vector<size_t> q = row(4 * NQ), kc = row(2 * size_t(NKV) * c.keys), vc = row(2 * size_t(NKV) * c.keys);
        const Grid y = grid(2, 4 * NQ);
        fills.push_back([=] {
            Rng r{0xa77e0000u + c.keys + (name ? 0x10000u : 0u)};
            for (U s = 0; s < sets; ++s) {
                normals(f32(q[s]), NQ, r, 4.f);
                cache(kc[s], vc[s], c, r);
            }
        });
        for (U s = 0; s < sets; ++s)
            g.checks.push_back({"attention", true, true, 4 * NQ, {y[0][s], y[1][s]}});
        build(std::move(g), [=](std::vector<Launch> &out, U v, U s) {
            attend(out, c, attention(va(q[s]), va(kc[s]), va(vc[s]), va(c.mask), va(y[v][s]), c.keys), v == 1, false);
        });
    }
    // The four projections of the block input.
    void projections()
    {
        Group g{"projections", 1, BLOCK_WEIGHTS, {{"q + kv + sigmul", false, {}}, {"mv_q8_qgkv", false, {}}}, {}};
        const Grid q = grid(2, 4 * NQ), k = grid(2, 4 * NKV), v = grid(2, 4 * NKV);
        const std::vector<size_t> att = row(4 * NQ), y = row(4 * NQ);
        fills.push_back([=] {
            Rng r{0x6a7eu};
            for (U s = 0; s < sets; ++s)
                normals(f32(att[s]), NQ, r, 0.05f);
        });
        for (U s = 0; s < sets; ++s) {
            g.checks.push_back({"query projection", false, true, 4 * NQ, {q[0][s], q[1][s]}});
            g.checks.push_back({"key projection", false, true, 4 * NKV, {k[0][s], k[1][s]}});
            g.checks.push_back({"value projection", false, true, 4 * NKV, {v[0][s], v[1][s]}});
        }
        build(std::move(g), [=](std::vector<Launch> &out, U n, U s) {
            if (n) {
                out.push_back({"mv_q8_qgkv", q8_qgkv(va(wq[s]), va(x[s]), va(q[n][s]), va(k[n][s]), va(v[n][s]),
                                                    va(wg[s]), va(wk[s]), va(wv[s])), true});
                return;
            }
            out.push_back({"mv_q8_fast_r4", q8(va(wq[s]), va(x[s]), va(q[n][s]), NQ), true});
            out.push_back({"mv_q8_kv", q8_kv(va(wk[s]), va(x[s]), va(k[n][s]), va(wv[s]), va(v[n][s])), true});
            out.push_back({"mv_q8_sigmul", q8_sigmul(va(wg[s]), va(x[s]), va(y[s]), va(att[s])), true});
        });
    }
    // The whole attention block, from the projections to the gated output.
    void block(const Context &c)
    {
        Group g{"block-" + std::to_string(c.keys), 1, BLOCK_WEIGHTS,
                {{"dense-fuse", false, {}}, {"SOLO3=block", false, {}}, {"SOLO3=block+norm+attn", true, {}}},
                {}};
        const size_t rows = 2 * size_t(NKV) * c.keys;
        const Grid q = grid(3, 4 * NQ), k = grid(3, 4 * NKV), v = grid(3, 4 * NKV), y = grid(3, 4 * NQ);
        const Grid kc = grid(3, rows), vc = grid(3, rows);
        const std::vector<size_t> att = row(4 * NQ);
        fills.push_back([=] {
            for (U s = 0; s < sets; ++s)
                for (size_t n = 0; n < 3; ++n) {
                    Rng r{0xb10c0000u + c.keys + 31 * s};
                    cache(kc[n][s], vc[n][s], c, r);
                }
        });
        for (U s = 0; s < sets; ++s) {
            g.checks.push_back({"rotated query", false, true, 4 * NQ, {q[0][s], q[1][s], q[2][s]}});
            g.checks.push_back({"key cache", false, false, rows, {kc[0][s], kc[1][s], kc[2][s]}});
            g.checks.push_back({"value cache", false, false, rows, {vc[0][s], vc[1][s], vc[2][s]}});
            g.checks.push_back({"gated attention", true, true, 4 * NQ, {y[0][s], y[1][s], y[2][s]}});
        }
        build(std::move(g), [=](std::vector<Launch> &out, U n, U s) {
            const VA in = va(x[s]), query = va(q[n][s]), key = va(k[n][s]), value = va(v[n][s]);
            const ba_args rotate = head(query, va(qgain), va(c.position), query, HEADS);
            const ba_args store = cache_rows(key, va(kgain), va(c.position), va(kc[n][s]), value, va(vc[n][s]),
                                             va(c.ki), va(c.vi), c.keys);
            const ba_args over = attention(query, va(kc[n][s]), va(vc[n][s]), va(c.mask), va(n ? y[n][s] : att[s]), c.keys);
            if (!n) {
                out.push_back({"mv_q8_fast_r4", q8(va(wq[s]), in, query, NQ), true});
                out.push_back({"norm_rope", rotate, false}); // independent of the key and value projections
                out.push_back({"mv_q8_kv", q8_kv(va(wk[s]), in, key, va(wv[s]), value), true});
                out.push_back({"norm_rope_set_rows", store, true});
                attend(out, c, over, false, false);
                out.push_back({"mv_q8_sigmul", q8_sigmul(va(wg[s]), in, va(y[n][s]), va(att[s])), true});
                return;
            }
            out.push_back({"mv_q8_qgkv", q8_qgkv(va(wq[s]), in, query, key, value, va(wg[s]), va(wk[s]), va(wv[s])), true});
            out.push_back({n == 2 ? "norm_rope_w3" : "norm_rope", rotate, false}); // independent of the cache rows
            out.push_back({n == 2 ? "norm_rope_set_rows_w3" : "norm_rope_set_rows", store, true});
            attend(out, c, over, n == 2, true);
        });
    }
};

// Every binding a kernel uses must lie in the allocation or the scratch.
static void validate(const Kernels &kernels, const Group &g, size_t total)
{
    for (const Variant &v : g.variants)
        for (const Launch &l : v.stream) {
            const auto it = kernels.find(l.kernel);
            require(it != kernels.end(), "unknown kernel");
            const bool wide = !std::strncmp(l.kernel, "mv_", 3); // 16-byte bindings, see pack.py
            for (int b = 0; b < BA_MAX_BINDINGS; ++b) {
                if (!(it->second.k.mask & (1u << b)))
                    continue;
                const VA at = l.args.buffers[b];
                const bool data = at >= BA_BUFFERS_VA && at < BA_BUFFERS_VA + total;
                const bool scratch = at >= BA_SCRATCH_VA && at < BA_SCRATCH_VA + BA_SCRATCH_BYTES;
                if (!(data || scratch) || at % (wide ? 16 : 2)) {
                    std::fprintf(stderr, "%s %s: binding %d of %s at %#llx\n", g.name.c_str(), v.name.c_str(), b,
                                 l.kernel, static_cast<unsigned long long>(at));
                    require(false, "binding outside the benchmark's memory or misaligned");
                }
            }
            for (U n : l.args.groups)
                require(n > 0, "empty grid");
        }
}

static double relative_l2(const float *got, const float *ref, size_t n)
{
    double diff = 0, norm = 0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i]))
            return INFINITY;
        diff += (double(got[i]) - ref[i]) * (double(got[i]) - ref[i]);
        norm += double(ref[i]) * ref[i];
    }
    return norm > 0 ? std::sqrt(diff / norm) : (diff > 0 ? INFINITY : 0);
}

int main(int argc, char **argv)
{
    const char *usage = "usage: bench_solo3 PACK [--dry-run] [--trials N] [--layers N] [--sets N] "
                        "[--only GROUP] [--poison]";
    require(argc >= 2, usage);
    bool dry = false, poison = false;
    int trials = 15, layers = TOKEN_LAYERS, sets = 4;
    const char *only = nullptr;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        auto number = [&](int low, int high) {
            require(i + 1 < argc, usage);
            const int value = std::atoi(argv[++i]);
            require(value >= low && value <= high, usage);
            return value;
        };
        if (a == "--dry-run")
            dry = true;
        else if (a == "--poison")
            poison = true;
        else if (a == "--trials")
            trials = number(1, 999);
        else if (a == "--layers")
            layers = number(1, TOKEN_LAYERS);
        else if (a == "--sets")
            sets = number(1, 16);
        else if (a == "--only" && i + 1 < argc)
            only = argv[++i];
        else
            require(false, usage);
    }

    Kernels kernels = load(argv[1]);
    Bench b(U(layers), U(sets), poison);
    b.shared();
    // A short cache with 16 and with 200 rows in view, and a long one behind a sliding window of 2048.
    const Context early = b.context(256, 15, 256), brief = b.context(256, 199, 256);
    const Context lengthy = b.context(4096, 3999, 2048);
    b.post();
    b.query_heads(lengthy);
    b.cache_heads(brief);
    b.attention_alone(early, "attention-early");
    b.attention_alone(brief);
    b.attention_alone(lengthy);
    b.projections();
    b.block(brief);
    b.block(lengthy);
    const size_t total = (b.used + 16383) & ~size_t(16383);
    size_t capacity = 0, code = 65536;
    bool found = !only;
    for (const Group &g : b.groups) {
        validate(kernels, g, total);
        found = found || (only && g.name == only);
        for (const Variant &v : g.variants)
            capacity = std::max(capacity, v.stream.size());
    }
    require(found, "no group of that name");
    for (const auto &entry : kernels)
        code += (entry.second.code.size() + 127) & ~size_t(127);

    ba_device *dev = nullptr;
    U handle = 0;
    if (!dry) {
        dev = ba_open(unsigned(code), unsigned(capacity));
        require(dev, "cannot open the G13S device");
        for (auto &entry : kernels)
            require(!ba_upload(dev, &entry.second.k, entry.second.code.data()), "kernel upload failed");
        require(!ba_prepare_scratch(dev), "no device scratch");
        b.host = static_cast<Byte *>(ba_alloc(dev, BA_BUFFERS_VA, total, &handle));
        require(b.host, "allocation failed");
        for (const auto &fill : b.fills)
            fill();
    }
    std::fprintf(stderr, "bench_solo3: %d layers per token, %d weight sets, %zu MiB, %d trials%s\n", layers, sets,
                 total >> 20, trials, dry ? ", dry run" : "");
    std::puts("group,variant,launches_per_layer,barriers_per_layer,layers_per_submit,median_ms,min_ms,"
              "ms_per_52_layers,saved_ms_per_52_layers,weight_GB_s,outputs");
    bool failed = false;
    using Clock = std::chrono::steady_clock;
    for (const Group &g : b.groups) {
        if (only && g.name != only)
            continue;
        const size_t count = g.variants.size();
        const double submitted = double(layers) * g.reps;
        std::vector<std::vector<double>> ms(count);
        for (int t = -1; dev && t < trials; ++t)
            for (size_t v = 0; v < count; ++v) {
                ba_reset(dev);
                for (const Launch &l : g.variants[v].stream)
                    require(!ba_record_ex(dev, &kernels.at(l.kernel).k, &l.args, l.barrier), "record failed");
                const auto start = Clock::now();
                require(!ba_run(dev), "submission failed");
                if (t >= 0)
                    ms[v].push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
            }
        double base = 0;
        for (size_t v = 0; v < count; ++v) {
            const Variant &variant = g.variants[v];
            size_t barriers = 0;
            for (const Launch &l : variant.stream)
                barriers += l.barrier;
            std::printf("%s,%s,%g,%g,%g,", g.name.c_str(), variant.name.c_str(), variant.stream.size() / submitted,
                        barriers / submitted, submitted);
            if (!dev) {
                std::puts("dry,dry,dry,dry,dry,dry");
                continue;
            }
            // Outputs against the first variant's.
            std::string verdict = "reference";
            double worst = 0;
            bool exact = true, ok = true;
            for (const Check &c : g.checks) {
                if (c.at[v] == NONE || c.at[0] == NONE)
                    continue;
                const Byte *got = b.host + c.at[v], *ref = b.host + c.at[0];
                if (!v) {
                    // The reference itself must be a finite result that is not all zeros.
                    const auto *values = reinterpret_cast<const float *>(ref);
                    double norm = c.floats ? 0 : 1;
                    for (size_t i = 0; c.floats && i < c.bytes / 4; ++i)
                        norm += std::isfinite(values[i]) ? double(values[i]) * values[i] : INFINITY;
                    if (!(norm > 0 && std::isfinite(norm))) {
                        std::fprintf(stderr, "%s %s: %s is zero or not finite\n", g.name.c_str(), variant.name.c_str(),
                                     c.what);
                        ok = false;
                    }
                    continue;
                }
                if (!std::memcmp(got, ref, c.bytes))
                    continue;
                exact = false;
                const double rel = c.floats && c.after_attention && variant.new_attention
                                       ? relative_l2(reinterpret_cast<const float *>(got),
                                                     reinterpret_cast<const float *>(ref), c.bytes / 4)
                                       : INFINITY;
                worst = std::max(worst, rel);
                if (!(rel < CLOSE)) {
                    std::fprintf(stderr, "%s %s: %s differs from %s (relative L2 %g)\n", g.name.c_str(),
                                 variant.name.c_str(), c.what, g.variants[0].name.c_str(), rel);
                    ok = false;
                }
            }
            if (!ok)
                verdict = "MISMATCH";
            else if (v && exact)
                verdict = "identical";
            else if (v) {
                char text[48];
                std::snprintf(text, sizeof text, "within %.2e", worst);
                verdict = text;
            }
            failed = failed || !ok;
            std::sort(ms[v].begin(), ms[v].end());
            const double median = ms[v][ms[v].size() / 2], token = median * TOKEN_LAYERS / submitted;
            if (!v)
                base = token;
            std::printf("%.3f,%.3f,%.3f,", median, ms[v].front(), token);
            if (v)
                std::printf("%.3f,", base - token);
            else
                std::printf(",");
            if (g.weights)
                std::printf("%.1f,", double(g.weights) * submitted / (median * 1e-3) / 1e9);
            else
                std::printf(",");
            std::printf("%s\n", verdict.c_str());
            std::fflush(stdout);
        }
    }
    if (dev) {
        require(!ba_free(dev, b.host, BA_BUFFERS_VA, total, handle), "release failed");
        ba_close(dev);
    }
    require(!failed, "outputs differ: see above");
}
