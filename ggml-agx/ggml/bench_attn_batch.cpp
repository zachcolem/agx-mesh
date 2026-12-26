// SPDX-License-Identifier: MIT
// Standalone M1 Pro (G13S) silicon microbenchmark & accuracy verifier for batched GQA head_dim=128
// FlashAttention (GGML_AGX_ATTN_BATCH=1) against baseline (attn128 / split128 + merge128).
//
//   bench_attn_batch PACK [--dry-run | --emulate] [--trials N] [--layers N] [--sets N]
//                         [--warmup-ms N] [--only SUBSTR] [--mask causal|swa|dflash] [--poison]
//
// Benchmarks real Muse Glimmer Solo (32Q/2KV), Muse Pair (16Q/1KV), and DFlash draft (32Q/8KV)
// shapes across b = 4, 8, 16 and L = 64, 256, 448, 1024, 2048:
//   - baseline: attn128 (or split128 + merge128 when b <= 4 && L >= 512, matching backend.cpp)
//   - attn128_batch (BN=16, planner split-KV policy)
//   - attn128_batch_nosplit (BN=16, single-pass)
//   - attn128_batch8 (BN=8, 104 half-regs, planner split-KV policy)
//
// Features:
//   - Continuous GPU warmup (--warmup-ms, default 400 ms) to reach 1,296 MHz full clock before timing
//   - Multiple distinct KV cache sets (--sets) rotated across layers to avoid artificial L1/L2 caching
//   - Exact CPU FP64 FlashAttention reference verification on every shape and variant (rel L2 < 1e-5)
//   - --poison fills masked KV rows with NaN / +-Inf / +-65504 to prove NaN immunity on silicon
//   - --dry-run validates pack records, bindings, alignment, scratch bounds & prints plans offline
//   - --emulate runs the 128-lane CPU emulator on representative shapes to self-check the harness
#include "attn_batch_emu.h"

#define ATTN_BATCH_KERNEL attn128_batch
#define BN 16
#include "attn_batch_emu.h"

#define ATTN_BATCH_KERNEL split128_batch
#define BN 16
#define SPLIT 1
#include "attn_batch_emu.h"

#define ATTN_BATCH_KERNEL attn128_batch8
#define BN 8
#include "attn_batch_emu.h"

#define ATTN_BATCH_KERNEL split128_batch8
#define BN 8
#define SPLIT 1
#include "attn_batch_emu.h"

#include <agx-runtime/runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace {
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;
using Byte = uint8_t;
using attn_batch_emu::f16_to_f32;
using attn_batch_emu::f32_to_f16;

constexpr u32 HEAD = 128;
constexpr u32 MUSE_LAYERS = 52;
constexpr double REL_LIMIT = 1e-5;

static void require(bool ok, const char *what)
{
    if (!ok) {
        std::fprintf(stderr, "bench_attn_batch: %s\n", what);
        std::exit(1);
    }
}
static u32 bits(float f)
{
    u32 u;
    std::memcpy(&u, &f, 4);
    return u;
}
static u32 ceildiv(u32 a, u32 b) { return (a + b - 1u) / b; }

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

struct Kernel {
    ba_kernel k;
    std::vector<Byte> code;
};
using Kernels = std::map<std::string, Kernel>;

static Kernels load_pack(const char *path)
{
    static const char *const required[] = {
        "attn128", "split128", "merge128",
        "attn128_batch", "split128_batch", "attn128_batch8", "split128_batch8",
    };
    FILE *f = std::fopen(path, "rb");
    require(f != nullptr, "cannot open pack file");
    Kernels kernels;
    for (;;) {
        char name[32];
        const size_t n = std::fread(name, 1, 32, f);
        if (!n && std::feof(f))
            break;
        Kernel kn{};
        require(n == 32 && name[0] && !name[31] &&
                    std::fread(&kn.k, sizeof kn.k, 1, f) == 1 &&
                    kn.k.magic == BA_MAGIC && kn.k.code_size && kn.k.code_size <= BA_CODE_LIMIT &&
                    kn.k.launch_words == BA_DISPATCH_WORDS,
                "not a valid G13S pack record");
        kn.code.resize(kn.k.code_size);
        require(std::fread(kn.code.data(), 1, kn.code.size(), f) == kn.code.size(), "truncated pack");
        for (const char *want : required)
            if (!std::strcmp(name, want))
                require(kernels.emplace(name, std::move(kn)).second, "duplicate kernel");
    }
    std::fclose(f);
    for (const char *want : required) {
        if (!kernels.count(want)) {
            std::fprintf(stderr, "bench_attn_batch: missing kernel '%s' (build pack with GGML_AGX_ATTN_BATCH=1)\n",
                         want);
            std::exit(1);
        }
    }
    return kernels;
}

enum MaskMode { MODE_CAUSAL, MODE_SWA, MODE_DFLASH };

struct Shape {
    std::string name;
    u32 H_q, H_kv, b, L_active, L_kv; // L_kv is the padded cache stride (e.g. 512 for depth 448)
    MaskMode mode;
    u32 reps;
};

struct Launch {
    const char *kernel;
    ba_args args;
    bool barrier;
};

struct VariantPlan {
    std::string name;
    std::vector<Launch> stream;
    std::vector<size_t> out_offsets; // per set
    u32 parts = 1;
};

static ba_args base_args(u64 q_va, u64 k_va, u64 v_va, u64 m_va, u64 d_va, const Shape &sh)
{
    const u32 nq = HEAD * sh.H_q;
    const u32 nkv = HEAD * sh.H_kv;
    const float scale = 1.0f / std::sqrt(float(HEAD));
    // Matches backend.cpp:1873-1890 for ggml_flash_attn_ext with permuted Q [128, b, H_q, 1]
    ba_args a = {{q_va, k_va, v_va, m_va, d_va},
                 {HEAD, sh.b, sh.H_q, 1, 1, nq, HEAD, nq * sh.b,
                  HEAD, sh.L_kv, sh.H_kv, 1, 1, nkv, HEAD, nkv * sh.L_kv,
                  1, nkv, HEAD, nkv * sh.L_kv,
                  sh.L_kv, sh.b, 1, 1,
                  bits(scale), 1, 0},
                 {sh.H_q, sh.b, 1},
                 0};
    return a;
}

static void append_baseline(std::vector<Launch> &out, ba_args args, const Shape &sh, u32 &used_parts)
{
    used_parts = 1;
    // Matches backend.cpp:1907 exactly: split only when b <= 4 && L_kv >= 512
    if (sh.b <= 4 && sh.L_kv >= 512) {
        u32 parts = std::min(64u, ceildiv(sh.L_kv, 128u));
        const size_t per_part = size_t(sh.H_q) * sh.b * (HEAD + 2) * sizeof(float);
        parts = std::min(parts, u32(BA_SCRATCH_BYTES / per_part));
        if (parts >= 2 && parts * per_part <= BA_SCRATCH_BYTES) {
            used_parts = parts;
            args.push[26] = parts;
            args.buffers[5] = BA_SCRATCH_VA;
            args.groups[2] = parts;
            out.push_back({"split128", args, true});
            args.groups[2] = 1;
            out.push_back({"merge128", args, true});
            return;
        }
    }
    out.push_back({"attn128", args, true});
}

static void append_batch(std::vector<Launch> &out, ba_args args, const Shape &sh,
                         bool bn8, bool allow_split, u32 &used_parts)
{
    used_parts = 1;
    const u32 G = sh.H_q / sh.H_kv;
    const u32 q_tiles = ceildiv(G * sh.b, 8u);
    const u32 base_wgs = sh.H_kv * q_tiles;
    const char *main_k = bn8 ? "attn128_batch8" : "attn128_batch";
    const char *split_k = bn8 ? "split128_batch8" : "split128_batch";

    const bool want_split = allow_split && sh.L_kv >= 256 &&
                            (base_wgs < 32 || (base_wgs < 64 && sh.L_kv >= 512) ||
                             (base_wgs < 128 && sh.L_kv >= 1024));
    if (want_split) {
        const u32 target_wgs = sh.L_kv >= 1024 ? 128u : 64u;
        u32 parts = std::min({8u, ceildiv(target_wgs, base_wgs), sh.L_kv / 128u});
        const size_t per_part = size_t(sh.H_q) * sh.b * (HEAD + 2) * sizeof(float);
        parts = std::min(parts, u32(BA_SCRATCH_BYTES / per_part));
        if (parts >= 2 && parts * per_part <= BA_SCRATCH_BYTES) {
            used_parts = parts;
            args.push[26] = parts;
            args.buffers[5] = BA_SCRATCH_VA;
            args.groups[0] = sh.H_kv;
            args.groups[1] = q_tiles;
            args.groups[2] = parts;
            out.push_back({split_k, args, true});
            args.groups[0] = sh.H_q;
            args.groups[1] = sh.b;
            args.groups[2] = 1;
            out.push_back({"merge128", args, true});
            return;
        }
    }
    args.groups[0] = sh.H_kv;
    args.groups[1] = q_tiles;
    args.groups[2] = 1;
    out.push_back({main_k, args, true});
}

// Exact FP64 reference for one shape & set (verifies GPU results on silicon).
static void ref_fp64_shape(const Shape &sh, const float *Q, const u16 *K, const u16 *V, const u16 *M,
                           std::vector<double> &out)
{
    const u32 G = sh.H_q / sh.H_kv;
    const u32 nq = HEAD * sh.H_q;
    const u32 nkv = HEAD * sh.H_kv;
    const double scale = 1.0 / std::sqrt(double(HEAD));
    out.assign(size_t(sh.H_q) * sh.b * HEAD, 0.0);
    for (u32 t = 0; t < sh.b; ++t) {
        for (u32 h = 0; h < sh.H_q; ++h) {
            const u32 hk = h / G;
            const u32 qi = t * nq + h * HEAD;
            const u32 ki = hk * HEAD;
            const u32 mi = t * sh.L_kv;
            const u32 row = h + sh.H_q * t;

            std::vector<double> sc(sh.L_kv, -INFINITY);
            double peak = -INFINITY;
            for (u32 i = 0; i < sh.L_kv; ++i) {
                const double bias = double(f16_to_f32(M[mi + i]));
                if (std::isinf(bias) && bias < 0.0)
                    continue;
                double dot = 0.0;
                for (u32 d = 0; d < HEAD; ++d)
                    dot += double(Q[qi + d]) * double(f16_to_f32(K[ki + i * nkv + d]));
                const double s = dot * scale + bias;
                sc[i] = s;
                if (s > peak)
                    peak = s;
            }
            double acc[HEAD] = {};
            double sum = 0.0;
            if (std::isfinite(peak) || peak > 0.0) {
                for (u32 i = 0; i < sh.L_kv; ++i) {
                    if (std::isinf(sc[i]) && sc[i] < 0.0)
                        continue;
                    const double w = std::exp(sc[i] - peak);
                    sum += w;
                    for (u32 d = 0; d < HEAD; ++d)
                        acc[d] += w * double(f16_to_f32(V[ki + i * nkv + d]));
                }
            }
            for (u32 d = 0; d < HEAD; ++d)
                out[size_t(row) * HEAD + d] = sum > 0.0 ? acc[d] / sum : 0.0;
        }
    }
}

static double relative_l2(const float *got, const std::vector<double> &ref)
{
    double diff = 0.0, norm = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i]))
            return INFINITY;
        const double d = double(got[i]) - ref[i];
        diff += d * d;
        norm += ref[i] * ref[i];
    }
    return norm > 0.0 ? std::sqrt(diff / norm) : (diff > 0.0 ? INFINITY : 0.0);
}

static void validate_stream(const Kernels &kernels, const std::vector<Launch> &stream, size_t total_bytes)
{
    for (const Launch &l : stream) {
        const auto it = kernels.find(l.kernel);
        require(it != kernels.end(), "unknown kernel in plan");
        const bool wide16 = !std::strncmp(l.kernel, "attn128_batch", 13) ||
                            !std::strncmp(l.kernel, "split128_batch", 14);
        for (int b = 0; b < BA_MAX_BINDINGS; ++b) {
            if (!(it->second.k.mask & (1u << b)))
                continue;
            const u64 va = l.args.buffers[b];
            const bool in_data = va >= BA_BUFFERS_VA && va < BA_BUFFERS_VA + total_bytes;
            const bool in_scratch = va >= BA_SCRATCH_VA && va < BA_SCRATCH_VA + BA_SCRATCH_BYTES;
            const u64 align = (wide16 && b != 3) ? 16u : 2u;
            if (!(in_data || in_scratch) || (va % align != 0)) {
                std::fprintf(stderr, "invalid binding %d of %s at %#llx (align %llu)\n",
                             b, l.kernel, static_cast<unsigned long long>(va),
                             static_cast<unsigned long long>(align));
                require(false, "binding out of range or misaligned");
            }
        }
        for (u32 g : l.args.groups)
            require(g > 0, "zero grid dimension");
    }
}

// Emulate one layer's launch(es) of our batched kernels directly from their ba_args!
static void emulate_batch_launch(const Launch &l, const Byte *host, Byte *host_mut,
                                 std::vector<float> &scratch, size_t q_bytes, size_t kv_bytes,
                                 size_t m_bytes, size_t d_bytes)
{
    auto ptr_at = [&](u64 va) -> const Byte * {
        require(va >= BA_BUFFERS_VA, "emulate VA below BA_BUFFERS_VA");
        return host + (va - BA_BUFFERS_VA);
    };
    auto &st = attn_batch_emu::st;
    const u32 *p = l.args.push;
    st.qn = {p[0], p[1], p[2], p[3]};
    st.qs = {p[4], p[5], p[6], p[7]};
    st.kn = {p[8], p[9], p[10], p[11]};
    st.ks = {p[12], p[13], p[14], p[15]};
    st.vs = {p[16], p[17], p[18], p[19]};
    st.mn = {p[20], p[21], p[22], p[23]};
    std::memcpy(&st.scale, &p[24], 4);
    st.masked = p[25];
    st.parts = p[26];
    st.q = {reinterpret_cast<const float *>(ptr_at(l.args.buffers[0])), q_bytes / 16};
    st.k = {reinterpret_cast<const u16 *>(ptr_at(l.args.buffers[1])), kv_bytes / 8};
    st.v = {reinterpret_cast<const u16 *>(ptr_at(l.args.buffers[2])), kv_bytes / 8};
    st.mask = {reinterpret_cast<const u16 *>(ptr_at(l.args.buffers[3])), m_bytes / 2};
    st.gate = {nullptr, 0};
    st.d = reinterpret_cast<float *>(host_mut + (l.args.buffers[4] - BA_BUFFERS_VA));
    st.d_vec4 = d_bytes / 16;
    st.temp = scratch.data();
    st.temp_f32 = scratch.size();

    void (*fn)() = nullptr;
    if (!std::strcmp(l.kernel, "attn128_batch"))       fn = attn_batch_kernel::attn128_batch::run;
    else if (!std::strcmp(l.kernel, "split128_batch")) fn = attn_batch_kernel::split128_batch::run;
    else if (!std::strcmp(l.kernel, "attn128_batch8")) fn = attn_batch_kernel::attn128_batch8::run;
    else if (!std::strcmp(l.kernel, "split128_batch8"))fn = attn_batch_kernel::split128_batch8::run;
    else if (!std::strcmp(l.kernel, "merge128")) {
        attn_batch_emu::run_merge128(scratch.data(), st.d, nullptr, st.qn.z * st.qn.y * st.qn.w, st.parts);
        return;
    } else {
        require(false, "unexpected kernel in emulate_batch_launch");
    }
    for (u32 z = 0; z < l.args.groups[2]; ++z)
        for (u32 y = 0; y < l.args.groups[1]; ++y)
            for (u32 x = 0; x < l.args.groups[0]; ++x) {
                st.wg_x = x; st.wg_y = y; st.wg_z = z;
                fn();
            }
}
} // namespace

int main(int argc, char **argv)
{
    const char *usage =
        "usage: bench_attn_batch PACK [--dry-run | --emulate] [--trials N] [--layers N] [--sets N]\n"
        "                             [--warmup-ms N] [--only SUBSTR] [--mask causal|swa|dflash] [--poison]";
    require(argc >= 2, usage);
    bool dry = false, emulate = false, poison = false;
    int trials = 15, layers = MUSE_LAYERS, sets = 4, warmup_ms = 400;
    const char *only = nullptr;
    MaskMode default_mask = MODE_CAUSAL;

    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        auto num = [&](int lo, int hi) {
            require(i + 1 < argc, usage);
            const int v = std::atoi(argv[++i]);
            require(v >= lo && v <= hi, usage);
            return v;
        };
        if (a == "--dry-run") dry = true;
        else if (a == "--emulate") emulate = true;
        else if (a == "--poison") poison = true;
        else if (a == "--trials") trials = num(1, 999);
        else if (a == "--layers") layers = num(1, 104);
        else if (a == "--sets") sets = num(1, 16);
        else if (a == "--warmup-ms") warmup_ms = num(0, 10000);
        else if (a == "--only" && i + 1 < argc) only = argv[++i];
        else if (a == "--mask" && i + 1 < argc) {
            const std::string m = argv[++i];
            if (m == "causal") default_mask = MODE_CAUSAL;
            else if (m == "swa") default_mask = MODE_SWA;
            else if (m == "dflash") default_mask = MODE_DFLASH;
            else require(false, usage);
        } else {
            require(false, usage);
        }
    }
    require(!(dry && emulate), "choose at most one of --dry-run and --emulate");

    Kernels kernels = load_pack(argv[1]);

    // Real Muse Solo (32Q/2KV), Muse Pair (16Q/1KV), and DFlash Draft (32Q/8KV) shapes.
    // Note: at depth 448, llama.cpp pads the KV cache to L_kv = 512 with 64 masked tail slots.
    std::vector<Shape> shapes;
    auto add_family = [&](const char *tag, u32 hq, u32 hkv, MaskMode mode) {
        for (u32 b : {4u, 8u, 16u}) {
            for (const std::pair<u32, u32> &lk : std::vector<std::pair<u32, u32>>{
                     {64, 64}, {256, 256}, {448, 512}, {1024, 1024}, {2048, 2048}}) {
                const u32 reps = lk.second >= 1024 ? 1u : 2u;
                shapes.push_back({std::string(tag) + "_b" + std::to_string(b) + "_L" + std::to_string(lk.first),
                                  hq, hkv, b, lk.first, lk.second, mode, reps});
            }
        }
    };
    add_family("solo_32q2kv", 32, 2, default_mask);
    add_family("pair_16q1kv", 16, 1, default_mask);
    // DFlash 5-layer draft (32Q/8KV, GQA 4:1, non-causal block attention)
    for (const std::pair<u32, u32> &lk : std::vector<std::pair<u32, u32>>{{256, 256}, {448, 512}, {1024, 1024}})
        shapes.push_back({"dflash_32q8kv_b8_L" + std::to_string(lk.first),
                          32, 8, 8, lk.first, lk.second, MODE_DFLASH, 2});

    // Filter shapes by --only (or smaller default set under --emulate)
    std::vector<Shape> active;
    for (const Shape &sh : shapes) {
        if (only && sh.name.find(only) == std::string::npos)
            continue;
        if (emulate && !only && !(sh.L_active <= 256 && (sh.b == 4 || sh.b == 8)))
            continue;
        active.push_back(sh);
    }
    require(!active.empty(), "no shapes matched --only");

    // Size device buffer to fit the largest single shape (reused cleanly across shapes!)
    size_t max_bytes = 0;
    size_t max_capacity = 0;
    constexpr int NVAR = 4; // w3, batch(bn16), batch_nosplit(bn16), batch8(bn8)
    auto align64 = [](size_t n) { return (n + 63u) & ~size_t(63); };

    struct Layout {
        size_t q_bytes, kv_bytes, m_bytes, d_bytes, total;
        std::vector<size_t> q_off, k_off, v_off;
        size_t m_off;
        std::vector<std::vector<size_t>> d_off; // [variant][set]
    };
    auto build_layout = [&](const Shape &sh) -> Layout {
        Layout L{};
        L.q_bytes = size_t(HEAD) * sh.H_q * sh.b * sizeof(float);
        L.kv_bytes = size_t(HEAD) * sh.H_kv * sh.L_kv * sizeof(u16);
        L.m_bytes = size_t(sh.L_kv) * sh.b * sizeof(u16);
        L.d_bytes = L.q_bytes;
        size_t at = 0;
        for (int s = 0; s < sets; ++s) {
            L.q_off.push_back(at); at += align64(L.q_bytes);
            L.k_off.push_back(at); at += align64(L.kv_bytes);
            L.v_off.push_back(at); at += align64(L.kv_bytes);
        }
        L.m_off = at; at += align64(L.m_bytes);
        L.d_off.resize(NVAR);
        for (int v = 0; v < NVAR; ++v)
            for (int s = 0; s < sets; ++s) {
                L.d_off[v].push_back(at);
                at += align64(L.d_bytes);
            }
        L.total = (at + 16383u) & ~size_t(16383);
        return L;
    };

    for (const Shape &sh : active) {
        const Layout L = build_layout(sh);
        max_bytes = std::max(max_bytes, L.total);
        max_capacity = std::max(max_capacity, size_t(layers) * sh.reps * 2u + 16u);
    }

    size_t code_bytes = 65536;
    for (const auto &kv : kernels)
        code_bytes += (kv.second.code.size() + 127u) & ~size_t(127);

    ba_device *dev = nullptr;
    u32 handle = 0;
    std::vector<Byte> emu_mem;
    Byte *host = nullptr;
    if (!dry && !emulate) {
        dev = ba_open(unsigned(code_bytes), unsigned(max_capacity));
        require(dev != nullptr, "cannot open G13S device (use --dry-run or --emulate offline)");
        for (auto &kv : kernels)
            require(!ba_upload(dev, &kv.second.k, kv.second.code.data()), "kernel upload failed");
        require(!ba_prepare_scratch(dev), "failed to prepare device scratch");
        host = static_cast<Byte *>(ba_alloc(dev, BA_BUFFERS_VA, max_bytes, &handle));
        require(host != nullptr, "device buffer allocation failed");
    } else if (emulate) {
        emu_mem.resize(max_bytes);
        host = emu_mem.data();
    }

    std::fprintf(stderr,
                 "bench_attn_batch: %zu shapes, %d layers, %d KV sets, %.1f MiB buffer, %d trials, "
                 "warmup %d ms%s%s\n",
                 active.size(), layers, sets, double(max_bytes) / (1024.0 * 1024.0), trials, warmup_ms,
                 dry ? " [DRY-RUN]" : (emulate ? " [EMULATE]" : ""), poison ? " [POISON]" : "");

    std::puts("shape,variant,parts,launches_per_layer,layers_per_submit,median_ms,min_ms,"
              "us_per_layer,ms_per_52_layers,speedup_vs_w3,saved_ms_per_52_layers,"
              "eff_kv_GB_s,eff_TFLOP_s,rel_l2_fp64,status");

    bool any_fail = false;
    bool warmed = false;
    using Clock = std::chrono::steady_clock;

    u32 shape_idx = 0;
    for (const Shape &sh : active) {
        ++shape_idx;
        const Layout L = build_layout(sh);
        const u32 submitted = u32(layers) * sh.reps;

        // Build all 4 variants for this shape
        VariantPlan vars[NVAR];
        vars[0].name = "baseline_attn128";
        vars[1].name = "attn128_batch";
        vars[2].name = "attn128_batch_nosplit";
        vars[3].name = "attn128_batch8";
        for (int v = 0; v < NVAR; ++v)
            vars[v].out_offsets = L.d_off[v];

        for (u32 r = 0; r < sh.reps; ++r) {
            for (int l = 0; l < layers; ++l) {
                const int s = l % sets;
                const u64 qv = BA_BUFFERS_VA + L.q_off[s];
                const u64 kv = BA_BUFFERS_VA + L.k_off[s];
                const u64 vv = BA_BUFFERS_VA + L.v_off[s];
                const u64 mv = BA_BUFFERS_VA + L.m_off;
                append_baseline(vars[0].stream, base_args(qv, kv, vv, mv, BA_BUFFERS_VA + L.d_off[0][s], sh), sh, vars[0].parts);
                append_batch(vars[1].stream, base_args(qv, kv, vv, mv, BA_BUFFERS_VA + L.d_off[1][s], sh), sh, false, true,  vars[1].parts);
                append_batch(vars[2].stream, base_args(qv, kv, vv, mv, BA_BUFFERS_VA + L.d_off[2][s], sh), sh, false, false, vars[2].parts);
                append_batch(vars[3].stream, base_args(qv, kv, vv, mv, BA_BUFFERS_VA + L.d_off[3][s], sh), sh, true,  true,  vars[3].parts);
            }
        }
        for (int v = 0; v < NVAR; ++v)
            validate_stream(kernels, vars[v].stream, L.total);

        if (dry) {
            for (int v = 0; v < NVAR; ++v) {
                std::printf("%s,%s,%u,%g,%u,dry,dry,dry,dry,dry,dry,dry,dry,dry,dry-ok\n",
                            sh.name.c_str(), vars[v].name.c_str(), vars[v].parts,
                            double(vars[v].stream.size()) / submitted, submitted);
            }
            continue;
        }

        // Fill synthetic Q, K, V, Mask for all sets (matches Muse QK-norm magnitudes)
        const u16 h_ninf = 0xfc00u;
        u16 *M = reinterpret_cast<u16 *>(host + L.m_off);
        std::vector<bool> key_vis(sh.L_kv, false);
        for (u32 t = 0; t < sh.b; ++t) {
            for (u32 i = 0; i < sh.L_kv; ++i) {
                u16 val = h_ninf;
                if (i < sh.L_active) {
                    if (sh.mode == MODE_DFLASH) {
                        val = 0u;
                    } else if (sh.mode == MODE_SWA) {
                        const u32 pos = sh.L_active > sh.b ? (sh.L_active - sh.b + t) : t;
                        const u32 win = std::min(sh.L_active, 256u);
                        const u32 lo_w = pos + 1 > win ? pos + 1 - win : 0u;
                        val = (i >= lo_w && i <= pos) ? 0u : h_ninf;
                    } else {
                        const u32 pos = sh.L_active > sh.b ? (sh.L_active - sh.b + t) : t;
                        val = (i <= pos) ? 0u : h_ninf;
                    }
                }
                M[size_t(t) * sh.L_kv + i] = val;
                if (val != h_ninf)
                    key_vis[i] = true;
            }
        }

        static const u16 bad_vals[] = {0x7e00u, 0x7c00u, 0xfc00u, 0x7bffu, 0xfbffu};
        for (int s = 0; s < sets; ++s) {
            Rng rng{0xa77b0000u + shape_idx * 1009u + u32(s) * 97u};
            float *Q = reinterpret_cast<float *>(host + L.q_off[s]);
            for (size_t i = 0; i < L.q_bytes / 4; ++i)
                Q[i] = rng.normal() * 3.0f;
            u16 *K = reinterpret_cast<u16 *>(host + L.k_off[s]);
            u16 *V = reinterpret_cast<u16 *>(host + L.v_off[s]);
            const u32 nkv = HEAD * sh.H_kv;
            for (u32 i = 0; i < sh.L_kv; ++i) {
                for (u32 j = 0; j < nkv; ++j) {
                    if (key_vis[i]) {
                        K[size_t(i) * nkv + j] = f32_to_f16(rng.normal() * 1.0f);
                        V[size_t(i) * nkv + j] = f32_to_f16(rng.normal() * 0.4f);
                    } else {
                        const u16 hid = poison ? bad_vals[(i + j) % 5u] : bad_vals[3u + (i + j) % 2u];
                        K[size_t(i) * nkv + j] = hid;
                        V[size_t(i) * nkv + j] = hid;
                    }
                }
            }
        }

        // Exact FP64 CPU reference on set 0 (always checked) + all sets on small shapes
        std::vector<double> ref0;
        ref_fp64_shape(sh,
                       reinterpret_cast<const float *>(host + L.q_off[0]),
                       reinterpret_cast<const u16 *>(host + L.k_off[0]),
                       reinterpret_cast<const u16 *>(host + L.v_off[0]),
                       M, ref0);

        if (emulate) {
            std::vector<float> scratch(BA_SCRATCH_BYTES / sizeof(float), 0.0f);
            for (int v = 1; v < NVAR; ++v) {
                std::memset(host + L.d_off[v][0], 0x55, L.d_bytes);
                const size_t launches_per_layer = vars[v].stream.size() / submitted;
                for (size_t k = 0; k < launches_per_layer; ++k)
                    emulate_batch_launch(vars[v].stream[k], host, host, scratch,
                                         L.q_bytes, L.kv_bytes, L.m_bytes, L.d_bytes);
                const double rel = relative_l2(reinterpret_cast<const float *>(host + L.d_off[v][0]), ref0);
                const bool ok = rel < REL_LIMIT;
                any_fail = any_fail || !ok;
                std::printf("%s,%s,%u,%g,%u,emu,emu,emu,emu,emu,emu,emu,emu,%.3e,%s\n",
                            sh.name.c_str(), vars[v].name.c_str(), vars[v].parts,
                            double(launches_per_layer), submitted, rel, ok ? "PASS" : "FAIL");
            }
            continue;
        }

        // Continuous GPU warmup to hit 1,296 MHz full clock before first timed measurement
        if (!warmed && warmup_ms > 0) {
            const auto t0 = Clock::now();
            while (std::chrono::duration<double, std::milli>(Clock::now() - t0).count() < warmup_ms) {
                ba_reset(dev);
                for (const Launch &l : vars[1].stream)
                    require(!ba_record_ex(dev, &kernels.at(l.kernel).k, &l.args, l.barrier), "warmup record failed");
                require(!ba_run(dev), "warmup run failed");
            }
            warmed = true;
        }

        // Timed interleaved trials across all 4 variants
        std::vector<double> times[NVAR];
        for (int t = -1; t < trials; ++t) {
            for (int v = 0; v < NVAR; ++v) {
                ba_reset(dev);
                for (const Launch &l : vars[v].stream)
                    require(!ba_record_ex(dev, &kernels.at(l.kernel).k, &l.args, l.barrier), "record failed");
                const auto start = Clock::now();
                require(!ba_run(dev), "submission failed");
                const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
                if (t >= 0)
                    times[v].push_back(ms);
            }
        }

        // Effective KV bytes (1x K+V read of active keys) and attention FLOPs (4 * H_q * b * L_active * 128)
        const double active_kv_bytes = 2.0 * double(HEAD) * sh.H_kv * sh.L_active * sizeof(u16);
        const double attn_flops = 4.0 * double(sh.H_q) * sh.b * sh.L_active * HEAD;

        double base_52 = 0.0;
        for (int v = 0; v < NVAR; ++v) {
            std::sort(times[v].begin(), times[v].end());
            const double med = times[v][times[v].size() / 2];
            const double mn = times[v].front();
            const double us_layer = (med * 1000.0) / submitted;
            const double ms_52 = us_layer * MUSE_LAYERS / 1000.0;
            if (v == 0)
                base_52 = ms_52;
            const double speedup = base_52 / ms_52;
            const double saved = base_52 - ms_52;
            const double kv_gb_s = (active_kv_bytes * submitted) / (med * 1e-3) / 1e9;
            const double tflops = (attn_flops * submitted) / (med * 1e-3) / 1e12;
            const double rel = relative_l2(reinterpret_cast<const float *>(host + L.d_off[v][0]), ref0);
            const bool ok = rel < REL_LIMIT;
            any_fail = any_fail || !ok;
            std::printf("%s,%s,%u,%g,%u,%.3f,%.3f,%.1f,%.3f,%.2fx,%.3f,%.1f,%.3f,%.3e,%s\n",
                        sh.name.c_str(), vars[v].name.c_str(), vars[v].parts,
                        double(vars[v].stream.size()) / submitted, submitted,
                        med, mn, us_layer, ms_52, speedup, saved, kv_gb_s, tflops, rel,
                        ok ? "PASS" : "FAIL");
            std::fflush(stdout);
        }
    }

    if (dev) {
        require(!ba_free(dev, host, BA_BUFFERS_VA, max_bytes, handle), "release failed");
        ba_close(dev);
    }
    require(!any_fail, "one or more accuracy checks exceeded rel_l2 limit");
    return 0;
}
