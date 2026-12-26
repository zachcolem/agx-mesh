// SPDX-License-Identifier: MIT
// Offline check of the GGML_AGX_FAST_PREFILL dispatch (BA_G13). The real Plan::node plans dense
// matmuls on a mock device. Every plan must compute each input column exactly once, in steps whose
// kernel, push block, grid and work fit together. What else it must be depends on the setting,
// which is parsed again here so that the expectations do not come from the code under test:
//   - "fixed" or a named tile: the kernels the setting names wherever they fit, with one pass over
//     the weights per column group;
//   - otherwise the plans are the model's (mmr-plan.h), and with the plain setting "1" the shapes
//     timed on an M1 Pro must get the plan that was fastest there, and the shapes of Muse split
//     over two Macs and of the DFlash drafter the plans listed below.
// The mmr steps of small products then run in the CPU lane emulator with the push constants,
// buffers and grid the backend chose, against a double-precision product. With "gu" a gate + up +
// SwiGLU graph must become fused kernels, which run in the emulator too; without it, and for
// graphs the fused kernels may not take, it must not.
//
// Two other settings change which products these kernels get, and are parsed here as well:
//   - GGML_AGX_DFLASH_TURBO=1 halves the floor of a megabyte of weights for Q4_0, the format of the
//     DFlash drafter (the fused kernels keep the megabyte). And it has a gate + up + SwiGLU graph fused
//     where the result overlaps the input, which is how ggml places every FFN of the drafter: the
//     input, if the device's scratch holds it, goes there in one linear_copy and the fused kernels
//     read it from there;
//   - GGML_AGX_DEQUANT_GEMM gives the whole passes of the products it takes to the decode-once
//     kernels of dqg.comp first: the dispatches of dqg-plan.h in order (test_dqg_dispatch checks what
//     they are bound to), then the columns left over as a batch of their own, planned as above.
//     Which products it takes is written here from the description of the setting: without `all`
//     only those the shape gate lets through, so the dense products of Muse must go where the
//     timings of an M1 Pro put them (the table below), and with `all` every one of them is taken.
//     A gate + up + SwiGLU graph is not fused where the setting takes the two products.
//
//   GGML_AGX_FAST_PREFILL=<value> [GGML_AGX_DFLASH_TURBO=1] [GGML_AGX_DEQUANT_GEMM=<value>]
//       test_mmr_dispatch [PACK] [--trace | --plans] [--other-chip]
// With GGML_AGX_FAST_PREFILL unset, no plan may contain an mmr kernel. With a pack the mock device
// offers that pack's kernels, otherwise the names this test needs. --trace prints the kernels of
// every plan. --plans prints every dispatch in the form bench_mmr --plans prints its own, to compare
// the two (a fused FFN as "plan <format> <K> <N> <columns> gu"), and leaves the emulator out.
// The mock chip is an M1 Pro. With --other-chip it is one of the opt-in chips that load the same
// pack: whatever the three settings are, the plans must be those of all of them unset.
#include "mmr_check.h"

// The plugin's entry point is not built here, so nothing uses it.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#include "backend.cpp"
#pragma GCC diagnostic pop
#include <fstream>

// Planning never reaches the device.
[[noreturn]] static int reached(const char *function)
{
    printf("the planner called %s\n", function);
    exit(1);
}
static bool other_chip = false;
extern "C" {
// The policies of chips.def: an M1 Pro, or a chip the runtime has to be told to try.
enum ba_policy ba_feature_policy(const ba_device *, enum ba_feature feature)
{
    if (other_chip)
        return feature == BA_KERNEL_TUNING ? BA_EXPERIMENTAL : BA_OFF;
    return feature == BA_FAST_DENSE ? BA_EXPERIMENTAL : BA_AUTO;
}
void ba_close(ba_device *) {}
int ba_drm_fd(const ba_device *) { return -1; }
int ba_free(ba_device *, void *, uint64_t, size_t, uint32_t) { reached("ba_free"); }
int ba_drain(ba_device *) { reached("ba_drain"); }
int ba_queue_many(ba_device *, const ba_span *, unsigned) { reached("ba_queue_many"); }
}
// Planning asks the device for two things only. Its scratch at BA_SCRATCH_VA, where
// GGML_AGX_DFLASH_TURBO=1 has the input of a fused gate + up + SwiGLU graph staged: counted here, and
// every graph checks that the planner asked exactly when it had to.
static unsigned scratch_prepared;
extern "C" int ba_prepare_scratch(ba_device *)
{
    ++scratch_prepared;
    return 0;
}
// And the scratch of GGML_AGX_DEQUANT_GEMM, once, where that setting takes a product.
static std::vector<uint64_t> scratch_vas;
extern "C" void *ba_alloc(ba_device *, uint64_t va, size_t bytes, uint32_t *handle)
{
    static std::vector<uint8_t> memory;
    if (!scratch_vas.empty())
        reached("ba_alloc for a second scratch");
    scratch_vas.push_back(va);
    memory.assign(bytes, 0);
    *handle = 1;
    return memory.data();
}

namespace {
using mmr_check::Kernel;
using mmr_check::Matrix;

constexpr u64 va_base = 0x100000000ull;

struct Setting {
    bool on = false, mm_q4k = false, mm_q8 = false, fixed = false, gu = false, wide = true;
    bool plain = false;                // exactly "1"
    bool turbo = false;                // GGML_AGX_DFLASH_TURBO=1
    int order = -1;                    // 1: column groups along X in every step, 0: never
    u32 prec = 0, min_cols = 2;
    std::string q4k, q8, q40, fused;   // a chosen tile, as "<rows>x<columns>"
};
Setting setting()
{
    Setting s;
    // On another chip the variables change nothing: what is expected is what is expected without them.
    const char *turbo = getenv("GGML_AGX_DFLASH_TURBO");
    s.turbo = turbo && !strcmp(turbo, "1") && !other_chip;
    const char *e = getenv("GGML_AGX_FAST_PREFILL");
    if (!e || !*e || !strcmp(e, "0") || other_chip)
        return s;
    s.on = true;
    s.plain = !strcmp(e, "1");
    std::string rest = e;
    while (!rest.empty()) {
        const size_t comma = rest.find(',');
        const std::string option = rest.substr(0, comma);
        rest = comma == std::string::npos ? "" : rest.substr(comma + 1);
        if (option == "mm")
            s.mm_q4k = s.mm_q8 = true;
        else if (option == "mm=q4k" || option == "all=q8")
            s.mm_q4k = true;
        else if (option == "mm=q8" || option == "all=q4k")
            s.mm_q8 = true;
        else if (option == "fixed")
            s.fixed = true;
        else if (option == "gu")
            s.gu = true;
        else if (option == "split")
            s.prec = 1;
        else if (option == "half")
            s.prec = 2;
        else if (option == "c8")
            s.wide = false;
        else if (option == "swap")
            s.order = 1;
        else if (option == "noswap")
            s.order = 0;
        else if (option.compare(0, 4, "min=") == 0)
            s.min_cols = std::max(2, atoi(option.c_str() + 4));
        else if (option.compare(0, 4, "q4k=") == 0)
            s.q4k = option.substr(4);
        else if (option.compare(0, 3, "q8=") == 0)
            s.q8 = option.substr(3);
        else if (option.compare(0, 4, "q40=") == 0)
            s.q40 = option.substr(4);
        else if (option.compare(0, 3, "gu=") == 0) {
            s.fused = option.substr(3);
            s.gu = true;
        }
    }
    if (s.fixed && s.order < 0)
        s.order = 0;
    return s;
}

// mmr.comp's number of a weight format, 0 for the others.
int fmt_of(ggml_type type)
{
    return type == GGML_TYPE_Q4_K ? 4 : type == GGML_TYPE_Q8_0 ? 8 : type == GGML_TYPE_Q4_0 ? 40 : 0;
}

struct Product {
    ggml_type type;
    u32 k, n, tokens;
    size_t row_bytes() const { return ggml_row_size(type, k); }
    size_t weight_bytes() const { return row_bytes() * n; }
    // Offsets of the three tensors in one buffer.
    size_t x_at() const { return (weight_bytes() + 63) & ~size_t(63); }
    size_t y_at() const { return x_at() + ((size_t(tokens) * k * 4 + 63) & ~size_t(63)); }
    size_t bytes() const { return y_at() + size_t(tokens) * n * 4; }
    // The kernels of mmr.comp can take it: a megabyte of weights or more. GGML_AGX_DFLASH_TURBO=1 makes
    // that half a megabyte for Q4_0, so that the drafter's 936 KiB projections (K 6656, 256 rows) get
    // these kernels too. (This check asked for the megabyte whatever that switch said, and so failed on
    // q4_0 k=6656 n=256 whenever the two settings were on together.)
    bool fits(const Setting &s) const
    {
        const int fmt = fmt_of(type);
        return s.on && fmt && tokens >= s.min_cols && k % (fmt == 4 ? 256 : fmt == 8 ? 32 : 64) == 0 &&
               weight_bytes() >= (fmt == 40 && s.turbo ? 1u << 19 : 1u << 20);
    }
    // Two to four Q8_0 columns of these widths have kernels of their own, which the backend prefers.
    bool own_kernel() const
    {
        return type == GGML_TYPE_Q8_0 && tokens <= 4 && n % 2 == 0 &&
               (k == 256 || k == 512 || k == 2048 || k == 4096 || k == 8192);
    }
    // Of these mv_q8_0_tile4_4, which gives way to a tile that is modelled faster or is named.
    bool tile4() const
    {
        return own_kernel() && tokens == 4 && n % 4 == 0 && ((k == 2048 && n >= 4096) || (k == 4096 && n >= 2048));
    }
    // mm_* could take whole tiles of 32 columns.
    bool blocks32() const { return type != GGML_TYPE_Q4_0 && tokens >= 32 && n % 64 == 0 && k % 256 == 0; }
};

const char *name_of(const Device &d, const ba_kernel *kernel)
{
    for (const auto &entry : d.shaders)
        if (&entry.second == kernel)
            return entry.first.c_str();
    return "?";
}
bool starts(const char *name, const char *prefix)
{
    return !strncmp(name, prefix, strlen(prefix));
}
const Kernel *kernel_named(const std::string &name)
{
    for (const Kernel &kn : mmr_check::kernels)
        if (name == kn.name)
            return &kn;
    return nullptr;
}
// "mmr_q4k_f32_", "mmr_q40_f32_gate_up_glu_": what the name of every kernel for the product starts with.
std::string family(const Setting &s, ggml_type type, bool fused)
{
    static const char *const operands[] = {"f32", "split", "half"};
    const int fmt = fmt_of(type);
    return std::string(fmt == 4 ? "mmr_q4k_" : fmt == 8 ? "mmr_q8_" : "mmr_q40_") +
           operands[fmt == 40 || fused ? 0 : s.prec] + (fused ? "_gate_up_glu_" : "_");
}

// The 8-column and the 16-column kernel a setting that names its tiles uses for this product.
struct Named {
    const Kernel *narrow = nullptr, *wide = nullptr;
    bool any() const { return narrow || wide; }
};
Named named(const Setting &s, ggml_type type, u32 n, bool fused)
{
    Named e;
    const int fmt = fmt_of(type);
    const std::string names = family(s, type, fused);
    auto usable = [&](const std::string &tile) {
        const Kernel *kn = kernel_named(names + tile);
        return kn && n % kn->rows == 0 && (s.wide || kn->cols == 8) ? kn : nullptr;
    };
    const std::string &chosen = fused ? s.fused : fmt == 4 ? s.q4k : fmt == 8 ? s.q8 : s.q40;
    if (!chosen.empty()) {
        const Kernel *kn = usable(chosen);
        (kn && kn->cols == 16 ? e.wide : e.narrow) = kn;
        return e;
    }
    e.narrow = usable(fmt == 8 ? "32x8" : "16x8");
    if (e.narrow)
        e.wide = usable(fmt == 8 ? "32x16" : "16x16");
    return e;
}
bool names_tile(const Setting &s, ggml_type type, bool fused)
{
    const int fmt = fmt_of(type);
    return !(fused ? s.fused : fmt == 4 ? s.q4k : fmt == 8 ? s.q8 : s.q40).empty();
}

// The plans of the plain setting "1" for the shapes that matter, as --trace prints them.
struct Pinned {
    ggml_type type;
    u32 k, n, tokens;
    const char *plan;
};
const Pinned pinned[] = {
    // Fastest of the plans bench_mmr timed on an M1 Pro. With one column group the
    // two grid orders are the same work and measured within 1.5%: the plan keeps row tiles along X.
    {GGML_TYPE_Q4_K, 6656, 19968, 4, "mmr_q4k_f32_16x8[4]"},
    {GGML_TYPE_Q4_K, 6656, 19968, 8, "mmr_q4k_f32_32x8[8]"},
    {GGML_TYPE_Q4_K, 6656, 19968, 16, "mmr_q4k_f32_16x16[16]"},
    {GGML_TYPE_Q4_K, 6656, 19968, 128, "mmr_q4k_f32_16x16[128]"},
    {GGML_TYPE_Q4_K, 6656, 19968, 184, "mmr_q4k_f32_16x16[176] + mmr_q4k_f32_32x8[8]"},
    {GGML_TYPE_Q4_K, 19968, 6656, 4, "mmr_q4k_f32_16x8[4]"},
    {GGML_TYPE_Q4_K, 19968, 6656, 16, "mmr_q4k_f32_16x16[16]"},
    {GGML_TYPE_Q4_K, 19968, 6656, 128, "mmr_q4k_f32_32x8/swap[128]"},
    {GGML_TYPE_Q4_K, 19968, 6656, 184, "mmr_q4k_f32_32x8/swap[184]"},
    {GGML_TYPE_Q8_0, 6656, 4096, 4, "mmr_q8_f32_16x8[4]"},
    {GGML_TYPE_Q8_0, 6656, 4096, 8, "mmr_q8_f32_16x8[8]"},
    {GGML_TYPE_Q8_0, 6656, 4096, 16, "mmr_q8_f32_16x16[16]"},
    {GGML_TYPE_Q8_0, 6656, 4096, 128, "mmr_q8_f32_32x16/swap[128]"},
    {GGML_TYPE_Q8_0, 6656, 4096, 184, "mmr_q8_f32_32x16/swap[184]"},
    {GGML_TYPE_Q8_0, 4096, 6656, 4, "mmr_q8_f32_32x8[4]"}, // 231 us; mv_q8_0_tile4_4 378 us
    {GGML_TYPE_Q8_0, 4096, 6656, 16, "mmr_q8_f32_32x16[16]"},
    {GGML_TYPE_Q8_0, 4096, 6656, 128, "mmr_q8_f32_32x16/swap[128]"},
    {GGML_TYPE_Q8_0, 4096, 6656, 184, "mmr_q8_f32_32x16/swap[184]"},
    // Muse split over two Macs: half of the FFN (N = 9984 and K = 9984) and of attn_output (K = 2048).
    // The model's plans, with the measured tiles of the whole matrices.
    {GGML_TYPE_Q4_K, 6656, 9984, 4, "mmr_q4k_f32_16x8[4]"},
    {GGML_TYPE_Q4_K, 6656, 9984, 16, "mmr_q4k_f32_16x16[16]"},
    {GGML_TYPE_Q4_K, 6656, 9984, 184, "mmr_q4k_f32_16x16[176] + mmr_q4k_f32_32x8[8]"},
    {GGML_TYPE_Q4_K, 9984, 6656, 4, "mmr_q4k_f32_16x8[4]"},
    {GGML_TYPE_Q4_K, 9984, 6656, 16, "mmr_q4k_f32_16x16[16]"},
    {GGML_TYPE_Q4_K, 9984, 6656, 184, "mmr_q4k_f32_32x8/swap[184]"},
    {GGML_TYPE_Q8_0, 2048, 6656, 4, "mmr_q8_f32_32x8[4]"},
    {GGML_TYPE_Q8_0, 2048, 6656, 16, "mmr_q8_f32_32x16[16]"},
    {GGML_TYPE_Q8_0, 2048, 6656, 184, "mmr_q8_f32_32x16/swap[184]"},
    // Short matrices keep the kernels they had: Muse's K and V projections have 256 rows.
    {GGML_TYPE_Q8_0, 6656, 256, 4, "tile_q8_0[4]"},
    {GGML_TYPE_Q8_0, 6656, 256, 8, "tile_q8_0[8]"},
    {GGML_TYPE_Q8_0, 6656, 256, 128, "mm_q8_0[128]"},
    // The DFlash drafter (Q4_0): 4, 8 and 16 columns in a draft, 63 to 199 when it takes in a prompt.
    {GGML_TYPE_Q4_0, 6656, 19968, 4, "mmr_q40_f32_32x8[4]"},
    {GGML_TYPE_Q4_0, 6656, 19968, 8, "mmr_q40_f32_32x8[8]"},
    {GGML_TYPE_Q4_0, 6656, 19968, 16, "mmr_q40_f32_16x16[16]"},
    {GGML_TYPE_Q4_0, 19968, 6656, 4, "mmr_q40_f32_16x8[4]"},
    {GGML_TYPE_Q4_0, 19968, 6656, 8, "mmr_q40_f32_32x8[8]"},
    {GGML_TYPE_Q4_0, 19968, 6656, 16, "mmr_q40_f32_16x16[16]"},
    {GGML_TYPE_Q4_0, 6656, 4096, 4, "mmr_q40_f32_16x8[4]"},
    {GGML_TYPE_Q4_0, 6656, 4096, 128, "mmr_q40_f32_16x16[128]"},
    {GGML_TYPE_Q4_0, 4096, 6656, 4, "mmr_q40_f32_32x8[4]"},
    {GGML_TYPE_Q4_0, 6656, 1024, 4, "mmr_q40_f32_8x8[4]"},
    {GGML_TYPE_Q4_0, 6656, 1664, 4, "mmr_q40_f32_8x8[4]"},
    {GGML_TYPE_Q4_0, 6656, 1024, 68, "mmr_q40_f32_16x16[68]"},
    {GGML_TYPE_Q4_0, 33280, 6656, 63, "mmr_q40_f32_16x16[63]"},
    {GGML_TYPE_Q4_0, 33280, 6656, 199, "mmr_q40_f32_32x8/swap[199]"},
    {GGML_TYPE_Q4_0, 256, 202048, 4, "mmr_q40_f32_32x8[4]"},
};

// GGML_AGX_DEQUANT_GEMM as dqg-plan.h parses it (test_dqg checks the parser). Off on another chip,
// whatever it says: first asked after the arguments were read.
const dqg_plan::Options &dqg_setting()
{
    static const dqg_plan::Options o = [] {
        dqg_plan::Options parsed;
        if (!other_chip)
            dqg_plan::parse(getenv("GGML_AGX_DEQUANT_GEMM"), parsed);
        return parsed;
    }();
    return o;
}
// The pack has the kernels of the setting's mode and tile for the format.
bool dqg_kernels(const Device &d, ggml_type type)
{
    const dqg_plan::Options &o = dqg_setting();
    const bool q4k = type == GGML_TYPE_Q4_K, wide = dqg_plan::tile(o) == 32;
    const auto has = [&](const char *name) { return d.shaders.count(name) != 0; };
    if (!o.slab)
        return has("dqg_xh") && has(q4k ? (wide ? "dqg_q4k_32x32" : "dqg_q4k_32x16")
                                        : (wide ? "dqg_q8_32x32" : "dqg_q8_32x16"));
    if (!has(q4k ? "dqg_q4k_slab" : "dqg_q8_slab"))
        return false;
    return o.x32 ? has("dqg_gemm_x32_32x32") : has("dqg_xh") && has(wide ? "dqg_gemm_32x32" : "dqg_gemm_32x16");
}
// The decode-once kernels take the product, as the description of the setting has it: a Q4_K or Q8_0
// matrix of whole 256-wide blocks and whole strips of 32 rows, a megabyte or more, with at least the
// setting's rows, in a batch of at least the setting's columns and of one pass. Without `all` only
// where the shape gate lets it: Q4_K at least as tall as it is wide, from 64 columns; Q8_0 of 6144
// rows or more, with rows no longer than 6656, whose passes of 32 columns are whole chunks of 128 (128
// to 159 columns, 256 to 287, ...).
bool dqg_takes(const Device &d, const Product &p)
{
    const dqg_plan::Options &o = dqg_setting();
    const bool q4k = p.type == GGML_TYPE_Q4_K;
    if (!o.on || !(q4k || p.type == GGML_TYPE_Q8_0) || !(q4k ? o.q4k : o.q8) || !dqg_kernels(d, p.type))
        return false;
    const bool gate = q4k ? p.n >= p.k && p.tokens >= 64
                          : p.n >= 6144 && p.k <= 6656 && p.tokens >= 128 && p.tokens % 128 < 32;
    return p.tokens >= std::max(o.min_cols, dqg_plan::tile(o)) && p.n >= o.min_rows && p.k % 256 == 0 &&
           p.n % 32 == 0 && p.weight_bytes() >= (1u << 20) && p.weight_bytes() <= UINT32_MAX &&
           uint64_t(p.n) * p.tokens <= UINT32_MAX && (o.all || gate);
}

// The dense products of Muse and a 6144-row Q8_0 matrix at the widths bench_dequant_gemm timed them on
// an M1 Pro (2026-12-25): the time of the plan of GGML_AGX_FAST_PREFILL=1 over that of the 32x32 fused
// kernels, and whether a setting that asks the gate takes the product. It takes none that was slower.
struct Measured {
    ggml_type type;
    u32 k, n;
    double speedup[4];
    bool taken[4];
};
const u32 measured_widths[4] = {64, 128, 184, 512};
const Measured measured[] = {
    {GGML_TYPE_Q4_K, 6656, 19968, {1.11, 1.20, 1.11, 1.20}, {true, true, true, true}},     // ffn_gate, ffn_up
    {GGML_TYPE_Q4_K, 19968, 6656, {1.06, 0.76, 1.06, 0.97}, {false, false, false, false}}, // ffn_down
    {GGML_TYPE_Q8_0, 4096, 6656, {1.06, 1.11, 0.99, 1.08}, {false, true, false, true}},    // attn_output
    {GGML_TYPE_Q8_0, 6656, 6144, {0.95, 1.07, 0.96, 1.06}, {false, true, false, true}},
    {GGML_TYPE_Q8_0, 6656, 4096, {0.78, 0.81, 0.75, 0.79}, {false, false, false, false}},
};
// 1 or 0: a cell of that table and whether the gate takes it; -1: not in the table.
int measured_route(const Product &p)
{
    for (const Measured &m : measured)
        for (int i = 0; i < 4; ++i)
            if (m.type == p.type && m.k == p.k && m.n == p.n && measured_widths[i] == p.tokens) {
                MMR_CHECK(!m.taken[i] || m.speedup[i] > 1.0);
                return m.taken[i];
            }
    return -1;
}
// The plans of GGML_AGX_FAST_PREFILL=1 with GGML_AGX_DEQUANT_GEMM=1 (or auto) for the products the gate
// takes of those: the 32x32 fused kernel for the whole passes, as it was timed. The 24 columns left of
// 184 are planned as the model plans a batch of 24 (the timing run, with an earlier fit of that
// model, had mmr_q4k_f32_16x16[16] + mmr_q4k_f32_16x8[8] there).
const Pinned pinned_dqg[] = {
    {GGML_TYPE_Q4_K, 6656, 19968, 64, "dqg_q4k_32x32[64]"},
    {GGML_TYPE_Q4_K, 6656, 19968, 128, "dqg_q4k_32x32[128]"},
    {GGML_TYPE_Q4_K, 6656, 19968, 184, "dqg_q4k_32x32[160] + mmr_q4k_f32_32x8/swap[24]"},
    {GGML_TYPE_Q4_K, 6656, 19968, 512, "dqg_q4k_32x32[512]"},
    {GGML_TYPE_Q8_0, 4096, 6656, 128, "dqg_q8_32x32[128]"},
    {GGML_TYPE_Q8_0, 4096, 6656, 512, "dqg_q8_32x32[512]"},
    {GGML_TYPE_Q8_0, 6656, 6144, 128, "dqg_q8_32x32[128]"},
    {GGML_TYPE_Q8_0, 6656, 6144, 512, "dqg_q8_32x32[512]"},
};

struct Planned {
    std::vector<Step> steps;
    std::vector<const char *> names;
    std::vector<u32> first, cols; // input columns of each step
    std::string line;             // kernel[columns] + ..., adjacent steps of one kernel as one
    u32 taken = 0;                // the columns the decode-once kernels have, in the first steps
};

// One step of mmr.comp: its kernel fits the product, and its push block, grid and work are those of
// `cols` columns in groups of the kernel's. Returns the columns.
u32 check_mmr_step(const Setting &s, const Step &step, const Kernel *kn, u32 k, u32 n, size_t weight_bytes,
                   bool fused)
{
    const ba_args &a = step.args;
    MMR_CHECK(kn && kn->gu == fused && n % kn->rows == 0 && (s.wide || kn->cols == 8));
    const u32 cols = a.push[2], swap = a.push[5];
    const u32 groups = (cols + kn->cols - 1) / kn->cols;
    MMR_CHECK(cols && swap <= 1 && (s.order < 0 || swap == u32(s.order)));
    // The 20-word push block of mmr_push.glsl.
    u32 push[32] = {k, n, cols, k / 4, n, swap, 0x000f000fu, 0x0f0f0f0fu, 0x30303030u,
                    0x4b800000u, 0x4b800000u, 0x3a000000u, 0, 0x35000000u, 0, 0x00f000f0u,
                    0xf000f000u, 0x49800000u, 0x000003f0u, 0x37000000u};
    MMR_CHECK(!memcmp(a.push, push, sizeof push) && sizeof(mmr_emu::Push) == 20 * 4);
    // The grid of row tiles by column groups, and what the budget counts: a pass per column group.
    MMR_CHECK(a.groups[swap ? 1 : 0] == n / kn->rows && a.groups[swap ? 0 : 1] == groups && a.groups[2] == 1);
    MMR_CHECK(step.work == size_t(groups) * weight_bytes * (fused ? 2 : 1));
    MMR_CHECK(groups == 1 || step.work <= command_budget);
    return cols;
}
void add_to_line(std::string &line, std::string &last, u32 &last_cols, const std::string &kernel, u32 cols)
{
    if (kernel == last) {
        line.erase(line.rfind('['));
        last_cols += cols;
    } else {
        line += line.empty() ? "" : " + ";
        line += kernel;
        last = kernel;
        last_cols = cols;
    }
    line += "[" + std::to_string(last_cols) + "]";
}
// One pass over the weights per column group: 16 columns at a time while more than 8 are left.
void check_passes(const Named &want, u32 mmr_cols, u32 narrow_groups, u32 wide_groups)
{
    if (want.wide && want.narrow)
        MMR_CHECK(wide_groups + narrow_groups == (mmr_cols + 15) / 16 && narrow_groups == (mmr_cols % 16 - 1 < 8));
    else if (want.wide)
        MMR_CHECK(wide_groups == (mmr_cols + 15) / 16 && !narrow_groups);
    else
        MMR_CHECK(narrow_groups == (mmr_cols + 7) / 8 && !wide_groups);
}

// One dispatch as bench_mmr --plans prints its own: the kernel, each buffer as a tensor (`letters`,
// which start at `starts`) and an offset into it, the push words up to the last one that is not
// zero, the grid and the work counted against the budget.
void print_step(const char *name, const Step &step, const char *letters, const size_t *starts)
{
    const ba_args &a = step.args;
    printf("  %s", name);
    for (int b = 0; b < 5; ++b) {
        const size_t at = a.buffers[b] - va_base;
        size_t tensor = strlen(letters) - 1;
        while (tensor && at < starts[tensor])
            --tensor;
        if (!a.buffers[b])
            printf(" -");
        else
            printf(" %c+%zu", letters[tensor], at - starts[tensor]);
    }
    int last_word = 31;
    while (last_word > 0 && !a.push[last_word])
        --last_word;
    printf(" push");
    for (int word = 0; word <= last_word; ++word)
        printf("%c%x", word ? ',' : '=', a.push[word]);
    printf(" groups=%u,%u,%u work=%zu\n", a.groups[0], a.groups[1], a.groups[2], step.work);
}

// Plan one product whose tensors live at `base` and check the plan.
Planned plan(const std::shared_ptr<Device> &d, ggml_context *ctx, const Product &p, void *base, int trace_plan)
{
    char what[96];
    snprintf(what, sizeof what, "%s k=%u n=%u tokens=%u", ggml_type_name(p.type), p.k, p.n, p.tokens);
    mmr_check::checking() = what;
    Buffer storage{d, va_base, base, 0};
    ggml_backend_buffer buffer{};
    buffer.buft = &buft;
    buffer.context = &storage;
    buffer.size = p.bytes();
    ggml_tensor *w = ggml_new_tensor_2d(ctx, p.type, p.k, p.n);
    ggml_tensor *x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, p.k, p.tokens);
    ggml_tensor *y = ggml_mul_mat(ctx, w, x);
    // The product is one the backend takes, as it tells ggml before any buffer exists.
    MMR_CHECK(Plan{}.node(y));
    const size_t at[] = {0, p.x_at(), p.y_at()};
    ggml_tensor *const tensors[] = {w, x, y};
    for (int i = 0; i < 3; ++i) {
        tensors[i]->buffer = &buffer;
        tensors[i]->data = static_cast<char *>(base) + at[i];
    }
    Plan planner;
    planner.dev = d.get();
    MMR_CHECK(planner.node(y));
    Planned out;
    out.steps = planner.steps;
    const Setting s = setting();
    const bool tiles_named = s.fixed || names_tile(s, p.type, false);
    const Named want = named(s, p.type, p.n, false);
    const std::string names = family(s, p.type, false);
    u32 tiled = 0, mmr_cols = 0, narrow_groups = 0, wide_groups = 0, last_cols = 0;
    std::string last;
    // The decode-once kernels come first where GGML_AGX_DEQUANT_GEMM takes the product: the dispatches of
    // dqg-plan.h in order, bound to the weights, to the first column of the activations and of the
    // results, and to the one scratch the device was asked for. They compute the whole passes.
    const dqg_plan::Options &dq = dqg_setting();
    size_t lead = 0;
    if (dqg_takes(*d, p)) {
        const int fmt = p.type == GGML_TYPE_Q4_K ? dqg_plan::Q4_K : dqg_plan::Q8_0;
        const dqg_plan::Plan launches = dqg_plan::plan({fmt, p.k, p.n, p.tokens, p.weight_bytes()}, dq, command_budget);
        lead = launches.launches.size();
        if (lead) {
            out.taken = launches.cols;
            MMR_CHECK(out.taken == p.tokens - p.tokens % dqg_plan::tile(dq) && out.steps.size() >= lead &&
                      scratch_vas.size() == 1);
            const u64 bases[] = {0, va_base, va_base + p.x_at(), va_base + p.y_at(), scratch_vas[0]};
            for (size_t i = 0; i < lead; ++i) {
                const dqg_plan::Launch &l = launches.launches[i];
                const char *name = name_of(*d, out.steps[i].kernel);
                MMR_CHECK(!strcmp(name, dqg_plan::name(l.kernel, fmt, l.tile)));
                ba_args bound{};
                for (int b = 0; b < 4; ++b)
                    if (l.buffers[b].base != dqg_plan::NONE)
                        bound.buffers[b] = bases[l.buffers[b].base] + l.buffers[b].offset;
                memcpy(bound.push, &l.push, sizeof l.push);
                memcpy(bound.groups, l.groups, sizeof bound.groups);
                MMR_CHECK(!memcmp(&out.steps[i].args, &bound, sizeof bound) && out.steps[i].work == l.work);
                // To what follows the taken columns are those of the first of these steps.
                out.names.push_back(name);
                out.first.push_back(0);
                out.cols.push_back(i ? 0 : out.taken);
            }
            // The kernel that multiplies, with the columns.
            add_to_line(out.line, last, last_cols, out.names[lead - 1], out.taken);
        }
    }
    // What is left is a batch of its own from the first column not taken: q, of the same matrix.
    const Product q{p.type, p.k, p.n, p.tokens - out.taken};
    const size_t x_at = p.x_at() + size_t(out.taken) * p.k * 4, y_at = p.y_at() + size_t(out.taken) * p.n * 4;
    std::vector<u32> seen(q.tokens, 0);
    for (size_t i = lead; i < out.steps.size(); ++i) {
        const Step &step = out.steps[i];
        const char *name = name_of(*d, step.kernel);
        const ba_args &a = step.args;
        MMR_CHECK(!starts(name, "dqg_") && a.buffers[0] == va_base && a.buffers[1] >= va_base + x_at &&
                  (a.buffers[1] - va_base - x_at) % (size_t(q.k) * 4) == 0);
        const u32 first = u32((a.buffers[1] - va_base - x_at) / (size_t(q.k) * 4));
        u32 cols;
        std::string shown = name;
        if (starts(name, "mmr_")) {
            const Kernel *kn = kernel_named(name);
            MMR_CHECK(q.fits(s) && starts(name, names.c_str()) && !a.buffers[3]);
            cols = check_mmr_step(s, step, kn, q.k, q.n, q.weight_bytes(), false);
            if (tiles_named) {
                MMR_CHECK(kn == want.narrow || kn == want.wide);
                (kn == want.wide ? wide_groups : narrow_groups) += (cols + kn->cols - 1) / kn->cols;
            }
            mmr_cols += cols;
            if (a.push[5])
                shown += "/swap";
        } else if (starts(name, "mm_") || starts(name, "dense_")) {
            cols = a.push[1];
            tiled += cols;
        } else if (starts(name, "tile_"))
            cols = a.groups[1] * 4;
        else if (!strcmp(name, "mv_q4_k") || !strcmp(name, "mv_q8_0") || !strcmp(name, "mv_q4_0") ||
                 !strcmp(name, "mv_f32"))
            cols = a.groups[1];
        else {
            // A kernel made for this exact batch: never for what the decode-once kernels left.
            MMR_CHECK(!out.taken);
            cols = q.tokens;
        }
        MMR_CHECK(a.buffers[2] == va_base + y_at + size_t(first) * q.n * 4 && first + cols <= q.tokens);
        for (u32 c = first; c < first + cols; ++c)
            ++seen[c];
        out.names.push_back(name);
        out.first.push_back(out.taken + first);
        out.cols.push_back(cols);
        add_to_line(out.line, last, last_cols, shown, cols);
    }
    for (u32 c = 0; c < q.tokens; ++c)
        MMR_CHECK(seen[c] == 1);
    if (tiles_named) {
        // The kernels the setting names, wherever they fit: every column of a batch below 32 and of
        // one whose tiles of 32 columns do not stay with mm_*, and otherwise what those leave.
        // A kernel tuned for one four-token product (mv_q8_0_verify_*, under GGML_AGX_Q8_VERIFY and
        // GGML_AGX_Q8V_SEL) comes before mv_q8_0_tile4_4 in the backend and keeps its product. So do
        // the decode-once kernels: the columns they leave never get a kernel made for one exact batch.
        const bool tuned = out.names.size() == 1 && strstr(out.names[0], "_verify_");
        const bool own = !out.taken && q.own_kernel() && (tuned || !(q.tile4() && !s.fixed && s.min_cols <= 4));
        const bool any = q.fits(s) && want.any() && !own;
        const bool whole = !(q.type == GGML_TYPE_Q4_K ? s.mm_q4k : q.type == GGML_TYPE_Q8_0 && s.mm_q8);
        for (size_t i = lead; i < out.steps.size(); ++i) {
            const bool is = starts(out.names[i], "mmr_");
            const bool tiles = starts(out.names[i], "mm_") || starts(out.names[i], "dense_");
            if (!any)
                MMR_CHECK(!is);
            else if (whole || q.tokens < 32)
                MMR_CHECK(is);
            else if (!tiles)
                MMR_CHECK(is == (q.tokens - tiled >= s.min_cols));
        }
        if (mmr_cols)
            check_passes(want, mmr_cols, narrow_groups, wide_groups);
    } else {
        // The model's plan. Whole tiles of 32 columns stay with mm_* where the setting says so.
        if (s.on && (q.type == GGML_TYPE_Q4_K ? s.mm_q4k : q.type == GGML_TYPE_Q8_0 && s.mm_q8) && q.blocks32())
            MMR_CHECK(tiled == q.tokens - q.tokens % 32);
        // The 64-column tile of GGML_AGX_MM_TILE (mm_q8_0_kqw) is mm_q8_0 to the list.
        std::string line = out.line;
        for (size_t at; (at = line.find("_kqw")) != std::string::npos;)
            line.erase(at, 4);
        // The pinned plans: those of the products the decode-once kernels leave alone, and with the
        // plain settings of both, those of the products they take.
        const char *dqg_text = getenv("GGML_AGX_DEQUANT_GEMM");
        const bool dqg_plain = dqg_text && (!strcmp(dqg_text, "1") || !strcmp(dqg_text, "auto"));
        const Pinned *const pins = out.taken ? pinned_dqg : pinned;
        const size_t count = out.taken ? sizeof pinned_dqg / sizeof *pinned_dqg : sizeof pinned / sizeof *pinned;
        if (s.plain && (!out.taken || dqg_plain))
            for (const Pinned *pin = pins; pin < pins + count; ++pin)
                if (pin->type == p.type && pin->k == p.k && pin->n == p.n && pin->tokens == p.tokens &&
                    line != pin->plan) {
                    printf("%s: the plan is %s, expected %s\n", what, out.line.c_str(), pin->plan);
                    exit(1);
                }
    }
    if (trace_plan == 1)
        printf("%-5s k=%-5u n=%-6u tokens=%-3u  %s\n", ggml_type_name(p.type), p.k, p.n, p.tokens, out.line.c_str());
    if (trace_plan == 2) {
        printf("plan %s %u %u %u\n", ggml_type_name(p.type), p.k, p.n, p.tokens);
        // The scratch of the decode-once kernels, far above every tensor, prints as "s".
        const size_t starts[] = {0, p.x_at(), p.y_at(), scratch_vas.empty() ? 0 : size_t(scratch_vas[0] - va_base)};
        for (size_t i = 0; i < out.steps.size(); ++i)
            print_step(out.names[i], out.steps[i], scratch_vas.empty() ? "wxy" : "wxys", starts);
    }
    return out;
}

// Run the workgroups of one mmr step in the emulator. The step sees its buffers from the addresses it
// was given to the end of each tensor; `arena` is what va_base maps. With `scratch` the step reads its
// input from the device's scratch, of which these are the `scratch_bytes` in use.
void emulate(const Step &step, const Kernel *kernel, uint8_t *arena, size_t weight_bytes, size_t x_end,
             size_t y_end, uint8_t *written, const uint8_t *scratch = nullptr, size_t scratch_bytes = 0)
{
    const ba_args &a = step.args;
    memcpy(&mmr_emu::p, a.push, sizeof mmr_emu::p);
    mmr_emu::ctx = mmr_emu::Context();
    mmr_emu::ctx.weights = arena + (a.buffers[0] - va_base);
    mmr_emu::ctx.weight_bytes = weight_bytes;
    if (a.buffers[3]) {
        mmr_emu::ctx.weights_up = arena + (a.buffers[3] - va_base);
        mmr_emu::ctx.weight_up_bytes = weight_bytes;
    }
    mmr_emu::ctx.input = reinterpret_cast<const float *>(arena + (a.buffers[1] - va_base));
    mmr_emu::ctx.input_floats = (x_end - (a.buffers[1] - va_base)) / 4;
    if (scratch) {
        mmr_emu::ctx.input = reinterpret_cast<const float *>(scratch + (a.buffers[1] - BA_SCRATCH_VA));
        mmr_emu::ctx.input_floats = (scratch_bytes - (a.buffers[1] - BA_SCRATCH_VA)) / 4;
    }
    mmr_emu::ctx.output = reinterpret_cast<float *>(arena + (a.buffers[2] - va_base));
    mmr_emu::ctx.output_floats = (y_end - (a.buffers[2] - va_base)) / 4;
    mmr_emu::ctx.written = written;
    for (u32 gy = 0; gy < a.groups[1]; ++gy)
        for (u32 gx = 0; gx < a.groups[0]; ++gx) {
            mmr_emu::ctx.wg_x = gx;
            mmr_emu::ctx.wg_y = gy;
            kernel->run();
        }
}
// The double-precision products of every row of w with `tokens` columns of x.
std::vector<double> products(const Matrix &w, const std::vector<float> &x, u32 tokens)
{
    std::vector<double> exact(size_t(tokens) * w.n), row(w.k);
    for (u32 r = 0; r < w.n; ++r) {
        mmr_check::dequantize(w, r, row.data(), nullptr);
        for (u32 c = 0; c < tokens; ++c) {
            double sum = 0;
            for (u32 i = 0; i < w.k; ++i)
                sum += row[i] * x[size_t(c) * w.k + i];
            exact[size_t(c) * w.n + r] = sum;
        }
    }
    return exact;
}

// Run a small product: the mmr steps in the emulator, any other step as the exact product.
bool compute(const std::shared_ptr<Device> &d, ggml_context *ctx, const Product &p)
{
    Matrix w = mmr_check::synthetic(fmt_of(p.type), p.k, p.n);
    MMR_CHECK(w.data.size() == p.weight_bytes());
    const std::vector<float> x = mmr_check::activations(p.tokens, p.k);
    std::vector<uint8_t> arena(p.bytes());
    memcpy(arena.data(), w.data.data(), w.data.size());
    memcpy(arena.data() + p.x_at(), x.data(), x.size() * 4);
    float *y = reinterpret_cast<float *>(arena.data() + p.y_at());
    std::fill(y, y + size_t(p.tokens) * p.n, std::numeric_limits<float>::quiet_NaN());
    std::vector<uint8_t> written(size_t(p.tokens) * p.n, 0);
    const std::vector<double> exact = products(w, x, p.tokens);
    const Planned planned = plan(d, ctx, p, arena.data(), 0);
    mmr_check::Error error;
    double limit = 0;
    for (size_t i = 0; i < planned.steps.size(); ++i) {
        const size_t out = size_t(planned.first[i]) * p.n, count = size_t(planned.cols[i]) * p.n;
        if (!starts(planned.names[i], "mmr_")) {
            for (size_t e = out; e < out + count; ++e) {
                y[e] = float(exact[e]);
                ++written[e];
            }
            continue;
        }
        const Kernel *kernel = kernel_named(planned.names[i]);
        limit = std::max(limit, kernel->limit);
        emulate(planned.steps[i], kernel, arena.data(), p.weight_bytes(), p.y_at(), p.bytes(), written.data() + out);
        for (size_t e = out; e < out + count; ++e)
            error.add(y[e], exact[e]);
    }
    bool ok = !error.bad && error.rel() <= limit;
    for (uint8_t count : written)
        ok = ok && count == 1;
    printf("%-5s k=%-4u n=%-4u tokens=%-3u %-50s emulated outputs %-6zu rel L2 %.2e: %s\n", ggml_type_name(p.type),
           p.k, p.n, p.tokens, planned.line.c_str(), error.outputs, error.rel(), ok ? "PASS" : "FAIL");
    return ok;
}

// A graph of gate = Wg x, up = Wu x and SwiGLU(gate, up), as llama.cpp builds an FFN. The backend
// must give it to the fused kernels exactly where the setting and the graph allow. `variant`:
//   0  the FFN                              1  up reads another input
//   2  the gate product has a second reader 3  GEGLU instead of SwiGLU
//   4  the result overlaps the input        5  the two matrices are of different formats
// GGML_AGX_DFLASH_TURBO=1 has variant 4 fused as well, with the input staged in the device's scratch.
// With `run` the fused steps go through the emulator against SwiGLU of the exact products.
size_t staged_graphs;
bool fused(const std::shared_ptr<Device> &d, ggml_context *ctx, ggml_type type, u32 k, u32 n, u32 tokens,
           int variant, bool run, int trace_plan)
{
    char what[112];
    snprintf(what, sizeof what, "gate + up + SwiGLU %s k=%u n=%u tokens=%u variant %d", ggml_type_name(type), k, n,
             tokens, variant);
    mmr_check::checking() = what;
    const Setting s = setting();
    const ggml_type type_up = variant == 5 ? (type == GGML_TYPE_Q4_K ? GGML_TYPE_Q4_0 : GGML_TYPE_Q4_K) : type;
    const size_t weight_bytes = ggml_row_size(type, k) * n, up_bytes = ggml_row_size(type_up, k) * n;
    auto pad = [](size_t bytes) { return (bytes + 63) & ~size_t(63); };
    // Gate weights, up weights, x, a second x, and the three results.
    const size_t x_bytes = size_t(tokens) * k * 4, y_bytes = size_t(tokens) * n * 4;
    const size_t up_at = pad(weight_bytes), x_at = up_at + pad(up_bytes), x2_at = x_at + pad(x_bytes);
    const size_t gate_at = x2_at + pad(x_bytes), upy_at = gate_at + pad(y_bytes), y_at = upy_at + pad(y_bytes);
    const size_t bytes = y_at + y_bytes, y_place = variant == 4 ? x_at + 64 : y_at;
    std::vector<uint8_t> arena(run ? bytes : 0);
    void *base = run ? static_cast<void *>(arena.data()) : reinterpret_cast<void *>(va_base);
    Buffer storage{d, va_base, base, 0};
    ggml_backend_buffer buffer{};
    buffer.buft = &buft;
    buffer.context = &storage;
    buffer.size = bytes;
    ggml_tensor *wg = ggml_new_tensor_2d(ctx, type, k, n), *wu = ggml_new_tensor_2d(ctx, type_up, k, n);
    ggml_tensor *x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, tokens);
    ggml_tensor *x2 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, tokens);
    ggml_tensor *up = ggml_mul_mat(ctx, wu, variant == 1 ? x2 : x), *gate = ggml_mul_mat(ctx, wg, x);
    ggml_tensor *y = variant == 3 ? ggml_geglu_split(ctx, gate, up) : ggml_swiglu_split(ctx, gate, up);
    ggml_cgraph *graph = ggml_new_graph_custom(ctx, 16, false);
    ggml_build_forward_expand(graph, y);
    if (variant == 2)
        ggml_build_forward_expand(graph, ggml_scale(ctx, gate, 2.0f));
    const struct {
        ggml_tensor *t;
        size_t at;
    } placed[] = {{wg, 0}, {wu, up_at}, {x, x_at}, {x2, x2_at}, {gate, gate_at}, {up, upy_at}, {y, y_place}};
    for (const auto &place : placed) {
        place.t->buffer = &buffer;
        place.t->data = static_cast<char *>(base) + place.at;
    }
    int first = -1;
    for (int i = 0; i < ggml_graph_n_nodes(graph) && first < 0; ++i)
        if (ggml_graph_node(graph, i)->op == GGML_OP_MUL_MAT)
            first = i;
    MMR_CHECK(first >= 0 && ggml_graph_node(graph, first + 1)->op == GGML_OP_MUL_MAT &&
              ggml_graph_node(graph, first + 2) == y);
    Plan planner;
    planner.dev = d.get();
    int j = first;
    const unsigned prepared = scratch_prepared;
    const bool took = mmr_gate_up_glu(planner, graph, j);
    const int fmt = fmt_of(type);
    const bool tiles_named = s.fixed || !s.fused.empty();
    const Named want = named(s, type, n, true);
    // Any fused kernel of the format whose rows divide n, unless the setting names the tiles.
    bool has_kernel = false;
    for (const Kernel &kn : mmr_check::kernels)
        has_kernel = has_kernel || (kn.gu && kn.fmt == fmt && n % kn.rows == 0 && (s.wide || kn.cols == 8) &&
                                    d->shaders.count(kn.name));
    // Not where GGML_AGX_DEQUANT_GEMM takes the two products: they go to its kernels one by one. And
    // from a megabyte of weights, whatever GGML_AGX_DFLASH_TURBO says of the plain kernels.
    const bool fits = s.on && s.gu && (fmt == 4 || fmt == 40) && tokens >= s.min_cols &&
                      k % (fmt == 4 ? 256 : 64) == 0 && weight_bytes >= (1u << 20) &&
                      (tiles_named ? want.any() : has_kernel) && !dqg_takes(*d, {type, k, n, tokens});
    // The result over the input: only with GGML_AGX_DFLASH_TURBO=1 and an input the device's scratch
    // holds. The planner asks for the scratch then, and at no other time.
    const bool stages = fits && variant == 4 && s.turbo && x_bytes <= BA_SCRATCH_BYTES;
    const bool staged = stages && d->shaders.count("linear_copy");
    const bool can = fits && (variant == 0 || staged);
    MMR_CHECK(took == can && j == first + (took ? 2 : 0) && (took || planner.steps.empty()));
    MMR_CHECK(scratch_prepared == prepared + (stages ? 1u : 0u));
    if (!took)
        return true;
    std::vector<u32> seen(tokens, 0);
    std::vector<uint8_t> written(run ? size_t(tokens) * n : 0, 0);
    std::string line, last;
    u32 narrow_groups = 0, wide_groups = 0, last_cols = 0;
    const std::string names = family(s, type, true);
    // The staged input comes first: every float of x to the scratch, 32 to a workgroup (tensor.comp as
    // linear_copy reads binding 0 and writes binding 2, as many elements as push word 24 says).
    const u64 x_va = staged ? u64(BA_SCRATCH_VA) : va_base + x_at;
    if (staged) {
        const ba_args &a = planner.steps[0].args;
        const u32 count = tokens * k;
        u32 push[32] = {};
        push[24] = count;
        MMR_CHECK(planner.steps.size() > 1 && !strcmp(name_of(*d, planner.steps[0].kernel), "linear_copy") &&
                  a.buffers[0] == va_base + x_at && a.buffers[1] == va_base + x_at && a.buffers[2] == BA_SCRATCH_VA &&
                  !a.buffers[3] && !a.buffers[4] && !memcmp(a.push, push, sizeof push) &&
                  a.groups[0] == (count + 31) / 32 && a.groups[1] == 1 && a.groups[2] == 1);
        add_to_line(line, last, last_cols, "linear_copy", tokens);
        ++staged_graphs;
    }
    for (size_t i = staged; i < planner.steps.size(); ++i) {
        const Step &step = planner.steps[i];
        const char *name = name_of(*d, step.kernel);
        const ba_args &a = step.args;
        const Kernel *kn = kernel_named(name);
        // Gate weights, x from some column on, the result for the same columns, up weights.
        MMR_CHECK(starts(name, names.c_str()) && a.buffers[0] == va_base && a.buffers[3] == va_base + up_at &&
                  a.buffers[1] >= x_va && (a.buffers[1] - x_va) % (size_t(k) * 4) == 0 && !a.buffers[4]);
        const u32 at = u32((a.buffers[1] - x_va) / (size_t(k) * 4));
        const u32 cols = check_mmr_step(s, step, kn, k, n, weight_bytes, true);
        MMR_CHECK(a.buffers[2] == va_base + y_place + size_t(at) * n * 4 && at + cols <= tokens);
        for (u32 c = at; c < at + cols; ++c)
            ++seen[c];
        if (tiles_named) {
            MMR_CHECK(kn == want.narrow || kn == want.wide);
            (kn == want.wide ? wide_groups : narrow_groups) += (cols + kn->cols - 1) / kn->cols;
        }
        add_to_line(line, last, last_cols, std::string(name) + (a.push[5] ? "/swap" : ""), cols);
    }
    for (u32 c = 0; c < tokens; ++c)
        MMR_CHECK(seen[c] == 1);
    if (tiles_named)
        check_passes(want, tokens, narrow_groups, wide_groups);
    if (trace_plan == 1)
        printf("%-5s k=%-5u n=%-6u tokens=%-3u  %s\n", ggml_type_name(type), k, n, tokens, line.c_str());
    if (trace_plan == 2) {
        // A staged graph prints its result as an offset into x, which it overlaps, and the scratch as "s".
        printf("plan %s %u %u %u gu%s\n", ggml_type_name(type), k, n, tokens, staged ? " staged" : "");
        const size_t starts[] = {0, up_at, x_at, staged ? size_t(BA_SCRATCH_VA - va_base) : y_at};
        for (const Step &step : planner.steps)
            print_step(name_of(*d, step.kernel), step, staged ? "wuxs" : "wuxy", starts);
    }
    if (!run)
        return true;
    Matrix g = mmr_check::synthetic(fmt, k, n), u = mmr_check::synthetic(fmt, k, n);
    const std::vector<float> xv = mmr_check::activations(tokens, k);
    memcpy(arena.data(), g.data.data(), weight_bytes);
    memcpy(arena.data() + up_at, u.data.data(), weight_bytes);
    memcpy(arena.data() + x_at, xv.data(), xv.size() * 4);
    // The copy of a staged graph, before anything is written over the input.
    std::vector<uint8_t> scratch(staged ? x_bytes : 0);
    if (staged)
        memcpy(scratch.data(), arena.data() + x_at, x_bytes);
    float *out = reinterpret_cast<float *>(arena.data() + y_place);
    std::fill(out, out + size_t(tokens) * n, std::numeric_limits<float>::quiet_NaN());
    const std::vector<double> eg = products(g, xv, tokens), eu = products(u, xv, tokens);
    double limit = 0;
    for (size_t i = staged; i < planner.steps.size(); ++i) {
        const Step &step = planner.steps[i];
        const Kernel *kernel = kernel_named(name_of(*d, step.kernel));
        limit = std::max(limit, kernel->limit);
        const size_t at = (step.args.buffers[2] - va_base - y_place) / 4;
        emulate(step, kernel, arena.data(), weight_bytes, x_at + x_bytes, y_place + y_bytes, written.data() + at,
                staged ? scratch.data() : nullptr, x_bytes);
    }
    mmr_check::Error error;
    for (size_t e = 0; e < size_t(tokens) * n; ++e)
        error.add(out[e], mmr_check::swiglu(eg[e], eu[e]));
    bool ok = !error.bad && error.rel() <= limit;
    for (uint8_t count : written)
        ok = ok && count == 1;
    printf("%-5s k=%-4u n=%-4u tokens=%-3u %-50s emulated outputs %-6zu rel L2 %.2e: %s\n", ggml_type_name(type), k, n,
           tokens, line.c_str(), error.outputs, error.rel(), ok ? "PASS" : "FAIL");
    return ok;
}
} // namespace

int main(int argc, char **argv)
{
    const char *pack = nullptr;
    int trace_plans = 0;
    for (int i = 1; i < argc; ++i)
        if (!strcmp(argv[i], "--trace"))
            trace_plans = 1;
        else if (!strcmp(argv[i], "--plans"))
            trace_plans = 2;
        else if (!strcmp(argv[i], "--other-chip"))
            other_chip = chip_refuses_experiments = true; // what Device::init() records on such a chip
        else
            pack = argv[i];
    auto d = std::make_shared<Device>();
    if (pack) {
        std::ifstream file(pack, std::ios::binary);
        char key[32];
        while (file.read(key, sizeof key)) {
            ba_kernel &kernel = d->shaders[key];
            file.read(reinterpret_cast<char *>(&kernel), sizeof kernel);
            MMR_CHECK(file && kernel.magic == BA_MAGIC);
            file.seekg(kernel.code_size, std::ios::cur);
        }
        MMR_CHECK(!d->shaders.empty());
    } else {
        for (const Kernel &kn : mmr_check::kernels)
            d->shaders[kn.name].magic = BA_MAGIC;
        for (const char *name : {"mm_q4_k", "mm_q8_0", "dense_q8_0", "dense_f32", "tile_q4_k", "tile_q8_0",
                                 "tile_f32", "mv_q4_k", "mv_q8_0", "mv_q4_0", "mv_f32", "mv_q8_0_c2", "mv_q8_0_c3",
                                 "mv_q8_0_tile4_4", "mv_q8_0_tile4_2", "linear_copy"})
            d->shaders[name].magic = BA_MAGIC;
        // The kernels of GGML_AGX_DEQUANT_GEMM, as pack.py names them.
        for (const char *name : {"dqg_xh", "dqg_gemm_32x32", "dqg_gemm_x32_32x32", "dqg_q4k_slab", "dqg_q8_slab",
                                 "dqg_f16_32x32", "dqg_q4k_32x32", "dqg_q8_32x32", "dqg_gemm_32x16", "dqg_f16_32x16",
                                 "dqg_q4k_32x16", "dqg_q8_32x16"})
            d->shaders[name].magic = BA_MAGIC;
    }
    const Setting s = setting();
    const dqg_plan::Options &dq = dqg_setting();
    ggml_context *ctx = ggml_init({256u << 20, nullptr, true});
    // Shapes of Muse on one Mac and split over two, of the DFlash drafter (Q4_0), a matrix below the
    // size floor, FP32 weights, Q8_0 widths with kernels of their own for two to four columns, and the
    // 6144-row Q8_0 matrix that was timed with the decode-once kernels, at fake addresses: only the
    // plans are checked.
    struct Shape {
        ggml_type type;
        u32 k, n;
    };
    const Shape shapes[] = {
        {GGML_TYPE_Q4_K, 6656, 19968},  {GGML_TYPE_Q4_K, 19968, 6656}, {GGML_TYPE_Q4_K, 9984, 6656},
        {GGML_TYPE_Q4_K, 6656, 9984},   {GGML_TYPE_Q8_0, 6656, 4096},  {GGML_TYPE_Q8_0, 6656, 256},
        {GGML_TYPE_Q8_0, 6656, 202048}, {GGML_TYPE_Q8_0, 6656, 19968}, {GGML_TYPE_Q4_K, 6656, 4112},
        {GGML_TYPE_Q4_K, 6656, 4104},   {GGML_TYPE_Q8_0, 6656, 4112},  {GGML_TYPE_Q8_0, 608, 48},
        {GGML_TYPE_Q4_K, 512, 64},      {GGML_TYPE_F32, 6656, 4096},   {GGML_TYPE_Q8_0, 4096, 6656},
        {GGML_TYPE_Q8_0, 2048, 6656},   {GGML_TYPE_Q8_0, 19968, 6656}, {GGML_TYPE_Q8_0, 6656, 2048},
        {GGML_TYPE_Q8_0, 2048, 4096},   {GGML_TYPE_Q4_0, 6656, 19968}, {GGML_TYPE_Q4_0, 19968, 6656},
        {GGML_TYPE_Q4_0, 6656, 4096},   {GGML_TYPE_Q4_0, 4096, 6656},  {GGML_TYPE_Q4_0, 6656, 1024},
        {GGML_TYPE_Q4_0, 6656, 1664},   {GGML_TYPE_Q4_0, 33280, 6656}, {GGML_TYPE_Q4_0, 256, 202048},
        {GGML_TYPE_Q4_0, 6656, 256},    {GGML_TYPE_Q4_0, 6688, 4104},  {GGML_TYPE_Q4_0, 6624, 4096},
        {GGML_TYPE_Q8_0, 6656, 6144},
    };
    const u32 counts[] = {2, 3, 4, 5, 7, 8, 9, 12, 16, 17, 24, 25, 31, 32, 33, 34, 40, 41, 48, 57, 63, 64,
                          65, 68, 128, 146, 184, 199, 512};
    // The gate is on trial where the setting leaves columns, rows and formats to it and the pack has the
    // kernels: then the products of the table go where they were timed faster, or all of them with `all`.
    const bool routes = dq.on && dq.min_cols <= 64 && dq.min_rows <= 4096 && dq.q4k && dq.q8 &&
                        dqg_kernels(*d, GGML_TYPE_Q4_K) && dqg_kernels(*d, GGML_TYPE_Q8_0);
    size_t plans = 0, dqg_plans = 0, cells = 0, routed = 0;
    std::string route_lines;
    for (const Shape &shape : shapes)
        for (u32 tokens : counts) {
            const Product p{shape.type, shape.k, shape.n, tokens};
            const Planned out = plan(d, ctx, p, reinterpret_cast<void *>(va_base), trace_plans);
            ++plans;
            dqg_plans += out.taken != 0;
            const int route = measured_route(p);
            if (route < 0)
                continue;
            ++cells;
            if (!routes)
                continue;
            char what[96];
            snprintf(what, sizeof what, "the route of %s k=%u n=%u tokens=%u", ggml_type_name(p.type), p.k, p.n, p.tokens);
            mmr_check::checking() = what;
            MMR_CHECK((out.taken != 0) == (dq.all || route == 1));
            routed += out.taken != 0;
            if (tokens == measured_widths[0])
                route_lines += std::string(route_lines.empty() ? "" : "\n") + "  " + ggml_type_name(p.type) + " k=" +
                               std::to_string(p.k) + " n=" + std::to_string(p.n) + ":";
            route_lines += " " + std::to_string(tokens) + (out.taken ? " dqg" : " kept");
        }
    mmr_check::checking() = "the scratch of GGML_AGX_DEQUANT_GEMM, and no other for a product";
    MMR_CHECK(cells == 20 && scratch_vas.size() == (dqg_plans ? 1u : 0u) && (dq.on || !dqg_plans) && !scratch_prepared);
    printf("%zu plans: every column computed once, mmr kernels %s\n", plans,
           other_chip ? "absent on a chip other than M1 Pro"
           : !s.on ? "absent" : s.plain ? "where the model puts them, and the pinned plans as listed"
                                        : "where GGML_AGX_FAST_PREFILL puts them");
    if (dq.on)
        printf("GGML_AGX_DEQUANT_GEMM: %zu of them begin with its dispatches, the columns left over planned as a "
               "batch of their own\n", dqg_plans);
    if (routes) {
        printf("%s\nthe %zu products timed on an M1 Pro: %zu to the decode-once kernels, %s\n", route_lines.c_str(), cells,
               routed, dq.all ? "all of them, as the setting says" : "those that were faster there and no other");
        // A Q8_0 matrix with a row longer than any that was timed (the ffn_down of a Q8_0 Muse) is left
        // by the gate at every width, whole chunks of 128 columns among them, and taken by `all`.
        for (u32 tokens : {64u, 128u, 184u, 512u}) {
            mmr_check::checking() =
                "a Q8_0 matrix with a longer row than was timed, " + std::to_string(tokens) + " columns";
            const Product down{GGML_TYPE_Q8_0, 19968, 6656, tokens};
            MMR_CHECK((plan(d, ctx, down, reinterpret_cast<void *>(va_base), 0).taken != 0) == dq.all);
        }
        printf("  q8_0 k=19968 n=6656, a longer row than was timed: %s\n",
               dq.all ? "dqg at every width" : "kept at every width");
    }
    // The FFN of Muse, of its halves and of the drafter, and graphs the fused kernels may not take.
    size_t graphs = 0;
    for (const Shape &shape : {Shape{GGML_TYPE_Q4_K, 6656, 19968}, Shape{GGML_TYPE_Q4_K, 6656, 9984},
                               Shape{GGML_TYPE_Q4_0, 6656, 19968}, Shape{GGML_TYPE_Q4_K, 6656, 4104},
                               Shape{GGML_TYPE_Q8_0, 6656, 4096}, Shape{GGML_TYPE_Q4_0, 6624, 4096},
                               Shape{GGML_TYPE_Q4_K, 512, 64}})
        for (u32 tokens : counts)
            for (int variant = 0; variant < (tokens == 4 || tokens == 184 ? 6 : 1); ++variant) {
                fused(d, ctx, shape.type, shape.k, shape.n, tokens, variant, false, trace_plans);
                ++graphs;
            }
    printf("%zu gate + up + SwiGLU graphs: %s%s\n", graphs,
           s.on && s.gu ? "fused where the kernels fit, every column computed once" : "none fused",
           s.on && s.gu && dq.on ? "; none where GGML_AGX_DEQUANT_GEMM takes the two products" : "");
    if (s.on && s.gu && s.turbo)
        printf("GGML_AGX_DFLASH_TURBO: %zu of them with the result over the input, the input staged in the device's "
               "scratch first\n", staged_graphs);
    int failed = 0;
    if (s.on && trace_plans != 2) {
        mmr_check::rng.seed(20261224);
        for (const Shape &shape : {Shape{GGML_TYPE_Q4_K, 2048, 1024}, Shape{GGML_TYPE_Q8_0, 1024, 1024},
                                   Shape{GGML_TYPE_Q4_0, 2048, 1024}})
            for (u32 tokens : {2u, 3u, 8u, 9u, 16u, 20u, 24u, 31u, 33u, 40u, 70u})
                failed += !compute(d, ctx, {shape.type, shape.k, shape.n, tokens});
        if (s.gu)
            for (ggml_type type : {GGML_TYPE_Q4_K, GGML_TYPE_Q4_0})
                for (u32 tokens : {2u, 8u, 9u, 16u, 20u, 33u}) {
                    failed += !fused(d, ctx, type, 2048, 1024, tokens, 0, true, 0);
                    // With GGML_AGX_DFLASH_TURBO=1 the same FFN with its result over its input, too.
                    if (s.turbo)
                        failed += !fused(d, ctx, type, 2048, 1024, tokens, 4, true, 0);
                }
    }
    ggml_free(ctx);
    printf("%s\n", failed ? "FAILED" : "ALL PASS");
    return failed != 0;
}
