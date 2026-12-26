// SPDX-License-Identifier: MIT
// The dispatches of the decode-once dense kernels (dqg.comp) for one product, and the scratch they
// use. One header for the backend (the steps it sends), bench_dequant_gemm (the same steps, and this
// model's time beside the measured one) and the tests (the same steps in the CPU lane emulator).
//
// A product is taken in chunks of columns. A chunk's activations are converted to FP16 pairs once
// (dqg_xh) into the start of the scratch; what follows them in the scratch depends on the mode:
//
//   fused  One kernel decodes and multiplies. Every subgroup owns 32 rows of the matrix and 16 KiB of
//          the scratch: per 256-wide K block it decodes its rows and multiplies them with all the
//          columns of the chunk. A chunk is one dispatch per group of row strips whose 16 KiB pieces
//          fit the scratch together with the pairs. Dispatches: chunks x (1 + strip groups).
//   slab   The decoded weights of some rows and some 256-wide K blocks are a slab in the scratch: one
//          dispatch decodes it (dqg_*_slab), the next multiplies it with the chunk's columns
//          (dqg_gemm_32x*), whose sums continue in the results from slab to slab along K. Dispatches:
//          chunks x (1 + 2 x row slabs x K slabs), each of them a barrier.
//
// The multiply comes in two tiles, 32 rows by 16 or by 32 columns a pass. They are the same loop; the
// wider one runs fewer instructions per matrix instruction (826 for 512, against 472 for 256) and
// needs 160 half-registers where the narrower one needs 104. On an M1 Pro the wider one was the
// faster on every product and width that was timed, by 12% to 22%, so 32x32 is the default.
//
// The scratch is bounded (max_scratch) and reused by every product, so nothing of it outlives a
// dispatch that reads it: every dispatch of a plan keeps its barrier.
//
// Times here are a model, not a measurement. It is the model mmr-plan.h was fitted to, applied to
// the instruction counts of these loops: a workgroup that runs alone takes about 8 ns per
// instruction and 4.3 ns more per matrix instruction, and a full GPU retires 82.9 G slots a second,
// 20.4 a matrix instruction and 1.15 any other. Memory traffic is not in it, and that is what the
// silicon added: a wide K or few rows cost these kernels more than the model has, so whether a
// product is taken at all is decided by what was measured (gate() below), and the model only picks
// the dispatches of a plan among those the options allow. Every choice can be set.
#ifndef DQG_PLAN_H
#define DQG_PLAN_H
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace dqg_plan {
typedef uint32_t u32;
// Weight formats, numbered as dqg.comp's FMT. F16: the matrix is FP16 in slab layout already.
enum : int { Q4_K = 4, Q8_0 = 8, F16 = 16 };
enum : int { XH, FUSED, DECODE, MULTIPLY, MULTIPLY_X32 };
// What a binding is an offset into.
enum : int { NONE, WEIGHTS, INPUT, OUTPUT, SCRATCH };

constexpr size_t max_scratch = 8u << 20;
// A subgroup's piece of the scratch in the fused kernels: 32 rows of one 256-wide block, in FP16.
constexpr size_t strip_bytes = 16384;

// The push block of dqg.comp, from the same member list.
struct Push {
#define uint u32
#include "dqg_push.glsl"
#undef uint
};
static_assert(sizeof(Push) == 64, "sixteen words");

struct Binding {
    int base = NONE;
    uint64_t offset = 0; // bytes from the start of what `base` names
    uint64_t size = 0;   // bytes from there that the dispatch may touch
};
struct Launch {
    int kernel = XH;
    u32 tile = 32; // the columns of a pass, for the kernels that come in two tiles (see name())
    Binding buffers[4];
    Push push{};
    u32 groups[3] = {1, 1, 1};
    size_t work = 0; // against the budget of a submission: weight bytes, as passes of 16 columns
    double us = 0;   // modelled
};

// The kernel's name in the pack. tile: the columns of a pass of its multiply, 16 or 32 (only the
// fused kernels and the slab multiply come in both).
inline const char *name(int kernel, int fmt, u32 tile = 32)
{
    const bool wide = tile != 16;
    switch (kernel) {
    case XH: return "dqg_xh";
    case FUSED:
        return fmt == Q4_K ? (wide ? "dqg_q4k_32x32" : "dqg_q4k_32x16")
               : (fmt == Q8_0 ? (wide ? "dqg_q8_32x32" : "dqg_q8_32x16") : (wide ? "dqg_f16_32x32" : "dqg_f16_32x16"));
    case DECODE: return fmt == Q4_K ? "dqg_q4k_slab" : "dqg_q8_slab";
    case MULTIPLY: return wide ? "dqg_gemm_32x32" : "dqg_gemm_32x16";
    default: return "dqg_gemm_x32_32x32";
    }
}

struct Options {
    bool on = false;
    bool all = false;             // every product that fits, whatever gate() says of its shape
    bool slab = false;            // the slab mode instead of the fused kernels
    bool q4k = true, q8 = true;   // the formats taken
    u32 tile = 32;                // columns of a pass of the multiply: 16 or 32
    u32 min_cols = 64;            // fewest columns of a batch taken
    u32 min_rows = 4096;          // fewest rows of a matrix taken: fewer strips than this run alone
    size_t scratch = max_scratch; // bytes
    u32 strips = 0;               // fused: most row strips in a dispatch; 0: chosen
    u32 chunk = 128;              // most columns in a chunk; 0: what the scratch holds
    u32 slab_blocks = 0;          // slab: 256-wide K blocks in a slab; 0: chosen
    u32 slab_rows = 0;            // slab: most rows in a slab; 0: what the scratch holds
    int order = 1;                // slab multiply: 0 row tiles along X, 1 column groups along X
    bool x32 = false;             // slab multiply with FP32 activations (dqg_gemm_x32_32x32), no pairs
};

// GGML_AGX_DEQUANT_GEMM. Unset, empty or 0: off. Otherwise comma-separated:
//   1, auto    on, with the defaults below, for the products the shape gate lets through (gate()):
//              those the kernels were faster on when they were timed
//   all, force on for every product that fits, the gate not asked: for comparisons, and for timing a
//              shape the gate has no measurement of
//   <n>        on, for batches of at least n columns (n >= 2; the same as min=<n>)
//   min=<n>    fewest columns taken (default 64; whole passes of 32 or 16 columns are taken, the
//              rest of a batch stays with the kernels it has)
//   tile=32x32, tile=32x16
//              the multiply's tile: 32 rows by 32 columns a pass (the default; 160 half-registers)
//              or by 16 (104 half-registers, more instructions per matrix instruction)
//   rows=<n>   fewest rows of a matrix taken (default 4096)
//   fused      decode and multiply in one kernel (the default)
//   slab       decode a slab into the scratch, multiply it in a second dispatch
//   mb=<n>     scratch in MiB, 1 to 8 (default 8)
//   q4k, q8    only that format (both: both, the default)
//   strips=<n> fused: at most n strips of 32 rows in a dispatch
//   chunk=<n>  at most n columns converted at a time (default 128: a 256-wide block of their pairs
//              is 64 KiB, which leaves room in a core's 256 KiB of cache for the strips at work.
//              The only chunk that was timed, and what the gate's rule for Q8_0 counts in. A large
//              n: what the scratch holds)
//   kslab=<n>  slab: 256-wide K blocks in a slab (default 1)
//   srows=<n>  slab: at most n rows in a slab
//   swap, noswap
//              slab multiply: column groups along X and row tiles along Y (the default), or the
//              other way round
//   x32        slab multiply: read the FP32 activations and round them in the kernel
//              (dqg_gemm_x32_32x32, which has the 32x32 tile only) instead of converting them to
//              FP16 pairs first
// Returns false and names the option where one is not understood; `o` is then off.
inline bool parse(const char *text, Options &o, std::string *bad = nullptr)
{
    o = Options();
    if (!text || !*text || !strcmp(text, "0"))
        return true;
    o.on = true;
    bool q4k = false, q8 = false;
    const std::string s(text);
    for (size_t at = 0; at <= s.size();) {
        const size_t end = std::min(s.find(',', at), s.size());
        const std::string option = s.substr(at, end - at);
        const size_t eq = option.find('=');
        const std::string key = option.substr(0, eq);
        const bool has_value = eq != std::string::npos;
        char *rest = nullptr;
        const unsigned long v = strtoul(has_value ? option.c_str() + eq + 1 : option.c_str(), &rest, 10);
        const bool number = rest && !*rest && (has_value ? eq + 1 < option.size() : !option.empty()) && v <= 1u << 30;
        const u32 n = u32(v);
        if (!has_value && number && n >= 2)
            o.min_cols = n;
        else if (!has_value && (option == "1" || option == "auto" || option.empty()))
            ;
        else if (option == "all" || option == "force")
            o.all = true;
        else if (key == "min" && number && n)
            o.min_cols = n;
        else if (key == "rows" && number && n)
            o.min_rows = n;
        else if (option == "fused")
            o.slab = false;
        else if (option == "slab")
            o.slab = true;
        else if (key == "mb" && number && n >= 1 && n <= max_scratch >> 20)
            o.scratch = size_t(n) << 20;
        else if (option == "q4k")
            q4k = true;
        else if (option == "q8")
            q8 = true;
        else if (key == "strips" && number && n)
            o.strips = n;
        else if (key == "chunk" && number && n >= 16)
            o.chunk = n;
        else if (key == "kslab" && number && n)
            o.slab_blocks = n;
        else if (key == "srows" && number && n >= 32)
            o.slab_rows = n;
        else if (option == "swap")
            o.order = 1;
        else if (option == "noswap")
            o.order = 0;
        else if (option == "x32")
            o.x32 = true;
        else if (option == "tile=32x16")
            o.tile = 16;
        else if (option == "tile=32x32")
            o.tile = 32;
        else {
            if (bad)
                *bad = option;
            o = Options();
            return false;
        }
        at = end + 1;
    }
    if (q4k || q8) {
        o.q4k = q4k;
        o.q8 = q8;
    }
    return true;
}
// The columns of a pass under the options: what a plan takes is a multiple of this.
inline u32 tile(const Options &o)
{
    return o.tile == 16 && !(o.slab && o.x32) ? 16 : 32;
}

struct Request {
    int fmt = 0;
    u32 k = 0, n = 0; // row length and rows of the matrix
    u32 cols = 0;     // columns of the batch
    size_t bytes = 0; // of the weights
};
// What the kernels need of a product: whole 256-wide K blocks and whole strips of 32 rows.
inline bool fits(const Request &r)
{
    return (r.fmt == Q4_K || r.fmt == Q8_0 || r.fmt == F16) && r.k && r.k % 256 == 0 && r.n && r.n % 32 == 0;
}
// The shape gate: the products GGML_AGX_DEQUANT_GEMM=1 takes, which `all` goes around.
//
// bench_dequant_gemm timed the fused 32x32 kernels on an M1 Pro (G13S) beside the plans of
// GGML_AGX_FAST_PREFILL=1, for the dense products of Muse and a 6144-row Q8_0 matrix. Time of the
// plan they replace over theirs, at 64, 128, 184 and 512 columns:
//
//   Q4_K  K 6656   N 19968   1.11  1.20  1.11  1.20   taken
//   Q4_K  K 19968  N 6656    1.06  0.76  1.06  0.97   left
//   Q8_0  K 4096   N 6656    1.06  1.11  0.99  1.08   taken in full chunks
//   Q8_0  K 6656   N 6144    0.95  1.07  0.96  1.06   taken in full chunks
//   Q8_0  K 6656   N 4096    0.78  0.81  0.75  0.79   left
//
// Q4_K: a matrix at least as tall as it is wide (N >= K) won at every width. The other way round it
// lost by a quarter in one chunk of 128 columns and was within 6% elsewhere: left. Taken from 64
// columns, the setting's own floor and the narrowest batch that was timed.
// Q8_0: the mmr_* kernels decode Q8_0 cheaply, so there is less to win. 6144 rows or more won, but
// only where every chunk of columns is a full one (128, the default): 184 columns are cut into chunks
// of 96 and 64 with 24 columns left over, and that was slower on both shapes, as one chunk of 64 was
// on one of them. Taken where a batch is whole chunks of 128 columns and less than a 32-column pass
// more: 128 to 159 columns, 256 to 287, and so on.
// Q8_0 again, the length of a row: no Q8_0 matrix with a row longer than 6656 was timed. The one
// matrix with a longer row that was (Q4_K, K 19968) lost by a quarter in a full chunk of 128 columns
// and won in chunks of 96 and 64, and full chunks are all this rule takes of a Q8_0 batch. So a
// Q8_0 matrix is taken up to the K that won, 6656, and a longer row (the ffn_down of a Q8_0 Muse,
// K 19968 N 6656) is left until it is timed.
//
// Five shapes on one GPU, at four widths. The conditions are the simplest that take nothing that was
// measured slower; they leave three cells that were 6% faster, and say nothing reliable of a shape
// far from these. `all` and the benchmark are there to time one.
constexpr u32 gate_q4k_cols = 64, gate_q8_rows = 6144, gate_q8_length = 6656, gate_q8_chunk = 128;
inline bool gate(const Request &r)
{
    if (r.fmt == Q4_K)
        return r.n >= r.k && r.cols >= gate_q4k_cols;
    if (r.fmt == Q8_0)
        return r.n >= gate_q8_rows && r.k <= gate_q8_length && r.cols >= gate_q8_chunk &&
               r.cols % gate_q8_chunk < 32;
    return false;
}
// What the setting takes of the products that fit.
inline bool wanted(const Request &r, const Options &o)
{
    return o.on && fits(r) && r.fmt != F16 && (r.fmt == Q4_K ? o.q4k : o.q8) &&
           r.cols >= std::max(o.min_cols, tile(o)) && r.n >= o.min_rows && (o.all || gate(r));
}

struct Plan {
    std::vector<Launch> launches; // empty: the scratch cannot hold a plan for this product
    int fmt = 0;
    u32 cols = 0;       // the columns taken: the first of the batch, whole passes of the tile
    u32 tile = 0;       // the columns of a pass
    size_t scratch = 0; // bytes of the scratch the plan uses, from its start
    double us = 0;      // modelled time of all dispatches
    std::string text;   // the plan in a line
};

// Model: ns of one step of a loop for a workgroup that runs alone, and per workgroup in a full GPU.
struct Cost {
    double alone, full;
};
constexpr double slots_per_ns = 82.9;
constexpr Cost cost(u32 instructions, u32 matrix)
{
    return {instructions * 8.0 + matrix * 4.3, (matrix * 20.4 + (instructions - matrix) * 1.15) / slots_per_ns};
}
// The loops as the pinned compiler builds them (instructions, of them matrix instructions). The
// multiply is counted in the fused Q4_K and Q8_0 kernels; the same loop is 482 and 824 instructions in
// dqg_gemm_32x16 and dqg_gemm_32x32, and 471 and 835 in dqg_f16_32x16 and dqg_f16_32x32.
constexpr Cost multiply_cost(u32 tile)               // 256 K of 32 rows by `tile` columns
{
    return tile == 16 ? cost(472, 256) : cost(826, 512);
}
constexpr Cost multiply_x32_cost = cost(1143, 512);  // 32 columns from FP32 activations
constexpr Cost xh_cost = cost(21, 0);                // 128 K of a pair of columns
constexpr Cost decode_cost(int fmt)                  // 256 K of 32 rows
{
    return fmt == Q4_K ? cost(939, 0) : (fmt == Q8_0 ? cost(1131, 0) : Cost{0, 0});
}
// A dispatch and its barrier, in us. A guess: nothing here has timed one.
constexpr double launch_us = 25;
// `steps` steps of a loop in each of `workgroups`.
inline double loop_us(const Cost &c, double steps, double workgroups)
{
    return std::max(c.alone, c.full * workgroups) * steps * 1e-3;
}

inline u32 ceildiv(u32 a, u32 b)
{
    return (a + b - 1) / b;
}
// Part i of `total` in `parts` shares that differ by one at most, the larger ones first.
inline u32 share(u32 total, u32 parts, u32 i)
{
    return total / parts + (i < total % parts ? 1 : 0);
}

namespace detail {
inline Push push(const Request &r)
{
    Push p{};
    p.k = r.k;
    p.xs = r.k / 4;
    p.ys = p.yt = r.n;
    p.lo = 0x000f000fu;
    p.low4 = 0x0f0f0f0fu;
    p.top2 = 0x30303030u;
    p.s24 = 16777216.0f;
    p.s48 = 281474976710656.0f;
    return p;
}
// The conversion of columns first .. first + cols into the pairs at the start of the scratch.
inline Launch convert(const Request &r, u32 first, u32 cols)
{
    Launch l;
    l.kernel = XH;
    l.buffers[0] = {INPUT, uint64_t(first) * r.k * 4, uint64_t(cols) * r.k * 4};
    l.buffers[1] = {SCRATCH, 0, uint64_t(cols) * r.k * 2};
    l.push = push(r);
    l.push.blocks = r.k / 128;
    l.push.cols = cols;
    l.groups[0] = cols / 2;
    l.work = size_t(cols) * r.k * 4;
    l.us = loop_us(xh_cost, r.k / 128, cols / 2) + launch_us;
    return l;
}
// The results of rows row .. row + rows of columns first .. first + cols.
inline Binding results(const Request &r, u32 first, u32 cols, u32 row, u32 rows)
{
    return {OUTPUT, (uint64_t(first) * r.n + row) * 4, (uint64_t(cols - 1) * r.n + rows) * 4};
}
// Weight bytes of `rows` rows and `blocks` 256-wide blocks, as passes of 16 columns.
inline size_t work(const Request &r, u32 rows, u32 blocks, u32 cols)
{
    return size_t(double(r.bytes) * rows / r.n * blocks / (r.k / 256)) * ceildiv(cols, 16);
}
inline std::string mib(size_t bytes)
{
    char text[32];
    snprintf(text, sizeof text, "%.2f MiB", bytes / 1048576.0);
    return text;
}
} // namespace detail

// The fused kernels: chunks of columns by groups of row strips.
inline Plan fused(const Request &r, const Options &o, size_t budget)
{
    Plan plan;
    plan.fmt = r.fmt;
    const u32 w = o.tile == 16 ? 16 : 32; // the columns of a pass
    const u32 strips = r.n / 32, groups = r.cols / w, blocks = r.k / 256;
    if (!fits(r) || !groups || o.scratch > max_scratch)
        return plan;
    const size_t pair_bytes = size_t(r.k) * 2 * w; // the pairs of the columns of one pass
    const size_t own = r.fmt == F16 ? 0 : strip_bytes;
    const Cost decode = decode_cost(r.fmt), multiply = multiply_cost(w);
    // The time of `chunks` chunks, each `parts` dispatches of row strips.
    const auto model = [&](u32 chunks, u32 parts) {
        double us = 0;
        for (u32 c = 0; c < chunks; ++c) {
            const u32 g = share(groups, chunks, c);
            us += loop_us(xh_cost, r.k / 128, w / 2 * g) + launch_us;
            for (u32 i = 0; i < parts; ++i)
                us += std::max(decode.alone + g * multiply.alone,
                               (decode.full + g * multiply.full) * share(strips, parts, i)) *
                          blocks * 1e-3 +
                      launch_us;
        }
        return us;
    };
    u32 best_parts = 0, best_chunks = 0, last = 0;
    for (u32 parts = 1; parts <= strips; ++parts) {
        const u32 most = ceildiv(strips, parts); // strips of the largest dispatch
        if (most == last || (o.strips && most > o.strips))
            continue;
        last = most;
        const size_t held = size_t(most) * own;
        if (held + pair_bytes > o.scratch)
            continue;
        // Passes in a chunk: what the scratch holds beside the strips, and what the budget of a
        // submission allows one dispatch.
        u32 chunk = u32(std::min<size_t>((o.scratch - held) / pair_bytes, groups));
        if (o.chunk)
            chunk = std::min(chunk, std::max(o.chunk / w, 1u));
        while (chunk > 1 && detail::work(r, most * 32, blocks, chunk * w) > budget)
            --chunk;
        if (detail::work(r, most * 32, blocks, chunk * w) > budget)
            continue;
        const u32 chunks = ceildiv(groups, chunk);
        const double us = model(chunks, parts);
        if (!best_parts || us < plan.us) {
            best_parts = parts;
            best_chunks = chunks;
            plan.us = us;
        }
    }
    if (!best_parts)
        return plan;
    const u32 most_groups = share(groups, best_chunks, 0), most_strips = share(strips, best_parts, 0);
    const uint64_t pairs = uint64_t(most_groups) * pair_bytes;
    plan.cols = groups * w;
    plan.tile = w;
    plan.scratch = pairs + size_t(most_strips) * own;
    for (u32 c = 0, first = 0; c < best_chunks; ++c) {
        const u32 g = share(groups, best_chunks, c), cols = g * w;
        plan.launches.push_back(detail::convert(r, first, cols));
        for (u32 i = 0, strip = 0; i < best_parts; ++i) {
            const u32 count = share(strips, best_parts, i);
            Launch l;
            l.kernel = FUSED;
            l.tile = w;
            l.buffers[0] = {WEIGHTS, 0, r.bytes};
            l.buffers[1] = {SCRATCH, 0, uint64_t(cols) * r.k * 2};
            l.buffers[2] = detail::results(r, first, cols, strip * 32, count * 32);
            if (own)
                l.buffers[3] = {SCRATCH, pairs, uint64_t(count) * own};
            l.push = detail::push(r);
            l.push.blocks = blocks;
            l.push.cols = cols;
            l.push.first = 1;
            l.push.srow = r.fmt == F16 ? r.k / 8 : 32;
            l.push.wrow = strip * 32;
            l.groups[0] = count;
            l.work = detail::work(r, count * 32, blocks, cols);
            l.us = std::max(decode.alone + g * multiply.alone, (decode.full + g * multiply.full) * count) *
                       blocks * 1e-3 +
                   launch_us;
            plan.launches.push_back(l);
            strip += count;
        }
        first += cols;
    }
    plan.text = std::string(name(FUSED, r.fmt, w)) + "[" + std::to_string(plan.cols) + "]: " +
                std::to_string(best_chunks) + " chunk" + (best_chunks > 1 ? "s" : "") + " of <=" +
                std::to_string(most_groups * w) + " columns x " + std::to_string(best_parts) + " dispatch" +
                (best_parts > 1 ? "es" : "") + " of <=" + std::to_string(most_strips) + " strips, scratch " +
                detail::mib(plan.scratch);
    return plan;
}

// The slab mode: per chunk of columns, row slabs by K slabs, a decode and a multiply each.
inline Plan slab(const Request &r, const Options &o, size_t budget)
{
    Plan plan;
    plan.fmt = r.fmt;
    const u32 w = tile(o); // the columns of a pass
    const u32 strips = r.n / 32, groups = r.cols / w, blocks = r.k / 256;
    if (!fits(r) || r.fmt == F16 || !groups || o.scratch > max_scratch)
        return plan;
    // The pairs take half of the scratch at most. With FP32 activations there are none.
    const size_t pair_bytes = o.x32 ? 0 : size_t(r.k) * 2 * w;
    u32 chunk = o.x32 ? groups : u32(std::min<size_t>(o.scratch / 2 / pair_bytes, groups));
    if (o.chunk)
        chunk = std::min(chunk, std::max(o.chunk / w, 1u));
    if (!chunk)
        return plan;
    const u32 chunks = ceildiv(groups, chunk), most_groups = share(groups, chunks, 0);
    const uint64_t pairs = uint64_t(most_groups) * pair_bytes;
    // A slab: m blocks of K by as many strips as the rest of the scratch holds.
    const u32 m = std::min(o.slab_blocks ? o.slab_blocks : 1u, blocks);
    u32 most_strips = u32(std::min<size_t>((o.scratch - pairs) / (strip_bytes * m), strips));
    if (o.slab_rows)
        most_strips = std::min(most_strips, std::max(o.slab_rows / 32, 1u));
    if (!most_strips || detail::work(r, most_strips * 32, m, most_groups * w) > budget)
        return plan;
    const u32 row_slabs = ceildiv(strips, most_strips), k_slabs = ceildiv(blocks, m);
    most_strips = share(strips, row_slabs, 0);
    const Cost decode = decode_cost(r.fmt), multiply = o.x32 ? multiply_x32_cost : multiply_cost(w);
    const int kernel = o.x32 ? MULTIPLY_X32 : MULTIPLY;
    plan.cols = groups * w;
    plan.tile = w;
    plan.scratch = pairs + size_t(most_strips) * strip_bytes * m;
    for (u32 c = 0, first = 0; c < chunks; ++c) {
        const u32 g = share(groups, chunks, c), cols = g * w;
        if (!o.x32)
            plan.launches.push_back(detail::convert(r, first, cols));
        for (u32 i = 0, strip = 0; i < row_slabs; ++i) {
            const u32 count = share(strips, row_slabs, i);
            for (u32 j = 0, block = 0; j < k_slabs; ++j) {
                const u32 deep = share(blocks, k_slabs, j);
                const uint64_t slab_bytes = uint64_t(count) * strip_bytes * deep;
                Launch d;
                d.kernel = DECODE;
                d.buffers[0] = {WEIGHTS, 0, r.bytes};
                d.buffers[1] = {SCRATCH, pairs, slab_bytes};
                d.push = detail::push(r);
                d.push.blocks = deep;
                d.push.srow = 32 * deep;
                d.push.wrow = strip * 32;
                d.push.wblk = block;
                d.groups[0] = count;
                d.work = detail::work(r, count * 32, deep, 16);
                d.us = loop_us(decode, deep, count) + launch_us;
                plan.launches.push_back(d);
                Launch l;
                l.kernel = kernel;
                l.tile = w;
                l.buffers[0] = {SCRATCH, pairs, slab_bytes};
                // The activations of the slab's first K onward: FP32 columns, or the pairs.
                if (o.x32)
                    l.buffers[1] = {INPUT, (uint64_t(first) * r.k + block * 256) * 4,
                                    (uint64_t(cols - 1) * r.k + deep * 256) * 4};
                else
                    l.buffers[1] = {SCRATCH, uint64_t(block) * 1024, uint64_t(cols / 2 - 1) * r.k * 4 + deep * 1024};
                l.buffers[2] = detail::results(r, first, cols, strip * 32, count * 32);
                l.push = detail::push(r);
                l.push.blocks = deep;
                l.push.cols = cols;
                l.push.swap = o.order != 0;
                l.push.first = block == 0;
                l.push.srow = 32 * deep;
                l.groups[0] = o.order ? g : count;
                l.groups[1] = o.order ? count : g;
                l.work = detail::work(r, count * 32, deep, cols);
                l.us = loop_us(multiply, deep, double(count) * g) + launch_us;
                plan.launches.push_back(l);
                block += deep;
            }
            strip += count;
        }
        first += cols;
    }
    for (const Launch &l : plan.launches)
        plan.us += l.us;
    plan.text = std::string(name(DECODE, r.fmt)) + "+" + name(kernel, r.fmt, w) + (o.order ? "/swap" : "") + "[" +
                std::to_string(plan.cols) + "]: " + std::to_string(chunks) + " chunk" + (chunks > 1 ? "s" : "") +
                " of <=" + std::to_string(most_groups * w) + " columns x " + std::to_string(row_slabs) +
                " row slab" + (row_slabs > 1 ? "s" : "") + " of <=" + std::to_string(most_strips * 32) + " rows x " +
                std::to_string(k_slabs) + " K slab" + (k_slabs > 1 ? "s" : "") + " of <=" + std::to_string(m * 256) +
                ", scratch " + detail::mib(plan.scratch);
    return plan;
}

// The plan of a product in the mode the options name. budget: the most work of one dispatch.
inline Plan plan(const Request &r, const Options &o, size_t budget = size_t(8) << 30)
{
    return o.slab ? slab(r, o, budget) : fused(r, o, budget);
}
} // namespace dqg_plan
#endif // DQG_PLAN_H
