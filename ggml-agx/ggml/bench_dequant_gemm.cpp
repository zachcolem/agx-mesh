// SPDX-License-Identifier: MIT
// Benchmark and on-device check of the decode-once dense kernels (dqg.comp, GGML_AGX_DEQUANT_GEMM) on
// an M1-family GPU (g13s), next to the register-fed kernels of GGML_AGX_FAST_PREFILL that they have
// to beat. Trusted G13S packs only; nothing else may use the GPU.
//
//   bench_dequant_gemm PACK [--dry-run | --emulate] [--shapes q4k:K:N,q8:K:N,...] [--batches 64,128,...]
//                      [--setting VALUE]... [--sweep] [--tiles] [--only TEXT] [--trials ODD]
//                      [--threads N] [--plans]
//
// A shape is a weight format (Q4_K or Q8_0), the row length K (a multiple of 256) and the rows N (a
// multiple of 32). For every shape and batch size the benchmark runs these plans, each with the
// dispatches the backend would send, and prints one CSV line per plan:
//   prefill=1          the batch as GGML_AGX_FAST_PREFILL=1 plans it (mmr-plan.h): the baseline
//   mmr_*              one tile kernel of the pack for all columns, in both grid orders ("/swap"):
//                      mmr_q4k_f32_16x16, mmr_q8_f32_32x16 and mmr_q8_f32_16x16; with --tiles, all
//   f16 gemm 32x16, f16 gemm 32x32
//                      THE KILL GATE: only the dense FP16 multiply (dqg_f16_32x16, 16 columns a
//                      pass and 104 half-registers, and dqg_f16_32x32, 32 columns a pass and 160),
//                      over a matrix that is FP16 already (made on the CPU) and activations
//                      converted beforehand. If neither exceeds 1.75 T MAC/s, nothing built on
//                      them can win.
//   f16 gemm+xh 32x..  the same with the conversion of the activations (dqg_xh): a whole product
//   dqg=<setting>      the batch as GGML_AGX_DEQUANT_GEMM=<setting> plans it beside
//                      GGML_AGX_FAST_PREFILL=1: decode and multiply for the whole passes of 16 or
//                      32 columns, and the columns left over as prefill=1 has them. Every product
//                      is planned, as "all" has it at runtime: dqg=all,tile=32x16 (decode and
//                      multiply in one kernel, 16 columns a pass), dqg=all,slab,tile=32x16 (a
//                      decode dispatch, then a multiply dispatch) and both with tile=32x32, the
//                      tile of the default; --setting adds one, --sweep a list of scratch sizes,
//                      chunks, strips, slab depths and grid orders. Neither the setting's floors
//                      (min=, rows=) nor the shape gate of "1" are applied to these plans.
//   slab decode only   the decode dispatches of dqg=all,slab,tile=32x16 alone: what the
//                      dequantization costs
//   slab multiply only its multiply dispatches alone, over whatever slab was decoded last
//   xh only            the conversions of dqg=all,tile=32x16 alone
// Columns: the median time of one execution, the time dqg-plan.h or mmr-plan.h models for it
// (model_us; for the dqg kernels a model nothing was fitted to), multiply-adds per second (T_MAC_s;
// TFLOP_s is twice that) and the check. The lines at the end put the plans of each product side
// by side, say whether the kill gate was passed, and say which of the products
// GGML_AGX_DEQUANT_GEMM=1 takes (the shape gate, dqg_plan::gate) with what that gained where it was
// timed. (The plans of 2026-12-25 that the gate was set from were printed as dqg=1,tile=32x32: that
// is dqg=all,tile=32x32 here.)
//
// Checks, on every run:
//   integer data  Block scales are powers of two, FP16 subnormals among them, and activations are
//                 -1, 0 or 1 times a power of two: every weight and activation is exact in FP16,
//                 and every product and partial sum is exact in FP32 whatever the order of
//                 addition. Each result of a whole product must equal the reference bit for bit.
//                 A kernel that flushes an FP16 subnormal, loses a store through the scratch, reads
//                 a block another subgroup decoded or mixes up columns fails here.
//   real data     Random block scales (with weights inside FP16) and real-valued activations, 64
//                 columns, on sampled rows: the relative L2 error against the double-precision
//                 product of the stock weights must stay within 2e-3, the bound of FP16 operands
//                 (the class of mm_*). The line also says how many results equal the sum the CPU
//                 emulator makes of the same FP16 numbers: a difference there is the order in which
//                 a matrix instruction adds, which only the silicon knows.
//   read back     The scratch after a conversion and after a decode, word for word: the pairs must
//                 be the activations rounded to nearest even, and a decoded weight the stock
//                 dequantizer's FP32 number rounded to FP16, or the exact number rounded once (in
//                 this data the two differ in about one Q4_K weight in 8000; the line says which
//                 the GPU does).
//   guards        Nothing may be stored outside the results of the plan's columns and the scratch.
// A plan marked "timing only" computes no product; only the guards are checked.
//
// --dry-run needs no GPU: it builds the data and the references, checks their exactness and prints
// the plans. --emulate also runs the kernels in the CPU lane emulators (small shapes by default),
// which checks this harness. --plans prints every dispatch.
// Build with -ffp-contract=off (the emulators), as the Makefile does.
#include "dqg_check.h"
#include "mmr-plan.h"
#include <agx-runtime/runtime.h>
#include <chrono>
#include <cstdarg>
#include <functional>
#include <map>
#include <thread>

namespace {
using mmr_check::Kernel;
using u32 = uint32_t;
using u64 = uint64_t;

constexpr size_t command_budget = 8ull << 30; // the backend's bound on the work of one submission
constexpr size_t guard = 1u << 16;
constexpr u32 bases = 16;           // activation patterns of the integer data
constexpr u32 accuracy_cols = 64;   // columns of the real data
constexpr unsigned capacity = 4096; // dispatch slots
constexpr double kill_gate = 1.75;  // T MAC/s the multiply alone has to exceed
constexpr double half_limit = 2e-3; // relative L2 error of FP16 operands against the exact product
constexpr double f32_limit = 1e-5;  // and of the FP32 kernels of mmr.comp

[[noreturn]] void die(const char *format, ...)
{
    va_list args;
    va_start(args, format);
    fputs("bench_dequant_gemm: ", stderr);
    vfprintf(stderr, format, args);
    fputc('\n', stderr);
    va_end(args);
    exit(1);
}
u32 mix(u32 v)
{
    v ^= v >> 16;
    v *= 0x7feb352du;
    v ^= v >> 15;
    v *= 0x846ca68bu;
    return v ^ (v >> 16);
}
u32 ceildiv(u32 a, u32 b)
{
    return (a + b - 1) / b;
}
// body(thread, first, last) over [0, count) in `threads` contiguous shares.
void parallel(u32 count, unsigned threads, const std::function<void(unsigned, u32, u32)> &body)
{
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < threads; ++t)
        pool.emplace_back(body, t, u32(u64(count) * t / threads), u32(u64(count) * (t + 1) / threads));
    for (auto &thread : pool)
        thread.join();
}

struct Shape {
    int fmt; // 4 Q4_K, 8 Q8_0: the FMT of dqg.comp and of mmr.comp
    u32 k, n;
    const char *name() const { return mmr_check::format_name(fmt); }
    size_t block_bytes() const { return fmt == 4 ? 144 : 34; }
    u32 block_weights() const { return fmt == 4 ? 256 : 32; }
    size_t row_bytes() const { return size_t(k / block_weights()) * block_bytes(); }
    size_t weight_bytes() const { return row_bytes() * n; }
    size_t f16_bytes() const { return size_t(k) * n * 2; }
};

// One allocation: the stock weights, the same matrix as FP16 in slab layout (for the gate), the
// activations, the results and the scratch, with guard bytes around each.
struct Arena {
    uint8_t *base = nullptr;
    size_t f16_at = 0, x_at = 0, y_at = 0, scratch_at = 0, total = 0;
    u32 cols = 0; // columns the activations and the results have room for
    Shape shape{};
    u64 va(size_t at) const { return BA_BUFFERS_VA + at; }
    u32 *f16() const { return reinterpret_cast<u32 *>(base + f16_at); }
    float *x() const { return reinterpret_cast<float *>(base + x_at); }
    float *y() const { return reinterpret_cast<float *>(base + y_at); }
    u32 *scratch() const { return reinterpret_cast<u32 *>(base + scratch_at); }
    size_t weights_end() const { return shape.weight_bytes(); }
    size_t f16_end() const { return f16_at + shape.f16_bytes(); }
    size_t x_end() const { return x_at + size_t(cols) * shape.k * 4; }
    size_t y_end() const { return y_at + size_t(cols) * shape.n * 4; }
    size_t scratch_end() const { return scratch_at + dqg_plan::max_scratch; }
    Arena(const Shape &s, u32 columns) : cols(columns), shape(s)
    {
        const auto page = [](size_t v) { return (v + 16383) & ~size_t(16383); };
        f16_at = page(weights_end() + guard);
        x_at = page(f16_end() + guard);
        y_at = page(x_end() + guard);
        scratch_at = page(y_end() + guard);
        total = page(scratch_end() + guard);
    }
};

// ---- data --------------------------------------------------------------------------------------

// Random scales, mins, nibbles and int8 everywhere; set_scales then writes d (and dmin).
void fill_weights(const Arena &a, unsigned threads)
{
    const size_t row = a.shape.row_bytes();
    parallel(a.shape.n, threads, [&](unsigned, u32 first, u32 last) {
        for (u32 r = first; r < last; ++r) {
            u32 state = mix(r + 1) | 1;
            uint8_t *p = a.base + r * row;
            for (size_t i = 0; i < row; i += 4) {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                memcpy(p + i, &state, std::min<size_t>(4, row - i));
            }
        }
    });
}
// Integer data: d is 2^-16 or 2^-15 (Q4_K, with dmin 2^-16 to 2^-14) or 2^-16 to 2^-13 (Q8_0), a
// quarter of them negative. The two smallest are FP16 subnormals, and so are the weights they make.
// Real data: halves from 2^-10 to 4, with zeros, subnormals and 32 among them; the largest weight
// they make is far inside FP16.
void set_scales(const Arena &a, bool real)
{
    static const uint16_t edge[] = {0x0000, 0x8000, 0x0001, 0x03ff, 0x0400, 0x4fff, 0xcfff};
    const Shape &s = a.shape;
    const size_t blocks = s.weight_bytes() / s.block_bytes();
    for (size_t i = 0; i < blocks; ++i) {
        const u32 h = mix(u32(i) * 2 + 1);
        uint16_t field[2];
        for (u32 f = 0; f < 2; ++f) {
            const u32 g = mix(h + f * 0x9e3779b9u);
            if (real)
                field[f] = g % 16 == 0 ? edge[(g >> 4) % 7]
                                       : uint16_t(((g >> 4 & 1) << 15) | ((5 + (g >> 5) % 12) << 10) | (g >> 9 & 1023));
            else {
                const u32 shift = s.fmt == 4 ? (f ? (g >> 3) % 3 : g >> 3 & 1) : g >> 3 & 3;
                field[f] = uint16_t((0x0100u << shift) | ((g & 6) == 6 ? 0x8000u : 0));
            }
        }
        memcpy(a.base + i * s.block_bytes(), field, s.fmt == 4 ? 4 : 2);
    }
}
// One row as real numbers, and the size of what each weight is made of (for the exactness bound).
void decode(const Shape &s, const uint8_t *p, double *w, double *size)
{
    if (s.fmt == 8) {
        for (u32 b = 0; b < s.k / 32; ++b, p += 34) {
            const double d = mmr_check::half_at(p);
            for (u32 i = 0; i < 32; ++i) {
                w[b * 32 + i] = d * int8_t(p[2 + i]);
                size[b * 32 + i] = std::fabs(w[b * 32 + i]);
            }
        }
        return;
    }
    for (u32 b = 0; b < s.k / 256; ++b, p += 144) {
        const double d = mmr_check::half_at(p), dmin = mmr_check::half_at(p + 2);
        const uint8_t *sc = p + 4, *q = p + 16;
        for (u32 j = 0; j < 8; ++j) {
            const int scale = j < 4 ? sc[j] & 63 : (sc[j + 4] & 0xf) | ((sc[j - 4] >> 6) << 4);
            const int min = j < 4 ? sc[j + 4] & 63 : (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4);
            for (u32 i = 0; i < 32; ++i) {
                const int nibble = j & 1 ? q[(j / 2) * 32 + i] >> 4 : q[(j / 2) * 32 + i] & 0xf;
                w[b * 256 + j * 32 + i] = d * scale * nibble - dmin * min;
                size[b * 256 + j * 32 + i] = std::fabs(d * scale * nibble) + std::fabs(dmin * min);
            }
        }
    }
}
// A weight as the kernels hold it. The stock dequantizer's FP32 number is the exact one rounded once
// (the two products of a Q4_K weight are exact in FP32), and that is rounded to FP16; `once` is the
// exact number rounded to FP16 directly.
uint16_t weight16(double exact, bool once = false)
{
    return once ? dqg_check::half(exact) : dqg_check::half(float(exact));
}

// Integer activations: column c is pattern c % 16 of -1, 0, 0, 1 times its own power of two, so no
// two of the first 512 columns are alike and a result in the wrong column cannot pass.
int pattern(u32 base, u32 i)
{
    const u32 h = mix(base * 0x9e3779b9u + i + 1);
    return h & 1 ? (h & 2 ? 1 : -1) : 0;
}
float column_scale(u32 c)
{
    return std::ldexp(c / (bases * 16) & 1 ? -1.0f : 1.0f, int(c / bases % 16) - 8);
}
void fill_integer_x(const Arena &a)
{
    for (u32 c = 0; c < a.cols; ++c)
        for (u32 i = 0; i < a.shape.k; ++i)
            a.x()[size_t(c) * a.shape.k + i] = column_scale(c) * float(pattern(c % bases, i));
}
// Real activations: roughly normal, with outliers, zeros and columns of other magnitudes (the small
// ones reach FP16's subnormals).
float real_x(u32 c, u32 i)
{
    const u32 h = mix(c * 0x9e3779b9u + i + 7), g = mix(h ^ 0x85ebca6bu);
    float v = (float((h & 255) + (h >> 8 & 255) + (h >> 16 & 255) + (h >> 24)) - 510.0f) / 147.8f;
    if (g % 64 == 0)
        v *= 30;
    if (g % 97 == 1)
        v = 0;
    return v * (c % 7 == 3 ? 1e-3f : c % 7 == 5 ? 40.0f : 1.0f);
}

// The integer data's results for the 16 patterns, exact, with the proof that they are.
std::vector<float> integer_reference(const Arena &a, unsigned threads, double &bound)
{
    const Shape &s = a.shape;
    std::vector<float> ref(size_t(bases) * s.n);
    std::vector<double> worst(threads, 0);
    std::vector<int8_t> x(size_t(bases) * s.k);
    for (u32 b = 0; b < bases; ++b)
        for (u32 i = 0; i < s.k; ++i)
            x[size_t(b) * s.k + i] = int8_t(pattern(b, i));
    parallel(s.n, threads, [&](unsigned t, u32 first, u32 last) {
        std::vector<double> w(s.k), size(s.k);
        for (u32 r = first; r < last; ++r) {
            decode(s, a.base + r * s.row_bytes(), w.data(), size.data());
            for (u32 b = 0; b < bases; ++b) {
                const int8_t *xb = &x[size_t(b) * s.k];
                double sum = 0, terms = 0;
                for (u32 i = 0; i < s.k; ++i) {
                    sum += w[i] * xb[i];
                    terms += size[i] * (xb[i] ? 1 : 0);
                }
                ref[size_t(b) * s.n + r] = float(sum);
                worst[t] = std::max(worst[t], terms);
            }
        }
    });
    // Every term is a multiple of 2^-16. While the sizes of a row's terms add up to less than
    // 2^24 of those, no partial sum of any kernel can need more than FP32's 24 bits.
    bound = *std::max_element(worst.begin(), worst.end());
    if (!(bound < 256.0))
        die("%s k=%u n=%u: the integer data is not exact in FP32 (bound %.1f of 256); this is a fault of the "
            "benchmark, not of a kernel", s.name(), s.k, s.n, bound);
    return ref;
}
// The matrix as FP16 in slab layout (16 bytes for every 8 weights of a row: word j holds weight j
// and, in its high half, weight 4 + j). Returns how many weights FP16 does not hold exactly.
size_t build_f16(const Arena &a, unsigned threads)
{
    const Shape &s = a.shape;
    std::vector<size_t> inexact(threads, 0);
    parallel(s.n, threads, [&](unsigned t, u32 first, u32 last) {
        std::vector<double> w(s.k), size(s.k);
        std::vector<uint16_t> h(s.k);
        for (u32 r = first; r < last; ++r) {
            decode(s, a.base + r * s.row_bytes(), w.data(), size.data());
            for (u32 i = 0; i < s.k; ++i) {
                h[i] = weight16(w[i]);
                inexact[t] += double(dqg_check::value(h[i])) != w[i];
            }
            u32 *out = a.f16() + size_t(r) * s.k / 2;
            for (u32 g = 0; g < s.k / 8; ++g)
                for (u32 j = 0; j < 4; ++j)
                    out[g * 4 + j] = u32(h[g * 8 + j]) | u32(h[g * 8 + 4 + j]) << 16;
        }
    });
    size_t sum = 0;
    for (size_t count : inexact)
        sum += count;
    return sum;
}

// ---- plans -------------------------------------------------------------------------------------

struct Step {
    std::string kernel;
    ba_args args{};
    size_t work = 0; // what the backend counts against the budget of a submission
    u32 cols = 0;
    bool swap = false;       // column groups along X
    bool dqg = false;        // a dispatch of dqg-plan.h:
    dqg_plan::Launch launch; // that one
};
struct Plan {
    std::string method, note;
    std::string dqg;          // the dispatches of dqg-plan.h in a line
    std::vector<Step> steps;
    std::vector<Step> before; // run once, untimed, before a plan that is a part of these
    int weights = 0;          // what the dqg steps read as weights: the shape's format, or F16
    u32 cols = 0;             // the first columns of the batch, whose results the plan stores
    u32 taken = 0;            // of them, the columns of the dqg dispatches
    bool checked = true;      // and they are the products
    bool f32 = true;          // no step rounds an operand to FP16
    double model_us = 0;      // what dqg-plan.h and mmr-plan.h model for it; 0 where they have no number
    double macs = 0;          // multiply-adds of one execution
    double items = 0;         // for a plan without any: weights decoded or activations converted
    const char *item = "";
    // The dqg dispatches as dqg-plan.h words them, then kernel[columns] for every other kernel.
    std::string text() const
    {
        std::string out = dqg;
        for (size_t i = 0; i < steps.size();) {
            size_t end = i;
            u32 columns = 0;
            while (end < steps.size() && steps[end].kernel == steps[i].kernel && steps[end].swap == steps[i].swap)
                columns += steps[end++].cols;
            if (!steps[i].dqg)
                out += (out.empty() ? "" : " + ") + steps[i].kernel + (steps[i].swap ? "/swap" : "") + "[" +
                       std::to_string(columns) + "]";
            i = end;
        }
        return out.empty() ? note : out;
    }
    // Two plans with the same dispatches are one run.
    std::string key() const
    {
        std::string out(checked ? "c" : "t");
        for (const Step &st : steps) {
            out += st.kernel;
            out.append(reinterpret_cast<const char *>(&st.args), sizeof st.args);
        }
        return out;
    }
};
using Pack = std::map<std::string, ba_kernel>;

// The dispatches of a plan of dqg-plan.h for the first columns of the batch; `only`: of one kernel.
void add_launches(Plan &plan, const Arena &a, const dqg_plan::Plan &dq)
{
    const u64 base[] = {0, plan.weights == dqg_plan::F16 ? a.va(a.f16_at) : a.va(0), a.va(a.x_at), a.va(a.y_at),
                        a.va(a.scratch_at)};
    for (const dqg_plan::Launch &l : dq.launches) {
        Step st;
        st.kernel = dqg_plan::name(l.kernel, dq.fmt, l.tile);
        for (int b = 0; b < 4; ++b)
            if (l.buffers[b].base != dqg_plan::NONE)
                st.args.buffers[b] = base[l.buffers[b].base] + l.buffers[b].offset;
        memcpy(st.args.push, &l.push, sizeof l.push);
        memcpy(st.args.groups, l.groups, sizeof st.args.groups);
        st.work = l.work;
        st.cols = l.kernel == dqg_plan::DECODE ? 0 : l.push.cols;
        st.swap = l.kernel >= dqg_plan::MULTIPLY && l.push.swap;
        st.dqg = true;
        st.launch = l;
        plan.steps.push_back(st);
        plan.model_us += l.us;
    }
    plan.f32 = false;
}
// The dispatches of some kernels of a whole plan, to time them alone. The whole plan runs once
// before, so that what they read of the scratch is finite.
Plan part_of(const Plan &whole, const char *method, std::initializer_list<int> kernels)
{
    Plan plan;
    plan.method = method;
    plan.weights = whole.weights;
    plan.checked = plan.f32 = false;
    if (whole.steps.empty()) {
        plan.note = whole.note;
        return plan;
    }
    plan.before = whole.steps;
    plan.cols = whole.cols;
    for (const Step &st : whole.steps)
        if (st.dqg && std::find(kernels.begin(), kernels.end(), st.launch.kernel) != kernels.end()) {
            plan.steps.push_back(st);
            plan.model_us += st.launch.us;
        }
    if (plan.steps.empty())
        plan.note = "no such dispatch in " + whole.method;
    else
        plan.dqg = std::to_string(plan.steps.size()) + " x " + plan.steps[0].kernel + (plan.steps[0].swap ? "/swap" : "") +
                   " of " + whole.method;
    return plan;
}

// What GGML_AGX_FAST_PREFILL needs of a product (backend.cpp).
bool mmr_takes(const Shape &s, u32 tokens)
{
    return tokens >= 2 && s.k % mmr_plan::k_multiple(s.fmt) == 0 && s.weight_bytes() >= (1u << 20) &&
           s.weight_bytes() <= UINT32_MAX && u64(s.n) * tokens <= UINT32_MAX;
}
// Columns first .. first + count with one tile kernel, split to the submission budget (Plan::mmr_emit).
void mmr_run(Plan &plan, const Arena &a, const Kernel &kn, u32 &first, u32 count, bool swap)
{
    const Shape &s = a.shape;
    const size_t pass = s.weight_bytes(); // what one column group reads
    const u32 step = kn.cols * u32(std::min(std::max(size_t(1), command_budget / pass), size_t(1) << 16));
    for (const u32 end = first + count; first < end;) {
        const u32 batch = std::min(step, end - first), groups = ceildiv(batch, kn.cols), tiles = s.n / kn.rows;
        Step st;
        st.kernel = kn.name;
        st.args = {{a.va(0), a.va(a.x_at) + u64(first) * s.k * 4, a.va(a.y_at) + u64(first) * s.n * 4},
                   // The 20-word push block of mmr_push.glsl, as Plan::mmr_emit sends it.
                   {s.k, s.n, batch, s.k / 4, s.n, swap, 0x000f000fu, 0x0f0f0f0fu, 0x30303030u, 0x4b800000u,
                    0x4b800000u, 0x3a000000u, 0, 0x35000000u, 0, 0x00f000f0u, 0xf000f000u, 0x49800000u,
                    0x000003f0u, 0x37000000u},
                   {swap ? groups : tiles, swap ? tiles : groups, 1},
                   0};
        st.work = size_t(groups) * pass;
        st.cols = batch;
        st.swap = swap;
        plan.steps.push_back(st);
        plan.f32 = plan.f32 && kn.prec != 2;
        first += batch;
    }
}
// What the backend asks of mmr-plan.h for a product under the plain setting (Plan::mmr_request);
// fmt stays 0 where the pack has no kernel for it.
mmr_plan::Request request(const Pack &pack, const Shape &s)
{
    mmr_plan::Request r;
    r.available = mmr_plan::available(0, [&](const std::string &name) { return pack.count(name) != 0; });
    bool any = false;
    for (u32 i = 0; i < mmr_plan::tile_count; ++i)
        any = any || (mmr_plan::tiles[i].fmt == s.fmt && !mmr_plan::tiles[i].gu && (r.available >> i & 1));
    if (!any || s.k % mmr_plan::k_multiple(s.fmt))
        return r;
    r.fmt = s.fmt;
    r.k = s.k;
    r.n = s.n;
    return r;
}
// Columns first .. tokens as the backend plans them with GGML_AGX_FAST_PREFILL=1 at the production
// settings (Plan::node; GGML_AGX_MM_TILE gives Q8_0 the 64-column kqw tile): the whole batch of the
// baseline, or what the decode-once kernels left. Batches here have 32 columns or more, so the
// kernels made for two to four columns never come up.
void prefill_steps(Plan &plan, const Pack &pack, const Arena &a, u32 first, const u32 tokens)
{
    const Shape &s = a.shape;
    const std::string fmt = s.name();
    const size_t per_token = s.weight_bytes();
    const u32 start = first;
    const auto generic = [&](const std::string &kernel, u32 gx, u32 gy, size_t work, u32 cols) {
        Step st;
        st.kernel = kernel;
        st.args = {{a.va(0), a.va(a.x_at) + u64(first) * s.k * 4, a.va(a.y_at) + u64(first) * s.n * 4, a.va(a.x_at),
                    a.va(a.x_at)},
                   {s.k, s.k, s.k, s.n, 0, s.k, s.n, 0, 0, 1, 1, 1, 1},
                   {gx, gy, 1},
                   0};
        st.work = work;
        st.cols = cols;
        plan.steps.push_back(st);
        first += cols;
    };
    const auto tiled = [&](const std::string &kernel, u32 cols, u32 bn) {
        Step st;
        st.kernel = kernel;
        st.args = {{a.va(0), a.va(a.x_at) + u64(first) * s.k * 4, a.va(a.y_at) + u64(first) * s.n * 4},
                   {s.n, cols, s.k, s.k, s.k, s.n, s.k * s.n, s.k * cols, s.n * cols, 0, 1, s.k, 1, 1, 1, 1, cols},
                   {s.n / 64, cols / bn, 1},
                   0};
        st.work = size_t(cols / 32) * per_token;
        st.cols = cols;
        plan.steps.push_back(st);
        plan.f32 = false;
        first += cols;
    };
    mmr_plan::Request r = mmr_takes(s, tokens - first) ? request(pack, s) : mmr_plan::Request();
    // The plan for `cols` columns where the backend prefers it to the kernels it would replace:
    // tile_ and mv_, and for tiles of 32 columns what `blocks` says (Plan::node's mmr_for).
    const auto mmr_for = [&](u32 cols, int blocks) {
        mmr_plan::Choice choice;
        if (!r.fmt || cols < 2)
            return choice;
        r.cols = cols;
        choice = mmr_plan::choose(r);
        if (!choice.parts.empty() &&
            choice.us > (choice.measured ? 1.0 : mmr_plan::unmeasured_margin) *
                            mmr_plan::stock_us(s.fmt, s.k, s.n, cols, blocks))
            choice.parts.clear();
        return choice;
    };
    const auto mmr_steps = [&](const mmr_plan::Choice &choice) {
        for (const mmr_plan::Part &part : choice.parts) {
            const Kernel *kn = mmr_check::find_kernel(mmr_plan::name(*part.tile));
            if (!kn)
                die("mmr-plan.h has a tile that mmr_check.h has no kernel for: %s", mmr_plan::name(*part.tile).c_str());
            mmr_run(plan, a, *kn, first, part.cols, part.swap);
        }
        plan.model_us += choice.us;
    };
    // What takes tiles of 32 columns without the flag: 2 dense_* (Q8_0 rows that mm_* cannot tile),
    // 1 mm_*, 0 nothing.
    const u32 left = tokens - first;
    const int blocks32 = left < 32 ? 0 : (s.fmt == 8 && s.n % 64 && s.n >= 32 ? 2 : (!(s.n % 64) && !(s.k % 256) ? 1 : 0));
    {
        const mmr_plan::Choice choice = mmr_for(left, blocks32);
        if (!choice.parts.empty()) {
            mmr_steps(choice);
            return;
        }
    }
    if (blocks32 == 2) {
        plan.steps.clear();
        plan.note = "a dense_* kernel this benchmark does not model";
        return;
    }
    if (blocks32 == 1) {
        const bool alt = s.fmt == 8 && pack.count("mm_" + fmt + "_kqw") && left >= 64;
        tiled("mm_" + fmt + (alt ? "_kqw" : ""), left - left % (alt ? 64 : 32), alt ? 64 : 32);
        if (alt && tokens - first >= 32)
            tiled("mm_" + fmt, (tokens - first) - (tokens - first) % 32, 32);
        plan.model_us += mmr_plan::stock_us(s.fmt, s.k, s.n, first - start, 1);
        const mmr_plan::Choice choice = mmr_for(tokens - first, 0);
        if (!choice.parts.empty()) {
            mmr_steps(choice);
            return;
        }
    }
    if (first < tokens)
        plan.model_us += mmr_plan::stock_us(s.fmt, s.k, s.n, tokens - first, 0);
    const size_t limit = std::max(size_t(1), command_budget / per_token);
    while (first < tokens) {
        u32 batch = u32(std::min(limit, size_t(tokens - first)));
        if (batch < tokens - first && batch % 4)
            batch -= batch % 4;
        if (!batch) {
            plan.steps.clear();
            plan.note = "the backend refuses this product";
            return;
        }
        if (batch >= 4) {
            batch -= batch % 4;
            generic("tile_" + fmt, s.n, batch / 4, size_t(batch) * per_token, batch);
        } else
            generic("mv_" + fmt, ceildiv(s.n, s.fmt == 4 ? 2 : 1), batch, size_t(batch) * per_token, batch);
    }
}
Plan baseline_plan(const Pack &pack, const Arena &a, u32 tokens)
{
    Plan plan;
    plan.method = "prefill=1";
    plan.cols = tokens;
    plan.macs = double(a.shape.k) * a.shape.n * tokens;
    prefill_steps(plan, pack, a, 0, tokens);
    return plan;
}
// One tile kernel for all columns, as GGML_AGX_FAST_PREFILL=q4k=RxC (q8=) plans it with noswap or swap.
Plan kernel_plan(const Pack &pack, const Arena &a, const Kernel &kn, u32 tokens, bool swap)
{
    const Shape &s = a.shape;
    Plan plan;
    plan.method = std::string(kn.name) + (swap ? "/swap" : "");
    plan.cols = tokens;
    plan.macs = double(s.k) * s.n * tokens;
    if (!pack.count(kn.name) || s.n % kn.rows || !mmr_takes(s, tokens)) {
        plan.note = "not for this shape";
        return plan;
    }
    u32 first = 0;
    mmr_run(plan, a, kn, first, tokens, swap);
    for (u32 i = 0; i < mmr_plan::tile_count; ++i)
        if (mmr_plan::name(mmr_plan::tiles[i], u32(kn.prec)) == kn.name)
            plan.model_us = mmr_plan::tile_us(mmr_plan::tiles[i], s.k, s.n, tokens, swap, u32(kn.prec));
    return plan;
}
// Whether GGML_AGX_DEQUANT_GEMM=1 takes a product: its floors and its shape gate (dqg_plan::wanted).
// What it then sends is the plan of dqg=all,tile=32x32.
bool gate_takes(const Shape &s, u32 tokens)
{
    dqg_plan::Options o;
    MMR_CHECK(dqg_plan::parse("1", o) && o.on && !o.all);
    return dqg_plan::wanted({s.fmt, s.k, s.n, tokens, s.weight_bytes()}, o);
}
// The batch as GGML_AGX_DEQUANT_GEMM=<setting> plans it beside GGML_AGX_FAST_PREFILL=1.
Plan setting_plan(const Pack &pack, const Arena &a, u32 tokens, const std::string &setting)
{
    const Shape &s = a.shape;
    Plan plan;
    plan.method = "dqg=" + setting;
    plan.weights = s.fmt;
    plan.cols = tokens;
    plan.macs = double(s.k) * s.n * tokens;
    dqg_plan::Options o;
    std::string bad;
    if (!dqg_plan::parse(setting.c_str(), o, &bad) || !o.on)
        die("GGML_AGX_DEQUANT_GEMM=%s: %s", setting.c_str(), o.on ? "unknown option" : "that is off");
    const dqg_plan::Plan dq = dqg_plan::plan({s.fmt, s.k, s.n, tokens, s.weight_bytes()}, o, command_budget);
    if (dq.launches.empty()) {
        plan.note = "the scratch cannot hold a plan";
        return plan;
    }
    add_launches(plan, a, dq);
    plan.dqg = dq.text;
    plan.taken = dq.cols;
    // The columns left over go where the backend sends them. (prefill_steps drops every step where
    // it has no model of that.)
    if (dq.cols < tokens)
        prefill_steps(plan, pack, a, dq.cols, tokens);
    if (plan.steps.empty())
        plan.dqg.clear();
    return plan;
}
// The gate: the dense multiply over a matrix that is FP16 already, with the conversion of the
// activations. The whole passes of `tile` columns only.
Plan f16_plan(const Arena &a, u32 tokens, u32 tile, u32 chunk = 0)
{
    const Shape &s = a.shape;
    Plan plan;
    plan.method = "f16 gemm+xh 32x" + std::to_string(tile) + (chunk ? " chunk=" + std::to_string(chunk) : std::string());
    plan.weights = dqg_plan::F16;
    dqg_plan::Options o;
    o.tile = tile;
    if (chunk)
        o.chunk = chunk;
    const dqg_plan::Plan dq = dqg_plan::fused({dqg_plan::F16, s.k, s.n, tokens, s.f16_bytes()}, o, command_budget);
    if (dq.launches.empty()) {
        plan.note = "the scratch cannot hold a plan";
        return plan;
    }
    add_launches(plan, a, dq);
    plan.dqg = dq.text;
    plan.cols = plan.taken = dq.cols;
    plan.macs = double(s.k) * s.n * dq.cols;
    return plan;
}

// ---- running -----------------------------------------------------------------------------------

struct Machine {
    ba_device *dev = nullptr;
    bool emulate = false;
    Pack pack;
};
const char *const others[] = {"mm_q4_k", "mm_q8_0", "mm_q8_0_kqw", "tile_q4_k", "tile_q8_0", "mv_q4_k", "mv_q8_0"};
void load_pack(Machine &m, const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f)
        die("cannot open %s", path);
    for (;;) {
        char name[32];
        const size_t got = fread(name, 1, sizeof name, f);
        if (!got && feof(f))
            break;
        ba_kernel k{};
        if (got != sizeof name || !name[0] || name[31] || fread(&k, sizeof k, 1, f) != 1 || k.magic != BA_MAGIC ||
            !k.code_size || k.code_size > BA_CODE_LIMIT || k.launch_words != BA_DISPATCH_WORDS)
            die("%s is not a G13S kernel pack", path);
        std::vector<uint8_t> code(k.code_size);
        if (fread(code.data(), 1, code.size(), f) != code.size())
            die("%s is truncated", path);
        bool wanted = !strncmp(name, "dqg_", 4) || (!strncmp(name, "mmr_", 4) && !strstr(name, "gate_up_glu"));
        for (const char *other : others)
            wanted = wanted || !strcmp(name, other);
        if (!wanted)
            continue;
        if (m.dev && ba_upload(m.dev, &k, code.data()))
            die("cannot upload %s", name);
        m.pack[name] = k;
    }
    fclose(f);
    for (const dqg_check::Named &kn : dqg_check::kernels)
        if (!m.pack.count(kn.name))
            die("%s has no %s: build the pack with GGML_AGX_DEQUANT_GEMM=1", path, kn.name);
}
// Every bound buffer inside the allocation and aligned; the kernel in the pack.
void validate(const Machine &m, const Arena &a, const Plan &plan)
{
    for (const std::vector<Step> *steps : {&plan.before, &plan.steps})
        for (const Step &st : *steps) {
            const auto kernel = m.pack.find(st.kernel);
            if (kernel == m.pack.end())
                die("%s: the pack has no %s", plan.method.c_str(), st.kernel.c_str());
            for (int b = 0; b < BA_MAX_BINDINGS; ++b)
                if (kernel->second.mask & (1u << b))
                    if (st.args.buffers[b] < a.va(0) || st.args.buffers[b] >= a.va(a.total) || st.args.buffers[b] % 16)
                        die("%s: %s binding %d is outside the allocation or unaligned", plan.method.c_str(),
                            st.kernel.c_str(), b);
            for (u32 g : st.args.groups)
                if (!g)
                    die("%s: %s has an empty grid", plan.method.c_str(), st.kernel.c_str());
        }
}
// The steps in the CPU lane emulators: each binding of a dqg step is what its launch says and no
// more, and the scratch it may touch is poisoned before it stores.
void emulate(const Arena &a, const std::vector<Step> &steps, int weights)
{
    const Shape &s = a.shape;
    dqg_check::Memory mem;
    mem.weights = weights == dqg_plan::F16 ? a.base + a.f16_at : a.base;
    mem.weight_bytes = weights == dqg_plan::F16 ? s.f16_bytes() : s.weight_bytes();
    mem.x = a.x(), mem.x_bytes = a.x_end() - a.x_at;
    mem.y = a.y(), mem.y_bytes = a.y_end() - a.y_at;
    mem.scratch = a.base + a.scratch_at, mem.scratch_bytes = dqg_plan::max_scratch;
    mem.poison = true;
    for (const Step &st : steps) {
        if (st.dqg) {
            dqg_check::emulate(st.launch, weights, mem);
            continue;
        }
        const Kernel *kn = mmr_check::find_kernel(st.kernel);
        MMR_CHECK(kn);
        memcpy(&mmr_emu::p, st.args.push, sizeof mmr_emu::p);
        mmr_emu::ctx = mmr_emu::Context();
        mmr_emu::ctx.weights = a.base + (st.args.buffers[0] - a.va(0));
        mmr_emu::ctx.weight_bytes = s.weight_bytes();
        mmr_emu::ctx.input = reinterpret_cast<const float *>(a.base + (st.args.buffers[1] - a.va(0)));
        mmr_emu::ctx.input_floats = (a.x_end() - (st.args.buffers[1] - a.va(0))) / 4;
        mmr_emu::ctx.output = reinterpret_cast<float *>(a.base + (st.args.buffers[2] - a.va(0)));
        mmr_emu::ctx.output_floats = (a.y_end() - (st.args.buffers[2] - a.va(0))) / 4;
        for (u32 gy = 0; gy < st.args.groups[1]; ++gy)
            for (u32 gx = 0; gx < st.args.groups[0]; ++gx) {
                mmr_emu::ctx.wg_x = gx;
                mmr_emu::ctx.wg_y = gy;
                kn->run();
            }
    }
}
// Whether the emulators have every kernel of the steps.
bool emulated(const std::vector<Step> &steps)
{
    for (const Step &st : steps)
        if (!st.dqg && !mmr_check::find_kernel(st.kernel))
            return false;
    return true;
}
struct Timing {
    double median = 0, min = 0;
    unsigned reps = 1;
};
// Time one execution of the steps on the GPU. Steps within the budget are one submission, repeated
// in the stream until a submission takes about 20 ms; more are split as the backend does.
Timing run(Machine &m, const std::string &method, const std::vector<Step> &steps, int trials)
{
    using Clock = std::chrono::steady_clock;
    std::vector<std::vector<const Step *>> parts(1);
    size_t work = 0, total = 0;
    for (const Step &st : steps) {
        if (!parts.back().empty() && work + st.work > command_budget) {
            parts.emplace_back();
            work = 0;
        }
        parts.back().push_back(&st);
        work += st.work;
        total += st.work;
    }
    const auto record = [&](const std::vector<const Step *> &part, unsigned reps) {
        ba_reset(m.dev);
        for (unsigned r = 0; r < reps; ++r)
            for (const Step *st : part)
                if (ba_record(m.dev, &m.pack.at(st->kernel), &st->args))
                    die("%s: cannot record %s", method.c_str(), st->kernel.c_str());
    };
    const auto submit = [&] {
        const auto start = Clock::now();
        if (ba_run(m.dev))
            die("%s: the GPU rejected or failed the submission", method.c_str());
        return std::chrono::duration<double>(Clock::now() - start).count();
    };
    Timing t;
    std::vector<double> seconds;
    if (parts.size() == 1) {
        record(parts[0], 1);
        const double first = submit();
        if (first < 0.02 && trials > 1) {
            const double want = std::ceil(0.02 / std::max(first, 1e-6));
            t.reps = unsigned(std::min({want, double(capacity / steps.size()),
                                        double(std::max(size_t(1), command_budget / std::max(total, size_t(1)))),
                                        256.0}));
            t.reps = std::max(t.reps, 1u);
        }
        if (t.reps > 1) {
            record(parts[0], t.reps);
            submit();
        }
        for (int i = 0; i < trials; ++i)
            seconds.push_back(submit() / t.reps);
    } else {
        for (int i = 0; i <= trials; ++i) {
            double sum = 0;
            for (const auto &part : parts) {
                record(part, 1);
                sum += submit();
            }
            if (i)
                seconds.push_back(sum);
        }
    }
    std::sort(seconds.begin(), seconds.end());
    t.median = seconds[seconds.size() / 2];
    t.min = seconds[0];
    return t;
}

// ---- checks ------------------------------------------------------------------------------------

bool all_bytes(const uint8_t *p, size_t count, uint8_t value)
{
    for (size_t i = 0; i < count; ++i)
        if (p[i] != value)
            return false;
    return true;
}
void arm(const Arena &a)
{
    memset(a.base + a.y_at, 0xff, a.y_end() - a.y_at);
}
// Nothing stored outside the first `cols` result columns and the scratch.
std::string guards(const Arena &a, u32 cols)
{
    const size_t used = a.y_at + size_t(cols) * a.shape.n * 4;
    if (!all_bytes(a.base + used, a.y_end() - used, 0xff))
        return "FAIL: stored past the last column";
    if (!all_bytes(a.base + a.weights_end(), a.f16_at - a.weights_end(), 0xa5) ||
        !all_bytes(a.base + a.f16_end(), a.x_at - a.f16_end(), 0xa5) ||
        !all_bytes(a.base + a.x_end(), a.y_at - a.x_end(), 0xa5) ||
        !all_bytes(a.base + a.y_end(), a.scratch_at - a.y_end(), 0xa5) ||
        !all_bytes(a.base + a.scratch_end(), a.total - a.scratch_end(), 0xa5))
        return "FAIL: stored outside the results and the scratch";
    return "";
}
// The integer data: every result of the first `cols` columns bit for bit.
std::string check_integer(const Arena &a, const std::vector<float> &ref, u32 cols, bool exact, const char *what)
{
    const Shape &s = a.shape;
    std::string bad = guards(a, cols);
    if (!bad.empty())
        return bad;
    size_t wrong = 0;
    mmr_check::Error error;
    for (u32 c = 0; c < cols; ++c) {
        const float scale = column_scale(c), *want = &ref[size_t(c % bases) * s.n], *got = a.y() + size_t(c) * s.n;
        for (u32 r = 0; r < s.n; ++r) {
            const float expected = want[r] * scale;
            error.add(got[r], expected);
            if (!(got[r] == expected) && !wrong++ && exact)
                fprintf(stderr, "bench_dequant_gemm: %s %s k=%u n=%u: column %u row %u is %a, expected %a\n", what,
                        s.name(), s.k, s.n, c, r, got[r], expected);
        }
    }
    char text[112];
    if (exact) {
        if (!wrong)
            return "exact";
        snprintf(text, sizeof text, "FAIL: %zu of %zu results differ (rel L2 %.2e)", wrong, error.outputs, error.rel());
        return text;
    }
    // mm_* rounds its operands on the way; the integer data survives that, but it is not held to it.
    snprintf(text, sizeof text, "%srel L2 %.1e", error.bad || !(error.rel() <= 5e-3) ? "FAIL: " : "", error.rel());
    return text;
}

struct Options {
    bool dry = false, emulate = false, plans = false, sweep = false, tiles = false;
    int trials = 5;
    unsigned threads = 4;
    std::string only;
    std::vector<Shape> shapes;
    std::vector<u32> batches;
    std::vector<std::string> settings;
};
struct Row {
    Shape shape;
    u32 batch;
    std::string method;
    double seconds, model_us, macs;
};

void print_plan(const Arena &a, u32 batch, const Plan &plan)
{
    printf("plan %s %u %u %u %s\n", a.shape.name(), a.shape.k, a.shape.n, batch, plan.method.c_str());
    for (const Step &st : plan.steps) {
        printf("  %s", st.kernel.c_str());
        for (int b = 0; b < 5; ++b) {
            const u64 at = st.args.buffers[b] - a.va(0);
            // Weights, the FP16 matrix, activations, results, scratch.
            const size_t starts[] = {0, a.f16_at, a.x_at, a.y_at, a.scratch_at};
            int region = 4;
            while (region && at < starts[region])
                --region;
            if (!st.args.buffers[b])
                printf(" -");
            else
                printf(" %c+%zu", "whxys"[region], size_t(at - starts[region]));
        }
        int last = 31;
        while (last > 0 && !st.args.push[last])
            --last;
        printf(" push");
        for (int i = 0; i <= last; ++i)
            printf("%c%x", i ? ',' : '=', st.args.push[i]);
        printf(" groups=%u,%u,%u work=%zu\n", st.args.groups[0], st.args.groups[1], st.args.groups[2], st.work);
    }
}

// All plans of one shape. Returns the number of failed checks.
int bench_shape(Machine &m, const Options &o, const Shape &s, std::vector<Row> &rows)
{
    const u32 cols = std::max(accuracy_cols, *std::max_element(o.batches.begin(), o.batches.end()));
    Arena a(s, cols);
    u32 handle = 0;
    if (m.dev)
        a.base = static_cast<uint8_t *>(ba_alloc(m.dev, BA_BUFFERS_VA, a.total, &handle));
    else
        a.base = static_cast<uint8_t *>(aligned_alloc(16384, a.total));
    if (!a.base)
        die("cannot allocate %zu bytes", a.total);
    memset(a.base, 0xa5, a.total);
    fill_weights(a, o.threads);
    set_scales(a, false);
    fill_integer_x(a);
    double bound = 0;
    const std::vector<float> ref = integer_reference(a, o.threads, bound);
    if (const size_t inexact = build_f16(a, o.threads))
        die("%s k=%u n=%u: %zu weights of the integer data are not exact in FP16; this is a fault of the benchmark, "
            "not of a kernel", s.name(), s.k, s.n, inexact);
    printf("# %s %u %u: integer data exact in FP16 and FP32 (largest sum of term sizes %.1f, limit 256)\n", s.name(),
           s.k, s.n, bound);
    int failed = 0;
    // A field of the CSV: quoted where it has a comma.
    const auto field = [](const std::string &text) {
        return text.find(',') == std::string::npos ? text : "\"" + text + "\"";
    };
    const auto line = [&](u32 batch, const Plan &plan, const char *data, const Timing *t, const std::string &check) {
        printf("%s,%u,%u,%u,%s,%s,%s,%zu,", s.name(), s.k, s.n, batch, field(plan.method).c_str(),
               field(plan.text()).c_str(), data, plan.steps.size());
        char model[32] = "";
        if (plan.model_us > 0 && !strcmp(data, "integer"))
            snprintf(model, sizeof model, "%.1f", plan.model_us);
        std::string verdict = check;
        if (t) {
            printf("%u,%.1f,%.1f,%s,", t->reps, t->median * 1e6, t->min * 1e6, model);
            if (plan.macs > 0)
                printf("%.3f,%.3f,", plan.macs / t->median / 1e12, 2 * plan.macs / t->median / 1e12);
            else {
                char rate[64];
                snprintf(rate, sizeof rate, "; %.2f G %s a second", plan.items / t->median / 1e9, plan.item);
                verdict += rate;
                printf(",,");
            }
        } else
            printf(",,,%s,,,", model);
        printf("%s\n", field(verdict).c_str());
        fflush(stdout);
        failed += !check.compare(0, 4, "FAIL");
    };
    const auto wanted = [&](const Plan &plan) {
        return o.only.empty() || plan.method.find(o.only) != std::string::npos;
    };
    // Whether the plan can run here; if not, its line says why.
    const auto ready = [&](u32 batch, const Plan &plan, const char *data) {
        validate(m, a, plan);
        if (o.plans)
            print_plan(a, batch, plan);
        if (m.dev || (m.emulate && plan.checked && emulated(plan.steps)))
            return true;
        line(batch, plan, data, nullptr, o.dry ? "dry" : plan.checked ? "not emulated" : "not emulated: timing only");
        return false;
    };
    // One execution with the results armed: timed on the GPU, emulated without one.
    const auto run_plan = [&](const Plan &plan, bool timed) {
        Timing t;
        if (m.dev && !plan.before.empty())
            run(m, plan.method, plan.before, 1);
        arm(a);
        if (m.dev)
            t = run(m, plan.method, plan.steps, timed ? o.trials : 1);
        else
            emulate(a, plan.steps, plan.weights);
        return t;
    };
    // The settings of GGML_AGX_DEQUANT_GEMM to run: the two modes with either tile (the first two are
    // what the parts below are taken from), then what was asked for.
    std::vector<std::string> settings = {"all,tile=32x16", "all,slab,tile=32x16", "all,tile=32x32",
                                         "all,slab,tile=32x32"};
    if (o.sweep)
        for (const char *more :
             {"all,tile=32x16,chunk=64", "all,tile=32x16,chunk=256", "all,tile=32x16,chunk=512",
              "all,tile=32x16,strips=64", "all,tile=32x16,strips=104", "all,tile=32x16,strips=208",
              "all,tile=32x16,chunk=64,strips=104", "all,tile=32x16,mb=4", "all,tile=32x16,mb=2",
              "all,tile=32x32,chunk=64", "all,tile=32x32,chunk=96", "all,tile=32x32,chunk=256",
              "all,tile=32x32,chunk=512", "all,tile=32x32,strips=104", "all,slab,tile=32x16,kslab=2",
              "all,slab,tile=32x16,kslab=4", "all,slab,tile=32x16,noswap", "all,slab,tile=32x16,chunk=64",
              "all,slab,tile=32x16,chunk=256", "all,slab,tile=32x32,kslab=2", "all,slab,tile=32x16,x32",
              "all,slab,tile=32x16,x32,kslab=2"})
            settings.push_back(more);
    settings.insert(settings.end(), o.settings.begin(), o.settings.end());
    for (u32 batch : o.batches) {
        std::vector<Plan> plans;
        plans.push_back(baseline_plan(m.pack, a, batch));
        for (const Kernel &kn : mmr_check::kernels) {
            if (kn.fmt != s.fmt || kn.gu)
                continue;
            const std::string name = kn.name;
            if (o.tiles || name == "mmr_q4k_f32_16x16" || name == "mmr_q8_f32_32x16" || name == "mmr_q8_f32_16x16")
                for (bool swap : {false, true})
                    plans.push_back(kernel_plan(m.pack, a, kn, batch, swap));
        }
        // The gate first, then the same with the conversion, for either tile; with --sweep, in other
        // chunks of columns.
        for (u32 tile : {16u, 32u})
            for (u32 chunk : {0u, 32u, 64u, 256u, 512u}) {
                if (chunk && (!o.sweep || chunk > batch))
                    continue;
                const Plan whole = f16_plan(a, batch, tile, chunk);
                Plan gate = part_of(whole, "f16 gemm", {dqg_plan::FUSED});
                gate.method += " 32x" + std::to_string(tile);
                if (chunk)
                    gate.method += " chunk=" + std::to_string(chunk);
                gate.macs = whole.macs;
                plans.push_back(gate);
                if (!chunk)
                    plans.push_back(whole);
            }
        for (const std::string &setting : settings)
            plans.push_back(setting_plan(m.pack, a, batch, setting));
        {
            const Plan &fused = plans[plans.size() - settings.size()], &slab = plans[plans.size() - settings.size() + 1];
            Plan decode = part_of(slab, "slab decode only", {dqg_plan::DECODE});
            // The matrix is decoded once for every chunk of columns.
            u32 chunks = 0;
            for (const Step &st : slab.steps)
                chunks += st.dqg && st.launch.kernel == dqg_plan::XH;
            decode.items = double(s.k) * s.n * chunks;
            decode.item = "weights";
            Plan multiply = part_of(slab, "slab multiply only", {dqg_plan::MULTIPLY, dqg_plan::MULTIPLY_X32});
            multiply.macs = double(s.k) * s.n * slab.taken;
            Plan convert = part_of(fused, "xh only", {dqg_plan::XH});
            convert.items = double(s.k) * fused.taken;
            convert.item = "activations";
            plans.push_back(decode);
            plans.push_back(multiply);
            plans.push_back(convert);
        }
        // Settings that plan the same dispatches share one run.
        struct Done {
            std::string method;
            Timing t;
        };
        std::map<std::string, Done> done;
        for (const Plan &plan : plans) {
            if (!wanted(plan))
                continue;
            if (plan.steps.empty()) {
                line(batch, plan, "integer", nullptr, "skipped: " + plan.note);
                continue;
            }
            if (std::max(plan.steps.size(), plan.before.size()) > capacity) {
                line(batch, plan, "integer", nullptr, "skipped: more dispatches than the benchmark has slots");
                continue;
            }
            if (!ready(batch, plan, "integer"))
                continue;
            const auto twin = done.find(plan.key());
            if (twin != done.end()) {
                line(batch, plan, "integer", m.dev ? &twin->second.t : nullptr, "the plan of " + twin->second.method);
                if (m.dev)
                    rows.push_back({s, batch, plan.method, twin->second.t.median, plan.model_us, plan.macs});
                continue;
            }
            const Timing t = run_plan(plan, true);
            std::string check;
            if (plan.checked) {
                check = check_integer(a, ref, plan.cols, plan.f32 || plan.steps[0].dqg, plan.method.c_str());
                if (plan.cols < batch && check.compare(0, 4, "FAIL"))
                    check += " (the first " + std::to_string(plan.cols) + " columns)";
            } else {
                // Some dispatches of a plan: there is no product to compare.
                check = guards(a, plan.cols);
                if (check.empty())
                    check = "timing only";
            }
            line(batch, plan, "integer", m.dev ? &t : nullptr, check);
            done[plan.key()] = {plan.method, t};
            if (m.dev)
                rows.push_back({s, batch, plan.method, t.median, plan.model_us, plan.macs});
        }
    }

    // Real data: other block scales, real activations in the first 64 columns, sampled rows.
    set_scales(a, true);
    const size_t rounded = build_f16(a, o.threads);
    for (u32 c = 0; c < accuracy_cols; ++c)
        for (u32 i = 0; i < s.k; ++i)
            a.x()[size_t(c) * s.k + i] = real_x(c, i);
    std::vector<uint16_t> x16(size_t(accuracy_cols) * s.k);
    for (size_t i = 0; i < x16.size(); ++i)
        x16[i] = dqg_check::half(a.x()[i]);
    std::vector<u32> sample(std::min(s.n, 384u));
    for (size_t i = 0; i < sample.size(); ++i)
        sample[i] = s.n <= 384 ? u32(i) : mix(u32(i) + 99) % s.n;
    // The exact product, and the sum the emulator makes of the FP16 weights and activations.
    std::vector<double> want(sample.size() * accuracy_cols);
    std::vector<float> model(want.size());
    parallel(u32(sample.size()), o.threads, [&](unsigned, u32 first, u32 last) {
        std::vector<double> w(s.k), size(s.k);
        std::vector<uint16_t> w16(s.k);
        for (u32 i = first; i < last; ++i) {
            decode(s, a.base + sample[i] * s.row_bytes(), w.data(), size.data());
            for (u32 j = 0; j < s.k; ++j)
                w16[j] = weight16(w[j]);
            for (u32 c = 0; c < accuracy_cols; ++c) {
                double sum = 0;
                for (u32 j = 0; j < s.k; ++j)
                    sum += w[j] * a.x()[size_t(c) * s.k + j];
                want[size_t(i) * accuracy_cols + c] = sum;
                model[size_t(i) * accuracy_cols + c] = dqg_check::model_dot(w16.data(), &x16[size_t(c) * s.k], s.k);
            }
        }
    });
    printf("# %s %u %u: real data, %zu of %zu weights are rounded by FP16\n", s.name(), s.k, s.n, rounded,
           size_t(s.k) * s.n);
    {
        std::vector<Plan> plans = {baseline_plan(m.pack, a, accuracy_cols), f16_plan(a, accuracy_cols, 16),
                                   f16_plan(a, accuracy_cols, 32)};
        for (const char *setting :
             {"all,tile=32x16", "all,tile=32x16,chunk=32,strips=5", "all,tile=32x32", "all,tile=32x32,chunk=32,strips=5",
              "all,slab,tile=32x16", "all,slab,tile=32x16,kslab=3,noswap", "all,slab,tile=32x32", "all,slab,tile=32x16,x32"})
            plans.push_back(setting_plan(m.pack, a, accuracy_cols, setting));
        for (const Plan &plan : plans) {
            if (plan.steps.empty() || plan.steps.size() > capacity || !wanted(plan) ||
                !ready(accuracy_cols, plan, "real"))
                continue;
            run_plan(plan, false);
            const double limit = plan.f32 ? f32_limit : half_limit;
            mmr_check::Error error;
            size_t same = 0, unwritten = 0;
            for (size_t i = 0; i < sample.size(); ++i)
                for (u32 c = 0; c < accuracy_cols; ++c) {
                    const float got = a.y()[size_t(c) * s.n + sample[i]];
                    error.add(got, want[i * accuracy_cols + c]);
                    same += !memcmp(&got, &model[i * accuracy_cols + c], 4);
                }
            MMR_CHECK(plan.cols == accuracy_cols);
            for (size_t i = 0; i < size_t(accuracy_cols) * s.n; ++i)
                unwritten += !std::isfinite(a.y()[i]);
            const std::string outside = guards(a, accuracy_cols);
            const bool bad = !outside.empty() || unwritten || error.bad || !(error.rel() <= limit);
            // The largest error is given against the RMS of the results: the data's scale is arbitrary.
            char text[256];
            if (!outside.empty())
                snprintf(text, sizeof text, "%s", outside.c_str());
            else if (plan.steps[0].dqg)
                snprintf(text, sizeof text, "%srel L2 %.1e (limit %.0e), max abs error %.1e of the RMS result, %zu of %zu "
                                            "sampled results equal the emulator's sum%s",
                         bad ? "FAIL: " : "", error.rel(), limit, error.worst_rel(), same, want.size(),
                         unwritten ? ", results that are not finite" : "");
            else
                snprintf(text, sizeof text, "%srel L2 %.1e (limit %.0e), max abs error %.1e of the RMS result%s",
                         bad ? "FAIL: " : "", error.rel(), limit, error.worst_rel(),
                         unwritten ? ", results that are not finite" : "");
            line(accuracy_cols, plan, "real", nullptr, text);
        }
    }

    // Read back: the scratch after a conversion and after a decode, on the real data.
    const auto run_steps = [&](const std::vector<Step> &steps, int weights) {
        if (m.dev)
            run(m, "read back", steps, 1);
        else
            emulate(a, steps, weights);
    };
    if (!o.dry && (o.only.empty() || o.only == "read back")) {
        {
            // The pairs of the 64 columns, each conversion on its own: word i of pair p is K i of
            // column 2 p, and of column 2 p + 1 above it.
            Plan plan = part_of(setting_plan(m.pack, a, accuracy_cols, "all,tile=32x16"), "read back: conversion",
                                {dqg_plan::XH});
            MMR_CHECK(!plan.steps.empty());
            plan.before.clear();
            validate(m, a, plan);
            size_t wrong = 0, pairs = 0;
            for (const Step &st : plan.steps) {
                const dqg_plan::Launch &l = st.launch;
                MMR_CHECK(l.buffers[1].offset == 0 && l.buffers[0].offset % (size_t(s.k) * 4) == 0);
                const u32 first = u32(l.buffers[0].offset / (size_t(s.k) * 4));
                run_steps({st}, s.fmt);
                for (u32 p = 0; p < l.push.cols / 2; ++p)
                    for (u32 i = 0; i < s.k; ++i, ++pairs) {
                        const size_t even = size_t(first + 2 * p) * s.k + i, odd = even + s.k;
                        const u32 expected = u32(x16[even]) | u32(x16[odd]) << 16;
                        const u32 got = a.scratch()[size_t(p) * s.k + i];
                        if (got != expected && !wrong++)
                            fprintf(stderr, "bench_dequant_gemm: conversion: columns %u and %u, K %u: %08x, expected %08x "
                                            "(%a, %a)\n", first + 2 * p, first + 2 * p + 1, i, got, expected, a.x()[even],
                                    a.x()[odd]);
                    }
            }
            char text[160];
            if (wrong)
                snprintf(text, sizeof text, "FAIL: %zu of %zu pairs are not the activations rounded to nearest even", wrong,
                         pairs);
            else
                snprintf(text, sizeof text, "%zu activations word for word: rounded to nearest even", 2 * pairs);
            line(accuracy_cols, plan, "real", nullptr, text);
        }
        {
            // Three slabs of a slab plan, each decoded on its own: 256 rows of up to four 256-wide blocks.
            Plan whole = setting_plan(m.pack, a, 32, "all,slab,tile=32x16,kslab=4,srows=256");
            std::vector<Step> decodes;
            for (const Step &st : whole.steps)
                if (st.dqg && st.launch.kernel == dqg_plan::DECODE)
                    decodes.push_back(st);
            MMR_CHECK(!decodes.empty());
            size_t weights = 0, apart = 0, once = 0, wrong = 0;
            std::vector<double> w(s.k), size(s.k);
            Plan plan;
            plan.method = "read back: decode";
            plan.weights = s.fmt;
            plan.dqg = "slabs of " + whole.method;
            for (size_t pick : {size_t(0), decodes.size() / 2, decodes.size() - 1}) {
                const Step &st = decodes[pick];
                if (!plan.steps.empty() && !memcmp(&plan.steps.back().args, &st.args, sizeof st.args))
                    continue;
                plan.steps.push_back(st);
                validate(m, a, plan);
                run_steps({st}, s.fmt);
                const dqg_plan::Launch &l = st.launch;
                const u32 deep = l.push.blocks, row_words = deep * 128;
                const u32 *slab = a.scratch() + l.buffers[1].offset / 4;
                for (u32 r = 0; r < l.groups[0] * 32; ++r) {
                    decode(s, a.base + (l.push.wrow + r) * s.row_bytes(), w.data(), size.data());
                    for (u32 i = 0; i < deep * 256; ++i) {
                        // Weight i of the slab's row: half 0 of word 4 g + j for i = 8 g + j, half 1 for 8 g + 4 + j.
                        const u32 word = slab[size_t(r) * row_words + (i / 8) * 4 + i % 4];
                        const uint16_t got = uint16_t(i % 8 < 4 ? word : word >> 16);
                        const double exact = w[l.push.wblk * 256 + i];
                        const uint16_t twice = weight16(exact), single = weight16(exact, true);
                        ++weights;
                        apart += twice != single;
                        if (got == twice)
                            continue;
                        if (got == single)
                            ++once;
                        else if (!wrong++)
                            fprintf(stderr, "bench_dequant_gemm: decode: row %u K %u is %04x, expected %04x (%a)\n",
                                    l.push.wrow + r, l.push.wblk * 256 + i, got, twice, exact);
                    }
                }
            }
            char text[224];
            if (wrong)
                snprintf(text, sizeof text, "FAIL: %zu of %zu decoded weights are neither rounding of the stock weight",
                         wrong, weights);
            else if (once)
                snprintf(text, sizeof text, "%zu weights word for word: %zu of the %zu that tell the two roundings apart are "
                                            "the exact number rounded once, the rest the FP32 number rounded to FP16",
                         weights, once, apart);
            else
                snprintf(text, sizeof text, "%zu weights word for word: the stock dequantizer's FP32 number rounded to FP16 "
                                            "(%zu of them tell that from rounding the exact number once)",
                         weights, apart);
            line(32, plan, "real", nullptr, text);
        }
    }
    if (m.dev) {
        if (ba_free(m.dev, a.base, BA_BUFFERS_VA, a.total, handle))
            die("cannot release the buffers");
    } else
        free(a.base);
    return failed;
}

std::vector<std::string> split(const std::string &list)
{
    std::vector<std::string> out;
    for (size_t at = 0; at <= list.size();) {
        const size_t end = std::min(list.find(',', at), list.size());
        if (end > at)
            out.push_back(list.substr(at, end - at));
        at = end + 1;
    }
    return out;
}
Options parse(int argc, char **argv)
{
    Options o;
    // Muse: ffn_gate/ffn_up and ffn_down (Q4_K), the attention projections (Q8_0), and a 6144-row
    // Q8_0 projection.
    std::string shapes = "q4k:6656:19968,q4k:19968:6656,q8:6656:4096,q8:6656:6144,q8:4096:6656";
    std::string batches = "64,128,184,512";
    bool chosen = false, sized = false;
    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        const auto value = [&] {
            if (i + 1 >= argc)
                die("%s needs a value", arg.c_str());
            return std::string(argv[++i]);
        };
        if (arg == "--dry-run")
            o.dry = true;
        else if (arg == "--emulate")
            o.emulate = true;
        else if (arg == "--plans")
            o.plans = true;
        else if (arg == "--sweep")
            o.sweep = true;
        else if (arg == "--tiles")
            o.tiles = true;
        else if (arg == "--shapes") {
            shapes = value();
            chosen = true;
        } else if (arg == "--batches") {
            batches = value();
            sized = true;
        } else if (arg == "--setting")
            o.settings.push_back(value());
        else if (arg == "--only")
            o.only = value();
        else if (arg == "--trials")
            o.trials = atoi(value().c_str());
        else if (arg == "--threads")
            o.threads = unsigned(atoi(value().c_str()));
        else
            die("unknown option %s", arg.c_str());
    }
    // The emulators run about a hundred million multiply-adds a second: small matrices, just past
    // the megabyte GGML_AGX_FAST_PREFILL asks for, and a batch with columns left over.
    if (o.emulate && !chosen)
        shapes = "q4k:1024:1824,q8:512:2048";
    if (o.emulate && !sized)
        batches = "64,69";
    for (const std::string &text : split(shapes)) {
        char fmt[8];
        Shape s{};
        const int fields = sscanf(text.c_str(), "%7[^:]:%u:%u", fmt, &s.k, &s.n);
        s.fmt = !strcmp(fmt, "q4k") ? 4 : (!strcmp(fmt, "q8") ? 8 : 0);
        if (fields < 3 || !s.fmt)
            die("bad shape %s (q4k:K:N or q8:K:N)", text.c_str());
        if (!s.k || s.k % 256 || !s.n || s.n % 32 || s.weight_bytes() > UINT32_MAX)
            die("bad shape %s: K must be a multiple of 256 and N of 32", text.c_str());
        o.shapes.push_back(s);
    }
    for (const std::string &text : split(batches)) {
        const int batch = atoi(text.c_str());
        if (batch < 32 || batch > 4096)
            die("bad batch %s (32 to 4096)", text.c_str());
        o.batches.push_back(u32(batch));
    }
    for (const std::string &setting : o.settings) {
        dqg_plan::Options parsed;
        std::string bad;
        if (!dqg_plan::parse(setting.c_str(), parsed, &bad))
            die("--setting %s: unknown option '%s'", setting.c_str(), bad.c_str());
        if (!parsed.on)
            die("--setting %s: that is off", setting.c_str());
    }
    if (o.shapes.empty() || o.batches.empty() || o.trials < 1 || o.trials > 999 || o.trials % 2 == 0 || !o.threads ||
        o.threads > 64 || (o.dry && o.emulate))
        die("expected shapes, batches, an odd trial count, 1 to 64 threads, and one of --dry-run and --emulate");
    return o;
}
} // namespace

int main(int argc, char **argv)
{
    if (argc < 2 || argv[1][0] == '-')
        die("usage: bench_dequant_gemm PACK [--dry-run | --emulate] [--shapes q4k:K:N,q8:K:N,...] "
            "[--batches 64,128,...] [--setting VALUE]... [--sweep] [--tiles] [--only TEXT] [--trials ODD] "
            "[--threads N] [--plans]");
    const Options o = parse(argc, argv);
    // The emulators' arithmetic is the shaders' only without contraction of a * b + c.
    volatile float one = 1.0f + 0x1p-13f, other = 1.0f - 0x1p-13f, minus = -1.0f;
    const float unfused = one * other + minus;
    if (unfused != 0.0f)
        die("built with floating-point contraction; use -ffp-contract=off");
    Machine m;
    m.emulate = o.emulate;
    if (!o.dry && !o.emulate && !(m.dev = ba_open(2u << 20, capacity)))
        die("cannot open the GPU (an M1-family Mac with the asahi driver is needed; try --dry-run)");
    load_pack(m, argv[1]);
    puts("format,K,N,batch,method,plan,data,dispatches,reps,median_us,min_us,model_us,T_MAC_s,TFLOP_s,check");
    int failed = 0;
    std::vector<Row> rows;
    for (const Shape &s : o.shapes)
        failed += bench_shape(m, o, s, rows);
    // Per shape and batch: the gate, and the settings against the baseline and against each other.
    if (!rows.empty())
        printf("# format K N batch: the baseline (and the fastest single tile) | the gate (pure FP16 multiply of "
               "either tile; one of them has to exceed %.2f T MAC/s) | decode and multiply against the baseline, and "
               "what dqg-plan.h modelled | the multiply dispatches of the slab mode alone | the fastest setting\n",
               kill_gate);
    // Index 0: the 32x16 tile, 1: the 32x32 tile.
    const char *const gate_method[] = {"f16 gemm 32x16", "f16 gemm 32x32"};
    const char *const fused_method[] = {"dqg=all,tile=32x16", "dqg=all,tile=32x32"};
    unsigned gates = 0, passed = 0, timed[2] = {0, 0}, products[2] = {0, 0}, faster[2] = {0, 0};
    double best_gate[2] = {0, 0}, worst_gate[2] = {0, 0}, log_gain[2] = {0, 0};
    // The shape gate of GGML_AGX_DEQUANT_GEMM=1 against these timings. Index 0: the products it leaves
    // to GGML_AGX_FAST_PREFILL, 1: those it takes (with the plan of fused_method[1]).
    unsigned shaped[2] = {0, 0}, shaped_faster[2] = {0, 0};
    double shaped_log[2] = {0, 0};
    for (size_t i = 0; i < rows.size();) {
        size_t end = i;
        const Shape &cell = rows[i].shape;
        const Row *base = nullptr, *tile = nullptr, *slab = nullptr, *best = nullptr, *multiply = nullptr;
        const Row *gate[2] = {nullptr, nullptr}, *fused[2] = {nullptr, nullptr};
        for (; end < rows.size() && rows[end].batch == rows[i].batch && rows[end].shape.k == cell.k &&
               rows[end].shape.n == cell.n && rows[end].shape.fmt == cell.fmt;
             ++end) {
            const Row &r = rows[end];
            if (r.method == "prefill=1")
                base = &r;
            else if (r.method == "dqg=all,slab,tile=32x16")
                slab = &r;
            else if (r.method == "slab multiply only")
                multiply = &r;
            for (int t = 0; t < 2; ++t) {
                if (r.method == gate_method[t])
                    gate[t] = &r;
                if (r.method == fused_method[t])
                    fused[t] = &r;
            }
            if (!r.method.compare(0, 4, "mmr_") && (!tile || r.seconds < tile->seconds))
                tile = &r;
            if (!r.method.compare(0, 4, "dqg=") && (!best || r.seconds < best->seconds))
                best = &r;
        }
        const auto rate = [](const Row *r) { return r->macs / r->seconds / 1e12; };
        printf("# %s %u %u %u:", cell.name(), cell.k, cell.n, rows[i].batch);
        if (base)
            printf(" prefill=1 %.0f us, %.3f T MAC/s", base->seconds * 1e6, rate(base));
        if (tile)
            printf(" (%s %.0f us)", tile->method.c_str(), tile->seconds * 1e6);
        if (gate[0] || gate[1]) {
            double top = 0;
            printf(" | gate");
            for (int t = 0; t < 2; ++t)
                if (gate[t]) {
                    const double rate_t = rate(gate[t]);
                    printf(" %s %.3f", t ? "32x32" : "32x16", rate_t);
                    top = std::max(top, rate_t);
                    best_gate[t] = std::max(best_gate[t], rate_t);
                    worst_gate[t] = timed[t]++ ? std::min(worst_gate[t], rate_t) : rate_t;
                }
            printf(" T MAC/s: %s", top > kill_gate ? "PASS" : "FAIL");
            ++gates;
            passed += top > kill_gate;
        }
        for (const Row *r : {fused[0], fused[1], slab})
            if (r) {
                printf(" | %s %.0f us, %.3f T MAC/s", r->method.c_str(), r->seconds * 1e6, rate(r));
                if (base)
                    printf(", %.2fx", base->seconds / r->seconds);
                if (r->model_us > 0)
                    printf(" (model %.0f us)", r->model_us);
            }
        if (multiply)
            printf(" | slab multiply alone %.3f T MAC/s", rate(multiply));
        if (best && best != fused[0] && best != fused[1] && best != slab)
            printf(" | fastest: %s %.0f us%s", best->method.c_str(), best->seconds * 1e6,
                   base ? (", " + std::to_string(base->seconds / best->seconds).substr(0, 4) + "x").c_str() : "");
        const bool takes = gate_takes(cell, rows[i].batch);
        printf(" | GGML_AGX_DEQUANT_GEMM=1 %s", takes ? "takes it" : "leaves it");
        if (base && fused[1]) {
            ++shaped[takes];
            shaped_faster[takes] += fused[1]->seconds < base->seconds;
            shaped_log[takes] += std::log(base->seconds / fused[1]->seconds);
        }
        puts("");
        for (int t = 0; t < 2; ++t)
            if (base && fused[t]) {
                ++products[t];
                faster[t] += fused[t]->seconds < base->seconds;
                log_gain[t] += std::log(base->seconds / fused[t]->seconds);
            }
        i = end;
    }
    if (gates) {
        printf("# kill gate: the pure FP16 multiply exceeds %.2f T MAC/s on %u of %u products (", kill_gate, passed,
               gates);
        for (int t = 0; t < 2; ++t)
            if (timed[t])
                printf("%s%s %.3f to %.3f", t && timed[0] ? "; " : "", t ? "32x32" : "32x16", worst_gate[t], best_gate[t]);
        puts(")");
    }
    for (int t = 0; t < 2; ++t)
        if (products[t])
            printf("# end to end: GGML_AGX_DEQUANT_GEMM=%s is faster than GGML_AGX_FAST_PREFILL=1 on %u of %u products "
                   "(geometric mean %.2fx)\n", fused_method[t] + 4, faster[t], products[t],
                   std::exp(log_gain[t] / products[t]));
    // The shape gate: what GGML_AGX_DEQUANT_GEMM=1 takes of these products, and (where they were timed)
    // whether that was right. A verdict on the gate, not on this run: it does not change the result.
    for (const Shape &s : o.shapes) {
        std::string widths;
        for (u32 batch : o.batches)
            if (gate_takes(s, batch))
                widths += (widths.empty() ? "" : ", ") + std::to_string(batch);
        if (widths.empty())
            printf("# shape gate: GGML_AGX_DEQUANT_GEMM=1 leaves %s %u %u to GGML_AGX_FAST_PREFILL at every width here\n",
                   s.name(), s.k, s.n);
        else
            printf("# shape gate: GGML_AGX_DEQUANT_GEMM=1 takes %s %u %u at %s columns\n", s.name(), s.k, s.n,
                   widths.c_str());
    }
    if (shaped[0] + shaped[1]) {
        const unsigned all = shaped[0] + shaped[1];
        printf("# shape gate: GGML_AGX_DEQUANT_GEMM=1 takes %u of %u timed products", shaped[1], all);
        if (shaped[1])
            printf(" and is faster than GGML_AGX_FAST_PREFILL=1 on %u of them (geometric mean %.2fx; %.2fx over all "
                   "%u, with those it leaves at 1.00x)",
                   shaped_faster[1], std::exp(shaped_log[1] / shaped[1]), std::exp(shaped_log[1] / all), all);
        if (shaped[0])
            printf("; of the %u it leaves, %s would have been faster on %u (geometric mean of the %u: %.2fx)", shaped[0],
                   fused_method[1], shaped_faster[0], shaped[0], std::exp(shaped_log[0] / shaped[0]));
        printf(": %s\n", shaped_faster[1] == shaped[1] ? "nothing taken was slower" : "SOMETHING TAKEN WAS SLOWER");
    }
    if (m.dev)
        ba_close(m.dev);
    printf("# %s\n", failed ? "FAILED" : o.dry ? "dry run: plans and data only" : "ALL PASS");
    return failed != 0;
}
