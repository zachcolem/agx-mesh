// SPDX-License-Identifier: MIT
// Benchmark and on-device check of the register-fed matmul kernels (mmr.comp) on an M1-family GPU
// (g13s), next to the kernels they replace. Trusted G13S packs only; nothing else may use the GPU.
//
//   bench_mmr PACK [--dry-run | --emulate] [--shapes q4k:K:N[:gu],q8:K:N,q40:K:N[:gu],...]
//             [--batches 2,4,...] [--only TEXT] [--trials ODD] [--threads N] [--plans]
//
// A shape is a weight format (Q4_K, Q8_0, Q4_0), the row length K and the rows N. ":gu" makes it the
// gate and up matrices of an FFN: a second matrix of the shape, and the fused kernels. For every
// shape and batch size the benchmark runs these plans, each with the dispatches the backend would
// send:
//   today          without GGML_AGX_FAST_PREFILL, at the production settings: mm_*, tile_*, mv_*
//   prefill=1      with GGML_AGX_FAST_PREFILL=1: the plan mmr-plan.h models fastest
//   prefill=mm     with =mm, where that is another plan: whole tiles of 32 columns stay with mm_*
//   prefill=fixed  with =fixed, where that is another plan: 16-column tiles with an 8-column one for
//                  the rest, row tiles along X, whatever the model says
//   prefill=1,gu   a ":gu" shape with =1,gu: both products and SwiGLU in the fused kernels
//   mmr_*          one tile kernel of the pack for all columns; "/swap" is the other grid order
// and prints one CSV line per plan: the median time of one execution, the time mmr-plan.h models for
// it (model_us: the number the plan of prefill=1 is chosen by), multiply-adds per second (T_MAC_s;
// TFLOP_s is twice that) and the rate at which the weights were read (weight_GB_s). The lines at
// the end compare the plans of each product: where prefill=1 is not the fastest, mmr-plan.h has a
// number to correct.
//
// Checks, on every run:
//   integer data  Block scales are powers of two, FP16 subnormals among them, and activations are
//                 -1, 0 or 1 times a power of two, so every product and every partial sum is exact
//                 in FP32 whatever the order of addition. Each mmr result must equal the reference
//                 bit for bit; a kernel that reads an FP32 matrix operand as FP16, flushes a
//                 subnormal or loses a load fails here. The kernels of `today` round to FP16 on the
//                 way and are held to a relative error instead.
//                 A fused kernel stores its gate products and then its up products (the glu word
//                 of its push block), each bit for bit, and then SwiGLU of the two, which must be
//                 within 1e-5 of SwiGLU of the exact products in every column. That last check is
//                 the only one that depends on the GPU's exp.
//   real data     Random block scales and real-valued activations, 16 columns, each mmr kernel once:
//                 the relative L2 error on sampled rows must stay within the kernel's class (1e-5,
//                 or 2e-3 for the half kernels). A split kernel whose low halves were lost fails here.
//                 A fused kernel: both products against double precision, and its SwiGLU against
//                 that of its own products.
//   guards        Nothing may be stored outside the columns of the plan.
//
// --dry-run needs no GPU: it builds the data and the references, checks their exactness bounds and
// prints the plans. --emulate also runs the mmr kernels in the CPU lane emulator (small shapes by
// default), which checks this harness. --plans prints every dispatch.
// Build with -ffp-contract=off (the emulator), as the Makefile does.
#include "mmr-plan.h"
#include "mmr_check.h"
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
constexpr u32 bases = 16;         // activation patterns of the integer data
constexpr u32 accuracy_cols = 16; // columns of the real data
constexpr unsigned capacity = 1024; // dispatch slots
constexpr double today_limit = 5e-3;
constexpr double glu_limit = 1e-5; // SwiGLU of a fused kernel against SwiGLU of the exact products

[[noreturn]] void die(const char *format, ...)
{
    va_list args;
    va_start(args, format);
    fputs("bench_mmr: ", stderr);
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
    int fmt; // 4 Q4_K, 8 Q8_0, 40 Q4_0: mmr.comp's FMT
    bool gu; // gate and up of an FFN: two matrices of this shape
    u32 k, n;
    const char *name() const { return mmr_check::format_name(fmt); }
    size_t block_bytes() const { return fmt == 4 ? 144 : (fmt == 40 ? 18 : 34); }
    u32 block_weights() const { return fmt == 4 ? 256 : 32; }
    size_t row_bytes() const { return size_t(k / block_weights()) * block_bytes(); }
    size_t weight_bytes() const { return row_bytes() * n; }
    int matrices() const { return gu ? 2 : 1; }
};

// One allocation: the weights (of a ":gu" shape the gate matrix, then the up matrix), then the
// activations and the results, with guard bytes around each.
struct Arena {
    uint8_t *base = nullptr;
    size_t up_at = 0, x_at = 0, y_at = 0, total = 0;
    u32 cols = 0; // columns the activations and the results have room for
    Shape shape{};
    u64 va(size_t at) const { return BA_BUFFERS_VA + at; }
    uint8_t *matrix(int m) const { return base + (m ? up_at : 0); }
    float *x() const { return reinterpret_cast<float *>(base + x_at); }
    float *y() const { return reinterpret_cast<float *>(base + y_at); }
    size_t weights_end() const { return up_at + shape.weight_bytes(); }
    size_t x_end() const { return x_at + size_t(cols) * shape.k * 4; }
    size_t y_end() const { return y_at + size_t(cols) * shape.n * 4; }
    Arena(const Shape &s, u32 columns) : cols(columns), shape(s)
    {
        const auto page = [](size_t v) { return (v + 16383) & ~size_t(16383); };
        if (s.gu)
            up_at = page(s.weight_bytes() + guard);
        x_at = page(weights_end() + guard);
        y_at = page(x_end() + guard);
        total = page(y_end() + guard);
    }
};

// ---- data --------------------------------------------------------------------------------------

// Random scales, mins, nibbles and int8 everywhere; set_scales then writes d (and dmin). The second
// matrix of a ":gu" shape has data of its own.
void fill_weights(const Arena &a, unsigned threads)
{
    const size_t row = a.shape.row_bytes();
    for (int m = 0; m < a.shape.matrices(); ++m)
        parallel(a.shape.n, threads, [&](unsigned, u32 first, u32 last) {
            for (u32 r = first; r < last; ++r) {
                u32 state = mix(r + 1 + u32(m) * 0x632be5abu) | 1;
                uint8_t *p = a.matrix(m) + r * row;
                for (size_t i = 0; i < row; i += 4) {
                    state ^= state << 13;
                    state ^= state >> 17;
                    state ^= state << 5;
                    memcpy(p + i, &state, std::min<size_t>(4, row - i));
                }
            }
        });
}
// Integer data: d is 2^-16 or 2^-15 (Q4_K, with dmin 2^-16 to 2^-14) or 2^-16 to 2^-13 (Q8_0 and
// Q4_0), a quarter of them negative. The two smallest are FP16 subnormals. Real data: any finite
// half, with zeros, the smallest subnormal and the largest value among them.
void set_scales(const Arena &a, bool real)
{
    static const uint16_t edge[] = {0x0000, 0x8000, 0x0001, 0x7bff, 0xfbff, 0x03ff, 0x0400};
    const Shape &s = a.shape;
    const size_t blocks = s.weight_bytes() / s.block_bytes();
    for (int m = 0; m < s.matrices(); ++m)
        for (size_t i = 0; i < blocks; ++i) {
            const u32 h = mix(u32(i) * 2 + 1 + u32(m) * 0x7f4a7c15u);
            uint16_t field[2];
            for (u32 f = 0; f < 2; ++f) {
                const u32 g = mix(h + f * 0x9e3779b9u);
                if (real)
                    field[f] = g % 16 == 0 ? edge[(g >> 4) % 7]
                                           : uint16_t(((g >> 4 & 1) << 15) | ((5 + (g >> 5) % 12) << 10) |
                                                      (g >> 9 & 1023));
                else {
                    const u32 shift = s.fmt == 4 ? (f ? (g >> 3) % 3 : g >> 3 & 1) : g >> 3 & 3;
                    field[f] = uint16_t((0x0100u << shift) | ((g & 6) == 6 ? 0x8000u : 0));
                }
            }
            memcpy(a.matrix(m) + i * s.block_bytes(), field, s.fmt == 4 ? 4 : 2);
        }
}
// One row as real numbers, and the size of what each weight is made of (for the exactness bound).
void decode(const Shape &s, const uint8_t *p, double *w, double *size)
{
    if (s.fmt == 40) {
        // Byte l of a block holds weight l in its low nibble and weight 16 + l in its high one.
        for (u32 b = 0; b < s.k / 32; ++b, p += 18) {
            const double d = mmr_check::half_at(p);
            for (u32 i = 0; i < 32; ++i) {
                w[b * 32 + i] = d * ((i < 16 ? p[2 + i] & 0xf : p[2 + i - 16] >> 4) - 8);
                size[b * 32 + i] = std::fabs(w[b * 32 + i]);
            }
        }
        return;
    }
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
// Real activations: roughly normal, with outliers, zeros and columns of other magnitudes.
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

// The integer data's results of matrix m for the 16 patterns, exact, with the proof that they are.
std::vector<float> integer_reference(const Arena &a, int m, unsigned threads, double &bound)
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
            decode(s, a.matrix(m) + r * s.row_bytes(), w.data(), size.data());
            for (u32 b = 0; b < bases; ++b) {
                const int8_t *xb = &x[size_t(b) * s.k];
                double sum = 0, bound = 0;
                for (u32 i = 0; i < s.k; ++i) {
                    sum += w[i] * xb[i];
                    bound += size[i] * (xb[i] ? 1 : 0);
                }
                ref[size_t(b) * s.n + r] = float(sum);
                worst[t] = std::max(worst[t], bound);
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

// ---- plans -------------------------------------------------------------------------------------

struct Step {
    std::string kernel;
    ba_args args;
    size_t work;   // weight bytes the backend counts against the budget of a submission
    double passes; // times the step reads a whole matrix
    u32 cols;
    bool swap;     // an mmr step with its column groups along X
};
struct Plan {
    std::string method, note;
    std::vector<Step> steps;
    bool mmr_only = true;
    bool fused = false;  // fused kernels: two matrices, SwiGLU of the two products
    double model_us = 0; // what mmr-plan.h models for it; 0 where it has no number
    std::string text() const
    {
        std::string out;
        for (const Step &st : steps)
            out += (out.empty() ? "" : "+") + st.kernel + (st.swap ? "/swap" : "") + "[" + std::to_string(st.cols) + "]";
        return out.empty() ? note : out;
    }
    double passes() const
    {
        double sum = 0;
        for (const Step &st : steps)
            sum += st.passes;
        return sum;
    }
};
using Pack = std::map<std::string, ba_kernel>;

const Kernel *tile_kernel(const Pack &pack, const Shape &s, const std::string &name)
{
    const Kernel *kn = mmr_check::find_kernel(name);
    return kn && kn->fmt == s.fmt && pack.count(name) && s.n % kn->rows == 0 ? kn : nullptr;
}
// What the flag needs of a product (backend.cpp).
bool mmr_takes(const Shape &s, u32 tokens)
{
    return tokens >= 2 && s.k % mmr_plan::k_multiple(s.fmt) == 0 && s.weight_bytes() >= (1u << 20) &&
           s.weight_bytes() <= UINT32_MAX && u64(s.n) * tokens <= UINT32_MAX;
}
// Columns first .. first + count with one tile kernel, split to the submission budget
// (Plan::mmr_emit). A fused kernel reads the gate matrix at binding 0 and the up matrix at 3.
void mmr_run(Plan &plan, const Arena &a, const Kernel &kn, u32 &first, u32 count, bool swap)
{
    const Shape &s = a.shape;
    const size_t pass = s.weight_bytes() * (kn.gu ? 2 : 1); // what one column group reads
    const u32 step = kn.cols * u32(std::min(std::max(size_t(1), command_budget / pass), size_t(1) << 16));
    for (const u32 end = first + count; first < end;) {
        const u32 batch = std::min(step, end - first), groups = ceildiv(batch, kn.cols), tiles = s.n / kn.rows;
        ba_args args = {{a.va(0), a.va(a.x_at) + u64(first) * s.k * 4, a.va(a.y_at) + u64(first) * s.n * 4,
                         kn.gu ? a.va(a.up_at) : 0},
                        {s.k, s.n, batch, s.k / 4, s.n, swap, 0x000f000fu, 0x0f0f0f0fu, 0x30303030u, 0x4b800000u,
                         0x4b800000u, 0x3a000000u, 0, 0x35000000u, 0, 0x00f000f0u, 0xf000f000u, 0x49800000u,
                         0x000003f0u, 0x37000000u},
                        {swap ? groups : tiles, swap ? tiles : groups, 1},
                        0};
        plan.steps.push_back({kn.name, args, size_t(groups) * pass, double(groups) * (kn.gu ? 2 : 1), batch, swap});
        first += batch;
    }
}
// What the backend asks of mmr-plan.h for a product under the plain setting (Plan::mmr_request);
// fmt stays 0 where the pack has no kernel for it.
mmr_plan::Request request(const Pack &pack, const Shape &s, bool fused)
{
    mmr_plan::Request r;
    r.available = mmr_plan::available(0, [&](const std::string &name) { return pack.count(name) != 0; });
    bool any = false;
    for (u32 i = 0; i < mmr_plan::tile_count; ++i)
        any = any || (mmr_plan::tiles[i].fmt == s.fmt && mmr_plan::tiles[i].gu == fused && (r.available >> i & 1));
    if (!any || s.k % mmr_plan::k_multiple(s.fmt) || (fused && !s.gu))
        return r;
    r.fmt = s.fmt;
    r.k = s.k;
    r.n = s.n;
    r.gu = fused;
    return r;
}
// The steps of a plan of mmr-plan.h.
void mmr_steps(Plan &plan, const Arena &a, const mmr_plan::Choice &choice, u32 &first)
{
    for (const mmr_plan::Part &part : choice.parts) {
        const Kernel *kn = mmr_check::find_kernel(mmr_plan::name(*part.tile));
        if (!kn)
            die("mmr-plan.h has a tile that mmr_check.h has no kernel for: %s", mmr_plan::name(*part.tile).c_str());
        mmr_run(plan, a, *kn, first, part.cols, part.swap);
    }
    plan.model_us += choice.us;
}
// Two to four Q8_0 columns of these widths have kernels of their own; the backend prefers them
// with or without the flag, except that mv_q8_0_tile4_4 gives way to a tile modelled a quarter
// faster. Only the Muse attn_output shapes are modelled here.
bool dedicated(const Shape &s, u32 tokens)
{
    return s.fmt == 8 && tokens >= 2 && tokens <= 4 && s.n % 2 == 0 &&
           (s.k == 256 || s.k == 512 || s.k == 2048 || s.k == 4096 || s.k == 8192);
}
// The backend's plan at the production settings (GGML_AGX_MM_TILE gives Q8_0 the 64-column kqw
// tile): without the flag, and with GGML_AGX_FAST_PREFILL=1, =mm and =fixed.
enum Mode { TODAY, ONE, MM, FIXED, MODES };
Plan backend_plan(const Pack &pack, const Arena &a, u32 tokens, int mode)
{
    static const char *const method[] = {"today", "prefill=1", "prefill=mm", "prefill=fixed"};
    const Shape &s = a.shape;
    Plan plan;
    plan.method = method[mode];
    const std::string fmt = s.name();
    const size_t per_token = s.weight_bytes();
    u32 first = 0;
    const auto generic = [&](const std::string &kernel, u32 gx, u32 gy, size_t work, double passes, u32 cols) {
        plan.steps.push_back({kernel,
                              {{a.va(0), a.va(a.x_at) + u64(first) * s.k * 4, a.va(a.y_at) + u64(first) * s.n * 4,
                                a.va(a.x_at), a.va(a.x_at)},
                               {s.k, s.k, s.k, s.n, 0, s.k, s.n, 0, 0, 1, 1, 1, 1},
                               {gx, gy, 1},
                               0},
                              work, passes, cols, false});
        plan.mmr_only = false;
        first += cols;
    };
    const auto tiled = [&](const std::string &kernel, u32 cols, u32 bn) {
        plan.steps.push_back({kernel,
                              {{a.va(0), a.va(a.x_at) + u64(first) * s.k * 4, a.va(a.y_at) + u64(first) * s.n * 4},
                               {s.n, cols, s.k, s.k, s.k, s.n, s.k * s.n, s.k * cols, s.n * cols, 0, 1, s.k, 1, 1, 1,
                                1, cols},
                               {s.n / 64, cols / bn, 1},
                               0},
                              size_t(cols / 32) * per_token, double(cols / bn), cols, false});
        plan.mmr_only = false;
        first += cols;
    };
    mmr_plan::Request r = mode != TODAY && mmr_takes(s, tokens) ? request(pack, s, false) : mmr_plan::Request();
    r.fixed = mode == FIXED;
    if (r.fixed)
        r.order = 0;
    if (dedicated(s, tokens)) {
        if ((s.k != 2048 && s.k != 4096) || s.n <= 6144 || s.n % 4) {
            plan.note = "a dedicated kernel this benchmark does not model";
            return plan;
        }
        if (tokens != 4) {
            generic("mv_q8_0_c" + std::to_string(tokens), s.n / 2, 1, per_token, 1, tokens);
            return plan;
        }
        r.cols = 4;
        const mmr_plan::Choice tile = r.fmt && !r.fixed ? mmr_plan::choose(r) : mmr_plan::Choice();
        if (!tile.parts.empty() && tile.us <= mmr_plan::unmeasured_margin * mmr_plan::tile4_us(s.k, s.n))
            mmr_steps(plan, a, tile, first);
        else {
            generic("mv_q8_0_tile4_4", s.n / 4, 1, per_token, 1, 4);
            plan.model_us = mmr_plan::tile4_us(s.k, s.n);
        }
        return plan;
    }
    // The plan for `cols` columns where the backend prefers it to the kernels it would replace:
    // tile_ and mv_, and for tiles of 32 columns what `blocks` says (Plan::node's mmr_for).
    const auto mmr_for = [&](u32 cols, int blocks) {
        mmr_plan::Choice choice;
        if (!r.fmt || cols < 2)
            return choice;
        r.cols = cols;
        choice = mmr_plan::choose(r);
        if (!choice.parts.empty() && !r.fixed &&
            choice.us > (choice.measured ? 1.0 : mmr_plan::unmeasured_margin) *
                            mmr_plan::stock_us(s.fmt, s.k, s.n, cols, blocks))
            choice.parts.clear();
        return choice;
    };
    // What takes tiles of 32 columns without the flag: 2 dense_* (Q8_0 rows that mm_* cannot tile),
    // 1 mm_*, 0 nothing (Q4_0 has neither).
    const int blocks32 = tokens < 32 || s.fmt == 40 ? 0
                         : (s.fmt == 8 && s.n % 64 && s.n >= 32 ? 2 : (!(s.n % 64) && !(s.k % 256) ? 1 : 0));
    if (mode != TODAY && !(mode == MM && blocks32)) {
        const mmr_plan::Choice choice = mmr_for(tokens, blocks32);
        if (!choice.parts.empty()) {
            mmr_steps(plan, a, choice, first);
            return plan;
        }
    }
    if (blocks32 == 2) {
        plan.note = "a dense_* kernel this benchmark does not model";
        return plan;
    }
    if (blocks32 == 1) {
        const bool alt = s.fmt == 8 && pack.count("mm_" + fmt + "_kqw") && tokens >= 64;
        tiled("mm_" + fmt + (alt ? "_kqw" : ""), tokens - tokens % (alt ? 64 : 32), alt ? 64 : 32);
        if (alt && tokens - first >= 32)
            tiled("mm_" + fmt, (tokens - first) - (tokens - first) % 32, 32);
        plan.model_us += mmr_plan::stock_us(s.fmt, s.k, s.n, first, 1);
    }
    if (mode != TODAY) {
        const mmr_plan::Choice choice = mmr_for(tokens - first, 0);
        if (!choice.parts.empty()) {
            mmr_steps(plan, a, choice, first);
            return plan;
        }
    }
    plan.model_us += mmr_plan::stock_us(s.fmt, s.k, s.n, tokens - first, 0);
    const size_t limit = std::max(size_t(1), command_budget / per_token);
    while (first < tokens) {
        u32 batch = u32(std::min(limit, size_t(tokens - first)));
        if (batch < tokens - first && batch % 4)
            batch -= batch % 4;
        if (!batch) {
            plan.steps.clear();
            plan.note = "the backend refuses this product";
            return plan;
        }
        if (batch >= 4 && s.fmt != 40) {
            batch -= batch % 4;
            generic("tile_" + fmt, s.n, batch / 4, size_t(batch) * per_token, batch / 4, batch);
        } else
            generic("mv_" + fmt, ceildiv(s.n, s.fmt == 4 ? 2 : 1), batch, size_t(batch) * per_token, batch, batch);
    }
    return plan;
}
// Gate, up and SwiGLU of an FFN in the fused kernels, as GGML_AGX_FAST_PREFILL=1,gu plans them
// (mmr_gate_up_glu in backend.cpp).
Plan fused_plan(const Pack &pack, const Arena &a, u32 tokens)
{
    Plan plan;
    plan.method = "prefill=1,gu";
    plan.fused = true;
    mmr_plan::Request r = mmr_takes(a.shape, tokens) ? request(pack, a.shape, true) : mmr_plan::Request();
    r.cols = tokens;
    const mmr_plan::Choice choice = r.fmt ? mmr_plan::choose(r) : mmr_plan::Choice();
    if (choice.parts.empty()) {
        plan.note = "no fused kernel for this product";
        return plan;
    }
    u32 first = 0;
    mmr_steps(plan, a, choice, first);
    return plan;
}
// One tile kernel for all columns, as GGML_AGX_FAST_PREFILL=q4k=RxC (q8=, q40=, gu=) plans it with
// noswap or swap.
Plan kernel_plan(const Pack &pack, const Arena &a, const Kernel &kn, u32 tokens, bool swap)
{
    const Shape &s = a.shape;
    Plan plan;
    plan.method = std::string(kn.name) + (swap ? "/swap" : "");
    plan.fused = kn.gu;
    if (!tile_kernel(pack, s, kn.name) || !mmr_takes(s, tokens) || (kn.gu && !s.gu)) {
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

// ---- running -----------------------------------------------------------------------------------

struct Machine {
    ba_device *dev = nullptr;
    bool emulate = false;
    Pack pack;
};
const char *const baseline[] = {"mm_q4_k", "mm_q8_0", "mm_q8_0_kqw", "tile_q4_k",  "tile_q8_0",      "mv_q4_k",
                                "mv_q8_0", "mv_q4_0", "mv_q8_0_c2",  "mv_q8_0_c3", "mv_q8_0_tile4_4"};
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
        bool wanted = !strncmp(name, "mmr_", 4);
        for (const char *b : baseline)
            wanted = wanted || !strcmp(name, b);
        if (!wanted)
            continue;
        if (m.dev && ba_upload(m.dev, &k, code.data()))
            die("cannot upload %s", name);
        m.pack[name] = k;
    }
    fclose(f);
    unsigned tiles = 0;
    for (const Kernel &kn : mmr_check::kernels)
        tiles += m.pack.count(kn.name);
    if (!tiles)
        die("%s has no mmr_* kernels: build the pack with GGML_AGX_FAST_PREFILL=1", path);
}
// Every bound buffer inside the allocation and aligned; the kernel in the pack.
void validate(const Machine &m, const Arena &a, const Plan &plan)
{
    for (const Step &st : plan.steps) {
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
void emulate(const Arena &a, const Plan &plan)
{
    for (const Step &st : plan.steps) {
        const Kernel *kn = mmr_check::find_kernel(st.kernel);
        MMR_CHECK(kn);
        memcpy(&mmr_emu::p, st.args.push, sizeof mmr_emu::p);
        mmr_emu::ctx = mmr_emu::Context();
        mmr_emu::ctx.weights = a.base + (st.args.buffers[0] - a.va(0));
        mmr_emu::ctx.weight_bytes = a.shape.weight_bytes();
        if (kn->gu) {
            mmr_emu::ctx.weights_up = a.base + (st.args.buffers[3] - a.va(0));
            mmr_emu::ctx.weight_up_bytes = a.shape.weight_bytes();
        }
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
struct Timing {
    double median = 0, min = 0;
    unsigned reps = 1;
};
// Time one execution of the plan on the GPU. A plan within the budget is one submission, repeated
// in the stream until a submission takes about 20 ms; a larger one is split as the backend does.
Timing run(Machine &m, const Plan &plan, int trials)
{
    using Clock = std::chrono::steady_clock;
    std::vector<std::vector<const Step *>> parts(1);
    size_t work = 0, total = 0;
    for (const Step &st : plan.steps) {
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
                    die("%s: cannot record %s", plan.method.c_str(), st->kernel.c_str());
    };
    const auto submit = [&] {
        const auto start = Clock::now();
        if (ba_run(m.dev))
            die("%s (%s): the GPU rejected or failed the submission", plan.method.c_str(), plan.text().c_str());
        return std::chrono::duration<double>(Clock::now() - start).count();
    };
    Timing t;
    std::vector<double> seconds;
    if (parts.size() == 1) {
        record(parts[0], 1);
        const double first = submit();
        if (first < 0.02) {
            const double want = std::ceil(0.02 / std::max(first, 1e-6));
            t.reps = unsigned(std::min({want, double(capacity / plan.steps.size()),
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
// Nothing stored outside the first `cols` result columns.
std::string guards(const Arena &a, u32 cols)
{
    const size_t used = a.y_at + size_t(cols) * a.shape.n * 4;
    if (!all_bytes(a.base + used, a.y_end() - used, 0xff))
        return "FAIL: stored past the last column";
    const size_t matrix = a.shape.weight_bytes();
    if (!all_bytes(a.base + a.x_end(), a.y_at - a.x_end(), 0xa5) ||
        !all_bytes(a.base + a.y_end(), a.total - a.y_end(), 0xa5) ||
        !all_bytes(a.base + a.weights_end(), a.x_at - a.weights_end(), 0xa5) ||
        (a.up_at && !all_bytes(a.base + matrix, a.up_at - matrix, 0xa5)))
        return "FAIL: stored outside the results";
    return "";
}
// The integer data: bit-exact, or for the kernels of today within today_limit.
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
                fprintf(stderr, "bench_mmr: %s %s k=%u n=%u: column %u row %u is %a, expected %a\n", what, s.name(),
                        s.k, s.n, c, r, got[r], expected);
        }
    }
    char text[96];
    if (exact) {
        if (!wrong)
            return "exact";
        snprintf(text, sizeof text, "FAIL: %zu of %zu results differ (rel L2 %.2e)", wrong, error.outputs, error.rel());
        return text;
    }
    snprintf(text, sizeof text, "%srel L2 %.1e", error.bad || !(error.rel() <= today_limit) ? "FAIL: " : "",
             error.rel());
    return text;
}

// SwiGLU of a fused kernel on the integer data, against SwiGLU of the exact products: the worst
// column counts, so that the columns of every magnitude are held to the limit.
std::string check_swiglu(const Arena &a, const std::vector<float> &gate, const std::vector<float> &up, u32 cols)
{
    const Shape &s = a.shape;
    std::string bad = guards(a, cols);
    if (!bad.empty())
        return bad;
    double worst = 0;
    size_t nonfinite = 0;
    for (u32 c = 0; c < cols; ++c) {
        mmr_check::Error error;
        const double scale = column_scale(c);
        const float *g = &gate[size_t(c % bases) * s.n], *u = &up[size_t(c % bases) * s.n];
        const float *got = a.y() + size_t(c) * s.n;
        for (u32 r = 0; r < s.n; ++r)
            error.add(got[r], mmr_check::swiglu(g[r] * scale, u[r] * scale));
        nonfinite += error.bad;
        worst = std::max(worst, error.rel());
    }
    char text[96];
    snprintf(text, sizeof text, "%sswiglu rel L2 %.1e", nonfinite || !(worst <= glu_limit) ? "FAIL: " : "", worst);
    return text;
}
// The word of a fused kernel's push block that says what it stores (mmr_push.glsl).
constexpr u32 glu_word = 14;

struct Options {
    bool dry = false, emulate = false, plans = false;
    int trials = 5;
    unsigned threads = 4;
    std::string only;
    std::vector<Shape> shapes;
    std::vector<u32> batches;
};
struct Row {
    Shape shape;
    u32 batch;
    std::string method;
    double seconds, model_us;
};

void print_plan(const Arena &a, u32 batch, const Plan &plan)
{
    printf("plan %s %u %u %u %s\n", a.shape.name(), a.shape.k, a.shape.n, batch, plan.method.c_str());
    for (const Step &st : plan.steps) {
        printf("  %s", st.kernel.c_str());
        for (int b = 0; b < 5; ++b) {
            const u64 at = st.args.buffers[b] - a.va(0);
            const size_t start = at >= a.y_at ? a.y_at : (at >= a.x_at ? a.x_at : (a.up_at && at >= a.up_at ? a.up_at : 0));
            if (!st.args.buffers[b])
                printf(" -");
            else
                printf(" %c+%zu", at >= a.y_at ? 'y' : (at >= a.x_at ? 'x' : (start ? 'u' : 'w')), size_t(at - start));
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
    // The exact results: of the gate matrix (the only one of a plain shape) and of the up matrix.
    std::vector<float> ref[2];
    for (int mat = 0; mat < s.matrices(); ++mat) {
        double bound = 0;
        ref[mat] = integer_reference(a, mat, o.threads, bound);
        printf("# %s %u %u%s: integer data exact in FP32 (largest sum of term sizes %.1f, limit 256)\n", s.name(), s.k,
               s.n, mat ? " up" : "", bound);
    }
    int failed = 0;
    const double weights_gb = s.weight_bytes() / 1e9;
    const auto line = [&](u32 batch, const Plan &plan, const char *data, const Timing *t, const std::string &check) {
        printf("%s,%u,%u,%u,%s,%s,%s,%zu,", s.name(), s.k, s.n, batch, plan.method.c_str(), plan.text().c_str(), data,
               plan.steps.size());
        char model[32] = "";
        if (plan.model_us > 0 && !strcmp(data, "integer"))
            snprintf(model, sizeof model, "%.1f", plan.model_us);
        if (t) {
            const double mac = double(s.k) * s.n * batch * (plan.fused ? 2 : 1) / t->median;
            printf("%u,%.0f,%.1f,%.1f,%s,%.3f,%.3f,%.1f,", t->reps, plan.passes(), t->median * 1e6, t->min * 1e6, model,
                   mac / 1e12, 2 * mac / 1e12, weights_gb * plan.passes() / t->median);
        } else
            printf(",%.0f,,,%s,,,,", plan.passes(), model);
        printf("%s\n", check.c_str());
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
        if (m.dev || (m.emulate && plan.mmr_only))
            return true;
        line(batch, plan, data, nullptr, o.dry ? "dry" : "not emulated");
        return false;
    };
    // One execution with the results armed: timed on the GPU, emulated without one.
    const auto run_plan = [&](const Plan &plan, bool timed) {
        Timing t;
        arm(a);
        if (m.dev)
            t = run(m, plan, timed ? o.trials : 1);
        else
            emulate(a, plan);
        return t;
    };
    // A fused plan that stores the products of one matrix instead of SwiGLU.
    const auto products_of = [](Plan plan, u32 glu) {
        for (Step &st : plan.steps)
            st.args.push[glu_word] = glu;
        return plan;
    };
    for (u32 batch : o.batches) {
        std::vector<Plan> plans;
        for (int mode = 0; mode < MODES; ++mode)
            plans.push_back(backend_plan(m.pack, a, batch, mode));
        if (s.gu)
            plans.push_back(fused_plan(m.pack, a, batch));
        for (const Kernel &kn : mmr_check::kernels)
            if (kn.fmt == s.fmt && (s.gu || !kn.gu))
                for (bool swap : {false, true})
                    plans.push_back(kernel_plan(m.pack, a, kn, batch, swap));
        // Settings that plan the same dispatches share one run.
        struct Done {
            std::string method;
            Timing t;
        };
        std::map<std::string, Done> done;
        for (const Plan &plan : plans) {
            if (!wanted(plan))
                continue;
            const bool setting = plan.method.compare(0, 4, "mmr_") != 0;
            if (plan.steps.empty()) {
                if (setting)
                    line(batch, plan, "integer", nullptr, "skipped");
                continue;
            }
            if (!ready(batch, plan, "integer"))
                continue;
            const auto twin = setting ? done.find(plan.text()) : done.end();
            if (twin != done.end()) {
                line(batch, plan, "integer", m.dev ? &twin->second.t : nullptr, "the plan of " + twin->second.method);
                if (m.dev)
                    rows.push_back({s, batch, plan.method, twin->second.t.median, plan.model_us});
                continue;
            }
            Timing t;
            std::string check;
            if (plan.fused) {
                // The products of each matrix on their own, bit for bit, then SwiGLU of the two.
                bool bad = false;
                for (u32 glu : {u32(mmr_check::GLU_GATE), u32(mmr_check::GLU_UP)}) {
                    run_plan(products_of(plan, glu), false);
                    const std::string part = check_integer(a, ref[glu - 1], batch, true, plan.method.c_str());
                    bad = bad || !part.compare(0, 4, "FAIL");
                    check += std::string(glu == mmr_check::GLU_GATE ? "gate " : ", up ") + part;
                }
                t = run_plan(plan, true);
                const std::string part = check_swiglu(a, ref[0], ref[1], batch);
                bad = bad || !part.compare(0, 4, "FAIL");
                check = (bad ? "FAIL: " : "") + check + ", " + part;
            } else {
                t = run_plan(plan, true);
                check = check_integer(a, ref[0], batch, plan.mmr_only, plan.method.c_str());
            }
            line(batch, plan, "integer", m.dev ? &t : nullptr, check);
            if (setting)
                done[plan.text()] = {plan.method, t};
            if (m.dev)
                rows.push_back({s, batch, plan.method, t.median, plan.model_us});
        }
    }
    // Real data: other block scales, real activations in the first 16 columns, sampled rows.
    set_scales(a, true);
    for (u32 c = 0; c < accuracy_cols; ++c)
        for (u32 i = 0; i < s.k; ++i)
            a.x()[size_t(c) * s.k + i] = real_x(c, i);
    std::vector<u32> sample(std::min(s.n, 384u));
    for (size_t i = 0; i < sample.size(); ++i)
        sample[i] = s.n <= 384 ? u32(i) : mix(u32(i) + 99) % s.n;
    std::vector<double> want[2], w(s.k), size(s.k);
    for (int mat = 0; mat < s.matrices(); ++mat) {
        want[mat].resize(sample.size() * accuracy_cols);
        for (size_t i = 0; i < sample.size(); ++i) {
            decode(s, a.matrix(mat) + sample[i] * s.row_bytes(), w.data(), size.data());
            for (u32 c = 0; c < accuracy_cols; ++c) {
                double sum = 0;
                for (u32 j = 0; j < s.k; ++j)
                    sum += w[j] * a.x()[size_t(c) * s.k + j];
                want[mat][i * accuracy_cols + c] = sum;
            }
        }
    }
    for (const Kernel &kn : mmr_check::kernels) {
        if (kn.fmt != s.fmt || (kn.gu && !s.gu))
            continue;
        const Plan plan = kernel_plan(m.pack, a, kn, accuracy_cols, false);
        if (plan.steps.empty() || !wanted(plan) || !ready(accuracy_cols, plan, "real"))
            continue;
        std::string check;
        bool bad = false;
        // The sampled results of the last run against `reference`, added to the line's verdict.
        const auto judge = [&](const char *label, const std::vector<double> &reference, double limit,
                               std::vector<double> *results) {
            mmr_check::Error error;
            for (size_t i = 0; i < sample.size(); ++i)
                for (u32 c = 0; c < accuracy_cols; ++c) {
                    const float got = a.y()[size_t(c) * s.n + sample[i]];
                    error.add(got, reference[i * accuracy_cols + c]);
                    if (results)
                        (*results)[i * accuracy_cols + c] = got;
                }
            size_t unwritten = 0;
            for (size_t i = 0; i < size_t(accuracy_cols) * s.n; ++i)
                unwritten += !std::isfinite(a.y()[i]);
            const std::string outside = guards(a, accuracy_cols);
            char text[112];
            if (outside.empty())
                snprintf(text, sizeof text, "%srel L2 %.1e (limit %.0e)", label, error.rel(), limit);
            else
                snprintf(text, sizeof text, "%s%s", label, outside.c_str() + 6);
            bad = bad || !outside.empty() || unwritten || error.bad || !(error.rel() <= limit);
            check += (check.empty() ? "" : ", ") + std::string(text);
        };
        if (kn.gu) {
            // Both products against double precision, then SwiGLU against that of these products.
            std::vector<double> own[2], glu(want[0].size());
            for (int mat = 0; mat < 2; ++mat) {
                own[mat].resize(want[mat].size());
                run_plan(products_of(plan, u32(mat) + 1), false);
                judge(mat ? "up " : "gate ", want[mat], kn.limit, &own[mat]);
            }
            for (size_t i = 0; i < glu.size(); ++i)
                glu[i] = mmr_check::swiglu(own[0][i], own[1][i]);
            run_plan(plan, false);
            judge("swiglu of its products ", glu, glu_limit, nullptr);
        } else {
            run_plan(plan, false);
            judge("", want[0], kn.limit, nullptr);
        }
        line(accuracy_cols, plan, "real", nullptr, (bad ? "FAIL: " : "") + check);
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
    // Muse: ffn_gate/ffn_up and ffn_down on one Mac and as halves of a pair (Q4_K), the attention
    // projections whole and halved (Q8_0), and the feed-forward shapes of the Q8_0 model. The DFlash
    // drafter (Q4_0): its FFN, the attention projections, the two convolution projections, fc and the
    // selectors.
    std::string shapes = "q4k:6656:19968:gu,q4k:19968:6656,q4k:6656:9984:gu,q4k:9984:6656,q8:6656:4096,q8:4096:6656,"
                         "q8:6656:256,q8:6656:2048,q8:2048:6656,q8:6656:19968,q8:19968:6656,"
                         "q40:6656:19968:gu,q40:19968:6656,q40:6656:4096,q40:4096:6656,q40:6656:1024,q40:6656:1664,"
                         "q40:33280:6656,q40:256:202048";
    std::string batches = "2,4,8,16,32,64,184,512";
    bool chosen = false;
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
        else if (arg == "--shapes") {
            shapes = value();
            chosen = true;
        } else if (arg == "--batches")
            batches = value();
        else if (arg == "--only")
            o.only = value();
        else if (arg == "--trials")
            o.trials = atoi(value().c_str());
        else if (arg == "--threads")
            o.threads = unsigned(atoi(value().c_str()));
        else
            die("unknown option %s", arg.c_str());
    }
    // The emulator runs about a third of a billion multiply-adds a second: small matrices, just
    // past the megabyte the flag asks for, one of them of a width with dedicated kernels.
    if (o.emulate && !chosen) {
        shapes = "q4k:1024:1824:gu,q8:544:1856,q8:2048:512,q40:1024:1824:gu";
        batches = "2,3,8,9,16,25";
    }
    for (const std::string &text : split(shapes)) {
        char fmt[8], more[8] = "";
        Shape s{};
        const int fields = sscanf(text.c_str(), "%7[^:]:%u:%u:%7s", fmt, &s.k, &s.n, more);
        s.fmt = !strcmp(fmt, "q4k") ? 4 : (!strcmp(fmt, "q8") ? 8 : (!strcmp(fmt, "q40") ? 40 : 0));
        s.gu = fields == 4 && !strcmp(more, "gu");
        if (fields < 3 || !s.fmt || (fields == 4 && !s.gu) || (s.gu && s.fmt == 8))
            die("bad shape %s (q4k:K:N, q8:K:N or q40:K:N; q4k and q40 with :gu for the two matrices of an FFN)",
                text.c_str());
        if (!s.k || s.k % mmr_plan::k_multiple(s.fmt) || !s.n || s.n % 8 || s.weight_bytes() > UINT32_MAX)
            die("bad shape %s: K must be a multiple of %u and N of 8", text.c_str(), mmr_plan::k_multiple(s.fmt));
        o.shapes.push_back(s);
    }
    for (const std::string &text : split(batches)) {
        const int batch = atoi(text.c_str());
        if (batch < 2 || batch > 4096)
            die("bad batch %s (2 to 4096)", text.c_str());
        o.batches.push_back(u32(batch));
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
        die("usage: bench_mmr PACK [--dry-run | --emulate] [--shapes q4k:K:N[:gu],q8:K:N,q40:K:N[:gu],...] "
            "[--batches 2,4,...] [--only TEXT] [--trials ODD] [--threads N] [--plans]");
    const Options o = parse(argc, argv);
    // The emulator's arithmetic is the shader's only without contraction of a * b + c.
    volatile float one = 1.0f + 0x1p-13f, other = 1.0f - 0x1p-13f, minus = -1.0f;
    const float unfused = one * other + minus;
    if (unfused != 0.0f)
        die("built with floating-point contraction; use -ffp-contract=off");
    Machine m;
    m.emulate = o.emulate;
    if (!o.dry && !o.emulate && !(m.dev = ba_open(1u << 20, capacity)))
        die("cannot open the GPU (an M1-family Mac with the asahi driver is needed; try --dry-run)");
    load_pack(m, argv[1]);
    puts("format,K,N,batch,method,plan,data,dispatches,reps,passes,median_us,min_us,model_us,T_MAC_s,TFLOP_s,"
         "weight_GB_s,check");
    int failed = 0;
    std::vector<Row> rows;
    for (const Shape &s : o.shapes)
        failed += bench_shape(m, o, s, rows);
    // Per shape and batch: the settings against each other and against the fastest single tile.
    if (!rows.empty())
        puts("# format K N batch: today_us | prefill=1_us, its speedup and what mmr-plan.h modelled | the fastest "
             "tile, its time and how far prefill=1 is from it | prefill=1,gu_us and its share of two prefill=1");
    for (size_t i = 0; i < rows.size();) {
        size_t end = i;
        double today = 0, one = 0, one_model = 0, fused = 0, best = 0;
        std::string best_name;
        const Shape &cell = rows[i].shape;
        for (; end < rows.size() && rows[end].batch == rows[i].batch && rows[end].shape.k == cell.k &&
               rows[end].shape.n == cell.n && rows[end].shape.fmt == cell.fmt && rows[end].shape.gu == cell.gu;
             ++end) {
            const Row &r = rows[end];
            if (r.method == "today")
                today = r.seconds;
            else if (r.method == "prefill=1") {
                one = r.seconds;
                one_model = r.model_us;
            } else if (r.method == "prefill=1,gu")
                fused = r.seconds;
            else if (!r.method.compare(0, 4, "mmr_") && r.method.find("gate_up_glu") == std::string::npos &&
                     (!best || r.seconds < best)) {
                best = r.seconds;
                best_name = r.method;
            }
        }
        printf("# %s %u %u %u:", cell.name(), cell.k, cell.n, rows[i].batch);
        if (today)
            printf(" today %.0f", today * 1e6);
        if (one) {
            printf(" | prefill=1 %.0f", one * 1e6);
            if (today)
                printf(" %.2fx", today / one);
            if (one_model > 0)
                printf(" (model %.0f)", one_model);
        }
        if (best) {
            printf(" | %s %.0f", best_name.c_str(), best * 1e6);
            if (one)
                printf(" (prefill=1 %+.1f%%)", (one / best - 1) * 100);
        }
        if (fused && one)
            printf(" | prefill=1,gu %.0f, %.2f of two prefill=1", fused * 1e6, fused / (2 * one));
        puts("");
        i = end;
    }
    if (m.dev)
        ba_close(m.dev);
    printf("# %s\n", failed ? "FAILED" : o.dry ? "dry run: plans and data only" : "ALL PASS");
    return failed != 0;
}
