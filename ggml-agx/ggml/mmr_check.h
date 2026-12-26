// SPDX-License-Identifier: MIT
// Shared by the offline tests of the register-fed matmul kernels (test_mmr.cpp, test_mmr_dispatch.cpp)
// and by bench_mmr.cpp: the kernels of the pack compiled for the CPU lane emulator, stock Q4_K, Q8_0
// and Q4_0 block decoding, and the comparison of one emulated dispatch with a double-precision
// product (for the fused kernels: with SwiGLU of two such products).
#ifndef MMR_CHECK_H
#define MMR_CHECK_H
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

// A failed check names itself and what was being checked, and ends the test.
#define MMR_CHECK(condition)                                                                                  \
    do {                                                                                                      \
        if (!(condition)) {                                                                                   \
            printf("%s:%d: check failed: %s%s%s\n", __FILE__, __LINE__, #condition,                           \
                   mmr_check::checking().empty() ? "" : "\n  while checking ", mmr_check::checking().c_str()); \
            exit(1);                                                                                          \
        }                                                                                                     \
    } while (0)
namespace mmr_check {
inline std::string &checking()
{
    static std::string what;
    return what;
}
} // namespace mmr_check

#include "mmr_emu.h"
#define MMR_KERNEL q4k_f32_16x8
#define FMT 4
#define MR 2
#define MC 1
#define PREC 0
#include "mmr_emu.h"
#define MMR_KERNEL q4k_f32_32x8
#define FMT 4
#define MR 4
#define MC 1
#define PREC 0
#include "mmr_emu.h"
#define MMR_KERNEL q4k_f32_8x16
#define FMT 4
#define MR 1
#define MC 2
#define PREC 0
#include "mmr_emu.h"
#define MMR_KERNEL q4k_f32_16x16
#define FMT 4
#define MR 2
#define MC 2
#define PREC 0
#include "mmr_emu.h"
#define MMR_KERNEL q4k_split_16x8
#define FMT 4
#define MR 2
#define MC 1
#define PREC 1
#include "mmr_emu.h"
#define MMR_KERNEL q4k_half_16x8
#define FMT 4
#define MR 2
#define MC 1
#define PREC 2
#include "mmr_emu.h"
#define MMR_KERNEL q8_f32_32x8
#define FMT 8
#define MR 4
#define MC 1
#define PREC 0
#include "mmr_emu.h"
#define MMR_KERNEL q8_f32_16x16
#define FMT 8
#define MR 2
#define MC 2
#define PREC 0
#include "mmr_emu.h"
#define MMR_KERNEL q8_f32_32x16
#define FMT 8
#define MR 4
#define MC 2
#define PREC 0
#include "mmr_emu.h"
#define MMR_KERNEL q8_split_32x8
#define FMT 8
#define MR 4
#define MC 1
#define PREC 1
#include "mmr_emu.h"
#define MMR_KERNEL q8_half_32x8
#define FMT 8
#define MR 4
#define MC 1
#define PREC 2
#include "mmr_emu.h"
// Added after those: smaller Q8_0 tiles for short matrices, Q4_0, and gate + up + SwiGLU in one kernel.
#define MMR_KERNEL q8_f32_16x8
#define FMT 8
#define MR 2
#define MC 1
#define PREC 0
#include "mmr_emu.h"
#define MMR_KERNEL q8_f32_8x8
#define FMT 8
#define MR 1
#define MC 1
#define PREC 0
#include "mmr_emu.h"
#define MMR_KERNEL q40_f32_8x8
#define FMT 40
#define MR 1
#define MC 1
#define PREC 0
#include "mmr_emu.h"
#define MMR_KERNEL q40_f32_16x8
#define FMT 40
#define MR 2
#define MC 1
#define PREC 0
#include "mmr_emu.h"
#define MMR_KERNEL q40_f32_32x8
#define FMT 40
#define MR 4
#define MC 1
#define PREC 0
#include "mmr_emu.h"
#define MMR_KERNEL q40_f32_16x16
#define FMT 40
#define MR 2
#define MC 2
#define PREC 0
#include "mmr_emu.h"
#define MMR_KERNEL q4k_f32_gate_up_glu_8x8
#define FMT 4
#define MR 1
#define MC 1
#define PREC 0
#define GU 1
#include "mmr_emu.h"
#define MMR_KERNEL q4k_f32_gate_up_glu_16x8
#define FMT 4
#define MR 2
#define MC 1
#define PREC 0
#define GU 1
#include "mmr_emu.h"
#define MMR_KERNEL q4k_f32_gate_up_glu_8x16
#define FMT 4
#define MR 1
#define MC 2
#define PREC 0
#define GU 1
#include "mmr_emu.h"
#define MMR_KERNEL q40_f32_gate_up_glu_8x8
#define FMT 40
#define MR 1
#define MC 1
#define PREC 0
#define GU 1
#include "mmr_emu.h"
#define MMR_KERNEL q40_f32_gate_up_glu_16x8
#define FMT 40
#define MR 2
#define MC 1
#define PREC 0
#define GU 1
#include "mmr_emu.h"
#define MMR_KERNEL q40_f32_gate_up_glu_8x16
#define FMT 40
#define MR 1
#define MC 2
#define PREC 0
#define GU 1
#include "mmr_emu.h"

namespace mmr_check {
using u32 = uint32_t;

// The pack's kernels: name (weight format, operands, rows x columns of a subgroup's tile), the same
// as numbers, and the largest relative L2 error accepted against the double-precision product. The
// half kernels round every activation to FP16 like mm_*, so their bound is that of FP16 inputs.
// fmt is 4 (Q4_K), 8 (Q8_0) or 40 (Q4_0). A gu kernel takes two matrices of that format, gate and
// up, and stores SwiGLU of the two products.
struct Kernel {
    const char *name;
    int fmt;
    u32 rows, cols;
    int prec;
    void (*run)();
    double limit;
    bool gu = false;
};
inline const Kernel kernels[] = {
    {"mmr_q4k_f32_16x8", 4, 16, 8, 0, mmr_kernel::q4k_f32_16x8::run, 1e-5},
    {"mmr_q4k_f32_32x8", 4, 32, 8, 0, mmr_kernel::q4k_f32_32x8::run, 1e-5},
    {"mmr_q4k_f32_8x16", 4, 8, 16, 0, mmr_kernel::q4k_f32_8x16::run, 1e-5},
    {"mmr_q4k_f32_16x16", 4, 16, 16, 0, mmr_kernel::q4k_f32_16x16::run, 1e-5},
    {"mmr_q4k_split_16x8", 4, 16, 8, 1, mmr_kernel::q4k_split_16x8::run, 1e-5},
    {"mmr_q4k_half_16x8", 4, 16, 8, 2, mmr_kernel::q4k_half_16x8::run, 2e-3},
    {"mmr_q8_f32_32x8", 8, 32, 8, 0, mmr_kernel::q8_f32_32x8::run, 1e-5},
    {"mmr_q8_f32_16x16", 8, 16, 16, 0, mmr_kernel::q8_f32_16x16::run, 1e-5},
    {"mmr_q8_f32_32x16", 8, 32, 16, 0, mmr_kernel::q8_f32_32x16::run, 1e-5},
    {"mmr_q8_split_32x8", 8, 32, 8, 1, mmr_kernel::q8_split_32x8::run, 1e-5},
    {"mmr_q8_half_32x8", 8, 32, 8, 2, mmr_kernel::q8_half_32x8::run, 2e-3},
    {"mmr_q8_f32_16x8", 8, 16, 8, 0, mmr_kernel::q8_f32_16x8::run, 1e-5},
    {"mmr_q8_f32_8x8", 8, 8, 8, 0, mmr_kernel::q8_f32_8x8::run, 1e-5},
    {"mmr_q40_f32_8x8", 40, 8, 8, 0, mmr_kernel::q40_f32_8x8::run, 1e-5},
    {"mmr_q40_f32_16x8", 40, 16, 8, 0, mmr_kernel::q40_f32_16x8::run, 1e-5},
    {"mmr_q40_f32_32x8", 40, 32, 8, 0, mmr_kernel::q40_f32_32x8::run, 1e-5},
    {"mmr_q40_f32_16x16", 40, 16, 16, 0, mmr_kernel::q40_f32_16x16::run, 1e-5},
    {"mmr_q4k_f32_gate_up_glu_8x8", 4, 8, 8, 0, mmr_kernel::q4k_f32_gate_up_glu_8x8::run, 1e-5, true},
    {"mmr_q4k_f32_gate_up_glu_16x8", 4, 16, 8, 0, mmr_kernel::q4k_f32_gate_up_glu_16x8::run, 1e-5, true},
    {"mmr_q4k_f32_gate_up_glu_8x16", 4, 8, 16, 0, mmr_kernel::q4k_f32_gate_up_glu_8x16::run, 1e-5, true},
    {"mmr_q40_f32_gate_up_glu_8x8", 40, 8, 8, 0, mmr_kernel::q40_f32_gate_up_glu_8x8::run, 1e-5, true},
    {"mmr_q40_f32_gate_up_glu_16x8", 40, 16, 8, 0, mmr_kernel::q40_f32_gate_up_glu_16x8::run, 1e-5, true},
    {"mmr_q40_f32_gate_up_glu_8x16", 40, 8, 16, 0, mmr_kernel::q40_f32_gate_up_glu_8x16::run, 1e-5, true},
};
// The first eleven were timed on silicon; the tests keep their random data as it was then.
constexpr size_t measured_kernels = 11;
inline const Kernel *find_kernel(const std::string &name)
{
    for (const Kernel &kn : kernels)
        if (name == kn.name)
            return &kn;
    return nullptr;
}
// The K a format's kernels step by: one Q4_K block, one Q8_0 block, two Q4_0 blocks.
inline u32 k_step(int fmt)
{
    return fmt == 4 ? 256 : (fmt == 40 ? 64 : 32);
}
inline const char *format_name(int fmt)
{
    return fmt == 4 ? "q4_k" : (fmt == 40 ? "q4_0" : "q8_0");
}

struct Matrix {
    int fmt = 0;
    u32 k = 0, n = 0;
    std::vector<uint8_t> data;
    size_t row_bytes() const
    {
        return fmt == 4 ? size_t(k / 256) * 144 : size_t(k / 32) * (fmt == 40 ? 18 : 34);
    }
    const uint8_t *row(u32 r) const { return data.data() + r * row_bytes(); }
};

inline float half_at(const uint8_t *p)
{
    uint16_t bits;
    memcpy(&bits, p, 2);
    return mmr_emu::half_bits_to_float(bits);
}
// One row of weights as real numbers, and as ggml's dequantizer rounds them to float.
inline void dequantize(const Matrix &w, u32 r, double *exact, float *rounded)
{
    const uint8_t *p = w.row(r);
    if (w.fmt == 8) {
        for (u32 b = 0; b < w.k / 32; ++b, p += 34) {
            const float d = half_at(p);
            for (u32 i = 0; i < 32; ++i) {
                const int q = int8_t(p[2 + i]);
                if (exact)
                    exact[b * 32 + i] = double(d) * q;
                if (rounded)
                    rounded[b * 32 + i] = d * float(q);
            }
        }
        return;
    }
    if (w.fmt == 40) {
        // ggml's dequantize_row_q4_0: weight i is the low nibble of byte i, weight 16 + i the high one.
        for (u32 b = 0; b < w.k / 32; ++b, p += 18) {
            const float d = half_at(p);
            for (u32 i = 0; i < 32; ++i) {
                const int q = (i < 16 ? p[2 + i] & 0xf : p[2 + i - 16] >> 4) - 8;
                if (exact)
                    exact[b * 32 + i] = double(d) * q;
                if (rounded)
                    rounded[b * 32 + i] = d * float(q);
            }
        }
        return;
    }
    for (u32 b = 0; b < w.k / 256; ++b, p += 144) {
        const float d = half_at(p), dmin = half_at(p + 2);
        const uint8_t *s = p + 4, *q = p + 16;
        for (u32 j = 0; j < 8; ++j) {
            int sc, m;
            if (j < 4) {
                sc = s[j] & 63;
                m = s[j + 4] & 63;
            } else {
                sc = (s[j + 4] & 0xf) | ((s[j - 4] >> 6) << 4);
                m = (s[j + 4] >> 4) | ((s[j] >> 6) << 4);
            }
            for (u32 i = 0; i < 32; ++i) {
                const int nibble = j & 1 ? q[(j / 2) * 32 + i] >> 4 : q[(j / 2) * 32 + i] & 0xf;
                if (exact)
                    exact[b * 256 + j * 32 + i] = double(d) * sc * nibble - double(dmin) * m;
                // d * sc and dmin * m are exact in float; the difference is rounded once.
                if (rounded)
                    rounded[b * 256 + j * 32 + i] = std::fma(d * float(sc), float(nibble), -(dmin * float(m)));
            }
        }
    }
}

// What a fused kernel stores (the glu word of its push block).
enum Glu : u32 { GLU_SWIGLU = 0, GLU_GATE = 1, GLU_UP = 2 };
struct Run {
    const Kernel *kernel;
    const Matrix *w;
    const Matrix *up; // the second matrix of a fused kernel
    u32 cols;
    bool swap;
    u32 glu;
    std::vector<float> y;
    std::vector<uint8_t> written;
    Run(const Kernel &kn, const Matrix &m, u32 c, bool s, const std::vector<float> &x, const Matrix *m_up = nullptr,
        u32 mode = GLU_SWIGLU)
        : kernel(&kn), w(&m), up(m_up), cols(c), swap(s), glu(mode),
          y(size_t(c) * m.n, std::numeric_limits<float>::quiet_NaN()), written(size_t(c) * m.n, 0)
    {
        MMR_CHECK(m.n % kn.rows == 0 && m.k % k_step(kn.fmt) == 0 && x.size() == size_t(c) * m.k);
        MMR_CHECK(kn.gu == (m_up != nullptr));
        // The push block the backend sends (20 words, mmr_push.glsl).
        mmr_emu::p = {m.k,         m.n,         c,           m.k / 4,      m.n,          s,           0x000f000fu,
                      0x0f0f0f0fu, 0x30303030u, 16777216.0f, 16777216.0f,  1.0f / 2048,  0.0f,        1.0f / 2097152,
                      mode,        0x00f000f0u, 0xf000f000u, 1048576.0f,   0x000003f0u,  1.0f / 131072};
        mmr_emu::ctx = mmr_emu::Context();
        mmr_emu::ctx.weights = m.data.data();
        mmr_emu::ctx.weight_bytes = m.data.size();
        if (m_up) {
            MMR_CHECK(m_up->fmt == m.fmt && m_up->k == m.k && m_up->n == m.n);
            mmr_emu::ctx.weights_up = m_up->data.data();
            mmr_emu::ctx.weight_up_bytes = m_up->data.size();
        }
        mmr_emu::ctx.input = x.data();
        mmr_emu::ctx.input_floats = x.size();
        mmr_emu::ctx.output = y.data();
        mmr_emu::ctx.written = written.data();
        mmr_emu::ctx.output_floats = y.size();
    }
    u32 col_groups() const { return (cols + kernel->cols - 1) / kernel->cols; }
    void group(u32 row_tile, u32 col_group)
    {
        mmr_emu::ctx.wg_x = swap ? col_group : row_tile;
        mmr_emu::ctx.wg_y = swap ? row_tile : col_group;
        kernel->run();
    }
    void tile(u32 row_tile)
    {
        for (u32 g = 0; g < col_groups(); ++g)
            group(row_tile, g);
    }
    // One past the last column group is a workgroup the dispatch never has; it must store nothing.
    void all()
    {
        for (u32 t = 0; t < w->n / kernel->rows; ++t)
            tile(t);
    }
};

struct Error {
    double err2 = 0, ref2 = 0, worst = 0;
    size_t outputs = 0, bad = 0;
    void add(double got, double ref)
    {
        if (!std::isfinite(got))
            ++bad;
        else {
            err2 += (got - ref) * (got - ref);
            worst = std::max(worst, std::fabs(got - ref));
        }
        ref2 += ref * ref;
        ++outputs;
    }
    double rel() const { return ref2 > 0 ? std::sqrt(err2 / ref2) : std::sqrt(err2); }
    double worst_rel() const { return outputs && ref2 > 0 ? worst / std::sqrt(ref2 / outputs) : worst; }
};

inline std::mt19937_64 rng;
inline Matrix synthetic(int fmt, u32 k, u32 n)
{
    Matrix w;
    w.fmt = fmt, w.k = k, w.n = n;
    w.data.resize(w.row_bytes() * n);
    for (auto &b : w.data)
        b = uint8_t(rng());
    // Random bytes give random scales, mins, nibbles and int8. Give d and dmin sensible halves, with
    // both signs, zero, the smallest subnormal and the largest finite value among them.
    static const uint16_t edge[] = {0x0000, 0x8000, 0x0001, 0x7bff, 0xfbff, 0x03ff, 0x0400};
    const size_t block = fmt == 4 ? 144 : (fmt == 40 ? 18 : 34);
    for (size_t at = 0; at < w.data.size(); at += block)
        for (int f = 0; f < (fmt == 4 ? 2 : 1); ++f) {
            uint16_t h;
            if (rng() % 16 == 0)
                h = edge[rng() % (sizeof edge / sizeof *edge)];
            else
                h = uint16_t(((rng() & 1) << 15) | ((5 + rng() % 12) << 10) | (rng() & 1023));
            memcpy(&w.data[at + 2 * f], &h, 2);
        }
    return w;
}
// Hidden-state-like columns: unit normal with outliers, some columns scaled up or down, a few zeros.
inline std::vector<float> activations(u32 cols, u32 k)
{
    std::vector<float> x(size_t(cols) * k);
    std::normal_distribution<float> normal;
    for (u32 c = 0; c < cols; ++c) {
        const float scale = c % 7 == 3 ? 1e-3f : (c % 7 == 5 ? 40.0f : 1.0f);
        for (u32 i = 0; i < k; ++i) {
            float v = normal(rng) * scale;
            if (rng() % 64 == 0)
                v *= 30;
            if (rng() % 97 == 0)
                v = 0;
            x[size_t(c) * k + i] = v;
        }
    }
    return x;
}

inline bool check_written(const Run &run, const std::vector<u32> &tiles)
{
    std::vector<uint8_t> want(run.written.size(), 0);
    for (u32 t : tiles)
        for (u32 c = 0; c < run.cols; ++c)
            for (u32 r = 0; r < run.kernel->rows; ++r)
                want[size_t(c) * run.w->n + t * run.kernel->rows + r] = 1;
    if (want == run.written)
        return true;
    for (size_t i = 0; i < want.size(); ++i)
        if (want[i] != run.written[i]) {
            printf("  %s: element (row %zu, column %zu) stored %u times, expected %u\n", run.kernel->name,
                   i % run.w->n, i / run.w->n, run.written[i], want[i]);
            break;
        }
    return false;
}
// SwiGLU as the element kernel writes it, in double precision.
inline double swiglu(double gate, double up)
{
    return gate / (1.0 + std::exp(-gate)) * up;
}
// The results of a dispatch against double-precision arithmetic on the dequantized weights. For a
// fused kernel in SwiGLU mode that is SwiGLU of the two exact products.
inline Error compare(const Run &run, const std::vector<float> &x, const std::vector<u32> &tiles)
{
    Error e;
    std::vector<double> row(run.w->k), row_up(run.up ? run.w->k : 0);
    for (u32 t : tiles)
        for (u32 r = t * run.kernel->rows; r < (t + 1) * run.kernel->rows; ++r) {
            dequantize(*run.w, r, row.data(), nullptr);
            if (run.up)
                dequantize(*run.up, r, row_up.data(), nullptr);
            for (u32 c = 0; c < run.cols; ++c) {
                const float *xc = &x[size_t(c) * run.w->k];
                double sum = 0, sum_up = 0;
                for (u32 i = 0; i < run.w->k; ++i)
                    sum += row[i] * xc[i];
                if (run.up) {
                    for (u32 i = 0; i < run.w->k; ++i)
                        sum_up += row_up[i] * xc[i];
                    sum = run.glu == GLU_SWIGLU ? swiglu(sum, sum_up) : (run.glu == GLU_GATE ? sum : sum_up);
                }
                e.add(run.y[size_t(c) * run.w->n + r], sum);
            }
        }
    return e;
}

// Column c holds a single one at weight position at[c]: result (r, c) must be the dequantized
// weight (r, at[c]) as a float, exactly. A fused kernel is asked for its gate products (mode
// GLU_GATE, checked against w) or its up products (GLU_UP, checked against up).
inline bool check_one_hot(const Kernel &kn, const Matrix &w, const std::vector<u32> &at, bool swap,
                          const std::vector<u32> &tiles, const Matrix *up = nullptr, u32 mode = GLU_GATE)
{
    std::vector<float> x(at.size() * w.k, 0.0f);
    for (size_t c = 0; c < at.size(); ++c)
        x[c * w.k + at[c]] = 1.0f;
    MMR_CHECK(mode == GLU_GATE || (up && mode == GLU_UP));
    Run run(kn, w, u32(at.size()), swap, x, up, mode);
    for (u32 t : tiles)
        run.tile(t);
    if (!check_written(run, tiles))
        return false;
    std::vector<float> row(w.k);
    const Matrix &checked = mode == GLU_UP ? *up : w;
    for (u32 t : tiles)
        for (u32 r = t * kn.rows; r < (t + 1) * kn.rows; ++r) {
            dequantize(checked, r, nullptr, row.data());
            for (size_t c = 0; c < at.size(); ++c)
                if (!(run.y[c * w.n + r] == row[at[c]])) {
                    printf("  %s: weight (row %u, position %u) came back as %a, dequantized %a\n", kn.name, r,
                           at[c], run.y[c * w.n + r], row[at[c]]);
                    return false;
                }
        }
    return true;
}
} // namespace mmr_check
#endif // MMR_CHECK_H
