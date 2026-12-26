// SPDX-License-Identifier: MIT
// Shared by the offline tests of the decode-once dense kernels (test_dqg.cpp, test_dqg_dispatch.cpp)
// and by bench_dequant_gemm.cpp: the kernels of the pack compiled for the CPU lane emulator, the
// execution of a dqg_plan::Launch in it, and what the kernels must compute, written without them:
// the weights and the activations as FP16, the layouts of the slab and of the pairs, and the sum a
// result is, in the order the emulated matrix instruction adds.
#ifndef DQG_CHECK_H
#define DQG_CHECK_H
#include "dqg-plan.h"
#include "mmr_check.h"

#include "dqg_emu.h"
// (Not "xh": inside dqg_kernel that would hide the buffer of that name.)
#define DQG_KERNEL convert
#define KIND 3
#include "dqg_emu.h"
#define DQG_KERNEL gemm_32x32
#define KIND 0
#include "dqg_emu.h"
#define DQG_KERNEL gemm_x32_32x32
#define KIND 0
#define XH 0
#include "dqg_emu.h"
#define DQG_KERNEL q4k_slab
#define KIND 1
#define FMT 4
#include "dqg_emu.h"
#define DQG_KERNEL q8_slab
#define KIND 1
#define FMT 8
#include "dqg_emu.h"
#define DQG_KERNEL f16_32x32
#define KIND 2
#define FMT 16
#include "dqg_emu.h"
#define DQG_KERNEL q4k_32x32
#define KIND 2
#define FMT 4
#include "dqg_emu.h"
#define DQG_KERNEL q8_32x32
#define KIND 2
#define FMT 8
#include "dqg_emu.h"
#define DQG_KERNEL gemm_32x16
#define KIND 0
#define MC 2
#include "dqg_emu.h"
#define DQG_KERNEL f16_32x16
#define KIND 2
#define FMT 16
#define MC 2
#include "dqg_emu.h"
#define DQG_KERNEL q4k_32x16
#define KIND 2
#define FMT 4
#define MC 2
#include "dqg_emu.h"
#define DQG_KERNEL q8_32x16
#define KIND 2
#define FMT 8
#define MC 2
#include "dqg_emu.h"

namespace dqg_check {
using u32 = uint32_t;
using mmr_check::Error;
using mmr_check::Matrix;
static_assert(sizeof(dqg_emu::Push) == sizeof(dqg_plan::Push), "one member list");

// The emulated kernel of a dispatch. tile: the columns of a pass, 16 or 32 (dqg_plan::name()).
inline void (*kernel(int kind, int fmt, u32 tile))()
{
    const bool wide = tile != 16;
    switch (kind) {
    case dqg_plan::XH: return dqg_kernel::convert::run;
    case dqg_plan::FUSED:
        if (fmt == dqg_plan::Q4_K)
            return wide ? dqg_kernel::q4k_32x32::run : dqg_kernel::q4k_32x16::run;
        if (fmt == dqg_plan::Q8_0)
            return wide ? dqg_kernel::q8_32x32::run : dqg_kernel::q8_32x16::run;
        return wide ? dqg_kernel::f16_32x32::run : dqg_kernel::f16_32x16::run;
    case dqg_plan::DECODE: return fmt == dqg_plan::Q4_K ? dqg_kernel::q4k_slab::run : dqg_kernel::q8_slab::run;
    case dqg_plan::MULTIPLY: return wide ? dqg_kernel::gemm_32x32::run : dqg_kernel::gemm_32x16::run;
    default: return dqg_kernel::gemm_x32_32x32::run;
    }
}
// The names of the pack, for a test that looks a kernel up by the name a step carries.
struct Named {
    const char *name;
    int kind, fmt;
    u32 tile;
};
inline const Named kernels[] = {
    {"dqg_xh", dqg_plan::XH, 0, 32},
    {"dqg_gemm_32x32", dqg_plan::MULTIPLY, 0, 32},
    {"dqg_gemm_x32_32x32", dqg_plan::MULTIPLY_X32, 0, 32},
    {"dqg_q4k_slab", dqg_plan::DECODE, dqg_plan::Q4_K, 32},
    {"dqg_q8_slab", dqg_plan::DECODE, dqg_plan::Q8_0, 32},
    {"dqg_f16_32x32", dqg_plan::FUSED, dqg_plan::F16, 32},
    {"dqg_q4k_32x32", dqg_plan::FUSED, dqg_plan::Q4_K, 32},
    {"dqg_q8_32x32", dqg_plan::FUSED, dqg_plan::Q8_0, 32},
    {"dqg_gemm_32x16", dqg_plan::MULTIPLY, 0, 16},
    {"dqg_f16_32x16", dqg_plan::FUSED, dqg_plan::F16, 16},
    {"dqg_q4k_32x16", dqg_plan::FUSED, dqg_plan::Q4_K, 16},
    {"dqg_q8_32x16", dqg_plan::FUSED, dqg_plan::Q8_0, 16},
};
inline const Named *find_kernel(const std::string &name)
{
    for (const Named &kn : kernels)
        if (name == kn.name)
            return &kn;
    return nullptr;
}

// ---- what the kernels must hold and compute, without them ----------------------------------------

inline uint16_t half(float v)
{
    return dqg_emu::half_bits(_Float16(v));
}
inline uint16_t half(double v)
{
    return dqg_emu::half_bits(_Float16(v));
}
inline float value(uint16_t bits)
{
    return mmr_emu::half_bits_to_float(bits);
}
// The weights as FP16, row after row: the stock dequantizer's FP32 number rounded to nearest even,
// or with `single` the exact number rounded once (see dqg_emu.h).
inline std::vector<uint16_t> weights16(const Matrix &w, bool single = false)
{
    std::vector<uint16_t> out(size_t(w.n) * w.k);
    std::vector<double> exact(w.k);
    std::vector<float> rounded(w.k);
    for (u32 r = 0; r < w.n; ++r) {
        mmr_check::dequantize(w, r, exact.data(), rounded.data());
        for (u32 i = 0; i < w.k; ++i)
            out[size_t(r) * w.k + i] = single ? half(exact[i]) : half(rounded[i]);
    }
    return out;
}
inline std::vector<uint16_t> halves(const std::vector<float> &x)
{
    std::vector<uint16_t> out(x.size());
    for (size_t i = 0; i < x.size(); ++i)
        out[i] = half(x[i]);
    return out;
}
// FP16 rows in slab layout: 16 bytes for every 8 weights, word j = weight j, and weight 4 + j in
// the high half.
inline std::vector<u32> slab_of(const uint16_t *w16, u32 rows, u32 k)
{
    std::vector<u32> out(size_t(rows) * k / 2);
    for (size_t g = 0; g < size_t(rows) * k / 8; ++g)
        for (u32 j = 0; j < 4; ++j)
            out[g * 4 + j] = u32(w16[g * 8 + j]) | u32(w16[g * 8 + 4 + j]) << 16;
    return out;
}
// FP16 columns as pairs: word i of pair p = K i of column 2 p, and of column 2 p + 1 in the high half.
inline std::vector<u32> pairs_of(const uint16_t *x16, u32 cols, u32 k)
{
    std::vector<u32> out(size_t(cols / 2) * k);
    for (u32 p = 0; p < cols / 2; ++p)
        for (u32 i = 0; i < k; ++i)
            out[size_t(p) * k + i] = u32(x16[size_t(2 * p) * k + i]) | u32(x16[size_t(2 * p + 1) * k + i]) << 16;
    return out;
}
// One result as the kernels add it: K step after K step of 32, in each the four products of the
// step in turn, a product being the eight K that are 4 apart, added one by one in FP32. Every
// product of two FP16 numbers is exact in FP32, so each addition rounds once.
inline float model_dot(const uint16_t *w16, const uint16_t *x16, u32 k)
{
    float sum = 0;
    for (u32 step = 0; step < k / 32; ++step)
        for (u32 j = 0; j < 4; ++j)
            for (u32 kk = 0; kk < 8; ++kk) {
                const u32 i = 32 * step + 4 * kk + j;
                sum = std::fma(value(w16[i]), value(x16[i]), sum);
            }
    return sum;
}

// ---- a dispatch in the emulator ----------------------------------------------------------------

// Host memory behind the four things a binding names.
struct Memory {
    const uint8_t *weights = nullptr;
    size_t weight_bytes = 0;
    const float *x = nullptr;
    size_t x_bytes = 0;
    float *y = nullptr;
    size_t y_bytes = 0;
    uint16_t *written = nullptr; // one count per result, or null
    uint8_t *scratch = nullptr;
    size_t scratch_bytes = 0;
    // Before a kernel stores into the scratch, fill what the dispatch may touch of it with FP16
    // NaNs: a kernel that reads a group nothing stored in this dispatch (or, in the fused kernels,
    // that another subgroup stored) then computes NaNs.
    bool poison = false;
    // Nonzero: the workgroups of a dispatch in a random order from this seed.
    uint64_t shuffle = 0;
};
namespace detail {
inline uint8_t *resolve(const dqg_plan::Binding &b, const Memory &m)
{
    const uint8_t *base = nullptr;
    size_t bytes = 0;
    switch (b.base) {
    case dqg_plan::WEIGHTS: base = m.weights, bytes = m.weight_bytes; break;
    case dqg_plan::INPUT: base = reinterpret_cast<const uint8_t *>(m.x), bytes = m.x_bytes; break;
    case dqg_plan::OUTPUT: base = reinterpret_cast<const uint8_t *>(m.y), bytes = m.y_bytes; break;
    case dqg_plan::SCRATCH: base = m.scratch, bytes = m.scratch_bytes; break;
    }
    // Inside what it names, and aligned as the kernels' 16-byte loads need.
    MMR_CHECK(base && b.size && b.offset % 16 == 0 && b.offset <= bytes && b.size <= bytes - b.offset);
    return const_cast<uint8_t *>(base) + b.offset;
}
inline void fill_nan(uint8_t *at, uint64_t bytes)
{
    const uint16_t nan = 0x7e00;
    for (uint64_t i = 0; i + 2 <= bytes; i += 2)
        memcpy(at + i, &nan, 2);
}
} // namespace detail

// Run every workgroup of a dispatch. A binding is the launch's extent and no more, so a kernel that
// leaves it faults.
inline void emulate(const dqg_plan::Launch &l, int fmt, const Memory &m)
{
    using namespace dqg_plan;
    memcpy(&dqg_emu::p, &l.push, sizeof l.push);
    dqg_emu::Context &c = dqg_emu::ctx;
    c = dqg_emu::Context();
    const auto words = [&](int b) { return reinterpret_cast<u32 *>(detail::resolve(l.buffers[b], m)); };
    const auto results = [&] {
        const Binding &b = l.buffers[2];
        MMR_CHECK(b.base == OUTPUT);
        c.output = reinterpret_cast<float *>(detail::resolve(b, m));
        c.output_floats = b.size / 4;
        c.written = m.written ? m.written + b.offset / 4 : nullptr;
    };
    const auto pairs = [&](int b) {
        MMR_CHECK(l.buffers[b].base == SCRATCH);
        c.pairs = words(b);
        c.pair_words = l.buffers[b].size / 4;
    };
    uint8_t *own = nullptr; // a fused kernel's pieces of the scratch
    switch (l.kernel) {
    case XH:
        MMR_CHECK(l.buffers[0].base == INPUT);
        c.input = reinterpret_cast<const float *>(detail::resolve(l.buffers[0], m));
        c.input_floats = l.buffers[0].size / 4;
        pairs(1);
        c.pairs_writable = true;
        if (m.poison)
            detail::fill_nan(reinterpret_cast<uint8_t *>(c.pairs), l.buffers[1].size);
        break;
    case FUSED:
        MMR_CHECK(l.buffers[0].base == WEIGHTS);
        if (fmt == F16) {
            c.slab = words(0);
            c.slab_words = l.buffers[0].size / 4;
        } else {
            c.weights = detail::resolve(l.buffers[0], m);
            c.weight_bytes = l.buffers[0].size;
            MMR_CHECK(l.buffers[3].base == SCRATCH && l.buffers[3].size == uint64_t(l.groups[0]) * strip_bytes);
            c.slab = words(3);
            c.slab_words = l.buffers[3].size / 4;
            c.slab_writable = true;
            own = reinterpret_cast<uint8_t *>(c.slab);
        }
        pairs(1);
        results();
        break;
    case DECODE:
        MMR_CHECK(l.buffers[0].base == WEIGHTS && l.buffers[1].base == SCRATCH);
        c.weights = detail::resolve(l.buffers[0], m);
        c.weight_bytes = l.buffers[0].size;
        c.slab = words(1);
        c.slab_words = l.buffers[1].size / 4;
        c.slab_writable = true;
        if (m.poison)
            detail::fill_nan(reinterpret_cast<uint8_t *>(c.slab), l.buffers[1].size);
        break;
    default:
        MMR_CHECK(l.buffers[0].base == SCRATCH);
        c.slab = words(0);
        c.slab_words = l.buffers[0].size / 4;
        if (l.kernel == MULTIPLY)
            pairs(1);
        else {
            MMR_CHECK(l.buffers[1].base == INPUT);
            c.input = reinterpret_cast<const float *>(detail::resolve(l.buffers[1], m));
            c.input_floats = l.buffers[1].size / 4;
        }
        results();
        break;
    }
    void (*const run)() = kernel(l.kernel, fmt, l.tile);
    std::vector<u32> order(size_t(l.groups[0]) * l.groups[1]);
    for (u32 i = 0; i < order.size(); ++i)
        order[i] = i;
    if (m.shuffle) {
        std::mt19937_64 generator(m.shuffle);
        std::shuffle(order.begin(), order.end(), generator);
    }
    MMR_CHECK(l.groups[2] == 1 && !order.empty());
    for (u32 i : order) {
        c.wg_x = i % l.groups[0];
        c.wg_y = i / l.groups[0];
        if (own && m.poison)
            detail::fill_nan(own, l.buffers[3].size);
        run();
    }
}
inline void emulate(const dqg_plan::Plan &plan, const Memory &m)
{
    for (const dqg_plan::Launch &l : plan.launches)
        emulate(l, plan.fmt, m);
}

// ---- data ----------------------------------------------------------------------------------------

// Random stock blocks like mmr_check::synthetic, with block scales whose weights stay inside FP16:
// both signs, zero, the smallest and the largest subnormal, the smallest normal and 32 among them.
// (A weight past 65504 becomes an infinity in the slab, as in any FP16 kernel; the decode test has
// such blocks, the products here must stay finite.)
inline Matrix synthetic(int fmt, u32 k, u32 n)
{
    Matrix w;
    w.fmt = fmt, w.k = k, w.n = n;
    w.data.resize(w.row_bytes() * n);
    for (auto &b : w.data)
        b = uint8_t(mmr_check::rng());
    static const uint16_t edge[] = {0x0000, 0x8000, 0x0001, 0x03ff, 0x0400, 0x4fff, 0xcfff};
    const size_t block = fmt == 4 ? 144 : 34;
    for (size_t at = 0; at < w.data.size(); at += block)
        for (int f = 0; f < (fmt == 4 ? 2 : 1); ++f) {
            uint16_t h;
            if (mmr_check::rng() % 16 == 0)
                h = edge[mmr_check::rng() % (sizeof edge / sizeof *edge)];
            else
                h = uint16_t(((mmr_check::rng() & 1) << 15) | ((5 + mmr_check::rng() % 12) << 10) |
                             (mmr_check::rng() & 1023));
            memcpy(&w.data[at + 2 * f], &h, 2);
        }
    return w;
}

// One product in host memory: the results armed with NaNs, a count of the stores of each, and a
// scratch of exactly the plan's size.
struct Run {
    const Matrix *w;
    u32 cols;
    std::vector<float> y;
    std::vector<uint16_t> written;
    std::vector<u32> scratch;
    Run(const Matrix &m, u32 c)
        : w(&m), cols(c), y(size_t(c) * m.n, std::numeric_limits<float>::quiet_NaN()), written(size_t(c) * m.n, 0)
    {
    }
    // weights: what binding WEIGHTS names (the stock blocks, or for an F16 plan the matrix as a slab).
    void go(const dqg_plan::Plan &plan, const std::vector<float> &x, const uint8_t *weights, size_t weight_bytes,
            bool poison = true, uint64_t shuffle = 0)
    {
        MMR_CHECK(!plan.launches.empty() && plan.cols <= cols && x.size() == size_t(cols) * w->k);
        scratch.assign((plan.scratch + 3) / 4, 0x7e007e00u);
        Memory m;
        m.weights = weights, m.weight_bytes = weight_bytes;
        m.x = x.data(), m.x_bytes = x.size() * 4;
        m.y = y.data(), m.y_bytes = y.size() * 4;
        m.written = written.data();
        m.scratch = reinterpret_cast<uint8_t *>(scratch.data()), m.scratch_bytes = plan.scratch;
        m.poison = poison, m.shuffle = shuffle;
        emulate(plan, m);
    }
    void go(const dqg_plan::Plan &plan, const std::vector<float> &x, bool poison = true, uint64_t shuffle = 0)
    {
        go(plan, x, w->data.data(), w->data.size(), poison, shuffle);
    }
};
} // namespace dqg_check
#endif // DQG_CHECK_H
