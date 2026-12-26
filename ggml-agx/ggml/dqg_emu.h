// SPDX-License-Identifier: MIT
// CPU lane emulator for the decode-once dense kernels (dqg.comp). It compiles dqg_body.glsl, the text
// the GPU kernels are built from, as C++ with the lane types of mmr_emu.h: every per-lane value is an
// array of 32 lanes, the buffers are bounds-checked views of host memory, and coopMatMulAdd gathers
// its 8x8 operands from the lanes with the layout the AGX compiler uses. A kernel that indexes a
// lane, a block, a slab group or a column wrongly therefore computes wrong numbers here too.
//
// What it does not model: the order in which the matrix unit adds its eight products per element
// (taken as k = 0..7; with FP16 operands every product is exact in FP32, so only that order is
// open), timing, and one rounding: the GPU's Q4_K decode is a single FMA with FP32 operands and an
// FP16 destination, which may round d scale q - dmin min to FP16 in one step, where this code rounds
// to FP32 first and then to FP16 (dqg_emu::single_rounding switches to the one-step form). The two
// can differ, by one FP16 unit in the last place, only where the difference is not exact in FP32:
// in up to one weight in 2^13 of test_dqg's synthetic blocks, whose d and dmin are far apart, and
// in none of the stock tensors test_dqg --weights has been run on.
//
// Use. Include once for the support code, then once per kernel variant:
//     #include "dqg_emu.h"
//     #define DQG_KERNEL q4k_32x32
//     #define KIND 2
//     #define FMT 4
//     #include "dqg_emu.h"        // defines void dqg_kernel::q4k_32x32::run()
// MR and MC default to 4, XH to 1. Set dqg_emu::p and dqg_emu::ctx, then call run() once per
// workgroup. Build with -ffp-contract=off.
#ifndef DQG_EMU_H
#define DQG_EMU_H
#include "mmr_emu.h"

namespace mmr_emu {
// The Q8_0 decode: four weights times their block's d.
inline vec4 operator*(const vec4 &a, const vf32 &b)
{
    vec4 r;
    r.x = a.x * b, r.y = a.y * b, r.z = a.z * b, r.w = a.w * b;
    return r;
}
} // namespace mmr_emu

namespace dqg_emu {
using mmr_emu::L;
using mmr_emu::u32;
using mmr_emu::vf16;
using mmr_emu::vf32;
using mmr_emu::vu16;
using mmr_emu::vu32;

// The push block of dqg.comp, from the same member list.
struct Push {
#define uint u32
#include "dqg_push.glsl"
#undef uint
};
// The bindings as host memory. What a kernel does not bind stays null and faults when touched.
struct Context {
    const uint8_t *weights = nullptr; // stock blocks (KIND 1 and 2)
    size_t weight_bytes = 0;
    u32 *slab = nullptr; // the slab, the scratch of KIND 2, or the FP16 matrix of FMT 16
    size_t slab_words = 0;
    bool slab_writable = false;
    const float *input = nullptr; // FP32 activations (KIND 3, and KIND 0 with XH 0)
    size_t input_floats = 0;
    u32 *pairs = nullptr; // FP16 pairs of columns
    size_t pair_words = 0;
    bool pairs_writable = false;
    float *output = nullptr;
    uint16_t *written = nullptr; // one count per output element
    size_t output_floats = 0;
    u32 wg_x = 0, wg_y = 0;
    unsigned long long loads = 0, stores = 0;
};
inline Push p;
inline Context ctx;
// Round the Q4_K decode once, from the exact difference, instead of through FP32 (see above).
inline bool single_rounding = false;

[[noreturn]] inline void fault(const char *what, size_t at, size_t size)
{
    fprintf(stderr, "dqg_emu: %s out of bounds: offset %zu of %zu (workgroup %u, %u)\n", what, at, size, ctx.wg_x,
            ctx.wg_y);
    exit(1);
}
inline u32 weight_word(size_t at)
{
    if (at + 4 > ctx.weight_bytes)
        fault("weight load", at, ctx.weight_bytes);
    u32 v;
    memcpy(&v, ctx.weights + at, 4);
    return v;
}
inline uint16_t weight_half(size_t at)
{
    if (at + 2 > ctx.weight_bytes)
        fault("weight load", at, ctx.weight_bytes);
    uint16_t v;
    memcpy(&v, ctx.weights + at, 2);
    return v;
}
// uvec4 header[] and uvec2 q2[] over the Q4_K weights.
struct HeaderBuffer {
    mmr_emu::uvec4 operator[](const vu32 &i) const
    {
        mmr_emu::uvec4 r;
        for (int l = 0; l < L; ++l) {
            const size_t at = size_t(i.v[l]) * 16;
            r.x.v[l] = weight_word(at), r.y.v[l] = weight_word(at + 4);
            r.z.v[l] = weight_word(at + 8), r.w.v[l] = weight_word(at + 12);
        }
        ++ctx.loads;
        return r;
    }
};
struct QuantBuffer {
    mmr_emu::uvec2 operator[](const vu32 &i) const
    {
        mmr_emu::uvec2 r;
        for (int l = 0; l < L; ++l) {
            const size_t at = size_t(i.v[l]) * 8;
            r.x.v[l] = weight_word(at), r.y.v[l] = weight_word(at + 4);
        }
        ++ctx.loads;
        return r;
    }
};
// struct Block { uint16_t d; i16vec4 q[4]; } w[] in scalar layout: 34 bytes a block.
struct BlockQuants {
    vu32 block;
    mmr_emu::i16vec4 operator[](const vu32 &ks) const
    {
        mmr_emu::i16vec4 r;
        for (int l = 0; l < L; ++l) {
            const size_t at = size_t(block.v[l]) * 34 + 2 + size_t(ks.v[l]) * 8;
            r.x.v[l] = int16_t(weight_half(at)), r.y.v[l] = int16_t(weight_half(at + 2));
            r.z.v[l] = int16_t(weight_half(at + 4)), r.w.v[l] = int16_t(weight_half(at + 6));
        }
        ++ctx.loads;
        return r;
    }
};
struct BlockRef {
    vu16 d;
    BlockQuants q;
};
struct BlockBuffer {
    BlockRef operator[](const vu32 &block) const
    {
        BlockRef r;
        for (int l = 0; l < L; ++l)
            r.d.v[l] = weight_half(size_t(block.v[l]) * 34);
        r.q.block = block;
        ++ctx.loads;
        return r;
    }
};
struct InputBuffer {
    mmr_emu::vec4 operator[](const vu32 &i) const
    {
        mmr_emu::vec4 r;
        for (int l = 0; l < L; ++l) {
            const size_t at = size_t(i.v[l]) * 4;
            if (at + 4 > ctx.input_floats)
                fault("activation load", at, ctx.input_floats);
            r.x.v[l] = ctx.input[at], r.y.v[l] = ctx.input[at + 1];
            r.z.v[l] = ctx.input[at + 2], r.w.v[l] = ctx.input[at + 3];
        }
        ++ctx.loads;
        return r;
    }
};
// Sixteen-byte groups of words: the slab and the activation pairs.
inline mmr_emu::uvec4 load_group(const char *what, const u32 *words, size_t size, const vu32 &i)
{
    mmr_emu::uvec4 r;
    for (int l = 0; l < L; ++l) {
        const size_t at = size_t(i.v[l]) * 4;
        if (at + 4 > size)
            fault(what, at, size);
        r.x.v[l] = words[at], r.y.v[l] = words[at + 1], r.z.v[l] = words[at + 2], r.w.v[l] = words[at + 3];
    }
    ++ctx.loads;
    return r;
}
inline void store_group(const char *what, u32 *words, size_t size, bool writable, const vu32 &i, const vu32 &a,
                        const vu32 &b, const vu32 &c, const vu32 &d)
{
    for (int l = 0; l < L; ++l) {
        const size_t at = size_t(i.v[l]) * 4;
        if (!writable || at + 4 > size)
            fault(what, at, writable ? size : 0);
        words[at] = a.v[l], words[at + 1] = b.v[l], words[at + 2] = c.v[l], words[at + 3] = d.v[l];
    }
    ++ctx.stores;
}
struct SlabBuffer {
    mmr_emu::uvec4 operator[](const vu32 &i) const { return load_group("slab load", ctx.slab, ctx.slab_words, i); }
};
struct PairBuffer {
    mmr_emu::uvec4 operator[](const vu32 &i) const
    {
        return load_group("activation pair load", ctx.pairs, ctx.pair_words, i);
    }
};
struct OutputBuffer {
    vf32 operator[](const vu32 &i) const
    {
        vf32 r;
        for (int l = 0; l < L; ++l) {
            if (i.v[l] >= ctx.output_floats)
                fault("result load", i.v[l], ctx.output_floats);
            r.v[l] = ctx.output[i.v[l]];
        }
        ++ctx.loads;
        return r;
    }
};
inline void store4(const SlabBuffer &, const vu32 &i, const vu32 &a, const vu32 &b, const vu32 &c, const vu32 &d)
{
    store_group("slab store", ctx.slab, ctx.slab_words, ctx.slab_writable, i, a, b, c, d);
}
inline void store4(const PairBuffer &, const vu32 &i, const vu32 &a, const vu32 &b, const vu32 &c, const vu32 &d)
{
    store_group("activation pair store", ctx.pairs, ctx.pair_words, ctx.pairs_writable, i, a, b, c, d);
}
inline void store1(const OutputBuffer &, const vu32 &index, const vf32 &value)
{
    for (int l = 0; l < L; ++l) {
        const size_t at = index.v[l];
        if (at >= ctx.output_floats)
            fault("result store", at, ctx.output_floats);
        ctx.output[at] = value.v[l];
        if (ctx.written && ctx.written[at] < 65535)
            ++ctx.written[at];
    }
    ++ctx.stores;
}

inline uint16_t half_bits(_Float16 h)
{
    uint16_t bits;
    memcpy(&bits, &h, sizeof bits);
    return bits;
}
// Two FP32 numbers rounded to FP16 (nearest even), the first in the low half of the word.
inline vu32 pack_halves(const vf32 &a, const vf32 &b)
{
    vu32 r;
    for (int l = 0; l < L; ++l)
        r.v[l] = u32(half_bits(_Float16(a.v[l]))) | (u32(half_bits(_Float16(b.v[l]))) << 16);
    return r;
}
// The Q4_K decode, d scale q - dmin min from the kernel's three FP32 operands. In double the product
// is exact (21 bits) and so is the difference whenever the two terms are within 2^30 of each other,
// which they are in every block a quantizer writes; the one-step form then rounds the exact number
// to FP16.
struct Decoded {
    vf32 rounded;    // through FP32
    double exact[L]; // the difference itself
};
inline Decoded decode(const vf32 &ds, const vf32 &q, const vf32 &dm)
{
    Decoded r;
    for (int l = 0; l < L; ++l) {
        r.rounded.v[l] = std::fma(ds.v[l], q.v[l], dm.v[l]);
        r.exact[l] = double(ds.v[l]) * q.v[l] + dm.v[l];
    }
    return r;
}
inline vu32 pack_halves(const Decoded &a, const Decoded &b)
{
    if (!single_rounding)
        return pack_halves(a.rounded, b.rounded);
    vu32 r;
    for (int l = 0; l < L; ++l)
        r.v[l] = u32(half_bits(_Float16(a.exact[l]))) | (u32(half_bits(_Float16(b.exact[l]))) << 16);
    return r;
}
// The two halves of a word as a lane's pair of an FP16 matrix operand.
inline void pair(mmr_emu::cmat<vf16> &m, const vu32 &word)
{
    for (int l = 0; l < L; ++l) {
        const uint16_t lo = uint16_t(word.v[l]), hi = uint16_t(word.v[l] >> 16);
        memcpy(&m.e[0].v[l], &lo, 2);
        memcpy(&m.e[1].v[l], &hi, 2);
    }
}

inline const HeaderBuffer header;
inline const QuantBuffer q2;
inline const BlockBuffer w;
inline const InputBuffer x;
inline const SlabBuffer slab;
inline const PairBuffer xh;
inline const OutputBuffer y;
} // namespace dqg_emu
#endif // DQG_EMU_H

#ifdef DQG_KERNEL
#ifndef MR
#define MR 4
#endif
#ifndef MC
#define MC 4
#endif
#ifndef XH
#define XH 1
#endif
#ifndef FMT
#define FMT 0
#endif
// The names dqg.comp gives the body, and the GLSL types that are C++ keywords or typedefs.
#define UNI mmr_emu::u32
#define LANE mmr_emu::lane_ids()
#define WG_X dqg_emu::ctx.wg_x
#define WG_Y dqg_emu::ctx.wg_y
#define STORE1(buf, index, value) dqg_emu::store1(buf, index, value)
#define STORE4(buf, index, a, b, c, d) dqg_emu::store4(buf, index, a, b, c, d)
#define DQG_PACK(a, b) dqg_emu::pack_halves(a, b)
#define DQG_PAIR(m, word) dqg_emu::pair(m, word)
#define uint mmr_emu::vu32
#define float mmr_emu::vf32
#define CMA mmr_emu::cmat<mmr_emu::vf16>
#define CMB mmr_emu::cmat<mmr_emu::vf16>
#define CMC mmr_emu::cmat<mmr_emu::vf32>
#define main run
#if FMT == 4
// The decode's FMA keeps its exact value beside the FP32 one for DQG_PACK (see single_rounding).
#define fma(ds, q, dm) dqg_emu::decode(ds, q, dm)
#endif
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wattributes"
namespace dqg_kernel {
namespace DQG_KERNEL {
using mmr_emu::coopMatMulAdd;
using mmr_emu::f16vec4;
using mmr_emu::i16vec4;
using mmr_emu::i8vec4;
using mmr_emu::unpackHalf2x16;
using mmr_emu::uvec2;
using mmr_emu::uvec4;
using mmr_emu::vec2;
using mmr_emu::vec4;
using namespace dqg_emu;
#include "dqg_body.glsl"
} // namespace DQG_KERNEL
} // namespace dqg_kernel
#pragma GCC diagnostic pop
#if FMT == 4
#undef fma
#endif
#undef main
#undef CMC
#undef CMB
#undef CMA
#undef float
#undef uint
#undef DQG_PAIR
#undef DQG_PACK
#undef STORE4
#undef STORE1
#undef WG_Y
#undef WG_X
#undef LANE
#undef UNI
#undef DQG_KERNEL
#undef KIND
#undef FMT
#undef MR
#undef MC
#undef XH
#endif // DQG_KERNEL
