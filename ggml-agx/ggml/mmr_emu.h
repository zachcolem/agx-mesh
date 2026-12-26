// SPDX-License-Identifier: MIT
// CPU lane emulator for the register-fed matrix-unit kernels (mmr.comp). It compiles mmr_body.glsl,
// the text the GPU kernels are built from, as C++: every per-lane value is an array of 32 lanes, the
// buffers are bounds-checked views of host memory, and coopMatMulAdd gathers its 8x8 operands from
// the lanes with the layout the AGX compiler uses (agx_nir_lower_cmat.c, layout_8). A kernel that
// indexes a lane, a block or a column wrongly therefore computes wrong numbers here too.
//
// What it does not model: the order in which the matrix unit adds its eight products per element
// (taken as k = 0..7, each fused), and timing.
//
// Use. Include once for the support code, then once per kernel variant:
//     #include "mmr_emu.h"
//     #define MMR_KERNEL q4k_f32_16x8
//     #define FMT 4
//     #define MR 2
//     #define MC 1
//     #define PREC 0
//     #include "mmr_emu.h"        // defines void mmr_kernel::q4k_f32_16x8::run()
// FMT 40 is Q4_0. #define GU 1 before the include makes the fused gate, up and SwiGLU form, which
// reads its second matrix from ctx.weights_up.
// Set mmr_emu::p and mmr_emu::ctx, then call run() once per workgroup. Build with -ffp-contract=off.
#ifndef MMR_EMU_H
#define MMR_EMU_H
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace mmr_emu {
constexpr int L = 32;
typedef uint32_t u32;

struct vbool {
    bool v[L];
};
struct vu16;
struct vf16;
struct vu32 {
    u32 v[L];
    vu32() = default;
    vu32(u32 s)
    {
        for (int l = 0; l < L; ++l)
            v[l] = s;
    }
    explicit vu32(const vu16 &a);
    vu32 &operator+=(const vu32 &a)
    {
        for (int l = 0; l < L; ++l)
            v[l] += a.v[l];
        return *this;
    }
};
#define MMR_EMU_OP(op)                                  \
    inline vu32 operator op(const vu32 &a, const vu32 &b) \
    {                                                   \
        vu32 r;                                         \
        for (int l = 0; l < L; ++l)                     \
            r.v[l] = a.v[l] op b.v[l];                  \
        return r;                                       \
    }
MMR_EMU_OP(+)
MMR_EMU_OP(-)
MMR_EMU_OP(*)
MMR_EMU_OP(&)
MMR_EMU_OP(|)
MMR_EMU_OP(^)
#undef MMR_EMU_OP
// Shift counts are the same in every lane.
inline vu32 operator>>(const vu32 &a, u32 s)
{
    vu32 r;
    for (int l = 0; l < L; ++l)
        r.v[l] = a.v[l] >> s;
    return r;
}
inline vu32 operator<<(const vu32 &a, u32 s)
{
    vu32 r;
    for (int l = 0; l < L; ++l)
        r.v[l] = a.v[l] << s;
    return r;
}
inline vbool operator<(const vu32 &a, const vu32 &b)
{
    vbool r;
    for (int l = 0; l < L; ++l)
        r.v[l] = a.v[l] < b.v[l];
    return r;
}
inline vu32 min(const vu32 &a, const vu32 &b)
{
    vu32 r;
    for (int l = 0; l < L; ++l)
        r.v[l] = a.v[l] < b.v[l] ? a.v[l] : b.v[l];
    return r;
}
inline vu32 lane_ids()
{
    vu32 r;
    for (int l = 0; l < L; ++l)
        r.v[l] = l;
    return r;
}

struct vu16 {
    uint16_t v[L];
    vu16() = default;
    explicit vu16(const vu32 &a)
    {
        for (int l = 0; l < L; ++l)
            v[l] = uint16_t(a.v[l]);
    }
};
inline vu32::vu32(const vu16 &a)
{
    for (int l = 0; l < L; ++l)
        v[l] = a.v[l];
}
struct vi16 {
    int16_t v[L];
};
struct vi8 {
    int8_t v[L];
};

struct vf32 {
    float v[L];
    vf32() = default;
    vf32(float s)
    {
        for (int l = 0; l < L; ++l)
            v[l] = s;
    }
    explicit vf32(const vf16 &a);
    explicit vf32(const vi8 &a)
    {
        for (int l = 0; l < L; ++l)
            v[l] = a.v[l];
    }
};
#define MMR_EMU_OP(op)                                  \
    inline vf32 operator op(const vf32 &a, const vf32 &b) \
    {                                                   \
        vf32 r;                                         \
        for (int l = 0; l < L; ++l)                     \
            r.v[l] = a.v[l] op b.v[l];                  \
        return r;                                       \
    }
MMR_EMU_OP(+)
MMR_EMU_OP(-)
MMR_EMU_OP(*)
#undef MMR_EMU_OP
inline vf32 operator-(const vf32 &a)
{
    vf32 r;
    for (int l = 0; l < L; ++l)
        r.v[l] = -a.v[l];
    return r;
}
inline vf32 operator/(const vf32 &a, const vf32 &b)
{
    vf32 r;
    for (int l = 0; l < L; ++l)
        r.v[l] = a.v[l] / b.v[l];
    return r;
}
// The GPU's exp is its own approximation; this is the host's. SwiGLU results agree to rounding only.
inline vf32 exp(const vf32 &a)
{
    vf32 r;
    for (int l = 0; l < L; ++l)
        r.v[l] = std::exp(a.v[l]);
    return r;
}
inline vf32 fma(const vf32 &a, const vf32 &b, const vf32 &c)
{
    vf32 r;
    for (int l = 0; l < L; ++l)
        r.v[l] = std::fma(a.v[l], b.v[l], c.v[l]);
    return r;
}

// IEEE binary16 with round to nearest even on the way in, as the GPU's conversions do.
struct vf16 {
    _Float16 v[L];
    vf16() = default;
    explicit vf16(double s)
    {
        for (int l = 0; l < L; ++l)
            v[l] = _Float16(s);
    }
    explicit vf16(const vf32 &a)
    {
        for (int l = 0; l < L; ++l)
            v[l] = _Float16(a.v[l]);
    }
    explicit vf16(const vu16 &a)
    {
        for (int l = 0; l < L; ++l)
            v[l] = _Float16(a.v[l]);
    }
    explicit vf16(const vi8 &a)
    {
        for (int l = 0; l < L; ++l)
            v[l] = _Float16(a.v[l]);
    }
};
inline vf32::vf32(const vf16 &a)
{
    for (int l = 0; l < L; ++l)
        v[l] = float(a.v[l]);
}

struct vec2 {
    vf32 x, y;
};
struct f16vec4;
struct i8vec4;
struct vec4 {
    vf32 x, y, z, w;
    vec4() = default;
    explicit vec4(const f16vec4 &a);
    explicit vec4(const i8vec4 &a);
};
inline vec4 operator-(const vec4 &a, const vec4 &b)
{
    vec4 r;
    r.x = a.x - b.x, r.y = a.y - b.y, r.z = a.z - b.z, r.w = a.w - b.w;
    return r;
}
inline vec4 operator*(const vec4 &a, float s)
{
    vec4 r;
    r.x = a.x * s, r.y = a.y * s, r.z = a.z * s, r.w = a.w * s;
    return r;
}
struct uvec2 {
    vu32 x, y;
};
struct u16vec2 {
    vu16 x, y;
    u16vec2(const vu16 &a, const vu16 &b) : x(a), y(b) {}
};
struct u16vec4 {
    vu16 x, y, z, w;
};
// Two halfwords as one word, the first in the low half.
inline vu32 pack32(const u16vec2 &a)
{
    vu32 r;
    for (int l = 0; l < L; ++l)
        r.v[l] = u32(a.x.v[l]) | (u32(a.y.v[l]) << 16);
    return r;
}
struct uvec4 {
    vu32 x, y, z, w;
};
struct i16vec4 {
    vi16 x, y, z, w;
};
inline vi16 operator>>(const vi16 &a, int s)
{
    vi16 r;
    for (int l = 0; l < L; ++l)
        r.v[l] = int16_t(a.v[l] >> s);
    return r;
}
inline i16vec4 operator>>(const i16vec4 &a, int s)
{
    return {a.x >> s, a.y >> s, a.z >> s, a.w >> s};
}
inline vi8 low_byte(const vi16 &a)
{
    vi8 r;
    for (int l = 0; l < L; ++l)
        r.v[l] = int8_t(a.v[l]);
    return r;
}
struct i8vec4 {
    vi8 x, y, z, w;
    explicit i8vec4(const i16vec4 &a) : x(low_byte(a.x)), y(low_byte(a.y)), z(low_byte(a.z)), w(low_byte(a.w)) {}
};
struct f16vec4 {
    vf16 x, y, z, w;
    explicit f16vec4(const vec4 &a) : x(a.x), y(a.y), z(a.z), w(a.w) {}
    explicit f16vec4(const i8vec4 &a) : x(a.x), y(a.y), z(a.z), w(a.w) {}
};
inline vec4::vec4(const f16vec4 &a) : x(a.x), y(a.y), z(a.z), w(a.w) {}
// FP16 addition, rounded to FP16.
inline vf16 operator+(const vf16 &a, const vf16 &b)
{
    vf16 r;
    for (int l = 0; l < L; ++l)
        r.v[l] = _Float16(a.v[l] + b.v[l]);
    return r;
}
inline f16vec4 operator+(f16vec4 a, const vf16 &b)
{
    a.x = a.x + b, a.y = a.y + b, a.z = a.z + b, a.w = a.w + b;
    return a;
}
inline vec4::vec4(const i8vec4 &a) : x(a.x), y(a.y), z(a.z), w(a.w) {}

inline float half_bits_to_float(uint16_t bits)
{
    _Float16 h;
    memcpy(&h, &bits, sizeof h);
    return float(h);
}
inline vec2 unpackHalf2x16(const vu32 &a)
{
    vec2 r;
    for (int l = 0; l < L; ++l) {
        r.x.v[l] = half_bits_to_float(uint16_t(a.v[l]));
        r.y.v[l] = half_bits_to_float(uint16_t(a.v[l] >> 16));
    }
    return r;
}

// One lane's share of an 8x8 matrix: elements (row, col) and (row, col + 1) of the layout below.
template <class T> struct cmat {
    T e[2];
    cmat() = default;
    explicit cmat(double s) : e{T(float(s)), T(float(s))} {}
    T &operator[](int i) { return e[i]; }
    const T &operator[](int i) const { return e[i]; }
};
template <> inline cmat<vf16>::cmat(double s) : e{vf16(s), vf16(s)} {}
// Lane holding elements (row, 2 pair) and (row, 2 pair + 1).
inline int lane_of(int row, int pair)
{
    return (pair & 1) | ((row & 3) << 1) | ((pair >> 1) << 3) | ((row >> 2) << 4);
}
inline float lane_value(const vf32 &a, int l)
{
    return a.v[l];
}
inline float lane_value(const vf16 &a, int l)
{
    return float(a.v[l]);
}
inline unsigned long long matrix_products;
template <class T> inline cmat<vf32> coopMatMulAdd(const cmat<T> &a, const cmat<T> &b, const cmat<vf32> &c)
{
    float ma[8][8], mb[8][8];
    for (int i = 0; i < 8; ++i)
        for (int j = 0; j < 8; ++j) {
            const int l = lane_of(i, j >> 1);
            ma[i][j] = lane_value(a.e[j & 1], l);
            mb[i][j] = lane_value(b.e[j & 1], l);
        }
    cmat<vf32> r;
    for (int i = 0; i < 8; ++i)
        for (int j = 0; j < 8; ++j) {
            const int l = lane_of(i, j >> 1);
            float sum = c.e[j & 1].v[l];
            for (int k = 0; k < 8; ++k)
                sum = std::fma(ma[i][k], mb[k][j], sum);
            r.e[j & 1].v[l] = sum;
        }
    ++matrix_products;
    return r;
}

// The push block of mmr.comp, from the same member list (20 words).
struct Push {
#define uint u32
#include "mmr_push.glsl"
#undef uint
};
struct Context {
    const uint8_t *weights = nullptr;
    size_t weight_bytes = 0;
    const uint8_t *weights_up = nullptr; // binding 3 of the fused kernels
    size_t weight_up_bytes = 0;
    const float *input = nullptr;
    size_t input_floats = 0;
    float *output = nullptr;
    uint8_t *written = nullptr; // one count per output element
    size_t output_floats = 0;
    u32 wg_x = 0, wg_y = 0;
    unsigned long long loads = 0, stores = 0;
};
inline Push p;
inline Context ctx;

[[noreturn]] inline void fault(const char *what, size_t at, size_t size)
{
    fprintf(stderr, "mmr_emu: %s out of bounds: offset %zu of %zu (workgroup %u, %u)\n", what, at, size, ctx.wg_x,
            ctx.wg_y);
    exit(1);
}
// `up` selects binding 3, the second matrix of a fused kernel.
inline u32 weight_word(size_t at, bool up = false)
{
    const size_t size = up ? ctx.weight_up_bytes : ctx.weight_bytes;
    if (at + 4 > size)
        fault(up ? "up weight load" : "weight load", at, size);
    u32 v;
    memcpy(&v, (up ? ctx.weights_up : ctx.weights) + at, 4);
    return v;
}
inline uint16_t weight_half(size_t at, bool up = false)
{
    const size_t size = up ? ctx.weight_up_bytes : ctx.weight_bytes;
    if (at + 2 > size)
        fault(up ? "up weight load" : "weight load", at, size);
    uint16_t v;
    memcpy(&v, (up ? ctx.weights_up : ctx.weights) + at, 2);
    return v;
}
// uvec4 header[] and uvec2 q2[] over the Q4_K weights.
struct HeaderBuffer {
    bool up;
    uvec4 operator[](const vu32 &i) const
    {
        uvec4 r;
        for (int l = 0; l < L; ++l) {
            const size_t at = size_t(i.v[l]) * 16;
            r.x.v[l] = weight_word(at, up), r.y.v[l] = weight_word(at + 4, up);
            r.z.v[l] = weight_word(at + 8, up), r.w.v[l] = weight_word(at + 12, up);
        }
        ++ctx.loads;
        return r;
    }
};
struct QuantBuffer {
    bool up;
    uvec2 operator[](const vu32 &i) const
    {
        uvec2 r;
        for (int l = 0; l < L; ++l) {
            const size_t at = size_t(i.v[l]) * 8;
            r.x.v[l] = weight_word(at, up), r.y.v[l] = weight_word(at + 4, up);
        }
        ++ctx.loads;
        return r;
    }
};
// struct Block40 { uint16_t d; u16vec4 q[2]; } w40[] in scalar layout: 18 bytes a block.
struct Block40Quants {
    bool up;
    vu32 block;
    u16vec4 operator[](const vu32 &group) const
    {
        u16vec4 r;
        for (int l = 0; l < L; ++l) {
            const size_t at = size_t(block.v[l]) * 18 + 2 + size_t(group.v[l]) * 8;
            r.x.v[l] = weight_half(at, up), r.y.v[l] = weight_half(at + 2, up);
            r.z.v[l] = weight_half(at + 4, up), r.w.v[l] = weight_half(at + 6, up);
        }
        ++ctx.loads;
        return r;
    }
};
// The scale is loaded when it is read, so a kernel that takes only .q pays one load.
struct Block40Scale {
    bool up;
    vu32 block;
    operator vu16() const
    {
        vu16 r;
        for (int l = 0; l < L; ++l)
            r.v[l] = weight_half(size_t(block.v[l]) * 18, up);
        ++ctx.loads;
        return r;
    }
};
struct Block40Ref {
    Block40Scale d;
    Block40Quants q;
};
struct Block40Buffer {
    bool up;
    Block40Ref operator[](const vu32 &block) const { return {{up, block}, {up, block}}; }
};
// struct Block { uint16_t d; i16vec4 q[4]; } w[] in scalar layout: 34 bytes a block.
struct BlockQuants {
    vu32 block;
    i16vec4 operator[](const vu32 &ks) const
    {
        i16vec4 r;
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
    vec4 operator[](const vu32 &i) const
    {
        vec4 r;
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
struct OutputBuffer {};
inline void store(const vbool &keep, const OutputBuffer &, const vu32 &index, const vf32 &value)
{
    for (int l = 0; l < L; ++l)
        if (keep.v[l]) {
            const size_t at = index.v[l];
            if (at >= ctx.output_floats)
                fault("result store", at, ctx.output_floats);
            ctx.output[at] = value.v[l];
            if (ctx.written && ctx.written[at] < 255)
                ++ctx.written[at];
        }
    ++ctx.stores;
}
inline const HeaderBuffer header{false}, header_up{true};
inline const QuantBuffer q2{false}, q2_up{true};
inline const Block40Buffer w40{false}, w40_up{true};
inline const BlockBuffer w;
inline const InputBuffer x;
inline const OutputBuffer y;
} // namespace mmr_emu
#endif // MMR_EMU_H

#ifdef MMR_KERNEL
#ifndef GU
#define GU 0
#endif
#if GU
#define MRT (2 * MR)
#else
#define MRT MR
#endif
// The names mmr.comp gives the body, and the GLSL types that are C++ keywords or typedefs.
#define UNI mmr_emu::u32
#define LANE mmr_emu::lane_ids()
#define WG_X mmr_emu::ctx.wg_x
#define WG_Y mmr_emu::ctx.wg_y
#define STORE_IF(cond, buf, index, value) mmr_emu::store(cond, buf, index, value)
#define uint mmr_emu::vu32
#define uint16_t mmr_emu::vu16
#define float mmr_emu::vf32
#if PREC == 0
#define OPT mmr_emu::vf32
#define OPT4 mmr_emu::vec4
#else
#define OPT mmr_emu::vf16
#define OPT4 mmr_emu::f16vec4
#endif
#define CMA mmr_emu::cmat<OPT>
#define CMB mmr_emu::cmat<OPT>
#define CMC mmr_emu::cmat<mmr_emu::vf32>
#define main run
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wattributes"
namespace mmr_kernel {
namespace MMR_KERNEL {
using namespace mmr_emu;
#include "mmr_body.glsl"
} // namespace MMR_KERNEL
} // namespace mmr_kernel
#pragma GCC diagnostic pop
#undef main
#undef CMC
#undef CMB
#undef CMA
#undef OPT4
#undef OPT
#undef float
#undef uint16_t
#undef uint
#undef STORE_IF
#undef WG_Y
#undef WG_X
#undef LANE
#undef UNI
#undef MMR_KERNEL
#undef FMT
#undef MR
#undef MC
#undef PREC
#undef GU
#undef MRT
#endif // MMR_KERNEL
