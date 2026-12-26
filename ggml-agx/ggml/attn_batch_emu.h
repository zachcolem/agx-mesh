// SPDX-License-Identifier: MIT
// 128-lane (4-subgroup) CPU emulator for attn_batch.comp. It compiles attn_batch_body.glsl —
// the literal GLSL kernel body — as C++, modeling:
//   - all 128 workgroup lanes in lockstep across 4 subgroups of 32 lanes;
//   - exact IEEE-754 binary16 conversions (round-to-nearest-even, Inf/NaN/subnormals);
//   - exact AGX 8x8 cooperative-matrix lane layout (agx_nir_lower_cmat.c, layout_8);
//   - exact subgroupMin, subgroupBallot, subgroupAny, subgroupShuffleXor per 32-lane subgroup;
//   - bounds-checked views of Q, K, V, M, D, Partial, Gate and threadgroup shared arrays;
//   - workgroup/subgroup uniformity assertions on control-flow conditions.
//
// Usage:
//   #include "attn_batch_emu.h"
//   #define ATTN_BATCH_KERNEL attn128_batch
//   #define BN 16
//   #include "attn_batch_emu.h"  // defines attn_batch_kernel::attn128_batch::run()
// Build with -ffp-contract=off.
#ifndef ATTN_BATCH_EMU_H
#define ATTN_BATCH_EMU_H
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace attn_batch_emu {
constexpr int WG = 128;
constexpr int SG = 32;
using u32 = uint32_t;
using u16 = uint16_t;

[[noreturn]] inline void fail(const char *msg, size_t idx = 0, size_t lim = 0)
{
    std::fprintf(stderr, "attn_batch_emu: %s (idx=%zu lim=%zu)\n", msg, idx, lim);
    std::abort();
}

// Exact IEEE-754 binary16 <-> binary32 conversions (handles NaN, +-Inf, subnormals, RNE).
inline float f16_to_f32(u16 h)
{
    const u32 sign = u32(h & 0x8000u) << 16;
    const u32 exp = (h >> 10) & 0x1fu;
    const u32 mant = h & 0x3ffu;
    u32 f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            u32 m = mant;
            int e = -14;
            while ((m & 0x400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x3ffu;
            f = sign | (u32(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7f800000u | (mant ? (mant << 13) | 0x00400000u : 0u);
    } else {
        f = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

inline u16 f32_to_f16(float x)
{
    u32 u;
    std::memcpy(&u, &x, 4);
    const u16 sign = u16((u >> 16) & 0x8000u);
    const u32 exp = (u >> 23) & 0xffu;
    const u32 mant = u & 0x7fffffu;
    if (exp == 255) {
        if (mant == 0)
            return u16(sign | 0x7c00u);
        u16 q = u16((mant >> 13) | 0x0200u);
        return u16(sign | 0x7c00u | (q ? q : 1u));
    }
    const int e = int(exp) - 127 + 15;
    if (e >= 31)
        return u16(sign | 0x7c00u);
    if (e <= 0) {
        if (e < -10)
            return sign;
        const u32 m = mant | 0x800000u;
        const int shift = 14 - e;
        const u32 half = 1u << (shift - 1);
        const u32 rem = m & ((1u << shift) - 1u);
        u32 r = m >> shift;
        if (rem > half || (rem == half && (r & 1u)))
            ++r;
        return u16(sign | r);
    }
    u32 r = mant >> 13;
    const u32 rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (r & 1u)))
        ++r;
    if (r == 0x400u)
        return u16(sign | (u32(e + 1) << 10));
    return u16(sign | (u32(e) << 10) | r);
}

struct uvec4 {
    u32 x, y, z, w;
};

struct vbool {
    bool v[WG];
    vbool() = default;
    vbool(bool s)
    {
        for (int i = 0; i < WG; ++i)
            v[i] = s;
    }
};
inline vbool operator&&(const vbool &a, const vbool &b)
{
    vbool r;
    for (int i = 0; i < WG; ++i)
        r.v[i] = a.v[i] && b.v[i];
    return r;
}
inline vbool operator||(const vbool &a, const vbool &b)
{
    vbool r;
    for (int i = 0; i < WG; ++i)
        r.v[i] = a.v[i] || b.v[i];
    return r;
}

struct vu32 {
    u32 v[WG];
    vu32() = default;
    vu32(u32 s)
    {
        for (int i = 0; i < WG; ++i)
            v[i] = s;
    }
};

#define AB_UOP(op)                                           \
    inline vu32 operator op(const vu32 &a, const vu32 &b)    \
    {                                                        \
        vu32 r;                                              \
        for (int i = 0; i < WG; ++i)                         \
            r.v[i] = a.v[i] op b.v[i];                       \
        return r;                                            \
    }
AB_UOP(+)
AB_UOP(-)
AB_UOP(*)
AB_UOP(/)
AB_UOP(%)
AB_UOP(&)
AB_UOP(|)
AB_UOP(^)
AB_UOP(>>)
AB_UOP(<<)
#undef AB_UOP

inline vu32 operator~(const vu32 &a)
{
    vu32 r;
    for (int i = 0; i < WG; ++i)
        r.v[i] = ~a.v[i];
    return r;
}
inline vbool operator==(const vu32 &a, const vu32 &b)
{
    vbool r;
    for (int i = 0; i < WG; ++i)
        r.v[i] = a.v[i] == b.v[i];
    return r;
}
inline vbool operator!=(const vu32 &a, const vu32 &b)
{
    vbool r;
    for (int i = 0; i < WG; ++i)
        r.v[i] = a.v[i] != b.v[i];
    return r;
}
inline vbool operator<(const vu32 &a, const vu32 &b)
{
    vbool r;
    for (int i = 0; i < WG; ++i)
        r.v[i] = a.v[i] < b.v[i];
    return r;
}
inline vbool operator>=(const vu32 &a, const vu32 &b)
{
    vbool r;
    for (int i = 0; i < WG; ++i)
        r.v[i] = a.v[i] >= b.v[i];
    return r;
}
inline vu32 min(const vu32 &a, const vu32 &b)
{
    vu32 r;
    for (int i = 0; i < WG; ++i)
        r.v[i] = a.v[i] < b.v[i] ? a.v[i] : b.v[i];
    return r;
}
inline u32 min(u32 a, u32 b) { return a < b ? a : b; }
inline vu32 lane_ids()
{
    vu32 r;
    for (int i = 0; i < WG; ++i)
        r.v[i] = u32(i);
    return r;
}

struct vuvec2 {
    vu32 x, y;
};

struct vf32;
struct vf16 {
    u16 v[WG];
    vf16() = default;
    explicit vf16(float s)
    {
        const u16 h = f32_to_f16(s);
        for (int i = 0; i < WG; ++i)
            v[i] = h;
    }
    explicit vf16(double s) : vf16(float(s)) {}
    explicit vf16(const vf32 &a);
};
struct vf16vec2 {
    vf16 x, y;
};
struct vf16vec4 {
    vf16 x, y, z, w;
};

struct vf32 {
    float v[WG];
    vf32() = default;
    vf32(float s)
    {
        for (int i = 0; i < WG; ++i)
            v[i] = s;
    }
    vf32(double s) : vf32(float(s)) {}
    explicit vf32(const vf16 &a)
    {
        for (int i = 0; i < WG; ++i)
            v[i] = f16_to_f32(a.v[i]);
    }
};

inline vf16::vf16(const vf32 &a)
{
    for (int i = 0; i < WG; ++i)
        v[i] = f32_to_f16(a.v[i]);
}

#define AB_FOP(op)                                           \
    inline vf32 operator op(const vf32 &a, const vf32 &b)    \
    {                                                        \
        vf32 r;                                              \
        for (int i = 0; i < WG; ++i)                         \
            r.v[i] = a.v[i] op b.v[i];                       \
        return r;                                            \
    }
AB_FOP(+)
AB_FOP(-)
AB_FOP(*)
AB_FOP(/)
#undef AB_FOP

inline vf32 operator-(const vf32 &a)
{
    vf32 r;
    for (int i = 0; i < WG; ++i)
        r.v[i] = -a.v[i];
    return r;
}
inline vbool operator==(const vf32 &a, const vf32 &b)
{
    vbool r;
    for (int i = 0; i < WG; ++i)
        r.v[i] = a.v[i] == b.v[i];
    return r;
}
inline vbool operator!=(const vf32 &a, const vf32 &b)
{
    vbool r;
    for (int i = 0; i < WG; ++i)
        r.v[i] = a.v[i] != b.v[i];
    return r;
}
inline vbool operator>(const vf32 &a, const vf32 &b)
{
    vbool r;
    for (int i = 0; i < WG; ++i)
        r.v[i] = a.v[i] > b.v[i];
    return r;
}
inline vf32 max(const vf32 &a, const vf32 &b)
{
    vf32 r;
    for (int i = 0; i < WG; ++i)
        r.v[i] = std::fmax(a.v[i], b.v[i]);
    return r;
}
inline vf32 fma(const vf32 &a, const vf32 &b, const vf32 &c)
{
    vf32 r;
    for (int i = 0; i < WG; ++i)
        r.v[i] = std::fmaf(a.v[i], b.v[i], c.v[i]);
    return r;
}
inline vf32 exp2(const vf32 &a)
{
    vf32 r;
    for (int i = 0; i < WG; ++i)
        r.v[i] = std::exp2f(a.v[i]);
    return r;
}

struct vvec2 {
    vf32 x, y;
};
struct vvec4 {
    vf32 x, y, z, w;
    vvec4() = default;
    vvec4(const vf32 &a, const vf32 &b, const vf32 &c, const vf32 &d) : x(a), y(b), z(c), w(d) {}
    explicit vvec4(const vf16vec4 &a) : x(a.x), y(a.y), z(a.z), w(a.w) {}
};
inline vvec4 operator*(const vvec4 &a, const vf32 &s)
{
    return {a.x * s, a.y * s, a.z * s, a.w * s};
}
inline vvec4 operator*(const vvec4 &a, const vvec4 &b)
{
    return {a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w};
}
inline vvec4 gated_mul(const vvec4 &y, const vvec4 &v)
{
    vvec4 r;
    for (int i = 0; i < WG; ++i) {
        r.x.v[i] = y.x.v[i] * (1.0f / (1.0f + std::exp(-v.x.v[i])));
        r.y.v[i] = y.y.v[i] * (1.0f / (1.0f + std::exp(-v.y.v[i])));
        r.z.v[i] = y.z.v[i] * (1.0f / (1.0f + std::exp(-v.z.v[i])));
        r.w.v[i] = y.w.v[i] * (1.0f / (1.0f + std::exp(-v.w.v[i])));
    }
    return r;
}

inline vvec2 unpackHalf2x16(const vu32 &u)
{
    vvec2 r;
    for (int i = 0; i < WG; ++i) {
        r.x.v[i] = f16_to_f32(u16(u.v[i] & 0xffffu));
        r.y.v[i] = f16_to_f32(u16(u.v[i] >> 16));
    }
    return r;
}

inline vu32 select_v(const vbool &c, u32 a, u32 b)
{
    vu32 r;
    for (int i = 0; i < WG; ++i)
        r.v[i] = c.v[i] ? a : b;
    return r;
}
inline vu32 select_v(const vbool &c, const vu32 &a, const vu32 &b)
{
    vu32 r;
    for (int i = 0; i < WG; ++i)
        r.v[i] = c.v[i] ? a.v[i] : b.v[i];
    return r;
}
inline vf32 select_v(const vbool &c, const vf32 &a, const vf32 &b)
{
    vf32 r;
    for (int i = 0; i < WG; ++i)
        r.v[i] = c.v[i] ? a.v[i] : b.v[i];
    return r;
}
inline vf16 select_v(const vbool &c, const vf16 &a, const vf16 &b)
{
    vf16 r;
    for (int i = 0; i < WG; ++i)
        r.v[i] = c.v[i] ? a.v[i] : b.v[i];
    return r;
}

// Per-subgroup (32-lane) operations
inline vu32 subgroupMin(const vu32 &a)
{
    vu32 r;
    for (int sg = 0; sg < WG; sg += SG) {
        u32 m = a.v[sg];
        for (int l = 1; l < SG; ++l)
            if (a.v[sg + l] < m)
                m = a.v[sg + l];
        for (int l = 0; l < SG; ++l)
            r.v[sg + l] = m;
    }
    return r;
}

inline vu32 subgroupBallotX(const vbool &c)
{
    vu32 r;
    for (int sg = 0; sg < WG; sg += SG) {
        u32 mask = 0;
        for (int l = 0; l < SG; ++l)
            if (c.v[sg + l])
                mask |= (1u << l);
        for (int l = 0; l < SG; ++l)
            r.v[sg + l] = mask;
    }
    return r;
}

// Returns workgroup-uniform bool; asserts all 4 subgroups agree (matching our shader invariant).
inline bool subgroupAny(const vbool &c)
{
    bool first_any = false;
    for (int sg = 0; sg < WG; sg += SG) {
        bool any = false;
        for (int l = 0; l < SG; ++l)
            any = any || c.v[sg + l];
        if (sg == 0)
            first_any = any;
        else if (any != first_any)
            fail("subgroupAny diverged across subgroups");
    }
    return first_any;
}

inline vf32 subgroupShuffleXor(const vf32 &a, u32 mask)
{
    vf32 r;
    for (int sg = 0; sg < WG; sg += SG)
        for (int l = 0; l < SG; ++l)
            r.v[sg + l] = a.v[sg + (l ^ int(mask))];
    return r;
}

// AGX 8x8 FP32 cooperative matrix fragment (2 floats per lane per 32-lane subgroup).
struct cmat {
    vf32 e[2];
    cmat() = default;
    explicit cmat(float s) : e{vf32(s), vf32(s)} {}
    vf32 &operator[](int i) { return e[i]; }
    const vf32 &operator[](int i) const { return e[i]; }
};

inline cmat coopMatMulAdd(const cmat &a, const cmat &b, const cmat &c)
{
    cmat out;
    for (int sg = 0; sg < WG; sg += SG) {
        float A[8][8], B[8][8], C[8][8];
        for (int l = 0; l < SG; ++l) {
            const int r = ((l >> 1) & 3) | ((l >> 2) & 4);
            const int col = ((l & 1) << 1) | ((l >> 1) & 4);
            A[r][col] = a.e[0].v[sg + l];
            A[r][col + 1] = a.e[1].v[sg + l];
            B[r][col] = b.e[0].v[sg + l];
            B[r][col + 1] = b.e[1].v[sg + l];
            C[r][col] = c.e[0].v[sg + l];
            C[r][col + 1] = c.e[1].v[sg + l];
        }
        for (int r = 0; r < 8; ++r)
            for (int col = 0; col < 8; ++col) {
                float acc = C[r][col];
                for (int k = 0; k < 8; ++k)
                    acc = std::fmaf(A[r][k], B[k][col], acc);
                C[r][col] = acc;
            }
        for (int l = 0; l < SG; ++l) {
            const int r = ((l >> 1) & 3) | ((l >> 2) & 4);
            const int col = ((l & 1) << 1) | ((l >> 1) & 4);
            out.e[0].v[sg + l] = C[r][col];
            out.e[1].v[sg + l] = C[r][col + 1];
        }
    }
    return out;
}

// Bounds-checked host buffer views.
struct QBuf {
    const float *ptr = nullptr;
    size_t n_vec4 = 0;
    vvec4 operator[](const vu32 &idx) const
    {
        vvec4 r;
        for (int i = 0; i < WG; ++i) {
            if (idx.v[i] >= n_vec4)
                fail("Q read OOB", idx.v[i], n_vec4);
            const float *p = ptr + size_t(idx.v[i]) * 4;
            r.x.v[i] = p[0]; r.y.v[i] = p[1]; r.z.v[i] = p[2]; r.w.v[i] = p[3];
        }
        return r;
    }
};
struct KBuf {
    const u16 *ptr = nullptr;
    size_t n_f16vec4 = 0;
    vf16vec4 operator[](const vu32 &idx) const
    {
        vf16vec4 r;
        for (int i = 0; i < WG; ++i) {
            if (idx.v[i] >= n_f16vec4)
                fail("K read OOB", idx.v[i], n_f16vec4);
            const u16 *p = ptr + size_t(idx.v[i]) * 4;
            r.x.v[i] = p[0]; r.y.v[i] = p[1]; r.z.v[i] = p[2]; r.w.v[i] = p[3];
        }
        return r;
    }
};
struct VBuf {
    const u16 *ptr = nullptr;
    size_t n_uvec2 = 0;
    vuvec2 operator[](const vu32 &idx) const
    {
        vuvec2 r;
        for (int i = 0; i < WG; ++i) {
            if (idx.v[i] >= n_uvec2)
                fail("V read OOB", idx.v[i], n_uvec2);
            const u16 *p = ptr + size_t(idx.v[i]) * 4;
            r.x.v[i] = u32(p[0]) | (u32(p[1]) << 16);
            r.y.v[i] = u32(p[2]) | (u32(p[3]) << 16);
        }
        return r;
    }
};
struct MBuf {
    const u16 *ptr = nullptr;
    size_t n_f16 = 0;
    vf16 operator[](const vu32 &idx) const
    {
        vf16 r;
        for (int i = 0; i < WG; ++i) {
            if (idx.v[i] >= n_f16)
                fail("M read OOB", idx.v[i], n_f16);
            r.v[i] = ptr[idx.v[i]];
        }
        return r;
    }
};

struct State {
    uvec4 qn, qs, kn, ks, vs, mn;
    float scale;
    u32 masked, parts;
    u32 wg_x, wg_y, wg_z;
    QBuf q;
    KBuf k;
    VBuf v;
    MBuf mask;
    QBuf gate;
    float *d = nullptr;
    size_t d_vec4 = 0;
    float *temp = nullptr;
    size_t temp_f32 = 0;
    float sh_s[2][2][256];
    u32 sh_out[8];
    u32 sh_rng[8];
};
inline State st;

inline void store_sh_out(const vbool &cond, const vu32 &idx, const vu32 &val)
{
    for (int i = 0; i < WG; ++i)
        if (cond.v[i]) {
            if (idx.v[i] >= 8)
                fail("sh_out OOB", idx.v[i], 8);
            st.sh_out[idx.v[i]] = val.v[i];
        }
}
inline void store_sh_rng(const vbool &cond, const vu32 &idx, const vu32 &val)
{
    for (int i = 0; i < WG; ++i)
        if (cond.v[i]) {
            if (idx.v[i] >= 8)
                fail("sh_rng OOB", idx.v[i], 8);
            st.sh_rng[idx.v[i]] = val.v[i];
        }
}
inline vu32 load_sh_out(const vu32 &idx)
{
    vu32 r;
    for (int i = 0; i < WG; ++i) {
        if (idx.v[i] >= 8)
            fail("sh_out read OOB", idx.v[i], 8);
        r.v[i] = st.sh_out[idx.v[i]];
    }
    return r;
}
inline void store_sh_s(u32 buf, u32 nb, const vu32 &idx, const vf32 &val)
{
    for (int i = 0; i < WG; ++i) {
        if (buf >= 2 || nb >= 2 || idx.v[i] >= 256)
            fail("sh_s write OOB", idx.v[i], 256);
        st.sh_s[buf][nb][idx.v[i]] = val.v[i];
    }
}
inline vf32 load_sh_s(u32 buf, u32 nb, const vu32 &idx)
{
    vf32 r;
    for (int i = 0; i < WG; ++i) {
        if (buf >= 2 || nb >= 2 || idx.v[i] >= 256)
            fail("sh_s read OOB", idx.v[i], 256);
        r.v[i] = st.sh_s[buf][nb][idx.v[i]];
    }
    return r;
}
inline void store_d(const vbool &cond, const vu32 &idx, const vvec4 &val)
{
    for (int i = 0; i < WG; ++i)
        if (cond.v[i]) {
            if (idx.v[i] >= st.d_vec4)
                fail("D write OOB", idx.v[i], st.d_vec4);
            float *p = st.d + size_t(idx.v[i]) * 4;
            p[0] = val.x.v[i]; p[1] = val.y.v[i]; p[2] = val.z.v[i]; p[3] = val.w.v[i];
        }
}
inline void store_temp(const vbool &cond, const vu32 &idx, const vf32 &val)
{
    for (int i = 0; i < WG; ++i)
        if (cond.v[i]) {
            if (idx.v[i] >= st.temp_f32)
                fail("Partial write OOB", idx.v[i], st.temp_f32);
            st.temp[idx.v[i]] = val.v[i];
        }
}

// Exact CPU mirror of attention.comp MERGE=1 (merge128 / merge128_g).
inline void run_merge128(const float *temp, float *d, const float *gate, u32 rows, u32 parts)
{
    constexpr u32 H = 128;
    for (u32 row = 0; row < rows; ++row) {
        float peak = -INFINITY;
        float sum = 0.0f;
        float acc[H] = {};
        for (u32 i = 0; i < parts; ++i) {
            const float *p = temp + size_t(row * parts + i) * (H + 2);
            const float z = p[H + 1];
            if (z == 0.0f)
                continue;
            const float mx = p[H];
            const float m = std::fmax(peak, mx);
            const float old = std::exp(peak - m);
            const float w = std::exp(mx - m);
            sum = sum * old + w * z;
            for (u32 j = 0; j < H; ++j)
                acc[j] = acc[j] * old + w * p[j];
            peak = m;
        }
        float *out = d + size_t(row) * H;
        for (u32 j = 0; j < H; ++j) {
            float y = sum > 0.0f ? acc[j] / sum : 0.0f;
            if (gate) {
                const float g = 1.0f / (1.0f + std::exp(-gate[size_t(row) * H + j]));
                y *= g;
            }
            out[j] = y;
        }
    }
}
} // namespace attn_batch_emu
#endif

#ifdef ATTN_BATCH_KERNEL
#define NBLK (BN / 8)
#if BN == 16
#define BN_SHIFT 4u
#elif BN == 8
#define BN_SHIFT 3u
#else
#error unsupported BN
#endif

namespace attn_batch_kernel {
namespace ATTN_BATCH_KERNEL {
using namespace attn_batch_emu;
using uint = vu32;
using vec2 = vvec2;
using vec4 = vvec4;
using uvec2 = vuvec2;
using float16_t = vf16;
using f16vec2 = vf16vec2;
using f16vec4 = vf16vec4;
using CMA = cmat;
using CMB = cmat;
using CMC = cmat;

struct ShOutProxy {
    vu32 operator[](const vu32 &idx) const { return load_sh_out(idx); }
};

#define UNI u32
#define UNIF float
#define float vf32
#define bool vbool
#define LID lane_ids()
#define WG_X st.wg_x
#define WG_Y st.wg_y
#define WG_Z st.wg_z
#define qn st.qn
#define qs st.qs
#define kn st.kn
#define ks st.ks
#define vs st.vs
#define mn st.mn
#define scale st.scale
#define masked st.masked
#define parts st.parts
#define q st.q
#define k st.k
#define v st.v
#define mask st.mask
#define gate st.gate
#define sh_rng st.sh_rng
#define sh_out ShOutProxy{}
#define SEL(cond, a, b) select_v((cond), (a), (b))
#define F16(x) vf16(x)
#define TO_F32(x) vf32(x)
#define TO_VEC4(x) vvec4(x)
#define GATED_MUL(y, v) gated_mul((y), (v))
#define STORE_SH_OUT(cond, idx, val) store_sh_out((cond), (idx), (val))
#define STORE_SH_RNG(cond, idx, val) store_sh_rng((cond), (idx), (val))
#define STORE_SH_S(buf, nb, idx, val) store_sh_s((buf), (nb), (idx), (val))
#define LOAD_SH_S(buf, nb, idx) load_sh_s((buf), (nb), (idx))
#define STORE_D(cond, idx, val) store_d((cond), (idx), (val))
#define STORE_TEMP(cond, idx, val) store_temp((cond), (idx), (val))
#define BALLOT_X(cond) subgroupBallotX(cond)
#define WG_BARRIER() ((void)0)
#define unroll
#define dont_unroll
#define main run

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wattributes"
#include "attn_batch_body.glsl"
#pragma GCC diagnostic pop

#undef main
#undef dont_unroll
#undef unroll
#undef WG_BARRIER
#undef BALLOT_X
#undef STORE_TEMP
#undef STORE_D
#undef LOAD_SH_S
#undef STORE_SH_S
#undef STORE_SH_RNG
#undef STORE_SH_OUT
#undef GATED_MUL
#undef TO_VEC4
#undef TO_F32
#undef F16
#undef SEL
#undef sh_out
#undef sh_rng
#undef gate
#undef mask
#undef v
#undef k
#undef q
#undef parts
#undef masked
#undef scale
#undef mn
#undef vs
#undef ks
#undef kn
#undef qs
#undef qn
#undef WG_Z
#undef WG_Y
#undef WG_X
#undef LID
#undef bool
#undef float
#undef UNIF
#undef UNI
} // namespace ATTN_BATCH_KERNEL
} // namespace attn_batch_kernel

#undef BN_SHIFT
#undef NBLK
#undef ATTN_BATCH_KERNEL
#undef BN
#ifdef SPLIT
#undef SPLIT
#endif
#ifdef GATE
#undef GATE
#endif
#endif
