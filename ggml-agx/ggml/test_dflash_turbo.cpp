// SPDX-License-Identifier: MIT
// Offline CPU numerical & dispatch verification for GGML_AGX_DFLASH_TURBO=1.
// Verifies:
//   1. Shader-exact CPU emulation vs double-precision reference for all 11 new kernels:
//      copy_ii, copy_if, pad_f32, mm_f32_batched, dflash2_conv, dflash2_conv_prep,
//      dflash2_conv_apply (with & without skip), dflash_norm_rope_norm, dflash_norm_rope_neox,
//      post_add_rms_mul_b, mv_q40_fast_r4 (including real Q4_0 weights from the DFlash2 GGUF if present).
//   2. mmr_plan::choose with turbo=false vs turbo=true on calibrated G13S shapes.
//   3. Plan::node & dflash_turbo_fuse dispatch behavior with GGML_AGX_DFLASH_TURBO unset vs =1.
//
// The device is an M1 Pro. With --other-chip (and GGML_AGX_DFLASH_TURBO=1) it is one of the opt-in chips
// that load the same pack: the switch reads as unset, for supports_op as for the planner.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "ggml-cpu.h"

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#include "backend.cpp"
#pragma GCC diagnostic pop

[[noreturn]] static int reached(const char *fn)
{
    fprintf(stderr, "unexpected device call: %s\n", fn);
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
int ba_prepare_scratch(ba_device *) { reached("ba_prepare_scratch"); }
int ba_free(ba_device *, void *, uint64_t, size_t, uint32_t) { reached("ba_free"); }
int ba_drain(ba_device *) { reached("ba_drain"); }
int ba_queue_many(ba_device *, const ba_span *, unsigned) { reached("ba_queue_many"); }
// GGML_AGX_DEQUANT_GEMM allocates its scratch while planning; none of its kernels is in this test's list.
void *ba_alloc(ba_device *, uint64_t, size_t, uint32_t *) { reached("ba_alloc"); }
}

namespace {

static float rel_l2(const std::vector<float> &a, const std::vector<float> &b)
{
    assert(a.size() == b.size());
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = double(a[i]) - double(b[i]);
        num += d * d;
        den += double(b[i]) * double(b[i]);
    }
    return den > 0.0 ? float(std::sqrt(num / den)) : float(std::sqrt(num));
}

static float max_abs(const std::vector<float> &a, const std::vector<float> &b)
{
    assert(a.size() == b.size());
    float m = 0.f;
    for (size_t i = 0; i < a.size(); ++i)
        m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}

static float f16_to_f32(uint16_t h)
{
    const uint32_t sign = uint32_t(h >> 15) << 31;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 1;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x3FFu;
            f = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &f, 4);
    return out;
}

static uint16_t f32_to_f16(float x)
{
    uint32_t u;
    memcpy(&u, &x, 4);
    const uint16_t sign = uint16_t((u >> 16) & 0x8000u);
    int exp = int((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp <= 0)
        return sign;
    if (exp >= 31)
        return uint16_t(sign | 0x7C00u);
    return uint16_t(sign | (uint32_t(exp) << 10) | (mant >> 13));
}

// ---- 1. Test copy_ii, copy_if, pad_f32 (exact shader semantics of tensor.comp) ----
static void test_tensor_ops()
{
    // copy_ii: non-contiguous view [16, 7, 2, 1] inside [16, 16, 2, 1]
    {
        std::vector<uint32_t> src(16 * 16 * 2);
        for (size_t i = 0; i < src.size(); ++i)
            src[i] = uint32_t(0x80000000u ^ (i * 2654435761u));
        const uint32_t an[4] = {16, 7, 2, 1};
        const uint32_t as[4] = {1, 16, 256, 512};
        const uint32_t dn[4] = {16, 7, 2, 1};
        const uint32_t ds[4] = {1, 16, 112, 224};
        const uint32_t count = 16 * 7 * 2;
        std::vector<uint32_t> dst(count, 0), ref(count, 0);
        for (uint32_t tid = 0; tid < count; ++tid) {
            uint32_t t = tid;
            uint32_t rx = t % dn[0]; t /= dn[0];
            uint32_t ry = t % dn[1]; t /= dn[1];
            uint32_t rz = t % dn[2]; uint32_t rw = t / dn[2];
            uint32_t di = rx * ds[0] + ry * ds[1] + rz * ds[2] + rw * ds[3];
            uint32_t u = tid;
            uint32_t ax = u % an[0]; u /= an[0];
            uint32_t ay = u % an[1]; u /= an[1];
            uint32_t az = u % an[2]; uint32_t aw = u / an[2];
            uint32_t ai = ax * as[0] + ay * as[1] + az * as[2] + aw * as[3];
            dst[di] = src[ai];
            ref[di] = src[ax + ay * 16 + az * 256];
        }
        assert(dst == ref);
    }
    // copy_if: signed I32 -> F32
    {
        std::vector<int32_t> src = {0, 1, -1, 42, -9999, 202047, 16777215, -16777215};
        std::vector<float> dst(src.size()), ref(src.size());
        for (size_t i = 0; i < src.size(); ++i) {
            dst[i] = float(src[i]);
            ref[i] = static_cast<float>(src[i]);
        }
        assert(dst == ref);
    }
    // pad_f32: (a) dim-0 right pad rp0=6384 [272, 14] -> [6656, 14]; (b) 3D lp1=1 [64, 7, 3] -> [64, 8, 3]
    {
        const uint32_t H0 = 272, H1 = 6656, T = 14;
        std::vector<float> src(H0 * T), dst(H1 * T, -1.f), ref(H1 * T, 0.f);
        for (size_t i = 0; i < src.size(); ++i)
            src[i] = float(i) * 0.25f - 10.f;
        for (uint32_t t = 0; t < T; ++t)
            for (uint32_t c = 0; c < H0; ++c)
                ref[c + t * H1] = src[c + t * H0];
        for (uint32_t tid = 0; tid < H1 * T; ++tid) {
            const uint32_t rx = tid % H1, ry = tid / H1;
            const bool inb = (rx < H0) && (ry < T);
            dst[tid] = inb ? src[rx + ry * H0] : 0.f;
        }
        assert(dst == ref);

        const uint32_t C = 64, B = 8, NB = 3;
        std::vector<float> s3(C * (B - 1) * NB), d3(C * B * NB, -1.f), r3(C * B * NB, 0.f);
        for (size_t i = 0; i < s3.size(); ++i)
            s3[i] = float(i + 1);
        for (uint32_t blk = 0; blk < NB; ++blk)
            for (uint32_t p = 1; p < B; ++p)
                for (uint32_t c = 0; c < C; ++c)
                    r3[c + p * C + blk * C * B] = s3[c + (p - 1) * C + blk * C * (B - 1)];
        for (uint32_t tid = 0; tid < C * B * NB; ++tid) {
            uint32_t t = tid;
            uint32_t rx = t % C; t /= C;
            uint32_t ry = t % B; t /= B;
            uint32_t rz = t;
            const bool inb = (rx < C) && (ry >= 1 && ry - 1 < B - 1) && (rz < NB);
            d3[tid] = inb ? s3[rx + (ry - 1) * C + rz * C * (B - 1)] : 0.f;
        }
        assert(d3 == r3);
    }
    printf("PASS test_tensor_ops (copy_ii, copy_if, pad_f32)\n");
}

// ---- 2. Test mm_f32_batched ----
static void test_mm_f32_batched()
{
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    const uint32_t K = 256, M = 16, N = 16, NE2 = 15, NE3 = 2;
    std::vector<float> A(K * M * NE2 * NE3), B(K * N * NE2 * NE3);
    for (float &v : A) v = dist(rng);
    for (float &v : B) v = dist(rng);
    std::vector<float> out(M * N * NE2 * NE3, 0.f), ref(M * N * NE2 * NE3, 0.f);

    for (uint32_t batch = 0; batch < NE2 * NE3; ++batch) {
        const uint32_t i2 = batch % NE2, i3 = batch / NE2;
        for (uint32_t row = 0; row < M; ++row) {
            for (uint32_t col = 0; col < N; ++col) {
                const uint32_t ab = row * K + i2 * K * M + i3 * K * M * NE2;
                const uint32_t bb = col * K + i2 * K * N + i3 * K * N * NE2;
                float lane_acc[32] = {};
                for (uint32_t lane = 0; lane < 32; ++lane) {
                    float acc = 0.f;
                    for (uint32_t i = lane; i < K; i += 32)
                        acc = std::fma(A[ab + i], B[bb + i], acc);
                    lane_acc[lane] = acc;
                }
                float sum = 0.f;
                for (float v : lane_acc) sum += v;
                out[row + col * M + i2 * M * N + i3 * M * N * NE2] = sum;

                double dsum = 0.0;
                for (uint32_t i = 0; i < K; ++i)
                    dsum += double(A[ab + i]) * double(B[bb + i]);
                ref[row + col * M + i2 * M * N + i3 * M * N * NE2] = float(dsum);
            }
        }
    }
    const float err = rel_l2(out, ref);
    assert(err < 1e-6f);
    printf("PASS test_mm_f32_batched (rel_l2=%.2e)\n", err);
}

// ---- 3. Test dflash2_conv (FULL, PREP+APPLY, with & without skip, n_blocks=1 and 2) ----
static void test_dflash2_conv()
{
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    const uint32_t H = 6656, G = 16, NG = H / G;
    for (uint32_t n_blocks : {1u, 2u}) {
        for (uint32_t block_size : {4u, 8u, 16u}) {
            const uint32_t T = block_size * n_blocks;
            std::vector<float> hidden(H * T), dyn(4 * NG * T), base(H * 4), skip(H * T);
            for (float &v : hidden) v = dist(rng);
            for (float &v : dyn) v = dist(rng);
            for (float &v : base) v = dist(rng);
            for (float &v : skip) v = dist(rng);

            for (uint32_t side : {0u, 1u}) {
                // Reference matching build_dflash2_conv() exactly:
                std::vector<float> ref(H * T, 0.f), ref_skip(H * T, 0.f);
                for (uint32_t blk = 0; blk < n_blocks; ++blk) {
                    for (uint32_t pos = 0; pos < block_size; ++pos) {
                        const uint32_t t = blk * block_size + pos;
                        for (uint32_t c = 0; c < H; ++c) {
                            const uint32_t g = c / G;
                            const float w0 = dyn[t * 4 * NG + (side * 2 + 0) * NG + g] + base[(side * 2 + 0) * H + c];
                            const float w1 = dyn[t * 4 * NG + (side * 2 + 1) * NG + g] + base[(side * 2 + 1) * H + c];
                            const float h0 = hidden[t * H + c];
                            const float h1 = pos > 0 ? hidden[(t - 1) * H + c] : 0.f;
                            const float res = (w0 * h0) + (w1 * h1);
                            ref[t * H + c] = res;
                            ref_skip[t * H + c] = res + skip[t * H + c];
                        }
                    }
                }
                // Shader emulation: CONV_FULL
                std::vector<float> out_full(H * T, 0.f);
                for (uint32_t idx = 0; idx < H * T; ++idx) {
                    const uint32_t c = idx % H, t = idx / H, pos = t % block_size, g = c / G;
                    const uint32_t db = t * (4u * NG) + (side * 2u) * NG + g;
                    const uint32_t bo = (side * 2u) * H + c;
                    const float w0 = dyn[db] + base[bo];
                    const float w1 = dyn[db + NG] + base[bo + H];
                    const float h0 = hidden[idx];
                    const float h1 = pos > 0u ? hidden[idx - H] : 0.f;
                    out_full[idx] = (w0 * h0) + (w1 * h1);
                }
                assert(max_abs(out_full, ref) == 0.f);

                // Shader emulation: CONV_PREP + CONV_APPLY (no skip & with skip)
                std::vector<float> wall(H * 2 * T, 0.f), tap0(H * T, 0.f);
                for (uint32_t idx = 0; idx < H * T; ++idx) {
                    const uint32_t c = idx % H, t = idx / H, g = c / G;
                    const uint32_t db = t * (4u * NG) + (side * 2u) * NG + g;
                    const uint32_t bo = (side * 2u) * H + c;
                    const float w0 = dyn[db] + base[bo];
                    const float w1 = dyn[db + NG] + base[bo + H];
                    const uint32_t wo = t * (2u * H) + c;
                    wall[wo] = w0;
                    wall[wo + H] = w1;
                    tap0[idx] = w0;
                }
                std::vector<float> out_app(H * T, 0.f), out_app_skip(H * T, 0.f);
                for (uint32_t idx = 0; idx < H * T; ++idx) {
                    const uint32_t c = idx % H, t = idx / H, pos = t % block_size;
                    const float w0 = tap0[idx];
                    const float w1 = wall[t * (2u * H) + H + c];
                    const float h0 = hidden[idx];
                    const float h1 = pos > 0u ? hidden[idx - H] : 0.f;
                    const float res = (w0 * h0) + (w1 * h1);
                    out_app[idx] = res;
                    out_app_skip[idx] = res + skip[idx];
                }
                assert(max_abs(out_app, ref) == 0.f);
                assert(max_abs(out_app_skip, ref_skip) == 0.f);
            }
        }
    }
    printf("PASS test_dflash2_conv (FULL + PREP/APPLY + skip, exact 0.0 diff)\n");
}

// ---- 4. Test dflash_norm_rope (NORMAL & NEOX, nd=64 & 128, b=1..16, with & without YaRN) ----
static void yarn_rot(float theta_extrap, uint32_t i0, float freq_scale, float ext_factor,
                     float attn_factor, float lo, float hi, float &ct, float &st)
{
    float mscale = attn_factor;
    float theta_interp = freq_scale * theta_extrap;
    float theta = theta_interp;
    if (ext_factor != 0.f) {
        float y = (float(i0 / 2) - lo) / std::max(0.001f, hi - lo);
        float ramp = (1.f - std::min(1.f, std::max(0.f, y))) * ext_factor;
        theta = theta_interp * (1.f - ramp) + theta_extrap * ramp;
        mscale *= 1.f + 0.1f * std::log(1.f / freq_scale);
    }
    ct = std::cos(theta) * mscale;
    st = std::sin(theta) * mscale;
}

static void test_dflash_norm_rope()
{
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-2.f, 2.f);
    const float eps = 1e-6f;
    for (int mode : {0, 1}) { // 0=NORMAL, 1=NEOX
        for (uint32_t nd : {64u, 128u}) {
            for (uint32_t n_tok : {1u, 4u, 8u, 16u}) {
                const uint32_t n_head = 8;
                std::vector<float> in(128 * n_head * n_tok), gain(128), ff(nd / 2);
                std::vector<int32_t> pos(n_tok);
                for (float &v : in) v = dist(rng);
                for (float &v : gain) v = dist(rng);
                for (float &v : ff) v = 1.f + 0.1f * std::fabs(dist(rng));
                for (uint32_t t = 0; t < n_tok; ++t) pos[t] = 100 + int32_t(t);

                const float theta_base = 1000000.f;
                const float theta_scale = std::pow(theta_base, -2.f / float(nd));
                const float freq_scale = 0.5f, ext_factor = 1.f, attn_factor = 1.f, lo = 4.f, hi = 32.f;

                std::vector<float> ref(in.size()), out(in.size());
                for (uint32_t row = 0; row < n_head * n_tok; ++row) {
                    const uint32_t tok = row / n_head, base = row * 128;
                    double ss = 0.0;
                    for (uint32_t c = 0; c < 128; ++c) ss += double(in[base + c]) * double(in[base + c]);
                    const double sc = 1.0 / std::sqrt(ss / 128.0 + double(eps));
                    std::vector<float> normed(128);
                    for (uint32_t c = 0; c < 128; ++c) normed[c] = float(double(in[base + c]) * sc * double(gain[c]));
                    for (uint32_t c = 0; c < 128; ++c) ref[base + c] = normed[c];
                    const float pf = float(pos[tok]);
                    if (mode == 0) {
                        for (uint32_t k = 0; k < nd / 2; ++k) {
                            float ct, st;
                            yarn_rot(pf * std::pow(theta_scale, float(k)) / ff[k], 2 * k,
                                     freq_scale, ext_factor, attn_factor, lo, hi, ct, st);
                            ref[base + 2 * k] = normed[2 * k] * ct - normed[2 * k + 1] * st;
                            ref[base + 2 * k + 1] = normed[2 * k] * st + normed[2 * k + 1] * ct;
                        }
                    } else {
                        for (uint32_t k = 0; k < nd / 2; ++k) {
                            float ct, st;
                            yarn_rot(pf * std::pow(theta_scale, float(k)) / ff[k], 2 * k,
                                     freq_scale, ext_factor, attn_factor, lo, hi, ct, st);
                            ref[base + k] = normed[k] * ct - normed[k + nd / 2] * st;
                            ref[base + k + nd / 2] = normed[k] * st + normed[k + nd / 2] * ct;
                        }
                    }

                    // Shader-exact lane mapping:
                    float lane_sum[32] = {};
                    for (uint32_t l = 0; l < 32; ++l) {
                        if (mode == 1) {
                            float a0 = in[base + l], a1 = in[base + l + 32], a2 = in[base + l + 64], a3 = in[base + l + 96];
                            lane_sum[l] = a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
                        } else {
                            float a0 = in[base + 2 * l], a1 = in[base + 2 * l + 1];
                            float a2 = in[base + 64 + 2 * l], a3 = in[base + 64 + 2 * l + 1];
                            lane_sum[l] = a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
                        }
                    }
                    float ssum = 0.f;
                    for (float v : lane_sum) ssum += v;
                    const float s = 1.f / std::sqrt(ssum / 128.f + eps);
                    for (uint32_t l = 0; l < 32; ++l) {
                        if (mode == 1) {
                            uint32_t i0 = l, i1 = l + 32, i2 = l + 64, i3 = l + 96;
                            float x0 = (in[base + i0] * s) * gain[i0];
                            float x1 = (in[base + i1] * s) * gain[i1];
                            float x2 = (in[base + i2] * s) * gain[i2];
                            float x3 = (in[base + i3] * s) * gain[i3];
                            float o0 = x0, o1 = x1, o2 = x2, o3 = x3;
                            if (nd == 128) {
                                float c0, s0, c1, s1;
                                yarn_rot(pf * std::pow(theta_scale, float(l)) / ff[l], 2 * l,
                                         freq_scale, ext_factor, attn_factor, lo, hi, c0, s0);
                                yarn_rot(pf * std::pow(theta_scale, float(l + 32)) / ff[l + 32], 2 * (l + 32),
                                         freq_scale, ext_factor, attn_factor, lo, hi, c1, s1);
                                o0 = x0 * c0 - x2 * s0; o2 = x0 * s0 + x2 * c0;
                                o1 = x1 * c1 - x3 * s1; o3 = x1 * s1 + x3 * c1;
                            } else {
                                float c0, s0;
                                yarn_rot(pf * std::pow(theta_scale, float(l)) / ff[l], 2 * l,
                                         freq_scale, ext_factor, attn_factor, lo, hi, c0, s0);
                                o0 = x0 * c0 - x1 * s0; o1 = x0 * s0 + x1 * c0;
                            }
                            out[base + i0] = o0; out[base + i1] = o1; out[base + i2] = o2; out[base + i3] = o3;
                        } else {
                            uint32_t j0 = 2 * l, j1 = 64 + 2 * l;
                            float x0 = (in[base + j0] * s) * gain[j0];
                            float x1 = (in[base + j0 + 1] * s) * gain[j0 + 1];
                            float x2 = (in[base + j1] * s) * gain[j1];
                            float x3 = (in[base + j1 + 1] * s) * gain[j1 + 1];
                            float o0 = x0, o1 = x1, o2 = x2, o3 = x3;
                            if (j0 < nd) {
                                float c0, s0;
                                yarn_rot(pf * std::pow(theta_scale, float(l)) / ff[l], j0,
                                         freq_scale, ext_factor, attn_factor, lo, hi, c0, s0);
                                o0 = x0 * c0 - x1 * s0; o1 = x0 * s0 + x1 * c0;
                            }
                            if (j1 < nd) {
                                float c1, s1;
                                yarn_rot(pf * std::pow(theta_scale, float(l + 32)) / ff[l + 32], j1,
                                         freq_scale, ext_factor, attn_factor, lo, hi, c1, s1);
                                o2 = x2 * c1 - x3 * s1; o3 = x2 * s1 + x3 * c1;
                            }
                            out[base + j0] = o0; out[base + j0 + 1] = o1;
                            out[base + j1] = o2; out[base + j1 + 1] = o3;
                        }
                    }
                }
                const float err = rel_l2(out, ref);
                assert(err < 1e-6f);
            }
        }
    }
    printf("PASS test_dflash_norm_rope (NORMAL + NEOX, nd=64/128, b=1..16, YaRN)\n");
}

// ---- 5. Test post_add_rms_mul_b (K=6656, b=2,4,8,16) ----
static void test_post_add_rms_mul_b()
{
    std::mt19937 rng(999);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    const uint32_t K = 6656;
    const float eps = 1e-6f, post_eps = 1e-5f;
    for (uint32_t B : {2u, 4u, 8u, 16u}) {
        std::vector<float> x(K * B), skip(K * B), pw(K), w(K);
        for (float &v : x) v = dist(rng);
        for (float &v : skip) v = dist(rng);
        for (float &v : pw) v = dist(rng);
        for (float &v : w) v = dist(rng);
        std::vector<float> sum_ref(K * B), dst_ref(K * B), sum_out(K * B), dst_out(K * B);

        for (uint32_t b = 0; b < B; ++b) {
            const uint32_t base = b * K;
            double ss1 = 0.0;
            for (uint32_t i = 0; i < K; ++i) ss1 += double(x[base + i]) * double(x[base + i]);
            const double ps = 1.0 / std::sqrt(ss1 / double(K) + double(post_eps));
            double ss2 = 0.0;
            for (uint32_t i = 0; i < K; ++i) {
                const double v = double(x[base + i]) * ps * double(pw[i]) + double(skip[base + i]);
                sum_ref[base + i] = float(v);
                ss2 += v * v;
            }
            const double sc = 1.0 / std::sqrt(ss2 / double(K) + double(eps));
            for (uint32_t i = 0; i < K; ++i)
                dst_ref[base + i] = float(double(sum_ref[base + i]) * sc * double(w[i]));

            // Shader-exact 256-lane KEEP26 reduction:
            float first[8] = {}, second[8] = {};
            for (uint32_t l = 0; l < 256; ++l) {
                float ss = 0.f;
                for (uint32_t i = l; i < K; i += 256)
                    ss = std::fma(x[base + i], x[base + i], ss);
                first[l / 32] += ss;
            }
            float fsum = 0.f;
            for (float v : first) fsum += v;
            const float ps_s = 1.f / std::sqrt(fsum / float(K) + post_eps);
            std::vector<float> saved(256 * 26);
            for (uint32_t l = 0; l < 256; ++l) {
                float ss = 0.f;
                for (uint32_t j = 0; j < 26; ++j) {
                    const uint32_t i = l + 256 * j;
                    const float a = (x[base + i] * ps_s) * pw[i];
                    const float v = a + skip[base + i];
                    sum_out[base + i] = v;
                    saved[l * 26 + j] = v;
                    ss = std::fma(v, v, ss);
                }
                second[l / 32] += ss;
            }
            float ssum = 0.f;
            for (float v : second) ssum += v;
            const float sc_s = 1.f / std::sqrt(ssum / float(K) + eps);
            for (uint32_t l = 0; l < 256; ++l) {
                for (uint32_t j = 0; j < 26; ++j) {
                    const uint32_t i = l + 256 * j;
                    dst_out[base + i] = (saved[l * 26 + j] * sc_s) * w[i];
                }
            }
        }
        assert(rel_l2(sum_out, sum_ref) < 1e-6f);
        assert(rel_l2(dst_out, dst_ref) < 1e-6f);
    }
    printf("PASS test_post_add_rms_mul_b (K=6656, b=2..16, sum+dst rel_l2 < 1e-6)\n");
}

// ---- 6. Test mv_q40_fast_r4 (synthetic + real Q4_0 weights from DFlash2 GGUF if available) ----
struct Q40Block {
    uint16_t d;
    uint8_t qs[16];
};
static_assert(sizeof(Q40Block) == 18, "Q4_0 block size");

static void emulate_q40_fast_r4(const Q40Block *w, const float *x, float *y, uint32_t K, uint32_t N)
{
    const uint32_t nb = K >> 5;
    for (uint32_t wg = 0; wg < N / 8; ++wg) {
        for (uint32_t sg = 0; sg < 2; ++sg) {
            const uint32_t row0 = (wg * 2 + sg) * 4;
            float acc[4] = {};
            for (uint32_t lane = 0; lane < 32; ++lane) {
                float la[4] = {};
                for (uint32_t b = lane; b < nb; b += 32) {
                    const float *xb = x + b * 32;
                    float xsum = 0.f;
                    for (uint32_t i = 0; i < 32; ++i) xsum += xb[i];
                    for (uint32_t r = 0; r < 4; ++r) {
                        const Q40Block &blk = w[(row0 + r) * nb + b];
                        const float d = f16_to_f32(blk.d);
                        uint16_t u[8];
                        memcpy(u, blk.qs, 16);
                        float dotp = 0.f;
                        for (uint32_t i = 0; i < 8; ++i) {
                            const uint32_t w16 = u[i];
                            dotp += float(w16 & 0xFu) * xb[2 * i + 0];
                            dotp += float((w16 >> 8) & 0xFu) * xb[2 * i + 1];
                            dotp += float((w16 >> 4) & 0xFu) * xb[16 + 2 * i + 0];
                            dotp += float((w16 >> 12) & 0xFu) * xb[16 + 2 * i + 1];
                        }
                        la[r] += d * std::fma(-8.f, xsum, dotp);
                    }
                }
                for (uint32_t r = 0; r < 4; ++r) acc[r] += la[r];
            }
            for (uint32_t r = 0; r < 4; ++r) y[row0 + r] = acc[r];
        }
    }
}

static void ref_q40(const Q40Block *w, const float *x, float *y, uint32_t K, uint32_t N)
{
    const uint32_t nb = K / 32;
    for (uint32_t r = 0; r < N; ++r) {
        double sum = 0.0;
        for (uint32_t b = 0; b < nb; ++b) {
            const Q40Block &blk = w[r * nb + b];
            const double d = double(f16_to_f32(blk.d));
            for (uint32_t i = 0; i < 16; ++i) {
                const int lo = int(blk.qs[i] & 0xFu) - 8;
                const int hi = int((blk.qs[i] >> 4) & 0xFu) - 8;
                sum += d * double(lo) * double(x[b * 32 + i]);
                sum += d * double(hi) * double(x[b * 32 + 16 + i]);
            }
        }
        y[r] = float(sum);
    }
}

static void test_q40_fast_r4(const char *gguf_path)
{
    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> xdist(-1.f, 1.f);
    std::uniform_int_distribution<int> bdist(0, 255);
    const uint32_t K = 6656, N = 256;
    const uint32_t nb = K / 32;
    std::vector<Q40Block> w(size_t(N) * nb);
    for (auto &blk : w) {
        blk.d = f32_to_f16(xdist(rng) * 0.1f);
        for (uint8_t &q : blk.qs) q = uint8_t(bdist(rng));
    }
    std::vector<float> x(K), out(N), ref(N);
    for (float &v : x) v = xdist(rng);
    emulate_q40_fast_r4(w.data(), x.data(), out.data(), K, N);
    ref_q40(w.data(), x.data(), ref.data(), K, N);
    const float err = rel_l2(out, ref);
    assert(err < 1e-6f);

    // Optionally test on real Q4_0 weight bytes from a DFlash2 GGUF supplied via --gguf or DFLASH_TEST_GGUF.
    const char *gguf = (gguf_path && *gguf_path) ? gguf_path : getenv("DFLASH_TEST_GGUF");
    if (gguf && *gguf) {
        std::ifstream f(gguf, std::ios::binary);
        if (f.good()) {
            // Read a 64-row slice of Q4_0 blocks from the tensor data area (offset 1 MiB).
            f.seekg(1 << 20);
            std::vector<Q40Block> real_w(size_t(64) * nb);
            f.read(reinterpret_cast<char *>(real_w.data()), real_w.size() * sizeof(Q40Block));
            if (f.gcount() == std::streamsize(real_w.size() * sizeof(Q40Block))) {
                // Sanitize any NaN/Inf half scale if the arbitrary offset is not aligned to a tensor start.
                for (auto &blk : real_w) {
                    if (!std::isfinite(f16_to_f32(blk.d))) blk.d = f32_to_f16(0.01f);
                }
                std::vector<float> rout(64), rref(64);
                emulate_q40_fast_r4(real_w.data(), x.data(), rout.data(), K, 64);
                ref_q40(real_w.data(), x.data(), rref.data(), K, 64);
                const float rerr = rel_l2(rout, rref);
                assert(rerr < 1e-6f);
                printf("PASS test_q40_fast_r4 (synthetic rel_l2=%.2e, real-bytes rel_l2=%.2e)\n", err, rerr);
                return;
            }
        }
    }
    printf("PASS test_q40_fast_r4 (synthetic rel_l2=%.2e; real-bytes subtest skipped)\n", err);
}

// ---- 7. Test mmr_plan::choose G13S tile selections (calibrated winners + large-q8 rule) ----
static void test_mmr_turbo_plan()
{
    const u32 all_mask = (1u << mmr_plan::tile_count) - 1u;
    auto pick = [&](int fmt, u32 k, u32 n, u32 cols) {
        mmr_plan::Request r;
        r.fmt = fmt; r.k = k; r.n = n; r.cols = cols;
        r.available = all_mask;
        return mmr_plan::text(mmr_plan::choose(r));
    };
    // Silicon-calibrated tile selections in mmr-plan.h (including unconditional large-q8 rule):
    assert(pick(mmr_plan::Q8_0, 6656, 4096, 4) == "mmr_q8_f32_16x8[4]");
    assert(pick(mmr_plan::Q8_0, 6656, 4096, 8) == "mmr_q8_f32_16x8[8]");
    assert(pick(mmr_plan::Q8_0, 6656, 4096, 16) == "mmr_q8_f32_16x16[16]");
    assert(pick(mmr_plan::Q8_0, 6656, 4096, 128) == "mmr_q8_f32_32x16/swap[128]");
    assert(pick(mmr_plan::Q8_0, 4096, 6656, 4) == "mmr_q8_f32_32x8[4]");
    assert(pick(mmr_plan::Q8_0, 4096, 6656, 8) == "mmr_q8_f32_32x8[8]");
    assert(pick(mmr_plan::Q8_0, 6656, 19968, 8) == "mmr_q8_f32_16x16[8]");
    assert(pick(mmr_plan::Q8_0, 6656, 202048, 8) == "mmr_q8_f32_16x16[8]");
    assert(pick(mmr_plan::Q8_0, 6656, 202048, 16) == "mmr_q8_f32_16x16[16]");
    assert(pick(mmr_plan::Q4_0, 6656, 19968, 8) == "mmr_q40_f32_32x8[8]");
    assert(pick(mmr_plan::Q4_0, 6656, 19968, 16) == "mmr_q40_f32_16x16[16]");
    assert(pick(mmr_plan::Q4_0, 6656, 4096, 128) == "mmr_q40_f32_16x16[128]");
    printf("PASS test_mmr_turbo_plan (all G13S tile winners + large-q8 verified)\n");
}

// ---- 8. Test Plan::node & dflash_turbo_fuse dispatch (both turbo=0 and turbo=1) ----
static void test_dispatch()
{
    const bool turbo = dflash_turbo_enabled();
    const char *requested = getenv("GGML_AGX_DFLASH_TURBO");
    // The other chip is only a test of the gate if the switch is on.
    assert(!other_chip || (requested && !strcmp(requested, "1") && !turbo));
    Device dev{};
    auto add_shader = [&](const char *name) { dev.shaders[name] = ba_kernel{}; };
    for (const char *s : {
             "copy_ii", "copy_if", "pad_f32", "pad_rows", "mm_f32_batched",
             "dflash2_conv", "dflash2_conv_prep", "dflash2_conv_apply",
             "dflash_norm_rope_norm", "dflash_norm_rope_neox",
             "post_add_rms_mul_b", "mv_q40_fast_r4", "mv_q4_0",
             "mmr_q40_f32_8x8", "mmr_q40_f32_16x8", "mmr_q40_f32_32x8", "mmr_q40_f32_16x16",
             "mmr_q8_f32_8x8", "mmr_q8_f32_16x8", "mmr_q8_f32_32x8", "mmr_q8_f32_16x16", "mmr_q8_f32_32x16",
             "rms_wide_mul", "linear_element", "element", "copy_ff", "rope_norm", "rope_neox"})
        add_shader(s);

    // Build a mock buffer + context.
    std::vector<uint8_t> arena(64u << 20, 0);
    ggml_backend_buffer buf{};
    Buffer bctx{};
    bctx.base = arena.data();
    bctx.va = 0x200000000ull;
    bctx.handle = 1;
    bctx.owner = std::shared_ptr<Device>(&dev, [](Device *) {});
    buf.context = &bctx;
    buf.size = arena.size();
    buf.buft = &buft;
    size_t off = 0;
    auto alloc = [&](ggml_tensor *t) {
        off = (off + 255u) & ~size_t(255u);
        t->buffer = &buf;
        t->data = arena.data() + off;
        off += ggml_nbytes(t);
        assert(off <= arena.size());
    };

    ggml_init_params gp{16u << 20, nullptr, true};
    ggml_context *ctx = ggml_init(gp);

    // (a) CPU fallback ops: CONT(I32), CPY(I32->F32), PAD(rp0=6384), batched 3D F32 MUL_MAT
    ggml_tensor *i32_src = ggml_new_tensor_3d(ctx, GGML_TYPE_I32, 16, 16, 1); alloc(i32_src);
    ggml_tensor *i32_v = ggml_view_3d(ctx, i32_src, 16, 14, 1, i32_src->nb[1], i32_src->nb[2], i32_src->nb[1]);
    ggml_tensor *i32_cont = ggml_cont(ctx, i32_v); alloc(i32_cont);
    ggml_tensor *i32_cast = ggml_cast(ctx, i32_cont, GGML_TYPE_F32); alloc(i32_cast);
    ggml_tensor *pad_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 272, 14); alloc(pad_in);
    ggml_tensor *pad_out = ggml_pad_ext(ctx, pad_in, 0, 6384, 0, 0, 0, 0, 0, 0); alloc(pad_out);
    ggml_tensor *ba = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 256, 16, 14); alloc(ba);
    ggml_tensor *bb = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 256, 16, 14); alloc(bb);
    ggml_tensor *bm = ggml_mul_mat(ctx, ba, bb); alloc(bm);

    // Check supports_op (dev == nullptr) AND Plan::node (dev != nullptr)
    for (ggml_tensor *t : {i32_cont, i32_cast, pad_out, bm}) {
        const bool sup = Plan{}.node(t);
        assert(sup == turbo);
        Plan p; p.dev = &dev;
        const bool ok = p.node(t);
        assert(ok == turbo);
        if (turbo) assert(p.steps.size() == 1);
    }

    // (b) Single-token Q4_0 matvec: mv_q40_fast_r4 when turbo=1, mv_q4_0 when turbo=0
    ggml_tensor *wq40 = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, 6656, 1024); alloc(wq40);
    ggml_tensor *x1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 6656, 1); alloc(x1);
    ggml_tensor *y1 = ggml_mul_mat(ctx, wq40, x1); alloc(y1);
    {
        Plan p; p.dev = &dev;
        assert(p.node(y1));
        assert(p.steps.size() == 1);
        assert(p.steps[0].kernel == &dev.shaders[turbo ? "mv_q40_fast_r4" : "mv_q4_0"]);
    }

    // (c) Graph fusion tests: dflash2_conv (FULL), dflash_norm_rope (NEOX & NORMAL), post_add_rms_mul_b
    auto build_and_check_conv = [&]() {
        ggml_cgraph *g = ggml_new_graph_custom(ctx, 256, false);
        const int64_t H = 6656, G = 16, NG = H / G, T = 8;
        ggml_tensor *hidden = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, T); alloc(hidden);
        ggml_tensor *dyn = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4 * NG, T); alloc(dyn);
        ggml_tensor *base = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, H, 2, 2); alloc(base);

        ggml_tensor *blocks = ggml_reshape_3d(ctx, hidden, H, T, 1);
        ggml_tensor *coeffs = ggml_reshape_4d(ctx, dyn, NG, 2, 2, T);
        ggml_tensor *cs = ggml_view_3d(ctx, coeffs, NG, 2, T, coeffs->nb[1], coeffs->nb[3], 0);
        ggml_tensor *ca = ggml_cont(ctx, cs); alloc(ca);
        ca = ggml_reshape_4d(ctx, ca, 1, NG, 2, T);
        ca = ggml_repeat_4d(ctx, ca, G, NG, 2, T); alloc(ca);
        ggml_tensor *bs = ggml_reshape_4d(ctx, ggml_view_1d(ctx, base, H * 2, 0), G, NG, 2, 1);
        ggml_tensor *wa = ggml_add(ctx, ca, bs); alloc(wa);

        ggml_tensor *v0 = ggml_reshape_2d(ctx, blocks, H, T);
        ggml_tensor *w0c = ggml_cont(ctx, ggml_view_4d(ctx, wa, G, NG, 1, T, wa->nb[1], wa->nb[2], wa->nb[3], 0)); alloc(w0c);
        ggml_tensor *t0 = ggml_mul(ctx, ggml_reshape_2d(ctx, w0c, H, T), v0); alloc(t0);

        ggml_tensor *prev = ggml_view_3d(ctx, blocks, H, T - 1, 1, blocks->nb[1], blocks->nb[2], 0);
        ggml_tensor *pad = ggml_pad_ext(ctx, prev, 0, 0, 1, 0, 0, 0, 0, 0); alloc(pad);
        ggml_tensor *w1c = ggml_cont(ctx, ggml_view_4d(ctx, wa, G, NG, 1, T, wa->nb[1], wa->nb[2], wa->nb[3], wa->nb[2])); alloc(w1c);
        ggml_tensor *t1 = ggml_mul(ctx, ggml_reshape_2d(ctx, w1c, H, T), ggml_reshape_2d(ctx, pad, H, T)); alloc(t1);
        ggml_tensor *out = ggml_add(ctx, t0, t1); alloc(out);

        ggml_build_forward_expand(g, out);
        // Set COMPUTE flags as scheduler does.
        for (int i = 0; i < g->n_nodes; ++i) g->nodes[i]->flags |= GGML_TENSOR_FLAG_COMPUTE;

        int j = 0;
        while (j < g->n_nodes && g->nodes[j]->op != GGML_OP_CONT) ++j;
        assert(j < g->n_nodes);
        Plan p; p.dev = &dev;
        const bool fused = dflash_turbo_fuse(p, g, j);
        assert(fused == turbo);
        if (turbo) {
            assert(p.steps.size() == 1);
            assert(p.steps[0].kernel == &dev.shaders["dflash2_conv"]);
            assert(j == g->n_nodes - 1);
        }
    };
    build_and_check_conv();

    // (c2) Split conv_out (side=1): Part A (dflash2_conv_prep) + intervening MUL + Part B + skip (dflash2_conv_apply)
    {
        ggml_cgraph *g = ggml_new_graph_custom(ctx, 256, false);
        const int64_t H = 6656, G = 16, NG = H / G, T = 8;
        ggml_tensor *hidden = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, T); alloc(hidden);
        ggml_tensor *skip = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, T); alloc(skip);
        ggml_tensor *dyn = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4 * NG, T); alloc(dyn);
        ggml_tensor *base = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, H, 2, 2); alloc(base);
        ggml_tensor *scale = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H); alloc(scale);

        ggml_tensor *coeffs = ggml_reshape_4d(ctx, dyn, NG, 2, 2, T);
        ggml_tensor *cs = ggml_view_3d(ctx, coeffs, NG, 2, T, coeffs->nb[1], coeffs->nb[3], coeffs->nb[2]); // side=1
        ggml_tensor *ca = ggml_cont(ctx, cs); alloc(ca);
        ca = ggml_reshape_4d(ctx, ca, 1, NG, 2, T);
        ca = ggml_repeat_4d(ctx, ca, G, NG, 2, T); alloc(ca);
        ggml_tensor *bs = ggml_reshape_4d(ctx, ggml_view_1d(ctx, base, H * 2, base->nb[2]), G, NG, 2, 1);
        ggml_tensor *wa = ggml_add(ctx, ca, bs); alloc(wa);
        ggml_tensor *w0c = ggml_cont(ctx, ggml_view_4d(ctx, wa, G, NG, 1, T, wa->nb[1], wa->nb[2], wa->nb[3], 0)); alloc(w0c);
        ggml_tensor *w0_2d = ggml_reshape_2d(ctx, w0c, H, T);

        // Intervening compute op on hidden (simulating attn_output / ffn_down between Part A and Part B)
        ggml_tensor *mid = ggml_mul(ctx, hidden, scale); alloc(mid);
        ggml_tensor *blocks = ggml_reshape_3d(ctx, mid, H, T, 1);
        ggml_tensor *v0 = ggml_reshape_2d(ctx, blocks, H, T);
        ggml_tensor *t0 = ggml_mul(ctx, w0_2d, v0); alloc(t0);
        ggml_tensor *prev = ggml_view_3d(ctx, blocks, H, T - 1, 1, blocks->nb[1], blocks->nb[2], 0);
        ggml_tensor *pad = ggml_pad_ext(ctx, prev, 0, 0, 1, 0, 0, 0, 0, 0); alloc(pad);
        ggml_tensor *w1c = ggml_cont(ctx, ggml_view_4d(ctx, wa, G, NG, 1, T, wa->nb[1], wa->nb[2], wa->nb[3], wa->nb[2])); alloc(w1c);
        ggml_tensor *t1 = ggml_mul(ctx, ggml_reshape_2d(ctx, w1c, H, T), ggml_reshape_2d(ctx, pad, H, T)); alloc(t1);
        ggml_tensor *conv_out = ggml_add(ctx, t0, t1); alloc(conv_out);
        ggml_tensor *res = ggml_add(ctx, conv_out, skip); alloc(res);

        ggml_build_forward_expand(g, res);
        for (int i = 0; i < g->n_nodes; ++i) g->nodes[i]->flags |= GGML_TENSOR_FLAG_COMPUTE;

        int j = 0;
        while (j < g->n_nodes && g->nodes[j]->op != GGML_OP_CONT) ++j;
        Plan p; p.dev = &dev;
        const bool f_prep = dflash_turbo_fuse(p, g, j);
        assert(f_prep == turbo);
        if (turbo) {
            assert(p.steps.size() == 1 && p.steps[0].kernel == &dev.shaders["dflash2_conv_prep"]);
            // Advance past intervening mid MUL + RESHAPEs to t0 MUL
            ++j;
            while (j < g->n_nodes && g->nodes[j] != t0) ++j;
            assert(g->nodes[j] == t0);
            const bool f_app = dflash_turbo_fuse(p, g, j);
            assert(f_app);
            assert(p.steps.size() == 2 && p.steps[1].kernel == &dev.shaders["dflash2_conv_apply"]);
            assert(p.steps[1].args.push[6] == 1u); // has_skip == 1
            assert(j == g->n_nodes - 1);
        }
    }

    // (c3) Negative test for unchecked RESHAPE before REPEAT (n[1]) and before ADD (n[4]):
    // Reshaping ca to [2, 208, 2, 8] instead of [1, 416, 2, 8] still lets REPEAT produce
    // [16, 416, 2, 8], but CPU computes out[1, 0] == 7 whereas fused dflash2_conv would
    // compute 1. Neither dflash2_conv nor dflash2_conv_prep may fuse this graph.
    {
        ggml_cgraph *g = ggml_new_graph_custom(ctx, 256, false);
        const int64_t H = 6656, G = 16, NG = H / G, T = 8;
        ggml_tensor *hidden = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, T); alloc(hidden);
        ggml_tensor *dyn = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4 * NG, T); alloc(dyn);
        ggml_tensor *base = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, H, 2, 2); alloc(base);
        memset(hidden->data, 0, ggml_nbytes(hidden));
        memset(dyn->data, 0, ggml_nbytes(dyn));
        memset(base->data, 0, ggml_nbytes(base));
        static_cast<float *>(dyn->data)[0] = 1.f;
        static_cast<float *>(dyn->data)[1] = 7.f;
        static_cast<float *>(hidden->data)[1] = 1.f;

        ggml_tensor *blocks = ggml_reshape_3d(ctx, hidden, H, T, 1);
        ggml_tensor *coeffs = ggml_reshape_4d(ctx, dyn, NG, 2, 2, T);
        ggml_tensor *cs = ggml_view_3d(ctx, coeffs, NG, 2, T, coeffs->nb[1], coeffs->nb[3], 0);
        ggml_tensor *ca = ggml_cont(ctx, cs); alloc(ca);
        ca = ggml_reshape_4d(ctx, ca, 2, NG / 2, 2, T); // [2, 208, 2, 8], NOT [1, 416, 2, 8]
        ca = ggml_repeat_4d(ctx, ca, G, NG, 2, T); alloc(ca);
        ggml_tensor *bs = ggml_reshape_4d(ctx, ggml_view_1d(ctx, base, H * 2, 0), G, NG, 2, 1);
        ggml_tensor *wa = ggml_add(ctx, ca, bs); alloc(wa);

        ggml_tensor *v0 = ggml_reshape_2d(ctx, blocks, H, T);
        ggml_tensor *w0c = ggml_cont(ctx, ggml_view_4d(ctx, wa, G, NG, 1, T, wa->nb[1], wa->nb[2], wa->nb[3], 0)); alloc(w0c);
        ggml_tensor *t0 = ggml_mul(ctx, ggml_reshape_2d(ctx, w0c, H, T), v0); alloc(t0);

        ggml_tensor *prev = ggml_view_3d(ctx, blocks, H, T - 1, 1, blocks->nb[1], blocks->nb[2], 0);
        ggml_tensor *pad = ggml_pad_ext(ctx, prev, 0, 0, 1, 0, 0, 0, 0, 0); alloc(pad);
        ggml_tensor *w1c = ggml_cont(ctx, ggml_view_4d(ctx, wa, G, NG, 1, T, wa->nb[1], wa->nb[2], wa->nb[3], wa->nb[2])); alloc(w1c);
        ggml_tensor *t1 = ggml_mul(ctx, ggml_reshape_2d(ctx, w1c, H, T), ggml_reshape_2d(ctx, pad, H, T)); alloc(t1);
        ggml_tensor *out = ggml_add(ctx, t0, t1); alloc(out);

        ggml_build_forward_expand(g, out);
        for (int i = 0; i < g->n_nodes; ++i) g->nodes[i]->flags |= GGML_TENSOR_FLAG_COMPUTE;

        int j = 0;
        while (j < g->n_nodes && g->nodes[j]->op != GGML_OP_CONT) ++j;
        assert(j < g->n_nodes);
        Plan p; p.dev = &dev;
        const bool fused = dflash_turbo_fuse(p, g, j);
        assert(!fused && p.steps.empty());

        const ggml_status st = ggml_graph_compute_with_ctx(ctx, g, 1);
        assert(st == GGML_STATUS_SUCCESS);
        assert(static_cast<const float *>(out->data)[1] == 7.f);
    }
    // Also reject a mismatched base_side RESHAPE (n[4]): [G, NG/2, 2, 2] instead of [G, NG, 2, 1].
    {
        ggml_cgraph *g = ggml_new_graph_custom(ctx, 256, false);
        const int64_t H = 6656, G = 16, NG = H / G, T = 8;
        ggml_tensor *hidden = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, T); alloc(hidden);
        ggml_tensor *dyn = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4 * NG, T); alloc(dyn);
        ggml_tensor *base = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, H, 2, 2); alloc(base);

        ggml_tensor *blocks = ggml_reshape_3d(ctx, hidden, H, T, 1);
        ggml_tensor *coeffs = ggml_reshape_4d(ctx, dyn, NG, 2, 2, T);
        ggml_tensor *cs = ggml_view_3d(ctx, coeffs, NG, 2, T, coeffs->nb[1], coeffs->nb[3], 0);
        ggml_tensor *ca = ggml_cont(ctx, cs); alloc(ca);
        ca = ggml_reshape_4d(ctx, ca, 1, NG, 2, T);
        ca = ggml_repeat_4d(ctx, ca, G, NG, 2, T); alloc(ca);
        ggml_tensor *bs = ggml_reshape_4d(ctx, ggml_view_1d(ctx, base, H * 2, 0), G, NG / 2, 2, 2);
        ggml_tensor *wa = ggml_add(ctx, ca, bs); alloc(wa);

        ggml_tensor *v0 = ggml_reshape_2d(ctx, blocks, H, T);
        ggml_tensor *w0c = ggml_cont(ctx, ggml_view_4d(ctx, wa, G, NG, 1, T, wa->nb[1], wa->nb[2], wa->nb[3], 0)); alloc(w0c);
        ggml_tensor *t0 = ggml_mul(ctx, ggml_reshape_2d(ctx, w0c, H, T), v0); alloc(t0);

        ggml_tensor *prev = ggml_view_3d(ctx, blocks, H, T - 1, 1, blocks->nb[1], blocks->nb[2], 0);
        ggml_tensor *pad = ggml_pad_ext(ctx, prev, 0, 0, 1, 0, 0, 0, 0, 0); alloc(pad);
        ggml_tensor *w1c = ggml_cont(ctx, ggml_view_4d(ctx, wa, G, NG, 1, T, wa->nb[1], wa->nb[2], wa->nb[3], wa->nb[2])); alloc(w1c);
        ggml_tensor *t1 = ggml_mul(ctx, ggml_reshape_2d(ctx, w1c, H, T), ggml_reshape_2d(ctx, pad, H, T)); alloc(t1);
        ggml_tensor *out = ggml_add(ctx, t0, t1); alloc(out);

        ggml_build_forward_expand(g, out);
        for (int i = 0; i < g->n_nodes; ++i) g->nodes[i]->flags |= GGML_TENSOR_FLAG_COMPUTE;

        int j = 0;
        while (j < g->n_nodes && g->nodes[j]->op != GGML_OP_CONT) ++j;
        assert(j < g->n_nodes);
        Plan p; p.dev = &dev;
        const bool fused = dflash_turbo_fuse(p, g, j);
        assert(!fused && p.steps.empty());
    }

    // (c4) Negative tests for dt_match_conv_part_b (and Part A residual checks):
    // Strided tap1_view (nb[0] != 4), non-F32 tap1_view/tap0_view, mismatched values0 shape,
    // and non-contiguous blocks/coeffs must all be rejected.
    {
        const int64_t H = 64, G = 4, NG = H / G, T = 4;
        auto run_part_b_case = [&](int mode) {
            ggml_cgraph *g = ggml_new_graph_custom(ctx, 128, false);
            ggml_tensor *hidden = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, T); alloc(hidden);
            ggml_tensor *wa = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, G, NG, 2, T); alloc(wa);
            ggml_tensor *blocks = ggml_reshape_3d(ctx, hidden, H, T, 1);
            ggml_tensor *v0 = (mode == 3) ? ggml_reshape_2d(ctx, blocks, H / 2, T * 2)
                                          : ggml_reshape_2d(ctx, blocks, H, T);
            ggml_tensor *tap0_v = ggml_view_4d(ctx, wa, G, NG, 1, T, wa->nb[1], wa->nb[2], wa->nb[3], 0);
            ggml_tensor *w0c = ggml_cont(ctx, tap0_v); alloc(w0c);
            ggml_tensor *w0_2d = ggml_reshape_2d(ctx, w0c, H, T);
            ggml_tensor *t0 = (mode == 3) ? ggml_mul(ctx, ggml_reshape_2d(ctx, w0c, H / 2, T * 2), v0)
                                          : ggml_mul(ctx, w0_2d, v0);
            alloc(t0);
            ggml_tensor *tap1_v = ggml_view_4d(ctx, wa, G, NG, 1, T, wa->nb[1], wa->nb[2], wa->nb[3], wa->nb[2]);
            ggml_tensor *w1c = ggml_cont(ctx, tap1_v); alloc(w1c);
            ggml_tensor *w1_2d = ggml_reshape_2d(ctx, w1c, H, T);
            ggml_tensor *prev = ggml_view_3d(ctx, blocks, H, T - 1, 1, blocks->nb[1], blocks->nb[2], 0);
            ggml_tensor *pad = ggml_pad_ext(ctx, prev, 0, 0, 1, 0, 0, 0, 0, 0); alloc(pad);
            ggml_tensor *v1 = ggml_reshape_2d(ctx, pad, H, T);
            ggml_tensor *t1 = ggml_mul(ctx, w1_2d, v1); alloc(t1);
            ggml_tensor *out = (mode == 3) ? ggml_add(ctx, ggml_reshape_2d(ctx, t0, H, T), t1)
                                           : ggml_add(ctx, t0, t1);
            alloc(out);
            if (mode == 1)
                tap1_v->nb[0] = 8; // strided dim-0 on tap1_view
            else if (mode == 2)
                tap1_v->type = GGML_TYPE_F16; // non-F32 tap1_view
            else if (mode == 4) {
                blocks->nb[1] *= 2; // non-contiguous blocks
                blocks->nb[2] *= 2;
                blocks->nb[3] *= 2;
                prev->nb[1] = blocks->nb[1];
                prev->nb[2] = blocks->nb[2];
            } else if (mode == 5) {
                v0->ne[0] = H / 2;
                v0->ne[1] = T * 2;
            }
            ggml_build_forward_expand(g, out);
            for (int i = 0; i < g->n_nodes; ++i) g->nodes[i]->flags |= GGML_TENSOR_FLAG_COMPUTE;
            int j = 0;
            while (j < g->n_nodes && g->nodes[j] != t0) ++j;
            assert(j < g->n_nodes);
            Plan p; p.dev = &dev;
            const bool fused = dflash_turbo_fuse(p, g, j);
            if (mode == 0) {
                assert(fused == turbo);
                if (turbo)
                    assert(p.steps.size() == 1 && p.steps[0].kernel == &dev.shaders["dflash2_conv_apply"]);
            } else {
                assert(!fused && p.steps.empty());
            }
        };
        for (int mode = 0; mode <= 5; ++mode)
            run_part_b_case(mode);

        // Part A residual negative checks: non-contiguous coeffs and non-F32 tap0_view (n[6]).
        for (int mode : {1, 2}) {
            ggml_cgraph *g = ggml_new_graph_custom(ctx, 128, false);
            ggml_tensor *dyn = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4 * NG, T); alloc(dyn);
            ggml_tensor *base = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, H, 2, 2); alloc(base);
            ggml_tensor *coeffs = ggml_reshape_4d(ctx, dyn, NG, 2, 2, T);
            ggml_tensor *cs = ggml_view_3d(ctx, coeffs, NG, 2, T, coeffs->nb[1], coeffs->nb[3], 0);
            if (mode == 1) {
                coeffs->nb[1] *= 2;
                coeffs->nb[2] *= 2;
                coeffs->nb[3] *= 2;
                cs->nb[1] = coeffs->nb[1];
                cs->nb[2] = coeffs->nb[3];
            }
            ggml_tensor *ca = ggml_cont(ctx, cs); alloc(ca);
            ca = ggml_reshape_4d(ctx, ca, 1, NG, 2, T);
            ca = ggml_repeat_4d(ctx, ca, G, NG, 2, T); alloc(ca);
            ggml_tensor *bs = ggml_reshape_4d(ctx, ggml_view_1d(ctx, base, H * 2, 0), G, NG, 2, 1);
            ggml_tensor *wa = ggml_add(ctx, ca, bs); alloc(wa);
            ggml_tensor *tap0_v = ggml_view_4d(ctx, wa, G, NG, 1, T, wa->nb[1], wa->nb[2], wa->nb[3], 0);
            if (mode == 2)
                tap0_v->type = GGML_TYPE_F16;
            ggml_tensor *w0c = ggml_cont(ctx, tap0_v); alloc(w0c);
            ggml_tensor *w0_2d = ggml_reshape_2d(ctx, w0c, H, T);
            ggml_build_forward_expand(g, w0_2d);
            for (int i = 0; i < g->n_nodes; ++i) g->nodes[i]->flags |= GGML_TENSOR_FLAG_COMPUTE;
            int j = 0;
            while (j < g->n_nodes && g->nodes[j]->op != GGML_OP_CONT) ++j;
            assert(j < g->n_nodes);
            Plan p; p.dev = &dev;
            const bool fused = dflash_turbo_fuse(p, g, j);
            assert(!fused && p.steps.empty());
        }
    }

    // (d) dflash_norm_rope (NEOX & NORMAL)
    for (int mode : {GGML_ROPE_TYPE_NORMAL, GGML_ROPE_TYPE_NEOX}) {
        ggml_cgraph *g = ggml_new_graph_custom(ctx, 64, false);
        ggml_tensor *x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 128, 32, 8); alloc(x);
        ggml_tensor *gain = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 128); alloc(gain);
        ggml_tensor *pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 8); alloc(pos);
        ggml_tensor *rn = ggml_rms_norm(ctx, x, 1e-6f); alloc(rn);
        ggml_tensor *rm = ggml_mul(ctx, rn, gain); alloc(rm);
        ggml_tensor *rp = ggml_rope_ext(ctx, rm, pos, nullptr, 128, mode, 0, 1000000.f, 1.f, 0.f, 1.f, 0.f, 0.f); alloc(rp);
        ggml_build_forward_expand(g, rp);
        for (int i = 0; i < g->n_nodes; ++i) g->nodes[i]->flags |= GGML_TENSOR_FLAG_COMPUTE;
        int j = 0;
        Plan p; p.dev = &dev;
        const bool fused = dflash_turbo_fuse(p, g, j);
        assert(fused == turbo);
        if (turbo) {
            assert(p.steps.size() == 1);
            const char *want = mode == GGML_ROPE_TYPE_NEOX ? "dflash_norm_rope_neox" : "dflash_norm_rope_norm";
            assert(p.steps[0].kernel == &dev.shaders[want]);
            assert(j == 2);
        }
    }

    // (e) post_add_rms_mul_b (K=6656, b=8)
    {
        ggml_cgraph *g = ggml_new_graph_custom(ctx, 64, false);
        ggml_tensor *x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 6656, 8); alloc(x);
        ggml_tensor *skip = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 6656, 8); alloc(skip);
        ggml_tensor *pw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 6656); alloc(pw);
        ggml_tensor *w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 6656); alloc(w);
        ggml_tensor *pn = ggml_rms_norm(ctx, x, 1e-6f); alloc(pn);
        ggml_tensor *pm = ggml_mul(ctx, pn, pw); alloc(pm);
        ggml_tensor *sum = ggml_add(ctx, pm, skip); alloc(sum);
        ggml_tensor *rn = ggml_rms_norm(ctx, sum, 1e-6f); alloc(rn);
        ggml_tensor *dst = ggml_mul(ctx, rn, w); alloc(dst);
        ggml_build_forward_expand(g, dst);
        for (int i = 0; i < g->n_nodes; ++i) g->nodes[i]->flags |= GGML_TENSOR_FLAG_COMPUTE;
        int j = 0;
        Plan p; p.dev = &dev;
        const bool fused = dflash_turbo_fuse(p, g, j);
        assert(fused == turbo);
        if (turbo) {
            assert(p.steps.size() == 1);
            assert(p.steps[0].kernel == &dev.shaders["post_add_rms_mul_b"]);
            assert(j == 4);
        }
    }

    ggml_free(ctx);
    printf("PASS test_dispatch (GGML_AGX_DFLASH_TURBO=%d%s)\n", int(turbo),
           other_chip ? ": requested on a chip other than M1 Pro, where it reads as unset" : "");
}

} // namespace

int main(int argc, char **argv)
{
    const char *gguf_path = nullptr;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--other-chip")) {
            // What Device::init() records on such a chip.
            other_chip = true;
            chip_refuses_experiments = true;
        } else if (!strcmp(argv[i], "--gguf") && i + 1 < argc) {
            gguf_path = argv[++i];
        } else {
            fprintf(stderr, "Usage: %s [--other-chip] [--gguf <dflash.gguf>]\n", argv[0]);
            return 2;
        }
    }
    test_tensor_ops();
    test_mm_f32_batched();
    test_dflash2_conv();
    test_dflash_norm_rope();
    test_post_add_rms_mul_b();
    test_q40_fast_r4(gguf_path);
    test_mmr_turbo_plan();
    test_dispatch();
    printf("ALL DFLASH_TURBO TESTS PASSED\n");
    return 0;
}
