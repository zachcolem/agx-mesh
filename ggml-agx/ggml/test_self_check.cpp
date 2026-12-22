// SPDX-License-Identifier: MIT
// Offline mock test for ggml/self-check.h: simulates all four pack kernels
// (mm_q8_0, id_q6_k_256_p2, split64+merge64, mv_q8_0_verify_256 / mv_q8_0_tile4_2)
// and verifies pass, workgroup counts >= 128, buffer lifecycle, and rejection of
// every fault mode (wrong math, no-op, dropped barrier, invalid-ID leak, guards).
#undef NDEBUG
#include <agx-runtime/layout.h>
#include <agx-runtime/runtime.h>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

using u32 = uint32_t;
using u64 = uint64_t;

struct ba_device {
    int dummy;
};

enum SimFault {
    SIM_NONE = 0,
    SIM_MATRIX_WRONG,
    SIM_MATRIX_NOOP,
    SIM_MATRIX_GUARD_PRE,
    SIM_MATRIX_GUARD_POST,
    SIM_EXPERT_WRONG,
    SIM_EXPERT_INVALID_ID_LEAK,
    SIM_ATTN_WRONG,
    SIM_ATTN_DROP_BARRIER,
    SIM_VERIFY_WRONG,
    SIM_VERIFY_NOOP,
};

struct RecordedCall {
    const ba_kernel *k;
    ba_args a;
};

static struct {
    std::vector<uint8_t> buf;
    std::vector<uint8_t> scratch;
    std::vector<RecordedCall> calls;
    std::map<const ba_kernel *, std::string> names;
    SimFault fault = SIM_NONE;
    unsigned allocs = 0, frees = 0, resets = 0;
    u32 min_wg = UINT32_MAX;
} sim;

static float f16_to_f32_sim(uint16_t h)
{
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x3ffu;
    uint32_t u = (exp == 0) ? (mant ? (sign | ((113u) << 23)) : sign)
                 : (exp == 31) ? (sign | 0x7f800000u | (mant << 13))
                               : (sign | ((exp + 112u) << 23) | (mant << 13));
    if (exp == 0 && mant) {
        int e = -14;
        uint32_t m = mant;
        while (!(m & 0x400u)) { m <<= 1; --e; }
        u = sign | (uint32_t(e + 127) << 23) | ((m & 0x3ffu) << 13);
    }
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static uint8_t *va_ptr(u64 va)
{
    if (va >= BA_BUFFERS_VA && va < BA_BUFFERS_VA + sim.buf.size())
        return sim.buf.data() + (va - BA_BUFFERS_VA);
    if (va >= BA_SCRATCH_VA && va < BA_SCRATCH_VA + sim.scratch.size())
        return sim.scratch.data() + (va - BA_SCRATCH_VA);
    assert(false && "invalid VA");
    return nullptr;
}

extern "C" {
void *ba_alloc(struct ba_device *, uint64_t va, size_t bytes, uint32_t *handle)
{
    assert(va == BA_BUFFERS_VA && bytes > 0);
    sim.buf.assign(bytes, 0);
    *handle = 77;
    ++sim.allocs;
    return sim.buf.data();
}
int ba_free(struct ba_device *, void *ptr, uint64_t va, size_t bytes, uint32_t handle)
{
    assert(ptr == sim.buf.data() && va == BA_BUFFERS_VA && bytes == sim.buf.size() && handle == 77);
    ++sim.frees;
    return 0;
}
int ba_prepare_scratch(struct ba_device *)
{
    sim.scratch.assign(BA_SCRATCH_BYTES, 0);
    return 0;
}
int ba_begin(struct ba_device *, unsigned first)
{
    assert(first == 0);
    sim.calls.clear();
    return 0;
}
void ba_reset(struct ba_device *)
{
    sim.calls.clear();
    ++sim.resets;
}
int ba_record(struct ba_device *, const struct ba_kernel *k, const struct ba_args *a)
{
    sim.calls.push_back({k, *a});
    return 0;
}
int ba_run(struct ba_device *)
{
    assert(!sim.calls.empty());
    for (const auto &c : sim.calls) {
        const std::string &name = sim.names.at(c.k);
        const u32 wg = c.a.groups[0] * c.a.groups[1] * c.a.groups[2];
        if (name != "merge64")
            sim.min_wg = std::min(sim.min_wg, wg);

        if (name == "mm_q8_0") {
            assert(wg >= 128);
            const u32 M = c.a.push[0], N = c.a.push[1], K = c.a.push[2];
            const uint8_t *A = va_ptr(c.a.buffers[0]);
            const float *B = reinterpret_cast<const float *>(va_ptr(c.a.buffers[1]));
            float *D = reinterpret_cast<float *>(va_ptr(c.a.buffers[2]));
            if (sim.fault == SIM_MATRIX_NOOP) continue;
            for (u32 col = 0; col < N; ++col) {
                for (u32 row = 0; row < M; ++row) {
                    float acc = 0.0f;
                    for (u32 b = 0; b < K / 32u; ++b) {
                        const uint8_t *blk = A + (size_t(row) * (K / 32u) + b) * 34u;
                        uint16_t dh;
                        memcpy(&dh, blk, 2);
                        const float d = f16_to_f32_sim(dh);
                        const int8_t *qs = reinterpret_cast<const int8_t *>(blk + 2);
                        for (u32 j = 0; j < 32u; ++j)
                            acc += (d * float(qs[j])) * B[size_t(col) * K + b * 32u + j];
                    }
                    D[size_t(col) * M + row] = acc;
                }
            }
            if (sim.fault == SIM_MATRIX_WRONG) D[137] += 0.25f;
            if (sim.fault == SIM_MATRIX_GUARD_PRE) reinterpret_cast<uint32_t *>(D)[-1] ^= 1u;
            if (sim.fault == SIM_MATRIX_GUARD_POST) reinterpret_cast<uint32_t *>(D + size_t(M) * N)[0] ^= 1u;
        } else if (name == "id_q6_k_256_p2") {
            assert(wg >= 128);
            const u32 K = c.a.push[0], N = c.a.push[3], SLOTS = c.a.push[8], EXPERTS = c.a.push[10];
            assert(K == 256);
            const uint8_t *A = va_ptr(c.a.buffers[0]);
            const float *X = reinterpret_cast<const float *>(va_ptr(c.a.buffers[1]));
            float *Y = reinterpret_cast<float *>(va_ptr(c.a.buffers[2]));
            const u32 *ids = reinterpret_cast<const u32 *>(va_ptr(c.a.buffers[5]));
            for (u32 s = 0; s < SLOTS; ++s) {
                if (ids[s] >= EXPERTS) {
                    if (sim.fault != SIM_EXPERT_INVALID_ID_LEAK) {
                        for (u32 r = 0; r < N; ++r)
                            Y[size_t(s) * N + r] = 0.0f;
                    }
                    continue;
                }
                for (u32 r = 0; r < N; ++r) {
                    const uint8_t *blk = A + (size_t(ids[s]) * N + r) * 210u;
                    uint16_t dh;
                    memcpy(&dh, blk + 208, 2);
                    const float d = f16_to_f32_sim(dh);
                    const uint8_t *ql = blk, *qh = blk + 128;
                    const int8_t *sc = reinterpret_cast<const int8_t *>(blk + 192);
                    float acc = 0.0f;
                    const float *xs = X + size_t(s) * 256u;
                    for (u32 half = 0; half < 2u; ++half) {
                        for (u32 l = 0; l < 32u; ++l) {
                            const u32 is = l / 16u;
                            const uint8_t ql0 = ql[half * 64 + l], ql1 = ql[half * 64 + l + 32];
                            const uint8_t qhv = qh[half * 32 + l];
                            const int q0 = int((ql0 & 0xfu) | (((qhv >> 0) & 3u) << 4)) - 32;
                            const int q1 = int((ql1 & 0xfu) | (((qhv >> 2) & 3u) << 4)) - 32;
                            const int q2 = int((ql0 >> 4) | (((qhv >> 4) & 3u) << 4)) - 32;
                            const int q3 = int((ql1 >> 4) | (((qhv >> 6) & 3u) << 4)) - 32;
                            const int8_t *scp = sc + half * 8;
                            const float *xp = xs + half * 128;
                            acc += d * float(scp[is + 0]) * float(q0) * xp[l + 0];
                            acc += d * float(scp[is + 2]) * float(q1) * xp[l + 32];
                            acc += d * float(scp[is + 4]) * float(q2) * xp[l + 64];
                            acc += d * float(scp[is + 6]) * float(q3) * xp[l + 96];
                        }
                    }
                    Y[size_t(s) * N + r] = acc;
                }
            }
            if (sim.fault == SIM_EXPERT_WRONG) Y[5] -= 0.5f;
        } else if (name == "split64") {
            assert(wg >= 128);
            const u32 HEAD = c.a.push[0], T = c.a.push[1], H = c.a.push[2];
            const u32 KV = c.a.push[9], HK = c.a.push[10], PARTS = c.a.push[26];
            float scale;
            memcpy(&scale, &c.a.push[24], 4);
            const float *Q = reinterpret_cast<const float *>(va_ptr(c.a.buffers[0]));
            const uint16_t *K = reinterpret_cast<const uint16_t *>(va_ptr(c.a.buffers[1]));
            const uint16_t *V = reinterpret_cast<const uint16_t *>(va_ptr(c.a.buffers[2]));
            const uint16_t *M = reinterpret_cast<const uint16_t *>(va_ptr(c.a.buffers[3]));
            float *temp = reinterpret_cast<float *>(va_ptr(c.a.buffers[5]));
            for (u32 t = 0; t < T; ++t) {
                for (u32 h = 0; h < H; ++h) {
                    const u32 hk = h / (H / HK);
                    const u32 row = h + H * t;
                    for (u32 part = 0; part < PARTS; ++part) {
                        const u32 start = part * KV / PARTS, end = (part + 1) * KV / PARTS;
                        float peak = -INFINITY, sum = 0.0f, acc[64] = {};
                        for (u32 i = start; i < end; ++i) {
                            const float bias = f16_to_f32_sim(M[t * KV + i]);
                            if (std::isinf(bias) && bias < 0) continue;
                            float dotp = 0.0f;
                            for (u32 j = 0; j < HEAD; ++j)
                                dotp += Q[(h * T + t) * HEAD + j] * f16_to_f32_sim(K[(hk * KV + i) * HEAD + j]);
                            const float score = dotp * scale + bias;
                            const float m = std::max(peak, score);
                            const float old = std::exp(peak - m), w = std::exp(score - m);
                            sum = sum * old + w;
                            for (u32 j = 0; j < HEAD; ++j)
                                acc[j] = acc[j] * old + w * f16_to_f32_sim(V[(hk * KV + i) * HEAD + j]);
                            peak = m;
                        }
                        const u32 base = (row * PARTS + part) * (HEAD + 2);
                        temp[base + HEAD] = peak;
                        temp[base + HEAD + 1] = sum;
                        for (u32 j = 0; j < HEAD; ++j)
                            temp[base + j] = (sim.fault == SIM_ATTN_DROP_BARRIER && part == 2) ? 0.0f : acc[j];
                    }
                }
            }
        } else if (name == "merge64") {
            const u32 HEAD = c.a.push[0], T = c.a.push[1], H = c.a.push[2], PARTS = c.a.push[26];
            float *D = reinterpret_cast<float *>(va_ptr(c.a.buffers[4]));
            const float *temp = reinterpret_cast<const float *>(va_ptr(c.a.buffers[5]));
            for (u32 t = 0; t < T; ++t) {
                for (u32 h = 0; h < H; ++h) {
                    const u32 row = h + H * t;
                    float peak = -INFINITY, sum = 0.0f, acc[64] = {};
                    for (u32 i = 0; i < PARTS; ++i) {
                        const u32 base = (row * PARTS + i) * (HEAD + 2);
                        const float z = temp[base + HEAD + 1];
                        if (z == 0.0f) continue;
                        const float mx = temp[base + HEAD];
                        const float m = std::max(peak, mx);
                        const float old = std::exp(peak - m), w = std::exp(mx - m);
                        sum = sum * old + w * z;
                        for (u32 j = 0; j < HEAD; ++j)
                            acc[j] = acc[j] * old + w * temp[base + j];
                        peak = m;
                    }
                    for (u32 j = 0; j < HEAD; ++j)
                        D[row * HEAD + j] = sum > 0.0f ? acc[j] / sum : 0.0f;
                }
            }
            if (sim.fault == SIM_ATTN_WRONG) D[10] += 0.05f;
        } else if (name == "mv_q8_0_verify_256" || name == "mv_q8_0_tile4_2") {
            assert(wg >= 128);
            const u32 K = c.a.push[0], N = c.a.push[3];
            const uint8_t *A = va_ptr(c.a.buffers[0]);
            const float *X = reinterpret_cast<const float *>(va_ptr(c.a.buffers[1]));
            float *Y = reinterpret_cast<float *>(va_ptr(c.a.buffers[2]));
            if (sim.fault == SIM_VERIFY_NOOP) continue;
            for (u32 col = 0; col < 4u; ++col) {
                for (u32 row = 0; row < N; ++row) {
                    float acc = 0.0f;
                    for (u32 b = 0; b < K / 32u; ++b) {
                        const uint8_t *blk = A + (size_t(row) * (K / 32u) + b) * 34u;
                        uint16_t dh;
                        memcpy(&dh, blk, 2);
                        const float d = f16_to_f32_sim(dh);
                        const int8_t *qs = reinterpret_cast<const int8_t *>(blk + 2);
                        for (u32 j = 0; j < 32u; ++j)
                            acc += (d * float(qs[j])) * X[size_t(col) * K + b * 32u + j];
                    }
                    Y[size_t(col) * N + row] = acc;
                }
            }
            if (sim.fault == SIM_VERIFY_WRONG) Y[77] += 0.125f;
        } else {
            assert(false && "unexpected kernel");
        }
    }
    return 0;
}
} // extern "C"

#include "self-check.h"

int main()
{
    ba_device dev{0};
    for (int g16_pack = 0; g16_pack <= 1; ++g16_pack) {
        std::map<std::string, ba_kernel> shaders;
        sim.names.clear();
        for (const char *n : {"mm_q8_0", "id_q6_k_256_p2", "split64", "merge64",
                              g16_pack ? "mv_q8_0_tile4_2" : "mv_q8_0_verify_256"}) {
            shaders[n] = ba_kernel{};
            sim.names[&shaders[n]] = n;
        }
        sim.fault = SIM_NONE;
        sim.allocs = sim.frees = sim.resets = 0;
        sim.min_wg = UINT32_MAX;
        assert(self_check_pack(&dev, shaders));
        assert(sim.allocs == 1 && sim.frees == 1 && sim.resets == 1 && sim.min_wg >= 128);

        for (SimFault f : {SIM_MATRIX_WRONG, SIM_MATRIX_NOOP, SIM_MATRIX_GUARD_PRE,
                           SIM_MATRIX_GUARD_POST, SIM_EXPERT_WRONG, SIM_EXPERT_INVALID_ID_LEAK,
                           SIM_ATTN_WRONG, SIM_ATTN_DROP_BARRIER, SIM_VERIFY_WRONG, SIM_VERIFY_NOOP}) {
            sim.fault = f;
            const unsigned a0 = sim.allocs, f0 = sim.frees;
            assert(!self_check_pack(&dev, shaders));
            assert(sim.allocs == a0 + 1 && sim.frees == f0 + 1);
        }

        // Missing required kernel must also fail closed.
        sim.fault = SIM_NONE;
        shaders.erase("id_q6_k_256_p2");
        assert(!self_check_pack(&dev, shaders));
    }
    puts("PASS mock startup self-check (G13 & G16 packs, >=128 wg, all 10 fault modes + missing kernel)");
    return 0;
}
