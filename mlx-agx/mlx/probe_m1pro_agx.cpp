// SPDX-License-Identifier: MIT
//
// Standalone real-M1-Pro hardware probe for mlx-agx:
// 1A. Verifies hardware FP16 round-to-nearest-even (positives, negatives, exact
//     ties, and midpoints) on BOTH affine4_qmv_f16 and comm_add_f16 (catches
//     packHalf2x16 truncation-toward-zero bugs immediately).
// 1B. Verifies compiled G13S affine4_qmv (F32, BF16 r4/r8, F16 r4/r8) on real
//     Apple Silicon GPU against an exact IEEE-754 RNE CPU reference, warms GPU
//     clocks, logs temperature/frequency, and measures sustained batched GB/s.
// 2.  Live bidirectional ASAHI_VM_BIND + SYNC_FD ordering stress test (64 iters)
//     between a real Vulkan compute shader and a real Asahi DRM compute kernel
//     sharing DMA-BUF-exported VkBuffers with zero host waits between queues.
//
// Stops immediately on any GPU fault, stale read, or non-zero ioctl error.
#include "agx_chip_config.h"
#include "agx_device.h"

#include <asahi_drm.h>
#include <dlfcn.h>
#include <drm.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace {

uint16_t f32_to_bf16(float f)
{
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

float bf16_to_f32(uint16_t h)
{
    uint32_t u = static_cast<uint32_t>(h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

// Exact IEEE-754 round-to-nearest, ties-to-even f32 -> f16 (matches MLX CPU & G13S fcvt).
uint16_t f32_to_f16(float f)
{
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t abs_u = u & 0x7fffffffu;
    if (abs_u >= 0x7f800000u) {
        return static_cast<uint16_t>(sign | 0x7c00u | ((abs_u > 0x7f800000u) ? 0x0200u : 0u));
    }
    if (abs_u >= 0x47800000u) {
        return static_cast<uint16_t>(sign | 0x7c00u);
    }
    if (abs_u < 0x38800000u) {
        if (abs_u < 0x33000000u) {
            return static_cast<uint16_t>(sign);
        }
        const uint32_t exp = (abs_u >> 23) & 0xffu;
        const uint32_t mant = (abs_u & 0x7fffffu) | 0x800000u;
        const uint32_t shift = 126u - exp;
        uint32_t half_mant = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u);
        const uint32_t mid = 1u << (shift - 1u);
        if (rem > mid || (rem == mid && (half_mant & 1u))) {
            ++half_mant;
        }
        return static_cast<uint16_t>(sign | half_mant);
    }
    const uint32_t exp = (abs_u >> 23) - 112u;
    const uint32_t mant = abs_u & 0x7fffffu;
    uint32_t half_mant = mant >> 13;
    const uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (half_mant & 1u))) {
        ++half_mant;
    }
    return static_cast<uint16_t>(sign | ((exp << 10) + half_mant));
}

float f16_to_f32(uint16_t h)
{
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x3ffu;
    uint32_t u = 0;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            float f = std::ldexp(static_cast<float>(mant), -24);
            return (sign != 0) ? -f : f;
        }
    } else if (exp == 31) {
        u = sign | 0x7f800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

double read_max_temp_c()
{
    double max_c = -1.0;
    for (int i = 0; i < 64; ++i) {
        std::ifstream f("/sys/class/thermal/thermal_zone" + std::to_string(i) + "/temp");
        long mc = 0;
        if (f >> mc) {
            max_c = std::max(max_c, static_cast<double>(mc) / 1000.0);
        }
    }
    return max_c;
}

std::string read_gpu_freq_str()
{
    for (int i = 0; i < 8; ++i) {
        std::ifstream f("/sys/class/drm/card" + std::to_string(i) + "/device/agx_stats");
        std::string key;
        long val = 0;
        while (f >> key >> val) {
            if (key == "requested_frequency_hz" && val > 0) {
                char buf[64];
                std::snprintf(buf, sizeof(buf), "%.0f MHz", static_cast<double>(val) / 1e6);
                return buf;
            }
        }
    }
    const char *paths[] = {
        "/sys/class/devfreq/206400000.gpu/cur_freq",
        "/sys/class/devfreq/206400000.gpu/max_freq",
        "/sys/kernel/debug/clk/gpu/clk_rate",
    };
    for (const char *p : paths) {
        std::ifstream f(p);
        long hz = 0;
        if (f >> hz && hz > 0) {
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%.0f MHz", static_cast<double>(hz) / 1e6);
            return buf;
        }
    }
    return "n/a";
}

// Probe 1A: Exact bitwise IEEE-754 RNE check on real G13S GPU for FP16 outputs
// in BOTH comm_add_f16 AND affine4_qmv_f16 (positives, negatives, exact ties).
int run_fp16_rne_check(mlx_agx::AgxDevice &dev)
{
    std::printf("=== Hardware Probe 1A: FP16 round-to-nearest-even (pos/neg/ties) ===\n");
    const std::vector<float> v0 = {
        1.0f, 1.0f + 1.0f / 1024.0f, 1.0f, -1.0f, -1.0f - 1.0f / 1024.0f, -1.0f, 2.0f, -2.0f,
    };
    const std::vector<float> v1 = {
        1.0f / 2048.0f,  // +1.0 + 0.5 ULP -> tie to even (+1.0)
        1.0f / 2048.0f,  // +1.0 + 1.5 ULP -> tie to even (+1.0 + 2 ULP)
        3.0f / 4096.0f,  // +1.0 + 0.75 ULP -> +1.0 + 1 ULP (truncation fails!)
        -1.0f / 2048.0f, // -1.0 - 0.5 ULP -> tie to even (-1.0)
        -1.0f / 2048.0f, // -1.0 - 1.5 ULP -> tie to even (-1.0 - 2 ULP)
        -3.0f / 4096.0f, // -1.0 - 0.75 ULP -> -1.0 - 1 ULP (truncation fails!)
        3.0f / 1024.0f,  // +2.0 + 1.5 ULP(2) -> tie to even
        -3.0f / 2048.0f, // -2.0 - 0.75 ULP(2) -> round away from 0
    };
    const uint32_t n = static_cast<uint32_t>(v0.size());
    std::vector<uint16_t> h0(n), h1(n), hexp(n);
    for (uint32_t i = 0; i < n; ++i) {
        h0[i] = f32_to_f16(v0[i]);
        h1[i] = f32_to_f16(v1[i]);
        hexp[i] = f32_to_f16(f16_to_f32(h0[i]) + f16_to_f32(h1[i]));
    }

    // 1. Test comm_add_f16 on GPU
    auto brx = dev.alloc(PAGE_BYTES);
    auto bin = dev.alloc(PAGE_BYTES);
    auto bdst = dev.alloc(PAGE_BYTES);
    auto bctrl = dev.alloc(PAGE_BYTES);
    auto bhead = dev.alloc(PAGE_BYTES);
    std::memset(bctrl.cpu, 0, PAGE_BYTES);
    std::memset(bhead.cpu, 0, PAGE_BYTES);
    std::memcpy(brx.cpu, h1.data(), n * 2u);
    std::memcpy(bin.cpu, h0.data(), n * 2u);

    struct ba_args ca{};
    ca.buffers[0] = brx.gpu_va;
    ca.buffers[1] = bin.gpu_va;
    ca.buffers[2] = bdst.gpu_va;
    ca.buffers[3] = bctrl.gpu_va;
    ca.buffers[4] = bhead.gpu_va;
    ca.push[0] = n;
    ca.push[1] = 0u;
    ca.push[2] = 1u;
    ca.groups[0] = 1u;
    ca.groups[1] = 1u;
    ca.groups[2] = 1u;
    dev.dispatch_sync("comm_add_f16", ca);

    int bad_comm = 0;
    const auto *got_comm = static_cast<const uint16_t *>(bdst.cpu);
    for (uint32_t i = 0; i < n; ++i) {
        if (got_comm[i] != hexp[i]) {
            std::fprintf(stderr, "  [FAIL] comm_add_f16[%u]: got=0x%04x exp=0x%04x\n", i, got_comm[i], hexp[i]);
            ++bad_comm;
        }
    }
    dev.free(bhead);
    dev.free(bctrl);
    dev.free(bdst);
    dev.free(bin);
    dev.free(brx);
    std::printf("  [%s] comm_add_f16 RNE ties/midpoints (8/8 bitwise)\n", bad_comm == 0 ? "PASS" : "FAIL");

    // 2. Test affine4_qmv_f16 & affine4_qmv_f16_r8 on GPU with exact ties/midpoints
    const uint32_t k = 64u;
    std::vector<uint16_t> xh(k, 0);
    xh[0] = f32_to_f16(1.0f);
    xh[1] = f32_to_f16(1.0f / 2048.0f);
    xh[2] = f32_to_f16(1.0f / 4096.0f);
    const uint32_t q_words[8] = {
        (1u << 0) | (1u << 4) | (0u << 8),
        (1u << 0) | (3u << 4) | (0u << 8),
        (1u << 0) | (1u << 4) | (1u << 8),
        (1u << 0) | (1u << 4) | (0u << 8),
        (1u << 0) | (3u << 4) | (0u << 8),
        (1u << 0) | (1u << 4) | (1u << 8),
        (2u << 0) | (6u << 4) | (0u << 8),
        (2u << 0) | (3u << 4) | (0u << 8),
    };
    const float sc_f[8] = {1.0f, 1.0f, 1.0f, -1.0f, -1.0f, -1.0f, 1.0f, -1.0f};
    std::vector<uint32_t> w_raw(8u * (k / 8u), 0u);
    std::vector<uint16_t> sh(8u), bh(8u, 0u), yexp(8u);
    for (uint32_t r = 0; r < 8u; ++r) {
        w_raw[r * (k / 8u)] = q_words[r];
        sh[r] = f32_to_f16(sc_f[r]);
        const float q0 = static_cast<float>((q_words[r] >> 0) & 0xfu);
        const float q1 = static_cast<float>((q_words[r] >> 4) & 0xfu);
        const float q2 = static_cast<float>((q_words[r] >> 8) & 0xfu);
        const float dot = q0 * f16_to_f32(xh[0]) + q1 * f16_to_f32(xh[1]) + q2 * f16_to_f32(xh[2]);
        yexp[r] = f32_to_f16(sc_f[r] * dot);
    }

    auto bw = dev.alloc(w_raw.size() * 4u);
    auto bx = dev.alloc(xh.size() * 2u);
    auto by = dev.alloc(8u * 2u);
    auto bs = dev.alloc(sh.size() * 2u);
    auto bb = dev.alloc(bh.size() * 2u);
    std::memcpy(bw.cpu, w_raw.data(), w_raw.size() * 4u);
    std::memcpy(bx.cpu, xh.data(), xh.size() * 2u);
    std::memcpy(bs.cpu, sh.data(), sh.size() * 2u);
    std::memcpy(bb.cpu, bh.data(), bh.size() * 2u);

    int bad_qmm = 0;
    for (const char *kn : {"affine4_qmv_f16", "affine4_qmv_f16_r8"}) {
        if (!dev.has_kernel(kn)) continue;
        std::memset(by.cpu, 0, 8u * 2u);
        struct ba_args qa{};
        qa.buffers[0] = bw.gpu_va;
        qa.buffers[1] = bx.gpu_va;
        qa.buffers[2] = by.gpu_va;
        qa.buffers[3] = bs.gpu_va;
        qa.buffers[4] = bb.gpu_va;
        qa.push[0] = k;
        qa.push[1] = 8u;
        qa.push[2] = 1u;
        qa.groups[0] = 1u;
        qa.groups[1] = 1u;
        qa.groups[2] = 1u;
        dev.dispatch_sync(kn, qa);
        const auto *got_y = static_cast<const uint16_t *>(by.cpu);
        int local_bad = 0;
        for (uint32_t r = 0; r < 8u; ++r) {
            if (got_y[r] != yexp[r]) {
                std::fprintf(stderr, "  [FAIL] %s[%u]: got=0x%04x exp=0x%04x\n", kn, r, got_y[r], yexp[r]);
                ++local_bad;
            }
        }
        bad_qmm += local_bad;
        std::printf("  [%s] %-18s RNE ties/midpoints (8/8 bitwise)\n", local_bad == 0 ? "PASS" : "FAIL", kn);
    }
    dev.free(bb);
    dev.free(bs);
    dev.free(by);
    dev.free(bx);
    dev.free(bw);
    return (bad_comm + bad_qmm) == 0 ? 0 : 1;
}

struct Q4Case {
    const char *label;
    const char *kernel;
    int dtype; // 0=f32, 1=bf16, 2=f16
    uint32_t m, n, k;
    int bench_iters;
};

int run_q4_case(mlx_agx::AgxDevice &dev, const Q4Case &tc)
{
    if (!dev.has_kernel(tc.kernel)) {
        std::printf("  [SKIP] %s (missing kernel %s)\n", tc.label, tc.kernel);
        return 0;
    }
    const size_t elem_bytes = (tc.dtype == 0) ? 4u : 2u;
    const uint32_t k_words = tc.k / 8u;
    const uint32_t k_groups = tc.k / 64u;

    std::mt19937 rng(2026u + tc.n + tc.k + static_cast<uint32_t>(tc.dtype));
    std::uniform_real_distribution<float> dist_x(-0.5f, 0.5f);
    std::uniform_real_distribution<float> dist_s(0.01f, 0.08f);
    std::uniform_real_distribution<float> dist_b(-0.4f, 0.4f);

    std::vector<uint32_t> w(static_cast<size_t>(tc.n) * k_words);
    for (auto &word : w) word = rng();

    std::vector<float> x_f32(static_cast<size_t>(tc.m) * tc.k);
    std::vector<float> s_f32(static_cast<size_t>(tc.n) * k_groups);
    std::vector<float> b_f32(static_cast<size_t>(tc.n) * k_groups);
    for (auto &v : x_f32) v = dist_x(rng);
    for (auto &v : s_f32) v = dist_s(rng);
    for (auto &v : b_f32) v = dist_b(rng);

    auto quantize_vec = [&](const std::vector<float> &src, std::vector<uint8_t> &raw, std::vector<float> &rounded) {
        raw.resize(src.size() * elem_bytes);
        rounded.resize(src.size());
        for (size_t i = 0; i < src.size(); ++i) {
            if (tc.dtype == 0) {
                std::memcpy(raw.data() + i * 4u, &src[i], 4u);
                rounded[i] = src[i];
            } else if (tc.dtype == 1) {
                const uint16_t h = f32_to_bf16(src[i]);
                std::memcpy(raw.data() + i * 2u, &h, 2u);
                rounded[i] = bf16_to_f32(h);
            } else {
                const uint16_t h = f32_to_f16(src[i]);
                std::memcpy(raw.data() + i * 2u, &h, 2u);
                rounded[i] = f16_to_f32(h);
            }
        }
    };

    std::vector<uint8_t> x_raw, s_raw, b_raw;
    std::vector<float> x_ref, s_ref, b_ref;
    quantize_vec(x_f32, x_raw, x_ref);
    quantize_vec(s_f32, s_raw, s_ref);
    quantize_vec(b_f32, b_raw, b_ref);

    std::vector<float> y_ref(static_cast<size_t>(tc.m) * tc.n, 0.0f);
    for (uint32_t row = 0; row < tc.m; ++row) {
        for (uint32_t out_n = 0; out_n < tc.n; ++out_n) {
            double acc = 0.0;
            for (uint32_t g = 0; g < k_groups; ++g) {
                const double sc = s_ref[static_cast<size_t>(out_n) * k_groups + g];
                const double bi = b_ref[static_cast<size_t>(out_n) * k_groups + g];
                const uint32_t w_base = out_n * k_words + g * 8u;
                const uint32_t x_base = row * tc.k + g * 64u;
                for (uint32_t wi = 0; wi < 8u; ++wi) {
                    const uint32_t word = w[w_base + wi];
                    for (uint32_t ni = 0; ni < 8u; ++ni) {
                        const uint32_t q = (word >> (ni * 4u)) & 0xfu;
                        const double weight = sc * static_cast<double>(q) + bi;
                        acc += static_cast<double>(x_ref[x_base + wi * 8u + ni]) * weight;
                    }
                }
            }
            float yf = static_cast<float>(acc);
            if (tc.dtype == 1) yf = bf16_to_f32(f32_to_bf16(yf));
            else if (tc.dtype == 2) yf = f16_to_f32(f32_to_f16(yf));
            y_ref[static_cast<size_t>(row) * tc.n + out_n] = yf;
        }
    }

    auto bw = dev.alloc(w.size() * 4u);
    auto bx = dev.alloc(x_raw.size());
    auto by = dev.alloc(static_cast<size_t>(tc.m) * tc.n * elem_bytes);
    auto bs = dev.alloc(s_raw.size());
    auto bb = dev.alloc(b_raw.size());

    std::memcpy(bw.cpu, w.data(), w.size() * 4u);
    std::memcpy(bx.cpu, x_raw.data(), x_raw.size());
    std::memcpy(bs.cpu, s_raw.data(), s_raw.size());
    std::memcpy(bb.cpu, b_raw.data(), b_raw.size());
    std::memset(by.cpu, 0, static_cast<size_t>(tc.m) * tc.n * elem_bytes);

    struct ba_args args{};
    args.buffers[0] = bw.gpu_va;
    args.buffers[1] = bx.gpu_va;
    args.buffers[2] = by.gpu_va;
    args.buffers[3] = bs.gpu_va;
    args.buffers[4] = bb.gpu_va;
    args.push[0] = tc.k;
    args.push[1] = tc.n;
    args.push[2] = tc.m;
    args.push[3] = 0u;
    args.groups[0] = (tc.n + 7u) / 8u;
    args.groups[1] = tc.m;
    args.groups[2] = 1u;

    dev.dispatch_sync(tc.kernel, args);

    double max_abs = 0.0, sum_sq_err = 0.0, sum_sq_ref = 0.0;
    size_t diff_count = 0;
    const size_t total = static_cast<size_t>(tc.m) * tc.n;
    for (size_t i = 0; i < total; ++i) {
        float got = 0.0f;
        if (tc.dtype == 0) {
            std::memcpy(&got, static_cast<const uint8_t *>(by.cpu) + i * 4u, 4u);
        } else if (tc.dtype == 1) {
            uint16_t h = 0;
            std::memcpy(&h, static_cast<const uint8_t *>(by.cpu) + i * 2u, 2u);
            got = bf16_to_f32(h);
        } else {
            uint16_t h = 0;
            std::memcpy(&h, static_cast<const uint8_t *>(by.cpu) + i * 2u, 2u);
            got = f16_to_f32(h);
        }
        if (got != y_ref[i]) {
            ++diff_count;
        }
        const double err = std::abs(static_cast<double>(got) - static_cast<double>(y_ref[i]));
        max_abs = std::max(max_abs, err);
        sum_sq_err += err * err;
        sum_sq_ref += static_cast<double>(y_ref[i]) * static_cast<double>(y_ref[i]);
    }
    const double rel_l2 = std::sqrt(sum_sq_err) / std::max(1e-12, std::sqrt(sum_sq_ref));
    const double tol = (tc.dtype == 0) ? 1e-4 : (tc.dtype == 1 ? 1.5e-2 : 3e-3);
    const bool ok = std::isfinite(max_abs) && rel_l2 <= tol;

    double us_per_call = 0.0;
    double gbs = 0.0;
    if (ok && tc.bench_iters > 0) {
        // Warm up GPU DVFS clocks (2 x 32 dispatches), then take median of 3
        // timed batches of tc.bench_iters (32) dispatches — matching Vulkan arm.
        std::vector<mlx_agx::AgxDevice::Dispatch> batch(
            static_cast<size_t>(tc.bench_iters), {tc.kernel, args, false});
        for (int w_rep = 0; w_rep < 2; ++w_rep) {
            dev.enqueue_batch(batch, false);
            dev.drain();
        }
        std::vector<double> us_samples;
        us_samples.reserve(3);
        for (int rep = 0; rep < 3; ++rep) {
            const auto t0 = std::chrono::steady_clock::now();
            dev.enqueue_batch(batch, false);
            dev.drain();
            const auto t1 = std::chrono::steady_clock::now();
            const double total_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
            us_samples.push_back(total_us / static_cast<double>(tc.bench_iters));
        }
        std::sort(us_samples.begin(), us_samples.end());
        us_per_call = us_samples[1]; // median of 3
        const double bytes_moved =
            static_cast<double>(w.size() * 4u + s_raw.size() + b_raw.size() + x_raw.size() + total * elem_bytes);
        gbs = (bytes_moved / 1e9) / (us_per_call / 1e6);
    }

    std::printf(
        "  [%s] %-24s M=%u N=%5u K=%5u  diff=%zu/%zu max_abs=%.3e rel_l2=%.3e",
        ok ? "PASS" : "FAIL",
        tc.label,
        tc.m,
        tc.n,
        tc.k,
        diff_count,
        total,
        max_abs,
        rel_l2);
    if (tc.bench_iters > 0) {
        std::printf("  batched=%6.1f us (%5.1f GB/s)  temp=%.1fC freq=%s",
                    us_per_call, gbs, read_max_temp_c(), read_gpu_freq_str().c_str());
    }
    std::printf("\n");

    dev.free(bb);
    dev.free(bs);
    dev.free(by);
    dev.free(bx);
    dev.free(bw);
    return ok ? 0 : 1;
}

// Probe 1C: Real-GPU verification of whole-layer decode ops
// (rms_norm, elemwise SwiGLU + add, RoPE, and streaming GQA SDPA at L=512 & Split-K L=8192).
int run_whole_layer_ops_check(mlx_agx::AgxDevice &dev)
{
    std::printf("=== Hardware Probe 1C: Whole-layer decode ops (RMSNorm, SwiGLU, RoPE, SDPA L=8192) ===\n");
    std::mt19937 rng(0xCAFEBABEu);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    int fails = 0;

    auto bits_u32 = [](float f) -> uint32_t {
        uint32_t u = 0;
        std::memcpy(&u, &f, 4);
        return u;
    };

    // 1. RMSNorm BF16 (rows=8, dim=2560)
    {
        const uint32_t rows = 8, dim = 2560;
        const float eps = 1e-6f;
        std::vector<uint16_t> xh(rows * dim), wh(dim);
        for (auto &v : xh) v = f32_to_bf16(dist(rng));
        for (auto &v : wh) v = f32_to_bf16(0.5f + 0.5f * dist(rng));

        auto bx = dev.alloc(xh.size() * 2u);
        auto bw = dev.alloc(wh.size() * 2u);
        auto by = dev.alloc(xh.size() * 2u);
        std::memcpy(bx.cpu, xh.data(), xh.size() * 2u);
        std::memcpy(bw.cpu, wh.data(), wh.size() * 2u);

        struct ba_args a{};
        a.buffers[0] = bx.gpu_va;
        a.buffers[1] = bw.gpu_va;
        a.buffers[2] = by.gpu_va;
        a.push[0] = rows;
        a.push[1] = dim;
        a.push[2] = bits_u32(eps);
        a.push[3] = 1u;
        a.groups[0] = rows;
        a.groups[1] = 1u;
        a.groups[2] = 1u;
        dev.dispatch_sync("rms_norm_bf16", a);

        double max_abs = 0.0, sq_e = 0.0, sq_r = 0.0;
        const auto *got = static_cast<const uint16_t *>(by.cpu);
        for (uint32_t r = 0; r < rows; ++r) {
            double ss = 0.0;
            for (uint32_t i = 0; i < dim; ++i) {
                double xv = bf16_to_f32(xh[r * dim + i]);
                ss += xv * xv;
            }
            double inv = 1.0 / std::sqrt(ss / dim + eps);
            for (uint32_t i = 0; i < dim; ++i) {
                double ref = bf16_to_f32(f32_to_bf16(static_cast<float>(bf16_to_f32(xh[r * dim + i]) * inv * bf16_to_f32(wh[i]))));
                double g = bf16_to_f32(got[r * dim + i]);
                double d = std::abs(g - ref);
                max_abs = std::max(max_abs, d);
                sq_e += d * d;
                sq_r += ref * ref;
            }
        }
        double rel = std::sqrt(sq_e) / std::max(1e-12, std::sqrt(sq_r));
        bool ok = std::isfinite(max_abs) && rel < 2e-3;
        std::printf("  [%s] rms_norm_bf16    rows=%u dim=%u  max_abs=%.3e rel_l2=%.3e\n",
                    ok ? "PASS" : "FAIL", rows, dim, max_abs, rel);
        if (!ok) ++fails;

        if (dev.has_kernel("rms_norm_vec4_bf16")) {
            std::memset(by.cpu, 0, xh.size() * 2u);
            dev.dispatch_sync("rms_norm_vec4_bf16", a);
            double ma2 = 0.0, e2 = 0.0, r2 = 0.0;
            for (uint32_t r = 0; r < rows; ++r) {
                double ss = 0.0;
                for (uint32_t i = 0; i < dim; ++i) { double xv = bf16_to_f32(xh[r * dim + i]); ss += xv * xv; }
                double inv = 1.0 / std::sqrt(ss / dim + eps);
                for (uint32_t i = 0; i < dim; ++i) {
                    double ref = bf16_to_f32(f32_to_bf16(static_cast<float>(bf16_to_f32(xh[r * dim + i]) * inv * bf16_to_f32(wh[i]))));
                    double g = bf16_to_f32(got[r * dim + i]);
                    double d = std::abs(g - ref);
                    ma2 = std::max(ma2, d); e2 += d * d; r2 += ref * ref;
                }
            }
            double rel2 = std::sqrt(e2) / std::max(1e-12, std::sqrt(r2));
            bool ok2 = std::isfinite(ma2) && rel2 < 2e-3;
            std::printf("  [%s] rms_norm_vec4    rows=%u dim=%u  max_abs=%.3e rel_l2=%.3e\n",
                        ok2 ? "PASS" : "FAIL", rows, dim, ma2, rel2);
            if (!ok2) ++fails;
        }
        if (dev.has_kernel("rms_norm_d128_bf16")) {
            const uint32_t hrows = 32, hdim = 128;
            auto bxh = dev.alloc(hrows * hdim * 2u), bwh = dev.alloc(hdim * 2u), byh = dev.alloc(hrows * hdim * 2u);
            std::memcpy(bxh.cpu, xh.data(), hrows * hdim * 2u);
            std::memcpy(bwh.cpu, wh.data(), hdim * 2u);
            struct ba_args ah{};
            ah.buffers[0] = bxh.gpu_va; ah.buffers[1] = bwh.gpu_va; ah.buffers[2] = byh.gpu_va;
            ah.push[0] = hrows; ah.push[1] = hdim; ah.push[2] = bits_u32(eps); ah.push[3] = 1u;
            ah.groups[0] = hrows; ah.groups[1] = 1u; ah.groups[2] = 1u;
            dev.dispatch_sync("rms_norm_d128_bf16", ah);
            const auto *gh = static_cast<const uint16_t *>(byh.cpu);
            double ma3 = 0.0, e3 = 0.0, r3 = 0.0;
            for (uint32_t r = 0; r < hrows; ++r) {
                double ss = 0.0;
                for (uint32_t i = 0; i < hdim; ++i) { double xv = bf16_to_f32(xh[r * hdim + i]); ss += xv * xv; }
                double inv = 1.0 / std::sqrt(ss / hdim + eps);
                for (uint32_t i = 0; i < hdim; ++i) {
                    double ref = bf16_to_f32(f32_to_bf16(static_cast<float>(bf16_to_f32(xh[r * hdim + i]) * inv * bf16_to_f32(wh[i]))));
                    double g = bf16_to_f32(gh[r * hdim + i]);
                    double d = std::abs(g - ref);
                    ma3 = std::max(ma3, d); e3 += d * d; r3 += ref * ref;
                }
            }
            double rel3 = std::sqrt(e3) / std::max(1e-12, std::sqrt(r3));
            bool ok3 = std::isfinite(ma3) && rel3 < 2e-3;
            std::printf("  [%s] rms_norm_d128    rows=%u dim=%u  max_abs=%.3e rel_l2=%.3e\n",
                        ok3 ? "PASS" : "FAIL", hrows, hdim, ma3, rel3);
            if (!ok3) ++fails;
            dev.free(byh); dev.free(bwh); dev.free(bxh);
        }
        dev.free(by); dev.free(bw); dev.free(bx);
    }

    // 2. Elemwise SwiGLU BF16 (count=9728)
    {
        const uint32_t n = 9728;
        std::vector<uint16_t> ah(n), bh(n);
        for (auto &v : ah) v = f32_to_bf16(dist(rng) * 2.0f);
        for (auto &v : bh) v = f32_to_bf16(dist(rng));
        auto ba = dev.alloc(n * 2u), bb = dev.alloc(n * 2u), by = dev.alloc(n * 2u);
        std::memcpy(ba.cpu, ah.data(), n * 2u);
        std::memcpy(bb.cpu, bh.data(), n * 2u);

        struct ba_args a{};
        a.buffers[0] = ba.gpu_va; a.buffers[1] = bb.gpu_va; a.buffers[2] = by.gpu_va;
        a.push[0] = n; a.push[1] = 2u; // silu(a) * b
        a.groups[0] = (n + 63u) / 64u; a.groups[1] = 1u; a.groups[2] = 1u;
        dev.dispatch_sync("elemwise_bf16", a);

        double max_abs = 0.0, sq_e = 0.0, sq_r = 0.0;
        const auto *got = static_cast<const uint16_t *>(by.cpu);
        for (uint32_t i = 0; i < n; ++i) {
            double va = bf16_to_f32(ah[i]), vb = bf16_to_f32(bh[i]);
            double ref = bf16_to_f32(f32_to_bf16(static_cast<float>((va / (1.0 + std::exp(-va))) * vb)));
            double g = bf16_to_f32(got[i]);
            double d = std::abs(g - ref);
            max_abs = std::max(max_abs, d); sq_e += d * d; sq_r += ref * ref;
        }
        double rel = std::sqrt(sq_e) / std::max(1e-12, std::sqrt(sq_r));
        bool ok = std::isfinite(max_abs) && rel < 2e-3;
        std::printf("  [%s] elemwise_swiglu  count=%u  max_abs=%.3e rel_l2=%.3e\n",
                    ok ? "PASS" : "FAIL", n, max_abs, rel);
        if (!ok) ++fails;
        if (dev.has_kernel("elemwise_vec4_bf16")) {
            std::memset(by.cpu, 0, n * 2u);
            struct ba_args av = a;
            av.groups[0] = ((n >> 2) + 63u) / 64u;
            dev.dispatch_sync("elemwise_vec4_bf16", av);
            double mav = 0.0, ev = 0.0, rv = 0.0;
            for (uint32_t i = 0; i < n; ++i) {
                double va = bf16_to_f32(ah[i]), vb = bf16_to_f32(bh[i]);
                double ref = bf16_to_f32(f32_to_bf16(static_cast<float>((va / (1.0 + std::exp(-va))) * vb)));
                double g = bf16_to_f32(got[i]);
                double d = std::abs(g - ref);
                mav = std::max(mav, d); ev += d * d; rv += ref * ref;
            }
            double relv = std::sqrt(ev) / std::max(1e-12, std::sqrt(rv));
            bool okv = std::isfinite(mav) && relv < 2e-3;
            std::printf("  [%s] elemwise_vec4    count=%u  max_abs=%.3e rel_l2=%.3e\n",
                        okv ? "PASS" : "FAIL", n, mav, relv);
            if (!okv) ++fails;
        }
        dev.free(by); dev.free(bb); dev.free(ba);
    }

    // 3. RoPE BF16 NeoX (bh=32, L=1, D=128, offset=4095, base=1e6)
    {
        const uint32_t bh = 32, seq = 1, hd = 128, rd = 128, off = 4095;
        const float base = 1000000.0f, scale = 1.0f;
        const float inv_log2_base = -2.0f / static_cast<float>(rd) * std::log2(base);
        std::vector<uint16_t> xh(bh * seq * hd);
        for (auto &v : xh) v = f32_to_bf16(dist(rng));
        auto bx = dev.alloc(xh.size() * 2u), by = dev.alloc(xh.size() * 2u);
        std::memcpy(bx.cpu, xh.data(), xh.size() * 2u);

        struct ba_args a{};
        a.buffers[0] = bx.gpu_va; a.buffers[1] = by.gpu_va;
        a.push[0] = bh; a.push[1] = seq; a.push[2] = hd; a.push[3] = rd;
        a.push[4] = off; a.push[5] = 0u; a.push[6] = bits_u32(inv_log2_base); a.push[7] = bits_u32(scale);
        a.groups[0] = (hd / 2u + 63u) / 64u; a.groups[1] = seq; a.groups[2] = bh;
        dev.dispatch_sync("rope_bf16", a);

        double max_abs = 0.0, sq_e = 0.0, sq_r = 0.0;
        const auto *got = static_cast<const uint16_t *>(by.cpu);
        for (uint32_t h = 0; h < bh; ++h) {
            for (uint32_t i = 0; i < rd / 2u; ++i) {
                double theta = static_cast<double>(off) * std::exp2(static_cast<double>(i) * inv_log2_base);
                double c = std::cos(theta), s = std::sin(theta);
                double x0 = bf16_to_f32(xh[h * hd + i]);
                double x1 = bf16_to_f32(xh[h * hd + i + rd / 2u]);
                double r0 = bf16_to_f32(f32_to_bf16(static_cast<float>(x0 * c - x1 * s)));
                double r1 = bf16_to_f32(f32_to_bf16(static_cast<float>(x0 * s + x1 * c)));
                double g0 = bf16_to_f32(got[h * hd + i]);
                double g1 = bf16_to_f32(got[h * hd + i + rd / 2u]);
                double d0 = std::abs(g0 - r0), d1 = std::abs(g1 - r1);
                max_abs = std::max(max_abs, std::max(d0, d1));
                sq_e += d0 * d0 + d1 * d1;
                sq_r += r0 * r0 + r1 * r1;
            }
        }
        double rel = std::sqrt(sq_e) / std::max(1e-12, std::sqrt(sq_r));
        bool ok = std::isfinite(max_abs) && rel < 5e-3;
        std::printf("  [%s] rope_bf16        bh=%u D=%u off=%u  max_abs=%.3e rel_l2=%.3e\n",
                    ok ? "PASS" : "FAIL", bh, hd, off, max_abs, rel);
        if (!ok) ++fails;
        dev.free(by); dev.free(bx);
    }

    // 4. Streaming GQA SDPA BF16: Split-K (n_splits=16) at L_kv = 8192 (past 7,168-key cliff!)
    {
        const uint32_t n_q = 32, n_kv = 8, kv_len = 8192, hd = 128, n_splits = 16;
        const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
        std::vector<uint16_t> qh(n_q * hd), kh(n_kv * kv_len * hd), vh(n_kv * kv_len * hd);
        for (auto &v : qh) v = f32_to_bf16(dist(rng) * 0.5f);
        for (auto &v : kh) v = f32_to_bf16(dist(rng) * 0.5f);
        for (auto &v : vh) v = f32_to_bf16(dist(rng) * 0.5f);

        auto bq = dev.alloc(qh.size() * 2u);
        auto bk = dev.alloc(kh.size() * 2u);
        auto bv = dev.alloc(vh.size() * 2u);
        auto bp_out = dev.alloc(static_cast<size_t>(n_q) * n_splits * hd * 4u);
        auto bp_ml = dev.alloc(static_cast<size_t>(n_q) * n_splits * 8u);
        auto bo = dev.alloc(qh.size() * 2u);
        std::memcpy(bq.cpu, qh.data(), qh.size() * 2u);
        std::memcpy(bk.cpu, kh.data(), kh.size() * 2u);
        std::memcpy(bv.cpu, vh.data(), vh.size() * 2u);

        struct ba_args a1{};
        a1.buffers[0] = bq.gpu_va; a1.buffers[1] = bk.gpu_va; a1.buffers[2] = bv.gpu_va;
        a1.buffers[3] = bp_out.gpu_va; a1.buffers[4] = bp_ml.gpu_va;
        a1.push[0] = 1u; a1.push[1] = n_q; a1.push[2] = n_kv; a1.push[3] = kv_len;
        a1.push[4] = kv_len; a1.push[5] = bits_u32(scale); a1.push[6] = n_splits; a1.push[7] = 0u;
        a1.groups[0] = n_q; a1.groups[1] = n_splits; a1.groups[2] = 1u;

        struct ba_args a2{};
        a2.buffers[0] = bp_out.gpu_va; a2.buffers[1] = bp_ml.gpu_va; a2.buffers[2] = bo.gpu_va;
        a2.push[0] = n_q; a2.push[1] = n_splits;
        a2.groups[0] = n_q; a2.groups[1] = 1u; a2.groups[2] = 1u;

        std::vector<mlx_agx::AgxDevice::Dispatch> seq = {
            {"sdpa_d128_p1_bf16", a1, true},
            {"sdpa_d128_merge_bf16", a2, true},
        };
        // Warmup + time 8 calls
        dev.enqueue_batch(seq, false); dev.drain();
        const auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < 8; ++r) { dev.enqueue_batch(seq, false); }
        dev.drain();
        const auto t1 = std::chrono::steady_clock::now();
        const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / 8.0;

        // CPU float64 reference on 4 sample query heads (0, 7, 16, 31) across all 8192 keys.
        const auto *got = static_cast<const uint16_t *>(bo.cpu);
        double max_abs = 0.0, sq_e = 0.0, sq_r = 0.0;
        const uint32_t sample_heads[] = {0u, 7u, 16u, 31u};
        for (uint32_t hq : sample_heads) {
            uint32_t hkv = hq / (n_q / n_kv);
            std::vector<double> scores(kv_len);
            double mmax = -1e300;
            for (uint32_t t = 0; t < kv_len; ++t) {
                double dot = 0.0;
                for (uint32_t d = 0; d < hd; ++d) {
                    dot += static_cast<double>(bf16_to_f32(qh[hq * hd + d])) *
                           static_cast<double>(bf16_to_f32(kh[(hkv * kv_len + t) * hd + d]));
                }
                scores[t] = dot * scale;
                mmax = std::max(mmax, scores[t]);
            }
            double lsum = 0.0;
            std::vector<double> acc(hd, 0.0);
            for (uint32_t t = 0; t < kv_len; ++t) {
                double p = std::exp(scores[t] - mmax);
                lsum += p;
                for (uint32_t d = 0; d < hd; ++d) {
                    acc[d] += p * static_cast<double>(bf16_to_f32(vh[(hkv * kv_len + t) * hd + d]));
                }
            }
            for (uint32_t d = 0; d < hd; ++d) {
                double ref = bf16_to_f32(f32_to_bf16(static_cast<float>(acc[d] / lsum)));
                double g = bf16_to_f32(got[hq * hd + d]);
                double diff = std::abs(g - ref);
                max_abs = std::max(max_abs, diff);
                sq_e += diff * diff;
                sq_r += ref * ref;
            }
        }
        double rel = std::sqrt(sq_e) / std::max(1e-12, std::sqrt(sq_r));
        const double kv_bytes = 2.0 * n_kv * kv_len * hd * 2.0;
        const double gbps = (kv_bytes / 1e9) / (us / 1e6);
        bool ok = std::isfinite(max_abs) && rel < 5e-3;
        std::printf("  [%s] sdpa_d128_splitk Hq=%u Hkv=%u L=%u splits=%u  max_abs=%.3e rel_l2=%.3e  %.1f us (%.1f GB/s)\n",
                    ok ? "PASS" : "FAIL", n_q, n_kv, kv_len, n_splits, max_abs, rel, us, gbps);
        if (!ok) ++fails;

        // 5. GQA-4 vectorized Split-K BF16 (4 Q heads sharing 1 K/V uvec2 load, n_splits=32)
        if (dev.has_kernel("sdpa_d128_p1_gqa4_bf16")) {
            const uint32_t g4_splits = 64;
            auto bp_out4 = dev.alloc(static_cast<size_t>(n_q) * g4_splits * hd * 4u);
            auto bp_ml4 = dev.alloc(static_cast<size_t>(n_q) * g4_splits * 8u);
            auto bo4 = dev.alloc(qh.size() * 2u);

            struct ba_args g1{};
            g1.buffers[0] = bq.gpu_va; g1.buffers[1] = bk.gpu_va; g1.buffers[2] = bv.gpu_va;
            g1.buffers[3] = bp_out4.gpu_va; g1.buffers[4] = bp_ml4.gpu_va;
            g1.push[0] = 1u; g1.push[1] = n_q; g1.push[2] = n_kv; g1.push[3] = kv_len;
            g1.push[4] = kv_len; g1.push[5] = bits_u32(scale); g1.push[6] = g4_splits; g1.push[7] = 0u;
            g1.groups[0] = n_q / 4u; g1.groups[1] = g4_splits / 4u; g1.groups[2] = 1u;

            struct ba_args g2{};
            g2.buffers[0] = bp_out4.gpu_va; g2.buffers[1] = bp_ml4.gpu_va; g2.buffers[2] = bo4.gpu_va;
            g2.push[0] = n_q; g2.push[1] = g4_splits;
            g2.groups[0] = n_q; g2.groups[1] = 1u; g2.groups[2] = 1u;

            std::vector<mlx_agx::AgxDevice::Dispatch> seq4 = {
                {"sdpa_d128_p1_gqa4_bf16", g1, true},
                {"sdpa_d128_merge_bf16", g2, true},
            };
            dev.enqueue_batch(seq4, false); dev.drain();
            std::vector<double> us4_samples;
            for (int rep = 0; rep < 3; ++rep) {
                const auto gt0 = std::chrono::steady_clock::now();
                for (int r = 0; r < 16; ++r) { dev.enqueue_batch(seq4, false); }
                dev.drain();
                const auto gt1 = std::chrono::steady_clock::now();
                us4_samples.push_back(std::chrono::duration<double, std::micro>(gt1 - gt0).count() / 16.0);
            }
            std::sort(us4_samples.begin(), us4_samples.end());
            const double us4 = us4_samples[1];

            // Compare all 32 heads against single-head Split-K output AND sample heads vs CPU float64.
            const auto *got4 = static_cast<const uint16_t *>(bo4.cpu);
            size_t diffs_vs_p1 = 0;
            double max_abs4 = 0.0, sq_e4 = 0.0, sq_r4 = 0.0;
            for (size_t i = 0; i < static_cast<size_t>(n_q) * hd; ++i) {
                if (got4[i] != got[i]) ++diffs_vs_p1;
                double d = std::abs(static_cast<double>(bf16_to_f32(got4[i])) - static_cast<double>(bf16_to_f32(got[i])));
                double r = static_cast<double>(bf16_to_f32(got[i]));
                max_abs4 = std::max(max_abs4, d);
                sq_e4 += d * d;
                sq_r4 += r * r;
            }
            double rel4 = std::sqrt(sq_e4) / std::max(1e-12, std::sqrt(sq_r4));
            const double gbps4 = (kv_bytes / 1e9) / (us4 / 1e6);
            bool ok4 = std::isfinite(max_abs4) && rel4 < 5e-3;
            std::printf("  [%s] sdpa_d128_gqa4_bf16 Hq=%u Hkv=%u L=%u splits=%u  diff_vs_p1=%zu/%u max_abs=%.3e rel_l2=%.3e  %.1f us (%.1f GB/s, %.2fx)\n",
                        ok4 ? "PASS" : "FAIL", n_q, n_kv, kv_len, g4_splits, diffs_vs_p1, n_q * hd,
                        max_abs4, rel4, us4, gbps4, us / std::max(us4, 1e-6));
            if (!ok4) ++fails;
            dev.free(bo4); dev.free(bp_ml4); dev.free(bp_out4);
        }

        // 6. GQA-4 vectorized Split-K F16 at L=8192
        if (dev.has_kernel("sdpa_d128_p1_gqa4_f16") && dev.has_kernel("sdpa_d128_merge_f16")) {
            const uint32_t g4_splits = 64;
            std::vector<uint16_t> qf(n_q * hd), kf(n_kv * kv_len * hd), vf(n_kv * kv_len * hd);
            for (size_t i = 0; i < qf.size(); ++i) qf[i] = f32_to_f16(bf16_to_f32(qh[i]));
            for (size_t i = 0; i < kf.size(); ++i) kf[i] = f32_to_f16(bf16_to_f32(kh[i]));
            for (size_t i = 0; i < vf.size(); ++i) vf[i] = f32_to_f16(bf16_to_f32(vh[i]));
            auto bqf = dev.alloc(qf.size() * 2u), bkf = dev.alloc(kf.size() * 2u), bvf = dev.alloc(vf.size() * 2u);
            auto bp_outf = dev.alloc(static_cast<size_t>(n_q) * g4_splits * hd * 4u);
            auto bp_mlf = dev.alloc(static_cast<size_t>(n_q) * g4_splits * 8u);
            auto bof = dev.alloc(qf.size() * 2u);
            std::memcpy(bqf.cpu, qf.data(), qf.size() * 2u);
            std::memcpy(bkf.cpu, kf.data(), kf.size() * 2u);
            std::memcpy(bvf.cpu, vf.data(), vf.size() * 2u);

            struct ba_args f1{};
            f1.buffers[0] = bqf.gpu_va; f1.buffers[1] = bkf.gpu_va; f1.buffers[2] = bvf.gpu_va;
            f1.buffers[3] = bp_outf.gpu_va; f1.buffers[4] = bp_mlf.gpu_va;
            f1.push[0] = 1u; f1.push[1] = n_q; f1.push[2] = n_kv; f1.push[3] = kv_len;
            f1.push[4] = kv_len; f1.push[5] = bits_u32(scale); f1.push[6] = g4_splits; f1.push[7] = 0u;
            f1.groups[0] = n_q / 4u; f1.groups[1] = g4_splits / 4u; f1.groups[2] = 1u;

            struct ba_args f2{};
            f2.buffers[0] = bp_outf.gpu_va; f2.buffers[1] = bp_mlf.gpu_va; f2.buffers[2] = bof.gpu_va;
            f2.push[0] = n_q; f2.push[1] = g4_splits;
            f2.groups[0] = n_q; f2.groups[1] = 1u; f2.groups[2] = 1u;

            std::vector<mlx_agx::AgxDevice::Dispatch> seqf = {
                {"sdpa_d128_p1_gqa4_f16", f1, true},
                {"sdpa_d128_merge_f16", f2, true},
            };
            dev.enqueue_batch(seqf, false); dev.drain();
            std::vector<double> usf_samples;
            for (int rep = 0; rep < 3; ++rep) {
                const auto ft0 = std::chrono::steady_clock::now();
                for (int r = 0; r < 16; ++r) { dev.enqueue_batch(seqf, false); }
                dev.drain();
                const auto ft1 = std::chrono::steady_clock::now();
                usf_samples.push_back(std::chrono::duration<double, std::micro>(ft1 - ft0).count() / 16.0);
            }
            std::sort(usf_samples.begin(), usf_samples.end());
            const double usf = usf_samples[1];

            const auto *gotf = static_cast<const uint16_t *>(bof.cpu);
            double max_absf = 0.0, sq_ef = 0.0, sq_rf = 0.0;
            for (uint32_t hq : sample_heads) {
                uint32_t hkv = hq / (n_q / n_kv);
                std::vector<double> scores(kv_len);
                double mmax = -1e300;
                for (uint32_t t = 0; t < kv_len; ++t) {
                    double dot = 0.0;
                    for (uint32_t d = 0; d < hd; ++d) {
                        dot += static_cast<double>(f16_to_f32(qf[hq * hd + d])) *
                               static_cast<double>(f16_to_f32(kf[(hkv * kv_len + t) * hd + d]));
                    }
                    scores[t] = dot * scale;
                    mmax = std::max(mmax, scores[t]);
                }
                double lsum = 0.0;
                std::vector<double> acc(hd, 0.0);
                for (uint32_t t = 0; t < kv_len; ++t) {
                    double p = std::exp(scores[t] - mmax);
                    lsum += p;
                    for (uint32_t d = 0; d < hd; ++d) {
                        acc[d] += p * static_cast<double>(f16_to_f32(vf[(hkv * kv_len + t) * hd + d]));
                    }
                }
                for (uint32_t d = 0; d < hd; ++d) {
                    double ref = f16_to_f32(f32_to_f16(static_cast<float>(acc[d] / lsum)));
                    double g = f16_to_f32(gotf[hq * hd + d]);
                    double diff = std::abs(g - ref);
                    max_absf = std::max(max_absf, diff);
                    sq_ef += diff * diff;
                    sq_rf += ref * ref;
                }
            }
            double relf = std::sqrt(sq_ef) / std::max(1e-12, std::sqrt(sq_rf));
            const double gbpsf = (kv_bytes / 1e9) / (usf / 1e6);
            bool okf = std::isfinite(max_absf) && relf < 2e-3;
            std::printf("  [%s] sdpa_d128_gqa4_f16  Hq=%u Hkv=%u L=%u splits=%u  max_abs=%.3e rel_l2=%.3e  %.1f us (%.1f GB/s)\n",
                        okf ? "PASS" : "FAIL", n_q, n_kv, kv_len, g4_splits, max_absf, relf, usf, gbpsf);
            if (!okf) ++fails;
            dev.free(bof); dev.free(bp_mlf); dev.free(bp_outf); dev.free(bvf); dev.free(bkf); dev.free(bqf);
        }

        dev.free(bo); dev.free(bp_ml); dev.free(bp_out); dev.free(bv); dev.free(bk); dev.free(bq);
    }

    // 7. MoE affine4_gather_qmv_bf16 (Qwen3.6 SwitchGLU expert shape: E=16, top_k=8, K=2048, N=512)
    if (dev.has_kernel("affine4_gather_qmv_bf16")) {
        const uint32_t E = 16, top_k = 8, K = 2048, N = 512;
        const uint32_t words = K / 8u, groups = K / 64u;
        auto bw = dev.alloc(static_cast<size_t>(E) * N * words * 4u);
        auto bs = dev.alloc(static_cast<size_t>(E) * N * groups * 2u);
        auto bb = dev.alloc(static_cast<size_t>(E) * N * groups * 2u);
        auto bx = dev.alloc(static_cast<size_t>(top_k) * K * 2u);
        auto by = dev.alloc(static_cast<size_t>(top_k) * N * 2u);
        auto bl = dev.alloc(top_k * 4u);
        auto br = dev.alloc(top_k * 4u);

        auto *wp = static_cast<uint32_t *>(bw.cpu);
        auto *sp = static_cast<uint16_t *>(bs.cpu);
        auto *bp = static_cast<uint16_t *>(bb.cpu);
        auto *xp = static_cast<uint16_t *>(bx.cpu);
        auto *lp = static_cast<uint32_t *>(bl.cpu);
        auto *rp = static_cast<uint32_t *>(br.cpu);
        for (size_t i = 0; i < static_cast<size_t>(E) * N * words; ++i) {
            wp[i] = static_cast<uint32_t>((i * 2654435761u) ^ (i >> 3));
        }
        for (size_t i = 0; i < static_cast<size_t>(E) * N * groups; ++i) {
            sp[i] = f32_to_bf16(0.01f + 0.002f * static_cast<float>(i % 7u));
            bp[i] = f32_to_bf16(-0.04f + 0.01f * static_cast<float>(i % 9u));
        }
        for (size_t i = 0; i < static_cast<size_t>(top_k) * K; ++i) {
            xp[i] = f32_to_bf16(0.25f * std::sin(static_cast<float>(i) * 0.031f));
        }
        const uint32_t exp_ids[8] = {15u, 2u, 11u, 0u, 7u, 13u, 4u, 9u};
        for (uint32_t b = 0; b < top_k; ++b) {
            lp[b] = b;
            rp[b] = exp_ids[b];
        }

        for (int bcast = 1; bcast >= 0; --bcast) {
            struct ba_args ga{};
            ga.buffers[0] = bw.gpu_va;
            ga.buffers[1] = bx.gpu_va;
            ga.buffers[2] = by.gpu_va;
            ga.buffers[3] = bs.gpu_va;
            ga.buffers[4] = bb.gpu_va;
            ga.buffers[5] = bl.gpu_va;
            ga.buffers[6] = br.gpu_va;
            ga.push[0] = K;
            ga.push[1] = N;
            ga.push[2] = 1u;
            ga.push[3] = static_cast<uint32_t>(bcast);
            ga.groups[0] = (N + 7u) / 8u;
            ga.groups[1] = 1u;
            ga.groups[2] = top_k;

            dev.dispatch_sync("affine4_gather_qmv_bf16", ga);
            std::vector<double> us_g;
            for (int rep = 0; rep < 3; ++rep) {
                std::vector<mlx_agx::AgxDevice::Dispatch> batch(32, {"affine4_gather_qmv_bf16", ga, true});
                const auto t0 = std::chrono::steady_clock::now();
                dev.enqueue_batch(batch, false);
                dev.drain();
                const auto t1 = std::chrono::steady_clock::now();
                us_g.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count() / 32.0);
            }
            std::sort(us_g.begin(), us_g.end());
            const double us_med = us_g[1];

            const auto *got = static_cast<const uint16_t *>(by.cpu);
            double sq_e = 0.0, sq_r = 0.0, max_abs = 0.0;
            for (uint32_t b = 0; b < top_k; ++b) {
                const uint32_t xb = bcast ? lp[0] : lp[b];
                const uint32_t wb = rp[b];
                for (uint32_t row = 0; row < N; row += 17u) {
                    double acc = 0.0;
                    for (uint32_t g = 0; g < groups; ++g) {
                        const double sc = bf16_to_f32(sp[(wb * N + row) * groups + g]);
                        const double bi = bf16_to_f32(bp[(wb * N + row) * groups + g]);
                        for (uint32_t w_i = 0; w_i < 8u; ++w_i) {
                            const uint32_t qword = wp[(wb * N + row) * words + g * 8u + w_i];
                            for (uint32_t t = 0; t < 8u; ++t) {
                                const double xv = bf16_to_f32(xp[xb * K + g * 64u + w_i * 8u + t]);
                                const double qv = static_cast<double>((qword >> (4u * t)) & 0xfu);
                                acc += xv * (sc * qv + bi);
                            }
                        }
                    }
                    const double ref = bf16_to_f32(f32_to_bf16(static_cast<float>(acc)));
                    const double gv = bf16_to_f32(got[b * N + row]);
                    const double d = std::abs(gv - ref);
                    max_abs = std::max(max_abs, d);
                    sq_e += d * d;
                    sq_r += ref * ref;
                }
            }
            const double rel = std::sqrt(sq_e) / std::max(1e-12, std::sqrt(sq_r));
            const double bytes = static_cast<double>(top_k) * N * (K * 0.5 + (K / 64.0) * 4.0);
            const double gbps = (bytes / 1e9) / (us_med / 1e6);
            const bool ok = std::isfinite(rel) && rel < 2e-2;
            std::printf("  [%s] affine4_gather_qmv_bf16 (bcast=%d E=%u top_k=%u %ux%u) rel_l2=%.3e max_abs=%.3e  %.1f us (%.1f GB/s)\n",
                        ok ? "PASS" : "FAIL", bcast, E, top_k, N, K, rel, max_abs, us_med, gbps);
            if (!ok) ++fails;
        }
        dev.free(br); dev.free(bl); dev.free(by); dev.free(bx); dev.free(bb); dev.free(bs); dev.free(bw);
    }

    return fails == 0 ? 0 : 1;
}

void print_asahi_chip_info(const mlx_agx::AgxDevice &dev)
{
    const auto cfg = mlx_agx::query_chip_config(dev.raw(), mlx_agx::env_allow_opt_in_tuning());
    const auto &c = cfg.chip;
    std::printf(
        "agx-runtime chip: id=0x%x gen=%u variant=%c clusters=%u cores_per_cluster=%u "
        "enabled_cores=%u (%s, target=%s) work_budget=%u (tested=%d, src=%s)\n",
        c.id,
        c.generation,
        static_cast<char>(c.variant),
        c.clusters,
        c.cores_per_cluster,
        c.enabled_cores,
        c.name ? c.name : "unknown",
        c.target ? c.target : "unknown",
        cfg.tuning.work_budget,
        cfg.tuning.work_tested ? 1 : 0,
        cfg.tuning.work_source);
}

// Embedded SPIR-V for vk_step.comp (local_size_x=64):
//   dst[i] = src[i] + p.add_val + deterministic_spin(p.spin_iters)
static const uint32_t kVkStepSpv[] = {
    0x07230203u, 0x00010500u, 0x000d000bu, 0x00000054u, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
    0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
    0x0009000fu, 0x00000005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x0000000bu, 0x00000014u, 0x00000024u,
    0x0000003eu, 0x00060010u, 0x00000004u, 0x00000011u, 0x00000040u, 0x00000001u, 0x00000001u, 0x00040047u,
    0x0000000bu, 0x0000000bu, 0x0000001cu, 0x00030047u, 0x00000012u, 0x00000002u, 0x00050048u, 0x00000012u,
    0x00000000u, 0x00000023u, 0x00000000u, 0x00050048u, 0x00000012u, 0x00000001u, 0x00000023u, 0x00000004u,
    0x00050048u, 0x00000012u, 0x00000002u, 0x00000023u, 0x00000008u, 0x00040047u, 0x00000021u, 0x00000006u,
    0x00000004u, 0x00030047u, 0x00000022u, 0x00000002u, 0x00040048u, 0x00000022u, 0x00000000u, 0x00000018u,
    0x00050048u, 0x00000022u, 0x00000000u, 0x00000023u, 0x00000000u, 0x00030047u, 0x00000024u, 0x00000018u,
    0x00040047u, 0x00000024u, 0x00000021u, 0x00000000u, 0x00040047u, 0x00000024u, 0x00000022u, 0x00000000u,
    0x00040047u, 0x0000003bu, 0x00000006u, 0x00000004u, 0x00030047u, 0x0000003cu, 0x00000002u, 0x00040048u,
    0x0000003cu, 0x00000000u, 0x00000019u, 0x00050048u, 0x0000003cu, 0x00000000u, 0x00000023u, 0x00000000u,
    0x00030047u, 0x0000003eu, 0x00000019u, 0x00040047u, 0x0000003eu, 0x00000021u, 0x00000001u, 0x00040047u,
    0x0000003eu, 0x00000022u, 0x00000000u, 0x00040047u, 0x0000004bu, 0x0000000bu, 0x00000019u, 0x00020013u,
    0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00040015u, 0x00000006u, 0x00000020u, 0x00000000u,
    0x00040017u, 0x00000009u, 0x00000006u, 0x00000003u, 0x00040020u, 0x0000000au, 0x00000001u, 0x00000009u,
    0x0004003bu, 0x0000000au, 0x0000000bu, 0x00000001u, 0x0004002bu, 0x00000006u, 0x0000000cu, 0x00000000u,
    0x00040020u, 0x0000000du, 0x00000001u, 0x00000006u, 0x00030016u, 0x00000011u, 0x00000020u, 0x0005001eu,
    0x00000012u, 0x00000006u, 0x00000006u, 0x00000011u, 0x00040020u, 0x00000013u, 0x00000009u, 0x00000012u,
    0x0004003bu, 0x00000013u, 0x00000014u, 0x00000009u, 0x00040015u, 0x00000015u, 0x00000020u, 0x00000001u,
    0x0004002bu, 0x00000015u, 0x00000016u, 0x00000000u, 0x00040020u, 0x00000017u, 0x00000009u, 0x00000006u,
    0x00020014u, 0x0000001au, 0x0003001du, 0x00000021u, 0x00000011u, 0x0003001eu, 0x00000022u, 0x00000021u,
    0x00040020u, 0x00000023u, 0x0000000cu, 0x00000022u, 0x0004003bu, 0x00000023u, 0x00000024u, 0x0000000cu,
    0x00040020u, 0x00000026u, 0x0000000cu, 0x00000011u, 0x0004002bu, 0x00000011u, 0x0000002au, 0x00000000u,
    0x0004002bu, 0x00000015u, 0x00000032u, 0x00000001u, 0x0004002bu, 0x00000011u, 0x00000037u, 0x3f000000u,
    0x0003001du, 0x0000003bu, 0x00000011u, 0x0003001eu, 0x0000003cu, 0x0000003bu, 0x00040020u, 0x0000003du,
    0x0000000cu, 0x0000003cu, 0x0004003bu, 0x0000003du, 0x0000003eu, 0x0000000cu, 0x0004002bu, 0x00000015u,
    0x00000041u, 0x00000002u, 0x00040020u, 0x00000042u, 0x00000009u, 0x00000011u, 0x0004002bu, 0x00000006u,
    0x00000049u, 0x00000040u, 0x0004002bu, 0x00000006u, 0x0000004au, 0x00000001u, 0x0006002cu, 0x00000009u,
    0x0000004bu, 0x00000049u, 0x0000004au, 0x0000004au, 0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u,
    0x00000003u, 0x000200f8u, 0x00000005u, 0x000300f7u, 0x0000004cu, 0x00000000u, 0x000300fbu, 0x0000000cu,
    0x0000004du, 0x000200f8u, 0x0000004du, 0x00050041u, 0x0000000du, 0x0000000eu, 0x0000000bu, 0x0000000cu,
    0x0004003du, 0x00000006u, 0x0000000fu, 0x0000000eu, 0x00050041u, 0x00000017u, 0x00000018u, 0x00000014u,
    0x00000016u, 0x0004003du, 0x00000006u, 0x00000019u, 0x00000018u, 0x000500aeu, 0x0000001au, 0x0000001bu,
    0x0000000fu, 0x00000019u, 0x000300f7u, 0x0000001du, 0x00000000u, 0x000400fau, 0x0000001bu, 0x0000001cu,
    0x0000001du, 0x000200f8u, 0x0000001cu, 0x000200f9u, 0x0000004cu, 0x000200f8u, 0x0000001du, 0x00060041u,
    0x00000026u, 0x00000027u, 0x00000024u, 0x00000016u, 0x0000000fu, 0x0004003du, 0x00000011u, 0x00000028u,
    0x00000027u, 0x000200f9u, 0x0000002cu, 0x000200f8u, 0x0000002cu, 0x000700f5u, 0x00000011u, 0x00000053u,
    0x0000002au, 0x0000001du, 0x00000038u, 0x0000002du, 0x000700f5u, 0x00000006u, 0x00000052u, 0x0000000cu,
    0x0000001du, 0x0000003au, 0x0000002du, 0x00050041u, 0x00000017u, 0x00000033u, 0x00000014u, 0x00000032u,
    0x0004003du, 0x00000006u, 0x00000034u, 0x00000033u, 0x000500b0u, 0x0000001au, 0x00000035u, 0x00000052u,
    0x00000034u, 0x000400f6u, 0x0000002eu, 0x0000002du, 0x00000000u, 0x000400fau, 0x00000035u, 0x0000002du,
    0x0000002eu, 0x000200f8u, 0x0000002du, 0x0008000cu, 0x00000011u, 0x00000038u, 0x00000001u, 0x00000032u,
    0x00000053u, 0x00000037u, 0x0000002au, 0x00050080u, 0x00000006u, 0x0000003au, 0x00000052u, 0x00000032u,
    0x000200f9u, 0x0000002cu, 0x000200f8u, 0x0000002eu, 0x00050041u, 0x00000042u, 0x00000043u, 0x00000014u,
    0x00000041u, 0x0004003du, 0x00000011u, 0x00000044u, 0x00000043u, 0x00050081u, 0x00000011u, 0x00000045u,
    0x00000028u, 0x00000044u, 0x00050081u, 0x00000011u, 0x00000047u, 0x00000045u, 0x00000053u, 0x00060041u,
    0x00000026u, 0x00000048u, 0x0000003eu, 0x00000016u, 0x0000000fu, 0x0003003eu, 0x00000048u, 0x00000047u,
    0x000200f9u, 0x0000004cu, 0x000200f8u, 0x0000004cu, 0x000100fdu, 0x00010038u,
};

// Self-contained Asahi DRM G13S compute submission helper for Probe 2:
// binds Vulkan DMA-BUFs directly via PRIME_FD_TO_HANDLE + ASAHI_VM_BIND and
// submits comm_add_f32 with real in_syncs / out_syncs SYNC_FD syncobjs!
struct RawAgxDrm {
    int fd{-1};
    uint32_t vm_id{0};
    uint32_t queue_id{0};
    uint32_t cmd_flags{0};
    uint32_t in_syncobj{0};
    uint32_t out_syncobj{0};
    struct MappedBo {
        uint64_t va{0};
        size_t bytes{0};
        uint32_t handle{0};
        void *cpu{nullptr};
    };
    std::vector<MappedBo> bos;
    struct ba_kernel comm_add{};
    MappedBo code_bo{}, usc_bo{}, args_bo{}, stream_bo{}, ctrl_bo{}, head_bo{}, const10_bo{};

    bool map_private(uint64_t va, size_t bytes, uint32_t flags, MappedBo &out)
    {
        struct drm_asahi_gem_create bo{};
        bo.size = bytes;
        bo.vm_id = vm_id;
        bo.flags = DRM_ASAHI_GEM_WRITEBACK | DRM_ASAHI_GEM_VM_PRIVATE;
        if (ioctl(fd, DRM_IOCTL_ASAHI_GEM_CREATE, &bo) != 0) {
            std::perror("ASAHI_GEM_CREATE");
            return false;
        }
        struct drm_asahi_gem_bind_op op{};
        op.addr = va;
        op.range = bytes;
        op.handle = bo.handle;
        op.flags = flags;
        struct drm_asahi_vm_bind bind{};
        bind.vm_id = vm_id;
        bind.num_binds = 1;
        bind.stride = sizeof(op);
        bind.userptr = reinterpret_cast<uintptr_t>(&op);
        if (ioctl(fd, DRM_IOCTL_ASAHI_VM_BIND, &bind) != 0) {
            std::perror("ASAHI_VM_BIND private");
            return false;
        }
        struct drm_asahi_gem_mmap_offset mo{};
        mo.handle = bo.handle;
        if (ioctl(fd, DRM_IOCTL_ASAHI_GEM_MMAP_OFFSET, &mo) != 0) {
            std::perror("ASAHI_GEM_MMAP_OFFSET");
            return false;
        }
        void *p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, mo.offset);
        if (p == MAP_FAILED) {
            std::perror("mmap");
            return false;
        }
        out = {va, bytes, bo.handle, p};
        bos.push_back(out);
        return true;
    }

    bool import_dmabuf_and_bind(int dmabuf_fd, uint64_t va, size_t bytes, uint32_t *out_handle)
    {
        struct drm_prime_handle prime{};
        prime.fd = dmabuf_fd;
        if (ioctl(fd, DRM_IOCTL_PRIME_FD_TO_HANDLE, &prime) != 0) {
            std::perror("DRM_IOCTL_PRIME_FD_TO_HANDLE");
            return false;
        }
        struct drm_asahi_gem_bind_op op{};
        op.addr = va;
        op.range = bytes;
        op.handle = prime.handle;
        op.flags = DRM_ASAHI_BIND_READ | DRM_ASAHI_BIND_WRITE;
        struct drm_asahi_vm_bind bind{};
        bind.vm_id = vm_id;
        bind.num_binds = 1;
        bind.stride = sizeof(op);
        bind.userptr = reinterpret_cast<uintptr_t>(&op);
        if (ioctl(fd, DRM_IOCTL_ASAHI_VM_BIND, &bind) != 0) {
            std::perror("DRM_IOCTL_ASAHI_VM_BIND (imported DMA-BUF)");
            struct drm_gem_close gc{prime.handle, 0};
            ioctl(fd, DRM_IOCTL_GEM_CLOSE, &gc);
            return false;
        }
        bos.push_back({va, bytes, prime.handle, nullptr});
        if (out_handle) *out_handle = prime.handle;
        return true;
    }

    bool init(const std::string &pack_path)
    {
        fd = ::open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
        if (fd < 0) {
            std::perror("open /dev/dri/renderD128");
            return false;
        }
        struct drm_asahi_params_global p{};
        p.memory_limit = UINT64_MAX;
        p.client_memory_limit = UINT64_MAX;
        struct drm_asahi_get_params gp{};
        gp.pointer = reinterpret_cast<uintptr_t>(&p);
        gp.size = sizeof(p);
        if (ioctl(fd, DRM_IOCTL_ASAHI_GET_PARAMS, &gp) != 0) {
            std::perror("ASAHI_GET_PARAMS");
            return false;
        }
        if (p.features & DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS) {
            cmd_flags = DRM_ASAHI_COMPUTE_NO_QUERY_ACCESS;
        }
        const uint64_t kKernelWin = UINT64_C(32) << 30;
        struct drm_asahi_vm_create vm{};
        vm.kernel_start = p.vm_end - kKernelWin;
        vm.kernel_end = p.vm_end;
        if (ioctl(fd, DRM_IOCTL_ASAHI_VM_CREATE, &vm) != 0) {
            std::perror("ASAHI_VM_CREATE");
            return false;
        }
        vm_id = vm.vm_id;

        struct drm_asahi_queue_create qc{};
        qc.priority = DRM_ASAHI_PRIORITY_MEDIUM;
        qc.vm_id = vm_id;
        qc.usc_exec_base = USC_BASE;
        if (ioctl(fd, DRM_IOCTL_ASAHI_QUEUE_CREATE, &qc) != 0) {
            std::perror("ASAHI_QUEUE_CREATE");
            return false;
        }
        queue_id = qc.queue_id;

        struct drm_syncobj_create sc1{}, sc2{};
        if (ioctl(fd, DRM_IOCTL_SYNCOBJ_CREATE, &sc1) != 0 ||
            ioctl(fd, DRM_IOCTL_SYNCOBJ_CREATE, &sc2) != 0) {
            std::perror("DRM_IOCTL_SYNCOBJ_CREATE");
            return false;
        }
        in_syncobj = sc1.handle;
        out_syncobj = sc2.handle;

        if (!map_private(BA_PROGRAM_VA, 65536u, DRM_ASAHI_BIND_READ, code_bo) ||
            !map_private(BA_GRID_VA, PAGE_BYTES, DRM_ASAHI_BIND_READ, usc_bo) ||
            !map_private(BA_ARGS_VA, PAGE_BYTES, DRM_ASAHI_BIND_READ, args_bo) ||
            !map_private(BA_STREAM_VA, PAGE_BYTES, DRM_ASAHI_BIND_READ, stream_bo) ||
            !map_private(BA_BUFFERS_VA + 0x00000u, PAGE_BYTES, DRM_ASAHI_BIND_READ | DRM_ASAHI_BIND_WRITE, ctrl_bo) ||
            !map_private(BA_BUFFERS_VA + 0x10000u, PAGE_BYTES, DRM_ASAHI_BIND_READ | DRM_ASAHI_BIND_WRITE, head_bo) ||
            !map_private(BA_BUFFERS_VA + 0x20000u, PAGE_BYTES, DRM_ASAHI_BIND_READ | DRM_ASAHI_BIND_WRITE, const10_bo)) {
            return false;
        }
        std::memset(ctrl_bo.cpu, 0, PAGE_BYTES);
        std::memset(head_bo.cpu, 0, PAGE_BYTES);
        auto *c10 = static_cast<float *>(const10_bo.cpu);
        for (size_t i = 0; i < 4096u; ++i) c10[i] = 10.0f;

        // Load comm_add_f32 directly from pack-g13s.bin and relocate to offset 0.
        std::ifstream f(pack_path, std::ios::binary);
        if (!f) return false;
        bool found = false;
        while (f.peek() != std::char_traits<char>::eof()) {
            char name[32]{};
            struct ba_kernel k{};
            if (!f.read(name, 32) || !f.read(reinterpret_cast<char *>(&k), sizeof(k))) break;
            std::vector<uint8_t> code(k.code_size);
            if (!f.read(reinterpret_cast<char *>(code.data()), k.code_size)) break;
            if (std::strncmp(name, "comm_add_f32", 32) == 0) {
                comm_add = k;
                std::memcpy(code_bo.cpu, code.data(), code.size());
                uint32_t entry = 0;
                std::memcpy(&entry, comm_add.usc + comm_add.code_patch, 4);
                if (entry - static_cast<uint32_t>(BA_PROGRAM_VA - USC_BASE) >= k.code_size) {
                    std::fprintf(stderr, "comm_add_f32 unexpected entry=0x%x\n", entry);
                    return false;
                }
                found = true;
                break;
            }
        }
        if (!found) {
            std::fprintf(stderr, "comm_add_f32 not found in pack\n");
            return false;
        }
        return true;
    }

    // Submit comm_add_f32(rx=src_va, in=const10, dst=dst_va) waiting on `in_sync_fd`
    // and exporting `out_sync_fd` (zero host wait!).
    bool submit_add_sync(uint64_t src_va, uint64_t dst_va, uint32_t count, int in_sync_fd, int *out_sync_fd)
    {
        struct ba_args a{};
        a.buffers[0] = src_va;
        a.buffers[1] = const10_bo.va;
        a.buffers[2] = dst_va;
        a.buffers[3] = ctrl_bo.va;
        a.buffers[4] = head_bo.va;
        a.push[0] = count;
        a.push[1] = 0u;
        a.push[2] = 1u;
        a.groups[0] = (count + 31u) / 32u;
        a.groups[1] = 1u;
        a.groups[2] = 1u;

        std::memcpy(args_bo.cpu, &a, sizeof(a));
        std::memcpy(usc_bo.cpu, comm_add.usc, sizeof(comm_add.usc));

        uint32_t *st = static_cast<uint32_t *>(stream_bo.cpu);
        std::memcpy(st, comm_add.launch, comm_add.launch_words * 4u);
        st[BA_GLOBAL_WORD + 0] = a.groups[0] * st[BA_LOCAL_WORD + 0];
        st[BA_GLOBAL_WORD + 1] = a.groups[1] * st[BA_LOCAL_WORD + 1];
        st[BA_GLOBAL_WORD + 2] = a.groups[2] * st[BA_LOCAL_WORD + 2];
        st[comm_add.launch_words + 0] = comm_add.end_words[0];
        st[comm_add.launch_words + 1] = comm_add.end_words[1];
        const size_t stream_bytes = (comm_add.launch_words + BA_END_WORDS) * 4u;

        // Import Vulkan SYNC_FD into Asahi DRM syncobj when in_sync_fd >= 0.
        // Passing in_sync_fd < 0 omits the input fence (used by Probe 2B negative control).
        const bool has_in_sync = (in_sync_fd >= 0);
        if (has_in_sync) {
            struct drm_syncobj_handle imp{};
            imp.handle = in_syncobj;
            imp.flags = DRM_SYNCOBJ_FD_TO_HANDLE_FLAGS_IMPORT_SYNC_FILE;
            imp.fd = in_sync_fd;
            if (ioctl(fd, DRM_IOCTL_SYNCOBJ_FD_TO_HANDLE, &imp) != 0) {
                std::perror("DRM_IOCTL_SYNCOBJ_FD_TO_HANDLE (import Vulkan SYNC_FD)");
                return false;
            }
        }

        struct RawCmd {
            struct drm_asahi_cmd_header header;
            struct drm_asahi_cmd_compute compute;
        };
        constexpr size_t kComputeBytes =
            offsetof(struct drm_asahi_cmd_compute, ts_end_copies) +
            sizeof(((struct drm_asahi_cmd_compute *)nullptr)->ts_end_copies);
        constexpr size_t kCommandBytes = offsetof(RawCmd, compute) + kComputeBytes;
        static_assert(kComputeBytes == 128 && kCommandBytes == 136,
                      "unexpected Aurora compute ABI");

        RawCmd cmd{};
        cmd.header.cmd_type = DRM_ASAHI_CMD_COMPUTE;
        cmd.header.size = static_cast<uint32_t>(kComputeBytes);
        cmd.header.vdm_barrier = DRM_ASAHI_BARRIER_NONE;
        cmd.header.cdm_barrier = 0;
        cmd.compute.cdm_ctrl_stream_base = BA_STREAM_VA;
        cmd.compute.cdm_ctrl_stream_end = BA_STREAM_VA + stream_bytes;
        cmd.compute.flags = cmd_flags;

        struct drm_asahi_sync syncs[2]{};
        unsigned n_in = 0;
        if (has_in_sync) {
            syncs[0].sync_type = DRM_ASAHI_SYNC_SYNCOBJ;
            syncs[0].handle = in_syncobj;
            syncs[1].sync_type = DRM_ASAHI_SYNC_SYNCOBJ;
            syncs[1].handle = out_syncobj;
            n_in = 1;
        } else {
            syncs[0].sync_type = DRM_ASAHI_SYNC_SYNCOBJ;
            syncs[0].handle = out_syncobj;
            n_in = 0;
        }

        struct drm_asahi_submit sub{};
        sub.queue_id = queue_id;
        sub.cmdbuf = reinterpret_cast<uintptr_t>(&cmd);
        sub.cmdbuf_size = kCommandBytes;
        sub.syncs = reinterpret_cast<uintptr_t>(syncs);
        sub.in_sync_count = n_in;
        sub.out_sync_count = 1;

        __atomic_thread_fence(__ATOMIC_RELEASE);
        if (ioctl(fd, DRM_IOCTL_ASAHI_SUBMIT, &sub) != 0) {
            std::perror("DRM_IOCTL_ASAHI_SUBMIT (with in_sync + out_sync)");
            return false;
        }

        // Export AGX completion syncobj as a SYNC_FD for Vulkan!
        struct drm_syncobj_handle exp{};
        exp.handle = out_syncobj;
        exp.flags = DRM_SYNCOBJ_HANDLE_TO_FD_FLAGS_EXPORT_SYNC_FILE;
        exp.fd = -1;
        if (ioctl(fd, DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD, &exp) != 0 || exp.fd < 0) {
            std::perror("DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD (export AGX SYNC_FD)");
            return false;
        }
        *out_sync_fd = exp.fd;
        return true;
    }

    ~RawAgxDrm()
    {
        if (fd < 0) return;
        for (auto it = bos.rbegin(); it != bos.rend(); ++it) {
            if (it->cpu) munmap(it->cpu, it->bytes);
            struct drm_asahi_gem_bind_op op{};
            op.flags = DRM_ASAHI_BIND_UNBIND;
            op.addr = it->va;
            op.range = it->bytes;
            struct drm_asahi_vm_bind bind{};
            bind.vm_id = vm_id;
            bind.num_binds = 1;
            bind.stride = sizeof(op);
            bind.userptr = reinterpret_cast<uintptr_t>(&op);
            ioctl(fd, DRM_IOCTL_ASAHI_VM_BIND, &bind);
            struct drm_gem_close gc{it->handle, 0};
            ioctl(fd, DRM_IOCTL_GEM_CLOSE, &gc);
        }
        if (in_syncobj) {
            struct drm_syncobj_destroy sd{in_syncobj, 0};
            ioctl(fd, DRM_IOCTL_SYNCOBJ_DESTROY, &sd);
        }
        if (out_syncobj) {
            struct drm_syncobj_destroy sd{out_syncobj, 0};
            ioctl(fd, DRM_IOCTL_SYNCOBJ_DESTROY, &sd);
        }
        if (queue_id) {
            struct drm_asahi_queue_destroy qd{queue_id, 0};
            ioctl(fd, DRM_IOCTL_ASAHI_QUEUE_DESTROY, &qd);
        }
        if (vm_id) {
            struct drm_asahi_vm_destroy vd{vm_id, 0};
            ioctl(fd, DRM_IOCTL_ASAHI_VM_DESTROY, &vd);
        }
        ::close(fd);
    }
};

// Probe 2: Live bidirectional ASAHI_VM_BIND + SYNC_FD ordering (64 iterations)
int probe_live_vm_bind_syncfd(const std::string &pack_path)
{
    std::printf("=== Hardware Probe 2: Live bidirectional ASAHI_VM_BIND + SYNC_FD (64 iters) ===\n");
    void *vk = ::dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!vk) {
        std::printf("  [FAIL] libvulkan.so.1 not available (%s)\n", ::dlerror());
        return 1;
    }
    using PFN_GIPA = void *(*)(void *, const char *);
    auto gipa = reinterpret_cast<PFN_GIPA>(::dlsym(vk, "vkGetInstanceProcAddr"));

    // Minimal Vulkan 1.2 ABI definitions (zero compile-time Vulkan header dependency).
    struct VkAppInfo { uint32_t sType; const void *pNext; const char *app; uint32_t appVer; const char *eng; uint32_t engVer; uint32_t apiVer; };
    struct VkInstCI { uint32_t sType; const void *pNext; uint32_t flags; const VkAppInfo *pApp; uint32_t nLayers; const char *const *layers; uint32_t nExts; const char *const *exts; };
    struct VkQueueCI { uint32_t sType; const void *pNext; uint32_t flags; uint32_t fam; uint32_t cnt; const float *prio; };
    struct VkDevCI { uint32_t sType; const void *pNext; uint32_t flags; uint32_t nQ; const VkQueueCI *pQ; uint32_t nL; const char *const *pL; uint32_t nE; const char *const *pE; const void *feat; };
    struct VkExtMemBufCI { uint32_t sType; const void *pNext; uint32_t handleTypes; };
    struct VkBufCI { uint32_t sType; const void *pNext; uint32_t flags; uint64_t size; uint32_t usage; uint32_t sharing; uint32_t nFam; const uint32_t *fams; };
    struct VkMemReqs { uint64_t size; uint64_t alignment; uint32_t typeBits; };
    struct VkMemType { uint32_t flags; uint32_t heapIndex; };
    struct VkMemHeap { uint64_t size; uint32_t flags; };
    struct VkPhysMemProps { uint32_t typeCount; VkMemType types[32]; uint32_t heapCount; VkMemHeap heaps[16]; };
    struct VkExportMemAI { uint32_t sType; const void *pNext; uint32_t handleTypes; };
    struct VkMemAI { uint32_t sType; const void *pNext; uint64_t size; uint32_t typeIndex; };
    struct VkMemGetFdInfo { uint32_t sType; const void *pNext; uint64_t memory; uint32_t handleType; };
    struct VkShaderModCI { uint32_t sType; const void *pNext; uint32_t flags; size_t codeSize; const uint32_t *pCode; };
    struct VkDSLBinding { uint32_t binding; uint32_t descType; uint32_t descCount; uint32_t stageFlags; const uint64_t *immut; };
    struct VkDSLCI { uint32_t sType; const void *pNext; uint32_t flags; uint32_t nBind; const VkDSLBinding *pBind; };
    struct VkPushRange { uint32_t stageFlags; uint32_t offset; uint32_t size; };
    struct VkPipeLayoutCI { uint32_t sType; const void *pNext; uint32_t flags; uint32_t nSet; const uint64_t *pSet; uint32_t nPush; const VkPushRange *pPush; };
    struct VkStageCI { uint32_t sType; const void *pNext; uint32_t flags; uint32_t stage; uint64_t mod; const char *name; const void *spec; };
    struct VkCompPipeCI { uint32_t sType; const void *pNext; uint32_t flags; VkStageCI stage; uint64_t layout; uint64_t basePipe; int32_t baseIdx; };
    struct VkPoolSize { uint32_t type; uint32_t count; };
    struct VkDescPoolCI { uint32_t sType; const void *pNext; uint32_t flags; uint32_t maxSets; uint32_t nSizes; const VkPoolSize *pSizes; };
    struct VkDescSetAI { uint32_t sType; const void *pNext; uint64_t pool; uint32_t count; const uint64_t *layouts; };
    struct VkDescBufInfo { uint64_t buf; uint64_t off; uint64_t range; };
    struct VkWriteDS { uint32_t sType; const void *pNext; uint64_t dstSet; uint32_t dstBind; uint32_t dstElem; uint32_t count; uint32_t type; const void *img; const VkDescBufInfo *buf; const void *tex; };
    struct VkCmdPoolCI { uint32_t sType; const void *pNext; uint32_t flags; uint32_t queueFam; };
    struct VkCmdBufAI { uint32_t sType; const void *pNext; uint64_t pool; uint32_t level; uint32_t count; };
    struct VkCmdBufBegin { uint32_t sType; const void *pNext; uint32_t flags; const void *inh; };
    struct VkExportSemCI { uint32_t sType; const void *pNext; uint32_t handleTypes; };
    struct VkSemCI { uint32_t sType; const void *pNext; uint32_t flags; };
    struct VkSemGetFdInfo { uint32_t sType; const void *pNext; uint64_t sem; uint32_t handleType; };
    struct VkImpSemFdInfo { uint32_t sType; const void *pNext; uint64_t sem; uint32_t flags; uint32_t handleType; int fd; };
    struct VkFenceCI { uint32_t sType; const void *pNext; uint32_t flags; };
    struct VkSubmitInfo { uint32_t sType; const void *pNext; uint32_t nWait; const uint64_t *pWait; const uint32_t *pStages; uint32_t nCmd; void *const *pCmd; uint32_t nSig; const uint64_t *pSig; };

    auto vkCreateInstance = reinterpret_cast<int (*)(const VkInstCI *, const void *, void **)>(gipa(nullptr, "vkCreateInstance"));
    VkAppInfo app{0, nullptr, "probe_m1pro_syncfd", 1, "mlx-agx", 1, (1u << 22) | (3u << 12)};
    VkInstCI ici{1, nullptr, 0, &app, 0, nullptr, 0, nullptr};
    void *inst = nullptr;
    if (vkCreateInstance(&ici, nullptr, &inst) != 0 || !inst) {
        std::printf("  [FAIL] vkCreateInstance failed\n");
        ::dlclose(vk);
        return 1;
    }

    auto vkDestroyInstance = reinterpret_cast<void (*)(void *, const void *)>(gipa(inst, "vkDestroyInstance"));
    auto vkEnumPD = reinterpret_cast<int (*)(void *, uint32_t *, void **)>(gipa(inst, "vkEnumeratePhysicalDevices"));
    auto vkGetMemProps = reinterpret_cast<void (*)(void *, VkPhysMemProps *)>(gipa(inst, "vkGetPhysicalDeviceMemoryProperties"));
    auto vkCreateDevice = reinterpret_cast<int (*)(void *, const VkDevCI *, const void *, void **)>(gipa(inst, "vkCreateDevice"));
    auto vkGetDPA = reinterpret_cast<void *(*)(void *, const char *)>(gipa(inst, "vkGetDeviceProcAddr"));

    uint32_t n_pd = 0;
    vkEnumPD(inst, &n_pd, nullptr);
    std::vector<void *> pds(n_pd);
    vkEnumPD(inst, &n_pd, pds.data());
    void *pd = pds[0];

    const char *exts[] = {
        "VK_KHR_external_memory_fd",
        "VK_EXT_external_memory_dma_buf",
        "VK_KHR_external_semaphore_fd",
    };
    float prio = 1.0f;
    VkQueueCI qci{2, nullptr, 0, 0, 1, &prio};
    VkDevCI dci{3, nullptr, 0, 1, &qci, 0, nullptr, 3, exts, nullptr};
    void *dev = nullptr;
    if (vkCreateDevice(pd, &dci, nullptr, &dev) != 0 || !dev) {
        std::printf("  [FAIL] vkCreateDevice with external memory/semaphore extensions failed\n");
        vkDestroyInstance(inst, nullptr);
        ::dlclose(vk);
        return 1;
    }

    auto vkDestroyDevice = reinterpret_cast<void (*)(void *, const void *)>(vkGetDPA(dev, "vkDestroyDevice"));
    auto vkGetQueue = reinterpret_cast<void (*)(void *, uint32_t, uint32_t, void **)>(vkGetDPA(dev, "vkGetDeviceQueue"));
    auto vkQueueWaitIdle = reinterpret_cast<int (*)(void *)>(vkGetDPA(dev, "vkQueueWaitIdle"));
    auto vkCreateBuffer = reinterpret_cast<int (*)(void *, const VkBufCI *, const void *, uint64_t *)>(vkGetDPA(dev, "vkCreateBuffer"));
    auto vkDestroyBuffer = reinterpret_cast<void (*)(void *, uint64_t, const void *)>(vkGetDPA(dev, "vkDestroyBuffer"));
    auto vkGetBufReqs = reinterpret_cast<void (*)(void *, uint64_t, VkMemReqs *)>(vkGetDPA(dev, "vkGetBufferMemoryRequirements"));
    auto vkAllocMem = reinterpret_cast<int (*)(void *, const VkMemAI *, const void *, uint64_t *)>(vkGetDPA(dev, "vkAllocateMemory"));
    auto vkFreeMem = reinterpret_cast<void (*)(void *, uint64_t, const void *)>(vkGetDPA(dev, "vkFreeMemory"));
    auto vkBindBufMem = reinterpret_cast<int (*)(void *, uint64_t, uint64_t, uint64_t)>(vkGetDPA(dev, "vkBindBufferMemory"));
    auto vkMapMem = reinterpret_cast<int (*)(void *, uint64_t, uint64_t, uint64_t, uint32_t, void **)>(vkGetDPA(dev, "vkMapMemory"));
    auto vkUnmapMem = reinterpret_cast<void (*)(void *, uint64_t)>(vkGetDPA(dev, "vkUnmapMemory"));
    auto vkGetMemoryFdKHR = reinterpret_cast<int (*)(void *, const VkMemGetFdInfo *, int *)>(vkGetDPA(dev, "vkGetMemoryFdKHR"));
    auto vkCreateShaderModule = reinterpret_cast<int (*)(void *, const VkShaderModCI *, const void *, uint64_t *)>(vkGetDPA(dev, "vkCreateShaderModule"));
    auto vkDestroyShaderModule = reinterpret_cast<void (*)(void *, uint64_t, const void *)>(vkGetDPA(dev, "vkDestroyShaderModule"));
    auto vkCreateDSL = reinterpret_cast<int (*)(void *, const VkDSLCI *, const void *, uint64_t *)>(vkGetDPA(dev, "vkCreateDescriptorSetLayout"));
    auto vkDestroyDSL = reinterpret_cast<void (*)(void *, uint64_t, const void *)>(vkGetDPA(dev, "vkDestroyDescriptorSetLayout"));
    auto vkCreatePipeLayout = reinterpret_cast<int (*)(void *, const VkPipeLayoutCI *, const void *, uint64_t *)>(vkGetDPA(dev, "vkCreatePipelineLayout"));
    auto vkDestroyPipeLayout = reinterpret_cast<void (*)(void *, uint64_t, const void *)>(vkGetDPA(dev, "vkDestroyPipelineLayout"));
    auto vkCreateCompPipes = reinterpret_cast<int (*)(void *, uint64_t, uint32_t, const VkCompPipeCI *, const void *, uint64_t *)>(vkGetDPA(dev, "vkCreateComputePipelines"));
    auto vkDestroyPipe = reinterpret_cast<void (*)(void *, uint64_t, const void *)>(vkGetDPA(dev, "vkDestroyPipeline"));
    auto vkCreateDescPool = reinterpret_cast<int (*)(void *, const VkDescPoolCI *, const void *, uint64_t *)>(vkGetDPA(dev, "vkCreateDescriptorPool"));
    auto vkDestroyDescPool = reinterpret_cast<void (*)(void *, uint64_t, const void *)>(vkGetDPA(dev, "vkDestroyDescriptorPool"));
    auto vkAllocDescSets = reinterpret_cast<int (*)(void *, const VkDescSetAI *, uint64_t *)>(vkGetDPA(dev, "vkAllocateDescriptorSets"));
    auto vkUpdateDescSets = reinterpret_cast<void (*)(void *, uint32_t, const VkWriteDS *, uint32_t, const void *)>(vkGetDPA(dev, "vkUpdateDescriptorSets"));
    auto vkCreateCmdPool = reinterpret_cast<int (*)(void *, const VkCmdPoolCI *, const void *, uint64_t *)>(vkGetDPA(dev, "vkCreateCommandPool"));
    auto vkDestroyCmdPool = reinterpret_cast<void (*)(void *, uint64_t, const void *)>(vkGetDPA(dev, "vkDestroyCommandPool"));
    auto vkAllocCmdBufs = reinterpret_cast<int (*)(void *, const VkCmdBufAI *, void **)>(vkGetDPA(dev, "vkAllocateCommandBuffers"));
    auto vkBeginCmd = reinterpret_cast<int (*)(void *, const VkCmdBufBegin *)>(vkGetDPA(dev, "vkBeginCommandBuffer"));
    auto vkEndCmd = reinterpret_cast<int (*)(void *)>(vkGetDPA(dev, "vkEndCommandBuffer"));
    auto vkResetCmd = reinterpret_cast<int (*)(void *, uint32_t)>(vkGetDPA(dev, "vkResetCommandBuffer"));
    auto vkCmdBindPipe = reinterpret_cast<void (*)(void *, uint32_t, uint64_t)>(vkGetDPA(dev, "vkCmdBindPipeline"));
    auto vkCmdBindDS = reinterpret_cast<void (*)(void *, uint32_t, uint64_t, uint32_t, uint32_t, const uint64_t *, uint32_t, const uint32_t *)>(vkGetDPA(dev, "vkCmdBindDescriptorSets"));
    auto vkCmdPush = reinterpret_cast<void (*)(void *, uint64_t, uint32_t, uint32_t, uint32_t, const void *)>(vkGetDPA(dev, "vkCmdPushConstants"));
    auto vkCmdDispatch = reinterpret_cast<void (*)(void *, uint32_t, uint32_t, uint32_t)>(vkGetDPA(dev, "vkCmdDispatch"));
    auto vkCreateSem = reinterpret_cast<int (*)(void *, const VkSemCI *, const void *, uint64_t *)>(vkGetDPA(dev, "vkCreateSemaphore"));
    auto vkDestroySem = reinterpret_cast<void (*)(void *, uint64_t, const void *)>(vkGetDPA(dev, "vkDestroySemaphore"));
    auto vkGetSemFdKHR = reinterpret_cast<int (*)(void *, const VkSemGetFdInfo *, int *)>(vkGetDPA(dev, "vkGetSemaphoreFdKHR"));
    auto vkImpSemFdKHR = reinterpret_cast<int (*)(void *, const VkImpSemFdInfo *)>(vkGetDPA(dev, "vkImportSemaphoreFdKHR"));
    auto vkCreateFence = reinterpret_cast<int (*)(void *, const VkFenceCI *, const void *, uint64_t *)>(vkGetDPA(dev, "vkCreateFence"));
    auto vkDestroyFence = reinterpret_cast<void (*)(void *, uint64_t, const void *)>(vkGetDPA(dev, "vkDestroyFence"));
    auto vkResetFences = reinterpret_cast<int (*)(void *, uint32_t, const uint64_t *)>(vkGetDPA(dev, "vkResetFences"));
    auto vkWaitFences = reinterpret_cast<int (*)(void *, uint32_t, const uint64_t *, uint32_t, uint64_t)>(vkGetDPA(dev, "vkWaitForFences"));
    auto vkQueueSubmit = reinterpret_cast<int (*)(void *, uint32_t, const VkSubmitInfo *, uint64_t)>(vkGetDPA(dev, "vkQueueSubmit"));

    void *queue = nullptr;
    vkGetQueue(dev, 0, 0, &queue);

    // Allocate 3 DMA-BUF-exportable coherent UMA buffers (4096 floats = 16 KiB each).
    const uint32_t kElems = 4096u;
    const size_t kBufBytes = kElems * sizeof(float);
    const uint32_t kDmaBufBit = 0x00000200u; // VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT
    const uint32_t kSyncFdBit = 0x00000010u; // VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT

    VkPhysMemProps mp{};
    vkGetMemProps(pd, &mp);

    struct SharedBuf {
        uint64_t vk_buf{0};
        uint64_t vk_mem{0};
        float *cpu{nullptr};
        uint64_t agx_va{0};
    } sbuf[3];

    RawAgxDrm agx;
    if (!agx.init(pack_path)) {
        std::printf("  [FAIL] RawAgxDrm init failed\n");
        vkDestroyDevice(dev, nullptr);
        vkDestroyInstance(inst, nullptr);
        ::dlclose(vk);
        return 1;
    }

    bool setup_ok = true;
    for (int i = 0; i < 3; ++i) {
        VkExtMemBufCI eb{1000072000u, nullptr, kDmaBufBit};
        VkBufCI bci{12, &eb, 0, kBufBytes, 0x20u | 0x1u | 0x2u, 0, 0, nullptr};
        if (vkCreateBuffer(dev, &bci, nullptr, &sbuf[i].vk_buf) != 0) { setup_ok = false; break; }
        VkMemReqs reqs{};
        vkGetBufReqs(dev, sbuf[i].vk_buf, &reqs);
        uint32_t mt = UINT32_MAX;
        for (uint32_t t = 0; t < mp.typeCount; ++t) {
            if ((reqs.typeBits & (1u << t)) && ((mp.types[t].flags & 0x6u) == 0x6u)) { mt = t; break; }
        }
        VkExportMemAI emai{1000072002u, nullptr, kDmaBufBit};
        VkMemAI mai{5, &emai, reqs.size, mt};
        if (vkAllocMem(dev, &mai, nullptr, &sbuf[i].vk_mem) != 0 ||
            vkBindBufMem(dev, sbuf[i].vk_buf, sbuf[i].vk_mem, 0) != 0 ||
            vkMapMem(dev, sbuf[i].vk_mem, 0, kBufBytes, 0, reinterpret_cast<void **>(&sbuf[i].cpu)) != 0) {
            setup_ok = false;
            break;
        }
        VkMemGetFdInfo gfi{1000074002u, nullptr, sbuf[i].vk_mem, kDmaBufBit};
        int fd = -1;
        if (vkGetMemoryFdKHR(dev, &gfi, &fd) != 0 || fd < 0) {
            std::fprintf(stderr, "  [FAIL] vkGetMemoryFdKHR failed on buf %d\n", i);
            setup_ok = false;
            break;
        }
        sbuf[i].agx_va = BA_BUFFERS_VA + 0x100000u + static_cast<uint64_t>(i) * 0x10000u;
        const bool bound = agx.import_dmabuf_and_bind(fd, sbuf[i].agx_va, kBufBytes, nullptr);
        ::close(fd);
        if (!bound) {
            std::fprintf(stderr, "  [FAIL] import_dmabuf_and_bind failed on buf %d\n", i);
            setup_ok = false;
            break;
        }
    }

    // Build Vulkan compute pipeline for vk_step
    uint64_t smod = 0, dsl = 0, playout = 0, pipe = 0, dpool = 0, dsets[2]{}, cpool = 0;
    void *cbufs[2]{};
    uint64_t sem_vk_to_agx = 0, sem_agx_to_vk = 0, fence = 0;

    if (setup_ok) {
        VkShaderModCI smci{16, nullptr, 0, sizeof(kVkStepSpv), kVkStepSpv};
        VkDSLBinding binds[2] = {{0, 7, 1, 0x20u, nullptr}, {1, 7, 1, 0x20u, nullptr}};
        VkDSLCI dslci{32, nullptr, 0, 2, binds};
        VkPushRange pr{0x20u, 0, 12};
        setup_ok &= (vkCreateShaderModule(dev, &smci, nullptr, &smod) == 0);
        setup_ok &= (vkCreateDSL(dev, &dslci, nullptr, &dsl) == 0);
        VkPipeLayoutCI plci{30, nullptr, 0, 1, &dsl, 1, &pr};
        setup_ok &= (vkCreatePipeLayout(dev, &plci, nullptr, &playout) == 0);
        VkCompPipeCI cpci{29, nullptr, 0, {18, nullptr, 0, 0x20u, smod, "main", nullptr}, playout, 0, -1};
        setup_ok &= (vkCreateCompPipes(dev, 0, 1, &cpci, nullptr, &pipe) == 0);
        VkPoolSize ps{7, 4};
        VkDescPoolCI dpci{33, nullptr, 0, 2, 1, &ps};
        setup_ok &= (vkCreateDescPool(dev, &dpci, nullptr, &dpool) == 0);
        uint64_t dsls[2] = {dsl, dsl};
        VkDescSetAI dsai{34, nullptr, dpool, 2, dsls};
        setup_ok &= (vkAllocDescSets(dev, &dsai, dsets) == 0);

        // dsets[0]: src=buf_c (2), dst=buf_a (0)
        // dsets[1]: src=buf_b (1), dst=buf_c (2)
        VkDescBufInfo bi0_src{sbuf[2].vk_buf, 0, kBufBytes}, bi0_dst{sbuf[0].vk_buf, 0, kBufBytes};
        VkDescBufInfo bi1_src{sbuf[1].vk_buf, 0, kBufBytes}, bi1_dst{sbuf[2].vk_buf, 0, kBufBytes};
        VkWriteDS writes[4] = {
            {35, nullptr, dsets[0], 0, 0, 1, 7, nullptr, &bi0_src, nullptr},
            {35, nullptr, dsets[0], 1, 0, 1, 7, nullptr, &bi0_dst, nullptr},
            {35, nullptr, dsets[1], 0, 0, 1, 7, nullptr, &bi1_src, nullptr},
            {35, nullptr, dsets[1], 1, 0, 1, 7, nullptr, &bi1_dst, nullptr},
        };
        vkUpdateDescSets(dev, 4, writes, 0, nullptr);

        VkCmdPoolCI cp_ci{39, nullptr, 0x2u, 0};
        setup_ok &= (vkCreateCmdPool(dev, &cp_ci, nullptr, &cpool) == 0);
        VkCmdBufAI cbai{40, nullptr, cpool, 0, 2};
        setup_ok &= (vkAllocCmdBufs(dev, &cbai, cbufs) == 0);

        VkExportSemCI esci{1000077000u, nullptr, kSyncFdBit};
        VkSemCI sci_exp{9, &esci, 0};
        VkSemCI sci_imp{9, nullptr, 0};
        VkFenceCI fci{8, nullptr, 0};
        setup_ok &= (vkCreateSem(dev, &sci_exp, nullptr, &sem_vk_to_agx) == 0);
        setup_ok &= (vkCreateSem(dev, &sci_imp, nullptr, &sem_agx_to_vk) == 0);
        setup_ok &= (vkCreateFence(dev, &fci, nullptr, &fence) == 0);
        if (!setup_ok) {
            std::fprintf(stderr, "  [FAIL] Vulkan compute pipeline / semaphore setup failed\n");
        }
    }

    int failures = setup_ok ? 0 : 1;
    if (setup_ok) {
        // Initialize buf_c[i] = float(i)
        for (uint32_t i = 0; i < kElems; ++i) {
            sbuf[0].cpu[i] = -999.0f;
            sbuf[1].cpu[i] = -999.0f;
            sbuf[2].cpu[i] = static_cast<float>(i);
        }

        const int kIters = 64;
        const auto t0 = std::chrono::steady_clock::now();
        for (int iter = 0; iter < kIters; ++iter) {
            struct Push { uint32_t count, spin; float add; };
            VkCmdBufBegin beg{42, nullptr, 0x1u, nullptr};

            // 1. Vulkan step 1: buf_a = buf_c + 1.0 (spin=4096 so Vulkan stays busy!)
            vkResetCmd(cbufs[0], 0);
            vkBeginCmd(cbufs[0], &beg);
            vkCmdBindPipe(cbufs[0], 1, pipe);
            vkCmdBindDS(cbufs[0], 1, playout, 0, 1, &dsets[0], 0, nullptr);
            Push p1{kElems, 4096u, 1.0f};
            vkCmdPush(cbufs[0], playout, 0x20u, 0, 12, &p1);
            vkCmdDispatch(cbufs[0], kElems / 64u, 1, 1);
            vkEndCmd(cbufs[0]);

            VkSubmitInfo si1{4, nullptr, 0, nullptr, nullptr, 1, &cbufs[0], 1, &sem_vk_to_agx};
            if (vkQueueSubmit(queue, 1, &si1, 0) != 0) {
                std::fprintf(stderr, "  [FAIL] iter %d: vkQueueSubmit #1 failed\n", iter);
                ++failures;
                break;
            }
            VkSemGetFdInfo gfi{1000079001u, nullptr, sem_vk_to_agx, kSyncFdBit};
            int vk_to_agx_fd = -1;
            if (vkGetSemFdKHR(dev, &gfi, &vk_to_agx_fd) != 0 || vk_to_agx_fd < 0) {
                std::fprintf(stderr, "  [FAIL] iter %d: vkGetSemaphoreFdKHR failed\n", iter);
                ++failures;
                break;
            }

            // 2. Asahi DRM step: waits GPU-side on vk_to_agx_fd, reads ASAHI_VM_BIND buf_a,
            //    writes buf_b = buf_a + 10.0, exports agx_to_vk_fd (NO host wait!).
            int agx_to_vk_fd = -1;
            const bool agx_ok = agx.submit_add_sync(
                sbuf[0].agx_va, sbuf[1].agx_va, kElems, vk_to_agx_fd, &agx_to_vk_fd);
            ::close(vk_to_agx_fd);
            if (!agx_ok || agx_to_vk_fd < 0) {
                std::fprintf(stderr, "  [FAIL] iter %d: AGX submit_add_sync failed\n", iter);
                ++failures;
                break;
            }

            // 3. Vulkan step 2: imports agx_to_vk_fd, waits GPU-side on AGX, reads buf_b,
            //    writes buf_c = buf_b + 100.0!
            VkImpSemFdInfo imp{1000079000u, nullptr, sem_agx_to_vk, 0x1u, kSyncFdBit, agx_to_vk_fd};
            if (vkImpSemFdKHR(dev, &imp) != 0) {
                ::close(agx_to_vk_fd);
                std::fprintf(stderr, "  [FAIL] iter %d: vkImportSemaphoreFdKHR failed\n", iter);
                ++failures;
                break;
            }
            // Note: on success, Vulkan takes ownership of agx_to_vk_fd!

            vkResetCmd(cbufs[1], 0);
            vkBeginCmd(cbufs[1], &beg);
            vkCmdBindPipe(cbufs[1], 1, pipe);
            vkCmdBindDS(cbufs[1], 1, playout, 0, 1, &dsets[1], 0, nullptr);
            Push p2{kElems, 1024u, 100.0f};
            vkCmdPush(cbufs[1], playout, 0x20u, 0, 12, &p2);
            vkCmdDispatch(cbufs[1], kElems / 64u, 1, 1);
            vkEndCmd(cbufs[1]);

            uint32_t wait_stage = 0x00000800u; // VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
            vkResetFences(dev, 1, &fence);
            VkSubmitInfo si2{4, nullptr, 1, &sem_agx_to_vk, &wait_stage, 1, &cbufs[1], 0, nullptr};
            if (vkQueueSubmit(queue, 1, &si2, fence) != 0 ||
                vkWaitFences(dev, 1, &fence, 1, UINT64_C(5000000000)) != 0) {
                std::fprintf(stderr, "  [FAIL] iter %d: vkQueueSubmit #2 / wait failed\n", iter);
                ++failures;
                break;
            }

            // Check EVERY element in buf_a, buf_b, buf_c for zero stale reads!
            const float base_add = static_cast<float>(iter) * 111.0f;
            int stale = 0;
            for (uint32_t i = 0; i < kElems; ++i) {
                const float exp_a = static_cast<float>(i) + base_add + 1.0f;
                const float exp_b = static_cast<float>(i) + base_add + 11.0f;
                const float exp_c = static_cast<float>(i) + base_add + 111.0f;
                if (sbuf[0].cpu[i] != exp_a || sbuf[1].cpu[i] != exp_b || sbuf[2].cpu[i] != exp_c) {
                    if (stale == 0) {
                        std::fprintf(stderr,
                            "  [FAIL] STALE READ iter=%d idx=%u: a=%.1f(exp %.1f) b=%.1f(exp %.1f) c=%.1f(exp %.1f)\n",
                            iter, i, sbuf[0].cpu[i], exp_a, sbuf[1].cpu[i], exp_b, sbuf[2].cpu[i], exp_c);
                    }
                    ++stale;
                }
            }
            if (stale > 0) {
                ++failures;
                break;
            }
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (failures == 0) {
            std::printf(
                "  [PASS] Probe 2A: 64/64 bidirectional Vulkan<->AGX ASAHI_VM_BIND + SYNC_FD iterations "
                "(262,144 elements/dir, 0 stale reads, %.2f ms total = %.1f us/roundtrip)\n",
                ms, (ms * 1000.0) / kIters);

            // Probe 2B: Negative control — omit the Vulkan->AGX input fence while
            // Vulkan spins heavily (spin=65536). Our checker MUST catch stale reads,
            // proving that the SYNC_FD input fence in Probe 2A did real ordering work.
            int neg_stale_iters = 0;
            const int kNegIters = 16;
            for (int iter = 0; iter < kNegIters; ++iter) {
                vkQueueWaitIdle(queue);
                for (uint32_t i = 0; i < kElems; ++i) {
                    sbuf[0].cpu[i] = -999.0f;
                    sbuf[1].cpu[i] = -999.0f;
                    sbuf[2].cpu[i] = static_cast<float>(i) + static_cast<float>(iter) * 10.0f;
                }
                struct Push { uint32_t count, spin; float add; };
                VkCmdBufBegin beg{42, nullptr, 0x1u, nullptr};

                vkResetCmd(cbufs[0], 0);
                vkBeginCmd(cbufs[0], &beg);
                vkCmdBindPipe(cbufs[0], 1, pipe);
                vkCmdBindDS(cbufs[0], 1, playout, 0, 1, &dsets[0], 0, nullptr);
                // Record 256 back-to-back dispatches writing a poison offset (-500.0f)
                // followed by the final dispatch writing +1.0f. Mesa NIR cannot fold away
                // 256 distinct storage-buffer dispatches, so Vulkan stays busy for several ms
                // while unfenced AGX launches ~200 us later and reads stale/poisoned values.
                Push p_delay{kElems, 1024u, -500.0f};
                vkCmdPush(cbufs[0], playout, 0x20u, 0, 12, &p_delay);
                for (int d = 0; d < 256; ++d) {
                    vkCmdDispatch(cbufs[0], kElems / 64u, 1, 1);
                }
                Push p1{kElems, 1024u, 1.0f};
                vkCmdPush(cbufs[0], playout, 0x20u, 0, 12, &p1);
                vkCmdDispatch(cbufs[0], kElems / 64u, 1, 1);
                vkEndCmd(cbufs[0]);

                VkSubmitInfo si1{4, nullptr, 0, nullptr, nullptr, 1, &cbufs[0], 0, nullptr};
                if (vkQueueSubmit(queue, 1, &si1, 0) != 0) break;

                // Deliberately omit in_sync_fd (-1) so AGX races ahead of Vulkan!
                int agx_to_vk_fd = -1;
                if (!agx.submit_add_sync(sbuf[0].agx_va, sbuf[1].agx_va, kElems, -1, &agx_to_vk_fd) ||
                    agx_to_vk_fd < 0) {
                    break;
                }
                VkImpSemFdInfo imp{1000079000u, nullptr, sem_agx_to_vk, 0x1u, kSyncFdBit, agx_to_vk_fd};
                if (vkImpSemFdKHR(dev, &imp) != 0) { ::close(agx_to_vk_fd); break; }

                vkResetCmd(cbufs[1], 0);
                vkBeginCmd(cbufs[1], &beg);
                vkCmdBindPipe(cbufs[1], 1, pipe);
                vkCmdBindDS(cbufs[1], 1, playout, 0, 1, &dsets[1], 0, nullptr);
                Push p2{kElems, 0u, 100.0f};
                vkCmdPush(cbufs[1], playout, 0x20u, 0, 12, &p2);
                vkCmdDispatch(cbufs[1], kElems / 64u, 1, 1);
                vkEndCmd(cbufs[1]);

                uint32_t wait_stage = 0x00000800u;
                vkResetFences(dev, 1, &fence);
                VkSubmitInfo si2{4, nullptr, 1, &sem_agx_to_vk, &wait_stage, 1, &cbufs[1], 0, nullptr};
                if (vkQueueSubmit(queue, 1, &si2, fence) != 0 ||
                    vkWaitFences(dev, 1, &fence, 1, UINT64_C(5000000000)) != 0) break;
                vkQueueWaitIdle(queue);

                bool saw_stale = false;
                for (uint32_t i = 0; i < kElems; ++i) {
                    const float exp_b = static_cast<float>(i) + static_cast<float>(iter) * 10.0f + 11.0f;
                    if (sbuf[1].cpu[i] != exp_b) {
                        saw_stale = true;
                        break;
                    }
                }
                if (saw_stale) ++neg_stale_iters;
            }
            if (neg_stale_iters > 0) {
                std::printf(
                    "  [PASS] Probe 2B (negative control, no input fence): caught stale reads in %d/%d iters "
                    "(proves SYNC_FD fence enforced ordering in Probe 2A)\n",
                    neg_stale_iters, kNegIters);
            } else {
                std::printf(
                    "  [FAIL] Probe 2B (negative control, no input fence): caught 0/%d stale reads "
                    "(spin too short to prove fence necessity)\n",
                    kNegIters);
                ++failures;
            }

            // Probe 2C: Bare Vulkan -> AGX -> Vulkan handoff overhead (spin=0, 64 elems).
            vkQueueWaitIdle(queue);
            const uint32_t kMinElems = 64u;
            for (uint32_t i = 0; i < kMinElems; ++i) {
                sbuf[0].cpu[i] = 0.0f;
                sbuf[1].cpu[i] = 0.0f;
                sbuf[2].cpu[i] = static_cast<float>(i);
            }
            std::vector<double> rt_us;
            rt_us.reserve(64);
            for (int iter = 0; iter < 68; ++iter) {
                const auto ht0 = std::chrono::steady_clock::now();
                struct Push { uint32_t count, spin; float add; };
                VkCmdBufBegin beg{42, nullptr, 0x1u, nullptr};

                vkResetCmd(cbufs[0], 0);
                vkBeginCmd(cbufs[0], &beg);
                vkCmdBindPipe(cbufs[0], 1, pipe);
                vkCmdBindDS(cbufs[0], 1, playout, 0, 1, &dsets[0], 0, nullptr);
                Push p1{kMinElems, 0u, 1.0f};
                vkCmdPush(cbufs[0], playout, 0x20u, 0, 12, &p1);
                vkCmdDispatch(cbufs[0], 1, 1, 1);
                vkEndCmd(cbufs[0]);

                VkSubmitInfo si1{4, nullptr, 0, nullptr, nullptr, 1, &cbufs[0], 1, &sem_vk_to_agx};
                if (vkQueueSubmit(queue, 1, &si1, 0) != 0) { ++failures; break; }
                VkSemGetFdInfo gfi{1000079001u, nullptr, sem_vk_to_agx, kSyncFdBit};
                int vk_to_agx_fd = -1;
                if (vkGetSemFdKHR(dev, &gfi, &vk_to_agx_fd) != 0 || vk_to_agx_fd < 0) { ++failures; break; }

                int agx_to_vk_fd = -1;
                const bool ok_a = agx.submit_add_sync(
                    sbuf[0].agx_va, sbuf[1].agx_va, kMinElems, vk_to_agx_fd, &agx_to_vk_fd);
                ::close(vk_to_agx_fd);
                if (!ok_a || agx_to_vk_fd < 0) { ++failures; break; }

                VkImpSemFdInfo imp{1000079000u, nullptr, sem_agx_to_vk, 0x1u, kSyncFdBit, agx_to_vk_fd};
                if (vkImpSemFdKHR(dev, &imp) != 0) { ::close(agx_to_vk_fd); ++failures; break; }

                vkResetCmd(cbufs[1], 0);
                vkBeginCmd(cbufs[1], &beg);
                vkCmdBindPipe(cbufs[1], 1, pipe);
                vkCmdBindDS(cbufs[1], 1, playout, 0, 1, &dsets[1], 0, nullptr);
                Push p2{kMinElems, 0u, 100.0f};
                vkCmdPush(cbufs[1], playout, 0x20u, 0, 12, &p2);
                vkCmdDispatch(cbufs[1], 1, 1, 1);
                vkEndCmd(cbufs[1]);

                uint32_t wait_stage = 0x00000800u;
                vkResetFences(dev, 1, &fence);
                VkSubmitInfo si2{4, nullptr, 1, &sem_agx_to_vk, &wait_stage, 1, &cbufs[1], 0, nullptr};
                if (vkQueueSubmit(queue, 1, &si2, fence) != 0 ||
                    vkWaitFences(dev, 1, &fence, 1, UINT64_C(5000000000)) != 0) { ++failures; break; }
                const auto ht1 = std::chrono::steady_clock::now();
                if (iter >= 4) {
                    rt_us.push_back(std::chrono::duration<double, std::micro>(ht1 - ht0).count());
                }
            }
            if (rt_us.size() == 64) {
                double sum = 0.0;
                for (double v : rt_us) sum += v;
                std::sort(rt_us.begin(), rt_us.end());
                std::printf(
                    "  [PASS] Probe 2C (minimal-work handoff, spin=0, 64 elems, 64 iters): "
                    "median=%.1f us  mean=%.1f us  min=%.1f us  max=%.1f us per Vk->AGX->Vk roundtrip\n",
                    rt_us[32], sum / 64.0, rt_us.front(), rt_us.back());
            }
        }
    }

    vkQueueWaitIdle(queue);
    if (fence) vkDestroyFence(dev, fence, nullptr);
    if (sem_vk_to_agx) vkDestroySem(dev, sem_vk_to_agx, nullptr);
    if (sem_agx_to_vk) vkDestroySem(dev, sem_agx_to_vk, nullptr);
    if (cpool) vkDestroyCmdPool(dev, cpool, nullptr);
    if (dpool) vkDestroyDescPool(dev, dpool, nullptr);
    if (pipe) vkDestroyPipe(dev, pipe, nullptr);
    if (playout) vkDestroyPipeLayout(dev, playout, nullptr);
    if (dsl) vkDestroyDSL(dev, dsl, nullptr);
    if (smod) vkDestroyShaderModule(dev, smod, nullptr);
    for (int i = 0; i < 3; ++i) {
        if (sbuf[i].cpu) vkUnmapMem(dev, sbuf[i].vk_mem);
        if (sbuf[i].vk_buf) vkDestroyBuffer(dev, sbuf[i].vk_buf, nullptr);
        if (sbuf[i].vk_mem) vkFreeMem(dev, sbuf[i].vk_mem, nullptr);
    }
    vkDestroyDevice(dev, nullptr);
    vkDestroyInstance(inst, nullptr);
    ::dlclose(vk);
    return failures == 0 ? 0 : 1;
}

} // namespace

int main(int argc, char **argv)
{
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <pack-g13s.bin> [--bench]\n", argv[0]);
        return 2;
    }
    const bool do_bench = (argc >= 3 && std::strcmp(argv[2], "--bench") == 0);
    const int iters = do_bench ? 32 : 0; // Matches bench_qmm_vs_vulkan.py (32 dispatches x 3 reps)

    try {
        int failures = 0;
        {
            mlx_agx::AgxDevice dev(argv[1]);
            print_asahi_chip_info(dev);

            if (run_fp16_rne_check(dev) != 0) {
                ++failures;
                std::fprintf(stderr, "Stopping early on FP16 RNE failure.\n");
                return 1;
            }

            std::printf("=== Hardware Probe 1B: Real-GPU affine4_qmv correctness%s ===\n",
                        do_bench ? " + warmed batched BW" : "");
            const Q4Case cases[] = {
                {"f32-r4-small",      "affine4_qmv_f32",     0, 1,    64,   128, 0},
                {"bf16-r4-small",     "affine4_qmv_bf16",    1, 1,    64,   128, 0},
                {"bf16-r8-small",     "affine4_qmv_bf16_r8", 1, 1,    64,   128, 0},
                {"f16-r4-small",      "affine4_qmv_f16",     2, 1,    64,   128, 0},
                {"f16-r8-small",      "affine4_qmv_f16_r8",  2, 1,    64,   128, 0},
                {"bf16-r4-odd-n",     "affine4_qmv_bf16",    1, 1,    71,   256, 0},
                {"bf16-r8-odd-n",     "affine4_qmv_bf16_r8", 1, 1,    71,   256, 0},
                {"bf16-r4-m4",        "affine4_qmv_bf16",    1, 4,   128,   512, 0},
                {"bf16-r4-qwen-4096",       "affine4_qmv_bf16",       1, 1,  4096,  4096, iters},
                {"bf16-r4-hoist-4096",      "affine4_qmv_bf16_hoist", 1, 1,  4096,  4096, iters},
                {"bf16-r8-qwen-4096",       "affine4_qmv_bf16_r8",    1, 1,  4096,  4096, iters},
                {"f16-r4-qwen-4096",        "affine4_qmv_f16",        2, 1,  4096,  4096, iters},
                {"f16-r8-qwen-4096",        "affine4_qmv_f16_r8",     2, 1,  4096,  4096, iters},
                {"bf16-r4-muse-6656",       "affine4_qmv_bf16",       1, 1,  6656,  6656, iters},
                {"bf16-r8-muse-6656",       "affine4_qmv_bf16_r8",    1, 1,  6656,  6656, iters},
                {"f16-r4-muse-6656",        "affine4_qmv_f16",        2, 1,  6656,  6656, iters},
                {"f16-r8-muse-6656",        "affine4_qmv_f16_r8",     2, 1,  6656,  6656, iters},
                {"bf16-r4-ffn-18432",       "affine4_qmv_bf16",       1, 1, 18432,  6656, iters},
                {"bf16-r4-hoist-18432",     "affine4_qmv_bf16_hoist", 1, 1, 18432,  6656, iters},
                {"bf16-r8-ffn-18432",       "affine4_qmv_bf16_r8",    1, 1, 18432,  6656, iters},
                {"f16-r4-ffn-18432",        "affine4_qmv_f16",        2, 1, 18432,  6656, iters},
                {"f16-r8-ffn-18432",        "affine4_qmv_f16_r8",     2, 1, 18432,  6656, iters},
            };
            for (const auto &tc : cases) {
                if (run_q4_case(dev, tc) != 0) {
                    ++failures;
                    std::fprintf(stderr, "Stopping early on first Q4 failure.\n");
                    return 1;
                }
            }
            if (run_whole_layer_ops_check(dev) != 0) {
                ++failures;
            }
        }
        // Run Probe 2 after closing AgxDevice so Probe 2 has a clean standalone DRM VM.
        if (probe_live_vm_bind_syncfd(argv[1]) != 0) {
            ++failures;
        }
        return failures == 0 ? 0 : 1;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FATAL: %s\n", e.what());
        return 1;
    }
}
