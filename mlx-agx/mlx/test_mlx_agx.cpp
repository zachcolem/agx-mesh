// SPDX-License-Identifier: MIT
// Offline end-to-end verification of the mlx-agx thin slice:
//   1. 4-bit affine quantized matmul through agx-runtime called from MLX,
//      compared against MLX CPU mx::quantized_matmul across F32 / BF16 / F16
//      and Muse / Qwen / edge shapes.
//   2. BoltLink GPU-stream all_sum through agx-runtime with two concurrent
//      mock ranks over SOCK_SEQPACKET, including:
//      - FP32 / BF16 / FP16 exact agreement
//      - Multi-chunk tensors larger than one staging slot
//      - End-to-end TP2 column-split 4-bit affine matmul + all_sum vs unsharded CPU MLX
//      - Sentinel word (0x7fc0dead) normalization
//      - Delayed TX writes (proving host BD_EMPTY scan waits for GPU copy)
//      - G13S cached-doorbell simulation (proving fresh 128-byte line polling)
//      - Dead-host heartbeat timeout and check-mode stale header rejection
#include "agx_comm.h"
#include "agx_device.h"
#include "agx_qmm.h"
#include "mock_agx_driver.h"
#include "mock_xdma_peer.h"

#include <mlx/distributed/ops.h>
#include <mlx/mlx.h>

#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace mx = mlx::core;

namespace {

struct ErrorMetrics {
    double rel_l2{0.0};
    double max_abs{0.0};
};

ErrorMetrics compare_arrays(const mx::array &got_in, const mx::array &ref_in)
{
    mx::Stream cpu = mx::default_stream(mx::Device::cpu);
    mx::array got = mx::contiguous(mx::astype(got_in, mx::float32, cpu), false, cpu);
    mx::array ref = mx::contiguous(mx::astype(ref_in, mx::float32, cpu), false, cpu);
    mx::eval({got, ref});
    if (got.shape() != ref.shape()) {
        throw std::runtime_error("shape mismatch in compare_arrays");
    }
    const float *g = got.data<float>();
    const float *r = ref.data<float>();
    double num = 0.0;
    double den = 0.0;
    double max_abs = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(g[i]) || !std::isfinite(r[i])) {
            throw std::runtime_error("non-finite value in compare_arrays");
        }
        const double d = static_cast<double>(g[i]) - static_cast<double>(r[i]);
        num += d * d;
        den += static_cast<double>(r[i]) * static_cast<double>(r[i]);
        max_abs = std::max(max_abs, std::abs(d));
    }
    const double rel = (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
    return ErrorMetrics{rel, max_abs};
}

mx::array make_random_array(const mx::Shape &shape, mx::Dtype dt, uint32_t seed)
{
    size_t count = 1;
    for (int d : shape) count *= static_cast<size_t>(d);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> vals(count);
    for (size_t i = 0; i < count; ++i) vals[i] = dist(rng);

    mx::Stream cpu = mx::default_stream(mx::Device::cpu);
    mx::array a(vals.data(), shape, mx::float32);
    if (dt != mx::float32) {
        a = mx::astype(a, dt, cpu);
    }
    mx::eval(a);
    return a;
}

const char *dtype_name(mx::Dtype dt)
{
    if (dt == mx::float32) return "float32";
    if (dt == mx::bfloat16) return "bfloat16";
    if (dt == mx::float16) return "float16";
    return "other";
}

void test_affine4_qmm(const std::string &pack_path)
{
    std::printf("=== Suite 1: 4-bit affine quantized matmul through agx-runtime vs MLX CPU ===\n");
    auto dev = std::make_shared<mlx_agx::AgxDevice>(pack_path);
    mlx_agx::mock_agx_register_device(*dev);
    mx::Stream cpu = mx::default_stream(mx::Device::cpu);

    struct Case {
        int m, k, n;
        mx::Dtype dt;
        double max_rel_l2;
    };
    const std::vector<Case> cases = {
        // Edge shapes & odd N across all three MLX floating dtypes
        {1,   64,    1, mx::float32,  1e-5},
        {1,   64,    7, mx::float32,  1e-5},
        {1,  128,   13, mx::bfloat16, 1.5e-2},
        {1,  128,   13, mx::float16,  5e-3},
        {1,  192,  257, mx::float32,  1e-5},
        {1,  192,  257, mx::bfloat16, 1.5e-2},
        {1,  192,  257, mx::float16,  5e-3},
        // Multi-token batch (M=4, speculative verify / prefill)
        {4,  256,   73, mx::float32,  1e-5},
        {4,  256,   73, mx::bfloat16, 1.5e-2},
        {4,  256,   73, mx::float16,  5e-3},
        // Realistic Qwen3.6 / Qwen4 & Muse projection shapes
        {1, 2048,  512, mx::bfloat16, 1.5e-2},
        {1, 2048, 2048, mx::float32,  1e-5},
        {1, 6656,  256, mx::bfloat16, 1.5e-2},
        {1, 4096,  256, mx::float16,  5e-3},
    };

    uint32_t seed = 0x1000u;
    for (const auto &c : cases) {
        ++seed;
        mx::array w_dense = make_random_array({c.n, c.k}, c.dt, seed);
        auto q = mx::quantize(w_dense, 64, 4, "affine", std::nullopt, cpu);
        mx::array w_q = q.at(0);
        mx::array scales = q.at(1);
        mx::array biases = q.at(2);
        mx::array x = make_random_array({1, c.m, c.k}, c.dt, seed + 1000u);

        mx::array ref = mx::quantized_matmul(x, w_q, scales, biases, true, 64, 4, "affine", cpu);
        mx::array got = mlx_agx::quantized_matmul_q4(dev, x, w_q, scales, biases, cpu);
        mx::eval({ref, got});

        auto err = compare_arrays(got, ref);
        std::printf("  PASS Q4 %-8s M=%d K=%4d N=%4d  rel_l2=%.3e  max_abs=%.3e\n",
                    dtype_name(c.dt), c.m, c.k, c.n, err.rel_l2, err.max_abs);
        if (err.rel_l2 > c.max_rel_l2) {
            throw std::runtime_error("Q4 affine rel_l2 exceeded tolerance");
        }
    }
    // Verify all wide-load R4 and R8 Q4 kernels are present in the pack.
    for (const char *req_k : {"affine4_qmv_f32", "affine4_qmv_bf16", "affine4_qmv_f16",
                              "affine4_qmv_bf16_r8", "affine4_qmv_f16_r8"}) {
        if (!dev->has_kernel(req_k)) {
            throw std::runtime_error(std::string("missing required kernel in pack: ") + req_k);
        }
    }

    const uint64_t n_dispatches_before_rne = mlx_agx::mock_agx_dispatch_count(*dev);
    if (n_dispatches_before_rne != cases.size()) {
        throw std::runtime_error("unexpected AGX dispatch count in Suite 1");
    }

    // Explicit FP16 RNE midpoint/tie test through Q4 affine matmul:
    // Construct outputs sitting strictly between adjacent float16 values,
    // including positive, negative, and exact half-ULP ties to even vs odd.
    // For x = [1, 1/2048, 0, ...] (exact in FP16), w[r, 0]=1, w[r, 1]=n1 (in 0..15),
    // scale=1, bias=0 -> exact sum = 1.0 + n1 / 2048.0:
    //   n1=1 -> 1.0 + 0.5 ULP -> tie to even -> 1.0 (0x3c00)
    //   n1=2 -> 1.0 + 1.0 ULP -> exact 0x3c01
    //   n1=3 -> 1.0 + 1.5 ULP -> tie to even -> 0x3c02
    //   n1=5 -> 1.0 + 2.5 ULP -> tie to even -> 0x3c02
    //   n1=7 -> 1.0 + 3.5 ULP -> tie to even -> 0x3c04
    // And with scale=-1 -> negative ties (-1.0 - n1/2048.0).
    {
        constexpr int K = 64;
        constexpr int N = 16;
        std::vector<float> x_f32(K, 0.0f);
        x_f32[0] = 1.0f;
        x_f32[1] = 1.0f / 2048.0f; // 0.5 ULP at 1.0 (exact in FP16: 2^-11)
        x_f32[2] = 1.0f / 4096.0f; // 0.25 ULP at 1.0 (exact in FP16: 2^-12)
        mx::array x = mx::astype(mx::array(x_f32.data(), {1, 1, K}, mx::float32), mx::float16, cpu);

        std::vector<uint32_t> w_raw(static_cast<size_t>(N) * (K / 8), 0u);
        std::vector<float> s_f32(N, 1.0f);
        std::vector<float> b_f32(N, 0.0f);
        // Rows 0..7: positive ties and non-ties; Rows 8..15: negative ties and non-ties.
        const uint32_t patterns[8][2] = {
            {1u, 0u}, // +0.50 ULP -> tie to even (0x3c00)
            {1u, 1u}, // +0.75 ULP -> round up   (0x3c01)
            {3u, 0u}, // +1.50 ULP -> tie to even (0x3c02)
            {3u, 1u}, // +1.75 ULP -> round up   (0x3c02)
            {5u, 0u}, // +2.50 ULP -> tie to even (0x3c02)
            {5u, 1u}, // +2.75 ULP -> round up   (0x3c03)
            {7u, 0u}, // +3.50 ULP -> tie to even (0x3c04)
            {0u, 1u}, // +0.25 ULP -> round down (0x3c00)
        };
        for (int r = 0; r < N; ++r) {
            const uint32_t n1 = patterns[r % 8][0];
            const uint32_t n2 = patterns[r % 8][1];
            w_raw[static_cast<size_t>(r) * (K / 8)] = 1u | (n1 << 4) | (n2 << 8);
            s_f32[r] = (r < 8) ? 1.0f : -1.0f;
        }
        mx::array w_q(w_raw.data(), {N, K / 8}, mx::uint32);
        mx::array scales = mx::astype(mx::array(s_f32.data(), {N, 1}, mx::float32), mx::float16, cpu);
        mx::array biases = mx::astype(mx::array(b_f32.data(), {N, 1}, mx::float32), mx::float16, cpu);
        mx::eval({x, w_q, scales, biases});

        mx::array ref = mx::quantized_matmul(x, w_q, scales, biases, true, 64, 4, "affine", cpu);
        mx::array got = mlx_agx::quantized_matmul_q4(dev, x, w_q, scales, biases, cpu);
        mx::eval({ref, got});

        if (std::memcmp(got.data<uint8_t>(), ref.data<uint8_t>(), ref.nbytes()) != 0) {
            throw std::runtime_error("Q4 FP16 RNE tie/midpoint output does not match MLX CPU bitwise");
        }
        std::printf("  PASS Q4 float16  RNE midpoint/tie check (16 pos+neg ties: bitwise == MLX CPU)\n");
    }

    const uint64_t n_dispatches = mlx_agx::mock_agx_dispatch_count(*dev);
    if (n_dispatches != cases.size() + 1u) {
        throw std::runtime_error("unexpected AGX dispatch count in Suite 1");
    }
    std::printf("PASS Suite 1: all %zu Q4 affine cases + FP16 RNE verified (%llu AGX CDM dispatches)\n",
                cases.size(), static_cast<unsigned long long>(n_dispatches));
}

void test_bolt_all_sum_basic_and_tp2(const std::string &pack_path)
{
    std::printf("\n=== Suite 2: BoltLink GPU-stream all_sum with two concurrent mock ranks ===\n");
    mlx_agx::MockXdmaPair link;

    auto dev0 = std::make_shared<mlx_agx::AgxDevice>(pack_path);
    auto dev1 = std::make_shared<mlx_agx::AgxDevice>(pack_path);
    mlx_agx::mock_agx_register_device(*dev0);
    mlx_agx::mock_agx_register_device(*dev1);

    // Enable G13S cached-doorbell simulation on both ranks to prove fresh 128-byte polling works.
    mlx_agx::MockFaultConfig f0{};
    f0.simulate_cached_doorbell = true;
    f0.delay_copy_last_word_us = 400; // Exercise late TX word scan on rank 0
    mlx_agx::MockFaultConfig f1{};
    f1.simulate_cached_doorbell = true;
    mlx_agx::mock_agx_set_faults(*dev0, f0);
    mlx_agx::mock_agx_set_faults(*dev1, f1);

    mlx_agx::CommConfig cfg{};
    cfg.slot_bytes = 16384u; // 12 KiB payload per chunk with 4 KiB check header
    cfg.ring_slots = 4u;
    cfg.bell_sets = 4u;
    cfg.check_header = true;

    auto comm0 = std::make_shared<mlx_agx::AgxBoltComm>(dev0, 0, link.endpoint(0), cfg);
    auto comm1 = std::make_shared<mlx_agx::AgxBoltComm>(dev1, 1, link.endpoint(1), cfg);

    mx::Stream cpu = mx::default_stream(mx::Device::cpu);
    mx::Stream s0 = mx::new_stream(mx::Device::cpu);
    mx::Stream s1 = mx::new_stream(mx::Device::cpu);
    mx::distributed::Group g0 = mlx_agx::make_bolt_group(comm0, s0);
    mx::distributed::Group g1 = mlx_agx::make_bolt_group(comm1, s1);

    // 2A. Direct all_sum across FP32, BF16, FP16, including multi-chunk (> 16 KiB slot) and sentinel word.
    struct ReduceCase {
        size_t n;
        mx::Dtype dt;
        const char *label;
        bool inject_sentinel;
    };
    const std::vector<ReduceCase> cases = {
        {2048,  mx::float32,  "qwen4-2048-f32",   false},
        {2048,  mx::bfloat16, "qwen4-2048-bf16",  false},
        {2048,  mx::float16,  "qwen4-2048-f16",   false},
        {6656,  mx::bfloat16, "muse-6656-bf16",   false},
        {6656,  mx::float32,  "muse-6656-f32-2x", false}, // Spans 3 chunks over 12 KiB payload slots
        {257,   mx::bfloat16, "odd-257-bf16",     false},
        {64,    mx::float32,  "sentinel-f32",     true},
    };

    uint32_t seed = 0x2000u;
    for (const auto &rc : cases) {
        ++seed;
        mx::array a0 = make_random_array({static_cast<int>(rc.n)}, rc.dt, seed);
        mx::array a1 = make_random_array({static_cast<int>(rc.n)}, rc.dt, seed + 500u);

        if (rc.inject_sentinel) {
            // Put the exact BD_EMPTY bit pattern 0x7fc0dead into slot 0 of rank 0.
            std::vector<uint32_t> raw0(rc.n);
            std::memcpy(raw0.data(), a0.data<uint8_t>(), rc.n * 4);
            raw0[0] = mlx_agx::kCommEmptyWord;
            a0 = mx::array(reinterpret_cast<const float *>(raw0.data()), {static_cast<int>(rc.n)}, mx::float32);
            mx::eval(a0);
        }

        // Evaluate both ranks concurrently on their dedicated MLX streams.
        mx::array out0 = mx::distributed::all_sum(a0, g0, s0);
        mx::array out1 = mx::distributed::all_sum(a1, g1, s1);
        mx::eval({out0, out1});

        if (rc.inject_sentinel) {
            // Element 0 was NaN (0x7fc0dead -> 0x7fc00000 on wire); verify both ranks have NaN
            // at index 0 and bitwise-identical finite values for indices 1..n-1.
            const float *p0 = out0.data<float>();
            const float *p1 = out1.data<float>();
            const float *r0 = a0.data<float>();
            const float *r1 = a1.data<float>();
            if (!std::isnan(p0[0]) || !std::isnan(p1[0])) {
                throw std::runtime_error("sentinel NaN was not preserved as NaN on both ranks");
            }
            if (std::memcmp(p0 + 1, p1 + 1, (rc.n - 1) * sizeof(float)) != 0) {
                throw std::runtime_error("sentinel-f32 rank0 != rank1 on finite tail");
            }
            for (size_t i = 1; i < rc.n; ++i) {
                if (p0[i] != r0[i] + r1[i]) {
                    throw std::runtime_error("sentinel-f32 payload mismatch");
                }
            }
            std::printf("  PASS all_sum %-18s n=%5zu (BD_EMPTY sentinel normalized, finite tail bitwise rank0==rank1)\n",
                        rc.label, rc.n);
        } else {
            // Ranks must produce bitwise-identical outputs (a + b == b + a).
            if (std::memcmp(out0.data<uint8_t>(), out1.data<uint8_t>(), out0.nbytes()) != 0) {
                throw std::runtime_error(std::string("rank0 != rank1 bitwise on ") + rc.label);
            }
            mx::array expected = mx::add(a0, a1, cpu);
            mx::eval(expected);
            auto err = compare_arrays(out0, expected);
            std::printf("  PASS all_sum %-18s n=%5zu  rel_l2=%.3e  max_abs=%.3e (bitwise rank0==rank1)\n",
                        rc.label, rc.n, err.rel_l2, err.max_abs);
            if (err.max_abs > 1e-6) {
                throw std::runtime_error(std::string("all_sum numerical mismatch on ") + rc.label);
            }
        }
    }

    // 2A-bis. Explicit FP16 RNE midpoint/tie test for all_sum (positive, negative,
    // exact half-ULP ties to even/odd, and sub-ULP midpoints between adjacent halfs).
    {
        const std::vector<float> v0 = {
            1.0f,  1.0f,  1.0f,  1.0f,  1.0f + 1.0f / 1024.0f,  1.0f + 1.0f / 1024.0f,
            -1.0f, -1.0f, -1.0f, -1.0f, -1.0f - 1.0f / 1024.0f, -1.0f - 1.0f / 1024.0f,
            2.0f,  -2.0f, 0.5f,  -0.5f,
        };
        const std::vector<float> v1 = {
            1.0f / 2048.0f,  3.0f / 4096.0f,  1.0f / 4096.0f,  3.0f / 2048.0f,  1.0f / 2048.0f,  3.0f / 4096.0f,
            -1.0f / 2048.0f, -3.0f / 4096.0f, -1.0f / 4096.0f, -3.0f / 2048.0f, -1.0f / 2048.0f, -3.0f / 4096.0f,
            1.0f / 1024.0f,  -1.0f / 1024.0f, 1.0f / 4096.0f,  -1.0f / 4096.0f,
        };
        mx::array a0 = mx::astype(mx::array(v0.data(), {static_cast<int>(v0.size())}, mx::float32), mx::float16, cpu);
        mx::array a1 = mx::astype(mx::array(v1.data(), {static_cast<int>(v1.size())}, mx::float32), mx::float16, cpu);
        mx::eval({a0, a1});

        mx::array out0 = mx::distributed::all_sum(a0, g0, s0);
        mx::array out1 = mx::distributed::all_sum(a1, g1, s1);
        mx::array expected = mx::add(a0, a1, cpu);
        mx::eval({out0, out1, expected});

        if (std::memcmp(out0.data<uint8_t>(), out1.data<uint8_t>(), out0.nbytes()) != 0 ||
            std::memcmp(out0.data<uint8_t>(), expected.data<uint8_t>(), expected.nbytes()) != 0) {
            throw std::runtime_error("all_sum FP16 RNE midpoint/tie output does not match MLX CPU bitwise");
        }
        std::printf("  PASS all_sum fp16-rne-ties      n=%5zu (16 pos+neg ties: bitwise rank0==rank1==MLX CPU)\n",
                    v0.size());
    }

    // 2B. End-to-end TP2 row-parallel 4-bit affine matmul + GPU-stream all_sum vs unsharded MLX CPU.
    {
        const int K = 2048;
        const int N = 512;
        const int K_half = K / 2;
        mx::array w_full = make_random_array({N, K}, mx::bfloat16, 0x3333u);
        auto q_full = mx::quantize(w_full, 64, 4, "affine", std::nullopt, cpu);
        mx::array w_q = q_full.at(0);
        mx::array s_q = q_full.at(1);
        mx::array b_q = q_full.at(2);
        mx::array x_full = make_random_array({1, 1, K}, mx::bfloat16, 0x4444u);

        mx::array ref = mx::quantized_matmul(x_full, w_q, s_q, b_q, true, 64, 4, "affine", cpu);
        mx::eval(ref);

        // Split K along group-64 boundaries into rank 0 [0..K/2) and rank 1 [K/2..K).
        mx::array x0 = mx::contiguous(mx::slice(x_full, {0, 0, 0}, {1, 1, K_half}, cpu), false, cpu);
        mx::array x1 = mx::contiguous(mx::slice(x_full, {0, 0, K_half}, {1, 1, K}, cpu), false, cpu);
        mx::array w0 = mx::contiguous(mx::slice(w_q, {0, 0}, {N, K_half / 8}, cpu), false, cpu);
        mx::array w1 = mx::contiguous(mx::slice(w_q, {0, K_half / 8}, {N, K / 8}, cpu), false, cpu);
        mx::array sc0 = mx::contiguous(mx::slice(s_q, {0, 0}, {N, K_half / 64}, cpu), false, cpu);
        mx::array sc1 = mx::contiguous(mx::slice(s_q, {0, K_half / 64}, {N, K / 64}, cpu), false, cpu);
        mx::array bi0 = mx::contiguous(mx::slice(b_q, {0, 0}, {N, K_half / 64}, cpu), false, cpu);
        mx::array bi1 = mx::contiguous(mx::slice(b_q, {0, K_half / 64}, {N, K / 64}, cpu), false, cpu);
        mx::eval({x0, x1, w0, w1, sc0, sc1, bi0, bi1});

        auto part0 = mlx_agx::quantized_matmul_q4(dev0, x0, w0, sc0, bi0, s0);
        auto part1 = mlx_agx::quantized_matmul_q4(dev1, x1, w1, sc1, bi1, s1);
        mx::array y0 = mx::distributed::all_sum(part0, g0, s0);
        mx::array y1 = mx::distributed::all_sum(part1, g1, s1);
        mx::eval({y0, y1});

        if (std::memcmp(y0.data<uint8_t>(), y1.data<uint8_t>(), y0.nbytes()) != 0) {
            throw std::runtime_error("TP2 rank0 != rank1 bitwise");
        }
        auto err = compare_arrays(y0, ref);
        std::printf("  PASS TP2 Q4+all_sum BF16 K=%d->2x%d N=%d  rel_l2=%.3e  max_abs=%.3e\n",
                    K, K_half, N, err.rel_l2, err.max_abs);
        if (err.rel_l2 > 2e-2) {
            throw std::runtime_error("TP2 Q4+all_sum rel_l2 exceeded tolerance");
        }
    }

    const auto c0 = comm0->counters();
    const auto c1 = comm1->counters();
    std::printf("  Counters: rank0 exchanges=%llu late_writes=%llu fail=%u | rank1 exchanges=%llu fail=%u\n",
                static_cast<unsigned long long>(c0.exchanges),
                static_cast<unsigned long long>(c0.late_writes),
                c0.fail_bits,
                static_cast<unsigned long long>(c1.exchanges),
                c1.fail_bits);
    if (c0.exchanges == 0 || c0.exchanges != c1.exchanges || c0.fail_bits != 0 || c1.fail_bits != 0) {
        throw std::runtime_error("unexpected comm counters");
    }
    if (c0.late_writes == 0) {
        throw std::runtime_error("expected delayed TX write to be caught by host BD_EMPTY scan");
    }

    comm0->stop();
    comm1->stop();
    std::printf("PASS Suite 2: BoltLink GPU-stream all_sum & TP2 Q4 verified\n");
}

void test_fault_injection(const std::string &pack_path)
{
    std::printf("\n=== Suite 3: Adversarial fault handling (dead-host heartbeat & stale header) ===\n");
    // 3A. Dead-host heartbeat: disable heartbeat and block peer exchange; GPU comm_wait must
    // trip FAIL_DEAD cleanly instead of hanging.
    {
        auto dev = std::make_shared<mlx_agx::AgxDevice>(pack_path);
        mlx_agx::mock_agx_register_device(*dev);
        mlx_agx::CommConfig cfg{};
        cfg.enable_heartbeat = false;
        cfg.wait_lines = 64u;
        cfg.wait_pause[0] = 32u;
        cfg.wait_pause[1] = 2u;
        cfg.wait_pause[2] = 512u;
        cfg.wait_pause[3] = 200u; // Dead-host threshold reached in a few lines
        cfg.xchg_timeout_ms = 500u;

        // Exchange stalls longer than the GPU dead-host window.
        mlx_agx::ExchangeFn stalling_xchg = [](const void *, void *, size_t, uint32_t) -> int {
            std::this_thread::sleep_for(std::chrono::milliseconds(150));
            return -ETIMEDOUT;
        };
        auto comm = std::make_shared<mlx_agx::AgxBoltComm>(dev, 0, stalling_xchg, cfg);
        mlx_agx::AgxBuffer bin = dev->alloc(256);
        mlx_agx::AgxBuffer bout = dev->alloc(256);
        std::memset(bin.cpu, 0, 256);
        comm->enqueue_all_sum_va(bin.gpu_va, bout.gpu_va, 64, mx::float32);

        bool caught = false;
        try {
            comm->sync_and_check();
        } catch (const std::exception &) {
            caught = true;
        }
        const auto c = comm->counters();
        comm->stop();
        dev->free(bout);
        dev->free(bin);
        if (!caught || (c.fail_bits & mlx_agx::kFailDead) == 0u) {
            throw std::runtime_error("dead-host heartbeat fault was not detected as FAIL_DEAD");
        }
        std::printf("  PASS dead-host heartbeat tripped FAIL_DEAD (fail_bits=0x%x)\n", c.fail_bits);
    }

    // 3B. Check-mode stale RX header detection inside comm_add.
    {
        mlx_agx::MockXdmaPair link;
        auto dev0 = std::make_shared<mlx_agx::AgxDevice>(pack_path);
        auto dev1 = std::make_shared<mlx_agx::AgxDevice>(pack_path);
        mlx_agx::mock_agx_register_device(*dev0);
        mlx_agx::mock_agx_register_device(*dev1);

        mlx_agx::MockFaultConfig corrupt{};
        corrupt.corrupt_rx_header_once = true;
        mlx_agx::mock_agx_set_faults(*dev0, corrupt);

        mlx_agx::CommConfig cfg{};
        cfg.check_header = true;
        auto comm0 = std::make_shared<mlx_agx::AgxBoltComm>(dev0, 0, link.endpoint(0), cfg);
        auto comm1 = std::make_shared<mlx_agx::AgxBoltComm>(dev1, 1, link.endpoint(1), cfg);

        mlx_agx::AgxBuffer in0 = dev0->alloc(256), out0 = dev0->alloc(256);
        mlx_agx::AgxBuffer in1 = dev1->alloc(256), out1 = dev1->alloc(256);
        std::memset(in0.cpu, 0, 256);
        std::memset(in1.cpu, 0, 256);

        bool caught0 = false;
        std::thread t0([&]() {
            comm0->enqueue_all_sum_va(in0.gpu_va, out0.gpu_va, 64, mx::float32);
            try {
                comm0->sync_and_check();
            } catch (const std::exception &) {
                caught0 = true;
            }
        });
        std::thread t1([&]() {
            comm1->enqueue_all_sum_va(in1.gpu_va, out1.gpu_va, 64, mx::float32);
            comm1->sync_and_check();
        });
        t0.join();
        t1.join();

        const auto c0 = comm0->counters();
        comm0->stop();
        comm1->stop();
        dev0->free(out0);
        dev0->free(in0);
        dev1->free(out1);
        dev1->free(in1);

        if (!caught0 || (c0.fail_bits & mlx_agx::kFailStale) == 0u) {
            throw std::runtime_error("corrupted check header was not detected as FAIL_STALE");
        }
        std::printf("  PASS check-mode corrupted RX header tripped FAIL_STALE (fail_bits=0x%x)\n", c0.fail_bits);
    }

    std::printf("PASS Suite 3: all adversarial fault tests passed\n");
}

} // namespace

int main(int argc, char **argv)
{
    const std::string pack_path = (argc > 1) ? argv[1] : "build/pack-g13s.bin";
    try {
        test_affine4_qmm(pack_path);
        test_bolt_all_sum_basic_and_tp2(pack_path);
        test_fault_injection(pack_path);
        std::printf("\nALL MLX-AGX OFFLINE TESTS PASSED\n");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
