// SPDX-License-Identifier: MIT
// Startup GPU-vs-CPU verification of four real kernels from the shipped pack
// (cooperative matrix, MoE expert, split+merge GQA attention, and 4-token verify).
// Each stage launches >= 128 workgroups (more than any supported GPU core count),
// seeds output buffers with quiet NaNs, surrounds outputs with guard words, and
// compares every output against a double-precision CPU reference.
//
// Included once by backend.cpp right before Device::init().
// Runs automatically when ba_unvalidated(dev) is true, or on demand when
// GGML_AGX_SELF_CHECK=1 is set.

static uint16_t sc_f32_to_f16(float x)
{
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t exp = (u >> 23) & 0xffu;
    const uint32_t mant = u & 0x7fffffu;
    if (exp == 0xffu)
        return uint16_t(sign | 0x7c00u | (mant ? 0x0200u : 0u));
    const int e = int(exp) - 127 + 15;
    if (e >= 31)
        return uint16_t(sign | 0x7c00u);
    if (e <= 0) {
        if (e < -10)
            return uint16_t(sign);
        const uint32_t m = (mant | 0x800000u) >> (14 - e);
        return uint16_t(sign | ((m + 1u) >> 1));
    }
    const uint32_t rounded = (mant + 0x1000u) >> 13;
    if (rounded == 0x400u)
        return uint16_t(sign | (uint32_t(e + 1) << 10));
    return uint16_t(sign | (uint32_t(e) << 10) | rounded);
}

static float sc_f16_to_f32(uint16_t h)
{
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x3ffu;
    uint32_t u;
    if (exp == 0) {
        if (!mant) {
            u = sign;
        } else {
            int e = -14;
            uint32_t m = mant;
            while (!(m & 0x400u)) {
                m <<= 1;
                --e;
            }
            m &= 0x3ffu;
            u = sign | (uint32_t(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7f800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static constexpr uint32_t sc_guard_word = 0xa5a55a5au;
static constexpr size_t sc_guard_bytes = 256;
static constexpr size_t sc_guard_words = sc_guard_bytes / sizeof(uint32_t);

static size_t sc_align(size_t off)
{
    return (off + 255u) & ~size_t(255u);
}

static void sc_arm_output(uint8_t *base, size_t pre_off, size_t out_off, size_t out_floats, size_t post_off)
{
    uint32_t *pre = reinterpret_cast<uint32_t *>(base + pre_off);
    uint32_t *out = reinterpret_cast<uint32_t *>(base + out_off);
    uint32_t *post = reinterpret_cast<uint32_t *>(base + post_off);
    for (size_t i = 0; i < sc_guard_words; ++i)
        pre[i] = post[i] = sc_guard_word;
    for (size_t i = 0; i < out_floats; ++i)
        out[i] = 0x7fc00000u; // quiet NaN catches silent no-ops
}

static bool sc_verify_output(const char *stage, const uint8_t *base, size_t pre_off, size_t out_off,
                             size_t post_off, const double *ref, size_t n, double tol)
{
    const uint32_t *pre = reinterpret_cast<const uint32_t *>(base + pre_off);
    const float *got = reinterpret_cast<const float *>(base + out_off);
    const uint32_t *post = reinterpret_cast<const uint32_t *>(base + post_off);
    for (size_t i = 0; i < sc_guard_words; ++i) {
        if (pre[i] != sc_guard_word) {
            fprintf(stderr, "[ggml-agx] startup self-check FAILED (%s): pre-guard[%zu] overwritten\n", stage, i);
            return false;
        }
        if (post[i] != sc_guard_word) {
            fprintf(stderr, "[ggml-agx] startup self-check FAILED (%s): post-guard[%zu] overwritten\n", stage, i);
            return false;
        }
    }
    for (size_t i = 0; i < n; ++i) {
        uint32_t bits;
        memcpy(&bits, &got[i], sizeof(bits));
        if ((bits & 0x7f800000u) == 0x7f800000u) {
            fprintf(stderr, "[ggml-agx] startup self-check FAILED (%s): non-finite output at [%zu] (expected %g)\n",
                    stage, i, ref[i]);
            return false;
        }
        const double diff = std::abs(double(got[i]) - ref[i]);
        if (diff > tol) {
            fprintf(stderr, "[ggml-agx] startup self-check FAILED (%s): mismatch at [%zu] got %.6g expected %.6g (diff %.6g > %.6g)\n",
                    stage, i, double(got[i]), ref[i], diff, tol);
            return false;
        }
    }
    return true;
}

static void sc_fill_q8_0(uint8_t *dst, float *dequant, u32 rows, u32 cols)
{
    static const float scales[4] = {0.125f, -0.25f, 0.25f, -0.125f};
    const u32 blocks = cols / 32u;
    for (u32 r = 0; r < rows; ++r) {
        for (u32 b = 0; b < blocks; ++b) {
            uint8_t *blk = dst + (size_t(r) * blocks + b) * 34u;
            const float d = scales[(r * 3u + b * 5u) & 3u];
            const uint16_t dh = sc_f32_to_f16(d);
            memcpy(blk, &dh, 2);
            int8_t *qs = reinterpret_cast<int8_t *>(blk + 2);
            for (u32 j = 0; j < 32u; ++j) {
                const int q = int((r * 7u + b * 11u + j * 3u) % 15u) - 7;
                qs[j] = int8_t(q);
                dequant[size_t(r) * cols + b * 32u + j] = d * float(q);
            }
        }
    }
}

static void sc_fill_q6_k(uint8_t *dst, float *dequant, u32 rows)
{
    static const float scales[4] = {0.0625f, -0.0625f, 0.125f, -0.03125f};
    for (u32 r = 0; r < rows; ++r) {
        uint8_t *blk = dst + size_t(r) * 210u;
        uint8_t *ql = blk;
        uint8_t *qh = blk + 128;
        int8_t *sc = reinterpret_cast<int8_t *>(blk + 192);
        const float d = scales[r & 3u];
        const uint16_t dh = sc_f32_to_f16(d);
        memcpy(blk + 208, &dh, 2);
        for (u32 i = 0; i < 16u; ++i)
            sc[i] = int8_t(int((r * 5u + i * 3u) % 9u) - 4);
        memset(ql, 0, 128);
        memset(qh, 0, 64);
        float *out = dequant + size_t(r) * 256u;
        for (u32 half = 0; half < 2u; ++half) {
            uint8_t *qlp = ql + half * 64u;
            uint8_t *qhp = qh + half * 32u;
            const int8_t *scp = sc + half * 8u;
            float *yp = out + half * 128u;
            for (u32 l = 0; l < 32u; ++l) {
                const u32 is = l / 16u;
                const u32 base = r * 13u + half * 7u + l;
                const u32 u0 = (base * 5u + 1u) & 63u;
                const u32 u1 = (base * 7u + 3u) & 63u;
                const u32 u2 = (base * 11u + 5u) & 63u;
                const u32 u3 = (base * 13u + 7u) & 63u;
                qlp[l] = uint8_t((u0 & 0xfu) | ((u2 & 0xfu) << 4));
                qlp[l + 32u] = uint8_t((u1 & 0xfu) | ((u3 & 0xfu) << 4));
                qhp[l] = uint8_t(((u0 >> 4) & 3u) | (((u1 >> 4) & 3u) << 2) |
                                 (((u2 >> 4) & 3u) << 4) | (((u3 >> 4) & 3u) << 6));
                yp[l + 0u] = d * float(scp[is + 0u]) * float(int(u0) - 32);
                yp[l + 32u] = d * float(scp[is + 2u]) * float(int(u1) - 32);
                yp[l + 64u] = d * float(scp[is + 4u]) * float(int(u2) - 32);
                yp[l + 96u] = d * float(scp[is + 6u]) * float(int(u3) - 32);
            }
        }
    }
}

static bool sc_run_matrix(ba_device *dev, const std::map<std::string, ba_kernel> &shaders,
                          uint8_t *base, u64 va_base, size_t buf_bytes)
{
    auto it = shaders.find("mm_q8_0");
    if (it == shaders.end()) {
        fprintf(stderr, "[ggml-agx] startup self-check FAILED (matrix): missing mm_q8_0 kernel\n");
        return false;
    }
    // 16 x 8 = 128 cooperative-matrix workgroups (128 threads/wg, 64x32 tiles, K=64 = 2 Q8_0 blocks).
    constexpr u32 M = 1024, N = 256, K = 64;
    const size_t a_off = 0;
    const size_t b_off = sc_align(a_off + size_t(M) * (K / 32u) * 34u);
    const size_t pre_off = sc_align(b_off + size_t(N) * K * sizeof(float));
    const size_t d_off = pre_off + sc_guard_bytes;
    const size_t post_off = sc_align(d_off + size_t(M) * N * sizeof(float));
    if (post_off + sc_guard_bytes > buf_bytes)
        return false;

    std::vector<float> a_f32(size_t(M) * K);
    sc_fill_q8_0(base + a_off, a_f32.data(), M, K);
    float *b_ptr = reinterpret_cast<float *>(base + b_off);
    static const float bvals[5] = {-0.5f, -0.25f, 0.0f, 0.25f, 0.5f};
    for (u32 c = 0; c < N; ++c)
        for (u32 k = 0; k < K; ++k)
            b_ptr[size_t(c) * K + k] = bvals[(c * 7u + k * 3u) % 5u];
    sc_arm_output(base, pre_off, d_off, size_t(M) * N, post_off);

    const ba_args args = {
        {va_base + a_off, va_base + b_off, va_base + d_off},
        {M, N, K, K, K, M, K * M, K * N, M * N, 0, 1, K, 1, 1, 1, 1, N},
        {M / 64u, N / 32u, 1},
        0,
    };
    if (ba_begin(dev, 0) || ba_record(dev, &it->second, &args) || ba_run(dev)) {
        fprintf(stderr, "[ggml-agx] startup self-check FAILED (matrix/mm_q8_0): dispatch failed\n");
        return false;
    }

    std::vector<double> ref(size_t(M) * N);
    for (u32 c = 0; c < N; ++c) {
        const float *bc = b_ptr + size_t(c) * K;
        for (u32 r = 0; r < M; ++r) {
            const float *ar = a_f32.data() + size_t(r) * K;
            double acc = 0.0;
            for (u32 k = 0; k < K; ++k)
                acc += double(ar[k]) * double(bc[k]);
            ref[size_t(c) * M + r] = acc;
        }
    }
    return sc_verify_output("matrix/mm_q8_0", base, pre_off, d_off, post_off, ref.data(), ref.size(), 1e-3);
}

static bool sc_run_expert(ba_device *dev, const std::map<std::string, ba_kernel> &shaders,
                          uint8_t *base, u64 va_base, size_t buf_bytes)
{
    auto it = shaders.find("id_q6_k_256_p2");
    if (it == shaders.end()) {
        fprintf(stderr, "[ggml-agx] startup self-check FAILED (expert): missing id_q6_k_256_p2 kernel\n");
        return false;
    }
    // 64 x 3 = 192 workgroups: 2 routed experts (2 and 0) + 1 out-of-range ID (99 -> zero fill).
    constexpr u32 K = 256, N = 128, EXPERTS = 4, SLOTS = 3;
    const size_t a_off = 0;
    const size_t x_off = sc_align(a_off + size_t(EXPERTS) * N * 210u);
    const size_t ids_off = sc_align(x_off + size_t(SLOTS) * K * sizeof(float));
    const size_t pre_off = sc_align(ids_off + size_t(SLOTS) * sizeof(u32));
    const size_t y_off = pre_off + sc_guard_bytes;
    const size_t post_off = sc_align(y_off + size_t(SLOTS) * N * sizeof(float));
    if (post_off + sc_guard_bytes > buf_bytes)
        return false;

    std::vector<float> a_f32(size_t(EXPERTS) * N * K);
    sc_fill_q6_k(base + a_off, a_f32.data(), EXPERTS * N);
    float *x_ptr = reinterpret_cast<float *>(base + x_off);
    static const float xvals[5] = {-0.5f, -0.25f, 0.125f, 0.25f, 0.5f};
    for (u32 s = 0; s < SLOTS; ++s)
        for (u32 k = 0; k < K; ++k)
            x_ptr[size_t(s) * K + k] = xvals[(s * 11u + k * 5u) % 5u];
    u32 *ids = reinterpret_cast<u32 *>(base + ids_off);
    ids[0] = 2u;
    ids[1] = 0u;
    ids[2] = 99u; // invalid expert ID must zero-fill output
    sc_arm_output(base, pre_off, y_off, size_t(SLOTS) * N, post_off);

    const ba_args args = {
        {va_base + a_off, va_base + x_off, va_base + y_off, va_base + x_off, va_base + x_off, va_base + ids_off},
        {K, K, K, N, K * N, SLOTS * K, SLOTS * N, 0, SLOTS, SLOTS, EXPERTS, SLOTS, 1},
        {N / 2u, SLOTS, 1},
        0,
    };
    if (ba_begin(dev, 0) || ba_record(dev, &it->second, &args) || ba_run(dev)) {
        fprintf(stderr, "[ggml-agx] startup self-check FAILED (expert/id_q6_k_256_p2): dispatch failed\n");
        return false;
    }

    std::vector<double> ref(size_t(SLOTS) * N, 0.0);
    for (u32 s = 0; s < SLOTS; ++s) {
        if (ids[s] >= EXPERTS)
            continue;
        const float *xs = x_ptr + size_t(s) * K;
        for (u32 r = 0; r < N; ++r) {
            const float *ar = a_f32.data() + (size_t(ids[s]) * N + r) * K;
            double acc = 0.0;
            for (u32 k = 0; k < K; ++k)
                acc += double(ar[k]) * double(xs[k]);
            ref[size_t(s) * N + r] = acc;
        }
    }
    return sc_verify_output("expert/id_q6_k_256_p2", base, pre_off, y_off, post_off, ref.data(), ref.size(), 1e-3);
}

static bool sc_run_attention(ba_device *dev, const std::map<std::string, ba_kernel> &shaders,
                             uint8_t *base, u64 va_base, size_t buf_bytes)
{
    auto it_split = shaders.find("split64");
    auto it_merge = shaders.find("merge64");
    if (it_split == shaders.end() || it_merge == shaders.end()) {
        fprintf(stderr, "[ggml-agx] startup self-check FAILED (attention): missing split64/merge64 kernels\n");
        return false;
    }
    if (ba_prepare_scratch(dev)) {
        fprintf(stderr, "[ggml-agx] startup self-check FAILED (attention): scratch allocation failed\n");
        return false;
    }
    // 16 x 2 x 4 = 128 split workgroups -> CDM barrier -> 16 x 2 x 1 = 32 merge workgroups.
    constexpr u32 HEAD = 64, T = 2, H = 16, HK = 4, KV = 32, SEQ = 1, PARTS = 4;
    const size_t q_off = 0;
    const size_t k_off = sc_align(q_off + size_t(HEAD) * T * H * SEQ * sizeof(float));
    const size_t v_off = sc_align(k_off + size_t(HEAD) * KV * HK * SEQ * sizeof(uint16_t));
    const size_t m_off = sc_align(v_off + size_t(HEAD) * KV * HK * SEQ * sizeof(uint16_t));
    const size_t pre_off = sc_align(m_off + size_t(KV) * T * sizeof(uint16_t));
    const size_t d_off = pre_off + sc_guard_bytes;
    const size_t post_off = sc_align(d_off + size_t(HEAD) * H * T * SEQ * sizeof(float));
    if (post_off + sc_guard_bytes > buf_bytes)
        return false;

    float *q_ptr = reinterpret_cast<float *>(base + q_off);
    uint16_t *k_ptr = reinterpret_cast<uint16_t *>(base + k_off);
    uint16_t *v_ptr = reinterpret_cast<uint16_t *>(base + v_off);
    uint16_t *m_ptr = reinterpret_cast<uint16_t *>(base + m_off);

    for (u32 h = 0; h < H; ++h)
        for (u32 t = 0; t < T; ++t)
            for (u32 j = 0; j < HEAD; ++j)
                q_ptr[(size_t(h) * T + t) * HEAD + j] = float(int((h * 5u + t * 11u + j * 3u) % 9u) - 4) * 0.25f;
    for (u32 hk = 0; hk < HK; ++hk)
        for (u32 i = 0; i < KV; ++i)
            for (u32 j = 0; j < HEAD; ++j) {
                const float kv = float(int((hk * 7u + i * 3u + j * 5u) % 9u) - 4) * 0.25f;
                const float vv = float(int((hk * 3u + i * 7u + j * 11u) % 11u) - 5) * 0.125f;
                k_ptr[(size_t(hk) * KV + i) * HEAD + j] = sc_f32_to_f16(kv);
                v_ptr[(size_t(hk) * KV + i) * HEAD + j] = sc_f32_to_f16(vv);
            }
    for (u32 t = 0; t < T; ++t) {
        for (u32 i = 0; i < KV; ++i) {
            // Exercise both -inf causal masking and finite non-zero bias.
            if (t == 0 && i >= KV - 8u)
                m_ptr[size_t(t) * KV + i] = 0xfc00u; // -inf in FP16
            else
                m_ptr[size_t(t) * KV + i] = sc_f32_to_f16(((i + t) & 3u) == 0 ? -0.25f : 0.0f);
        }
    }
    sc_arm_output(base, pre_off, d_off, size_t(HEAD) * H * T * SEQ, post_off);

    const float scale = 0.125f; // 1 / sqrt(64)
    u32 scale_bits;
    memcpy(&scale_bits, &scale, sizeof(scale_bits));
    ba_args split_args = {
        {va_base + q_off, va_base + k_off, va_base + v_off, va_base + m_off, va_base + d_off, BA_SCRATCH_VA},
        {HEAD, T, H, SEQ,
         1, HEAD, HEAD * T, HEAD * T * H,
         HEAD, KV, HK, SEQ,
         1, HEAD, HEAD * KV, HEAD * KV * HK,
         1, HEAD, HEAD * KV, HEAD * KV * HK,
         KV, T, 1, 1,
         scale_bits, 1u, PARTS},
        {H, T, SEQ * PARTS},
        0,
    };
    ba_args merge_args = split_args;
    merge_args.groups[2] = SEQ;

    if (ba_begin(dev, 0) || ba_record(dev, &it_split->second, &split_args) ||
        ba_record(dev, &it_merge->second, &merge_args) || ba_run(dev)) {
        fprintf(stderr, "[ggml-agx] startup self-check FAILED (attention/split64+merge64): dispatch failed\n");
        return false;
    }

    std::vector<double> ref(size_t(HEAD) * H * T * SEQ, 0.0);
    for (u32 t = 0; t < T; ++t) {
        for (u32 h = 0; h < H; ++h) {
            const u32 hk = h / (H / HK);
            const float *qh = q_ptr + (size_t(h) * T + t) * HEAD;
            double scores[KV];
            double peak = -1e300;
            bool any = false;
            for (u32 i = 0; i < KV; ++i) {
                const uint16_t mh = m_ptr[size_t(t) * KV + i];
                if (mh == 0xfc00u) {
                    scores[i] = -1e300;
                    continue;
                }
                double dot = 0.0;
                const uint16_t *ki = k_ptr + (size_t(hk) * KV + i) * HEAD;
                for (u32 j = 0; j < HEAD; ++j)
                    dot += double(qh[j]) * double(sc_f16_to_f32(ki[j]));
                scores[i] = dot * double(scale) + double(sc_f16_to_f32(mh));
                if (!any || scores[i] > peak) {
                    peak = scores[i];
                    any = true;
                }
            }
            double sum = 0.0;
            double acc[HEAD] = {};
            for (u32 i = 0; i < KV; ++i) {
                if (m_ptr[size_t(t) * KV + i] == 0xfc00u)
                    continue;
                const double w = std::exp(scores[i] - peak);
                sum += w;
                const uint16_t *vi = v_ptr + (size_t(hk) * KV + i) * HEAD;
                for (u32 j = 0; j < HEAD; ++j)
                    acc[j] += w * double(sc_f16_to_f32(vi[j]));
            }
            const u32 row = h + H * t;
            for (u32 j = 0; j < HEAD; ++j)
                ref[size_t(row) * HEAD + j] = sum > 0.0 ? acc[j] / sum : 0.0;
        }
    }
    return sc_verify_output("attention/split64+merge64", base, pre_off, d_off, post_off, ref.data(), ref.size(), 1e-3);
}

static bool sc_run_verify(ba_device *dev, const std::map<std::string, ba_kernel> &shaders,
                          uint8_t *base, u64 va_base, size_t buf_bytes)
{
    // On G13S packs use the dedicated 4-token verify kernel (ROWS=4, 512/4 = 128 wg);
    // on AGX3 packs fall back to mv_q8_0_tile4_2 (ROWS=2, 256/2 = 128 wg).
    const char *kname = "mv_q8_0_verify_256";
    u32 rows = 512, tile = 4;
    auto it = shaders.find(kname);
    if (it == shaders.end()) {
        kname = "mv_q8_0_tile4_2";
        rows = 256;
        tile = 2;
        it = shaders.find(kname);
    }
    if (it == shaders.end()) {
        fprintf(stderr, "[ggml-agx] startup self-check FAILED (verify): missing Q8_0 4-token kernel\n");
        return false;
    }
    constexpr u32 K = 256, NCOLS = 4;
    const size_t a_off = 0;
    const size_t x_off = sc_align(a_off + size_t(rows) * (K / 32u) * 34u);
    const size_t pre_off = sc_align(x_off + size_t(NCOLS) * K * sizeof(float));
    const size_t y_off = pre_off + sc_guard_bytes;
    const size_t post_off = sc_align(y_off + size_t(NCOLS) * rows * sizeof(float));
    if (post_off + sc_guard_bytes > buf_bytes)
        return false;

    std::vector<float> a_f32(size_t(rows) * K);
    sc_fill_q8_0(base + a_off, a_f32.data(), rows, K);
    float *x_ptr = reinterpret_cast<float *>(base + x_off);
    static const float xvals[5] = {-0.5f, -0.125f, 0.25f, 0.375f, 0.5f};
    for (u32 c = 0; c < NCOLS; ++c)
        for (u32 k = 0; k < K; ++k)
            x_ptr[size_t(c) * K + k] = xvals[(c * 13u + k * 5u) % 5u];
    sc_arm_output(base, pre_off, y_off, size_t(NCOLS) * rows, post_off);

    const ba_args args = {
        {va_base + a_off, va_base + x_off, va_base + y_off},
        {K, K, K, rows},
        {rows / tile, 1, 1},
        0,
    };
    if (ba_begin(dev, 0) || ba_record(dev, &it->second, &args) || ba_run(dev)) {
        fprintf(stderr, "[ggml-agx] startup self-check FAILED (verify/%s): dispatch failed\n", kname);
        return false;
    }

    std::vector<double> ref(size_t(NCOLS) * rows);
    for (u32 c = 0; c < NCOLS; ++c) {
        const float *xc = x_ptr + size_t(c) * K;
        for (u32 r = 0; r < rows; ++r) {
            const float *ar = a_f32.data() + size_t(r) * K;
            double acc = 0.0;
            for (u32 k = 0; k < K; ++k)
                acc += double(ar[k]) * double(xc[k]);
            ref[size_t(c) * rows + r] = acc;
        }
    }
    const std::string stage = std::string("verify/") + kname;
    return sc_verify_output(stage.c_str(), base, pre_off, y_off, post_off, ref.data(), ref.size(), 1e-3);
}

static bool self_check_pack(ba_device *dev, const std::map<std::string, ba_kernel> &shaders)
{
    constexpr size_t buf_bytes = 2u << 20;
    u32 handle = 0;
    uint8_t *base = static_cast<uint8_t *>(ba_alloc(dev, BA_BUFFERS_VA, buf_bytes, &handle));
    if (!base) {
        fprintf(stderr, "[ggml-agx] startup self-check FAILED: buffer allocation failed\n");
        return false;
    }
    const bool ok =
        sc_run_matrix(dev, shaders, base, BA_BUFFERS_VA, buf_bytes) &&
        sc_run_expert(dev, shaders, base, BA_BUFFERS_VA, buf_bytes) &&
        sc_run_attention(dev, shaders, base, BA_BUFFERS_VA, buf_bytes) &&
        sc_run_verify(dev, shaders, base, BA_BUFFERS_VA, buf_bytes);
    ba_reset(dev);
    const int freed = ba_free(dev, base, BA_BUFFERS_VA, buf_bytes, handle);
    if (!ok || freed) {
        if (ok && freed)
            fprintf(stderr, "[ggml-agx] startup self-check FAILED: buffer release failed\n");
        return false;
    }
    fprintf(stderr, "[ggml-agx] startup self-check PASS (matrix, expert, attention, verify; >=128 workgroups each)\n");
    return true;
}
