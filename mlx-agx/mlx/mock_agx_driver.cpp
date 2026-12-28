// SPDX-License-Identifier: MIT
// Offline mock Aurora DRM driver for mlx-agx tests.
// Links directly against the unmodified agx-runtime/src/runtime.c so every
// ba_open / ba_alloc / ba_upload / ba_record / ba_queue_many / ba_run / ba_drain
// call executes the real G13S command stream encoder.
#include "mock_agx_driver.h"
#include "agx_comm.h"

#include <atomic>
using atomic_int = std::atomic<int>;
extern "C" {
#include <agx-runtime/runtime.h>
#include "agx_internal.h"
#include <asahi_drm.h>
}

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace {

enum class KernelId {
    Unknown,
    Affine4QmvF32,
    Affine4QmvBF16,
    Affine4QmvF16,
    Affine4GatherQmvF32,
    Affine4GatherQmvBF16,
    Affine4GatherQmvF16,
    CommCopyWords,
    CommCopyTx,
    CommCopyRaw,
    CommMark,
    CommWait,
    CommAddF32,
    CommAddBF16,
    CommAddF16,
    RmsNormF32,
    RmsNormBF16,
    RmsNormF16,
    ElemwiseF32,
    ElemwiseBF16,
    ElemwiseF16,
    RopeF32,
    RopeBF16,
    RopeF16,
    SdpaD128F32,
    SdpaD128BF16,
    SdpaD128F16,
    SdpaD128P1F32,
    SdpaD128P1BF16,
    SdpaD128P1F16,
    SdpaD128P1Gqa4BF16,
    SdpaD128P1Gqa4F16,
    SdpaD128MergeF32,
    SdpaD128MergeBF16,
    SdpaD128MergeF16,
    SdpaD256BF16,
    SdpaD256F16,
    SdpaD256P1BF16,
    SdpaD256P1F16,
    SdpaD256MergeBF16,
    SdpaD256MergeF16,
    KvAppendU16,
    KvAppendU32,
    Affine8QmvF32,
    Affine8QmvBF16,
    Affine8QmvF16,
    CopyStridedU16,
    CopyStridedU32,
    CastF32BF16,
    CastBF16F32,
    CastF32F16,
    CastF16F32,
    CastBF16F16,
    CastF16BF16,
    ReduceSumRowF32,
    ReduceSumRowBF16,
    ReduceSumRowF16,
    ReduceSumAxisF32,
    ReduceSumAxisBF16,
    ReduceSumAxisF16,
    SoftmaxF32,
    SoftmaxBF16,
    SoftmaxF16,
    ArgPartitionF32,
    ArgPartitionBF16,
    ArgPartitionF16,
    GatherAxisF32,
    GatherAxisBF16,
    GatherAxisF16,
    ConvDw1dF32,
    ConvDw1dBF16,
    ConvDw1dF16,
    GdnRawGatesBF16,
    GdnRawGatesF32,
    GdnDecodeD128BF16,
    GdnDecodeD128SBF16,
};

KernelId classify_kernel(const std::string &name)
{
    if (name == "affine4_qmv_f32") return KernelId::Affine4QmvF32;
    if (name == "affine4_qmv_bf16" || name == "affine4_qmv_bf16_r8" || name == "affine4_qmv_bf16_hoist") return KernelId::Affine4QmvBF16;
    if (name == "affine4_qmv_f16" || name == "affine4_qmv_f16_r8") return KernelId::Affine4QmvF16;
    if (name == "affine4_gather_qmv_f32") return KernelId::Affine4GatherQmvF32;
    if (name == "affine4_gather_qmv_bf16" || name == "affine4_gather_qmv_bf16_k256") return KernelId::Affine4GatherQmvBF16;
    if (name == "affine4_gather_qmv_f16" || name == "affine4_gather_qmv_f16_k256") return KernelId::Affine4GatherQmvF16;
    if (name == "comm_copy_words") return KernelId::CommCopyWords;
    if (name == "comm_copy_tx") return KernelId::CommCopyTx;
    if (name == "comm_copy_raw") return KernelId::CommCopyRaw;
    if (name == "comm_mark") return KernelId::CommMark;
    if (name == "comm_wait") return KernelId::CommWait;
    if (name == "comm_add_f32") return KernelId::CommAddF32;
    if (name == "comm_add_bf16") return KernelId::CommAddBF16;
    if (name == "comm_add_f16") return KernelId::CommAddF16;
    if (name == "rms_norm_f32") return KernelId::RmsNormF32;
    if (name == "rms_norm_bf16" || name == "rms_norm_d128_bf16" || name == "rms_norm_vec4_bf16") return KernelId::RmsNormBF16;
    if (name == "rms_norm_f16" || name == "rms_norm_d128_f16" || name == "rms_norm_vec4_f16") return KernelId::RmsNormF16;
    if (name == "elemwise_f32") return KernelId::ElemwiseF32;
    if (name == "elemwise_bf16" || name == "elemwise_vec4_bf16") return KernelId::ElemwiseBF16;
    if (name == "elemwise_f16" || name == "elemwise_vec4_f16") return KernelId::ElemwiseF16;
    if (name == "rope_f32") return KernelId::RopeF32;
    if (name == "rope_bf16") return KernelId::RopeBF16;
    if (name == "rope_f16") return KernelId::RopeF16;
    if (name == "sdpa_d128_f32") return KernelId::SdpaD128F32;
    if (name == "sdpa_d128_bf16") return KernelId::SdpaD128BF16;
    if (name == "sdpa_d128_f16") return KernelId::SdpaD128F16;
    if (name == "sdpa_d128_p1_f32") return KernelId::SdpaD128P1F32;
    if (name == "sdpa_d128_p1_bf16") return KernelId::SdpaD128P1BF16;
    if (name == "sdpa_d128_p1_f16") return KernelId::SdpaD128P1F16;
    if (name == "sdpa_d128_p1_gqa4_bf16") return KernelId::SdpaD128P1Gqa4BF16;
    if (name == "sdpa_d128_p1_gqa4_f16") return KernelId::SdpaD128P1Gqa4F16;
    if (name == "sdpa_d128_merge_f32") return KernelId::SdpaD128MergeF32;
    if (name == "sdpa_d128_merge_bf16") return KernelId::SdpaD128MergeBF16;
    if (name == "sdpa_d128_merge_f16") return KernelId::SdpaD128MergeF16;
    if (name == "sdpa_d256_bf16") return KernelId::SdpaD256BF16;
    if (name == "sdpa_d256_f16") return KernelId::SdpaD256F16;
    if (name == "sdpa_d256_p1_bf16") return KernelId::SdpaD256P1BF16;
    if (name == "sdpa_d256_p1_f16") return KernelId::SdpaD256P1F16;
    if (name == "sdpa_d256_merge_bf16") return KernelId::SdpaD256MergeBF16;
    if (name == "sdpa_d256_merge_f16") return KernelId::SdpaD256MergeF16;
    if (name == "kv_append_u16") return KernelId::KvAppendU16;
    if (name == "kv_append_u32") return KernelId::KvAppendU32;
    if (name == "affine8_qmv_f32") return KernelId::Affine8QmvF32;
    if (name == "affine8_qmv_bf16") return KernelId::Affine8QmvBF16;
    if (name == "affine8_qmv_f16") return KernelId::Affine8QmvF16;
    if (name == "copy_strided_u16") return KernelId::CopyStridedU16;
    if (name == "copy_strided_u32") return KernelId::CopyStridedU32;
    if (name == "cast_f32_bf16") return KernelId::CastF32BF16;
    if (name == "cast_bf16_f32") return KernelId::CastBF16F32;
    if (name == "cast_f32_f16") return KernelId::CastF32F16;
    if (name == "cast_f16_f32") return KernelId::CastF16F32;
    if (name == "cast_bf16_f16") return KernelId::CastBF16F16;
    if (name == "cast_f16_bf16") return KernelId::CastF16BF16;
    if (name == "reduce_sum_row_f32") return KernelId::ReduceSumRowF32;
    if (name == "reduce_sum_row_bf16") return KernelId::ReduceSumRowBF16;
    if (name == "reduce_sum_row_f16") return KernelId::ReduceSumRowF16;
    if (name == "reduce_sum_axis_f32") return KernelId::ReduceSumAxisF32;
    if (name == "reduce_sum_axis_bf16") return KernelId::ReduceSumAxisBF16;
    if (name == "reduce_sum_axis_f16") return KernelId::ReduceSumAxisF16;
    if (name == "softmax_f32") return KernelId::SoftmaxF32;
    if (name == "softmax_bf16") return KernelId::SoftmaxBF16;
    if (name == "softmax_f16") return KernelId::SoftmaxF16;
    if (name == "argpartition_f32") return KernelId::ArgPartitionF32;
    if (name == "argpartition_bf16") return KernelId::ArgPartitionBF16;
    if (name == "argpartition_f16") return KernelId::ArgPartitionF16;
    if (name == "gather_axis_f32") return KernelId::GatherAxisF32;
    if (name == "gather_axis_bf16") return KernelId::GatherAxisBF16;
    if (name == "gather_axis_f16") return KernelId::GatherAxisF16;
    if (name == "conv_dw1d_f32") return KernelId::ConvDw1dF32;
    if (name == "conv_dw1d_bf16") return KernelId::ConvDw1dBF16;
    if (name == "conv_dw1d_f16") return KernelId::ConvDw1dF16;
    if (name == "gdn_raw_gates_bf16") return KernelId::GdnRawGatesBF16;
    if (name == "gdn_raw_gates_f32") return KernelId::GdnRawGatesF32;
    if (name == "gdn_decode_d128_bf16") return KernelId::GdnDecodeD128BF16;
    if (name == "gdn_decode_d128_sbf16") return KernelId::GdnDecodeD128SBF16;
    return KernelId::Unknown;
}

inline float bf16_to_f32(uint16_t h)
{
    uint32_t bits = static_cast<uint32_t>(h) << 16;
    return std::bit_cast<float>(bits);
}

inline uint16_t f32_to_bf16_rne(float v)
{
    uint32_t bits = std::bit_cast<uint32_t>(v);
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    }
    uint32_t lsb = (bits >> 16) & 1u;
    return static_cast<uint16_t>((bits + (0x7fffu + lsb)) >> 16);
}

inline float f16_to_f32(uint16_t h)
{
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x3ffu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            float f = std::ldexp(static_cast<float>(mant), -24);
            return (sign != 0) ? -f : f;
        }
    } else if (exp == 31) {
        out = sign | 0x7f800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    return std::bit_cast<float>(out);
}

inline uint16_t f32_to_f16_rne(float v)
{
    const uint32_t bits = std::bit_cast<uint32_t>(v);
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t abs_bits = bits & 0x7fffffffu;
    if (abs_bits >= 0x7f800000u) {
        // Inf or NaN
        return static_cast<uint16_t>(sign | 0x7c00u | ((abs_bits > 0x7f800000u) ? 0x0200u : 0u));
    }
    if (abs_bits >= 0x47800000u) {
        return static_cast<uint16_t>(sign | 0x7c00u);
    }
    if (abs_bits < 0x38800000u) {
        // Subnormal or zero
        if (abs_bits < 0x33000000u) {
            return static_cast<uint16_t>(sign);
        }
        const uint32_t exp = (abs_bits >> 23) & 0xffu;
        const uint32_t mant = (abs_bits & 0x7fffffu) | 0x800000u;
        const uint32_t shift = 126u - exp;
        const uint32_t half_mant = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u);
        const uint32_t mid = 1u << (shift - 1u);
        uint32_t rounded = half_mant + ((rem > mid || (rem == mid && (half_mant & 1u))) ? 1u : 0u);
        return static_cast<uint16_t>(sign | rounded);
    }
    const uint32_t exp = ((abs_bits >> 23) - 112u);
    const uint32_t mant = abs_bits & 0x7fffffu;
    uint32_t half_mant = mant >> 13;
    const uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (half_mant & 1u))) {
        ++half_mant;
    }
    return static_cast<uint16_t>(sign | ((exp << 10) + half_mant));
}

struct Mapping {
    uint64_t va;
    size_t bytes;
    void *cpu;
    uint32_t handle;
};

struct Job {
    unsigned slot;
    std::vector<std::pair<size_t, size_t>> spans; // (offset, length)
};

struct ExternalMapping {
    uint64_t va;
    size_t bytes;
    void *cpu;
};

std::mutex g_ext_mu;
std::vector<ExternalMapping> g_ext_mappings;

struct MockDevice {
    struct agx base{};
    struct backend target{};

    uint8_t *program{nullptr};
    uint8_t *grid{nullptr};
    uint8_t *args{nullptr};
    uint8_t *stream{nullptr};

    mutable std::mutex map_mu;
    std::vector<Mapping> mappings;
    uint32_t next_handle{100};

    std::mutex reg_mu;
    std::unordered_map<uint32_t, std::pair<KernelId, uint32_t>> entry_to_kernel; // entry_addr -> (id, code_patch)
    mlx_agx::MockFaultConfig faults{};
    std::atomic<uint64_t> dispatches{0};
    uint32_t *pending_late_tx_word{nullptr};
    uint32_t pending_late_tx_val{0};

    std::mutex q_mu;
    std::condition_variable q_cv;
    std::condition_variable done_cv;
    std::deque<Job> jobs;
    bool slot_pending[AGX_FENCE_SLOTS]{};
    bool stopping{false};
    std::thread worker;

    void *va_to_cpu(uint64_t va, size_t need_bytes = 1) const
    {
        {
            std::lock_guard<std::mutex> lk(map_mu);
            for (const auto &m : mappings) {
                if (va >= m.va && (va - m.va) + need_bytes <= m.bytes) {
                    return static_cast<uint8_t *>(m.cpu) + (va - m.va);
                }
            }
        }
        {
            std::lock_guard<std::mutex> lk(g_ext_mu);
            for (const auto &m : g_ext_mappings) {
                if (va >= m.va && (va - m.va) + need_bytes <= m.bytes) {
                    return static_cast<uint8_t *>(m.cpu) + (va - m.va);
                }
            }
        }
        return nullptr;
    }

    void exec_affine4(KernelId id, const struct ba_args &a)
    {
        const bool is_gather =
            (id == KernelId::Affine4GatherQmvF32 ||
             id == KernelId::Affine4GatherQmvBF16 ||
             id == KernelId::Affine4GatherQmvF16);
        const bool is_f32 = (id == KernelId::Affine4QmvF32 || id == KernelId::Affine4GatherQmvF32);
        const bool is_bf16 = (id == KernelId::Affine4QmvBF16 || id == KernelId::Affine4GatherQmvBF16);
        const uint32_t k = a.push[0];
        const uint32_t n = a.push[1];
        const uint32_t m = a.push[2];
        const uint32_t flags = a.push[3];
        const uint32_t words = k >> 3;
        const uint32_t groups = k >> 6;
        const uint32_t batches = is_gather ? std::max(1u, a.groups[2]) : 1u;

        const auto *w = static_cast<const uint32_t *>(va_to_cpu(a.buffers[0], 4));
        const void *x_raw = va_to_cpu(a.buffers[1], 1);
        void *y_raw = va_to_cpu(a.buffers[2], 1);
        const void *s_raw = va_to_cpu(a.buffers[3], 1);
        const void *b_raw = va_to_cpu(a.buffers[4], 1);
        const uint32_t *lhs_idx = is_gather ? static_cast<const uint32_t *>(va_to_cpu(a.buffers[5], 4)) : nullptr;
        const uint32_t *rhs_idx = is_gather ? static_cast<const uint32_t *>(va_to_cpu(a.buffers[6], 4)) : nullptr;
        if (!w || !x_raw || !y_raw || !s_raw || !b_raw || (is_gather && (!lhs_idx || !rhs_idx))) {
            throw std::runtime_error("mock_agx: unmapped VA in affine4_qmv");
        }

        auto load_x = [&](uint32_t idx) -> float {
            if (is_f32) return static_cast<const float *>(x_raw)[idx];
            const uint16_t h = static_cast<const uint16_t *>(x_raw)[idx];
            return is_bf16 ? bf16_to_f32(h) : f16_to_f32(h);
        };
        auto load_param = [&](const void *p, uint32_t idx) -> float {
            if (is_f32) return static_cast<const float *>(p)[idx];
            const uint16_t h = static_cast<const uint16_t *>(p)[idx];
            return is_bf16 ? bf16_to_f32(h) : f16_to_f32(h);
        };
        auto store_y = [&](uint32_t idx, float val) {
            if (is_f32) {
                static_cast<float *>(y_raw)[idx] = val;
            } else if (is_bf16) {
                static_cast<uint16_t *>(y_raw)[idx] = f32_to_bf16_rne(val);
            } else {
                static_cast<uint16_t *>(y_raw)[idx] = f32_to_f16_rne(val);
            }
        };

        // Mirror exact shader lane mapping and balanced 32-lane subgroupAdd.
        for (uint32_t batch = 0; batch < batches; ++batch) {
            const uint32_t x_batch = is_gather ? ((flags & 1u) ? lhs_idx[0] : lhs_idx[batch]) : 0u;
            const uint32_t w_batch = is_gather ? rhs_idx[batch] : 0u;
            const uint32_t w_off = w_batch * n * words;
            const uint32_t sb_off = w_batch * n * groups;
            for (uint32_t row_m = 0; row_m < m; ++row_m) {
                const uint32_t x_row_g = x_batch * m + row_m;
                const uint32_t y_row_g = batch * m + row_m;
                for (uint32_t row = 0; row < n; ++row) {
                    float lane_acc[32]{};
                    for (uint32_t lane = 0; lane < 32u; ++lane) {
                        float acc = 0.0f;
                        for (uint32_t j = lane; j < words; j += 32u) {
                            const uint32_t g_idx = sb_off + row * groups + (j >> 3);
                            const float sc = load_param(s_raw, g_idx);
                            const float bi = load_param(b_raw, g_idx);
                            const uint32_t qword = w[w_off + row * words + j];
                            float dot8 = 0.0f;
                            float sx = 0.0f;
                            const uint32_t xb = x_row_g * k + j * 8u;
                            for (uint32_t t = 0; t < 8u; ++t) {
                                const float xv = load_x(xb + t);
                                const float qv = static_cast<float>((qword >> (4u * t)) & 0xfu);
                                dot8 = std::fma(xv, qv, dot8);
                                sx += xv;
                            }
                            acc = std::fma(sc, dot8, std::fma(bi, sx, acc));
                        }
                        lane_acc[lane] = acc;
                    }
                    // Balanced 32-lane tree reduction matching subgroupAdd.
                    for (uint32_t stride = 16u; stride > 0u; stride >>= 1) {
                        for (uint32_t i = 0; i < stride; ++i) {
                            lane_acc[i] += lane_acc[i + stride];
                        }
                    }
                    store_y(y_row_g * n + row, lane_acc[0]);
                }
            }
        }
    }

    void exec_comm(KernelId id, const struct ba_args &a)
    {
        mlx_agx::MockFaultConfig f{};
        {
            std::lock_guard<std::mutex> lk(reg_mu);
            f = faults;
        }
        const uint32_t count = a.push[0];
        const uint32_t flags = a.push[1];
        const uint32_t seq = a.push[2];
        const uint32_t keep = (flags & 1u) ? 0u : 0xffffffffu;

        if (id == KernelId::CommCopyWords) {
            const auto *src = static_cast<const uint32_t *>(va_to_cpu(a.buffers[0], 4));
            auto *tx = static_cast<uint32_t *>(va_to_cpu(a.buffers[1], 4));
            auto *ctrl = static_cast<uint32_t *>(va_to_cpu(a.buffers[2], 4));
            if ((__atomic_load_n(&ctrl[mlx_agx::kCtrlFail], __ATOMIC_ACQUIRE) |
                 __atomic_load_n(&ctrl[mlx_agx::kCtrlStaleFail], __ATOMIC_ACQUIRE)) != 0u) return;
            for (uint32_t i = 0; i < count; ++i) {
                const uint32_t v = src[i] & keep;
                const uint32_t wv = (v == mlx_agx::kCommEmptyWord) ? 0x7fc00000u : v;
                if (f.delay_copy_last_word_us > 0 && i + 1 == count) {
                    // Hold back the final word until after comm_mark publishes C_OUT_SEQ
                    // to simulate AGX out-of-order mark-before-data visibility.
                    pending_late_tx_word = &tx[i];
                    pending_late_tx_val = wv;
                    continue;
                }
                __atomic_store_n(&tx[i], wv, __ATOMIC_RELEASE);
            }
        } else if (id == KernelId::CommCopyTx) {
            const uint32_t half_count = count;
            const uint32_t word_count = (half_count + 1u) >> 1;
            const auto *src = static_cast<const uint16_t *>(va_to_cpu(a.buffers[0], half_count * 2u));
            auto *tx = static_cast<uint32_t *>(va_to_cpu(a.buffers[1], word_count * 4u));
            auto *ctrl = static_cast<uint32_t *>(va_to_cpu(a.buffers[2], 4));
            const uint32_t n_wgs = (word_count + 31u) / 32u;
            auto *esc = static_cast<uint32_t *>(va_to_cpu(a.buffers[3], std::max(1u, n_wgs) * 8u));
            if ((__atomic_load_n(&ctrl[mlx_agx::kCtrlFail], __ATOMIC_ACQUIRE) |
                 __atomic_load_n(&ctrl[mlx_agx::kCtrlStaleFail], __ATOMIC_ACQUIRE)) != 0u) return;
            for (uint32_t wg = 0; wg < n_wgs; ++wg) {
                uint32_t mask = 0u;
                for (uint32_t lane = 0; lane < 32u; ++lane) {
                    const uint32_t i = wg * 32u + lane;
                    if (i >= word_count) continue;
                    const uint32_t lo = static_cast<uint32_t>(src[2u * i]);
                    const uint32_t hi = (2u * i + 1u < half_count) ? static_cast<uint32_t>(src[2u * i + 1u]) : 0u;
                    const uint32_t v = (lo | (hi << 16)) & keep;
                    const bool is_empty = (v == mlx_agx::kCommEmptyWord);
                    if (is_empty) mask |= (1u << lane);
                    const uint32_t wv = is_empty ? 0x7fc00000u : v;
                    if (f.delay_copy_last_word_us > 0 && i + 1 == word_count) {
                        pending_late_tx_word = &tx[i];
                        pending_late_tx_val = wv;
                        continue;
                    }
                    __atomic_store_n(&tx[i], wv, __ATOMIC_RELEASE);
                }
                __atomic_store_n(&esc[wg * 2u], mask, __ATOMIC_RELEASE);
                __atomic_store_n(&esc[wg * 2u + 1u], seq, __ATOMIC_RELEASE);
            }
        } else if (id == KernelId::CommCopyRaw) {
            const uint32_t half_count = count;
            const auto *src = static_cast<const uint16_t *>(va_to_cpu(a.buffers[0], half_count * 2u));
            auto *dst = static_cast<uint16_t *>(va_to_cpu(a.buffers[1], half_count * 2u));
            auto *ctrl = static_cast<uint32_t *>(va_to_cpu(a.buffers[2], 4));
            if (__atomic_load_n(&ctrl[mlx_agx::kCtrlFail], __ATOMIC_ACQUIRE) != 0u) return;
            if ((flags & 2u) != 0u) {
                const auto *head = static_cast<const uint32_t *>(va_to_cpu(a.buffers[3], 16));
                if (head[1] != seq) {
                    __atomic_store_n(&ctrl[mlx_agx::kCtrlStaleSeq], seq, __ATOMIC_RELEASE);
                    __atomic_store_n(&ctrl[mlx_agx::kCtrlStaleFail], mlx_agx::kFailStale, __ATOMIC_RELEASE);
                    return;
                }
            }
            for (uint32_t i = 0; i < half_count; ++i) {
                dst[i] = src[i];
            }
        } else if (id == KernelId::CommMark) {
            auto *ctrl = static_cast<uint32_t *>(va_to_cpu(a.buffers[0], 4));
            __atomic_store_n(&ctrl[mlx_agx::kCtrlOutSeq], seq, __ATOMIC_RELEASE);
            if (pending_late_tx_word) {
                std::this_thread::sleep_for(std::chrono::microseconds(f.delay_copy_last_word_us));
                __atomic_store_n(pending_late_tx_word, pending_late_tx_val, __ATOMIC_RELEASE);
                pending_late_tx_word = nullptr;
            }
        } else if (id == KernelId::CommWait) {
            auto *ctrl = static_cast<uint32_t *>(va_to_cpu(a.buffers[0], 4));
            auto *bell = static_cast<uint32_t *>(va_to_cpu(a.buffers[1], mlx_agx::kCommBellSetBytes));
            if ((__atomic_load_n(&ctrl[mlx_agx::kCtrlFail], __ATOMIC_ACQUIRE) |
                 __atomic_load_n(&ctrl[mlx_agx::kCtrlStaleFail], __ATOMIC_ACQUIRE)) != 0u) return;

            const uint32_t lines = a.push[3];
            uint32_t n = a.push[4];
            const uint32_t shift = a.push[5];
            const uint32_t max_n = a.push[6];
            const uint32_t dead_limit = a.push[7];
            const uint32_t zero_off = __atomic_load_n(&ctrl[mlx_agx::kCtrlZero], __ATOMIC_ACQUIRE);

            // Optional G13S non-coherent line cache simulation: any cache line once read stays cached.
            std::unordered_map<uint32_t, std::pair<uint32_t, uint32_t>> line_cache;
            auto read_line = [&](uint32_t line_idx) -> std::pair<uint32_t, uint32_t> {
                if (f.simulate_cached_doorbell) {
                    auto it = line_cache.find(line_idx);
                    if (it != line_cache.end()) {
                        return it->second;
                    }
                }
                const uint32_t at = line_idx * 32u + zero_off;
                auto vals = std::make_pair(
                    __atomic_load_n(&bell[at], __ATOMIC_ACQUIRE),
                    __atomic_load_n(&bell[at + 1u], __ATOMIC_ACQUIRE));
                if (f.simulate_cached_doorbell) {
                    line_cache[line_idx] = vals;
                }
                return vals;
            };

            uint32_t k = 0, v = 0, beat = 0, still = 0;
            bool dead = false;
            for (; k < lines; ++k) {
                auto [lv, lh] = read_line(k);
                v = lv;
                if (v - seq < 0x40000000u) break;
                if (k == 0u || lh != beat) {
                    beat = lh;
                    still = 0u;
                } else if (dead_limit != 0u && still >= dead_limit) {
                    dead = true;
                    break;
                }
                // Bounded short sleep proportional to idle count so CPU isn't pegged in tests.
                const uint32_t us = std::clamp(n / 16u, 1u, 250u);
                std::this_thread::sleep_for(std::chrono::microseconds(us));
                still += n;
                n = std::min(n + (n >> shift), max_n);
            }
            __atomic_store_n(&ctrl[mlx_agx::kCtrlSpins], k, __ATOMIC_RELEASE);
            if (dead) {
                __atomic_store_n(&ctrl[mlx_agx::kCtrlFailSeq], seq, __ATOMIC_RELEASE);
                __atomic_store_n(&ctrl[mlx_agx::kCtrlFail], mlx_agx::kFailDead, __ATOMIC_RELEASE);
            } else if (k >= lines) {
                __atomic_store_n(&ctrl[mlx_agx::kCtrlFailSeq], seq, __ATOMIC_RELEASE);
                __atomic_store_n(&ctrl[mlx_agx::kCtrlFail], mlx_agx::kFailWait, __ATOMIC_RELEASE);
            } else if (v != seq) {
                __atomic_store_n(&ctrl[mlx_agx::kCtrlFailSeq], seq, __ATOMIC_RELEASE);
                __atomic_store_n(&ctrl[mlx_agx::kCtrlFail], mlx_agx::kFailAbort, __ATOMIC_RELEASE);
            }
        } else {
            // CommAddF32 / CommAddBF16 / CommAddF16
            const void *rx_raw = va_to_cpu(a.buffers[0], 2);
            const void *in_raw = va_to_cpu(a.buffers[1], 2);
            void *dst_raw = va_to_cpu(a.buffers[2], 2);
            auto *ctrl = static_cast<uint32_t *>(va_to_cpu(a.buffers[3], 4));
            auto *head = static_cast<uint32_t *>(va_to_cpu(a.buffers[4], 16));
            if (__atomic_load_n(&ctrl[mlx_agx::kCtrlFail], __ATOMIC_ACQUIRE) != 0u) return;

            if (f.corrupt_rx_header_once && (flags & 2u) != 0u) {
                {
                    std::lock_guard<std::mutex> lk(reg_mu);
                    faults.corrupt_rx_header_once = false;
                }
                head[1] ^= 1u;
            }
            if ((flags & 2u) != 0u && __atomic_load_n(&head[1], __ATOMIC_ACQUIRE) != seq) {
                __atomic_store_n(&ctrl[mlx_agx::kCtrlStaleSeq], seq, __ATOMIC_RELEASE);
                __atomic_store_n(&ctrl[mlx_agx::kCtrlStaleFail], mlx_agx::kFailStale, __ATOMIC_RELEASE);
                return;
            }

            if (id == KernelId::CommAddF32) {
                const auto *rx = static_cast<const float *>(rx_raw);
                const auto *in = static_cast<const uint32_t *>(in_raw);
                auto *dst = static_cast<uint32_t *>(dst_raw);
                for (uint32_t i = 0; i < count; ++i) {
                    const float lv = std::bit_cast<float>(in[i] & keep);
                    dst[i] = std::bit_cast<uint32_t>(lv + rx[i]);
                }
            } else if (id == KernelId::CommAddBF16) {
                const auto *rx = static_cast<const uint16_t *>(rx_raw);
                const auto *in = static_cast<const uint16_t *>(in_raw);
                auto *dst = static_cast<uint16_t *>(dst_raw);
                for (uint32_t i = 0; i < count; ++i) {
                    const float lv = (flags & 1u) ? 0.0f : bf16_to_f32(in[i]);
                    const float rv = bf16_to_f32(rx[i]);
                    dst[i] = f32_to_bf16_rne(lv + rv);
                }
            } else {
                const auto *rx = static_cast<const uint16_t *>(rx_raw);
                const auto *in = static_cast<const uint16_t *>(in_raw);
                auto *dst = static_cast<uint16_t *>(dst_raw);
                for (uint32_t i = 0; i < count; ++i) {
                    const float lv = (flags & 1u) ? 0.0f : f16_to_f32(in[i]);
                    const float rv = f16_to_f32(rx[i]);
                    dst[i] = f32_to_f16_rne(lv + rv);
                }
            }
        }
    }

    void execute_span(size_t offset, size_t length)
    {
        const size_t stream_base = static_cast<size_t>(BA_STREAM_VA - BA_TEXT_VA);
        if (offset < stream_base || length < BA_END_WORDS * 4u) {
            throw std::runtime_error("mock_agx: invalid CDM stream span");
        }
        const uint32_t *p = reinterpret_cast<const uint32_t *>(stream + (offset - stream_base));
        const size_t total_words = length / 4u;
        size_t pos = 0;
        // Parse real G13S CDM launch records until the 2-word termination record.
        while (pos + BA_END_WORDS < total_words) {
            if (p[pos] == 0x20000000u && p[pos + 1] == 0u) {
                break;
            }
            if (pos + 8u > total_words) {
                throw std::runtime_error("mock_agx: truncated G13S CDM launch record");
            }
            const uint32_t usc_rel = p[pos + 1];
            const uint32_t grid_rel = static_cast<uint32_t>(BA_GRID_VA - USC_BASE);
            if (usc_rel < grid_rel || ((usc_rel - grid_rel) % BA_USC_BYTES) != 0u) {
                throw std::runtime_error("mock_agx: invalid USC offset in CDM stream");
            }
            const uint32_t slot = (usc_rel - grid_rel) / BA_USC_BYTES;
            pos += 8u;
            // Optional trailing CDM barrier word (0x600fffff or narrowed 0x60000174).
            if (pos < total_words && (p[pos] & 0xf0000000u) == 0x60000000u) {
                ++pos;
            }

            // Look up which kernel occupies this USC slot by matching its entry address.
            const uint8_t *usc_slot = grid + static_cast<size_t>(slot) * BA_USC_BYTES;
            KernelId kid = KernelId::Unknown;
            {
                std::lock_guard<std::mutex> lk(reg_mu);
                for (const auto &[entry_addr, info] : entry_to_kernel) {
                    uint32_t stored = 0;
                    std::memcpy(&stored, usc_slot + info.second, sizeof(uint32_t));
                    if (stored == entry_addr) {
                        kid = info.first;
                        break;
                    }
                }
            }
            if (kid == KernelId::Unknown) {
                throw std::runtime_error("mock_agx: unregistered kernel in CDM stream");
            }

            struct ba_args a{};
            std::memcpy(&a, args + static_cast<size_t>(slot) * 256u, sizeof(a));
            // Reject any dispatch referencing an unmapped/freed VA (simulates an
            // Asahi GPU VM fault instead of silently dereferencing stale memory).
            for (unsigned bi = 0; bi < BA_MAX_BINDINGS; ++bi) {
                if (a.buffers[bi] != 0 && va_to_cpu(a.buffers[bi], 1) == nullptr) {
                    std::fprintf(
                        stderr,
                        "mock_agx: VM fault on unmapped VA 0x%llx (binding %u, slot %u)\n",
                        static_cast<unsigned long long>(a.buffers[bi]),
                        bi,
                        slot);
                    base.vm_error = -EFAULT;
                    return;
                }
            }
            dispatches.fetch_add(1, std::memory_order_relaxed);
            switch (kid) {
            case KernelId::Affine4QmvF32:
            case KernelId::Affine4QmvBF16:
            case KernelId::Affine4QmvF16:
            case KernelId::Affine4GatherQmvF32:
            case KernelId::Affine4GatherQmvBF16:
            case KernelId::Affine4GatherQmvF16:
                exec_affine4(kid, a);
                break;
            case KernelId::CommCopyWords:
            case KernelId::CommCopyTx:
            case KernelId::CommCopyRaw:
            case KernelId::CommMark:
            case KernelId::CommWait:
            case KernelId::CommAddF32:
            case KernelId::CommAddBF16:
            case KernelId::CommAddF16:
                exec_comm(kid, a);
                break;
            case KernelId::RmsNormF32:
            case KernelId::RmsNormBF16:
            case KernelId::RmsNormF16:
                exec_rmsnorm(kid, a);
                break;
            case KernelId::ElemwiseF32:
            case KernelId::ElemwiseBF16:
            case KernelId::ElemwiseF16:
                exec_elemwise(kid, a);
                break;
            case KernelId::RopeF32:
            case KernelId::RopeBF16:
            case KernelId::RopeF16:
                exec_rope(kid, a);
                break;
            case KernelId::SdpaD128F32:
            case KernelId::SdpaD128BF16:
            case KernelId::SdpaD128F16:
            case KernelId::SdpaD128P1F32:
            case KernelId::SdpaD128P1BF16:
            case KernelId::SdpaD128P1F16:
            case KernelId::SdpaD128P1Gqa4BF16:
            case KernelId::SdpaD128P1Gqa4F16:
            case KernelId::SdpaD128MergeF32:
            case KernelId::SdpaD128MergeBF16:
            case KernelId::SdpaD128MergeF16:
            case KernelId::SdpaD256BF16:
            case KernelId::SdpaD256F16:
            case KernelId::SdpaD256P1BF16:
            case KernelId::SdpaD256P1F16:
            case KernelId::SdpaD256MergeBF16:
            case KernelId::SdpaD256MergeF16:
                exec_sdpa(kid, a);
                break;
            case KernelId::KvAppendU16:
            case KernelId::KvAppendU32:
                exec_kv_append(kid, a);
                break;
            case KernelId::Affine8QmvF32:
            case KernelId::Affine8QmvBF16:
            case KernelId::Affine8QmvF16:
                exec_affine8(kid, a);
                break;
            case KernelId::CopyStridedU16:
            case KernelId::CopyStridedU32:
                exec_copy_strided(kid, a);
                break;
            case KernelId::CastF32BF16:
            case KernelId::CastBF16F32:
            case KernelId::CastF32F16:
            case KernelId::CastF16F32:
            case KernelId::CastBF16F16:
            case KernelId::CastF16BF16:
                exec_cast(kid, a);
                break;
            case KernelId::ReduceSumRowF32:
            case KernelId::ReduceSumRowBF16:
            case KernelId::ReduceSumRowF16:
            case KernelId::ReduceSumAxisF32:
            case KernelId::ReduceSumAxisBF16:
            case KernelId::ReduceSumAxisF16:
                exec_reduce_sum(kid, a);
                break;
            case KernelId::SoftmaxF32:
            case KernelId::SoftmaxBF16:
            case KernelId::SoftmaxF16:
                exec_softmax(kid, a);
                break;
            case KernelId::ArgPartitionF32:
            case KernelId::ArgPartitionBF16:
            case KernelId::ArgPartitionF16:
                exec_argpartition(kid, a);
                break;
            case KernelId::GatherAxisF32:
            case KernelId::GatherAxisBF16:
            case KernelId::GatherAxisF16:
                exec_gather_axis(kid, a);
                break;
            case KernelId::ConvDw1dF32:
            case KernelId::ConvDw1dBF16:
            case KernelId::ConvDw1dF16:
                exec_conv_dw1d(kid, a);
                break;
            case KernelId::GdnRawGatesBF16:
            case KernelId::GdnRawGatesF32:
                exec_gdn_raw_gates(kid, a);
                break;
            case KernelId::GdnDecodeD128BF16:
            case KernelId::GdnDecodeD128SBF16:
                exec_gdn_decode(kid, a);
                break;
            default:
                throw std::runtime_error("mock_agx: unknown kernel id");
            }
        }
    }

    void exec_rmsnorm(KernelId kid, const struct ba_args &a)
    {
        const uint32_t rows = a.push[0], dim = a.push[1], has_w = a.push[3];
        const uint32_t x_stride = (a.push[4] != 0u) ? a.push[4] : dim;
        float eps = 0.0f;
        std::memcpy(&eps, &a.push[2], 4);
        const int dt = (kid == KernelId::RmsNormF32) ? 0 : (kid == KernelId::RmsNormBF16 ? 1 : 2);
        const uint8_t *xp = static_cast<const uint8_t *>(va_to_cpu(a.buffers[0]));
        const uint8_t *wp = has_w ? static_cast<const uint8_t *>(va_to_cpu(a.buffers[1])) : nullptr;
        uint8_t *yp = static_cast<uint8_t *>(va_to_cpu(a.buffers[2]));
        auto rd = [&](const uint8_t *p, size_t i) -> float {
            if (dt == 0) { float v; std::memcpy(&v, p + i * 4, 4); return v; }
            uint16_t h; std::memcpy(&h, p + i * 2, 2);
            return (dt == 1) ? bf16_to_f32(h) : f16_to_f32(h);
        };
        auto wr = [&](uint8_t *p, size_t i, float v) {
            if (dt == 0) { std::memcpy(p + i * 4, &v, 4); return; }
            uint16_t h = (dt == 1) ? f32_to_bf16_rne(v) : f32_to_f16_rne(v);
            std::memcpy(p + i * 2, &h, 2);
        };
        for (uint32_t r = 0; r < rows; ++r) {
            double ss = 0.0;
            for (uint32_t i = 0; i < dim; ++i) {
                double v = rd(xp, static_cast<size_t>(r) * x_stride + i);
                ss += v * v;
            }
            const float inv = static_cast<float>(1.0 / std::sqrt(ss / dim + eps));
            for (uint32_t i = 0; i < dim; ++i) {
                float v = rd(xp, static_cast<size_t>(r) * x_stride + i) * inv;
                if (has_w == 1u) v *= rd(wp, i);
                else if (has_w == 2u) v *= rd(wp, 0);
                wr(yp, static_cast<size_t>(r) * dim + i, v);
            }
        }
    }

    void exec_elemwise(KernelId kid, const struct ba_args &a)
    {
        const uint32_t count = a.push[0], op = a.push[1];
        const uint32_t a_mode = a.push[2], b_mode = a.push[3], inner_dim = a.push[4];
        const bool has_b = (op < 3u || op == 5u);
        const int dt = (kid == KernelId::ElemwiseF32) ? 0 : (kid == KernelId::ElemwiseBF16 ? 1 : 2);
        const uint8_t *ap = static_cast<const uint8_t *>(va_to_cpu(a.buffers[0]));
        const uint8_t *bp = has_b ? static_cast<const uint8_t *>(va_to_cpu(a.buffers[1])) : nullptr;
        uint8_t *yp = static_cast<uint8_t *>(va_to_cpu(a.buffers[2]));
        auto rd = [&](const uint8_t *p, size_t i) -> float {
            if (dt == 0) { float v; std::memcpy(&v, p + i * 4, 4); return v; }
            uint16_t h; std::memcpy(&h, p + i * 2, 2);
            return (dt == 1) ? bf16_to_f32(h) : f16_to_f32(h);
        };
        auto wr = [&](uint8_t *p, size_t i, float v) {
            if (dt == 0) { std::memcpy(p + i * 4, &v, 4); return; }
            uint16_t h = (dt == 1) ? f32_to_bf16_rne(v) : f32_to_f16_rne(v);
            std::memcpy(p + i * 2, &h, 2);
        };
        auto map_idx = [&](uint32_t idx, uint32_t mode) -> uint32_t {
            if (mode == 1u) return 0u;
            if (mode == 2u) return idx / inner_dim;
            if (mode == 3u) return idx % inner_dim;
            return idx;
        };
        auto round_mid = [&](float v) -> float {
            if (dt == 1) return bf16_to_f32(f32_to_bf16_rne(v));
            if (dt == 2) return f16_to_f32(f32_to_f16_rne(v));
            return v;
        };
        for (uint32_t i = 0; i < count; ++i) {
            float va = rd(ap, map_idx(i, a_mode));
            float vb = has_b ? rd(bp, map_idx(i, b_mode)) : 0.0f;
            float out = 0.0f;
            if (op == 0u) out = va + vb;
            else if (op == 1u) out = va * vb;
            else if (op == 2u) {
                float sig = round_mid(1.0f / (1.0f + std::exp(-va)));
                out = round_mid(va * sig) * vb;
            } else if (op == 3u) {
                float sig = round_mid(1.0f / (1.0f + std::exp(-va)));
                out = va * sig;
            } else if (op == 4u) out = 1.0f / (1.0f + std::exp(-va));
            else out = va / vb;
            wr(yp, i, out);
        }
    }

    void exec_rope(KernelId kid, const struct ba_args &a)
    {
        const uint32_t bh = a.push[0], seq = a.push[1], hd = a.push[2], rd_n = a.push[3];
        const uint32_t off = a.push[4], trad = a.push[5];
        float inv_log2_base = 0.0f, scale = 1.0f;
        std::memcpy(&inv_log2_base, &a.push[6], 4);
        std::memcpy(&scale, &a.push[7], 4);
        const int dt = (kid == KernelId::RopeF32) ? 0 : (kid == KernelId::RopeBF16 ? 1 : 2);
        const uint8_t *xp = static_cast<const uint8_t *>(va_to_cpu(a.buffers[0]));
        uint8_t *yp = static_cast<uint8_t *>(va_to_cpu(a.buffers[1]));
        auto rd = [&](const uint8_t *p, size_t i) -> float {
            if (dt == 0) { float v; std::memcpy(&v, p + i * 4, 4); return v; }
            uint16_t h; std::memcpy(&h, p + i * 2, 2);
            return (dt == 1) ? bf16_to_f32(h) : f16_to_f32(h);
        };
        auto wr = [&](uint8_t *p, size_t i, float v) {
            if (dt == 0) { std::memcpy(p + i * 4, &v, 4); return; }
            uint16_t h = (dt == 1) ? f32_to_bf16_rne(v) : f32_to_f16_rne(v);
            std::memcpy(p + i * 2, &h, 2);
        };
        for (uint32_t h = 0; h < bh; ++h) {
            for (uint32_t s = 0; s < seq; ++s) {
                const size_t base = (static_cast<size_t>(h) * seq + s) * hd;
                for (uint32_t i = 0; i < rd_n / 2u; ++i) {
                    const uint32_t i0 = trad ? (2u * i) : i;
                    const uint32_t i1 = trad ? (2u * i + 1u) : (i + rd_n / 2u);
                    const float theta = static_cast<float>(off + s) * scale * std::exp2(static_cast<float>(i) * inv_log2_base);
                    const float c = std::cos(theta), sn = std::sin(theta);
                    const float x0 = rd(xp, base + i0), x1 = rd(xp, base + i1);
                    wr(yp, base + i0, x0 * c - x1 * sn);
                    wr(yp, base + i1, x0 * sn + x1 * c);
                }
                for (uint32_t i = rd_n; i < hd; ++i) {
                    wr(yp, base + i, rd(xp, base + i));
                }
            }
        }
    }

    void exec_sdpa(KernelId kid, const struct ba_args &a)
    {
        const bool is_d256 = (kid == KernelId::SdpaD256BF16 || kid == KernelId::SdpaD256F16 ||
                              kid == KernelId::SdpaD256P1BF16 || kid == KernelId::SdpaD256P1F16 ||
                              kid == KernelId::SdpaD256MergeBF16 || kid == KernelId::SdpaD256MergeF16);
        const uint32_t hd = is_d256 ? 256u : 128u;
        const bool is_merge = (kid == KernelId::SdpaD128MergeF32 || kid == KernelId::SdpaD128MergeBF16 ||
                               kid == KernelId::SdpaD128MergeF16 || kid == KernelId::SdpaD256MergeBF16 ||
                               kid == KernelId::SdpaD256MergeF16);
        const bool is_gqa4 = (kid == KernelId::SdpaD128P1Gqa4BF16 || kid == KernelId::SdpaD128P1Gqa4F16);
        const bool is_p1 = is_gqa4 || (kid == KernelId::SdpaD128P1F32 || kid == KernelId::SdpaD128P1BF16 ||
                                       kid == KernelId::SdpaD128P1F16 || kid == KernelId::SdpaD256P1BF16 ||
                                       kid == KernelId::SdpaD256P1F16);
        const int dt = (kid == KernelId::SdpaD128F32 || kid == KernelId::SdpaD128P1F32 || kid == KernelId::SdpaD128MergeF32) ? 0
                     : (kid == KernelId::SdpaD128BF16 || kid == KernelId::SdpaD128P1BF16 || kid == KernelId::SdpaD128P1Gqa4BF16 ||
                        kid == KernelId::SdpaD128MergeBF16 || kid == KernelId::SdpaD256BF16 || kid == KernelId::SdpaD256P1BF16 ||
                        kid == KernelId::SdpaD256MergeBF16) ? 1 : 2;
        auto rd = [&](const uint8_t *p, size_t i) -> float {
            if (dt == 0) { float v; std::memcpy(&v, p + i * 4, 4); return v; }
            uint16_t h; std::memcpy(&h, p + i * 2, 2);
            return (dt == 1) ? bf16_to_f32(h) : f16_to_f32(h);
        };
        auto wr = [&](uint8_t *p, size_t i, float v) {
            if (dt == 0) { std::memcpy(p + i * 4, &v, 4); return; }
            uint16_t h = (dt == 1) ? f32_to_bf16_rne(v) : f32_to_f16_rne(v);
            std::memcpy(p + i * 2, &h, 2);
        };

        if (is_merge) {
            const uint32_t total_q = a.push[0], n_splits = a.push[1];
            const float *po = static_cast<const float *>(va_to_cpu(a.buffers[0]));
            const float *pml = static_cast<const float *>(va_to_cpu(a.buffers[1]));
            uint8_t *op = static_cast<uint8_t *>(va_to_cpu(a.buffers[2]));
            for (uint32_t bh = 0; bh < total_q; ++bh) {
                float mmax = -3.402823466e38f;
                for (uint32_t s = 0; s < n_splits; ++s) {
                    if (pml[(bh * n_splits + s) * 2 + 1] > 0.0f) {
                        mmax = std::max(mmax, pml[(bh * n_splits + s) * 2]);
                    }
                }
                float lsum = 0.0f;
                std::vector<float> acc(hd, 0.0f);
                for (uint32_t s = 0; s < n_splits; ++s) {
                    float m = pml[(bh * n_splits + s) * 2];
                    float l = pml[(bh * n_splits + s) * 2 + 1];
                    if (l > 0.0f) {
                        float w = std::exp(m - mmax);
                        lsum += l * w;
                        for (uint32_t d = 0; d < hd; ++d) {
                            acc[d] += po[(bh * n_splits + s) * hd + d] * w;
                        }
                    }
                }
                float inv_l = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
                for (uint32_t d = 0; d < hd; ++d) wr(op, bh * hd + d, acc[d] * inv_l);
            }
            return;
        }

        const uint32_t batch = a.push[0], n_q = a.push[1], n_kv = a.push[2];
        const uint32_t kv_len = a.push[3], kv_stride = a.push[4], n_splits = a.push[6];
        if (is_gqa4 && (((n_q / n_kv) % 4u) != 0u || a.groups[0] * 4u != batch * n_q)) {
            throw std::runtime_error("mock_agx: invalid GQA-4 SDPA launch geometry");
        }
        float scale = 1.0f;
        std::memcpy(&scale, &a.push[5], 4);
        const uint8_t *qp = static_cast<const uint8_t *>(va_to_cpu(a.buffers[0]));
        const uint8_t *kp = static_cast<const uint8_t *>(va_to_cpu(a.buffers[1]));
        const uint8_t *vp = static_cast<const uint8_t *>(va_to_cpu(a.buffers[2]));
        const uint32_t chunk = (kv_len + n_splits - 1u) / n_splits;

        for (uint32_t b = 0; b < batch; ++b) {
            for (uint32_t hq = 0; hq < n_q; ++hq) {
                const uint32_t bh = b * n_q + hq;
                const uint32_t hkv = hq / (n_q / n_kv);
                for (uint32_t sp = 0; sp < n_splits; ++sp) {
                    const uint32_t ts = sp * chunk, te = std::min(ts + chunk, kv_len);
                    float mi = -3.402823466e38f, li = 0.0f;
                    std::vector<float> acc(hd, 0.0f);
                    for (uint32_t t = ts; t < te; ++t) {
                        const size_t kbase = (static_cast<size_t>(b * n_kv + hkv) * kv_stride + t) * hd;
                        float dot = 0.0f;
                        for (uint32_t d = 0; d < hd; ++d) dot += rd(qp, bh * hd + d) * rd(kp, kbase + d);
                        float sc = dot * scale;
                        float mn = std::max(mi, sc);
                        float alpha = (li > 0.0f) ? std::exp(mi - mn) : 0.0f;
                        float pr = std::exp(sc - mn);
                        li = li * alpha + pr;
                        mi = mn;
                        for (uint32_t d = 0; d < hd; ++d) acc[d] = acc[d] * alpha + pr * rd(vp, kbase + d);
                    }
                    if (is_p1) {
                        float *po = static_cast<float *>(va_to_cpu(a.buffers[3]));
                        float *pml = static_cast<float *>(va_to_cpu(a.buffers[4]));
                        const size_t slot = static_cast<size_t>(bh) * n_splits + sp;
                        for (uint32_t d = 0; d < hd; ++d) po[slot * hd + d] = acc[d];
                        pml[slot * 2] = mi;
                        pml[slot * 2 + 1] = li;
                    } else {
                        uint8_t *op = static_cast<uint8_t *>(va_to_cpu(a.buffers[3]));
                        float inv_l = (li > 0.0f) ? (1.0f / li) : 0.0f;
                        for (uint32_t d = 0; d < hd; ++d) wr(op, bh * hd + d, acc[d] * inv_l);
                    }
                }
            }
        }
    }

    void exec_kv_append(KernelId kid, const struct ba_args &a)
    {
        const uint32_t bh_n = a.push[0], t_upd = a.push[1], hd = a.push[2];
        const uint32_t dst_head_stride = a.push[3], dst_pos_offset = a.push[4];
        const size_t eb = (kid == KernelId::KvAppendU16) ? 2u : 4u;
        const auto *sp = static_cast<const uint8_t *>(va_to_cpu(a.buffers[0]));
        auto *dp = static_cast<uint8_t *>(va_to_cpu(a.buffers[1]));
        const size_t row_bytes = static_cast<size_t>(t_upd) * hd * eb;
        for (uint32_t bh = 0; bh < bh_n; ++bh) {
            const size_t dst_off =
                (static_cast<size_t>(bh) * dst_head_stride + dst_pos_offset) * eb;
            std::memcpy(dp + dst_off, sp + bh * row_bytes, row_bytes);
        }
    }

    static float rd_dt(int dt, const uint8_t *p, size_t i)
    {
        if (dt == 0) { float v; std::memcpy(&v, p + i * 4, 4); return v; }
        uint16_t h; std::memcpy(&h, p + i * 2, 2);
        return (dt == 1) ? bf16_to_f32(h) : f16_to_f32(h);
    }

    static void wr_dt(int dt, uint8_t *p, size_t i, float v)
    {
        if (dt == 0) { std::memcpy(p + i * 4, &v, 4); return; }
        uint16_t h = (dt == 1) ? f32_to_bf16_rne(v) : f32_to_f16_rne(v);
        std::memcpy(p + i * 2, &h, 2);
    }

    void exec_affine8(KernelId kid, const struct ba_args &a)
    {
        const uint32_t k = a.push[0], n = a.push[1], m = a.push[2];
        const uint32_t words_per_row = k / 4u, groups = k / 64u;
        const int dt = (kid == KernelId::Affine8QmvF32) ? 0 : (kid == KernelId::Affine8QmvBF16 ? 1 : 2);
        const auto *w = static_cast<const uint32_t *>(va_to_cpu(a.buffers[0]));
        const auto *xp = static_cast<const uint8_t *>(va_to_cpu(a.buffers[1]));
        auto *yp = static_cast<uint8_t *>(va_to_cpu(a.buffers[2]));
        const auto *sp = static_cast<const uint8_t *>(va_to_cpu(a.buffers[3]));
        const auto *bp = static_cast<const uint8_t *>(va_to_cpu(a.buffers[4]));
        for (uint32_t rm = 0; rm < m; ++rm) {
            for (uint32_t rn = 0; rn < n; ++rn) {
                float acc = 0.0f;
                for (uint32_t g = 0; g < groups; ++g) {
                    const float sc = rd_dt(dt, sp, static_cast<size_t>(rn) * groups + g);
                    const float bi = rd_dt(dt, bp, static_cast<size_t>(rn) * groups + g);
                    for (uint32_t j = 0; j < 16u; ++j) {
                        const uint32_t word = w[static_cast<size_t>(rn) * words_per_row + g * 16u + j];
                        for (uint32_t b = 0; b < 4u; ++b) {
                            const float q = static_cast<float>((word >> (b * 8u)) & 0xffu);
                            const float xv = rd_dt(dt, xp, static_cast<size_t>(rm) * k + g * 64u + j * 4u + b);
                            acc += (q * sc + bi) * xv;
                        }
                    }
                }
                wr_dt(dt, yp, static_cast<size_t>(rm) * n + rn, acc);
            }
        }
    }

    void exec_copy_strided(KernelId kid, const struct ba_args &a)
    {
        const uint32_t rows = a.push[0], cols = a.push[1];
        const uint32_t src_s = a.push[2], dst_s = a.push[3];
        const size_t eb = (kid == KernelId::CopyStridedU16) ? 2u : 4u;
        const auto *sp = static_cast<const uint8_t *>(va_to_cpu(a.buffers[0]));
        auto *dp = static_cast<uint8_t *>(va_to_cpu(a.buffers[1]));
        for (uint32_t r = 0; r < rows; ++r) {
            std::memcpy(dp + static_cast<size_t>(r) * dst_s * eb,
                        sp + static_cast<size_t>(r) * src_s * eb,
                        static_cast<size_t>(cols) * eb);
        }
    }

    void exec_cast(KernelId kid, const struct ba_args &a)
    {
        const uint32_t count = a.push[0];
        int src_dt = 0, dst_dt = 0;
        switch (kid) {
        case KernelId::CastF32BF16: src_dt = 0; dst_dt = 1; break;
        case KernelId::CastBF16F32: src_dt = 1; dst_dt = 0; break;
        case KernelId::CastF32F16:  src_dt = 0; dst_dt = 2; break;
        case KernelId::CastF16F32:  src_dt = 2; dst_dt = 0; break;
        case KernelId::CastBF16F16: src_dt = 1; dst_dt = 2; break;
        default:                    src_dt = 2; dst_dt = 1; break;
        }
        const auto *sp = static_cast<const uint8_t *>(va_to_cpu(a.buffers[0]));
        auto *dp = static_cast<uint8_t *>(va_to_cpu(a.buffers[1]));
        for (uint32_t i = 0; i < count; ++i) {
            wr_dt(dst_dt, dp, i, rd_dt(src_dt, sp, i));
        }
    }

    void exec_reduce_sum(KernelId kid, const struct ba_args &a)
    {
        const uint32_t outer = a.push[0], rlen = a.push[1], inner = a.push[2];
        const bool is_row = (kid == KernelId::ReduceSumRowF32 ||
                             kid == KernelId::ReduceSumRowBF16 ||
                             kid == KernelId::ReduceSumRowF16);
        const int dt = (kid == KernelId::ReduceSumRowF32 || kid == KernelId::ReduceSumAxisF32) ? 0
                     : (kid == KernelId::ReduceSumRowBF16 || kid == KernelId::ReduceSumAxisBF16) ? 1 : 2;
        const auto *xp = static_cast<const uint8_t *>(va_to_cpu(a.buffers[0]));
        auto *yp = static_cast<uint8_t *>(va_to_cpu(a.buffers[1]));
        if (is_row) {
            for (uint32_t o = 0; o < outer; ++o) {
                float acc = 0.0f;
                for (uint32_t r = 0; r < rlen; ++r) acc += rd_dt(dt, xp, static_cast<size_t>(o) * rlen + r);
                wr_dt(dt, yp, o, acc);
            }
        } else {
            for (uint32_t o = 0; o < outer; ++o) {
                for (uint32_t c = 0; c < inner; ++c) {
                    float acc = 0.0f;
                    for (uint32_t r = 0; r < rlen; ++r) {
                        acc += rd_dt(dt, xp, (static_cast<size_t>(o) * rlen + r) * inner + c);
                    }
                    wr_dt(dt, yp, static_cast<size_t>(o) * inner + c, acc);
                }
            }
        }
    }

    void exec_softmax(KernelId kid, const struct ba_args &a)
    {
        const uint32_t outer = a.push[0], dim = a.push[1];
        const int dt = (kid == KernelId::SoftmaxF32) ? 0 : (kid == KernelId::SoftmaxBF16 ? 1 : 2);
        const auto *xp = static_cast<const uint8_t *>(va_to_cpu(a.buffers[0]));
        auto *yp = static_cast<uint8_t *>(va_to_cpu(a.buffers[1]));
        for (uint32_t o = 0; o < outer; ++o) {
            const size_t base = static_cast<size_t>(o) * dim;
            float mx = -3.402823466e+38f;
            for (uint32_t i = 0; i < dim; ++i) mx = std::max(mx, rd_dt(dt, xp, base + i));
            float sm = 0.0f;
            for (uint32_t i = 0; i < dim; ++i) sm += std::exp(rd_dt(dt, xp, base + i) - mx);
            for (uint32_t i = 0; i < dim; ++i) {
                wr_dt(dt, yp, base + i, std::exp(rd_dt(dt, xp, base + i) - mx) / sm);
            }
        }
    }

    void exec_argpartition(KernelId kid, const struct ba_args &a)
    {
        const uint32_t outer = a.push[0], dim = a.push[1];
        const int dt = (kid == KernelId::ArgPartitionF32) ? 0 : (kid == KernelId::ArgPartitionBF16 ? 1 : 2);
        const auto *xp = static_cast<const uint8_t *>(va_to_cpu(a.buffers[0]));
        auto *op = static_cast<uint32_t *>(va_to_cpu(a.buffers[1]));
        std::vector<std::pair<float, uint32_t>> items(dim);
        for (uint32_t o = 0; o < outer; ++o) {
            const size_t base = static_cast<size_t>(o) * dim;
            for (uint32_t i = 0; i < dim; ++i) {
                float v = rd_dt(dt, xp, base + i);
                if (std::isnan(v)) v = INFINITY;
                items[i] = {v, i};
            }
            std::sort(items.begin(), items.end());
            for (uint32_t i = 0; i < dim; ++i) op[base + i] = items[i].second;
        }
    }

    void exec_gather_axis(KernelId kid, const struct ba_args &a)
    {
        const uint32_t outer = a.push[0], in_c = a.push[1], out_c = a.push[2], is_signed = a.push[3];
        const int dt = (kid == KernelId::GatherAxisF32) ? 0 : (kid == KernelId::GatherAxisBF16 ? 1 : 2);
        const auto *xp = static_cast<const uint8_t *>(va_to_cpu(a.buffers[0]));
        const auto *ip = static_cast<const uint32_t *>(va_to_cpu(a.buffers[1]));
        auto *yp = static_cast<uint8_t *>(va_to_cpu(a.buffers[2]));
        for (uint32_t o = 0; o < outer; ++o) {
            for (uint32_t j = 0; j < out_c; ++j) {
                const uint32_t raw = ip[static_cast<size_t>(o) * out_c + j];
                uint32_t col = raw;
                if (is_signed) {
                    int32_t s = static_cast<int32_t>(raw);
                    if (s < 0) s += static_cast<int32_t>(in_c);
                    col = static_cast<uint32_t>(s);
                }
                col = std::min(col, in_c - 1u);
                wr_dt(dt, yp, static_cast<size_t>(o) * out_c + j,
                      rd_dt(dt, xp, static_cast<size_t>(o) * in_c + col));
            }
        }
    }

    void exec_conv_dw1d(KernelId kid, const struct ba_args &a)
    {
        const uint32_t ch = a.push[0], ks = a.push[1], tout = a.push[2];
        const int dt = (kid == KernelId::ConvDw1dF32) ? 0 : (kid == KernelId::ConvDw1dBF16 ? 1 : 2);
        const auto *xp = static_cast<const uint8_t *>(va_to_cpu(a.buffers[0]));
        const auto *wp = static_cast<const uint8_t *>(va_to_cpu(a.buffers[1]));
        auto *yp = static_cast<uint8_t *>(va_to_cpu(a.buffers[2]));
        for (uint32_t t = 0; t < tout; ++t) {
            for (uint32_t c = 0; c < ch; ++c) {
                float acc = 0.0f;
                for (uint32_t k = 0; k < ks; ++k) {
                    acc = std::fma(rd_dt(dt, xp, static_cast<size_t>(t + k) * ch + c),
                                   rd_dt(dt, wp, static_cast<size_t>(c) * ks + k),
                                   acc);
                }
                wr_dt(dt, yp, static_cast<size_t>(t) * ch + c, acc);
            }
        }
    }

    void exec_gdn_raw_gates(KernelId kid, const struct ba_args &a)
    {
        const uint32_t total_heads = a.push[0], hv = a.push[1], raw_mode = a.push[2];
        const auto *ain = static_cast<const uint16_t *>(va_to_cpu(a.buffers[0]));
        const auto *bin = static_cast<const uint16_t *>(va_to_cpu(a.buffers[1]));
        const auto *alog_raw = static_cast<const uint8_t *>(va_to_cpu(a.buffers[2]));
        const auto *dt_bias = static_cast<const uint16_t *>(va_to_cpu(a.buffers[3]));
        auto *gb = static_cast<float *>(va_to_cpu(a.buffers[4]));
        for (uint32_t h = 0; h < total_heads; ++h) {
            if (!raw_mode) {
                gb[h] = bf16_to_f32(ain[h]);
                gb[total_heads + h] = bf16_to_f32(bin[h]);
                continue;
            }
            const uint32_t ph = h % hv;
            const float bv = bf16_to_f32(bin[h]);
            const float beta = bf16_to_f32(f32_to_bf16_rne(1.0f / (1.0f + std::exp(-bv))));
            const float x = bf16_to_f32(f32_to_bf16_rne(bf16_to_f32(ain[h]) + bf16_to_f32(dt_bias[ph])));
            const float e = std::exp(-std::fabs(x));
            const float u = 1.0f + e;
            const float l1p = (u == 1.0f) ? e : std::log(u) * (e / (u - 1.0f));
            const float sp_raw = std::max(x, 0.0f) + l1p;
            float al = 0.0f, sp = sp_raw;
            if (kid == KernelId::GdnRawGatesF32) {
                std::memcpy(&al, alog_raw + ph * 4u, 4);
            } else {
                uint16_t ah = 0; std::memcpy(&ah, alog_raw + ph * 2u, 2);
                al = bf16_to_f32(ah);
                sp = bf16_to_f32(f32_to_bf16_rne(sp_raw));
            }
            gb[h] = std::exp(-(std::exp(al) * sp));
            gb[total_heads + h] = beta;
        }
    }

    void exec_gdn_decode(KernelId kid, const struct ba_args &a)
    {
        const bool s_bf16 = (kid == KernelId::GdnDecodeD128SBF16);
        const uint32_t total_heads = a.push[0], hv = a.push[1], hk = a.push[2];
        const auto *qb = static_cast<const uint16_t *>(va_to_cpu(a.buffers[0]));
        const auto *kb = static_cast<const uint16_t *>(va_to_cpu(a.buffers[1]));
        const auto *vb = static_cast<const uint16_t *>(va_to_cpu(a.buffers[2]));
        const auto *gb = static_cast<const float *>(va_to_cpu(a.buffers[3]));
        const auto *sin_raw = static_cast<const uint8_t *>(va_to_cpu(a.buffers[4]));
        auto *yb = static_cast<uint16_t *>(va_to_cpu(a.buffers[5]));
        auto *sout_raw = static_cast<uint8_t *>(va_to_cpu(a.buffers[6]));
        const int sdt = s_bf16 ? 1 : 0;
        for (uint32_t h = 0; h < total_heads; ++h) {
            const uint32_t b_idx = h / hv;
            const uint32_t ph = h - b_idx * hv;
            const uint32_t kh = b_idx * hk + (ph / (hv / hk));
            const float g = gb[h], beta = gb[total_heads + h];
            for (uint32_t r = 0; r < 128u; ++r) {
                const size_t row_off = (static_cast<size_t>(h) * 128u + r) * 128u;
                float kv = 0.0f;
                for (uint32_t c = 0; c < 128u; ++c) {
                    kv += rd_dt(sdt, sin_raw, row_off + c) * (bf16_to_f32(kb[kh * 128u + c]) * g);
                }
                const float d = (bf16_to_f32(vb[h * 128u + r]) - kv) * beta;
                float o = 0.0f;
                for (uint32_t c = 0; c < 128u; ++c) {
                    const float nw = rd_dt(sdt, sin_raw, row_off + c) * g + d * bf16_to_f32(kb[kh * 128u + c]);
                    wr_dt(sdt, sout_raw, row_off + c, nw);
                    o += nw * bf16_to_f32(qb[kh * 128u + c]);
                }
                yb[h * 128u + r] = f32_to_bf16_rne(o);
            }
        }
    }

    void worker_loop()
    {
        for (;;) {
            Job job{};
            {
                std::unique_lock<std::mutex> lk(q_mu);
                q_cv.wait(lk, [&]() { return stopping || !jobs.empty(); });
                if (stopping && jobs.empty()) {
                    return;
                }
                job = std::move(jobs.front());
                jobs.pop_front();
            }
            for (const auto &[off, len] : job.spans) {
                execute_span(off, len);
            }
            {
                std::lock_guard<std::mutex> lk(q_mu);
                slot_pending[job.slot] = false;
            }
            done_cv.notify_all();
        }
    }
};

// Map ba_device* (via ba_drm_fd fake handle) -> MockDevice*
std::mutex g_devs_mu;
std::unordered_map<int, MockDevice *> g_devs_by_fd;
int g_next_fd = 1000;

MockDevice *lookup_by_dev(const mlx_agx::AgxDevice &dev)
{
    std::lock_guard<std::mutex> lk(g_devs_mu);
    auto it = g_devs_by_fd.find(dev.drm_fd());
    if (it == g_devs_by_fd.end()) {
        throw std::runtime_error("mock_agx: unknown AgxDevice");
    }
    return it->second;
}

} // namespace

namespace mlx_agx {

void mock_agx_register_device(const AgxDevice &dev)
{
    MockDevice *md = lookup_by_dev(dev);
    std::lock_guard<std::mutex> lk(md->reg_mu);
    for (const auto &[name, info] : dev.kernels()) {
        md->entry_to_kernel[info.entry_addr] = {classify_kernel(name), info.kernel.code_patch};
    }
}

void mock_agx_set_faults(const AgxDevice &dev, const MockFaultConfig &cfg)
{
    MockDevice *md = lookup_by_dev(dev);
    std::lock_guard<std::mutex> lk(md->reg_mu);
    md->faults = cfg;
}

uint64_t mock_agx_dispatch_count(const AgxDevice &dev)
{
    MockDevice *md = lookup_by_dev(dev);
    return md->dispatches.load(std::memory_order_acquire);
}

void mock_agx_register_external_va(uint64_t va, void *cpu_ptr, size_t bytes)
{
    std::lock_guard<std::mutex> lk(g_ext_mu);
    for (auto &m : g_ext_mappings) {
        if (m.va == va) {
            m.cpu = cpu_ptr;
            m.bytes = bytes;
            return;
        }
    }
    g_ext_mappings.push_back(ExternalMapping{va, bytes, cpu_ptr});
}

void mock_agx_unregister_external_va(uint64_t va)
{
    std::lock_guard<std::mutex> lk(g_ext_mu);
    for (auto it = g_ext_mappings.begin(); it != g_ext_mappings.end(); ++it) {
        if (it->va == va) {
            g_ext_mappings.erase(it);
            return;
        }
    }
}

} // namespace mlx_agx

// ---- C symbols consumed by agx-runtime/src/runtime.c ----

extern "C" {

struct agx *agx_open(const char *node)
{
    if (!node || std::strcmp(node, "/dev/dri/renderD128") != 0) {
        return nullptr;
    }
    auto *md = new MockDevice();
    md->target.magic = BA_MAGIC;
    md->target.usc_base = BA_BASE;
    md->base.backend = &md->target;
    md->base.chip_id = 0x6000; // M1 Pro G13S
    md->base.name = "M1 Pro";
    md->base.target = "g13s";
    md->base.gpu_generation = 13;
    md->base.gpu_variant = 'S';
    md->base.num_clusters = 2;
    md->base.num_cores_per_cluster = 8;
    md->base.enabled_cores = 16;
    md->base.vm_start = UINT64_C(0x100000000);
    md->base.per_command_syncs = 1;
    md->base.max_commands = AGX_MAX_COMMANDS;
    {
        std::lock_guard<std::mutex> lk(g_devs_mu);
        md->base.fd = g_next_fd++;
        g_devs_by_fd[md->base.fd] = md;
    }
    md->worker = std::thread(&MockDevice::worker_loop, md);
    return &md->base;
}

void agx_close(struct agx *device)
{
    if (!device) return;
    auto *md = reinterpret_cast<MockDevice *>(device);
    agx_drain(device);
    {
        std::lock_guard<std::mutex> lk(md->q_mu);
        md->stopping = true;
    }
    md->q_cv.notify_all();
    if (md->worker.joinable()) {
        md->worker.join();
    }
    {
        std::lock_guard<std::mutex> lk(g_devs_mu);
        g_devs_by_fd.erase(md->base.fd);
    }
    delete md;
}

void *agx_map_owned(struct agx *device, uint64_t va, size_t bytes, uint32_t access, uint32_t *handle)
{
    (void)access;
    auto *md = reinterpret_cast<MockDevice *>(device);
    if (!md || bytes == 0 || (bytes % PAGE_BYTES) != 0) {
        return nullptr;
    }
    void *p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lk(md->map_mu);
    const uint32_t h = md->next_handle++;
    md->mappings.push_back(Mapping{va, bytes, p, h});
    if (va == BA_PROGRAM_VA) md->program = static_cast<uint8_t *>(p);
    else if (va == BA_GRID_VA) md->grid = static_cast<uint8_t *>(p);
    else if (va == BA_ARGS_VA) md->args = static_cast<uint8_t *>(p);
    else if (va == BA_STREAM_VA) md->stream = static_cast<uint8_t *>(p);
    if (handle) *handle = h;
    return p;
}

void *agx_map_exportable(struct agx *device, uint64_t va, size_t bytes, uint32_t *handle)
{
    return agx_map_owned(device, va, bytes, DRM_ASAHI_BIND_READ | DRM_ASAHI_BIND_WRITE, handle);
}

void *agx_map_bo(struct agx *device, uint64_t va, size_t bytes, uint32_t access)
{
    return agx_map_owned(device, va, bytes, access, nullptr);
}

int agx_release_bo(struct agx *device, uint64_t va, size_t bytes, uint32_t handle)
{
    auto *md = reinterpret_cast<MockDevice *>(device);
    std::lock_guard<std::mutex> lk(md->map_mu);
    for (auto it = md->mappings.begin(); it != md->mappings.end(); ++it) {
        if (it->va == va && it->bytes == bytes && it->handle == handle) {
            md->mappings.erase(it);
            return 0;
        }
    }
    return -1;
}

int agx_enqueue_many(struct agx *device, unsigned slot, const size_t *offsets,
                     const size_t *lengths, unsigned count, int in_fd, int *out_fd)
{
    if (out_fd) *out_fd = -1;
    if (in_fd >= 0) {
        ::close(in_fd);
    }
    auto *md = reinterpret_cast<MockDevice *>(device);
    if (!md || slot >= AGX_FENCE_SLOTS || count == 0 || md->base.vm_error != 0) {
        return -1;
    }
    Job job{};
    job.slot = slot;
    for (unsigned i = 0; i < count; ++i) {
        job.spans.emplace_back(offsets[i], lengths[i]);
    }
    {
        std::lock_guard<std::mutex> lk(md->q_mu);
        md->slot_pending[slot] = true;
        md->base.live[slot] = 1;
        md->jobs.push_back(std::move(job));
    }
    md->q_cv.notify_one();
    return 0;
}

int agx_enqueue(struct agx *device, unsigned slot, size_t offset, size_t length)
{
    return agx_enqueue_many(device, slot, &offset, &length, 1, -1, nullptr);
}

int agx_retire(struct agx *device, unsigned slot)
{
    auto *md = reinterpret_cast<MockDevice *>(device);
    if (!md || slot >= AGX_FENCE_SLOTS) {
        return -1;
    }
    std::unique_lock<std::mutex> lk(md->q_mu);
    md->done_cv.wait(lk, [&]() { return !md->slot_pending[slot]; });
    if (md->faults.fail_drain_keep_live && md->base.live[slot]) {
        return -1; // Leave md->base.live[slot] intact so ba_busy stays 1.
    }
    md->base.live[slot] = 0;
    return md->base.vm_error != 0 ? -1 : 0;
}

int agx_drain(struct agx *device)
{
    int rc = 0;
    for (unsigned i = 0; i < AGX_FENCE_SLOTS; ++i) {
        rc |= agx_retire(device, i);
    }
    return rc;
}

int agx_submit(struct agx *device, size_t offset, size_t length)
{
    if (agx_enqueue(device, 0, offset, length) != 0) {
        return -1;
    }
    return agx_retire(device, 0);
}

} // extern "C"
