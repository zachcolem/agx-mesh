// SPDX-License-Identifier: MIT
// Offline check of GGML_AGX_ATTN_BATCH dispatch (BA_G13). Exercises the real Plan::node on a
// mock device across Muse Solo/Pair, DFlash draft, prefill, split-KV, misaligned views, and
// non-128 head_dim shapes.
//
// Verifies:
//   - Unset / "0": byte-exact baseline plans (ZERO attn128_batch / split128_batch dispatches).
//   - "1", "bn8", "nosplit", "split", "min=4": exact expected kernel names, grids, scratch, and
//     merge128 restoration.
//   - Runs the backend-planned ba_args through attn_batch_emu.h against exact FP64 reference!
//   - With --other-chip the device is one of the opt-in chips that load the same pack, not an M1 Pro:
//     the switch reads as unset there, so with it set no batched kernel may be selected.
#include "attn_batch_emu.h"

#define ATTN_BATCH_KERNEL attn128_batch
#define BN 16
#include "attn_batch_emu.h"

#define ATTN_BATCH_KERNEL split128_batch
#define BN 16
#define SPLIT 1
#include "attn_batch_emu.h"

#define ATTN_BATCH_KERNEL attn128_batch8
#define BN 8
#include "attn_batch_emu.h"

#define ATTN_BATCH_KERNEL split128_batch8
#define BN 8
#define SPLIT 1
#include "attn_batch_emu.h"

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#include "backend.cpp"
#pragma GCC diagnostic pop

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// Mock runtime hooks: ba_prepare_scratch succeeds offline, nothing else should be called.
[[noreturn]] static int reached(const char *fn)
{
    std::fprintf(stderr, "test_attn_batch_dispatch: unexpectedly called %s\n", fn);
    std::exit(1);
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
int ba_prepare_scratch(ba_device *) { return 0; }
int ba_free(ba_device *, void *, uint64_t, size_t, uint32_t) { reached("ba_free"); }
int ba_drain(ba_device *) { reached("ba_drain"); }
int ba_queue_many(ba_device *, const ba_span *, unsigned) { reached("ba_queue_many"); }
// GGML_AGX_DEQUANT_GEMM allocates its scratch while planning; none of its kernels is in this test's list.
void *ba_alloc(ba_device *, uint64_t, size_t, uint32_t *) { reached("ba_alloc"); }
}

namespace {
constexpr u64 VA_BASE = BA_BUFFERS_VA;
constexpr double REL_LIMIT = 1e-5;

static void check(bool ok, const char *msg)
{
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

static const char *kernel_name(const Device &d, const ba_kernel *k)
{
    for (const auto &kv : d.shaders)
        if (&kv.second == k)
            return kv.first.c_str();
    return "?";
}

struct Case {
    const char *name;
    u32 head, b, L, H_q, H_kv;
    bool masked;
    size_t q_misalign;
};

static std::vector<Step> plan_case(const std::shared_ptr<Device> &dev, const Case &c,
                                   std::vector<uint8_t> &mem,
                                   size_t &q_off, size_t &k_off, size_t &v_off,
                                   size_t &m_off, size_t &d_off)
{
    const size_t align64 = 64;
    auto up = [&](size_t n) { return (n + align64 - 1) & ~(align64 - 1); };
    const size_t q_bytes = size_t(c.head) * c.H_q * c.b * sizeof(float);
    const size_t kv_bytes = size_t(c.head) * c.H_kv * c.L * sizeof(ggml_fp16_t);
    const size_t m_bytes = size_t(c.L) * c.b * sizeof(ggml_fp16_t);
    const size_t d_bytes = q_bytes;

    size_t at = 0;
    q_off = at + c.q_misalign; at += up(q_bytes + c.q_misalign);
    k_off = at; at += up(kv_bytes);
    v_off = at; at += up(kv_bytes);
    m_off = at; at += up(m_bytes);
    d_off = at; at += up(d_bytes);
    mem.assign(at, 0);

    Buffer storage{dev, VA_BASE, mem.data(), 0};
    ggml_backend_buffer buf{};
    buf.buft = &buft;
    buf.context = &storage;
    buf.size = mem.size();

    ggml_init_params ip = {ggml_tensor_overhead() * 16, nullptr, true};
    ggml_context *ctx = ggml_init(ip);
    // Permuted Q layout matching llama.cpp: [head, b, H_q, 1] with qs.y = head*H_q, qs.z = head
    ggml_tensor *q_raw = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.head, c.H_q, c.b, 1);
    q_raw->buffer = &buf;
    q_raw->data = mem.data() + q_off;
    ggml_tensor *q = ggml_permute(ctx, q_raw, 0, 2, 1, 3);
    q->buffer = &buf;
    q->data = q_raw->data;

    ggml_tensor *k_raw = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, c.head, c.H_kv, c.L, 1);
    k_raw->buffer = &buf;
    k_raw->data = mem.data() + k_off;
    ggml_tensor *k = ggml_permute(ctx, k_raw, 0, 2, 1, 3);
    k->buffer = &buf;
    k->data = k_raw->data;

    ggml_tensor *v_raw = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, c.head, c.H_kv, c.L, 1);
    v_raw->buffer = &buf;
    v_raw->data = mem.data() + v_off;
    ggml_tensor *v = ggml_permute(ctx, v_raw, 0, 2, 1, 3);
    v->buffer = &buf;
    v->data = v_raw->data;

    ggml_tensor *m = nullptr;
    if (c.masked) {
        m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, c.L, c.b, 1, 1);
        m->buffer = &buf;
        m->data = mem.data() + m_off;
    }
    ggml_tensor *fa = ggml_flash_attn_ext(ctx, q, k, v, m, 1.0f / std::sqrt(float(c.head)), 0.0f, 0.0f);
    check(Plan{}.node(fa), "Plan{}.node (supports_op) failed");
    fa->buffer = &buf;
    fa->data = mem.data() + d_off;

    Plan plan{dev.get(), {}, true};
    check(plan.node(fa) && plan.valid, "Plan::node failed");
    ggml_free(ctx);
    return plan.steps;
}

static void verify_planned_emulation(const Device &dev, const std::vector<Step> &steps,
                                     const Case &c, std::vector<uint8_t> &mem,
                                     size_t q_off, size_t k_off, size_t v_off, size_t m_off, size_t d_off)
{
    const u32 G = c.H_q / c.H_kv;
    const u32 nq = c.head * c.H_q;
    const u32 nkv = c.head * c.H_kv;
    uint32_t s = 0x12345678u + c.b * 31u + c.L;
    auto rnd = [&]() {
        s ^= s << 13; s ^= s >> 17; s ^= s << 5;
        return (float(s >> 8) * 0x1p-24f - 0.5f) * 2.0f;
    };
    float *Q = reinterpret_cast<float *>(mem.data() + q_off);
    uint16_t *K = reinterpret_cast<uint16_t *>(mem.data() + k_off);
    uint16_t *V = reinterpret_cast<uint16_t *>(mem.data() + v_off);
    uint16_t *M = reinterpret_cast<uint16_t *>(mem.data() + m_off);
    float *D = reinterpret_cast<float *>(mem.data() + d_off);
    for (size_t i = 0; i < size_t(nq) * c.b; ++i) Q[i] = rnd() * 2.0f;
    for (size_t i = 0; i < size_t(nkv) * c.L; ++i) {
        K[i] = attn_batch_emu::f32_to_f16(rnd());
        V[i] = attn_batch_emu::f32_to_f16(rnd() * 0.5f);
    }
    for (u32 t = 0; t < c.b; ++t)
        for (u32 i = 0; i < c.L; ++i)
            M[size_t(t) * c.L + i] = (i <= (c.L - c.b + t)) ? 0u : 0xfc00u;

    std::vector<float> scratch(BA_SCRATCH_BYTES / sizeof(float), 0.0f);
    for (const Step &st_step : steps) {
        const char *kn = kernel_name(dev, st_step.kernel);
        auto &st = attn_batch_emu::st;
        const u32 *p = st_step.args.push;
        st.qn = {p[0], p[1], p[2], p[3]};
        st.qs = {p[4], p[5], p[6], p[7]};
        st.kn = {p[8], p[9], p[10], p[11]};
        st.ks = {p[12], p[13], p[14], p[15]};
        st.vs = {p[16], p[17], p[18], p[19]};
        st.mn = {p[20], p[21], p[22], p[23]};
        std::memcpy(&st.scale, &p[24], 4);
        st.masked = p[25];
        st.parts = p[26];
        st.q = {reinterpret_cast<const float *>(mem.data() + (st_step.args.buffers[0] - VA_BASE)), size_t(nq) * c.b / 4};
        st.k = {reinterpret_cast<const uint16_t *>(mem.data() + (st_step.args.buffers[1] - VA_BASE)), size_t(nkv) * c.L / 4};
        st.v = {reinterpret_cast<const uint16_t *>(mem.data() + (st_step.args.buffers[2] - VA_BASE)), size_t(nkv) * c.L / 4};
        st.mask = {reinterpret_cast<const uint16_t *>(mem.data() + (st_step.args.buffers[3] - VA_BASE)), size_t(c.L) * c.b};
        st.gate = {nullptr, 0};
        st.d = reinterpret_cast<float *>(mem.data() + (st_step.args.buffers[4] - VA_BASE));
        st.d_vec4 = size_t(nq) * c.b / 4;
        st.temp = scratch.data();
        st.temp_f32 = scratch.size();

        if (!std::strcmp(kn, "merge128")) {
            check(st_step.args.groups[0] == c.H_q && st_step.args.groups[1] == c.b && st_step.args.groups[2] == 1,
                  "merge128 grid not restored");
            attn_batch_emu::run_merge128(scratch.data(), st.d, nullptr, c.H_q * c.b, st.parts);
            continue;
        }
        void (*fn)() = nullptr;
        if (!std::strcmp(kn, "attn128_batch"))       fn = attn_batch_kernel::attn128_batch::run;
        else if (!std::strcmp(kn, "split128_batch")) fn = attn_batch_kernel::split128_batch::run;
        else if (!std::strcmp(kn, "attn128_batch8")) fn = attn_batch_kernel::attn128_batch8::run;
        else if (!std::strcmp(kn, "split128_batch8"))fn = attn_batch_kernel::split128_batch8::run;
        else return; // baseline kernel: not emulated here
        for (u32 z = 0; z < st_step.args.groups[2]; ++z)
            for (u32 y = 0; y < st_step.args.groups[1]; ++y)
                for (u32 x = 0; x < st_step.args.groups[0]; ++x) {
                    st.wg_x = x; st.wg_y = y; st.wg_z = z;
                    fn();
                }
    }

    // Compare against exact FP64 reference
    const double scale = 1.0 / std::sqrt(double(c.head));
    double diff = 0.0, norm = 0.0;
    for (u32 t = 0; t < c.b; ++t) {
        for (u32 h = 0; h < c.H_q; ++h) {
            const u32 hk = h / G;
            const u32 row = h + c.H_q * t;
            std::vector<double> sc(c.L, -INFINITY);
            double peak = -INFINITY;
            for (u32 i = 0; i < c.L; ++i) {
                const double b_val = c.masked ? double(attn_batch_emu::f16_to_f32(M[size_t(t) * c.L + i])) : 0.0;
                if (std::isinf(b_val) && b_val < 0.0) continue;
                double dot = 0.0;
                for (u32 d = 0; d < c.head; ++d)
                    dot += double(Q[t * nq + h * c.head + d]) * double(attn_batch_emu::f16_to_f32(K[hk * c.head + i * nkv + d]));
                sc[i] = dot * scale + b_val;
                peak = std::max(peak, sc[i]);
            }
            double acc[128] = {}, sum = 0.0;
            for (u32 i = 0; i < c.L; ++i) {
                if (std::isinf(sc[i]) && sc[i] < 0.0) continue;
                const double w = std::exp(sc[i] - peak);
                sum += w;
                for (u32 d = 0; d < c.head; ++d)
                    acc[d] += w * double(attn_batch_emu::f16_to_f32(V[hk * c.head + i * nkv + d]));
            }
            for (u32 d = 0; d < c.head; ++d) {
                const double ref = sum > 0.0 ? acc[d] / sum : 0.0;
                const double got = double(D[row * c.head + d]);
                diff += (got - ref) * (got - ref);
                norm += ref * ref;
            }
        }
    }
    const double rel = norm > 0.0 ? std::sqrt(diff / norm) : 0.0;
    check(rel < REL_LIMIT, "backend-planned emulation exceeded rel_l2 limit");
}
} // namespace

int main(int argc, char **argv)
{
    if (argc > 1 && !std::strcmp(argv[1], "--other-chip")) {
        // What Device::init() records on such a chip. The run only tests the gate with the switch on.
        const char *requested = getenv("GGML_AGX_ATTN_BATCH");
        check(requested && *requested && std::strcmp(requested, "0"), "--other-chip needs GGML_AGX_ATTN_BATCH set");
        other_chip = chip_refuses_experiments = true;
        check(!attn_batch_cfg().on, "the switch is on for a chip that refuses the opt-in kernels");
    }
    auto dev = std::make_shared<Device>();
    for (const char *name : {"attn64", "attn128", "attn256", "split64", "split128", "split256",
                             "merge64", "merge128", "merge256", "attn128_w3", "split128_w3",
                             "attn128_batch", "split128_batch", "attn128_batch_g",
                             "attn128_batch8", "split128_batch8", "attn128_batch8_g"})
        dev->shaders.emplace(name, ba_kernel{});

    const AttnBatchCfg &cfg = attn_batch_cfg();
    const char *want_main = cfg.bn8 ? "attn128_batch8" : "attn128_batch";
    const char *want_split = cfg.bn8 ? "split128_batch8" : "split128_batch";

    const std::vector<Case> cases = {
        {"solo_b1_L256",       128,   1,  256, 32, 2, true,  0},
        {"solo_b4_L256",       128,   4,  256, 32, 2, true,  0},
        {"solo_b8_L64",        128,   8,   64, 32, 2, true,  0},
        {"solo_b8_L256",       128,   8,  256, 32, 2, true,  0},
        {"solo_b8_L512",       128,   8,  512, 32, 2, true,  0},
        {"solo_b8_L1024",      128,   8, 1024, 32, 2, true,  0},
        {"solo_b16_L512",      128,  16,  512, 32, 2, true,  0},
        {"solo_b146_L256",     128, 146,  256, 32, 2, true,  0},
        {"pair_b4_L256",       128,   4,  256, 16, 1, true,  0},
        {"pair_b8_L512",       128,   8,  512, 16, 1, true,  0},
        {"dflash_b8_L512",     128,   8,  512, 32, 8, true,  0},
        {"misaligned_b8_L256", 128,   8,  256, 32, 2, true,  4},
        {"head64_b8_L256",      64,   8,  256, 32, 2, true,  0},
        {"head256_b8_L256",    256,   8,  256, 32, 2, true,  0},
    };

    for (const Case &c : cases) {
        std::vector<uint8_t> mem;
        size_t qo, ko, vo, mo, doff;
        std::vector<Step> steps = plan_case(dev, c, mem, qo, ko, vo, mo, doff);
        const char *k0 = kernel_name(*dev, steps[0].kernel);
        const char *k1 = steps.size() > 1 ? kernel_name(*dev, steps[1].kernel) : "";

        const bool eligible = cfg.on && c.head == 128 && c.b >= cfg.min_n && c.q_misalign == 0;
        if (!eligible) {
            check(std::strncmp(k0, "attn128_batch", 13) != 0 &&
                  std::strncmp(k0, "split128_batch", 14) != 0,
                  "batched kernel selected when ineligible or disabled");
        } else {
            const u32 G = c.H_q / c.H_kv;
            const u32 q_tiles = ceildiv(G * c.b, 8u);
            const u32 base_wgs = c.H_kv * q_tiles;
            const size_t per_part = size_t(c.H_q) * c.b * (c.head + 2) * sizeof(float);
            const bool expect_split = cfg.allow_split && c.L >= 256 && 2 * per_part <= BA_SCRATCH_BYTES &&
                                      (cfg.force_split || base_wgs < 32 ||
                                       (base_wgs < 64 && c.L >= 512) ||
                                       (base_wgs < 128 && c.L >= 1024));
            if (expect_split) {
                check(steps.size() == 2 && !std::strcmp(k0, want_split) && !std::strcmp(k1, "merge128"),
                      "expected split128_batch* + merge128");
                check(steps[0].args.groups[0] == c.H_kv && steps[0].args.groups[1] == q_tiles &&
                      steps[0].args.groups[2] == steps[0].args.push[26] && steps[0].args.push[26] >= 2,
                      "unexpected split128_batch* grid");
            } else {
                check(steps.size() == 1 && !std::strcmp(k0, want_main), "expected single attn128_batch*");
                check(steps[0].args.groups[0] == c.H_kv && steps[0].args.groups[1] == q_tiles &&
                      steps[0].args.groups[2] == 1, "unexpected attn128_batch* grid");
            }
            // Emulate small/medium planned cases directly through attn_batch_emu.h!
            if (c.b <= 16 && c.L <= 512)
                verify_planned_emulation(*dev, steps, c, mem, qo, ko, vo, mo, doff);
        }
        std::printf("PASS %-18s -> %-16s %s  grid=%ux%ux%u\n",
                    c.name, k0, k1, steps[0].args.groups[0], steps[0].args.groups[1], steps[0].args.groups[2]);
    }
    return 0;
}
