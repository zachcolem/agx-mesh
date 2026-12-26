// SPDX-License-Identifier: MIT
// Offline verification for GGML_AGX_Q36_TURBO=1 fused residual/norm kernels:
//   1. Non-lockstep subgroup-order race test for q36_shared_gate_add_rms_mul (SHARED_GATE_RMS):
//      - Models 8-subgroup (256-lane) execution across barriers in arbitrary non-lockstep orders
//        (e.g. subgroup 0 completing phase 1's second-reduction store before subgroups 1..7 finish
//        phase 1's first-reduction reads).
//      - Proves the race detector catches the old single-array `sh_sum` WAR hazard (which lockstep
//        emulation hides) and passes with bit-identical results across all schedules with separate
//        shared arrays.
//      - Parses the actual SHARED_GATE_RMS block in q36_fused_ops.comp so any regression back to
//        an unbarriered shared-array reuse fails this test directly.
//   2. Planner dispatch verification for q36_shared_gate_add_rms_mul and q36_add_rms_mul_2048
//      under GGML_AGX_Q36_TURBO=0, =1, and =1 --other-chip.
#undef NDEBUG
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <vector>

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

struct ShaderSharedAnalysis {
    std::set<std::string> shared_arrays;
    std::string write1;
    std::string read1;
    std::string write2;
    std::string read2;
    bool barrier_between_read1_and_write2 = false;
    bool war_hazard = false;
};

static std::string default_shader_path()
{
    std::string file(__FILE__);
    const size_t slash = file.find_last_of("/\\");
    if (slash == std::string::npos)
        return "q36_fused_ops.comp";
    return file.substr(0, slash + 1) + "q36_fused_ops.comp";
}

// Parse the SHARED_GATE_RMS section of q36_fused_ops.comp and inspect how the two
// workgroup reductions access shared memory across barriers.
static ShaderSharedAnalysis analyze_shared_gate_rms_shader(const std::string &path)
{
    std::ifstream in(path);
    if (!in.good()) {
        fprintf(stderr, "FAIL: cannot open shader source: %s\n", path.c_str());
        exit(1);
    }
    std::stringstream ss;
    ss << in.rdbuf();
    const std::string src = ss.str();

    const size_t beg = src.find("#if defined(SHARED_GATE_RMS)");
    const size_t end = src.find("#elif defined(ADD_RMS_2048)", beg);
    assert(beg != std::string::npos && end != std::string::npos && end > beg);
    const std::string block = src.substr(beg, end - beg);

    // Strip single-line comments before matching.
    std::string clean;
    clean.reserve(block.size());
    std::istringstream lines(block);
    std::string line;
    while (std::getline(lines, line)) {
        const size_t cpos = line.find("//");
        if (cpos != std::string::npos)
            line.resize(cpos);
        clean += line;
        clean += '\n';
    }

    ShaderSharedAnalysis out;
    {
        const std::regex decl_re(R"(shared\s+float\s+([A-Za-z_][A-Za-z0-9_]*)\s*\[\s*([0-9]+)\s*\]\s*;)");
        for (std::sregex_iterator it(clean.begin(), clean.end(), decl_re), last; it != last; ++it) {
            const int len = std::stoi((*it)[2].str());
            assert(len >= 8);
            out.shared_arrays.insert((*it)[1].str());
        }
    }
    assert(!out.shared_arrays.empty());

    const size_t main_pos = clean.find("void main()");
    assert(main_pos != std::string::npos);
    const std::string body = clean.substr(main_pos);

    // Split main() body at every barrier() call into sequential barrier-separated phases.
    std::vector<std::string> phases;
    size_t pos = 0;
    while (true) {
        const size_t b = body.find("barrier();", pos);
        if (b == std::string::npos) {
            phases.push_back(body.substr(pos));
            break;
        }
        phases.push_back(body.substr(pos, b - pos));
        pos = b + strlen("barrier();");
    }
    assert(phases.size() >= 3);

    struct Access {
        std::string arr;
        bool is_write;
        size_t offset;
        size_t phase;
    };
    std::vector<Access> accesses;
    const std::regex acc_re(R"(([A-Za-z_][A-Za-z0-9_]*)\s*\[[^\]]+\]\s*(=)?)");
    for (size_t ph = 0; ph < phases.size(); ++ph) {
        const std::string &p = phases[ph];
        for (std::sregex_iterator it(p.begin(), p.end(), acc_re), last; it != last; ++it) {
            const std::string name = (*it)[1].str();
            if (!out.shared_arrays.count(name))
                continue;
            const bool is_w = (*it)[2].matched;
            accesses.push_back({name, is_w, size_t((*it).position()), ph});
        }
    }
    // Expect 4 shared accesses in SHARED_GATE_RMS: write1, read1, write2, read2.
    assert(accesses.size() == 4);
    assert(accesses[0].is_write && !accesses[1].is_write && accesses[2].is_write && !accesses[3].is_write);
    assert(accesses[0].phase < accesses[1].phase); // barrier between write1 and read1
    assert(accesses[2].phase < accesses[3].phase); // barrier between write2 and read2
    assert(accesses[0].arr == accesses[1].arr);    // reduction 1 reads what reduction 1 wrote
    assert(accesses[2].arr == accesses[3].arr);    // reduction 2 reads what reduction 2 wrote

    out.write1 = accesses[0].arr;
    out.read1 = accesses[1].arr;
    out.write2 = accesses[2].arr;
    out.read2 = accesses[3].arr;
    out.barrier_between_read1_and_write2 = (accesses[1].phase < accesses[2].phase);
    out.war_hazard = (out.read1 == out.write2) && !out.barrier_between_read1_and_write2;
    return out;
}

struct SharedGateInputs {
    uint32_t tokens = 0;
    float eps = 1e-6f;
    std::vector<float> wg;  // [2048]
    std::vector<float> x;   // [2048 * tokens]
    std::vector<float> sv;  // [2048 * tokens]
    std::vector<float> rt;  // [2048 * tokens]
    std::vector<float> res; // [2048 * tokens]
    std::vector<float> nw;  // [2048]
};

static SharedGateInputs make_inputs(uint32_t tokens)
{
    SharedGateInputs in;
    in.tokens = tokens;
    in.eps = 1e-6f;
    std::mt19937 rng(3601);
    std::uniform_real_distribution<float> dist(-0.35f, 0.35f);
    const size_t n = size_t(tokens) * 2048u;
    in.wg.resize(2048u);
    in.nw.resize(2048u);
    in.x.resize(n);
    in.sv.resize(n);
    in.rt.resize(n);
    in.res.resize(n);
    for (float &v : in.wg) v = dist(rng);
    for (float &v : in.nw) v = 0.5f + std::fabs(dist(rng));
    for (size_t i = 0; i < n; ++i) {
        in.x[i] = dist(rng);
        in.sv[i] = 1.0f + dist(rng);
        in.rt[i] = dist(rng);
        in.res[i] = 0.5f + dist(rng);
    }
    // Make token 0 have a negative gate logit (~ -1.2) while sum(v^2) is large (~ +2000),
    // so overwriting sh[0] with subgroup 0's sum-of-squares flips sigmoid(logit) dramatically.
    for (uint32_t i = 0; i < 2048u; ++i) {
        in.wg[i] = (i < 256u) ? -0.02f : 0.001f * ((i & 1u) ? 1.f : -1.f);
        in.x[i] = 0.25f + 0.05f * std::sin(float(i));
        in.sv[i] = 1.5f + 0.1f * std::cos(float(i));
        in.rt[i] = 0.2f;
        in.res[i] = 0.3f;
    }
    return in;
}

static void ref_shared_gate_rms(const SharedGateInputs &in, std::vector<float> &updated, std::vector<float> &norm_out)
{
    const size_t n = size_t(in.tokens) * 2048u;
    updated.assign(n, 0.f);
    norm_out.assign(n, 0.f);
    for (uint32_t tok = 0; tok < in.tokens; ++tok) {
        const size_t base = size_t(tok) * 2048u;
        double logit = 0.0;
        for (uint32_t i = 0; i < 2048u; ++i)
            logit += double(in.x[base + i]) * double(in.wg[i]);
        const double gate = 1.0 / (1.0 + std::exp(-logit));
        double ss = 0.0;
        for (uint32_t i = 0; i < 2048u; ++i) {
            const double v = (double(in.rt[base + i]) + gate * double(in.sv[base + i])) + double(in.res[base + i]);
            updated[base + i] = float(v);
            ss += v * v;
        }
        const double scale = 1.0 / std::sqrt(ss / 2048.0 + double(in.eps));
        for (uint32_t i = 0; i < 2048u; ++i)
            norm_out[base + i] = float(double(updated[base + i]) * scale * double(in.nw[i]));
    }
}

// Emulate SHARED_GATE_RMS (256 lanes = 8 subgroups of 32 lanes) with explicit
// barrier-delimited execution. When `lockstep` is false, each subgroup in `sg_order`
// executes ALL of phase 1 (read reduction 1 -> compute gate/v0/v1 -> write reduction 2)
// before the next subgroup in `sg_order` begins phase 1.
static void emulate_shared_gate_rms(const SharedGateInputs &in, bool alias_shared, bool lockstep,
                                    const std::array<uint32_t, 8> &sg_order,
                                    std::vector<float> &updated, std::vector<float> &norm_out)
{
    const size_t n = size_t(in.tokens) * 2048u;
    updated.assign(n, 0.f);
    norm_out.assign(n, 0.f);

    for (uint32_t tok = 0; tok < in.tokens; ++tok) {
        const uint32_t base = tok * 512u; // vec4 index

        float sh_gate[8] = {};
        float sh_rms_buf[8] = {};
        float *const sh_rms = alias_shared ? sh_gate : sh_rms_buf;

        // Per-lane register state surviving across barrier 2.
        float v0_reg[256][4] = {};
        float v1_reg[256][4] = {};

        auto dot4 = [](const float *a, const float *b) -> float {
            return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
        };

        // ---- Phase 0 (before barrier 1): gate dot product + sh_gate[sg] write ----
        for (uint32_t sg = 0; sg < 8u; ++sg) {
            float sg_sum = 0.f;
            for (uint32_t lane = 0; lane < 32u; ++lane) {
                const uint32_t lid = sg * 32u + lane;
                const float *w0 = &in.wg[lid * 4u];
                const float *x0 = &in.x[(base + lid) * 4u];
                const float *w1 = &in.wg[(lid + 256u) * 4u];
                const float *x1 = &in.x[(base + lid + 256u) * 4u];
                sg_sum += dot4(x0, w0) + dot4(x1, w1);
            }
            sh_gate[sg] = sg_sum;
        }
        // ---- barrier 1 ----

        // ---- Phase 1 (between barrier 1 and barrier 2) ----
        auto phase1_read_gate = [&]() -> float {
            float logit = 0.f;
            for (uint32_t lane = 0; lane < 8u; ++lane)
                logit += sh_gate[lane & 7u];
            return 1.0f / (1.0f + std::exp(-logit));
        };
        auto phase1_compute_and_write_rms = [&](uint32_t sg, float gate) {
            float sg_ss = 0.f;
            for (uint32_t lane = 0; lane < 32u; ++lane) {
                const uint32_t lid = sg * 32u + lane;
                const uint32_t i0 = (base + lid) * 4u;
                const uint32_t i1 = (base + lid + 256u) * 4u;
                for (uint32_t c = 0; c < 4u; ++c) {
                    const float f0 = in.rt[i0 + c] + gate * in.sv[i0 + c];
                    const float f1 = in.rt[i1 + c] + gate * in.sv[i1 + c];
                    const float v0 = f0 + in.res[i0 + c];
                    const float v1 = f1 + in.res[i1 + c];
                    v0_reg[lid][c] = v0;
                    v1_reg[lid][c] = v1;
                    updated[i0 + c] = v0;
                    updated[i1 + c] = v1;
                }
                sg_ss += dot4(v0_reg[lid], v0_reg[lid]) + dot4(v1_reg[lid], v1_reg[lid]);
            }
            sh_rms[sg] = sg_ss;
        };

        if (lockstep) {
            float gates[8];
            for (uint32_t sg = 0; sg < 8u; ++sg)
                gates[sg] = phase1_read_gate();
            for (uint32_t sg = 0; sg < 8u; ++sg)
                phase1_compute_and_write_rms(sg, gates[sg]);
        } else {
            // Non-lockstep: each subgroup in sg_order runs from barrier 1 to barrier 2
            // (reading sh_gate AND writing sh_rms[sg]) before the next subgroup reads sh_gate.
            for (uint32_t sg : sg_order) {
                const float gate = phase1_read_gate();
                phase1_compute_and_write_rms(sg, gate);
            }
        }
        // ---- barrier 2 ----

        // ---- Phase 2 (after barrier 2): read sh_rms, normalize and apply gain ----
        for (uint32_t sg = 0; sg < 8u; ++sg) {
            float total_ss = 0.f;
            for (uint32_t lane = 0; lane < 8u; ++lane)
                total_ss += sh_rms[lane & 7u];
            const float scale = 1.0f / std::sqrt(total_ss / 2048.0f + in.eps);
            for (uint32_t lane = 0; lane < 32u; ++lane) {
                const uint32_t lid = sg * 32u + lane;
                const uint32_t i0 = (base + lid) * 4u;
                const uint32_t i1 = (base + lid + 256u) * 4u;
                for (uint32_t c = 0; c < 4u; ++c) {
                    norm_out[i0 + c] = (v0_reg[lid][c] * scale) * in.nw[lid * 4u + c];
                    norm_out[i1 + c] = (v1_reg[lid][c] * scale) * in.nw[(lid + 256u) * 4u + c];
                }
            }
        }
    }
}

static void test_shared_gate_rms_race(const std::string &shader_path)
{
    const SharedGateInputs in = make_inputs(4u);
    std::vector<float> ref_up, ref_no;
    ref_shared_gate_rms(in, ref_up, ref_no);

    const std::array<uint32_t, 8> sg0_ahead = {0, 1, 2, 3, 4, 5, 6, 7};
    const std::array<uint32_t, 8> reverse   = {7, 6, 5, 4, 3, 2, 1, 0};
    const std::array<uint32_t, 8> odd_even  = {1, 3, 5, 7, 0, 2, 4, 6};

    // 1. Self-check: prove the non-lockstep simulator catches the old single-array sh_sum race
    //    (whereas lockstep execution silently hides it).
    {
        std::vector<float> lock_up, lock_no, race_up, race_no;
        emulate_shared_gate_rms(in, /*alias_shared=*/true, /*lockstep=*/true, sg0_ahead, lock_up, lock_no);
        assert(rel_l2(lock_up, ref_up) < 1e-6f);
        assert(rel_l2(lock_no, ref_no) < 1e-6f);

        emulate_shared_gate_rms(in, /*alias_shared=*/true, /*lockstep=*/false, sg0_ahead, race_up, race_no);
        const float diff_up = max_abs(race_up, lock_up);
        const float diff_no = max_abs(race_no, lock_no);
        assert(diff_up > 0.5f && diff_no > 0.1f);
        printf("PASS race-detector self-check: single sh_sum aliases (lockstep hides it; sg0-ahead max_abs updated=%.4f norm_out=%.4f)\n",
               diff_up, diff_no);
    }

    // 2. Inspect actual q36_fused_ops.comp and run all non-lockstep schedules with its exact aliasing.
    const ShaderSharedAnalysis info = analyze_shared_gate_rms_shader(shader_path);
    std::vector<float> lock_up, lock_no;
    emulate_shared_gate_rms(in, info.war_hazard, /*lockstep=*/true, sg0_ahead, lock_up, lock_no);
    assert(rel_l2(lock_up, ref_up) < 1e-6f);
    assert(rel_l2(lock_no, ref_no) < 1e-6f);

    std::vector<std::pair<std::string, std::array<uint32_t, 8>>> schedules = {
        {"sg0-ahead", sg0_ahead},
        {"reverse", reverse},
        {"odd-then-even", odd_even},
    };
    std::mt19937 perm_rng(9001);
    for (int p = 0; p < 16; ++p) {
        std::array<uint32_t, 8> order = {0, 1, 2, 3, 4, 5, 6, 7};
        std::shuffle(order.begin(), order.end(), perm_rng);
        schedules.push_back({"perm-" + std::to_string(p), order});
    }

    for (const auto &sched : schedules) {
        std::vector<float> out_up, out_no;
        emulate_shared_gate_rms(in, info.war_hazard, /*lockstep=*/false, sched.second, out_up, out_no);
        const float dup = max_abs(out_up, lock_up);
        const float dno = max_abs(out_no, lock_no);
        if (memcmp(out_up.data(), lock_up.data(), out_up.size() * sizeof(float)) != 0 ||
            memcmp(out_no.data(), lock_no.data(), out_no.size() * sizeof(float)) != 0) {
            fprintf(stderr,
                    "FAIL SHARED_GATE_RMS subgroup-order race in %s (schedule=%s): "
                    "read1=%s write2=%s barrier_between=%d max_abs(updated)=%.6f max_abs(norm_out)=%.6f\n",
                    shader_path.c_str(), sched.first.c_str(), info.read1.c_str(), info.write2.c_str(),
                    int(info.barrier_between_read1_and_write2), dup, dno);
            exit(1);
        }
    }
    assert(!info.war_hazard);
    printf("PASS test_shared_gate_rms_race (%s: read1=%s, write2=%s, 19 non-lockstep schedules bit-identical to lockstep & FP64 rel_l2=%.2e)\n",
           shader_path.c_str(), info.read1.c_str(), info.write2.c_str(), rel_l2(lock_no, ref_no));
}

static void test_dispatch()
{
    const bool turbo = q36_turbo_enabled();
    const char *requested = getenv("GGML_AGX_Q36_TURBO");
    assert(!other_chip || (requested && !strcmp(requested, "1") && !turbo));

    Device dev{};
    for (const char *s : {
             "gdn128_direct", "q36_gdn_conv_norm", "q36_gdn_ba_q8",
             "mv_q8_silumul", "q36_shared_gate_add_rms_mul", "q36_add_rms_mul_2048",
             "attn256_gate", "merge256_gate", "vf2_router",
             "id_mmr_q4k_16x8", "id_mmr_gu_q4k_8x8", "id_mmr_q8_32x8", "id_mmr_gu_q8_16x8"})
        dev.shaders[s] = ba_kernel{};

    std::vector<uint8_t> arena(32u << 20, 0);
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

    for (int64_t tokens : {int64_t(1), int64_t(4)}) {
        // (a) q36_shared_gate_add_rms_mul: 7-op chain
        {
            auto mat = [&](int64_t rows) {
                ggml_tensor *t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, rows);
                alloc(t);
                return t;
            };
            ggml_tensor *wg = mat(1), *nw = mat(1);
            ggml_tensor *x = mat(tokens), *sv = mat(tokens), *rt = mat(tokens), *res = mat(tokens);
            ggml_tensor *mm = ggml_mul_mat(ctx, wg, x);
            ggml_tensor *sig = ggml_sigmoid(ctx, mm);
            ggml_tensor *y = ggml_mul(ctx, sv, sig);
            ggml_tensor *m = ggml_add(ctx, y, rt);
            ggml_tensor *a = ggml_add(ctx, m, res);
            ggml_tensor *norm = ggml_rms_norm(ctx, a, 1e-6f);
            ggml_tensor *out = ggml_mul(ctx, norm, nw);
            ggml_cgraph *g = ggml_new_graph_custom(ctx, 64, false);
            ggml_build_forward_expand(g, out);
            for (int i = 0; i < g->n_nodes; ++i) {
                alloc(g->nodes[i]);
                g->nodes[i]->flags |= GGML_TENSOR_FLAG_COMPUTE;
            }
            int j = 0;
            Plan p;
            p.dev = &dev;
            const bool fused = q36_turbo_fuse(p, g, j);
            assert(fused == turbo);
            if (turbo) {
                assert(j == 6 && p.steps.size() == 1);
                assert(p.steps[0].kernel == &dev.shaders["q36_shared_gate_add_rms_mul"]);
                assert(p.steps[0].args.groups[0] == u32(tokens));
            }
        }
        // (b) q36_add_rms_mul_2048: 3-op chain
        {
            ggml_tensor *x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, tokens); alloc(x);
            ggml_tensor *res = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, tokens); alloc(res);
            ggml_tensor *nw = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, 1); alloc(nw);
            ggml_tensor *sum = ggml_add(ctx, x, res);
            ggml_tensor *norm = ggml_rms_norm(ctx, sum, 1e-6f);
            ggml_tensor *out = ggml_mul(ctx, norm, nw);
            ggml_cgraph *g = ggml_new_graph_custom(ctx, 64, false);
            ggml_build_forward_expand(g, out);
            for (int i = 0; i < g->n_nodes; ++i) {
                alloc(g->nodes[i]);
                g->nodes[i]->flags |= GGML_TENSOR_FLAG_COMPUTE;
            }
            int j = 0;
            Plan p;
            p.dev = &dev;
            const bool fused = q36_turbo_fuse(p, g, j);
            assert(fused == turbo);
            if (turbo) {
                assert(j == 2 && p.steps.size() == 1);
                assert(p.steps[0].kernel == &dev.shaders["q36_add_rms_mul_2048"]);
                assert(p.steps[0].args.groups[0] == u32(tokens));
            }
        }
    }

    // (c) q36_gdn_conv_norm: positive control + chained-VIEW alias negative tests on silu and cat.
    // mode 0: valid direct views (must fuse when turbo=1)
    // mode 1: chained VIEW on silu (silu -> full_v -> vv + external consumer of full_v) (must NOT fuse)
    // mode 2: chained VIEW on cat (cat -> cat_alias -> cpy_view + external consumer of cat_alias) (must NOT fuse)
    // mode 3: non-F32 vv view on silu (must NOT fuse)
    for (int mode : {0, 1, 2, 3}) {
        const int64_t C = 512, H_k = 1, H_v = 2, T = 4;
        ggml_tensor *state_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3, C); alloc(state_in);
        ggml_tensor *qkv_raw = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, T); alloc(qkv_raw);
        ggml_tensor *qkv_t = ggml_transpose(ctx, qkv_raw);
        ggml_tensor *cat = ggml_concat(ctx, state_in, qkv_t, 0); alloc(cat);
        ggml_tensor *cat_alias = (mode == 2) ? ggml_view_2d(ctx, cat, 3 + T, C, cat->nb[1], 0) : nullptr;
        ggml_tensor *cpy_view = ggml_view_2d(ctx, mode == 2 ? cat_alias : cat, 3, C, cat->nb[1], size_t(T) * 4);
        ggml_tensor *state_out = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3, C); alloc(state_out);
        ggml_tensor *cpy = ggml_cpy(ctx, cpy_view, state_out);
        ggml_tensor *kernel = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, C); alloc(kernel);
        ggml_tensor *conv = ggml_ssm_conv(ctx, cat, kernel); alloc(conv);
        ggml_tensor *silu = ggml_silu(ctx, conv); alloc(silu);
        ggml_tensor *qv = ggml_view_3d(ctx, silu, 128, H_k, T, 512, size_t(C) * 4, 0);
        ggml_tensor *qrms = ggml_rms_norm(ctx, qv, 1e-6f); alloc(qrms);
        ggml_tensor *qscale = ggml_scale(ctx, qrms, 0.0883883476f); alloc(qscale);
        ggml_tensor *kv = ggml_view_3d(ctx, silu, 128, H_k, T, 512, size_t(C) * 4, size_t(H_k) * 128 * 4);
        ggml_tensor *krms = ggml_rms_norm(ctx, kv, 1e-6f); alloc(krms);
        ggml_tensor *kscale = ggml_scale(ctx, krms, 0.0883883476f); alloc(kscale);
        ggml_tensor *full_v = (mode == 1) ? ggml_view_2d(ctx, silu, C, T, size_t(C) * 4, 0) : nullptr;
        ggml_tensor *vv = ggml_view_3d(ctx, mode == 1 ? full_v : silu, 128, H_v, T, 512, size_t(C) * 4,
                                       size_t(2 * H_k) * 128 * 4);
        if (mode == 3)
            vv->type = GGML_TYPE_F16;
        ggml_tensor *ext = nullptr;
        if (mode == 1) {
            ext = ggml_dup(ctx, full_v);
            alloc(ext);
        } else if (mode == 2) {
            ext = ggml_dup(ctx, cat_alias);
            alloc(ext);
        }

        ggml_cgraph *g = ggml_new_graph_custom(ctx, 128, false);
        ggml_build_forward_expand(g, cpy);
        ggml_build_forward_expand(g, qscale);
        ggml_build_forward_expand(g, kscale);
        ggml_build_forward_expand(g, vv);
        if (ext)
            ggml_build_forward_expand(g, ext);
        for (int i = 0; i < g->n_nodes; ++i)
            g->nodes[i]->flags |= GGML_TENSOR_FLAG_COMPUTE;

        int j = 0;
        while (j < g->n_nodes && g->nodes[j] != cat) ++j;
        assert(j < g->n_nodes);
        const int start = j;
        Plan p;
        p.dev = &dev;
        const bool fused = q36_turbo_fuse(p, g, j);
        if (mode == 0) {
            assert(fused == turbo);
            if (turbo) {
                assert(p.steps.size() == 1 && p.steps[0].kernel == &dev.shaders["q36_gdn_conv_norm"]);
                assert(g->nodes[j] == kscale);
            }
        } else {
            assert(!fused && p.steps.empty() && j == start);
        }
    }

    // (d) vf2_router ARGSORT positive control + chained-VIEW alias negative test on sort.
    // A chained VIEW (sort -> sort_full -> ids_in + external consumer of sort_full) leaves
    // columns [slots..n) of sort unwritten if fused, so vf2_router must reject it.
    for (int64_t tokens : {int64_t(4), int64_t(32)}) {
        if (tokens > 16 && !turbo)
            continue;
        for (bool chained : {false, true}) {
            const int64_t n = 64, slots = 8;
            ggml_tensor *logits = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, tokens); alloc(logits);
            ggml_tensor *sm = ggml_soft_max(ctx, logits); alloc(sm);
            ggml_tensor *probs_in = ggml_reshape_3d(ctx, sm, 1, n, tokens);
            ggml_tensor *sort = ggml_argsort(ctx, sm, GGML_SORT_ORDER_DESC); alloc(sort);
            ggml_tensor *sort_full = chained ? ggml_view_2d(ctx, sort, n, tokens, sort->nb[1], 0) : nullptr;
            ggml_tensor *ids_in = ggml_view_2d(ctx, chained ? sort_full : sort, slots, tokens, sort->nb[1], 0);
            ggml_tensor *rows = ggml_get_rows(ctx, probs_in, ids_in); alloc(rows);
            ggml_tensor *shaped = ggml_reshape_2d(ctx, rows, slots, tokens);
            ggml_tensor *sum = ggml_sum_rows(ctx, shaped); alloc(sum);
            ggml_tensor *clamp = ggml_clamp(ctx, sum, 1e-6f, 1.f); alloc(clamp);
            ggml_tensor *div = ggml_div(ctx, shaped, clamp); alloc(div);
            ggml_tensor *ext = nullptr;
            if (chained) {
                ggml_tensor *dst_full = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n, tokens); alloc(dst_full);
                ext = ggml_cpy(ctx, sort_full, dst_full);
            }

            ggml_cgraph *g = ggml_new_graph_custom(ctx, 128, false);
            ggml_build_forward_expand(g, div);
            if (ext)
                ggml_build_forward_expand(g, ext);
            for (int i = 0; i < g->n_nodes; ++i)
                g->nodes[i]->flags |= GGML_TENSOR_FLAG_COMPUTE;

            int j = 0;
            while (j < g->n_nodes && g->nodes[j] != sm) ++j;
            assert(j < g->n_nodes);
            const int start = j;
            Plan p;
            p.dev = &dev;
            const bool fused = vf2_router(p, g, j);
            if (!chained) {
                assert(fused && p.steps.size() == 1 && p.steps[0].kernel == &dev.shaders["vf2_router"]);
                assert(g->nodes[j] == div);
            } else {
                assert(!fused && p.steps.empty() && j == start);
            }
        }
    }

    ggml_free(ctx);
    printf("PASS test_dispatch (GGML_AGX_Q36_TURBO=%d%s)\n", int(turbo),
           other_chip ? ": requested on a chip other than M1 Pro, where it reads as unset" : "");
}

} // namespace

int main(int argc, char **argv)
{
    std::string shader_path = default_shader_path();
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--other-chip")) {
            other_chip = true;
            chip_refuses_experiments = true;
        } else if (!strcmp(argv[i], "--shader") && i + 1 < argc) {
            shader_path = argv[++i];
        } else {
            fprintf(stderr, "Usage: %s [--other-chip] [--shader <q36_fused_ops.comp>]\n", argv[0]);
            return 2;
        }
    }
    test_shared_gate_rms_race(shader_path);
    test_dispatch();
    printf("ALL Q36_TURBO TESTS PASSED\n");
    return 0;
}
