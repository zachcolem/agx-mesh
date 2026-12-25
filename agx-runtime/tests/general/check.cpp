// SPDX-License-Identifier: MIT
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <agx-runtime/runtime.h>

using uint = unsigned;
using std::max;
using std::exp;
static float inversesqrt(float a) { return 1.0f / std::sqrt(a); }
#define HALF_ROUND(a) float((_Float16)(a))

static float x[128 * 128];
static uint q[8 * 16];
static uint weights[8][128];
static struct {
    uint first, step_k, stride[4];
} p = {0, 16, {7, 19, 31, 77}};
#include "general.glsl"

static void init()
{
    for (uint i = 0; i < 16384; ++i)
        x[i] = float(int(i * 173 % 977) - 488) / 113.0f;
    for (uint c = 0; c < 8; ++c)
        for (uint k = 0; k < 128; ++k) {
            weights[c][k] = (c * 5 + k * 7 + k / 9) % 16;
            q[c * 16 + k / 8] |= weights[c][k] << (4 * (k % 8));
        }
}

// Independent double reference. Inputs to the cast are zero or normal halfs.
static double reference(uint op, uint i)
{
    if (op == 0)
        return double(x[i % 16384]) + x[(i + p.stride[i % 4]) % 16384];
    if (op == 1) {
        if (!x[i]) return 0;
        double unit = std::ldexp(1.0, std::ilogb(x[i]) - 10);
        return std::nearbyint(x[i] / unit) * unit;
    }
    const float *row = x + 128 * (op == 2 ? i : op == 5 ? i % 128 : i / 128);
    double sum = 0;
    for (uint k = 0; k < 128; ++k) {
        double a = row[k];
        if (op == 2) sum += a;
        if (op == 3) sum += std::exp(a);
        if (op == 4) sum += a * a;
        if (op == 5) sum += a * (int(weights[i / 128][k]) - 8) / 8;
    }
    if (op == 3) return std::exp(double(x[i])) / sum;
    if (op == 4) return x[i] / std::sqrt(sum / 128 + 1e-5);
    return sum;
}

static bool compare(uint op, uint i, float got)
{
    double want = reference(op, i);
    double tol = op <= 1 ? 0 : (op == 3 ? 2e-6 : 5e-5) * (1 + std::abs(want));
    if (std::isfinite(got) && std::abs(got - float(want)) <= tol)
        return true;
    std::fprintf(stderr, "operation %u element %u got %g expected %g\n", op, i, got, want);
    return false;
}

static const uint counts[] = {16384, 16384, 128, 16384, 16384, 1024};

#ifdef CPU_ONLY
int main()
{
    init();
    for (uint op = 0; op < 6; ++op) {
        for (uint step : {16u, 32u, 64u}) {
            p.step_k = step;
            for (uint i = 0; i < counts[op]; ++i)
                if (!compare(op, i, evaluate(op, i))) return 1;
            if (op != 5) break;
        }
    }
    std::puts("PASS scalar shader bodies vs double references");
}
#else
// One process per trial. Never inspect a failed submission or reuse its VM.
int main(int argc, char **argv)
{
    if (argc != 7) return 2;
    init();
    uint soc = std::strtoul(argv[1], nullptr, 16), op = std::atoi(argv[2]);
    uint lanes = std::atoi(argv[3]), budget = std::atoi(argv[4]);
    p.step_k = std::atoi(argv[5]);
    if (op >= 6 || (lanes != 32 && lanes != 64) || budget > 200000 ||
        (p.step_k != 16 && p.step_k != 32 && p.step_k != 64)) return 2;
    FILE *file = std::fopen(argv[6], "rb");
    ba_kernel kernel{};
    if (!file || std::fread(&kernel, sizeof(kernel), 1, file) != 1 ||
        !kernel.code_size || kernel.code_size > BA_CODE_LIMIT ||
        kernel.launch[BA_LOCAL_WORD] != lanes || kernel.launch[BA_LOCAL_WORD + 1] != 1 ||
        kernel.launch[BA_LOCAL_WORD + 2] != 1 || !(kernel.mask & (1u << 27))) return 2;
    std::vector<unsigned char> code(kernel.code_size);
    if (std::fread(code.data(), code.size(), 1, file) != 1 || std::fgetc(file) != EOF) return 2;
    std::fclose(file);
    ba_device *dev = ba_open(kernel.code_size, 2);
    if (!dev || ba_get_chip(dev).id != soc || ba_upload(dev, &kernel, code.data())) return 3;
    const uint n = budget ? lanes * (budget + 1) : counts[op];
    const size_t bytes = sizeof(x) + sizeof(q) + (n + 32) * sizeof(float);
    uint handle;
    auto *mem = static_cast<unsigned char *>(ba_alloc(dev, BA_BUFFERS_VA, bytes, &handle));
    if (!mem) return 3;
    std::memcpy(mem, x, sizeof(x));
    std::memcpy(mem + sizeof(x), q, sizeof(q));
    auto *out = reinterpret_cast<float *>(mem + sizeof(x) + sizeof(q));
    std::fill_n(out, n, NAN);
    std::fill_n(out + n, 32, -12345.0f);
    ba_args args{};
    args.buffers[0] = BA_BUFFERS_VA;
    args.buffers[1] = BA_BUFFERS_VA + sizeof(x);
    ba_extra extra{};
    extra.buffers[27 - BA_MAX_BINDINGS] = BA_BUFFERS_VA + sizeof(x) + sizeof(q);
    args.groups[1] = args.groups[2] = 1;
    // Cross each work budget once. Two different argument slots exercise
    // relocation and dynamic push indexing with the same uploaded program.
    uint chunk = budget ? budget * lanes : n / 2;
    for (p.first = 0; p.first < n; p.first += chunk) {
        args.groups[0] = std::min(n - p.first, chunk) / lanes;
        std::memcpy(args.push, &p, sizeof(p));
        uint slot = p.first != 0;
        if (ba_begin(dev, slot) || ba_record_extra(dev, &kernel, &args, &extra, 1) ||
            ba_queue(dev, slot, 1) || ba_drain(dev))
            return 4;
    }
    for (uint i = 0; i < n; ++i)
        if (!compare(op, i, out[i])) return 5;
    for (uint i = n; i < n + 32; ++i)
        if (out[i] != -12345.0f) return 6;
    if (std::memcmp(mem, x, sizeof(x)) || std::memcmp(mem + sizeof(x), q, sizeof(q))) return 6;
    if (ba_free(dev, mem, BA_BUFFERS_VA, bytes, handle)) return 7;
    ba_close(dev);
}
#endif
