// SPDX-License-Identifier: MIT
// Check two submissions so stale outputs cannot pass by matching a single input.
#include "ggml-backend.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static void require(bool ok)
{
    if (!ok) {
        std::fputs("RMS/multiply check failed\n", stderr);
        std::exit(1);
    }
}

static unsigned check(ggml_backend_t dev)
{
    constexpr int k = 2048, rows = 4, tokens = 1, gains = rows, passes = 2;
    constexpr float eps = 1e-6f;
    auto *ctx = ggml_init({1u << 20, nullptr, true});
    auto *x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, rows, tokens);
    auto *gain = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, gains);
    auto *norm = ggml_rms_norm(ctx, x, eps);
    ggml_set_output(norm);
    auto *out = ggml_mul(ctx, norm, gain);
    auto *graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    auto *buf = ggml_backend_alloc_ctx_tensors(ctx, dev);
    require(buf);
    std::mt19937 rng(37);
    std::uniform_real_distribution<float> value(-3.f, 3.f);
    std::vector<float> input(ggml_nelements(x)), weight(ggml_nelements(gain)), y(input.size());
    std::vector<float> previous(input.size()), current(input.size());
    unsigned bad = 0, wrong = 0, stale = 0;
    for (int pass = 0; pass < passes; ++pass) {
        const auto before = wrong;
        for (auto &v : input)
            v = value(rng);
        for (auto &v : weight)
            v = value(rng);
        // Include a zero row and a row dominated by epsilon.
        for (int i = 0; i < k; ++i) {
            input[i] = 0;
            input[k + i] *= 1e-5f;
        }
        ggml_backend_tensor_set(x, input.data(), 0, ggml_nbytes(x));
        ggml_backend_tensor_set(gain, weight.data(), 0, ggml_nbytes(gain));
        require(ggml_backend_graph_compute(dev, graph) == GGML_STATUS_SUCCESS);
        for (int scaled = 0; scaled <= 1; ++scaled) {
            ggml_backend_tensor_get(scaled ? out : norm, y.data(), 0, ggml_nbytes(out));
            if (!scaled)
                current = y;
            for (int row = 0; row < rows * tokens; ++row) {
                double sum = 0;
                for (int i = 0; i < k; ++i) {
                    double v = input[row * k + i];
                    sum += v * v;
                }
                const double scale = 1.0 / std::sqrt(sum / k + eps);
                for (int i = 0; i < k; ++i) {
                    const double w = scaled ? weight[(row % gains) * k + i] : 1.0;
                    const double ref = input[row * k + i] * scale * w;
                    const float got = y[row * k + i];
                    if (!(std::abs(got - ref) < 2e-5)) {
                        if (wrong++ < 3)
                            std::fprintf(stderr,
                                         "FAIL RMS tokens=%d gain_rows=%d pass=%d scaled=%d "
                                         "row=%d index=%d input=%.9g weight=%.9g got=%.9g ref=%.9g\n",
                                         tokens, gains, pass, scaled, row, i, input[row * k + i],
                                         w, got, ref);
                        if (scaled && pass && got == previous[row * k + i] * float(w))
                            ++stale;
                    }
                }
            }
        }
        previous.swap(current);
        bad += wrong != before;
    }
    std::printf("%s RMS tokens=%d gain_rows=%d passes=%d bad=%u wrong=%u stale=%u\n",
                bad ? "FAIL" : "PASS", tokens, gains, passes, bad, wrong, stale);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return bad;
}

int main(int argc, char **argv)
{
    if (argc != 2 || (std::strcmp(argv[1], "CPU") && std::strcmp(argv[1], "AGX0"))) {
        std::fputs("Expected CPU or AGX0\n", stderr);
        return 2;
    }
    ggml_backend_load_all();
    auto dev = ggml_backend_init_by_name(argv[1], nullptr);
    if (!dev) {
        std::fprintf(stderr, "Could not initialize %s\n", argv[1]);
        return 1;
    }
    std::printf("Testing %s\n", ggml_backend_name(dev));
    const auto bad = check(dev);
    ggml_backend_free(dev);
    return bad != 0;
}
