// SPDX-License-Identifier: MIT
// Included only in the explicit GPU test. Use the same ggml graphs and
// dispatches as the offline tests, with full barriers and no graph cache.
static void fill_inputs(ggml_context *ctx)
{
    uint32_t state = 187327;
    auto random = [&]() { return (state = state * 1664525u + 1013904223u) >> 8; };
    for (T t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
        if (t->view_src)
            continue;
        if (t->op != GGML_OP_NONE) {
            // A missed FP32 write should produce a non-finite result.
            memset(t->data, 0xff, ggml_nbytes(t));
        } else if (t->type == GGML_TYPE_I32) {
            // In range for the row tables, expert IDs and replay counts.
            for (int64_t i = 0; i < ggml_nelements(t); ++i)
                static_cast<int32_t *>(t->data)[i] = i % 8;
        } else if (t->type == GGML_TYPE_F16) {
            memset(t->data, 0, ggml_nbytes(t)); // SET_ROWS destination
        } else if (t->type == GGML_TYPE_F32) {
            for (int64_t i = 0; i < ggml_nelements(t); ++i)
                static_cast<float *>(t->data)[i] = (float(random()) / 16777216.f - 0.5f) * 0.125f;
        } else {
            assert(ggml_is_quantized(t->type));
            std::vector<float> weights(ggml_nelements(t));
            for (float &w : weights)
                w = float(int(random() % 255) - 127) / 4096.f;
            assert(ggml_quantize_chunk(t->type, weights.data(), t->data, 0, ggml_nrows(t), t->ne[0],
                                       nullptr) == ggml_nbytes(t));
        }
    }
}

static void compare_results(ggml_context *ctx, ggml_cgraph *g, const Plan &fused, const Plan &plain)
{
    ggml_cpu_init();
    fill_inputs(ctx);
    const bool selection_only = g->n_nodes == 1 && g->nodes[0]->op == GGML_OP_TOP_K;
    if (selection_only) {
        // Unique scores avoid a tie at the cutoff. The CPU may return the
        // selected set in a different order from either GPU algorithm.
        T scores = g->nodes[0]->src[0];
        for (int64_t i = 0; i < ggml_nelements(scores); ++i)
            static_cast<float *>(scores->data)[i] = float((i * 4093 + i / scores->ne[0] * 101) % scores->ne[0]);
    }
    const auto bytes = ggml_used_mem(ctx);
    auto *host = static_cast<uint8_t *>(ggml_get_mem_buffer(ctx));
    auto *dev = fused.dev->dev;
    u32 handle;
    auto *gpu = static_cast<uint8_t *>(ba_alloc(dev, BA_BUFFERS_VA, bytes, &handle));
    assert(gpu);
    bool quantized = false;
    for (int i = 0; i < g->n_leafs; ++i)
        quantized |= ggml_is_quantized(g->leafs[i]->type);

    auto collect = [&](uint8_t *base) {
        std::vector<float> out;
        int top_k = 0;
        for (int i = 0; i < g->n_nodes; ++i) {
            T t = g->nodes[i];
            if (!(t->flags & GGML_TENSOR_FLAG_OUTPUT) && ggml_node_get_use_count(g, i))
                continue;
            assert(ggml_is_contiguous(t));
            auto *data = base + (static_cast<uint8_t *>(t->data) - host);
            if (t->op == GGML_OP_TOP_K)
                top_k = t->ne[0];
            for (int64_t j = 0; j < ggml_nelements(t); ++j) {
                switch (t->type) {
                case GGML_TYPE_F32: out.push_back(reinterpret_cast<float *>(data)[j]); break;
                case GGML_TYPE_I32: out.push_back(reinterpret_cast<int32_t *>(data)[j]); break;
                case GGML_TYPE_F16: out.push_back(ggml_fp16_to_fp32(reinterpret_cast<ggml_fp16_t *>(data)[j])); break;
                default: assert(false);
                }
            }
        }
        // The router writes IDs and matching weights. ggml_top_k explicitly
        // allows any order, so compare each token's pairs in expert order.
        if (selection_only) {
            assert(top_k > 0 && out.size() % top_k == 0);
            for (size_t i = 0; i < out.size(); i += top_k)
                std::sort(out.begin() + i, out.begin() + i + top_k);
        } else if (top_k) {
            const size_t n = out.size() / 2;
            assert(n % top_k == 0 && 2 * n == out.size());
            std::vector<std::pair<float, float>> pairs(top_k);
            for (size_t i = 0; i < n; i += top_k) {
                for (int k = 0; k < top_k; ++k)
                    pairs[k] = {out[i + k], out[n + i + k]};
                std::sort(pairs.begin(), pairs.end());
                for (int k = 0; k < top_k; ++k) {
                    out[i + k] = pairs[k].first;
                    out[n + i + k] = pairs[k].second;
                }
            }
        }
        assert(!out.empty());
        return out;
    };
    auto execute = [&](const Plan &p) {
        memcpy(gpu, host, bytes);
        assert(ba_begin(dev, 0) == 0);
        for (const auto &s : p.steps)
            assert(ba_record(dev, s.kernel, &s.args) == 0);
        assert(ba_run(dev) == 0);
        return collect(gpu);
    };
    const auto a = execute(fused);
    const auto b = execute(plain);
    assert(ba_free(dev, gpu, BA_BUFFERS_VA, bytes, handle) == 0);

    // Restore the host tensors for ggml's reference implementation.
    auto *buffer = g->nodes[0]->buffer;
    for (T t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t))
        t->buffer = nullptr;
    auto work = ggml_graph_plan(g, 1, nullptr);
    std::vector<uint8_t> scratch(work.work_size);
    work.work_data = scratch.data();
    assert(ggml_graph_compute(g, &work) == GGML_STATUS_SUCCESS);
    const auto ref = collect(host);
    for (T t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t))
        t->buffer = buffer;

    assert(a.size() == ref.size() && b.size() == ref.size());
    if (selection_only) {
        assert(a == ref && b == ref);
        return;
    }
    for (size_t i = 0; i < ref.size(); ++i) {
        const float scale = std::max(1.f, std::abs(ref[i]));
        // The CPU quantizes the activation before a quantized dot product.
        const float tol = (quantized ? 0.002f : 0.0001f) * scale;
        if (!std::isfinite(ref[i]) || !(std::abs(a[i] - ref[i]) <= tol) || !(std::abs(b[i] - ref[i]) <= tol) ||
            !(std::abs(a[i] - b[i]) <= 0.0001f * scale)) {
            fprintf(stderr, "output %zu: fused=%g separate=%g CPU=%g\n", i, a[i], b[i], ref[i]);
            abort();
        }
    }
}
