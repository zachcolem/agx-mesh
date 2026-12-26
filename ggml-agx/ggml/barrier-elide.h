// SPDX-License-Identifier: MIT
// Opt-in dependency-tracked intra-stream CDM barrier elision.
// Included once by backend.cpp after verify-fuse.h.
//
// GGML_AGX_ELIDE_BARRIERS=1 enables eliding the trailing CDM barrier on a
// launch inside a single compute stream when the next launch has no RAW, WAR,
// or WAW overlap (rounded outward to 256-byte lines) with any launch since the
// previous barrier. Stream ends and control/transport streams retain full
// barriers. Opaque launches keep both adjacent barriers. Multi-step emissions
// are opaque unless compute() submits separate footprints (the opt-in dense
// KV producer and opaque cache writer). Off by default.

struct BeInterval {
    u64 lo, hi;
};

struct BeFootprint {
    bool opaque = false;
    std::vector<BeInterval> reads;
    std::vector<BeInterval> writes;
};

static bool be_enabled()
{
    static const bool on = [] {
        const char *v = getenv("GGML_AGX_ELIDE_BARRIERS");
        return v && !strcmp(v, "1");
    }();
    return on;
}

static bool be_log_enabled()
{
    static const bool on = [] {
        const char *v = getenv("GGML_AGX_ELIDE_BARRIERS_LOG");
        return v && !strcmp(v, "1");
    }();
    return on;
}

static bool be_tensor_interval(Plan &p, Tensor t, BeInterval &out)
{
    if (!t || !t->data)
        return false;
    const u64 base = p.addr(t);
    if (!base)
        return false;
    const size_t blck = ggml_blck_size(t->type);
    size_t span = 0;
    if (blck > 1) {
        span = ggml_row_size(t->type, t->ne[0]);
        for (int i = 1; i < GGML_MAX_DIMS; ++i)
            if (t->ne[i] > 1)
                span += size_t(t->ne[i] - 1) * t->nb[i];
    } else {
        span = ggml_type_size(t->type);
        for (int i = 0; i < GGML_MAX_DIMS; ++i)
            if (t->ne[i] > 1)
                span += size_t(t->ne[i] - 1) * t->nb[i];
    }
    const size_t nbytes = ggml_nbytes(t);
    if (nbytes > span)
        span = nbytes;
    if (!span || base > UINT64_MAX - span - 256ull)
        return false;
    // Round outward to 256-byte cache-line boundaries to prevent false sharing.
    out.lo = base & ~255ull;
    out.hi = (base + span + 255ull) & ~255ull;
    return out.hi > out.lo;
}

static bool be_intervals_overlap(const std::vector<BeInterval> &a, const std::vector<BeInterval> &b)
{
    for (const auto &x : a)
        for (const auto &y : b)
            if (x.lo < y.hi && y.lo < x.hi)
                return true;
    return false;
}

static bool be_va_covered(u64 va, const std::vector<BeInterval> &a, const std::vector<BeInterval> &b)
{
    for (const auto &iv : a)
        if (va >= iv.lo && va < iv.hi)
            return true;
    for (const auto &iv : b)
        if (va >= iv.lo && va < iv.hi)
            return true;
    return false;
}

static bool be_is_opaque_op(enum ggml_op op)
{
    // Ops using push-constant buffer references (GATED_DELTA_NET) or internal
    // BA_SCRATCH_VA (FLASH_ATTN_EXT split/merge) always keep full barriers.
    return op == GGML_OP_GATED_DELTA_NET || op == GGML_OP_FLASH_ATTN_EXT;
}

static void be_append_node_io(Plan &p, BeFootprint &fp, const ggml_cgraph *graph, int j_start, int j_end)
{
    for (int k = j_start; k <= j_end && !fp.opaque; ++k) {
        Tensor t = graph->nodes[k];
        if (!t || !(t->flags & GGML_TENSOR_FLAG_COMPUTE) || ggml_is_empty(t))
            continue;
        if (t->op == GGML_OP_NONE || t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE ||
            t->op == GGML_OP_RESHAPE || t->op == GGML_OP_TRANSPOSE)
            continue;
        if (be_is_opaque_op(t->op)) {
            fp.opaque = true;
            break;
        }
        BeInterval w{};
        if (!be_tensor_interval(p, t, w)) {
            fp.opaque = true;
            break;
        }
        fp.writes.push_back(w);
        for (int m = 0; m < GGML_MAX_SRC; ++m) {
            Tensor src = t->src[m];
            if (!src)
                continue;
            BeInterval r{};
            if (!be_tensor_interval(p, src, r)) {
                fp.opaque = true;
                break;
            }
            if (t->op == GGML_OP_CPY && m == 1)
                fp.writes.push_back(r);
            else
                fp.reads.push_back(r);
        }
    }
}

static bool be_step_bindings_covered(const Step &st, const BeFootprint &fp)
{
    if (fp.opaque)
        return false;
    const unsigned mask = st.kernel ? st.kernel->mask : 0u;
    for (unsigned b = 0; b < BA_MAX_BINDINGS; ++b) {
        if (!(mask & (1u << b)))
            continue;
        const u64 va = st.args.buffers[b];
        if (!va || va == BA_SCRATCH_VA || !be_va_covered(va, fp.reads, fp.writes))
            return false;
    }
    return true;
}

// Build a conservative footprint for steps[s_start..s_end) emitted from
// graph->nodes[j_start..j_end]. Also handles in-place merges into steps.back()
// (such as G13S pair_q8, where s_end == s_start after mutating the last step).
static void be_record_footprint(Plan &p, std::vector<BeFootprint> &fps, const ggml_cgraph *graph,
                                int j_start, int j_end, size_t s_start, size_t s_end)
{
    if (s_end < s_start)
        return;
    if (s_end == s_start) {
        if (fps.empty() || p.steps.empty())
            return;
        be_append_node_io(p, fps.back(), graph, j_start, j_end);
        if (!be_step_bindings_covered(p.steps.back(), fps.back()))
            fps.back().opaque = true;
        return;
    }
    // Multi-step emissions (e.g. split+merge attention) stay opaque.
    if (s_end - s_start != 1) {
        for (size_t s = s_start; s < s_end; ++s) {
            BeFootprint fp;
            fp.opaque = true;
            fps.push_back(std::move(fp));
        }
        return;
    }
    BeFootprint fp;
    be_append_node_io(p, fp, graph, j_start, j_end);
    if (!be_step_bindings_covered(p.steps[s_start], fp))
        fp.opaque = true;
    fps.push_back(std::move(fp));
}

// Mark steps[first..end-1).no_barrier = 1 where no RAW/WAR/WAW hazard exists
// against any launch since the previous kept barrier. steps[end-1] always keeps
// its full barrier.
static void be_apply_chunk(Step *steps, const BeFootprint *fps, size_t first, size_t end)
{
    if (end <= first + 1)
        return;
    constexpr size_t kMaxActive = 64;
    std::vector<BeInterval> dirty_writes, active_reads;
    dirty_writes.reserve(kMaxActive);
    active_reads.reserve(kMaxActive);

    auto is_opaque = [&](size_t idx) {
        return !be_step_bindings_covered(steps[idx], fps[idx]);
    };

    auto reset_group = [&](size_t idx) {
        dirty_writes.clear();
        active_reads.clear();
        if (!is_opaque(idx)) {
            dirty_writes = fps[idx].writes;
            active_reads = fps[idx].reads;
        }
    };

    reset_group(first);
    size_t elided = 0;
    for (size_t i = first + 1; i < end; ++i) {
        const BeFootprint &cur = fps[i];
        const bool hazard =
            is_opaque(i - 1) || is_opaque(i) ||
            dirty_writes.size() + cur.writes.size() > kMaxActive ||
            active_reads.size() + cur.reads.size() > kMaxActive ||
            be_intervals_overlap(cur.reads, dirty_writes) ||   // RAW
            be_intervals_overlap(cur.writes, active_reads) ||  // WAR
            be_intervals_overlap(cur.writes, dirty_writes);    // WAW
        if (hazard) {
            steps[i - 1].no_barrier = 0;
            reset_group(i);
        } else {
            steps[i - 1].no_barrier = 1;
            ++elided;
            dirty_writes.insert(dirty_writes.end(), cur.writes.begin(), cur.writes.end());
            active_reads.insert(active_reads.end(), cur.reads.begin(), cur.reads.end());
        }
    }
    steps[end - 1].no_barrier = 0;

    if (be_log_enabled()) {
        static std::set<std::pair<size_t, size_t>> seen;
        const size_t n = end - first;
        if (seen.insert({n, elided}).second)
            fprintf(stderr, "AGX barrier-elide: elided %zu / %zu (%.1f%%) in %zu-step chunk\n",
                    elided, n - 1, 100.0 * double(elided) / double(n - 1), n);
    }
}
