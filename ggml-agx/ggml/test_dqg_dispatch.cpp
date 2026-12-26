// SPDX-License-Identifier: MIT
// Offline check of the GGML_AGX_DEQUANT_GEMM dispatch (BA_G13). The real Plan::node plans dense
// matmuls on a mock device. What a plan must be is written here from the description of the setting
// (dqg-plan.h, whose parser test_dqg checks), not taken from the backend:
//   - unset, 0 or not understood: no plan has a dqg kernel and the device is asked for no memory;
//   - otherwise the whole passes (32 or 16 columns, by the setting's tile) of a product the setting
//     takes are the dispatches of
//     dqg_plan::plan(), in order, bound to the weights, to the first column of the activations and of
//     the results, and to the scratch, each inside what it is bound to; every other product has
//     none; the columns left over go to other kernels, and every column is computed exactly once;
//   - a setting without `all` takes a product only where the shape gate lets it (Q4_K at least as
//     tall as wide; Q8_0 of 6144 rows or more, with rows no longer than 6656, in whole chunks of 128
//     columns), and the dense products of Muse go where the timings of an M1 Pro put them, the
//     table below; with `all` every product that fits is taken;
//   - the scratch is one allocation of the size the setting gives, in the first gap of the device's
//     address space that holds it, and every plan names it at that address: a product planned again
//     gives the same steps (what the graph cache and a saved plan rely on), and tensors that moved
//     change the other addresses only;
//   - a device that cannot allocate the scratch is asked once, and every product keeps the kernels it
//     had; so does every product where the pack lacks the kernels of the setting's tile, and then
//     the device is not asked at all;
//   - under barrier elision every dqg step, and the step before the first of them, keeps its barrier;
//   - a product that asks for FP32 operands is not taken, nor is MUL_MAT_ID;
//   - with GGML_AGX_FAST_PREFILL's "gu", a gate + up + SwiGLU graph is fused exactly where the setting
//     does not take the two products, and where it does they are its dispatches one by one.
// Small products then run as planned, in memory laid out as the backend addressed it: the dqg steps
// in the CPU lane emulator with the bindings, push constants and grid of the steps, the scratch
// poisoned before every store and the workgroups in a random order. Every result of the columns
// taken must be the model sum of dqg_check.h bit for bit and close to the double-precision product.
//
//   GGML_AGX_DEQUANT_GEMM=<value> [GGML_AGX_FAST_PREFILL=<value>]
//       test_dqg_dispatch [PACK] [--trace | --plans] [--other-chip]
// With a pack the mock device offers that pack's kernels, otherwise the names this test needs.
// --trace prints every plan in a line. --plans prints every dispatch of every plan in the form
// bench_dequant_gemm --plans prints its own, to compare the two, and stops after the plans.
// The mock chip is an M1 Pro. With --other-chip it is one of the opt-in chips that load the same
// pack: whatever the two settings are, the plans must be those of both unset.
#include "dqg_check.h"

// The plugin's entry point is not built here, so nothing uses it.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#include "backend.cpp"
#pragma GCC diagnostic pop
#include <fstream>

namespace {
// Every request of the planner for device memory, and the host memory behind the one that was met.
struct Allocation {
    u64 va;
    size_t bytes;
};
std::vector<Allocation> allocations;
std::vector<uint8_t> scratch_memory;
bool allocation_fails = false;
bool other_chip = false;

[[noreturn]] int reached(const char *function)
{
    printf("the planner called %s\n", function);
    exit(1);
}
} // namespace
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
int ba_prepare_scratch(ba_device *) { reached("ba_prepare_scratch"); }
int ba_free(ba_device *, void *, uint64_t, size_t, uint32_t) { reached("ba_free"); }
int ba_drain(ba_device *) { reached("ba_drain"); }
int ba_queue_many(ba_device *, const ba_span *, unsigned) { reached("ba_queue_many"); }
// Planning asks the device for one thing only: the scratch of the decode-once kernels.
void *ba_alloc(ba_device *, uint64_t va, size_t bytes, uint32_t *handle)
{
    allocations.push_back({va, bytes});
    if (allocation_fails)
        return nullptr;
    if (!scratch_memory.empty())
        reached("ba_alloc for a second scratch");
    scratch_memory.assign(bytes, 0);
    *handle = 1;
    return scratch_memory.data();
}
}

namespace {
using dqg_plan::Options;
using mmr_check::Matrix;

// The address space of the mock device as allocate() would have recorded it: the buffer every tensor
// of this test lives in, a gap of 4 MiB, another buffer, and nothing after that.
constexpr u64 va_base = BA_BUFFERS_VA;
constexpr u64 arena_bytes = 8ull << 30, gap_bytes = 4ull << 20, other_bytes = 64ull << 20;

// On another chip the variables change nothing: what is expected is what is expected without them.
// First asked after the arguments were read.
const Options &setting()
{
    static const Options o = [] {
        Options parsed;
        if (!other_chip)
            dqg_plan::parse(getenv("GGML_AGX_DEQUANT_GEMM"), parsed);
        return parsed;
    }();
    return o;
}
// Where the scratch must be: the first gap that holds it, whole pages of it.
size_t scratch_size()
{
    return (setting().scratch + PAGE_BYTES - 1) & ~size_t(PAGE_BYTES - 1);
}
u64 scratch_va()
{
    return va_base + arena_bytes + (scratch_size() <= gap_bytes ? 0 : gap_bytes + other_bytes);
}

// What this test needs to know of GGML_AGX_FAST_PREFILL: whether it fuses gate, up and SwiGLU.
struct FastPrefill {
    bool on = false, gu = false, simple = true; // simple: no option that picks kernels by hand
    u32 min_cols = 2;
};
FastPrefill fast_prefill()
{
    FastPrefill f;
    const char *e = getenv("GGML_AGX_FAST_PREFILL");
    if (!e || !*e || !strcmp(e, "0") || other_chip)
        return f;
    f.on = true;
    std::string rest = e;
    while (!rest.empty()) {
        const size_t comma = rest.find(',');
        const std::string option = rest.substr(0, comma);
        rest = comma == std::string::npos ? "" : rest.substr(comma + 1);
        if (option == "gu")
            f.gu = true;
        else if (option.compare(0, 4, "min=") == 0)
            f.min_cols = std::max(2, atoi(option.c_str() + 4));
        else if (option != "1")
            f.simple = false;
    }
    return f;
}

int fmt_of(ggml_type type)
{
    return type == GGML_TYPE_Q4_K ? dqg_plan::Q4_K : type == GGML_TYPE_Q8_0 ? dqg_plan::Q8_0 : 0;
}

struct Product {
    ggml_type type;
    u32 k, n, tokens;
    size_t weight_bytes() const { return ggml_row_size(type, k) * n; }
    size_t x_bytes() const { return size_t(tokens) * k * 4; }
    size_t y_bytes() const { return size_t(tokens) * n * 4; }
    // Offsets of the three tensors in one buffer.
    size_t x_at() const { return (weight_bytes() + 255) & ~size_t(255); }
    size_t y_at() const { return x_at() + ((x_bytes() + 255) & ~size_t(255)); }
    size_t bytes() const { return y_at() + y_bytes(); }
};

std::map<const ba_kernel *, const char *> &kernel_names()
{
    static std::map<const ba_kernel *, const char *> names;
    return names;
}
const char *name_of(const Device &d, const ba_kernel *kernel)
{
    auto &names = kernel_names();
    auto it = names.find(kernel);
    if (it != names.end())
        return it->second;
    for (const auto &entry : d.shaders)
        if (&entry.second == kernel)
            return names[kernel] = entry.first.c_str();
    return "?";
}
bool starts(const char *name, const char *prefix)
{
    return !strncmp(name, prefix, strlen(prefix));
}

// The kernels of the setting's mode are in the pack.
bool has_kernels(const Device &d, int fmt)
{
    const bool q4k = fmt == dqg_plan::Q4_K, wide = dqg_plan::tile(setting()) == 32;
    const auto has = [&](const char *name) { return d.shaders.count(name) != 0; };
    if (!setting().slab)
        return has("dqg_xh") && has(q4k ? (wide ? "dqg_q4k_32x32" : "dqg_q4k_32x16")
                                        : (wide ? "dqg_q8_32x32" : "dqg_q8_32x16"));
    if (!has(q4k ? "dqg_q4k_slab" : "dqg_q8_slab"))
        return false;
    return setting().x32 ? has("dqg_gemm_x32_32x32")
                         : has("dqg_xh") && has(wide ? "dqg_gemm_32x32" : "dqg_gemm_32x16");
}
// The shape gate, as the description of the setting has it: a Q4_K matrix at least as tall as it is wide,
// from 64 columns; a Q8_0 matrix of 6144 rows or more with rows no longer than 6656, where the passes of
// 32 columns are whole chunks of 128 (128 to 159 columns, 256 to 287, ...).
bool gate_lets(const Product &p)
{
    if (p.type == GGML_TYPE_Q4_K)
        return p.n >= p.k && p.tokens >= 64;
    return p.type == GGML_TYPE_Q8_0 && p.n >= 6144 && p.k <= 6656 && p.tokens >= 128 && p.tokens / 32 % 4 == 0;
}
// The setting takes the product. half: its FP32 operands may be rounded to FP16.
bool takes(const Device &d, const Product &p, bool half)
{
    const Options &o = setting();
    const int fmt = fmt_of(p.type);
    return o.on && fmt && (fmt == dqg_plan::Q4_K ? o.q4k : o.q8) && half &&
           p.tokens >= std::max(o.min_cols, dqg_plan::tile(o)) &&
           p.n >= o.min_rows && p.k % 256 == 0 && p.n % 32 == 0 && p.weight_bytes() >= (1u << 20) &&
           p.weight_bytes() <= UINT32_MAX && uint64_t(p.n) * p.tokens <= UINT32_MAX && has_kernels(d, fmt) &&
           (o.all || gate_lets(p));
}

// The dense products of Muse and a 6144-row Q8_0 matrix at the widths bench_dequant_gemm timed them on an
// M1 Pro: time of the plan of GGML_AGX_FAST_PREFILL=1 over that of the 32x32 fused kernels. A setting that
// asks the gate must take exactly the cells marked: none that was slower, and a Q8_0 batch only where it is
// whole chunks of 128 columns (which leaves the 1.06 of one shape at 64 columns, where the other lost).
struct Measured {
    ggml_type type;
    u32 k, n;
    double speedup[4];
    bool taken[4];
};
const u32 measured_widths[4] = {64, 128, 184, 512};
const Measured measured[] = {
    {GGML_TYPE_Q4_K, 6656, 19968, {1.11, 1.20, 1.11, 1.20}, {true, true, true, true}},
    {GGML_TYPE_Q4_K, 19968, 6656, {1.06, 0.76, 1.06, 0.97}, {false, false, false, false}},
    {GGML_TYPE_Q8_0, 4096, 6656, {1.06, 1.11, 0.99, 1.08}, {false, true, false, true}},
    {GGML_TYPE_Q8_0, 6656, 6144, {0.95, 1.07, 0.96, 1.06}, {false, true, false, true}},
    {GGML_TYPE_Q8_0, 6656, 4096, {0.78, 0.81, 0.75, 0.79}, {false, false, false, false}},
};

struct Planned {
    std::vector<Step> steps;         // of this product
    std::vector<const char *> names;
    dqg_plan::Plan dqg;              // what the first steps are; no launches: the product is not taken
    u32 taken = 0;                   // the columns of those
    std::vector<u32> first, cols;    // input columns of every step after them
    std::string line;
};

// The steps [begin, end) are one product: weights at w, the first column of the activations at x and
// of the results at y. scratch: the device has one.
Planned check_steps(const Device &d, const Product &p, const std::vector<Step> &steps, size_t begin, size_t end,
                    u64 w, u64 x, u64 y, bool half, bool scratch)
{
    const Options &o = setting();
    const int fmt = fmt_of(p.type);
    Planned out;
    out.steps.assign(steps.begin() + begin, steps.begin() + end);
    for (const Step &step : out.steps)
        out.names.push_back(name_of(d, step.kernel));
    if (scratch && takes(d, p, half))
        out.dqg = dqg_plan::plan({fmt, p.k, p.n, p.tokens, p.weight_bytes()}, o, command_budget);
    const size_t launches = out.dqg.launches.size();
    if (launches) {
        out.taken = out.dqg.cols;
        MMR_CHECK(out.taken == p.tokens - p.tokens % dqg_plan::tile(o) && out.dqg.scratch <= o.scratch);
        MMR_CHECK(out.steps.size() >= launches);
        out.line = "dqg " + out.dqg.text;
    }
    const u64 bases[] = {0, w, x, y, scratch_va()};
    const uint64_t extents[] = {0, p.weight_bytes(), p.x_bytes(), p.y_bytes(), o.scratch};
    for (size_t i = 0; i < launches; ++i) {
        const Step &step = out.steps[i];
        const dqg_plan::Launch &l = out.dqg.launches[i];
        MMR_CHECK(!strcmp(out.names[i], dqg_plan::name(l.kernel, fmt, l.tile)));
        ba_args want{};
        for (int b = 0; b < 4; ++b) {
            const dqg_plan::Binding &bound = l.buffers[b];
            if (bound.base == dqg_plan::NONE)
                continue;
            MMR_CHECK(bound.size && bound.offset % 16 == 0 && bound.offset + bound.size <= extents[bound.base]);
            want.buffers[b] = bases[bound.base] + bound.offset;
        }
        memcpy(want.push, &l.push, sizeof l.push);
        memcpy(want.groups, l.groups, sizeof want.groups);
        MMR_CHECK(!memcmp(&step.args, &want, sizeof want));
        MMR_CHECK(step.work == l.work && step.work <= command_budget && !step.no_barrier);
    }
    // The rest: every column the launches left, once, by other kernels.
    std::vector<u32> seen(p.tokens, 0);
    for (u32 c = 0; c < out.taken; ++c)
        seen[c] = 1;
    std::string last;
    u32 last_cols = 0;
    for (size_t i = launches; i < out.steps.size(); ++i) {
        const char *name = out.names[i];
        const ba_args &a = out.steps[i].args;
        MMR_CHECK(!starts(name, "dqg_"));
        MMR_CHECK(a.buffers[0] == w && a.buffers[1] >= x && (a.buffers[1] - x) % (size_t(p.k) * 4) == 0);
        const u32 first = u32((a.buffers[1] - x) / (size_t(p.k) * 4));
        u32 cols;
        if (starts(name, "mmr_"))
            cols = a.push[2];
        else if (starts(name, "mm_") || starts(name, "dense_"))
            cols = a.push[1];
        else if (starts(name, "tile_"))
            cols = a.groups[1] * 4;
        else if (!strcmp(name, "mv_q4_k") || !strcmp(name, "mv_q8_0") || !strcmp(name, "mv_q4_0") ||
                 !strcmp(name, "mv_q6_k") || !strcmp(name, "mv_f32"))
            cols = a.groups[1];
        else {
            // A kernel made for one exact batch: never for what the decode-once kernels left.
            MMR_CHECK(!out.taken);
            cols = p.tokens;
        }
        MMR_CHECK(first >= out.taken && first + cols <= p.tokens && a.buffers[2] == y + size_t(first) * p.n * 4);
        for (u32 c = first; c < first + cols; ++c)
            ++seen[c];
        out.first.push_back(first);
        out.cols.push_back(cols);
        if (name == last) {
            out.line.erase(out.line.rfind('['));
            last_cols += cols;
        } else {
            out.line += out.line.empty() ? "" : " + ";
            out.line += name;
            last = name;
            last_cols = cols;
        }
        out.line += "[" + std::to_string(last_cols) + "]";
    }
    for (u32 c = 0; c < p.tokens; ++c)
        MMR_CHECK(seen[c] == 1);
    return out;
}

// One dispatch as bench_dequant_gemm --plans prints its own: the kernel, each buffer as an offset into
// the weights (w), the activations (x), the results (y) or the scratch (s), the push words up to the
// last one that is not zero, the grid and the work counted against the budget of a submission.
void print_step(const char *name, const Step &step, const Product &p)
{
    const ba_args &a = step.args;
    const u64 starts[] = {0, p.x_at(), p.y_at(), scratch_va() - va_base};
    printf("  %s", name);
    for (int b = 0; b < 5; ++b) {
        const u64 at = a.buffers[b] - va_base;
        int region = 3;
        while (region && at < starts[region])
            --region;
        if (!a.buffers[b])
            printf(" -");
        else
            printf(" %c+%llu", "wxys"[region], (unsigned long long)(at - starts[region]));
    }
    int last_word = 31;
    while (last_word > 0 && !a.push[last_word])
        --last_word;
    printf(" push");
    for (int word = 0; word <= last_word; ++word)
        printf("%c%x", word ? ',' : '=', a.push[word]);
    printf(" groups=%u,%u,%u work=%zu\n", a.groups[0], a.groups[1], a.groups[2], step.work);
}

// Plan y = w x with the three tensors `shift` bytes into the buffer that `base` is, and check the plan.
// f32: the product asks for FP32 operands. trace: 1 prints the plan in a line, 2 every dispatch.
Planned plan(const std::shared_ptr<Device> &d, ggml_context *ctx, const Product &p, void *base, size_t shift, bool f32,
             bool scratch, int trace)
{
    char what[128];
    snprintf(what, sizeof what, "%s k=%u n=%u tokens=%u%s%s", ggml_type_name(p.type), p.k, p.n, p.tokens,
             f32 ? " (FP32 operands)" : "", shift ? " (moved)" : "");
    mmr_check::checking() = what;
    Buffer storage{d, va_base, base, 0};
    ggml_backend_buffer buffer{};
    buffer.buft = &buft;
    buffer.context = &storage;
    buffer.size = shift + p.bytes();
    MMR_CHECK(buffer.size <= arena_bytes);
    ggml_tensor *w = ggml_new_tensor_2d(ctx, p.type, p.k, p.n);
    ggml_tensor *x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, p.k, p.tokens);
    ggml_tensor *y = ggml_mul_mat(ctx, w, x);
    if (f32)
        MMR_CHECK(ggml_prec_set_src(y, GGML_PREC_F32, 1));
    // The product is one the backend takes, as it tells ggml before any buffer exists.
    MMR_CHECK(Plan{}.node(y));
    const size_t at[] = {shift, shift + p.x_at(), shift + p.y_at()};
    ggml_tensor *const tensors[] = {w, x, y};
    for (int i = 0; i < 3; ++i) {
        tensors[i]->buffer = &buffer;
        tensors[i]->data = static_cast<char *>(base) + at[i];
    }
    Plan planner;
    planner.dev = d.get();
    MMR_CHECK(planner.node(y));
    Planned out = check_steps(*d, p, planner.steps, 0, planner.steps.size(), va_base + at[0], va_base + at[1],
                              va_base + at[2], !f32, scratch);
    if (trace == 1)
        printf("%-5s k=%-5u n=%-6u tokens=%-4u %s\n", ggml_type_name(p.type), p.k, p.n, p.tokens, out.line.c_str());
    if (trace == 2) {
        MMR_CHECK(!shift);
        printf("plan %s %u %u %u\n", ggml_type_name(p.type), p.k, p.n, p.tokens);
        for (size_t i = 0; i < out.steps.size(); ++i)
            print_step(out.names[i], out.steps[i], p);
    }
    return out;
}

// A product by index: experts chosen per token. Never for these kernels.
void plan_id(const std::shared_ptr<Device> &d, ggml_context *ctx)
{
    mmr_check::checking() = "MUL_MAT_ID";
    const u32 k = 2048, n = 4096, experts = 4, slots = 2, tokens = 64;
    ggml_tensor *w = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, k, n, experts);
    ggml_tensor *x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, 1, tokens);
    ggml_tensor *ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, slots, tokens);
    ggml_tensor *y = ggml_mul_mat_id(ctx, w, x, ids);
    ggml_tensor *const tensors[] = {w, x, ids, y};
    Buffer storage{d, va_base, reinterpret_cast<void *>(va_base), 0};
    ggml_backend_buffer buffer{};
    buffer.buft = &buft;
    buffer.context = &storage;
    size_t at = 0;
    for (ggml_tensor *t : tensors) {
        t->buffer = &buffer;
        t->data = reinterpret_cast<char *>(va_base) + at;
        at += (ggml_nbytes(t) + 255) & ~size_t(255);
    }
    buffer.size = at;
    Plan planner;
    planner.dev = d.get();
    MMR_CHECK(planner.node(y) && !planner.steps.empty());
    for (const Step &step : planner.steps)
        MMR_CHECK(!starts(name_of(*d, step.kernel), "dqg_"));
}

// A graph of gate = Wg x, up = Wu x and SwiGLU(gate, up), as llama.cpp builds an FFN.
// gate_f32: the gate product asks for FP32 operands.
void ffn(const std::shared_ptr<Device> &d, ggml_context *ctx, ggml_type type, u32 k, u32 n, u32 tokens, bool gate_f32,
         bool trace)
{
    char what[128];
    snprintf(what, sizeof what, "gate + up + SwiGLU %s k=%u n=%u tokens=%u%s", ggml_type_name(type), k, n, tokens,
             gate_f32 ? " (gate with FP32 operands)" : "");
    mmr_check::checking() = what;
    const Product p{type, k, n, tokens};
    auto pad = [](size_t bytes) { return (bytes + 255) & ~size_t(255); };
    // Gate weights, up weights, x and the three results.
    const size_t up_at = pad(p.weight_bytes()), x_at = up_at + pad(p.weight_bytes());
    const size_t gate_at = x_at + pad(p.x_bytes()), upy_at = gate_at + pad(p.y_bytes());
    const size_t y_at = upy_at + pad(p.y_bytes()), bytes = y_at + p.y_bytes();
    void *base = reinterpret_cast<void *>(va_base);
    Buffer storage{d, va_base, base, 0};
    ggml_backend_buffer buffer{};
    buffer.buft = &buft;
    buffer.context = &storage;
    buffer.size = bytes;
    ggml_tensor *wg = ggml_new_tensor_2d(ctx, type, k, n), *wu = ggml_new_tensor_2d(ctx, type, k, n);
    ggml_tensor *x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, tokens);
    ggml_tensor *up = ggml_mul_mat(ctx, wu, x), *gate = ggml_mul_mat(ctx, wg, x);
    if (gate_f32)
        MMR_CHECK(ggml_prec_set_src(gate, GGML_PREC_F32, 1));
    ggml_tensor *y = ggml_swiglu_split(ctx, gate, up);
    ggml_cgraph *graph = ggml_new_graph_custom(ctx, 16, false);
    ggml_build_forward_expand(graph, y);
    const struct {
        ggml_tensor *t;
        size_t at;
    } placed[] = {{wg, 0}, {wu, up_at}, {x, x_at}, {gate, gate_at}, {up, upy_at}, {y, y_at}};
    for (const auto &place : placed) {
        place.t->buffer = &buffer;
        place.t->data = static_cast<char *>(base) + place.at;
    }
    int first = -1;
    for (int i = 0; i < ggml_graph_n_nodes(graph) && first < 0; ++i)
        if (ggml_graph_node(graph, i)->op == GGML_OP_MUL_MAT)
            first = i;
    MMR_CHECK(first >= 0 && ggml_graph_node(graph, first + 1)->op == GGML_OP_MUL_MAT &&
              ggml_graph_node(graph, first + 2) == y);
    Plan planner;
    planner.dev = d.get();
    int j = first;
    const bool took = mmr_gate_up_glu(planner, graph, j);
    // The setting takes both products: then they are not fused, and nothing was planned yet.
    const auto mine = [&](bool half) {
        return takes(*d, p, half) &&
               !dqg_plan::plan({fmt_of(type), k, n, tokens, p.weight_bytes()}, setting(), command_budget).launches.empty();
    };
    const bool both = mine(!gate_f32) && mine(true);
    const FastPrefill fp = fast_prefill();
    if (both)
        MMR_CHECK(!took && j == first && planner.steps.empty());
    else if (fp.simple)
        // A Q4_K FFN of this size is fused wherever "gu" is set (test_mmr_dispatch has the other cases).
        MMR_CHECK(took == (fp.on && fp.gu && tokens >= fp.min_cols));
    if (took) {
        MMR_CHECK(j == first + 2 && !planner.steps.empty());
        for (const Step &step : planner.steps)
            MMR_CHECK(starts(name_of(*d, step.kernel), "mmr_"));
        if (trace)
            printf("%-5s k=%-5u n=%-6u tokens=%-4u gate + up + SwiGLU fused by GGML_AGX_FAST_PREFILL\n",
                   ggml_type_name(type), k, n, tokens);
        return;
    }
    // The two products one by one.
    for (int i = first; i < first + 2; ++i) {
        const ggml_tensor *t = ggml_graph_node(graph, i);
        const size_t begin = planner.steps.size();
        MMR_CHECK(planner.node(t));
        const bool is_gate = t == gate;
        const Planned out = check_steps(*d, p, planner.steps, begin, planner.steps.size(),
                                        va_base + (is_gate ? 0 : up_at), va_base + x_at,
                                        va_base + (is_gate ? gate_at : upy_at), !(is_gate && gate_f32), true);
        if (trace)
            printf("%-5s k=%-5u n=%-6u tokens=%-4u %s: %s\n", ggml_type_name(type), k, n, tokens,
                   is_gate ? "gate" : "up", out.line.c_str());
    }
}

// Three matmuls in a row around one the setting takes, planned and given footprints as compute() does:
// what barrier elision may and may not remove.
void barriers(const std::shared_ptr<Device> &d, ggml_context *ctx, bool mock)
{
    mmr_check::checking() = "barrier elision";
    // Whole groups of 32 columns, so that every product but the one under test is one step.
    const u32 tokens = (std::max(setting().min_cols, 32u) + 31) / 32 * 32, k = 512;
    const u32 n = std::max(4096u, (setting().min_rows + 63) / 64 * 64);
    const Product p{GGML_TYPE_Q4_K, k, n, tokens};
    // g = W0 x and h = W1 x are independent: one step each, and no barrier is needed between them.
    // y = W h is the product under test, z = W3 y reads its results.
    ggml_tensor *x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, tokens);
    ggml_tensor *w0 = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, k, 512), *w1 = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, k, 512);
    ggml_tensor *w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, k, n);
    ggml_tensor *w3 = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, n, 64);
    ggml_tensor *g = ggml_mul_mat(ctx, w0, x), *h = ggml_mul_mat(ctx, w1, x);
    ggml_tensor *y = ggml_mul_mat(ctx, w, h), *z = ggml_mul_mat(ctx, w3, y);
    ggml_cgraph *graph = ggml_new_graph_custom(ctx, 16, false);
    ggml_build_forward_expand(graph, g);
    ggml_build_forward_expand(graph, z);
    Buffer storage{d, va_base, reinterpret_cast<void *>(va_base), 0};
    ggml_backend_buffer buffer{};
    buffer.buft = &buft;
    buffer.context = &storage;
    size_t at = 0;
    for (ggml_tensor *t : {x, w0, w1, w, w3, g, h, y, z}) {
        t->buffer = &buffer;
        t->data = reinterpret_cast<char *>(va_base) + at;
        at += (ggml_nbytes(t) + 255) & ~size_t(255);
    }
    buffer.size = at;
    Plan planner;
    planner.dev = d.get();
    std::vector<BeFootprint> footprints;
    size_t first_of_y = 0, after_y = 0;
    for (int j = 0; j < ggml_graph_n_nodes(graph); ++j) {
        const ggml_tensor *t = ggml_graph_node(graph, j);
        const size_t begin = planner.steps.size();
        MMR_CHECK(planner.node(t));
        be_record_footprint(planner, footprints, graph, j, j, begin, planner.steps.size());
        if (t == y) {
            first_of_y = begin;
            after_y = planner.steps.size();
        }
    }
    MMR_CHECK(footprints.size() == planner.steps.size() && first_of_y >= 2 && after_y < planner.steps.size());
    be_apply_chunk(planner.steps.data(), footprints.data(), 0, planner.steps.size());
    const bool taken = takes(*d, p, true);
    size_t kept = 0;
    for (size_t i = first_of_y; i < after_y; ++i) {
        const bool mine = starts(name_of(*d, planner.steps[i].kernel), "dqg_");
        MMR_CHECK(taken || !mine);
        if (mine) {
            MMR_CHECK(!planner.steps[i].no_barrier);
            ++kept;
        }
    }
    MMR_CHECK(taken == (kept != 0));
    if (taken)
        MMR_CHECK(kept >= 2 && !planner.steps[first_of_y - 1].no_barrier);
    // The pass does remove barriers here: the two independent products at the start share one.
    const bool elided = planner.steps[0].no_barrier;
    if (mock)
        MMR_CHECK(elided);
    printf("barrier elision: %zu dqg steps keep their barriers, as does the step before them%s\n", kept,
           elided ? "; the barrier between two independent products is elided" : "");
}

// The double-precision products of every row of w with `tokens` columns of x.
std::vector<double> products(const Matrix &w, const std::vector<float> &x, u32 tokens)
{
    std::vector<double> exact(size_t(tokens) * w.n), row(w.k);
    for (u32 r = 0; r < w.n; ++r) {
        mmr_check::dequantize(w, r, row.data(), nullptr);
        for (u32 c = 0; c < tokens; ++c) {
            double sum = 0;
            for (u32 i = 0; i < w.k; ++i)
                sum += row[i] * x[size_t(c) * w.k + i];
            exact[size_t(c) * w.n + r] = sum;
        }
    }
    return exact;
}

// Run a small product as planned.
bool compute(const std::shared_ptr<Device> &d, ggml_context *ctx, const Product &p, uint64_t seed)
{
    const int fmt = fmt_of(p.type);
    const Matrix w = dqg_check::synthetic(fmt, p.k, p.n);
    MMR_CHECK(w.data.size() == p.weight_bytes());
    const std::vector<float> x = mmr_check::activations(p.tokens, p.k);
    std::vector<uint8_t> arena(p.bytes());
    memcpy(arena.data(), w.data.data(), w.data.size());
    memcpy(arena.data() + p.x_at(), x.data(), x.size() * 4);
    float *y = reinterpret_cast<float *>(arena.data() + p.y_at());
    std::fill(y, y + size_t(p.tokens) * p.n, std::numeric_limits<float>::quiet_NaN());
    std::vector<uint16_t> written(size_t(p.tokens) * p.n, 0);
    const Planned planned = plan(d, ctx, p, arena.data(), 0, false, true, false);
    const size_t launches = planned.dqg.launches.size();
    if (!launches) {
        printf("%-5s k=%-4u n=%-5u tokens=%-3u %s: not taken by this setting\n", ggml_type_name(p.type), p.k, p.n,
               p.tokens, planned.line.c_str());
        return true;
    }
    MMR_CHECK(scratch_memory.size() == scratch_size());
    dqg_check::Memory m;
    m.weights = arena.data(), m.weight_bytes = p.weight_bytes();
    m.x = reinterpret_cast<const float *>(arena.data() + p.x_at()), m.x_bytes = p.x_bytes();
    m.y = y, m.y_bytes = p.y_bytes();
    m.written = written.data();
    m.scratch = scratch_memory.data(), m.scratch_bytes = scratch_memory.size();
    m.poison = true;
    m.shuffle = seed;
    // Where an address of a step lies: in one of the three tensors, or in the scratch.
    const auto bound = [&](u64 va, uint64_t size) {
        dqg_plan::Binding b;
        b.size = size;
        if (va >= scratch_va() && va < scratch_va() + scratch_size())
            b.base = dqg_plan::SCRATCH, b.offset = va - scratch_va();
        else if (va >= va_base + p.y_at())
            b.base = dqg_plan::OUTPUT, b.offset = va - va_base - p.y_at();
        else if (va >= va_base + p.x_at())
            b.base = dqg_plan::INPUT, b.offset = va - va_base - p.x_at();
        else
            b.base = dqg_plan::WEIGHTS, b.offset = va - va_base;
        return b;
    };
    for (size_t i = 0; i < launches; ++i) {
        // The dispatch as the step has it; only how far a binding reaches is the plan's.
        const ba_args &a = planned.steps[i].args;
        const dqg_check::Named *kernel = dqg_check::find_kernel(planned.names[i]);
        MMR_CHECK(kernel && (!kernel->fmt || kernel->fmt == fmt));
        dqg_plan::Launch l;
        l.kernel = kernel->kind;
        l.tile = kernel->tile;
        for (int b = 0; b < 4; ++b)
            if (a.buffers[b])
                l.buffers[b] = bound(a.buffers[b], planned.dqg.launches[i].buffers[b].size);
        memcpy(&l.push, a.push, sizeof l.push);
        memcpy(l.groups, a.groups, sizeof l.groups);
        dqg_check::emulate(l, fmt, m);
    }
    // Any other step as the exact product.
    const std::vector<double> exact = products(w, x, p.tokens);
    for (size_t i = launches; i < planned.steps.size(); ++i) {
        const size_t out = size_t(planned.first[i - launches]) * p.n, count = size_t(planned.cols[i - launches]) * p.n;
        for (size_t e = out; e < out + count; ++e) {
            y[e] = float(exact[e]);
            ++written[e];
        }
    }
    // The model sum, from FP16 numbers made here.
    const std::vector<uint16_t> w16 = dqg_check::weights16(w), x16 = dqg_check::halves(x);
    mmr_check::Error error;
    size_t different = 0;
    bool ok = true;
    for (u32 c = 0; c < p.tokens; ++c)
        for (u32 r = 0; r < p.n; ++r) {
            const size_t e = size_t(c) * p.n + r;
            if (c >= planned.taken) {
                ok = ok && written[e] == 1 && y[e] == float(exact[e]);
                continue;
            }
            const float want = dqg_check::model_dot(&w16[size_t(r) * p.k], &x16[size_t(c) * p.k], p.k);
            different += memcmp(&want, &y[e], 4) != 0;
            ok = ok && written[e] != 0;
            error.add(y[e], exact[e]);
        }
    ok = ok && !different && !error.bad && error.rel() <= 2e-3;
    printf("%-5s k=%-4u n=%-5u tokens=%-3u %s\n      %zu steps, %zu results emulated: %zu differ from the model sum, "
           "rel L2 to the exact product %.2e: %s\n",
           ggml_type_name(p.type), p.k, p.n, p.tokens, planned.line.c_str(), planned.steps.size(), error.outputs,
           different, error.rel(), ok ? "PASS" : "FAIL");
    return ok;
}
} // namespace

int main(int argc, char **argv)
{
    const char *pack = nullptr;
    int trace_plans = 0;
    for (int i = 1; i < argc; ++i)
        if (!strcmp(argv[i], "--trace"))
            trace_plans = 1;
        else if (!strcmp(argv[i], "--plans"))
            trace_plans = 2;
        else if (!strcmp(argv[i], "--other-chip"))
            other_chip = chip_refuses_experiments = true; // what Device::init() records on such a chip
        else
            pack = argv[i];
    auto d = std::make_shared<Device>();
    if (pack) {
        std::ifstream file(pack, std::ios::binary);
        char key[32];
        while (file.read(key, sizeof key)) {
            ba_kernel &kernel = d->shaders[key];
            file.read(reinterpret_cast<char *>(&kernel), sizeof kernel);
            MMR_CHECK(file && kernel.magic == BA_MAGIC);
            file.seekg(kernel.code_size, std::ios::cur);
        }
        MMR_CHECK(!d->shaders.empty());
    } else {
        for (const mmr_check::Kernel &kn : mmr_check::kernels)
            d->shaders[kn.name].magic = BA_MAGIC;
        for (const dqg_check::Named &kn : dqg_check::kernels)
            d->shaders[kn.name].magic = BA_MAGIC;
        for (const char *name : {"mm_q4_k", "mm_q8_0", "mm_q6_k", "dense_q8_0", "dense_f32", "tile_q4_k", "tile_q8_0", "tile_q6_k",
                                 "tile_f32", "mv_q4_k", "mv_q8_0", "mv_q4_0", "mv_q6_k", "mv_f32", "mv_q8_0_c2",
                                 "mv_q8_0_c3", "mv_q8_0_tile4_4", "mv_q8_0_tile4_2", "id_q8_0"})
            d->shaders[name].magic = BA_MAGIC;
    }
    d->ranges.emplace(va_base, arena_bytes);
    d->ranges.emplace(va_base + arena_bytes + gap_bytes, other_bytes);
    // The run on another chip is about a setting that asks for the kernels and does not get them.
    mmr_check::checking() = "--other-chip goes with GGML_AGX_DEQUANT_GEMM set";
    MMR_CHECK(!other_chip || dqg_cfg().on);
    const Options &o = setting();
    ggml_context *ctx = ggml_init({256u << 20, nullptr, true});
    void *const nowhere = reinterpret_cast<void *>(va_base); // only the plans are checked

    // Shapes of Muse on one Mac and split over two, with Q4_K and with Q8_0 weights, and shapes the
    // kernels may not take: too few rows, rows that are not whole strips of 32, a K that is not whole
    // blocks of 256, a matrix below the size floor, and other formats.
    struct Shape {
        ggml_type type;
        u32 k, n;
    };
    const Shape shapes[] = {
        {GGML_TYPE_Q4_K, 6656, 19968}, {GGML_TYPE_Q4_K, 19968, 6656}, {GGML_TYPE_Q4_K, 6656, 9984},
        {GGML_TYPE_Q4_K, 9984, 6656},  {GGML_TYPE_Q8_0, 6656, 4096},  {GGML_TYPE_Q8_0, 4096, 6656},
        {GGML_TYPE_Q8_0, 6656, 6144},  {GGML_TYPE_Q8_0, 2048, 6656},  {GGML_TYPE_Q8_0, 6656, 19968},
        {GGML_TYPE_Q8_0, 19968, 6656}, {GGML_TYPE_Q8_0, 6656, 202048}, {GGML_TYPE_Q8_0, 6656, 256},
        {GGML_TYPE_Q8_0, 6656, 2048},  {GGML_TYPE_Q4_K, 6656, 4112},  {GGML_TYPE_Q4_K, 6656, 4104},
        {GGML_TYPE_Q8_0, 6688, 4096},  {GGML_TYPE_Q8_0, 608, 4096},   {GGML_TYPE_Q4_K, 512, 64},
        {GGML_TYPE_Q4_K, 256, 4096},   {GGML_TYPE_Q4_K, 512, 4096},   {GGML_TYPE_F32, 6656, 4096},
        {GGML_TYPE_Q4_0, 6656, 19968}, {GGML_TYPE_Q6_K, 6656, 4096},
    };
    const u32 counts[] = {2, 4, 16, 31, 32, 33, 63, 64, 65, 95, 96, 100, 127, 128, 146, 184, 199, 256, 512, 1024, 2048};
    size_t plans = 0, taken = 0, columns = 0, launches = 0;
    for (const Shape &shape : shapes)
        for (u32 tokens : counts) {
            const Product p{shape.type, shape.k, shape.n, tokens};
            if (uint64_t(p.n) * tokens > UINT32_MAX)
                continue; // more results than a tensor of this backend holds
            const Planned out = plan(d, ctx, p, nowhere, 0, false, true, trace_plans);
            ++plans;
            taken += out.taken != 0;
            columns += out.taken;
            launches += out.dqg.launches.size();
            // Planned again, a product gives the same steps; moved, the same again but for where
            // its tensors are (plan() checks them against the new addresses).
            if (tokens == 128 || tokens == 184) {
                const Planned twice = plan(d, ctx, p, nowhere, 0, false, true, 0);
                MMR_CHECK(twice.steps == out.steps);
                const Planned moved = plan(d, ctx, p, nowhere, size_t(256) << 20, false, true, 0);
                MMR_CHECK(moved.steps.size() == out.steps.size());
                // A product that asks for FP32 operands keeps the kernels it had.
                MMR_CHECK(!plan(d, ctx, p, nowhere, 0, true, true, 0).taken);
            }
        }
    plan_id(d, ctx);
    // One scratch, where the first plan that needed it found room, and none where nothing was taken.
    mmr_check::checking() = "the scratch";
    if (taken) {
        MMR_CHECK(allocations.size() == 1 && allocations[0].va == scratch_va() && allocations[0].bytes == scratch_size());
        MMR_CHECK(d->ranges.count(scratch_va()) && d->ranges[scratch_va()] == scratch_size() && d->ranges.size() == 3);
    } else
        MMR_CHECK(allocations.empty() && d->ranges.size() == 2);
    printf("%zu plans: every column computed once; %zu have dqg dispatches (%zu in all, for %zu columns)%s\n", plans,
           taken, launches, columns,
           other_chip ? ", as on every chip other than M1 Pro"
           : !o.on ? ", as GGML_AGX_DEQUANT_GEMM is off" : taken ? ", the dispatches of dqg-plan.h" : "");
    if (taken)
        printf("scratch: one allocation of %zu bytes at +0x%llx, the same in every plan\n", scratch_size(),
               (unsigned long long)(scratch_va() - va_base));
    if (trace_plans == 2)
        return 0;

    // The measured products: where the setting leaves rows, columns and formats alone, the gate routes
    // them as they were timed, and `all` takes every one of them.
    if (o.on && o.min_cols <= 64 && o.min_rows <= 4096 && o.q4k && o.q8) {
        size_t cells = 0, routed = 0;
        for (const Measured &m : measured) {
            std::string line;
            for (int i = 0; i < 4; ++i) {
                const Product p{m.type, m.k, m.n, measured_widths[i]};
                char what[96];
                snprintf(what, sizeof what, "the route of %s k=%u n=%u tokens=%u", ggml_type_name(p.type), p.k, p.n, p.tokens);
                const Planned out = plan(d, ctx, p, nowhere, 0, false, true, 0);
                mmr_check::checking() = what;
                const bool want = o.all || m.taken[i];
                MMR_CHECK((out.taken != 0) == want && (o.all || !m.taken[i] || m.speedup[i] > 1.0));
                MMR_CHECK(!out.taken || !strncmp(out.names[0], "dqg_", 4));
                ++cells;
                routed += out.taken != 0;
                char cell[48];
                snprintf(cell, sizeof cell, "  %u: %s (%.2fx)", p.tokens, out.taken ? "dqg" : "kept", m.speedup[i]);
                line += cell;
            }
            printf("%-5s k=%-5u n=%-6u%s\n", ggml_type_name(m.type), m.k, m.n, line.c_str());
        }
        printf("%zu measured products: %zu go to the decode-once kernels, %s\n", cells, routed,
               o.all ? "all of them, as the setting says" : "those that were faster on an M1 Pro and in whole chunks");
        // A Q8_0 matrix with a row longer than any that was timed (the ffn_down of a Q8_0 Muse): the
        // gate leaves it at every width, whole chunks of 128 columns among them, and `all` takes it. One
        // with the longest row that was timed and more rows than were (its ffn_gate) goes as the timed
        // ones did.
        size_t untimed = 0;
        for (u32 tokens : {64u, 128u, 184u, 256u, 512u}) {
            const std::string width = ", " + std::to_string(tokens) + " columns";
            mmr_check::checking() = "a Q8_0 matrix with a longer row than was timed" + width;
            const Planned down = plan(d, ctx, {GGML_TYPE_Q8_0, 19968, 6656, tokens}, nowhere, 0, false, true, 0);
            MMR_CHECK((down.taken != 0) == o.all);
            mmr_check::checking() = "a Q8_0 matrix with more rows than were timed" + width;
            const Planned gate = plan(d, ctx, {GGML_TYPE_Q8_0, 6656, 19968, tokens}, nowhere, 0, false, true, 0);
            MMR_CHECK((gate.taken != 0) == (o.all || tokens % 128 == 0));
            untimed += 2;
        }
        printf("%zu products of a Q8_0 Muse that were not timed: K 19968 N 6656 is %s, K 6656 N 19968 %s\n", untimed,
               o.all ? "taken" : "left at every width", o.all ? "taken" : "taken in whole chunks of 128 columns");
    }

    // The FFN of Muse as a graph, with and without the fusion of GGML_AGX_FAST_PREFILL.
    for (u32 tokens : {16u, 64u, 128u, 184u})
        for (bool gate_f32 : {false, true})
            ffn(d, ctx, GGML_TYPE_Q4_K, 6656, 19968, tokens, gate_f32, trace_plans == 1);
    puts("gate + up + SwiGLU graphs: fused by GGML_AGX_FAST_PREFILL exactly where the two products are not taken");

    barriers(d, ctx, !pack);

    // A device that cannot give the scratch: asked once, and every product keeps the kernels it had.
    if (o.on) {
        mmr_check::checking() = "a device without scratch";
        auto broke = std::make_shared<Device>();
        broke->shaders = d->shaders;
        broke->ranges = {{va_base, arena_bytes}};
        allocation_fails = true;
        const size_t before = allocations.size();
        size_t wanted = 0;
        for (const Shape &shape : shapes)
            for (u32 tokens : {128u, 184u}) {
                const Product p{shape.type, shape.k, shape.n, tokens};
                wanted += takes(*broke, p, true) &&
                          !dqg_plan::plan({fmt_of(p.type), p.k, p.n, tokens, p.weight_bytes()}, o, command_budget)
                               .launches.empty();
                MMR_CHECK(!plan(broke, ctx, p, nowhere, 0, false, false, false).taken);
            }
        MMR_CHECK(allocations.size() == before + (wanted ? 1 : 0) && broke->ranges.size() == 1);
        allocation_fails = false;
        kernel_names().clear();
        printf("a device that cannot allocate the scratch: asked %s, %zu products keep the kernels they had\n",
               wanted ? "once" : "never", wanted);
    }

    // A pack with the kernels of the other tile only: nothing is taken and the device is asked for no
    // scratch. (The kernel that reads FP32 activations has one tile.)
    if (o.on && !(o.slab && o.x32)) {
        mmr_check::checking() = "a pack without the kernels of the setting's tile";
        auto partial = std::make_shared<Device>();
        const std::string suffix = dqg_plan::tile(o) == 16 ? "_32x16" : "_32x32";
        for (const auto &entry : d->shaders) {
            const std::string &name = entry.first;
            const bool mine = !name.compare(0, 4, "dqg_") && name.size() > suffix.size() &&
                              !name.compare(name.size() - suffix.size(), suffix.size(), suffix);
            if (!mine)
                partial->shaders[name] = entry.second;
        }
        partial->ranges = {{va_base, arena_bytes}};
        const size_t before = allocations.size();
        size_t kept = 0;
        for (const Shape &shape : shapes)
            for (u32 tokens : {128u, 184u}) {
                MMR_CHECK(!plan(partial, ctx, {shape.type, shape.k, shape.n, tokens}, nowhere, 0, false, true, false).taken);
                ++kept;
            }
        MMR_CHECK(allocations.size() == before && partial->ranges.size() == 1);
        kernel_names().clear();
        printf("a pack without the kernels of the setting's tile: %zu products keep the kernels they had, the device "
               "is asked for no scratch\n", kept);
    }

    int failed = 0;
    if (o.on) {
        // Small products the setting takes when it leaves the defaults for rows and columns alone.
        mmr_check::rng.seed(20261225);
        const u32 rows = std::max(4096u, (o.min_rows + 31) / 32 * 32), least = std::max(o.min_cols, dqg_plan::tile(o));
        if (rows > 8192 || least > 256)
            puts("the setting takes no product small enough to emulate here");
        else
            // Two batches of each format that the setting takes, the second with columns left over. Where
            // the gate is asked, the Q8_0 matrix has its 6144 rows and the batches are whole chunks of 128.
            for (const Shape &shape : {Shape{GGML_TYPE_Q4_K, 512, rows},
                                       Shape{GGML_TYPE_Q8_0, 256, o.all ? rows : std::max(rows, 6144u)}}) {
                const bool chunks = !o.all && shape.type == GGML_TYPE_Q8_0;
                const u32 first = chunks ? (std::max(least, 128u) + 127) / 128 * 128 : least;
                for (u32 tokens : {first, first + (chunks ? 21u : 53u)})
                    failed += !compute(d, ctx, {shape.type, shape.k, shape.n, tokens}, 20261225 + tokens);
            }
    }
    ggml_free(ctx);
    printf("%s\n", failed ? "FAILED" : "ALL PASS");
    return failed != 0;
}
