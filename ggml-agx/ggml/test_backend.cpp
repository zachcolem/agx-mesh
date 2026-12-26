// SPDX-License-Identifier: MIT
// backend.cpp and the real runtime on a fake render node (test_backend_node.c):
// what the GPU is given for graphs that take several commands, when they
// repeat and when something in them changes, synchronous and queued, and how
// long prefill graphs are waited for. Built and run by test_backend.sh.
//
// The settings under test are read once per process, so every scenario runs
// in a child of its own: test_backend <scenario> <sync|async>.
#undef NDEBUG
#include "comm.h"
#include "ggml-alloc.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#include "ggml.h"
#include "test_backend_node.h"
#include <agx-runtime/runtime.h>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <set>
#include <string>
#include <sys/wait.h>
#include <tuple>
#include <unistd.h>
#include <vector>

extern "C" ggml_backend_reg_t ggml_backend_init(void);
extern "C" int __real_ba_record_ex(ba_device *, const ba_kernel *, const ba_args *, int);
#if defined(BA_G14X) || defined(BA_G15S)
// Every G14X and G15S chip is opt-in, and the backend then checks four kernels
// of the real pack against the CPU at startup. This pack has none of them.
extern "C" int test_validated(const ba_device *)
{
    return 0;
}
#endif

// Dispatches the backend encoded, as opposed to streams it reused. The
// refuse_in-th from now is refused, as a launch the runtime cannot encode is.
static unsigned encoded, refuse_in;
extern "C" int __wrap_ba_record_ex(ba_device *dev, const ba_kernel *k, const ba_args *a, int keep)
{
    if (refuse_in && !--refuse_in)
        return -1;
    const int rc = __real_ba_record_ex(dev, k, a, keep);
    encoded += !rc;
    return rc;
}

using Command = std::vector<node_step>;
static std::vector<Command> seen;
static std::vector<unsigned> seen_slot;
static void on_command(unsigned first_slot, const node_step *steps, unsigned count)
{
    seen.emplace_back(steps, steps + count);
    seen_slot.push_back(first_slot);
}

static const int64_t ms = 1000000;
// Each matrix is K x K floats, a quarter of the 1 MiB command budget this
// test runs with: a command holds four layers.
static const int K = 256, max_layers = 400, kv_positions = 64, wide_floats = 4096;

struct Variant {
    int layers = 10;
    int scale_at = -1;  // a scale after this layer: an operator parameter
    float scale = 0;
    int other_at = -1;  // this layer reads the other copy of its matrix: a pointer
    int kv_pos = -1;    // the result also goes to this position of a cache: an offset
    int wide = 0;       // one more operator, over this many floats: a shape
    int salt = 0;       // a scale by this at the head of every command: all of them differ
    int chain = 0;      // this many more scales after the layers, each its own dispatch
    bool operator<(const Variant &o) const
    {
        return std::tie(layers, scale_at, scale, other_at, kv_pos, wide, salt, chain) <
               std::tie(o.layers, o.scale_at, o.scale, o.other_at, o.kv_pos, o.wide, o.salt, o.chain);
    }
};

struct Run {
    ggml_status status = GGML_STATUS_FAILED;
    bool synced = false;
    unsigned encoded = 0;
    std::vector<Command> commands;
    std::vector<unsigned> slots;
    size_t steps() const
    {
        size_t n = 0;
        for (const auto &c : commands)
            n += c.size();
        return n;
    }
};

static bool same(const std::vector<Command> &a, const std::vector<Command> &b)
{
    if (a.size() != b.size())
        return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (a[i].size() != b[i].size() || memcmp(a[i].data(), b[i].data(), a[i].size() * sizeof(node_step)))
            return false;
    return true;
}

static std::string bytes(const Command &c)
{
    return std::string(reinterpret_cast<const char *>(c.data()), c.size() * sizeof(node_step));
}

struct Rig {
    ggml_backend_dev_t dev = nullptr;
    ggml_backend_t sync = nullptr, async = nullptr;
    ggml_context *wctx = nullptr;
    ggml_backend_buffer_t wbuf = nullptr;
    std::vector<ggml_tensor *> W, W2, B;
    ggml_tensor *kv = nullptr, *big = nullptr;
    ggml_gallocr_t galloc = nullptr;
    std::vector<uint8_t> mem;
    ggml_context *ctx = nullptr;
    ggml_tensor *input = nullptr;

    size_t nodes = 0;

    // Only the layers a scenario uses: the fake node keeps what the host writes.
    explicit Rig(int layers, int chain = 0) : nodes(4 * size_t(layers) + 64 + size_t(chain))
    {
        dev = ggml_backend_init()->iface.get_device(ggml_backend_init(), 0);
        unsetenv("GGML_AGX_ASYNC");
        sync = ggml_backend_dev_init(dev, nullptr);
        assert(sync);
        // Both backends share the device, as the contexts of one process do.
        setenv("GGML_AGX_ASYNC", "1", 1);
        async = ggml_backend_dev_init(dev, nullptr);
        unsetenv("GGML_AGX_ASYNC");
        assert(async);
        node_on_command(on_command);
        wctx = ggml_init({ggml_tensor_overhead() * (3 * size_t(layers) + 8), nullptr, true});
        for (int l = 0; l < layers; ++l) {
            W.push_back(ggml_new_tensor_2d(wctx, GGML_TYPE_F32, K, K));
            W2.push_back(l < 16 ? ggml_new_tensor_2d(wctx, GGML_TYPE_F32, K, K) : W.back());
            B.push_back(ggml_new_tensor_1d(wctx, GGML_TYPE_F32, K));
        }
        kv = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, K, kv_positions);
        big = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, wide_floats);
        wbuf = ggml_backend_alloc_ctx_tensors(wctx, sync);
        assert(wbuf);
        mem.resize(ggml_tensor_overhead() * nodes + ggml_graph_overhead_custom(nodes, false));
        galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(sync));
        // As llama.cpp does: room for the largest graph once, so that no
        // graph moves the compute buffer (which would drop every saved stream).
        Variant largest;
        largest.layers = layers;
        largest.scale_at = 0;
        largest.kv_pos = 0;
        largest.wide = wide_floats;
        largest.salt = 1;
        largest.chain = chain;
        assert(ggml_gallocr_reserve(galloc, build(largest)));
    }

    ggml_cgraph *build(const Variant &v)
    {
        assert(v.layers >= 1 && size_t(v.layers) <= W.size());
        if (ctx)
            ggml_free(ctx);
        ctx = ggml_init({mem.size(), mem.data(), true});
        ggml_cgraph *gf = ggml_new_graph_custom(ctx, nodes, false);
        ggml_tensor *x = input = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, K);
        ggml_set_input(x);
        for (int l = 0; l < v.layers; ++l) {
            if (v.salt && l % 4 == 0)
                x = ggml_scale(ctx, x, float(v.salt));
            x = ggml_add(ctx, ggml_mul_mat(ctx, l == v.other_at ? W2[l] : W[l], x), B[l]);
            if (l == v.scale_at)
                x = ggml_scale(ctx, x, v.scale);
        }
        for (int i = 0; i < v.chain; ++i) {
            x = ggml_scale(ctx, x, float(i + 2));
            // ggml walks a graph by recursion: hand it a long chain in pieces.
            if (i % 256 == 255)
                ggml_build_forward_expand(gf, x);
        }
        if (v.kv_pos >= 0)
            x = ggml_cpy(ctx, x, ggml_view_1d(ctx, kv, K, size_t(v.kv_pos) * K * sizeof(float)));
        ggml_set_output(x);
        ggml_build_forward_expand(gf, x);
        if (v.wide) {
            ggml_tensor *y = ggml_scale(ctx, ggml_view_1d(ctx, big, v.wide, 0), 0.5f);
            ggml_set_output(y);
            ggml_build_forward_expand(gf, y);
        }
        return gf;
    }

    // What llama.cpp does for one decode: build, place, write the input,
    // compute. With settle, then wait as it does before it reads the result.
    // The host's write waits for everything in flight (and aborts on a failed
    // device): `write` false leaves it out.
    Run compute(ggml_backend_t backend, const Variant &v, bool settle = true, bool check = true, bool write = true)
    {
        ggml_cgraph *gf = build(v);
        assert(ggml_gallocr_alloc_graph(galloc, gf));
        return again(backend, gf, v, settle, check, write);
    }

    // The same for a graph that is already built and placed.
    Run again(ggml_backend_t backend, ggml_cgraph *gf, const Variant &v, bool settle = true, bool check = true,
              bool write = true)
    {
        static const std::vector<float> zeros(K);
        if (write)
            ggml_backend_tensor_set(input, zeros.data(), 0, K * sizeof(float));
        seen.clear();
        seen_slot.clear();
        encoded = 0;
        Run run;
        run.status = ggml_backend_graph_compute_async(backend, gf);
        if (backend == sync && run.status == GGML_STATUS_SUCCESS)
            assert(!node_stats().in_flight); // a synchronous compute leaves nothing behind
        run.synced = settle && ba_synchronize(backend);
        run.encoded = encoded;
        run.commands = seen;
        run.slots = seen_slot;
        if (check && run.status == GGML_STATUS_SUCCESS)
            addresses(gf, v, run);
        return run;
    }

    static uint64_t address(const ggml_tensor *t)
    {
        ba_mapping m;
        assert(ba_tensor_mapping(t, &m));
        return m.gpu_base + m.offset;
    }

    // Every dispatch names the tensors of its node as they are placed now.
    void addresses(ggml_cgraph *gf, const Variant &v, const Run &run) const
    {
        std::vector<node_step> steps;
        for (const auto &c : run.commands)
            steps.insert(steps.end(), c.begin(), c.end());
        size_t at = 0;
        for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
            const ggml_tensor *t = ggml_graph_node(gf, i);
            if (t->op == GGML_OP_VIEW || t->op == GGML_OP_NONE)
                continue;
            assert(at < steps.size());
            const ba_args &args = steps[at++].args;
            const ggml_tensor *a = t->src[0], *b = t->src[1];
            if (t->op == GGML_OP_MUL_MAT) {
                assert(args.buffers[0] == address(a) && args.buffers[1] == address(b) &&
                       args.buffers[2] == address(t));
                assert(args.push[0] == unsigned(K) && args.push[3] == unsigned(K));
            } else {
                const ggml_tensor *rhs = t->op == GGML_OP_ADD ? b : a;
                assert(args.buffers[0] == address(a) && args.buffers[1] == address(rhs) &&
                       args.buffers[2] == address(t));
                if (t->op == GGML_OP_SCALE)
                    assert(!memcmp(&args.push[26], t->op_params, sizeof(float)));
                if (t->op == GGML_OP_CPY)
                    assert(args.buffers[2] == address(kv) + uint64_t(v.kv_pos) * K * sizeof(float));
            }
        }
        assert(at == steps.size());
    }

    // Drops every saved stream, the way any buffer that goes away does.
    void forget()
    {
        ggml_backend_buffer_t b = ggml_backend_alloc_buffer(sync, 4096);
        assert(b);
        ggml_backend_buffer_free(b);
    }

    Run cold(ggml_backend_t backend, const Variant &v)
    {
        forget();
        Run run = compute(backend, v);
        assert(run.status == GGML_STATUS_SUCCESS && run.synced && run.encoded == run.steps());
        return run;
    }
};

// What the saved streams hold, while nothing has pushed any of them out.
struct Saved {
    std::set<std::string> chunks;
    unsigned record(const Run &run)
    {
        unsigned n = 0;
        for (const auto &c : run.commands)
            if (chunks.insert(bytes(c)).second)
                n += unsigned(c.size());
        return n;
    }
};

static uint32_t random32()
{
    static uint64_t state = 0x9e3779b97f4a7c15u;
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return uint32_t(state >> 16);
}

// A graph of three commands, as a decode of a model larger than the command
// budget: recorded once, then reused whole for every later token.
static void replay(Rig &r, ggml_backend_t backend)
{
    node_times(40 * ms, 0);
    const Variant v;
    const Run first = r.compute(backend, v);
    assert(first.status == GGML_STATUS_SUCCESS && first.synced);
    assert(first.commands.size() == 3 && first.commands[0].size() == 8 && first.commands[1].size() == 8 &&
           first.commands[2].size() == 4);
    assert(first.encoded == 20);
    for (int token = 0; token < 100; ++token) {
        const auto before = node_stats();
        node_measure();
        const Run next = r.compute(backend, v);
        const auto after = node_stats();
        assert(next.status == GGML_STATUS_SUCCESS && next.synced);
        assert(next.encoded == 0);                                  // nothing was recorded
        assert(same(next.commands, first.commands) && next.slots == first.slots);
        assert(after.submits - before.submits == 3 && after.waits - before.waits == 3 && !after.timeouts);
        assert(after.depth_max == (backend == r.sync ? 1u : 3u) && after.idle_ns == 0);
        assert(after.now_ns - before.now_ns == 3 * 40 * ms);
    }
    // The same graph on a device that has nothing saved is the same work.
    const Run again = r.cold(backend, v);
    assert(same(again.commands, first.commands));
}

// Whatever changes between two graphs reaches the GPU, and only the commands
// it is in are recorded again.
static void changes(Rig &r, ggml_backend_t backend)
{
    node_times(1 * ms, 0);
    std::vector<Variant> variants(1);
    auto add = [&](void (*edit)(Variant &, int), int from, int to) {
        for (int i = from; i < to; ++i) {
            variants.emplace_back();
            edit(variants.back(), i);
        }
    };
    add([](Variant &v, int i) { v.scale_at = i % 10; v.scale = 2.0f + float(i); }, 0, 20); // an argument
    add([](Variant &v, int i) { v.other_at = i; }, 0, 10);                                   // a pointer
    add([](Variant &v, int i) { v.kv_pos = i; }, 0, 24);                                     // an offset
    add([](Variant &v, int i) { v.layers = i < 10 ? i : i + 1; }, 7, 14);                    // the graph's shape
    add([](Variant &v, int i) { v.wide = 512 << i; }, 0, 4);                                 // an operand's shape
    add([](Variant &v, int i) { v.kv_pos = i; v.scale_at = 9; v.scale = 0.25f; }, 0, 8);
    // What each graph is on a device with nothing saved.
    std::map<Variant, std::vector<Command>> fresh;
    for (const Variant &v : variants)
        fresh[v] = r.cold(backend, v).commands;
    for (size_t i = 0; i < variants.size(); ++i)
        for (size_t j = 0; j < i; ++j)
            assert(!same(fresh[variants[i]], fresh[variants[j]]));
    r.forget();
    Saved saved;
    auto step = [&](const Variant &v) {
        const Run run = r.compute(backend, v);
        assert(run.status == GGML_STATUS_SUCCESS && run.synced);
        assert(same(run.commands, fresh[v]));
        assert(run.encoded == saved.record(run));
        return run;
    };
    // A position that moves every token, as a cache write does: the command
    // it is in is recorded, the two before it are reused.
    step(Variant());
    for (int pos = 0; pos < 24; ++pos) {
        Variant v;
        v.kv_pos = pos;
        const Run run = step(v);
        assert(run.commands.size() == 3 && run.encoded == run.commands[2].size());
    }
    // One argument in the first command: the last two are reused.
    {
        Variant v;
        v.scale_at = 1;
        v.scale = 3.0f;
        assert(step(v).encoded == 9);
        assert(step(v).encoded == 0);
        assert(step(Variant()).encoded == 0);
    }
    // One pointer in the second command.
    {
        Variant v;
        v.other_at = 5;
        const Run run = step(v);
        assert(run.encoded == 8 && run.commands[1].size() == 8);
    }
    // Any order, any number of times: always the graph asked for, and never
    // more recorded than is new.
    unsigned reused = 0;
    for (int i = 0; i < 3000; ++i) {
        const Run run = step(variants[random32() % variants.size()]);
        reused += !run.encoded;
    }
    assert(reused > 2500);
    for (const Variant &v : variants)
        assert(step(v).encoded == 0);
    // A buffer goes away: nothing saved may be used again.
    r.forget();
    saved = Saved();
    assert(step(Variant()).encoded == 20);
    for (const Variant &v : variants)
        step(v);
    assert(step(Variant()).encoded == 0);
    assert(!node_stats().timeouts);
}

// More distinct graphs than the device has room to save, in any order, with
// several graphs in flight: a stream the GPU has not finished is never
// written (the fake node aborts if one is), and every graph is still itself.
static void pressure(Rig &r, ggml_backend_t backend, int graphs, int visits)
{
    node_times(1 * ms, 0);
    std::vector<Variant> variants(graphs);
    std::vector<std::vector<Command>> fresh(graphs);
    for (int i = 0; i < graphs; ++i) {
        variants[i].salt = i + 2;
        variants[i].kv_pos = i % kv_positions;
        fresh[i] = r.cold(backend, variants[i]).commands;
    }
    unsigned reused = 0, recorded = 0;
    bool settled = true;
    for (int i = 0; i < visits; ++i) {
        // Mostly a few favourites, as a chat mostly repeats its decode graph.
        const int pick = random32() % 4 ? int(random32() % 8) : int(random32() % graphs);
        const bool settle = backend == r.sync || random32() % 3 == 0;
        // A queued backend is given the next graph while the last is running.
        const Run run = r.compute(backend, variants[pick], settle, false, settled);
        settled = settle;
        assert(run.status == GGML_STATUS_SUCCESS && (run.synced || !settle));
        assert(same(run.commands, fresh[pick]));
        (run.encoded ? recorded : reused) += 1;
    }
    assert(ba_synchronize(backend));
    assert(reused > unsigned(visits) / 2 && recorded > unsigned(graphs) / 4);
    const auto stats = node_stats();
    assert(!stats.timeouts && !stats.in_flight);
}

// A graph with more dispatches than the device has room to save: the room of
// its first command is needed again while that command may still be running.
// It is not written before the GPU is done with it (the fake node aborts if
// a stream changes before its command was waited for).
static void larger(Rig &r, ggml_backend_t backend)
{
    node_times(1 * ms, 0);
    Variant v;
    v.chain = atoi(getenv("TEST_CHAIN"));
    const size_t steps = 20 + size_t(v.chain), most = 8192;
    std::vector<Command> first;
    for (int round = 0; round < 3; ++round) {
        const Run run = r.compute(backend, v);
        assert(run.status == GGML_STATUS_SUCCESS && run.synced);
        assert(run.steps() == steps && run.commands.size() == (steps + most - 1) / most);
        assert(run.commands[0].size() == most);
        if (!round) {
            assert(run.encoded == steps);
            // The last command took the room of the first.
            assert(run.slots.back() == run.slots.front());
            first = run.commands;
        }
        assert(same(run.commands, first));
    }
    const auto stats = node_stats();
    assert(!stats.timeouts && !stats.in_flight);
}

// Advances the fence ring by one submission.
static void turn_ring(Rig &r, ggml_backend_t backend)
{
    Variant one;
    one.layers = 1;
    const Run run = r.compute(backend, one);
    assert(run.status == GGML_STATUS_SUCCESS && run.synced && run.commands.size() == 1);
}

static unsigned env_depth(bool async)
{
    const char *e = getenv("TEST_DEPTH");
    return e ? unsigned(atoi(e)) : (async ? 0u : 1u);
}

// A prefill graph: 100 commands of 135 ms each. Every command is healthy, so
// no fence wait may run into its limit, wherever the fence ring stands, and
// the GPU is never left without work.
static void prefill(Rig &r, ggml_backend_t backend)
{
    const unsigned depth = env_depth(backend == r.async); // what GGML_AGX_QUEUE_DEPTH asks for
    Variant v;
    v.layers = max_layers;
    for (unsigned ring = 0; ring < 32; ++ring) {
        node_times(1 * ms, 0);
        turn_ring(r, backend);
        const int64_t submit_ns = 50000;
        node_times(135 * ms, submit_ns);
        const auto before = node_stats();
        node_measure();
        const Run run = r.compute(backend, v, false, ring == 0);
        const auto queued = node_stats();
        assert(run.status == GGML_STATUS_SUCCESS && run.commands.size() == 100);
        assert(run.encoded == (ring ? 0u : 800u));
        if (backend == r.sync)
            assert(!queued.in_flight);
        assert(ba_synchronize(backend));
        const auto after = node_stats();
        assert(!after.timeouts && !after.in_flight && after.commands - before.commands == 100);
        assert(after.depth_max == (depth ? depth : 32u));
        if (depth == 1) {
            // One at a time: the GPU waits for the host between commands.
            assert(after.idle_ns == 99 * submit_ns);
        } else {
            assert(after.idle_ns == 0);
            assert(after.now_ns - before.now_ns == 100 * 135 * ms + submit_ns);
        }
    }
}

// One command of a prefill graph runs longer than a fence wait allows.
static void slow(Rig &r, ggml_backend_t backend)
{
    const bool allowed = getenv("GGML_AGX_FENCE_WAIT_MS") != nullptr; // the test raises it to 3 s
    Variant v;
    v.layers = max_layers;
    node_times(135 * ms, 0);
    node_slow(37, 2100 * ms);
    const Run run = r.compute(backend, v, true, false);
    const auto stats = node_stats();
    if (allowed) {
        assert(run.status == GGML_STATUS_SUCCESS && run.synced && !stats.timeouts && !stats.in_flight);
        return;
    }
    // Reported as a failed graph or a failed wait, never as a result.
    assert(stats.timeouts);
    assert(backend == r.sync ? run.status == GGML_STATUS_FAILED : !run.synced);
    // The device stays failed: what it holds was computed from a graph that
    // did not finish.
    const Run next = r.compute(backend, Variant(), true, false, false);
    assert(next.status == GGML_STATUS_FAILED && next.commands.empty());
}

// A command that never ends: the failure comes after a bounded time, with at
// most the queue depth of waits behind it.
static void hang(Rig &r, ggml_backend_t backend)
{
    const unsigned d = env_depth(backend == r.async);
    const unsigned max_live = d ? d : 32u;
    Variant v;
    v.layers = max_layers;
    node_times(135 * ms, 0);
    node_hang(5);
    const auto before = node_stats();
    const Run run = r.compute(backend, v, true, false);
    const auto after = node_stats();
    assert(backend == r.sync ? run.status == GGML_STATUS_FAILED : !run.synced);
    assert(after.timeouts && after.timeouts <= 2 * max_live + 2);
    assert(after.now_ns - before.now_ns <= (2 * int64_t(max_live) + 3) * 2000 * ms);
    assert(after.commands - before.commands <= 5 + max_live);
}

// A command the GPU reports as failed. In a long graph the error is found on
// the way, by the wait that makes room in the queue. In a graph of three
// commands (TEST_SHORT) only the wait at the end can find it.
static void gpu_error(Rig &r, ggml_backend_t backend)
{
    const unsigned d = env_depth(backend == r.async);
    const unsigned max_live = d ? d : 32u;
    const bool whole = !getenv("TEST_SHORT");
    Variant v;
    if (whole)
        v.layers = max_layers;
    node_times(135 * ms, 0);
    node_fail(whole ? 20 : 2);
    const Run run = r.compute(backend, v, true, false);
    assert(run.commands.size() <= (whole ? 20 + max_live : 3));
    assert(backend == r.sync ? run.status == GGML_STATUS_FAILED : !run.synced);
    assert(!node_stats().timeouts);
    const Run next = r.compute(backend, Variant(), true, false, false);
    assert(next.status == GGML_STATUS_FAILED && next.commands.empty());
}

// A dispatch the runtime refuses to encode: the graph fails there and nothing
// after it reaches the GPU. The device itself is as good as before.
static void refused(Rig &r, ggml_backend_t backend)
{
    node_times(1 * ms, 0);
    const Variant v;
    const auto fresh = r.cold(backend, v).commands;
    assert(fresh.size() == 3);
    // In the first command, at its end, at the head of the second, the last of all.
    for (unsigned at : {1u, 8u, 9u, 20u}) {
        r.forget();
        refuse_in = at;
        const Run run = r.compute(backend, v, true, false);
        assert(!refuse_in);
        assert(run.status == GGML_STATUS_FAILED && run.synced);
        // The commands before it were whole and ran. None after it did.
        assert(run.commands.size() == (at - 1) / 8);
        assert(same(run.commands, {fresh.begin(), fresh.begin() + long(run.commands.size())}));
        assert(!node_stats().in_flight);
        // The same graph again: what was saved is reused, the rest recorded.
        const Run again = r.compute(backend, v);
        assert(again.status == GGML_STATUS_SUCCESS && again.synced && same(again.commands, fresh));
        assert(again.encoded == 20 - 8 * unsigned(run.commands.size()));
        assert(r.compute(backend, v).encoded == 0);
    }
    assert(!node_stats().timeouts);
}

// What the backend prints while a graph is computed (GGML_AGX_STATS).
struct Capture {
    std::string path = std::string(getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp") + "/test-backend-capture." +
                       std::to_string(getpid());
    int kept = -1;
    void begin()
    {
        fflush(stderr);
        kept = dup(2);
        const int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
        assert(kept >= 0 && fd >= 0 && dup2(fd, 2) == 2 && !close(fd));
    }
    std::string end()
    {
        fflush(stderr);
        assert(dup2(kept, 2) == 2 && !close(kept));
        std::string text;
        FILE *f = fopen(path.c_str(), "r");
        assert(f);
        char line[512];
        while (fgets(line, sizeof(line), f))
            text += line;
        fclose(f);
        unlink(path.c_str());
        fputs(text.c_str(), stderr);
        return text;
    }
};

static size_t lines(const std::string &text, const std::string &line)
{
    size_t n = 0;
    for (size_t at = 0; (at = text.find(line + "\n", at)) != std::string::npos; at += line.size())
        ++n;
    return n;
}

// GGML_AGX_PLAN_CACHE=1: a graph that repeats is planned once. It is planned
// again as soon as anything the planner could have read is different, and
// what the GPU is given is always what a device with nothing saved gives it.
static void plans(Rig &r, ggml_backend_t backend)
{
    node_times(1 * ms, 0);
    Capture capture;
    // Whether the planner ran for this graph.
    auto planned = [&](const std::string &printed) {
        const size_t made = lines(printed, "AGX plan made"), reused = lines(printed, "AGX plan reused");
        assert(made + reused == 1);
        return made == 1;
    };
    std::map<Variant, std::vector<Command>> fresh;
    auto compute = [&](ggml_backend_t b, const Variant &v) {
        if (!fresh.count(v)) {
            fresh[v] = r.cold(b, v).commands;
            r.forget();
        }
        capture.begin();
        const Run run = r.compute(b, v);
        const bool made = planned(capture.end());
        assert(run.status == GGML_STATUS_SUCCESS && run.synced && same(run.commands, fresh[v]));
        return made;
    };
    Variant a, scale, other, pos, shorter, wide;
    scale.scale_at = 2;
    scale.scale = 3.0f;
    other.other_at = 5;
    pos.kv_pos = 7;
    shorter.layers = 9;
    wide.wide = 1024;
    for (const Variant *v : {&a, &scale, &other, &pos, &shorter, &wide})
        compute(backend, *v); // what each is on a device with nothing saved
    r.forget();
    // Once per graph, however often it comes.
    assert(compute(backend, a));
    for (int i = 0; i < 5; ++i)
        assert(!compute(backend, a));
    // The other kind of backend of the same device has the plan too.
    assert(!compute(backend == r.sync ? r.async : r.sync, a));
    // An argument, a pointer, an offset, the number of nodes, a shape: each
    // is another graph, with a plan of its own.
    for (const Variant *v : {&scale, &other, &pos, &shorter, &wide})
        assert(compute(backend, *v) && !compute(backend, *v));
    for (const Variant *v : {&a, &scale, &other, &pos, &shorter, &wide})
        assert(!compute(backend, *v));
    // A buffer goes away: every plan may name it.
    r.forget();
    assert(compute(backend, pos) && !compute(backend, pos));
    // More graphs than plans are kept: the ones unused the longest go.
    auto quick = [&](const Variant &v) {
        capture.begin();
        const Run run = r.compute(backend, v, true, false);
        const bool made = planned(capture.end());
        assert(run.status == GGML_STATUS_SUCCESS && run.synced);
        return made;
    };
    auto salted = [](int i) {
        Variant v;
        v.salt = i + 2;
        return v;
    };
    const int many = 1500;
    assert(quick(salted(0)) && quick(salted(1)));
    for (int i = 2; i < many; ++i) {
        assert(quick(salted(i)));
        if (i % 50 == 0)
            assert(!quick(salted(0))); // in use all along: it stays
    }
    assert(!quick(salted(many - 1)) && !quick(salted(0)));
    assert(quick(salted(1)));          // not used since it was made
    r.forget();
    // A tensor that is not a node moves, and no node changes with it.
    assert(compute(backend, a) && !compute(backend, a));
    const Run before = r.compute(backend, a);
    std::swap(r.W[3]->data, r.W2[3]->data);
    capture.begin();
    const Run moved = r.compute(backend, a); // checks every address against the tensors as they are now
    assert(planned(capture.end()));
    assert(moved.status == GGML_STATUS_SUCCESS && moved.synced && !same(moved.commands, before.commands));
    // Layer 3 is in the first command: that one is recorded again, for the new address.
    assert(moved.encoded == 8 && same({moved.commands[1], moved.commands[2]}, {before.commands[1], before.commands[2]}));
    std::swap(r.W[3]->data, r.W2[3]->data);
    assert(!compute(backend, a)); // as it was: the first plan is right again
    // The number of nodes that use a tensor is something the planner asks
    // for: the same graph with another count is planned again.
    ggml_cgraph *gf = r.build(a);
    assert(ggml_gallocr_alloc_graph(r.galloc, gf) && gf->use_counts && gf->visited_hash_set.size);
    auto run = [&] {
        capture.begin();
        const Run next = r.again(backend, gf, a);
        const bool made = planned(capture.end());
        assert(next.status == GGML_STATUS_SUCCESS && next.synced && same(next.commands, fresh[a]));
        return made;
    };
    assert(!run() && !run());
    const size_t at = ggml_hash_find(&gf->visited_hash_set, ggml_graph_node(gf, 4));
    assert(at != GGML_HASHSET_FULL && ggml_bitset_get(gf->visited_hash_set.used, at));
    gf->use_counts[at] += 1;
    assert(run() && !run());
    gf->use_counts[at] -= 1;
    assert(!run());
    assert(!node_stats().timeouts);
}

// The two kinds of backend share the device and what it has saved.
static void mixed(Rig &r)
{
    node_times(1 * ms, 0);
    const Variant v;
    Variant w;
    w.kv_pos = 3;
    const auto fresh_v = r.cold(r.sync, v).commands, fresh_w = r.cold(r.async, w).commands;
    r.forget();
    Saved saved;
    Run run = r.compute(r.sync, v);
    assert(run.encoded == 20 && run.encoded == saved.record(run));
    assert(r.compute(r.async, v).encoded == 0);
    for (int i = 0; i < 200; ++i) {
        const bool second = random32() & 1;
        ggml_backend_t backend = random32() & 1 ? r.sync : r.async;
        run = r.compute(backend, second ? w : v, backend == r.sync || random32() & 1);
        assert(run.status == GGML_STATUS_SUCCESS && same(run.commands, second ? fresh_w : fresh_v));
        assert(run.encoded == saved.record(run));
    }
    assert(ba_synchronize(r.async) && !node_stats().timeouts);
}

// Without GGML_AGX_COMMAND_BUDGET_MB a graph this small is one command.
static void one_command(Rig &r, ggml_backend_t backend)
{
    node_times(1 * ms, 0);
    const Run first = r.compute(backend, Variant());
    assert(first.status == GGML_STATUS_SUCCESS && first.commands.size() == 1 && first.encoded == 20);
    const Run next = r.compute(backend, Variant());
    assert(next.encoded == 0 && same(next.commands, first.commands));
}

// GGML_AGX_PROFILE=1: one kernel per command, each waited for.
static void profile(Rig &r)
{
    node_times(1 * ms, 0);
    assert(!ba_async_enable(r.sync));
    for (int i = 0; i < 3; ++i) {
        node_measure();
        const Run run = r.compute(r.sync, Variant());
        assert(run.status == GGML_STATUS_SUCCESS && run.commands.size() == 20 && run.encoded == 20);
        for (const auto &c : run.commands)
            assert(c.size() == 1);
        assert(node_stats().depth_max == 1);
    }
}

// GGML_AGX_PROFILE_MARKER: profiling comes and goes with a file while the
// program runs, and the saved streams go with it.
static void marker(Rig &r)
{
    const char *path = getenv("GGML_AGX_PROFILE_MARKER");
    assert(path);
    node_times(1 * ms, 0);
    unlink(path);
    const Run first = r.compute(r.sync, Variant());
    assert(first.commands.size() == 3 && first.encoded == 20);
    assert(r.compute(r.sync, Variant()).encoded == 0);
    for (int round = 0; round < 3; ++round) {
        FILE *f = fopen(path, "w");
        assert(f && !fclose(f));
        const Run isolated = r.compute(r.sync, Variant());
        assert(isolated.status == GGML_STATUS_SUCCESS && isolated.commands.size() == 20);
        assert(!unlink(path));
        const Run back = r.compute(r.sync, Variant());
        assert(back.encoded == 20 && same(back.commands, first.commands));
        assert(r.compute(r.sync, Variant()).encoded == 0);
    }
}

static int scenario(const std::string &name, const std::string &mode)
{
    // The runtime prints the chip it found.
    assert(freopen("/dev/null", "w", stdout));
#ifdef BA_G15S
    node_hal200(getenv("TEST_HAL200") != nullptr);
#endif
    if (name == "list") {
        auto reg = ggml_backend_init();
        const bool visible = mode == "visible";
        assert(reg && reg->iface.get_device_count(reg) == size_t(visible));
        assert(bool(reg->iface.get_device(reg, 0)) == visible);
        assert(!reg->iface.get_device(reg, 1));
        if (visible) {
            auto dev = reg->iface.get_device(reg, 0);
            size_t available, total;
            dev->iface.get_memory(dev, &available, &total);
            assert(total == size_t(sysconf(_SC_PHYS_PAGES)) * sysconf(_SC_PAGESIZE) * 73 / 100);
        }
        assert(!node_stats().submits);
        return 0;
    }
    const bool failing = name == "slow" || name == "hang" || name == "gpu_error";
    Rig r(failing || name == "prefill" ? max_layers : 16, name == "larger" ? atoi(getenv("TEST_CHAIN")) : 0);
    ggml_backend_t backend = mode == "async" ? r.async : r.sync;
    if (name == "replay")
        replay(r, backend);
    else if (name == "changes")
        changes(r, backend);
    else if (name == "pressure")
        pressure(r, backend, atoi(getenv("TEST_GRAPHS")), atoi(getenv("TEST_VISITS")));
    else if (name == "prefill")
        prefill(r, backend);
    else if (name == "slow")
        slow(r, backend);
    else if (name == "hang")
        hang(r, backend);
    else if (name == "gpu_error")
        gpu_error(r, backend);
    else if (name == "mixed")
        mixed(r);
    else if (name == "one_command")
        one_command(r, backend);
    else if (name == "larger")
        larger(r, backend);
    else if (name == "refused")
        refused(r, backend);
    else if (name == "plans")
        plans(r, backend);
    else if (name == "profile")
        profile(r);
    else if (name == "marker")
        marker(r);
    else
        return 2;
    // A failed device aborts when its buffers are touched: nothing to tear down.
    if (failing && !getenv("GGML_AGX_FENCE_WAIT_MS"))
        _exit(0);
    ggml_gallocr_free(r.galloc);
    ggml_free(r.ctx);
    ggml_backend_buffer_free(r.wbuf);
    ggml_free(r.wctx);
    ggml_backend_free(r.async);
    ggml_backend_free(r.sync);
    assert(!node_stats().in_flight);
    return 0;
}

struct Setting {
    const char *name, *value;
};
// Set for every scenario of one pass over the matrix.
static std::vector<Setting> pass;

// What a scenario prints (a slow command's timeout, the profiler's timings)
// is shown only if it fails.
static void run(const char *self, const char *name, const char *mode, std::vector<Setting> settings, const char *what)
{
    static const std::string log = std::string(getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp") + "/test-backend." +
                                   std::to_string(getpid()) + ".log";
    fflush(stdout);
    const pid_t pid = fork();
    assert(pid >= 0);
    if (!pid) {
        for (const char *drop : {"GGML_AGX_ASYNC", "GGML_AGX_CACHE", "GGML_AGX_QUEUE_DEPTH", "GGML_AGX_FENCE_WAIT_MS",
                                 "GGML_AGX_PROFILE", "GGML_AGX_PROFILE_MARKER", "GGML_AGX_ELIDE_BARRIERS",
                                 "GGML_AGX_COMMAND_BUDGET_MB", "GGML_AGX_STATS", "GGML_AGX_TIMING",
                                 "GGML_AGX_PLAN_CACHE", "GGML_AGX_TRACE", "GGML_AGX_ID_STATS",
                                 "GGML_AGX_PREFILL_MARKER"})
            unsetenv(drop);
        setenv("GGML_AGX_COMMAND_BUDGET_MB", "1", 1);
        setenv("AGX_ALLOW_UNVALIDATED", "1", 1);
        settings.insert(settings.begin(), pass.begin(), pass.end());
        for (const Setting &s : settings)
            if (s.value)
                setenv(s.name, s.value, 1);
            else
                unsetenv(s.name);
        if (!getenv("TEST_VERBOSE") && !freopen(log.c_str(), "w", stderr))
            _exit(126);
        execl(self, self, name, mode, static_cast<char *>(nullptr));
        _exit(127);
    }
    int status = 0;
    assert(waitpid(pid, &status, 0) == pid);
    if (WIFEXITED(status) && !WEXITSTATUS(status)) {
        unlink(log.c_str());
        return;
    }
    if (FILE *f = fopen(log.c_str(), "r")) {
        char line[512];
        while (fgets(line, sizeof(line), f))
            fputs(line, stderr);
        fclose(f);
        unlink(log.c_str());
    }
    fprintf(stderr, "FAIL %s (test-backend %s %s", what, name, mode);
    settings.insert(settings.begin(), pass.begin(), pass.end());
    for (const Setting &s : settings)
        fprintf(stderr, ", %s=%s", s.name, s.value ? s.value : "");
    fprintf(stderr, ")\n");
    exit(1);
}

static void matrix(const char *self)
{
    run(self, "list", "hidden", {{"AGX_RENDER_NODE", "invalid"}}, "no render node");
    run(self, "list", "visible", {}, "supported GPU without a submission");
#if defined(BA_G14X) || defined(BA_G15S)
    run(self, "list", "hidden", {{"AGX_ALLOW_UNVALIDATED", nullptr}}, "missing opt-in");
#endif
#ifdef BA_G13
    const std::vector<std::vector<Setting>> stores = {{}, {{"GGML_AGX_CACHE", "1"}}};
#else
    // The chip table allows the larger store on M1 Pro only, and G15S and G16S
    // have no slot bits for it: GGML_AGX_CACHE changes nothing here.
    const std::vector<std::vector<Setting>> stores = {{}};
#endif
#if defined(BA_G14X) || defined(BA_G15S)
    // No barrier is left out on a chip that has not been validated.
    const std::vector<const char *> elide = {nullptr};
#else
    const std::vector<const char *> elide = {nullptr, "1"};
#endif
    for (const char *mode : {"sync", "async"}) {
        for (auto store : stores) {
            for (const char *e : elide) {
                auto with = store;
                with.push_back({"GGML_AGX_ELIDE_BARRIERS", e});
                run(self, "replay", mode, with, "a graph of several commands is recorded once");
                run(self, "changes", mode, with, "a changed argument, pointer, offset or shape reaches the GPU");
            }
            auto small = store, large = store;
            // 8192 slots without GGML_AGX_CACHE, 57344 with it: both overflow.
            small.push_back({"TEST_GRAPHS", "600"});
            small.push_back({"TEST_VISITS", "4000"});
            large.push_back({"TEST_GRAPHS", "3600"});
            large.push_back({"TEST_VISITS", "9000"});
            run(self, "pressure", mode, store.empty() ? small : large, "more graphs than there is room to save");
            // One graph that does not fit: 8192-dispatch commands (the default
            // budget), and a queue deep enough to hold all of them at once.
            auto whole = store;
            whole.push_back({"TEST_CHAIN", store.empty() ? "9000" : "58000"});
            whole.push_back({"GGML_AGX_COMMAND_BUDGET_MB", nullptr});
            whole.push_back({"GGML_AGX_QUEUE_DEPTH", "16"});
            run(self, "larger", mode, whole, "one graph with more dispatches than there is room to save");
            run(self, "mixed", mode, store, "synchronous and queued backends share the saved streams");
            run(self, "refused", mode, store, "a dispatch the runtime refuses to encode");
        }
        printf("PASS %s: graphs of several commands are recorded once and reused; a changed argument, pointer, "
               "offset or shape is recorded again, and only its command\n",
               mode);
        // GGML_AGX_PLAN_CACHE: the same, with saved plans, in the larger
        // store where there is one. "verify" also plans every graph anew and
        // stops the program if a saved plan differs.
        for (const char *plan : {"1", "verify"}) {
            auto with = stores.back();
            with.push_back({"GGML_AGX_PLAN_CACHE", plan});
            auto barriers = with;
            barriers.push_back({"GGML_AGX_ELIDE_BARRIERS", elide.back()});
            run(self, "replay", mode, barriers, "a saved plan: a graph of several commands is recorded once");
            run(self, "changes", mode, barriers, "a saved plan: a changed argument, pointer, offset or shape");
            run(self, "mixed", mode, with, "a saved plan: synchronous and queued backends");
            run(self, "refused", mode, with, "a saved plan: a dispatch the runtime refuses to encode");
            auto stat = with;
            stat.push_back({"GGML_AGX_STATS", "1"});
            run(self, "plans", mode, stat, "a graph that repeats is planned once");
            if (!strcmp(plan, "verify"))
                continue;
            auto many = with;
            many.push_back({"TEST_GRAPHS", "600"});
            many.push_back({"TEST_VISITS", "4000"});
            run(self, "pressure", mode, many, "a saved plan: more graphs than there is room to save");
            const char *def_depth = !strcmp(mode, "async") ? "0" : "1";
            run(self, "prefill", mode, {{"GGML_AGX_PLAN_CACHE", plan}, {"TEST_DEPTH", def_depth}},
                "a saved plan: a prefill graph of 100 commands");
        }
        printf("PASS %s: with GGML_AGX_PLAN_CACHE a graph that repeats is planned once, and again when a tensor, "
               "a use count or a buffer changes\n",
               mode);
        const char *def_depth = !strcmp(mode, "async") ? "0" : "1";
        for (const char *depth : {static_cast<const char *>(nullptr), "0", "1", "2", "4", "8", "junk"}) {
            const bool fallback = !depth || !strcmp(depth, "junk");
            run(self, "prefill", mode, {{"GGML_AGX_QUEUE_DEPTH", depth}, {"TEST_DEPTH", fallback ? def_depth : depth}},
                "a prefill graph of 100 commands");
        }
        run(self, "slow", mode, {}, "a command slower than the fence wait fails the graph");
        run(self, "slow", mode, {{"GGML_AGX_FENCE_WAIT_MS", "3000"}}, "GGML_AGX_FENCE_WAIT_MS allows a slower command");
        run(self, "hang", mode, {}, "a hung command");
        run(self, "hang", mode, {{"GGML_AGX_QUEUE_DEPTH", "1"}, {"TEST_DEPTH", "1"}}, "a hung command, depth 1");
        run(self, "hang", mode, {{"GGML_AGX_QUEUE_DEPTH", "4"}, {"TEST_DEPTH", "4"}}, "a hung command, depth 4");
        run(self, "gpu_error", mode, {}, "a GPU error");
        run(self, "gpu_error", mode, {{"TEST_SHORT", "1"}}, "a GPU error in a graph of three commands");
        run(self, "one_command", mode, {{"GGML_AGX_COMMAND_BUDGET_MB", nullptr}}, "the default budget");
        printf("PASS %s: a prefill graph of 100 commands never runs a fence wait into its limit at any ring "
               "position or queue depth; slow, hung and failed commands fail the graph\n",
               mode);
    }
    run(self, "profile", "sync", {{"GGML_AGX_PROFILE", "1"}}, "GGML_AGX_PROFILE");
    const char *tmp = getenv("TMPDIR");
    std::string path = std::string(tmp && *tmp ? tmp : "/tmp") + "/test-backend-marker.XXXXXX";
    const int fd = mkstemp(&path[0]);
    assert(fd >= 0 && !close(fd));
    run(self, "marker", "sync", {{"GGML_AGX_PROFILE_MARKER", path.c_str()}}, "GGML_AGX_PROFILE_MARKER");
    unlink(path.c_str());
    printf("PASS profiling runs one kernel per command and drops the saved streams\n");
}

int main(int argc, char **argv)
{
    if (argc == 3)
        return scenario(argv[1], argv[2]);
#ifdef BA_G15S
    // An M3 Pro has one of two compute launches: everything runs with each.
    for (const char *hal200 : {static_cast<const char *>(nullptr), "1"}) {
        printf("G15S %s launch\n", hal200 ? "HAL200" : "legacy");
        pass = {{"TEST_HAL200", hal200}};
        matrix(argv[0]);
    }
#else
    matrix(argv[0]);
#endif
    return 0;
}
