// SPDX-License-Identifier: MIT
// Native ggml device for one Aurora render node.
#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#include <agx-runtime/layout.h>
#include <agx-runtime/runtime.h>
#include "comm.h"
#include "slice-cache.h"
#ifdef BA_G13
#include "dqg-plan.h"
#include "mmr-plan.h"
#endif
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <time.h>
#include <unistd.h>

extern "C" const uint8_t _binary_pack_bin_start[], _binary_pack_bin_end[];

namespace
{
using Tensor = const ggml_tensor *;
using u32 = uint32_t;
using u64 = uint64_t;
#include "self-check.h"
// Keep bulk prefill below the fence deadline. Normal single-token graphs
// stay in one command, and those of a model larger than the budget in a few.
// This is a conservative estimate of bytes read by matrix and attention
// kernels, not a measurement of memory traffic. GGML_AGX_COMMAND_BUDGET_MB
// moves it (default 8192): each command must still end within the fence wait.
static size_t setting(const char *name, size_t least, size_t fallback);
static const size_t command_budget = setting("GGML_AGX_COMMAND_BUDGET_MB", 1, 8192) << 20;
// GGML_AGX_QUEUE_DEPTH: how many commands may be in flight at once. Unset,
// synchronous backends wait for each command before submitting the next (1)
// and queued backends leave it to the fence ring (0), matching c9d6a67.
// Setting a number >= 0 overrides both (0 leaves it to the fence ring, 1
// waits for each command, 2+ overlaps CPU encoding with GPU execution while
// bounding unretired work). A backend whose transport defers submissions or
// checks completions is never held back: its commands can wait for the peer.
static const int64_t queue_depth = []() -> int64_t {
    const char *e = getenv("GGML_AGX_QUEUE_DEPTH");
    char *end = nullptr;
    const unsigned long long v = e && *e >= '0' && *e <= '9' ? strtoull(e, &end, 10) : 0;
    return end && !*end && v <= UINT32_MAX ? int64_t(v) : -1;
}();
// A whole number of at least `least`, or the default for anything else.
static size_t setting(const char *name, size_t least, size_t fallback)
{
    const char *e = getenv(name);
    char *end = nullptr;
    const unsigned long long v = e && *e >= '0' && *e <= '9' ? strtoull(e, &end, 10) : 0;
    return end && !*end && v >= least && v <= UINT32_MAX ? size_t(v) : fallback;
}
constexpr size_t max_steps = 8192;
// GGML_AGX_PLAN_CACHE=1: a graph that is, tensor for tensor, one planned
// before is not planned again. The graph of a decode token is that of the
// token before it, and planning it is most of what the host does while the
// GPU waits for the next token. "verify" plans every graph anyway and stops
// if a saved plan differs from the new one.
static const int plan_cache = [] {
    const char *e = getenv("GGML_AGX_PLAN_CACHE");
    return !e ? 0 : !strcmp(e, "1") ? 1 : !strcmp(e, "verify") ? 2 : 0;
}();
static const bool stats = getenv("GGML_AGX_STATS") != nullptr;
static bool trace = getenv("GGML_AGX_TRACE");
// GGML_AGX_TIMELINE=<file>: measurement only. Host-side events of this rank with CLOCK_MONOTONIC stamps, kept in
// memory and written by ba_timeline_flush() (the transport calls it when a client leaves), so that logging does
// not disturb what it measures. One line per event:
//   compute t0 t1 nodes steps      one graph: plan + enqueue (t1 - t0 is host time, the GPU runs later)
//   queue   t  first count replay control   one stream of dispatches appended to the open packet
//   submit  t0 t1 streams          the submit ioctl for the open packet
//   drain   t0 t1                  wait for every outstanding fence
//   slice   first count kernel:gx,gy,gz*n ...   contents of a newly recorded stream, by kernel and workgroups
struct Timeline {
    struct Event {
        char kind;
        u32 a, b, c;
        u64 t0, t1;
    };
    FILE *file = nullptr;
    std::vector<Event> events;
    std::string slices;
    Timeline()
    {
        if (const char *path = getenv("GGML_AGX_TIMELINE")) {
            file = fopen(path, "w");
            events.reserve(4u << 20);
        }
    }
    static u64 now()
    {
        timespec ts;
        clock_gettime(CLOCK_MONOTONIC, &ts);
        return u64(ts.tv_sec) * 1000000000ull + u64(ts.tv_nsec);
    }
    void add(char kind, u64 t0, u64 t1, u32 a = 0, u32 b = 0, u32 c = 0)
    {
        if (events.size() < events.capacity())
            events.push_back({kind, a, b, c, t0, t1});
    }
    void flush()
    {
        if (!file)
            return;
        fputs(slices.c_str(), file);
        slices.clear();
        for (const Event &e : events) {
            switch (e.kind) {
            case 'C': fprintf(file, "compute %llu %llu %u %u\n", (unsigned long long)e.t0, (unsigned long long)e.t1, e.a, e.b); break;
            case 'Q': fprintf(file, "queue %llu %u %u %u %u\n", (unsigned long long)e.t0, e.a, e.b, e.c & 1, e.c >> 1); break;
            case 'S': fprintf(file, "submit %llu %llu %u\n", (unsigned long long)e.t0, (unsigned long long)e.t1, e.a); break;
            case 'D': fprintf(file, "drain %llu %llu\n", (unsigned long long)e.t0, (unsigned long long)e.t1); break;
            }
        }
        events.clear();
        fflush(file);
    }
};
static Timeline timeline;
static ggml_backend_buffer_type buft{};
struct Step {
    const ba_kernel *kernel;
    ba_args args;
    size_t work;
    uint8_t no_barrier = 0;
    bool operator==(const Step &other) const
    {
        return kernel == other.kernel && no_barrier == other.no_barrier &&
               !memcmp(&args, &other.args, sizeof(args));
    }
};
static unsigned permitted_verify_mask(const ba_device *dev);
#ifdef BA_G13
// A switch that adds operations (GGML_AGX_DFLASH_TURBO) is asked by supports_op too, which plans without a
// device, and both answers have to be the chip's: an operation accepted there is planned by compute() later.
// Device::init() records here that the chip refuses the opt-in kernels (Device::experiments()). Nothing is
// refused before the first device of the process exists.
static std::atomic<bool> chip_refuses_experiments{false};
#endif
struct Device {
    std::mutex mutex;
    ba_device *dev = nullptr;
    unsigned verify_mask = 0;
    bool permits(ba_feature feature) const { return ba_feature_policy(dev, feature) != BA_OFF; }
    // The opt-in G13S kernels with a switch of their own have run on M1 Pro only. They follow that chip's
    // FAST_DENSE entry in chips.def, so no other chip that loads the g13s pack can select them.
    bool experiments() const { return permits(BA_FAST_DENSE); }
    std::map<std::string, ba_kernel> shaders;
    std::map<u64, size_t> ranges;
    bool failed = false;
    // Commands queued by reusing a saved stream, and by recording a new one.
    size_t replayed = 0, recorded = 0;
    // Disjoint regions of the persistent command, uniform and launch BOs.
    // Cache by contents, never by ggml pointers borrowed from RPC requests.
    struct Slice {
        size_t first;
        std::vector<Step> steps;
    };
    std::vector<Slice> slices;
    size_t used = 0;
    // Capacity is independent of the per-command deadline and max_steps.
    // On G13S 65536 * 256 bytes exactly fills BA_ARGS_VA .. BA_STREAM_VA.
    static constexpr size_t graph_slots = 65536 - max_steps;
    static_assert(65536ull * 256 <= BA_STREAM_VA - BA_ARGS_VA);
    SliceCache<Step> cache{graph_slots};
    size_t controls = 0;
    bool cached = false;
    std::string cache_marker;
    bool early_cut = false, standalone = false;
    std::string early_marker;
    bool pending = false;
    ba_span open[BA_SPANS_MAX]{};
    unsigned nopen = 0;
    // Chained packets (ba_chain): bytes one packet may hold, 0 when off, and
    // what the open one holds. The counters are kept in every mode.
    size_t wide = 0, open_bytes = 0, open_work = 0;
    std::atomic<u64> submitted{0}; // packets given to the driver; the open one has this number
    u64 last_packet = 0;           // number of the packet that took the last stream
    ba_mapping staging{};
    bool (*check)(void *) = nullptr;
    void *check_arg = nullptr;
#ifdef BA_G13
    // The scratch of the decode-once dense kernels (GGML_AGX_DEQUANT_GEMM): one buffer of the size the
    // setting gives, allocated by the first plan that needs it and kept at its address until the device
    // closes. A step that names it therefore means the same in every later graph: a recorded stream
    // (the graph cache) or a saved plan can be replayed for as long as its tensors stay mapped. Nothing
    // in it outlives a dispatch, and every dispatch that touches it keeps its barrier. All callers hold
    // mutex. Returns 0 where there is no scratch; that stays so, so that a graph is planned the same
    // way every time.
    ba_mapping dqg_scratch{};
    bool dqg_scratch_failed = false;
    u64 dqg_scratch_va(size_t bytes)
    {
        if (dqg_scratch.cpu_base)
            return bytes <= dqg_scratch.size ? dqg_scratch.gpu_base : 0;
        if (dqg_scratch_failed || failed || !bytes || bytes > dqg_plan::max_scratch)
            return 0;
        const size_t size = (bytes + PAGE_BYTES - 1) & ~size_t(PAGE_BYTES - 1);
        u64 va = BA_BUFFERS_VA;
        for (auto [start, len] : ranges) {
            if (va + size <= start)
                break;
            va = start + len;
        }
        u32 handle;
        void *base = ba_alloc(dev, va, size, &handle);
        if (!base) {
            dqg_scratch_failed = true;
            fprintf(stderr, "[ggml-agx] GGML_AGX_DEQUANT_GEMM: cannot allocate %zu bytes of scratch; its kernels "
                            "stay off\n", size);
            return 0;
        }
        ranges.emplace(va, size);
        dqg_scratch = {base, va, size, 0, handle, ba_drm_fd(dev)};
        return va;
    }
    // The plans of dqg-plan.h by product (format, K and rows, columns, weight bytes): a graph asks for
    // the same few products hundreds of times, and is planned again every time it runs.
    std::map<std::array<u64, 4>, dqg_plan::Plan> dqg_plans;
#endif

    // GGML_AGX_PLAN_CACHE: what the planner made of a graph, with a copy of
    // every tensor it could have read. A plan is a function of those tensors,
    // of how many nodes use each of them, and of where their buffers are
    // mapped: a buffer that goes away drops every plan (invalidate).
    struct Planned {
        u64 key = 0;
        size_t nodes = 0;
        std::vector<const ggml_tensor *> where; // the nodes, then every tensor they lead to
        std::vector<ggml_tensor> was;           // what each of them held
        std::vector<int32_t> uses;              // and its use count in the graph
        std::vector<Step> steps;                // with the barriers of each command settled
        std::vector<size_t> ends;               // where each command ends
    };
    // A decode token is one graph, or a hundred small ones between the
    // exchanges of two ranks; a prefill graph comes once. The plans unused
    // the longest go when the copies reach max_planned_tensors (22 MiB).
    static constexpr size_t max_plans = 4096, max_planned_tensors = 65536, max_planned_nodes = 16384;
    std::list<Planned> plans; // the one used last at the back
    std::unordered_multimap<u64, std::list<Planned>::iterator> plan_index;
    size_t planned_tensors = 0;

    static u64 plan_key(const ggml_cgraph *g)
    {
        const size_t n = size_t(g->n_nodes);
        return u64(n) ^ (u64(uintptr_t(g->nodes[0])) >> 4) ^ (u64(uintptr_t(g->nodes[n - 1])) << 16);
    }
    static int32_t uses(const ggml_cgraph *g, const ggml_tensor *t)
    {
        if (!g->use_counts || !g->visited_hash_set.size)
            return -1;
        const size_t at = ggml_hash_find(&g->visited_hash_set, t);
        return at == GGML_HASHSET_FULL || !ggml_bitset_get(g->visited_hash_set.used, at) ? 0 : g->use_counts[at];
    }
    const Planned *planned(const ggml_cgraph *g)
    {
        const size_t n = size_t(g->n_nodes);
        const auto range = plan_index.equal_range(plan_key(g));
        for (auto it = range.first; it != range.second; ++it) {
            const Planned &e = *it->second;
            if (e.nodes != n || memcmp(e.where.data(), g->nodes, n * sizeof(*g->nodes)))
                continue;
            // In the order they were found: a tensor that is not a node is
            // named by one compared before it, so it is there to be read.
            bool same = true;
            for (size_t i = 0; same && i < e.where.size(); ++i)
                same = !memcmp(e.where[i], &e.was[i], sizeof(ggml_tensor)) && uses(g, e.where[i]) == e.uses[i];
            if (same) {
                plans.splice(plans.end(), plans, it->second);
                return &e;
            }
        }
        return nullptr;
    }
    void forget_plans()
    {
        plans.clear();
        plan_index.clear();
        planned_tensors = 0;
    }
    void remember(const ggml_cgraph *g, const std::vector<Step> &steps, const std::vector<size_t> &ends)
    {
        Planned e;
        e.key = plan_key(g);
        e.nodes = size_t(g->n_nodes);
        e.where.assign(g->nodes, g->nodes + e.nodes);
        std::unordered_set<const ggml_tensor *> known(e.where.begin(), e.where.end());
        for (size_t i = 0; i < e.where.size(); ++i) {
            const ggml_tensor *t = e.where[i];
            for (const ggml_tensor *o : t->src)
                if (o && known.insert(o).second)
                    e.where.push_back(o);
            if (t->view_src && known.insert(t->view_src).second)
                e.where.push_back(t->view_src);
        }
        e.was.resize(e.where.size());
        e.uses.resize(e.where.size());
        for (size_t i = 0; i < e.where.size(); ++i) {
            memcpy(&e.was[i], e.where[i], sizeof(ggml_tensor));
            e.uses[i] = uses(g, e.where[i]);
        }
        e.steps = steps;
        e.ends = ends;
        while (!plans.empty() &&
               (plans.size() >= max_plans || planned_tensors + e.where.size() > max_planned_tensors)) {
            const auto range = plan_index.equal_range(plans.front().key);
            for (auto it = range.first; it != range.second; ++it)
                if (it->second == plans.begin()) {
                    plan_index.erase(it);
                    break;
                }
            planned_tensors -= plans.front().where.size();
            plans.pop_front();
        }
        planned_tensors += e.where.size();
        plans.push_back(std::move(e));
        plan_index.emplace(plans.back().key, std::prev(plans.end()));
    }

    // A server may plan a graph without ever encoding it. Observe the
    // successful recorder, shared by synchronous and queued execution.
    // Replays reuse those commands and must not produce new log lines.
    const bool log_q5 = getenv("GGML_AGX_LOG_Q5") != nullptr;
    std::map<const ba_kernel *, std::string> q5_names;
    std::set<std::tuple<const ba_kernel *, u32, u32, u32>> logged_q5;
    int record(const Step &step, bool keep_barrier = true)
    {
        const auto &args = step.args;
        int ret = ba_record_ex(dev, step.kernel, &args, keep_barrier ? 1 : 0);
        if (ret || !log_q5 || logged_q5.size() >= 256)
            return ret;
        auto it = q5_names.find(step.kernel);
        if (it == q5_names.end())
            return ret;
        const auto &name = it->second;
        const u32 k = args.push[0], rows = args.push[3];
        const u32 cols = args.groups[1] * (name.find("_c4") != std::string::npos ? 4 : 1);
        if (logged_q5.emplace(step.kernel, k, rows, cols).second)
            fprintf(stderr, "AGX_Q5 %s k=%u rows=%u cols=%u grid=%ux%u\n", name.c_str(), k, rows,
                    cols, args.groups[0], args.groups[1]);
        return ret;
    }

    void refused(const Step &step, size_t index) const
    {
        for (const auto &[name, kernel] : shaders)
            if (&kernel == step.kernel) {
                const auto *grid = step.args.groups;
                unsigned bound = 0;
                for (unsigned b = 0; b < BA_MAX_BINDINGS; ++b)
                    if (step.args.buffers[b])
                        bound |= 1u << b;
                fprintf(stderr,
                        "AGX failed to encode dispatch %zu (%s grid %u %u %u, "
                        "mask 0x%x, bound 0x%x)\n",
                        index, name.c_str(), grid[0], grid[1], grid[2], kernel.mask, bound);
            }
    }

    ~Device()
    {
        if (dev) {
            cut();
            ba_drain(dev);
            if (staging.cpu_base)
                ba_free(dev, staging.cpu_base, staging.gpu_base, staging.size, staging.handle);
#ifdef BA_G13
            if (dqg_scratch.cpu_base)
                ba_free(dev, dqg_scratch.cpu_base, dqg_scratch.gpu_base, dqg_scratch.size, dqg_scratch.handle);
#endif
        }
        ba_close(dev);
    }

    // All callers hold mutex. Even a rejected submit may have earlier work
    // outstanding. No host access or slot reuse is safe until that retires.
    bool cut()
    {
        if (nopen) {
            const unsigned n = nopen;
            nopen = 0;
            open_bytes = open_work = 0;
            // Never retry a rejected batch or overwrite prior live fences.
            const u64 t0 = timeline.file ? Timeline::now() : 0;
            if (ba_queue_many(dev, open, n))
                failed = true;
            else
                pending = true;
            submitted.fetch_add(1, std::memory_order_release);
            if (timeline.file)
                timeline.add('S', t0, Timeline::now(), n);
        }
        return !failed;
    }
    bool drain()
    {
        cut();
        if (pending) {
            const u64 t0 = timeline.file ? Timeline::now() : 0;
            const int rc = ba_drain(dev);
            if (timeline.file)
                timeline.add('D', t0, Timeline::now());
            pending = ba_busy(dev);
            // Keep retrying an unretired fence on later drains even after
            // the graph failed. Only retired jobs can be checked by the host.
            if (rc || pending || (check && !check(check_arg)))
                failed = true;
        }
        if (cached && !failed) {
            cache.retire(standalone);
            standalone = false;
            controls = 0;
        }
        return !failed;
    }
    void clear_slots()
    {
        used = controls = 0;
        standalone = false;
        slices.clear();
        cache.clear();
    }
    bool invalidate()
    {
        forget_plans();
        if (!drain())
            return false;
        clear_slots();
        return true;
    }
    // Before a submission: waits, oldest first, until fewer than depth are
    // in flight. Fences only: the saved streams of the commands still in
    // flight stay where they are.
    bool throttle(unsigned depth)
    {
        if (depth && (!cut() || ba_throttle(dev, depth)))
            failed = true;
        return !failed;
    }

    // Storage pressure can occur between the outgoing and incoming
    // halves of a reduction. Retire GPU references here, but leave pending
    // set for the transport's completion check at the real synchronization.
    bool retire_slots()
    {
        if (!cut() || ba_drain(dev) || ba_busy(dev)) {
            failed = true;
            return false;
        }
        if (cached) {
            cache.retire();
            controls = 0;
        }
        return true;
    }
    bool reserve(size_t count, bool control, size_t &first)
    {
        if (!cached) {
            if (used + count > max_steps) {
                if (!retire_slots())
                    return false;
                slices.clear();
                used = 0;
            }
            first = used;
            return true;
        }
        if (control) {
            if (controls + count > max_steps && !retire_slots())
                return false;
            first = graph_slots + controls;
            return true;
        }
        return cache.reserve(count, first) || (retire_slots() && cache.reserve(count, first));
    }
    bool queue(const Step *steps, size_t count, bool control, bool defer)
    {
        if (failed || !count || count > max_steps || (!defer && !cut()))
            return false;
        // For same-load comparisons, sample an optional local marker only
        // at idle boundaries. A change starts cold in the same allocation.
        if (!cache_marker.empty() && !pending && !nopen) {
            bool enabled = access(cache_marker.c_str(), F_OK) == 0;
            if (enabled != cached) {
                clear_slots();
                cached = enabled;
                fprintf(stderr, "AGX graph cache %s (marker)\n", cached ? "LRU" : "legacy");
            }
        }
        // A chained packet collects the slices of many reductions. Close it before a stream that would not fit,
        // or that would make the whole job read more than one graph command may. Closing early is always safe.
        size_t bytes = 0, work = 0;
        if (wide) {
            bytes = count * BA_DISPATCH_WORDS * sizeof(u32);
            for (size_t i = 0; i < count; ++i)
                work += steps[i].work;
            if (nopen && (nopen == BA_SPANS_MAX || open_bytes + bytes + BA_END_WORDS * sizeof(u32) > wide ||
                          open_work + work > command_budget) && !cut())
                return false;
        }
        size_t first = 0;
        bool replay = false;
        if (!control) {
            if (cached) {
                replay = cache.find(steps, count, first);
            } else {
                for (const Slice &s : slices) {
                    if (s.steps.size() == count && std::equal(s.steps.begin(), s.steps.end(), steps)) {
                        first = s.first;
                        replay = true;
                        break;
                    }
                }
            }
        }
        unsigned words = unsigned(count * BA_DISPATCH_WORDS);
        if (!control) {
            for (size_t i = 0; i + 1 < count; ++i)
                if (steps[i].no_barrier)
                    --words;
        }
        if (!replay) {
            if (!reserve(count, control, first))
                return false;
            int rc = control ? ba_begin_control(dev, first) : ba_begin(dev, first);
            for (size_t i = 0; !rc && i < count; ++i)
                if ((rc = record(steps[i], control || i + 1 == count || !steps[i].no_barrier)))
                    refused(steps[i], i);
            if (rc) {
                if (cached && !control)
                    cache.release(first, count);
                return false;
            }
            if (!cached) {
                if (!control)
                    slices.push_back({first, {steps, steps + count}});
                used += count;
            } else if (control) {
                controls += count;
            } else {
                cache.remember(first, steps, count);
            }
        }
        if (!control)
            ++(replay ? replayed : recorded);
        if (stats)
            fprintf(stderr, "AGX queued %s %zu dispatches at %zu\n", replay ? "replay" : "record", count,
                    first);
        if (timeline.file) {
            timeline.add('Q', Timeline::now(), 0, u32(first), u32(count), u32(replay) | u32(control) << 1);
            if (!replay && !control) {
                std::map<std::string, unsigned> kinds;
                for (size_t i = 0; i < count; ++i) {
                    const char *name = "?";
                    for (const auto &entry : shaders)
                        if (&entry.second == steps[i].kernel)
                            name = entry.first.c_str();
                    const u32 *g = steps[i].args.groups;
                    ++kinds[std::string(name) + ":" + std::to_string(g[0]) + "," + std::to_string(g[1]) + "," +
                            std::to_string(g[2])];
                }
                timeline.slices += "slice " + std::to_string(first) + " " + std::to_string(count);
                for (const auto &[kind, n] : kinds)
                    timeline.slices += " " + kind + "*" + std::to_string(n);
                timeline.slices += "\n";
            }
        }
        // A deferred graph with no reduction can sit open until a later
        // tensor access. Overlap it with client work on an exact replay.
        // Never split an open packet or submit a control kernel early.
        standalone = (early_cut || !early_marker.empty()) && cached && defer && !control && !pending && !nopen;
        open[nopen++] = {unsigned(first), unsigned(count), words};
        last_packet = submitted.load(std::memory_order_relaxed);
        open_bytes += bytes;
        open_work += work;
        if (standalone && replay && cache.take_standalone() &&
            (early_marker.empty() || access(early_marker.c_str(), F_OK) == 0))
            return cut();
        return (defer && (wide || nopen < ba_batch_limit(dev))) || cut();
    }
    bool init()
    {
        const uint8_t *cur = _binary_pack_bin_start, *end = _binary_pack_bin_end;
        size_t capacity = max_steps;
#ifndef BA_AGX3
        // AGX3 loaders encode only 13 slot bits. Keep the original mappings.
        if (const char *marker = getenv("GGML_AGX_CACHE_MARKER"))
            cache_marker = marker;
        const char *option = getenv("GGML_AGX_CACHE");
        cached = cache_marker.empty() && option && !strcmp(option, "1");
        if (cached || !cache_marker.empty()) {
            if (const char *marker = getenv("GGML_AGX_EARLY_CUT_MARKER"))
                early_marker = marker;
            const char *early = getenv("GGML_AGX_EARLY_CUT");
            early_cut = early && !strcmp(early, "1");
            capacity = graph_slots + max_steps;
        }
#endif
        dev = ba_open(end - cur + 65536, capacity);
        if (!dev)
            return false;
#ifdef BA_G13
        if (!experiments())
            chip_refuses_experiments = true;
#endif
        verify_mask = permitted_verify_mask(dev);
        if (!permits(BA_CACHE)) {
            // A later marker file must not reactivate the cache either.
            cached = early_cut = false;
            cache_marker.clear();
            early_marker.clear();
        } else if (cached || !cache_marker.empty()) {
            fprintf(stderr, "AGX graph cache %s (%zu graph + %zu control slots)\n",
                    cached ? "LRU" : "marker", graph_slots, max_steps);
        }
        while (cur < end) {
            if (size_t(end - cur) < 32 + sizeof(ba_kernel) || cur[31])
                return false;
            const char *name = reinterpret_cast<const char *>(cur);
            auto &k = shaders[name];
            if (log_q5 && (!strncmp(name, "mv_q5_k", 7) || !strncmp(name, "mv_q5k_fast_", 12)))
                q5_names.emplace(&k, name);
            memcpy(&k, cur + 32, sizeof(k));
            cur += 32 + sizeof(k);
            if (size_t(end - cur) < k.code_size || ba_upload(dev, &k, cur))
                return false;
            cur += k.code_size;
        }
        if (shaders.empty())
            return false;
        const char *sc = getenv("GGML_AGX_SELF_CHECK");
        if ((ba_unvalidated(dev) || (sc && !strcmp(sc, "1"))) && !self_check_pack(dev, shaders))
            return false;
        return true;
    }
};
using Owner = std::shared_ptr<Device>;
struct Backend {
    Owner owner;
    bool async;
    bool defer = false;
};
static Backend *instance(ggml_backend_t backend)
{
    if (!backend || !backend->device || backend->device != buft.device)
        return nullptr;
    return static_cast<Backend *>(backend->context);
}
static Owner acquire()
{
    static std::mutex mutex;
    static std::weak_ptr<Device> last;
    std::lock_guard<std::mutex> lock(mutex);
    Owner d = last.lock();
    if (!d) {
        d = std::make_shared<Device>();
        if (!d->init())
            return {};
        last = d;
    }
    return d;
}
struct Buffer {
    Owner owner;
    u64 va;
    void *base;
    u32 handle;
};
static Buffer *storage(ggml_backend_buffer_t b)
{
    return static_cast<Buffer *>(b->context);
}
static bool mapping(Tensor t, ba_mapping *out, const Device *expected)
{
    if (!t || !out || !t->data)
        return false;
    auto b = t->view_src ? t->view_src->buffer : t->buffer;
    if (!b || b->buft != &buft)
        return false;
    auto *s = storage(b);
    size_t off = uintptr_t(t->data) - uintptr_t(s->base);
    if ((expected && s->owner.get() != expected) || off >= b->size || ggml_nbytes(t) > b->size - off)
        return false;
    *out = {s->base, s->va, b->size, off, s->handle, ba_drm_fd(s->owner->dev)};
    return true;
}
// ggml's buffer callbacks cannot return an error. Fail closed on a
// failed fence instead of exposing stale data as a successful read.
static std::unique_lock<std::mutex> host_access(ggml_backend_buffer_t b)
{
    auto &d = *storage(b)->owner;
    std::unique_lock<std::mutex> lock(d.mutex);
    if (!d.drain())
        GGML_ABORT("AGX synchronization failed before CPU buffer access");
    return lock;
}

// GGML_AGX_MM_TILE=<tag>:<BM>:<BN>[:id|:mm][,<second entry>]: cooperative tile for large batches, from a
// pack built with the same tags in GGML_AGX_MM_TILES. ":id" applies an entry to the expert kernels only,
// ":mm" to the dense Q8_0 kernels only; without a suffix it applies to both.
struct MmTile {
    std::string suffix;
    u32 bm = 64, bn = 32;
    bool set = false;
};
// GGML_AGX_IDV_SEL=<tag>: experimental copies of the four-token expert kernels and the four-column head, from
// a pack built with the same tag in GGML_AGX_IDV.
static const std::string &idv_suffix()
{
    static const std::string s = [] {
        const char *e = getenv("GGML_AGX_IDV_SEL");
        return e && *e ? std::string("_") + e : std::string();
    }();
    return s;
}
// GGML_AGX_REGCMAT: register-fed 8x8x8 cooperative-matrix & fast verify kernels (width 4).
// Empty/0 = off; "1"/"all" = q8,sk16,head_rc2,id_half; or comma-separated tokens:
//   q8, sk8, sk16, q8r2sk4 : Q8_0 register-fed 8x8x8 coopmat (with Split-K & Q8_PAIR support)
//   head_rc, head_rc2, head_rc4, hfma4, hfma2 : Q6_K head variants
//   id_half : byte-exact HALF_W4 routed Q4_K gate/up + Q5_K down experts
struct RegCmatCfg {
    bool q8 = false, q8_sk16 = false, q8_r2sk4 = false, id_half = false;
    std::string head_mode; // "", "rc", "rc2", "rc4", "hfma4", "hfma2"
};
static const RegCmatCfg &regcmat_cfg()
{
    static const RegCmatCfg cfg = [] {
        RegCmatCfg c;
        const char *e = getenv("GGML_AGX_REGCMAT");
        if (!e || !*e || !strcmp(e, "0"))
            return c;
        std::string s(e);
        if (s == "1" || s == "all") {
            c.q8 = true;
            c.q8_sk16 = true;
            c.head_mode = "rc2";
            c.id_half = true;
            return c;
        }
        auto has = [&](const char *tok) {
            size_t pos = 0, len = strlen(tok);
            while ((pos = s.find(tok, pos)) != std::string::npos) {
                bool lo = (pos == 0 || s[pos - 1] == ',');
                bool hi = (pos + len == s.size() || s[pos + len] == ',');
                if (lo && hi) return true;
                pos += len;
            }
            return false;
        };
        if (has("q8") || has("sk8") || has("sk16") || has("q8r2sk4")) c.q8 = true;
        if (has("sk16")) c.q8_sk16 = true;
        if (has("q8r2sk4")) c.q8_r2sk4 = true;
        if (has("head_rc")) c.head_mode = "rc";
        if (has("head_rc2")) c.head_mode = "rc2";
        if (has("head_rc4")) c.head_mode = "rc4";
        if (has("hfma4")) c.head_mode = "hfma4";
        if (has("hfma2")) c.head_mode = "hfma2";
        if (has("id_half")) c.id_half = true;
        return c;
    }();
    return cfg;
}

// GGML_AGX_DRAFTV_SEL=<tag>: L4 width-1 draft kernel ablations/variants from GGML_AGX_DRAFTV.
static const std::string &draftv_suffix()
{
    static const std::string s = [] {
        const char *e = getenv("GGML_AGX_DRAFTV_SEL");
        return e && *e ? std::string("_") + e : std::string();
    }();
    return s;
}
static const MmTile &mm_tile(bool expert)
{
    static const std::array<MmTile, 2> tiles = [] {
        std::array<MmTile, 2> t; // [0] dense, [1] expert
        const char *e = getenv("GGML_AGX_MM_TILE");
        for (std::string rest = e ? e : ""; !rest.empty();) {
            const size_t comma = rest.find(',');
            const std::string entry = rest.substr(0, comma);
            rest = comma == std::string::npos ? "" : rest.substr(comma + 1);
            char tag[32], which[8] = "";
            unsigned bm, bn;
            if (sscanf(entry.c_str(), "%31[^:]:%u:%u:%7s", tag, &bm, &bn, which) < 3 || !bm || !bn)
                continue;
            for (int i = 0; i < 2; ++i) {
                if (strcmp(which, i ? "mm" : "id") == 0)
                    continue;
                t[i].suffix = std::string("_") + tag;
                t[i].bm = bm;
                t[i].bn = bn;
                t[i].set = true;
            }
        }
        return t;
    }();
    return tiles[expert];
}

static ggml_backend_buffer_t allocate(ggml_backend_buffer_type_t type, size_t size)
{
    auto d = acquire();
    if (!d || !size || size > (1ull << 35))
        return nullptr;
    std::lock_guard<std::mutex> lock(d->mutex);
    if (d->failed)
        return nullptr;
    u64 va = BA_BUFFERS_VA;
    const size_t bytes = (size + PAGE_BYTES - 1) & ~size_t(PAGE_BYTES - 1);
    for (auto [start, len] : d->ranges) {
        if (va + bytes <= start)
            break;
        va = start + len;
    }
    u32 handle;
    void *base = ba_alloc(d->dev, va, bytes, &handle);
    if (!base)
        return nullptr;
    d->ranges.emplace(va, bytes);
    ggml_backend_buffer_i i{};
    i.free_buffer = [](ggml_backend_buffer_t b) {
        auto *s = storage(b);
        auto d = s->owner;
        std::lock_guard<std::mutex> lock(d->mutex);
        d->invalidate();
        if (ba_free(d->dev, s->base, s->va, b->size, s->handle))
            d->failed = true;
        else
            d->ranges.erase(s->va);
        delete s;
    };
    i.get_base = [](ggml_backend_buffer_t b) { return storage(b)->base; };
    i.get_tensor = [](ggml_backend_buffer_t b, Tensor t, void *p, size_t off, size_t n) {
        auto lock = host_access(b);
        memcpy(p, (char *)t->data + off, n);
    };
    i.set_tensor = [](ggml_backend_buffer_t b, ggml_tensor *t, const void *p, size_t off, size_t n) {
        auto lock = host_access(b);
        memcpy((char *)t->data + off, p, n);
    };
    i.memset_tensor = [](ggml_backend_buffer_t b, ggml_tensor *t, uint8_t v, size_t off, size_t n) {
        auto lock = host_access(b);
        memset((char *)t->data + off, v, n);
    };
    i.clear = [](ggml_backend_buffer_t b, uint8_t v) {
        auto lock = host_access(b);
        memset(storage(b)->base, v, b->size);
    };
    return ggml_backend_buffer_init(type, i, new Buffer{d, va, base, handle}, size);
}

static void dump(const char *tag, Tensor t)
{
    fprintf(stderr, "%s %s %s", tag, ggml_op_desc(t), t->name);
    auto show = [](Tensor x) {
        fprintf(stderr, " %s[%ld,%ld,%ld,%ld](%zu,%zu,%zu,%zu)", ggml_type_name(x->type), x->ne[0],
                x->ne[1], x->ne[2], x->ne[3], x->nb[0], x->nb[1], x->nb[2], x->nb[3]);
    };
    show(t);
    for (auto x : t->src)
        if (x)
            show(x);
    fprintf(stderr, "\n");
}
static u32 ceildiv(u32 n, u32 d)
{
    return n ? (n - 1) / d + 1 : 0;
}
static u32 bits(float f)
{
    u32 x;
    memcpy(&x, &f, 4);
    return x;
}
static float param(Tensor t, int k)
{
    float x;
    memcpy(&x, &t->op_params[k], sizeof(x));
    return x;
}
static const char *format(ggml_type t)
{
    switch (t) {
    case GGML_TYPE_Q4_K:
        return "q4_k";
    case GGML_TYPE_Q5_K:
        return "q5_k";
    case GGML_TYPE_Q6_K:
        return "q6_k";
    case GGML_TYPE_Q8_0:
        return "q8_0";
    case GGML_TYPE_Q4_0:
        return "q4_0";
    case GGML_TYPE_F32:
        return "f32";
    case GGML_TYPE_F16:
        return "f16";
    case GGML_TYPE_BF16:
        return "bf16";
    default:
        return nullptr;
    }
}
#ifdef BA_G13
static bool fast_dense_enabled()
{
    static const bool on = [] {
        const char *e = getenv("GGML_AGX_FAST_DENSE");
        return e && !strcmp(e, "1");
    }();
    return on;
}
// GGML_AGX_ID_Q8_FAST (off by default; needs a pack built with GGML_AGX_ID_Q8_FAST=1):
//   1   routed Q8_0 experts that would take the generic id_q8_0 kernel take id_q8_fast_r4. Each selected
//       expert is still read once per routed slot, but eight rows per 64-thread workgroup share the input
//       loads, instead of one row per 32-thread workgroup.
//   gu  as 1, and gate + up + SwiGLU of one to four tokens become a single launch (id_gu_q8_fast_r2).
static int id_q8_fast_mode()
{
    static const int mode = [] {
        const char *e = getenv("GGML_AGX_ID_Q8_FAST");
        return !e ? 0 : !strcmp(e, "1") ? 1 : !strcmp(e, "gu") ? 2 : 0;
    }();
    return mode;
}

// GGML_AGX_SOLO3: opt-in single-token decode kernels and fusions for G13S, on
// top of GGML_AGX_DENSE_FUSE. "1" enables all of them, a comma-separated list
// some of them, anything else none:
//   post   post_add_rms_mul_w3 for post_add_rms_mul (same bits, fewer waits)
//   norm   norm_rope_w3 and norm_rope_set_rows_w3 (same bits, fewer waits)
//   attn   attn128_w3 and split128_w3: four keys per step, vector loads
//   block  one launch for the query, gate, key and value projections of an
//          attention block, with the gate applied by the attention kernel
enum : unsigned { S3_POST = 1, S3_NORM = 2, S3_ATTN = 4, S3_BLOCK = 8 };
static unsigned solo3()
{
    static const unsigned on = [] {
        const char *e = getenv("GGML_AGX_SOLO3");
        if (!e || !*e)
            return 0u;
        if (!strcmp(e, "1"))
            return unsigned(S3_POST | S3_NORM | S3_ATTN | S3_BLOCK);
        static const struct { const char *name; unsigned bit; } known[] = {
            {"post", S3_POST}, {"norm", S3_NORM}, {"attn", S3_ATTN}, {"block", S3_BLOCK}};
        unsigned bits = 0;
        for (const char *at = e;;) {
            const size_t len = strcspn(at, ",");
            unsigned bit = 0;
            for (const auto &k : known)
                if (strlen(k.name) == len && !strncmp(at, k.name, len))
                    bit = k.bit;
            if (!bit)
                return 0u;
            bits |= bit;
            if (!at[len])
                return bits;
            at += len + 1;
        }
    }();
    return on;
}
// GGML_AGX_FAST_PREFILL=<option>[,<option>...] (off by default; needs a pack built with
// GGML_AGX_FAST_PREFILL=1): dense Q4_K, Q8_0 and Q4_0 products of two or more columns go to the
// register-fed matrix-unit kernels of mmr.comp. A subgroup computes a tile of rows x columns, and a pass
// over the weights serves as many columns as the tile has. Which tiles take the columns of a product, and
// whether row tiles or column groups run along X, is the plan mmr-plan.h has fastest for the shape and
// the column count: its model is fitted to the kernels as timed on an M1 Pro. A product the kernels
// without this switch are modelled faster for keeps them (a matrix of a few hundred rows).
// Q8_0 products of two to four columns with K of 256, 512, 2048, 4096 or 8192 keep the kernels made for
// them, which already read the weights once; of these mv_q8_0_tile4_4 gives way where an 8-column tile is
// modelled a quarter faster (it measured 1.6 times faster on 4096 x 6656).
//   1       the above, for every batch size ("all" is the same)
//   mm      whole tiles of 32 columns stay with mm_* and dense_*; these kernels take a batch below 32
//           columns and the remainder of a larger one. mm=q4k or mm=q8 for one weight format only;
//           all=q4k and all=q8 say the same from the other side (the other format stays with mm_*).
//   fixed   no model, and the same tiles for every product they fit: 16x16 with 16x8 (Q4_K
//           and Q4_0), 32x16 with 32x8 (Q8_0), 16 columns a pass while more than 8 are left, row tiles
//           along X. "mm,fixed" is what "1" was and "fixed" what "all" was.
//   gu      gate, up and SwiGLU of a dense FFN in one kernel (Q4_K and Q4_0); gu=<rows>x<columns> for
//           one tile, in rows of the FFN
//   split   FP16 matrix operands, each activation in two halves, instead of FP32 operands (Q4_K, Q8_0)
//   half    FP16 operands and FP16 activations, the arithmetic of mm_*; only where mm_* is allowed
//   c8      8-column tiles only
//   q4k=<rows>x<columns>, q8=<rows>x<columns>, q40=<rows>x<columns>
//           one tile for all columns of that format, for every product it fits
//   swap, noswap
//           column groups along X and row tiles along Y in every step, or the other way round
//   min=<n> fewest columns taken (default 2)
struct FastPrefillCfg {
    bool on = false, mm_q4k = false, mm_q8 = false, fixed = false, gu = false, wide = true;
    int order = -1; // 0 row tiles along X, 1 column groups along X, -1 the one modelled faster
    u32 prec = 0, min_cols = 2;
    u32 q4k[2] = {}, q8[2] = {}, q40[2] = {}, fused[2] = {}; // rows and columns of a chosen tile
};
static const FastPrefillCfg &fast_prefill_cfg()
{
    static const FastPrefillCfg cfg = [] {
        FastPrefillCfg c;
        const char *e = getenv("GGML_AGX_FAST_PREFILL");
        if (!e || !*e || !strcmp(e, "0"))
            return c;
        c.on = true;
        bool all = false, all_q4k = false, all_q8 = false;
        const std::string s(e);
        for (size_t at = 0; at <= s.size();) {
            const size_t end = std::min(s.find(',', at), s.size());
            const std::string option = s.substr(at, end - at);
            const size_t eq = std::min(option.find('='), option.size());
            const std::string key = option.substr(0, eq);
            u32 *tile = eq == option.size() ? nullptr
                        : key == "q4k" ? c.q4k : key == "q8" ? c.q8 : key == "q40" ? c.q40 : key == "gu" ? c.fused : nullptr;
            u32 rows = 0, cols = 0;
            if (option == "all" || option == "all=q4k" || option == "all=q8") {
                all = true;
                all_q4k |= option != "all=q8";
                all_q8 |= option != "all=q4k";
            } else if (option == "mm" || option == "mm=q4k" || option == "mm=q8") {
                c.mm_q4k |= option != "mm=q8";
                c.mm_q8 |= option != "mm=q4k";
            } else if (option == "fixed")
                c.fixed = true;
            else if (option == "gu")
                c.gu = true;
            else if (option == "split")
                c.prec = 1;
            else if (option == "half")
                c.prec = 2;
            else if (option == "c8")
                c.wide = false;
            else if (option == "swap")
                c.order = 1;
            else if (option == "noswap")
                c.order = 0;
            else if (option.rfind("min=", 0) == 0)
                c.min_cols = std::max(2, atoi(option.c_str() + 4));
            else if (tile && sscanf(option.c_str() + eq + 1, "%ux%u", &rows, &cols) == 2 && rows &&
                     (cols == 8 || cols == 16)) {
                tile[0] = rows;
                tile[1] = cols;
                c.gu |= tile == c.fused;
            } else if (option != "1" && !option.empty())
                fprintf(stderr, "[ggml-agx] GGML_AGX_FAST_PREFILL: unknown option '%s'\n", option.c_str());
            at = end + 1;
        }
        // Naming one format for whole batches leaves the other with mm_*.
        if (all) {
            c.mm_q4k |= !all_q4k;
            c.mm_q8 |= !all_q8;
        }
        if (c.fixed && c.order < 0)
            c.order = 0;
        return c;
    }();
    return cfg;
}

// GGML_AGX_DEQUANT_GEMM (off by default; needs a pack built with GGML_AGX_DEQUANT_GEMM=1): the whole passes
// (32 columns, or 16 with tile=32x16) of a wide batch (64 columns or more, unless the setting says
// otherwise) of a dense Q4_K or Q8_0 matmul go to the decode-once kernels of dqg.comp. They turn the
// weights of a 256-wide block into FP16 once, in a bounded scratch (8 MiB or less), and multiply them with
// every column in a dense FP16 x FP16 -> FP32 matrix-unit loop over activations that were converted to
// FP16 once as well. That is the arithmetic of mm_* (FP16 weights and activations, FP32 sums), so they
// take a product only where mm_* may. The columns left over, narrower batches, short matrices and every
// other format keep the kernels they have, GGML_AGX_FAST_PREFILL's among them.
// "1" (or "auto") takes only the shapes these kernels were faster on when they were timed on an M1 Pro:
// Q4_K matrices at least as tall as they are wide, and Q8_0 matrices of 6144 rows or more, with rows no
// longer than 6656, in whole chunks of 128 columns (dqg_plan::gate, with the measurements). "all" (or
// "force") takes every product that fits, for comparisons. dqg-plan.h has the other options and the
// dispatches.
static const dqg_plan::Options &dqg_cfg()
{
    static const dqg_plan::Options cfg = [] {
        dqg_plan::Options o;
        std::string bad;
        if (!dqg_plan::parse(getenv("GGML_AGX_DEQUANT_GEMM"), o, &bad))
            fprintf(stderr, "[ggml-agx] GGML_AGX_DEQUANT_GEMM: unknown option '%s'; its kernels stay off\n",
                    bad.c_str());
        return o;
    }();
    return cfg;
}
// GGML_AGX_ID_Q4K_V3=1 (off by default; needs a pack built with the same switch): routed Q4_K experts with
// eight slots a token take the binary16-subnormal kernels of id_q4k_v3.comp. id_q4k_v3 handles eight rows of
// one expert per 32-thread workgroup for every token count that the tiled id_mm path does not take, and
// id_gu_q4k_v3 computes an adjacent gate + up + SwiGLU in one launch (expert_gu_q4k_v3 below).
static bool id_q4k_v3_enabled()
{
    static const bool on = [] {
        const char *e = getenv("GGML_AGX_ID_Q4K_V3");
        return e && !strcmp(e, "1");
    }();
    return on;
}
// A switch that is on must not fall back silently: the older kernels give the same numbers more slowly, and a
// check of the new ones would pass without ever running them.
static bool id_q4k_v3_kernels(const Device *dev)
{
    if (dev->shaders.count("id_q4k_v3") && dev->shaders.count("id_gu_q4k_v3"))
        return true;
    fprintf(stderr, "[ggml-agx] GGML_AGX_ID_Q4K_V3=1, but the kernel pack has no id_q4k_v3 and id_gu_q4k_v3: "
                    "build the pack with the same switch\n");
    return false;
}
// The push block of id_q4k_v3.comp: K, two unused words, N, the masks and scales its loop keeps in uniform
// registers (0x000f000f, 0x00f000f0, 0x003f003f, 2^-24, 2^-20), the input shift (3 when the eight slots of a
// token share one input row, 0 when each has its own), the expert count and the ID row stride.
static ba_args id_q4k_v3_args(u32 k, u32 n, u32 inputs, u32 experts, u32 id_stride)
{
    return {{},
            {k, 0, 0, n, 0x000f000fu, 0x00f000f0u, 0x003f003fu, 0x33800000u, 0x35800000u, inputs == 1 ? 3u : 0u,
             experts, id_stride},
            {},
            0};
}
// GGML_AGX_Q36_FAST=1 (off by default; GGML_AGX_ID_Q4K_V3=1 turns it on too unless this is set to 0): the
// one-token Q8_0 K=4096, N=2048 projections (Qwen3.6 and Qwen4 attn_output and ssm_out, Solo only: a Pair
// splits these along K) take mv_q8_fast_r4, which every G13 pack has, instead of the generic mv_q8_0.
// Without the switch they keep the kernel Qwen4 was measured with.
static bool q36_fast_enabled()
{
    static const bool on = [] {
        const char *e = getenv("GGML_AGX_Q36_FAST");
        return e ? !strcmp(e, "1") : id_q4k_v3_enabled();
    }();
    return on;
}
// GGML_AGX_DFLASH_TURBO=1 (off by default; needs a pack built with the same switch): the kernels of
// dflash-turbo.h for the DFlash drafter and Muse, and operations the backend otherwise leaves to the CPU.
// On a chip that refuses the opt-in kernels the switch reads as unset, for supports_op as for compute().
static bool dflash_turbo_enabled()
{
    static const bool on = [] {
        const char *e = getenv("GGML_AGX_DFLASH_TURBO");
        return e && !strcmp(e, "1");
    }();
    return on && !chip_refuses_experiments.load(std::memory_order_relaxed);
}
// GGML_AGX_Q36_TURBO=<option>[,<option>...] (off by default): G13S Qwen3.6-35B-A3B experimental path — fuses
// GDN conv+state+L2, GDN alpha/beta, vectorized direct-state GDN, Z silu*mul, V+K pair, attention output
// gating, shared-gate+residual+norm, routes 1-token dense Q8_0 to mv_q8_fast_r4/r2, enables BN=8
// register-fed matrix-unit routed experts for medium batches (32..255), and lifts verify-width fusion
// caps for prefill.
//   1            enable; Q4_K and Q8_0 id_mmr require k >= 512 && n >= 512 (keeps Solo pp128 and avoids
//                Pair TP2 N=256/K=256 host_reduce PMP DVFS collapse + 1-K-block down overhead)
//   pair_id_mmr  (or "all") also enable Q4_K/Q8_0 id_mmr on TP2-halved widths (k == 256 or n == 256)
//   noidmmr      disable medium-batch id_mmr (keep all other Q36_TURBO fusions and decode wins)
struct Q36TurboCfg {
    bool on = false;
    bool allow_id_mmr = true;
    bool pair_id_mmr = false;
};
static const Q36TurboCfg &q36_turbo_cfg()
{
    static const Q36TurboCfg cfg = [] {
        Q36TurboCfg c;
        const char *e = getenv("GGML_AGX_Q36_TURBO");
        if (!e || !*e || !strcmp(e, "0"))
            return c;
        c.on = true;
        const std::string s(e);
        for (size_t at = 0; at <= s.size();) {
            const size_t end = std::min(s.find(',', at), s.size());
            const std::string opt = s.substr(at, end - at);
            if (opt == "pair_id_mmr" || opt == "all")
                c.pair_id_mmr = true;
            else if (opt == "noidmmr")
                c.allow_id_mmr = false;
            else if (opt != "1" && !opt.empty())
                fprintf(stderr, "[ggml-agx] GGML_AGX_Q36_TURBO: unknown option '%s'\n", opt.c_str());
            at = end + 1;
        }
        return c;
    }();
    // On a chip that refuses the opt-in kernels the switch reads as unset.
    static const Q36TurboCfg off;
    return chip_refuses_experiments.load(std::memory_order_relaxed) ? off : cfg;
}
static bool q36_turbo_enabled() { return q36_turbo_cfg().on; }
// GGML_AGX_ATTN_BATCH=<option>[,<option>...] (off by default; needs a pack built with
// GGML_AGX_ATTN_BATCH=1): G13S batched GQA head_dim=128 FlashAttention using register-fed
// 8x8x8 FP32 matrix-unit ops (attn_batch.comp). Each 4-subgroup workgroup computes 8 queries
// (flattened over GQA group x query tokens per KV head), sharing each KV read across all 8.
//   1        enable (default BN=16: attn128_batch / split128_batch, min_n=2, split enabled)
//   bn8      use the 104-half-register BN=8 kernels (attn128_batch8 / split128_batch8)
//   bn16     use the BN=16 kernels (default)
//   nosplit  disable split-KV merge
//   split    always split when L >= 256 and scratch permits
//   min=<n>  fewest query tokens taken (default 2, >= 1)
struct AttnBatchCfg {
    bool on = false, bn8 = false, allow_split = true, force_split = false;
    u32 min_n = 2;
};
static const AttnBatchCfg &attn_batch_cfg()
{
    static const AttnBatchCfg cfg = [] {
        AttnBatchCfg c;
        const char *e = getenv("GGML_AGX_ATTN_BATCH");
        if (!e || !*e || !strcmp(e, "0"))
            return c;
        c.on = true;
        const std::string s(e);
        for (size_t at = 0; at <= s.size();) {
            const size_t end = std::min(s.find(',', at), s.size());
            const std::string option = s.substr(at, end - at);
            if (option == "bn8")
                c.bn8 = true;
            else if (option == "bn16")
                c.bn8 = false;
            else if (option == "nosplit") {
                c.allow_split = false;
                c.force_split = false;
            } else if (option == "split") {
                c.allow_split = true;
                c.force_split = true;
            } else if (option.rfind("min=", 0) == 0) {
                c.min_n = u32(std::max(1, atoi(option.c_str() + 4)));
            } else if (option != "1" && !option.empty()) {
                fprintf(stderr, "[ggml-agx] GGML_AGX_ATTN_BATCH: unknown option '%s'\n", option.c_str());
            }
            at = end + 1;
        }
        return c;
    }();
    // On a chip that refuses the opt-in kernels the switch reads as unset.
    static const AttnBatchCfg off;
    return chip_refuses_experiments.load(std::memory_order_relaxed) ? off : cfg;
}
#else
static bool dflash_turbo_enabled() { return false; }
static constexpr bool q36_turbo_enabled() { return false; }
#endif

struct Plan {
    Device *dev = nullptr; // nullptr for supports_op, before tensor allocation
    std::vector<Step> steps;
    bool allow_fusion = true;
    bool valid = true;
    u64 addr(Tensor t)
    {
        if (!dev)
            return 0;
        ba_mapping m;
        if (!mapping(t, &m, dev)) {
            valid = false;
            return 0;
        }
        return m.gpu_base + m.offset;
    }
    bool emit(const std::string &name, const ba_args &args, size_t work = 0)
    {
        if (!dev)
            return true;
        auto it = dev->shaders.find(name);
        if (!valid || it == dev->shaders.end())
            return false;
        if (trace)
            fprintf(stderr, "AGX emit %s g=%u,%u,%u\n", name.c_str(), args.groups[0], args.groups[1], args.groups[2]);
        steps.push_back({&it->second, args, work});
        return true;
    }
    bool node(Tensor t);
#ifdef BA_G13
    // The kernels of mmr.comp in the pack as a mask over mmr_plan::tiles, by operand precision.
    u32 mmr_masks[3] = {};
    bool mmr_listed[3] = {};
    // What a product with weights of `type` asks of mmr-plan.h, except its columns. fmt stays 0 where
    // these kernels cannot take the product. `fused`: gate, up and SwiGLU in one kernel.
    mmr_plan::Request mmr_request(ggml_type type, u32 k, u32 n, bool allow_half, bool fused = false)
    {
        const FastPrefillCfg &fp = fast_prefill_cfg();
        mmr_plan::Request r;
        const int fmt = type == GGML_TYPE_Q4_K ? mmr_plan::Q4_K
                        : type == GGML_TYPE_Q8_0 ? mmr_plan::Q8_0 : type == GGML_TYPE_Q4_0 ? mmr_plan::Q4_0 : 0;
        if (!fp.on || !dev || !dev->experiments() || !fmt || k % mmr_plan::k_multiple(fmt) ||
            (fused && fmt == mmr_plan::Q8_0))
            return r;
        // Q4_0 and the fused kernels have FP32 operands only, and FP16 activations need leave.
        const u32 prec = fmt == mmr_plan::Q4_0 || fused || (fp.prec == 2 && !allow_half) ? 0 : fp.prec;
        if (!mmr_listed[prec]) {
            mmr_masks[prec] = mmr_plan::available(prec, [&](const std::string &name) { return dev->shaders.count(name) != 0; });
            mmr_listed[prec] = true;
        }
        bool any = false;
        for (u32 i = 0; i < mmr_plan::tile_count; ++i)
            any = any || (mmr_plan::tiles[i].fmt == fmt && mmr_plan::tiles[i].gu == fused && (mmr_masks[prec] >> i & 1));
        if (!any) {
            static bool warned[2][3];
            bool &w = warned[fused][fmt == mmr_plan::Q4_K ? 0 : fmt == mmr_plan::Q8_0 ? 1 : 2];
            if (!w)
                fprintf(stderr, "[ggml-agx] GGML_AGX_FAST_PREFILL is set, but the kernel pack has no %s: build the "
                                "pack with GGML_AGX_FAST_PREFILL=1\n",
                        mmr_plan::name({fmt, 16, 8, fused, false, 0, {}, {}, {}}, prec).c_str());
            w = true;
            return r;
        }
        r.fmt = fmt;
        r.k = k;
        r.n = n;
        r.prec = prec;
        r.available = mmr_masks[prec];
        r.gu = fused;
        r.wide = fp.wide;
        r.order = fp.order;
        r.fixed = fp.fixed;
        const u32 *chosen = fused ? fp.fused : fmt == mmr_plan::Q4_K ? fp.q4k : fmt == mmr_plan::Q8_0 ? fp.q8 : fp.q40;
        r.rows = chosen[0];
        r.tile_cols = chosen[1];
        return r;
    }
    // The steps of a plan. w are the weights (up: the second matrix of a fused kernel), `bytes` those of
    // one matrix, x and y the first column of the activations and of the results. Each step stays
    // within the command budget.
    bool mmr_emit(const mmr_plan::Choice &plan, u32 prec, u64 w, u64 x, u64 y, u64 up, u32 k, u32 n, size_t bytes)
    {
        u32 first = 0;
        for (const mmr_plan::Part &part : plan.parts) {
            const mmr_plan::Tile &t = *part.tile;
            const size_t pass = bytes * (t.gu ? 2 : 1); // what one column group reads
            const u32 step = t.cols * u32(std::min(std::max(size_t(1), command_budget / pass), size_t(1) << 16));
            const u32 tiles = n / t.rows;
            for (const u32 end = first + part.cols; first < end;) {
                const u32 batch = std::min(step, end - first), groups = ceildiv(batch, t.cols);
                ba_args mm = {{w, x + size_t(first) * k * 4, y + size_t(first) * n * 4, up},
                              // The 20-word push block of mmr_push.glsl.
                              {k, n, batch, k / 4, n, part.swap, 0x000f000fu, 0x0f0f0f0fu, 0x30303030u,
                               0x4b800000u, 0x4b800000u, 0x3a000000u, 0, 0x35000000u, 0, 0x00f000f0u,
                               0xf000f000u, 0x49800000u, 0x000003f0u, 0x37000000u},
                              {part.swap ? groups : tiles, part.swap ? tiles : groups, 1},
                              0};
                if (!emit(mmr_plan::name(t, prec), mm, size_t(groups) * pass))
                    return false;
                first += batch;
            }
        }
        return true;
    }
    // The plan of dqg-plan.h for a product, or null where GGML_AGX_DEQUANT_GEMM's kernels do not take it:
    // the setting, the shape, a pack without them, a product whose FP32 operands may not be rounded to
    // FP16 (`half`: what mm_* needs too), or a scratch that cannot hold a plan or cannot be had. The
    // pointer is good until the next call.
    const dqg_plan::Plan *dqg_for(ggml_type type, u32 k, u32 n, u32 cols, size_t bytes, bool half)
    {
        const dqg_plan::Options &o = dqg_cfg();
        dqg_plan::Request r;
        r.fmt = type == GGML_TYPE_Q4_K ? dqg_plan::Q4_K : type == GGML_TYPE_Q8_0 ? dqg_plan::Q8_0 : 0;
        r.k = k;
        r.n = n;
        r.cols = cols;
        r.bytes = bytes;
        if (!o.on || !dev || !dev->experiments() || !valid || !half || !dqg_plan::wanted(r, o))
            return nullptr;
        // The conversion and the fused kernel, or the kernels of the slab mode, with the setting's tile.
        const bool x32 = o.slab && o.x32;
        const u32 tile = dqg_plan::tile(o);
        const int needed[] = {x32 ? dqg_plan::DECODE : dqg_plan::XH, o.slab ? dqg_plan::DECODE : dqg_plan::FUSED,
                              x32 ? dqg_plan::MULTIPLY_X32 : o.slab ? dqg_plan::MULTIPLY : dqg_plan::XH};
        for (int kernel : needed) {
            if (!dev->shaders.count(dqg_plan::name(kernel, r.fmt, tile))) {
                static bool warned;
                if (!warned)
                    fprintf(stderr, "[ggml-agx] GGML_AGX_DEQUANT_GEMM is set, but the kernel pack has no %s: build "
                                    "the pack with GGML_AGX_DEQUANT_GEMM=1\n", dqg_plan::name(kernel, r.fmt, tile));
                warned = true;
                return nullptr;
            }
        }
        auto &plans = dev->dqg_plans;
        const std::array<u64, 4> key = {{u64(r.fmt), u64(k) << 32 | n, cols, bytes}};
        auto it = plans.find(key);
        if (it == plans.end()) {
            if (plans.size() >= 64)
                plans.clear();
            it = plans.emplace(key, dqg_plan::plan(r, o, command_budget)).first;
        }
        if (it->second.launches.empty() || !dev->dqg_scratch_va(o.scratch))
            return nullptr;
        return &it->second;
    }
    // The steps of such a plan: w the weights, x and y the first column of the activations and of the
    // results.
    bool dqg_emit(const dqg_plan::Plan &plan, u64 w, u64 x, u64 y)
    {
        const u64 bases[] = {0, w, x, y, dev->dqg_scratch_va(dqg_cfg().scratch)};
        for (const dqg_plan::Launch &l : plan.launches) {
            ba_args args{};
            for (int b = 0; b < 4; ++b)
                if (l.buffers[b].base != dqg_plan::NONE)
                    args.buffers[b] = bases[l.buffers[b].base] + l.buffers[b].offset;
            memcpy(args.push, &l.push, sizeof l.push);
            memcpy(args.groups, l.groups, sizeof args.groups);
            if (!emit(dqg_plan::name(l.kernel, plan.fmt, l.tile), args, l.work))
                return false;
        }
        return true;
    }
#endif
#ifndef BA_AGX3
    bool pair_q8(const ba_args &next, size_t bytes)
    {
        static const char *option = getenv("GGML_AGX_Q8_PAIR");
        if (!allow_fusion || !option || strcmp(option, "1") || !valid || steps.empty())
            return false;
        Step &last = steps.back();
        auto &a = last.args;
        const u32 n = next.push[3];
        if (a.push[0] != 2048 || a.push[3] != n || a.buffers[1] != next.buffers[1])
            return false;
        const RegCmatCfg &rc = regcmat_cfg();
        const bool rc_pair = rc.q8 && !rc.q8_r2sk4;
        const std::string tile_name = rc_pair
            ? (rc.q8_sk16 ? "mv_rc_q8_2048_r1_sk16" : "mv_rc_q8_2048_r1_sk8")
            : "mv_q8_0_tile4_2";
        const std::string pair_name = rc_pair
            ? (rc.q8_sk16 ? "mv_rc_q8_2048_pair_sk16" : "mv_rc_q8_2048_pair_sk8")
            : (n == 512 ? "mv_q8_0_pair_512" : "mv_q8_0_pair_256");
        auto tile = dev->shaders.find(tile_name);
        auto pair = dev->shaders.find(pair_name);
        if (tile == dev->shaders.end() || last.kernel != &tile->second || pair == dev->shaders.end())
            return false;
        // Both outputs remain observable. An allocator can reuse the
        // first projection's storage, so prove that both writes are safe
        // with respect to every read and to each other before combining.
        const size_t out = n * 4 * sizeof(float);
        auto overlap = [out](u64 dst, u64 ptr, size_t size) {
            return dst < ptr + size && ptr < dst + out;
        };
        const auto *b = next.buffers;
        if (overlap(a.buffers[2], b[2], out))
            return false;
        for (u64 dst : {a.buffers[2], b[2]})
            if (overlap(dst, a.buffers[0], bytes) || overlap(dst, b[0], bytes) ||
                overlap(dst, b[1], 2048 * 4 * sizeof(float)))
                return false;
        last.kernel = &pair->second;
        last.work += bytes;
        a.buffers[3] = b[0];
        a.buffers[4] = b[2];
        a.groups[0] = rc_pair ? (n / 8) : (n / (n == 512 ? 4 : 2));
        a.groups[1] = 2;
        return true;
    }
#endif
};

// ggml_mul_mat_ext puts its optional scales after the two operands.
// ggml_mul_mat_id_ext inserts expert IDs before those scales. Fused and
// standalone projections must agree on which inputs they can consume.
static bool has_matmul_scales(Tensor t)
{
    return (t->op == GGML_OP_MUL_MAT && t->src[2]) || t->src[3] || t->src[4];
}

bool Plan::node(Tensor t)
{
    if (ggml_is_empty(t) || t->op == GGML_OP_NONE || t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE ||
        t->op == GGML_OP_RESHAPE || t->op == GGML_OP_TRANSPOSE)
        return true;
    Tensor a = t->src[0], b = t->src[1], c = t->src[2];
    if (!a || ggml_nelements(t) > UINT32_MAX)
        return false;
    const bool fp = a->type == GGML_TYPE_F32 && t->type == GGML_TYPE_F32;
    const char *fmt = format(a->type);
    u32 k = a->ne[0], n = a->ne[1], rows = ggml_nrows(a);
    if (t->op == GGML_OP_MUL_MAT || t->op == GGML_OP_MUL_MAT_ID) {
        bool id = t->op == GGML_OP_MUL_MAT_ID;
        // Batched 3D/4D F32 MUL_MAT (e.g., DFlash2 selector transition scoring [256,16,n_pos]).
        if (dflash_turbo_enabled() && !id && !ggml_is_matrix(a) && !has_matmul_scales(t) &&
            a->type == GGML_TYPE_F32 && b->type == GGML_TYPE_F32 && t->type == GGML_TYPE_F32 &&
            a->ne[0] == b->ne[0] && t->ne[0] == a->ne[1] && t->ne[1] == b->ne[1] &&
            t->ne[2] == b->ne[2] && t->ne[3] == b->ne[3] &&
            a->ne[2] > 0 && a->ne[3] > 0 && b->ne[2] % a->ne[2] == 0 && b->ne[3] % a->ne[3] == 0 &&
            a->nb[0] == 4 && b->nb[0] == 4 && t->nb[0] == 4 &&
            !(a->nb[1] % 4) && !(a->nb[2] % 4) && !(a->nb[3] % 4) &&
            !(b->nb[1] % 4) && !(b->nb[2] % 4) && !(b->nb[3] % 4) &&
            !(t->nb[1] % 4) && !(t->nb[2] % 4) && !(t->nb[3] % 4) &&
            ggml_nelements(a) <= UINT32_MAX && ggml_nelements(b) <= UINT32_MAX &&
            a->ne[1] <= 65535 && b->ne[1] <= 65535 && b->ne[2] * b->ne[3] <= 65535) {
            if (!dev)
                return true;
            ba_args bm = {{addr(a), addr(b), addr(t)},
                          {u32(a->ne[0]), u32(a->ne[1]), u32(b->ne[1]), u32(b->ne[2]),
                           u32(b->ne[2] / a->ne[2]), u32(b->ne[3] / a->ne[3]),
                           u32(a->nb[1] / 4), u32(a->nb[2] / 4), u32(a->nb[3] / 4),
                           u32(b->nb[1] / 4), u32(b->nb[2] / 4), u32(b->nb[3] / 4),
                           u32(t->nb[1] / 4), u32(t->nb[2] / 4), u32(t->nb[3] / 4)},
                          {u32(a->ne[1]), u32(b->ne[1]), u32(b->ne[2] * b->ne[3])},
                          0};
            return emit("mm_f32_batched", bm, size_t(a->ne[0]) * a->ne[1] * b->ne[1] * b->ne[2] * b->ne[3] * 4);
        }
        // No implicit scales or unaligned descriptor bases for packed matvec.
        if (has_matmul_scales(t) || a->view_offs % 16 || b->view_offs % 16 ||
            t->view_offs % 16 || (id && (c->view_offs % 16)))
            return false;
        if (!fmt || b->type != GGML_TYPE_F32 || t->type != GGML_TYPE_F32 || k % 4 ||
            !ggml_is_contiguous(a) || !ggml_is_contiguous(b) || !ggml_is_contiguous(t) ||
            ggml_nelements(a) > UINT32_MAX || ggml_nelements(b) > UINT32_MAX)
            return false;
        if (id) {
            if (c->type != GGML_TYPE_I32 || c->nb[0] != 4 || c->nb[1] % 4 || b->ne[3] != 1 ||
                a->ne[3] != 1)
                return false;
        } else if (!ggml_is_matrix(a))
            return false;
        if (!dev)
            return true;
        u32 rm =
            (a->type == GGML_TYPE_Q4_K || a->type == GGML_TYPE_Q5_K || a->type == GGML_TYPE_Q6_K) ? 2 : 1;
        ba_args args = {{addr(a), addr(b), addr(t), addr(b), addr(b)},
                        {k, k, k, n, id ? k * n : 0, k, n, 0, 0, 1, 1, 1, 1},
                        {ceildiv(n, rm), u32(ggml_nrows(b)), 1},
                        0};
        const std::string shader = std::string(id ? "id_" : "mv_") + fmt;
        u32 slots = 1, tokens = ggml_nrows(b);
        if (id) {
            args.buffers[5] = addr(c);
            slots = c->ne[0];
            tokens = c->ne[1];
            args.push[5] = b->ne[1] * k;
            args.push[6] = slots * n;
            args.push[8] = slots;
            args.push[9] = b->ne[1];
            args.push[10] = a->ne[2];
            args.push[11] = c->nb[1] / 4;
        }
        static const bool coop = getenv("GGML_AGX_DISABLE_MM") == nullptr;
        const auto src_prec = ggml_prec_get_src(t, 1);
        const bool allow_half = src_prec == GGML_PREC_UNDEFINED || src_prec == GGML_PREC_F16;
        static const char *mm_id = getenv("GGML_AGX_MM_ID");
        static const bool indexed_mm = !mm_id || strcmp(mm_id, "0") != 0;
        static const char *wide_id = getenv("GGML_AGX_MM_ID_2048");
        static const u32 max_group = wide_id && !strcmp(wide_id, "1") ? 2048 : 1024;
        // GGML_AGX_ID_MM_Q8=1 (off by default; needs a pack built with the same switch): Q8_0 experts take the
        // tiled path below too. Without it a Q8_0 expert matmul of a large batch falls through to the generic
        // id_q8_0 kernel at the end of this branch, which reads one whole expert per routed (token, slot):
        // 8 x tokens passes instead of about experts + 8 x tokens / 32.
        static const bool id_mm_q8 = [] {
            const char *e = getenv("GGML_AGX_ID_MM_Q8");
            return e && !strcmp(e, "1");
        }();
        // A switch that is on must not fall back silently: the generic path gives the same numbers four to
        // eleven times slower, and a check of the tiled kernel would pass without ever running it.
        if (id_mm_q8 && id && a->type == GGML_TYPE_Q8_0 && !dev->shaders.count("id_mm_q8_0")) {
            fprintf(stderr, "[ggml-agx] GGML_AGX_ID_MM_Q8=1, but the kernel pack has no id_mm_q8_0: build the "
                            "pack with the same switch\n");
            return false;
        }
#ifdef BA_G13
        // The same rule for GGML_AGX_ID_Q8_FAST: both kernels come from one pack switch.
        const bool id_q8_fast = id_q8_fast_mode() && dev->experiments() && id && a->type == GGML_TYPE_Q8_0;
        if (id_q8_fast && (!dev->shaders.count("id_q8_fast_r4") ||
                           (id_q8_fast_mode() == 2 && !dev->shaders.count("id_gu_q8_fast_r2")))) {
            fprintf(stderr, "[ggml-agx] GGML_AGX_ID_Q8_FAST is set, but the kernel pack has no id_q8_fast_r4 / "
                            "id_gu_q8_fast_r2: build the pack with GGML_AGX_ID_Q8_FAST=1\n");
            return false;
        }
#else
        constexpr bool id_q8_fast = false;
#endif
#ifdef BA_G13
        // GGML_AGX_TILE_Q4_0=1 (off by default; needs a pack built with the same switch): a dense Q4_0 product
        // of four or more columns takes the four-column tile, as Q4_K, Q6_K, Q8_0 and F32 do, instead of one
        // weight pass per column. DFlash drafts are Q4_0 and multiply n_max + 1 columns at once.
        static const bool tile_q4_0_on = [] {
            const char *e = getenv("GGML_AGX_TILE_Q4_0");
            return e && !strcmp(e, "1");
        }();
        const bool tile_q4_0 = tile_q4_0_on && dev->experiments() && !id && a->type == GGML_TYPE_Q4_0;
        if (tile_q4_0 && !dev->shaders.count("tile_q4_0")) {
            fprintf(stderr, "[ggml-agx] GGML_AGX_TILE_Q4_0=1, but the kernel pack has no tile_q4_0: build the "
                            "pack with the same switch\n");
            return false;
        }
#else
        constexpr bool tile_q4_0 = false;
#endif
        // Reuse each expert across a tile of 32 routed input vectors. With
        // too few tokens the padding per active expert dominates the work.
        if (indexed_mm && id && coop && allow_half && slots == 8 && tokens >= 32 &&
            tokens >= a->ne[2] && tokens <= max_group && (b->ne[1] == 1 || b->ne[1] == slots) &&
            n % 64 == 0 && k % 256 == 0 &&
            (a->type == GGML_TYPE_Q4_K || a->type == GGML_TYPE_Q5_K || a->type == GGML_TYPE_Q6_K ||
             (id_mm_q8 && a->type == GGML_TYPE_Q8_0 && dev->shaders.count("id_mm_q8_0"))) &&
            !((args.buffers[0] | args.buffers[1] | args.buffers[2] | args.buffers[5]) % 16) &&
            ggml_nbytes(c) / 4 <= UINT32_MAX && size_t(k) * n * slots * tokens <= command_budget &&
            ba_prepare_scratch(dev->dev) == 0) {
            u32 experts = a->ne[2], inputs = b->ne[1];
            const MmTile &mt = mm_tile(true);
            // The alternative tiles exist for the K-quant expert kernels only.
            const bool alt = mt.set && n % mt.bm == 0 && a->type != GGML_TYPE_Q8_0;
            const u32 bm = alt ? mt.bm : 64, bn = alt ? mt.bn : 32;
            const std::string suffix = alt ? mt.suffix : std::string();
            // One ID buys the first tile per expert, then 32 more per tile.
            // Scratch holds a count, two words per tile and the sorted IDs.
            u32 tiles = experts + (slots * tokens - experts) / bn, ids_offset = 1 + 2 * tiles;
            if ((ids_offset + tiles * bn) * sizeof(u32) > BA_SCRATCH_BYTES)
                return false;
            ba_args prep = {{args.buffers[5], BA_SCRATCH_VA, args.buffers[2]},
                            {slots, tokens, 1, args.push[11], 0, experts, 0, 0, bn, ids_offset, n, n, n * slots},
                            {1, 1, 1}, 0};
            ba_args mm = {{args.buffers[0], args.buffers[1], args.buffers[2], args.buffers[5], BA_SCRATCH_VA},
                          {n, tokens, k, k, k, n, k * n, k * inputs, n * slots, slots, tokens,
                           args.push[11], inputs, experts, ids_offset},
                          {n / bm, tiles, 1}, 0};
            return emit("prep8", prep) &&
                   emit(std::string("id_mm_") + fmt + suffix, mm, ggml_row_size(a->type, k) * n * tiles);
        }
#ifdef BA_G13
        // GGML_AGX_Q36_TURBO=1: medium-batch grouped BN=8 register-fed matrix-unit routed experts
        // (32 <= tokens < experts for Q4_K, or Q8_0 up to max_group when !id_mm_q8; both require
        // k >= 512 && n >= 512 unless pair_id_mmr is set).
        const Q36TurboCfg &q36 = q36_turbo_cfg();
        if (q36.on && q36.allow_id_mmr && indexed_mm && id && coop && slots == 8 && tokens >= 32 &&
            tokens <= max_group && (b->ne[1] == 1 || b->ne[1] == slots) &&
            (q36.pair_id_mmr || (k >= 512 && n >= 512)) &&
            ((a->type == GGML_TYPE_Q4_K && tokens < a->ne[2] && k % 256 == 0 && n % 16 == 0) ||
             (a->type == GGML_TYPE_Q8_0 && (tokens < a->ne[2] || !id_mm_q8) && k % 32 == 0 && n % 32 == 0)) &&
            ggml_nbytes(a) <= UINT32_MAX && ggml_nbytes(b) <= UINT32_MAX && ggml_nbytes(t) <= UINT32_MAX &&
            ggml_nbytes(c) / 4 <= UINT32_MAX &&
            !((args.buffers[0] | args.buffers[1] | args.buffers[2] | args.buffers[5]) % 16) &&
            ba_prepare_scratch(dev->dev) == 0) {
            const u32 experts = a->ne[2], inputs = b->ne[1];
            const u32 active_max = std::min(experts, slots * tokens);
            const u32 tiles = active_max + (slots * tokens - active_max) / 8u;
            const u32 ids_offset = 1u + 2u * tiles;
            const size_t work = ggml_row_size(a->type, k) * n * tiles;
            if ((ids_offset + tiles * 8u) * sizeof(u32) <= BA_SCRATCH_BYTES && work <= command_budget) {
                const bool is_q4k = a->type == GGML_TYPE_Q4_K;
                ba_args prep = {{args.buffers[5], BA_SCRATCH_VA, args.buffers[2]},
                                {slots, tokens, 1u, args.push[11], 0u, experts, 0u, 0u, 8u, ids_offset,
                                 n, n, n * slots},
                                {1u, 1u, 1u},
                                0};
                ba_args mm = {{args.buffers[0], args.buffers[1], args.buffers[2], 0, BA_SCRATCH_VA},
                              {k, n, slots, inputs, ids_offset, 0x000f000fu, 0x0f0f0f0fu, 0x30303030u, 0x4b800000u},
                              {n / (is_q4k ? 16u : 32u), tiles, 1u},
                              0};
                return emit("prep8", prep) &&
                       emit(is_q4k ? "id_mmr_q4k_16x8" : "id_mmr_q8_32x8", mm, work);
            }
        }
        // GGML_AGX_ID_Q4K_V3=1: every routed Q4_K product left by the tiled path above. This replaces the
        // one-token kernels (id_q4_k_<K>_<rows>, _p1), the two-to-four-token tiles (_b2, _w4, ...) and the
        // generic id_q4_k of larger batches. Every byte offset the kernel forms fits 32 bits.
        if (id_q4k_v3_enabled() && dev->experiments() && id && a->type == GGML_TYPE_Q4_K && slots == 8 &&
            k % 256 == 0 && n % 8 == 0 &&
            (b->ne[1] == 1 || b->ne[1] == slots) && c->nb[1] % 16 == 0 && ggml_nbytes(a) <= UINT32_MAX &&
            ggml_nbytes(b) <= UINT32_MAX && ggml_nbytes(t) <= UINT32_MAX && ggml_nbytes(c) <= UINT32_MAX &&
            !((args.buffers[0] | args.buffers[1] | args.buffers[2] | args.buffers[5]) % 16)) {
            if (!id_q4k_v3_kernels(dev))
                return false;
            const u32 inputs = b->ne[1];
            const size_t per_token = ggml_row_size(a->type, k) * n * slots;
            const size_t limit = std::max(size_t(1), command_budget / per_token);
            ba_args v3 = id_q4k_v3_args(k, n, inputs, a->ne[2], c->nb[1] / 4);
            v3.buffers[0] = args.buffers[0];
            v3.buffers[1] = args.buffers[1];
            v3.buffers[2] = args.buffers[2];
            v3.buffers[5] = args.buffers[5];
            v3.groups[0] = n / 8;
            v3.groups[2] = 1;
            for (u32 first = 0; first < tokens;) {
                const u32 batch = std::min(limit, size_t(tokens - first));
                v3.groups[1] = batch * slots;
                if (!emit("id_q4k_v3", v3, batch * per_token))
                    return false;
                v3.buffers[1] += size_t(batch) * inputs * k * 4;
                v3.buffers[2] += size_t(batch) * slots * n * 4;
                v3.buffers[5] += size_t(batch) * c->nb[1];
                first += batch;
            }
            return true;
        }
#endif
        // Compile only measured expert widths. Keep arbitrary sizes, tails
        // and prefill on the generic indexed path.
        static const bool packed = getenv("GGML_AGX_DISABLE_EXPERT") == nullptr;
        static const bool small = getenv("GGML_AGX_DISABLE_SMALL_BATCH") == nullptr;
        if (packed && id && (b->ne[1] == 1 || b->ne[1] == slots) &&
            !(args.buffers[0] % 4) && !(args.buffers[1] % 16) &&
            ((k == 2048 && (a->type == GGML_TYPE_Q4_K || a->type == GGML_TYPE_Q5_K)) ||
             ((k == 256 || k == 512) && (a->type == GGML_TYPE_Q5_K || a->type == GGML_TYPE_Q6_K)))) {
#ifdef BA_AGX3
            const u32 block = k == 2048 && a->type == GGML_TYPE_Q5_K ? 1 : 2;
#else
            const u32 block = k == 2048 ? 1 : (k == 512 ? 4 : 8);
#endif
            if (small && slots == 8 && tokens >= 2 && tokens <= 4 && (k != 256 || n % 2 == 0) &&
                ggml_nbytes(c) / sizeof(int32_t) <= UINT32_MAX) {
                // One 32-lane ballot covers all slots. Worst-case traffic
                // counts each selected expert separately, even on overlap.
                args.push[12] = tokens;
                const RegCmatCfg &rc = regcmat_cfg();
                if (rc.id_half && tokens == 4 && !(args.buffers[0] % 16)) {
                    std::string rname;
                    u32 tile_rows = 0;
                    if (a->type == GGML_TYPE_Q4_K && k == 2048) { rname = "id_q4_k_2048_w4_half"; tile_rows = 4; }
                    else if (a->type == GGML_TYPE_Q5_K && k == 256) { rname = "id_q5_k_256_b8_half"; tile_rows = 8; }
                    if (!rname.empty() && tile_rows && n % tile_rows == 0 && dev->shaders.count(rname)) {
                        args.groups[0] = n / tile_rows;
                        args.groups[1] = slots * tokens;
                        return emit(rname, args, ggml_row_size(a->type, k) * n * slots * tokens);
                    }
                }
                static const bool grouped = getenv("GGML_AGX_GROUP_EXPERTS") != nullptr;
#ifdef BA_AGX3
                const u32 tile = k == 512 && a->type == GGML_TYPE_Q5_K ? 4 : 2;
#else
                // Two gate/up rows amortize activation loads across routed slots.
                const u32 tile = k == 2048 && tokens == 4 ? 2 : block;
#endif
                // Q4_K and Q5_K batch tiles read a 16-byte block header.
                const bool share = grouped || n % tile != 0 ||
                                   (a->type != GGML_TYPE_Q6_K && args.buffers[0] % 16);
                args.groups[0] = n / (share ? (k == 256 ? 2 : 1) : tile);
                args.groups[1] = slots * tokens;
                // Optional vectorized scalar-Q6Block down projection (GGML_AGX_Q6_DOWN_OCC=f32|hfma|phfma).
                {
                    static const char *q6d = getenv("GGML_AGX_Q6_DOWN_OCC");
                    if (q6d && *q6d && !share && a->type == GGML_TYPE_Q6_K && k == 256 && n % 8 == 0 &&
                        b->ne[1] == 8 && (tokens == 4 || (tokens == 1 && strcmp(q6d, "phfma") != 0))) {
                        const std::string qname = std::string("id_q6_k_256_occ_") + q6d;
                        if (dev->shaders.count(qname)) {
                            args.groups[0] = n / 8;
                            return emit(qname, args, ggml_row_size(a->type, k) * n * slots * tokens);
                        }
                    }
                }
#ifndef BA_AGX3
                // Exact four-token tensor-rank shapes only. The explicit
                // grouped selector and unaligned-header fallback take priority.
                static const char *w4 = getenv("GGML_AGX_EXPERTS_W4");
                static const bool adaptive = w4 && !strcmp(w4, "adaptive");
                static const bool verify = adaptive || (w4 && !strcmp(w4, "1"));
                if (verify && !share && tokens == 4 && a->ne[2] == 256) {
                    const bool gate = k == 2048 && n == 256 && b->ne[1] == 1;
                    const bool down = k == 256 && n == 2048 && b->ne[1] == 8 && a->type == GGML_TYPE_Q6_K;
                    if (gate || down) {
                        // Q5_K gate/up benefits from pairing even at 32 distinct IDs.
                        const bool count_ids = adaptive && a->type != GGML_TYPE_Q5_K;
                        const u32 tile_rows = gate ? 4 : (count_ids ? 16 : 8);
                        args.groups[0] = n / tile_rows;
                        const char *suffix = count_ids ? "_adaptive" : "_w4";
                        if (trace)
                            fprintf(stderr, "AGX experts%s %s K=%u rows=%u\n", suffix, fmt, k, tile_rows);
                        return emit(shader + "_" + std::to_string(k) + suffix + idv_suffix(), args,
                                    ggml_row_size(a->type, k) * n * slots * tokens);
                    }
                }
#endif
                auto variant = share ? "_group" : "_b" + std::to_string(tile);
                if (!share && tokens == 4 && k == 256 && a->type == GGML_TYPE_Q5_K)
                    variant += idv_suffix();
                return emit(shader + "_" + std::to_string(k) + variant, args,
                            ggml_row_size(a->type, k) * n * slots * tokens);
            }
            if (tokens == 1 && n % block == 0) {
                args.groups[0] = n / block;
                args.groups[1] = slots;
                std::string extra = (a->type == GGML_TYPE_Q5_K && (k == 2048 || k == 256)) ? draftv_suffix() : std::string();
                return emit(shader + "_" + std::to_string(k) + "_p" + std::to_string(block) + extra, args,
                            ggml_row_size(a->type, k) * n * slots);
            }
        }
        if (id && tokens == 1 && n % 4 == 0 &&
            ((a->type == GGML_TYPE_Q4_K && (k == 256 || k == 512 || k == 2048)) ||
             (a->type == GGML_TYPE_Q5_K && (k == 256 || k == 2048)) ||
             (a->type == GGML_TYPE_Q6_K && k == 256))) {
            const u32 block = a->type == GGML_TYPE_Q4_K && k == 2048 ? 2 : 4;
            args.groups[0] = n / block;
            args.groups[1] = slots;
            return emit(shader + "_" + std::to_string(k) + "_" + std::to_string(block), args,
                        ggml_row_size(a->type, k) * n * slots);
        }
        // Hidden-state projections can fold multiple vectors per token
        // into the batch. Y selects disjoint groups of four columns.
        static const bool dense_q5 = getenv("GGML_AGX_DISABLE_DENSE_Q5") == nullptr;
#ifdef BA_G13
        static const bool fast_q56k = [] {
            const char *e = getenv("GGML_AGX_FAST_Q56K");
            return e && !strcmp(e, "1");
        }();
        if (fast_q56k && dev->experiments() && small && !id && tokens == 1 &&
            (a->type == GGML_TYPE_Q6_K || (dense_q5 && a->type == GGML_TYPE_Q5_K)) &&
            k >= 256 && k % 256 == 0 && n % 4 == 0 && ggml_nbytes(a) <= UINT32_MAX &&
            !((args.buffers[0] | args.buffers[1] | args.buffers[2]) % 16) && draftv_suffix().empty()) {
            const u32 rows = n >= 1024 && n % 8 == 0 ? 4 : 2;
            const std::string name = std::string(a->type == GGML_TYPE_Q6_K ? "mv_q6k_fast_r" : "mv_q5k_fast_r") +
                                     std::to_string(rows);
            if (dev->shaders.count(name)) {
                args.groups[0] = n / (2 * rows);
                args.groups[1] = 1;
                return emit(name, args, ggml_row_size(a->type, k) * n);
            }
        }
#endif
        if (dense_q5 && small && !id && a->type == GGML_TYPE_Q5_K &&
            (tokens == 1 || (tokens <= 16 && tokens % 4 == 0)) &&
            (k == 256 || k == 512 || k == 2048 || k == 4096 || k == 8192) &&
            !((args.buffers[0] | args.buffers[1]) % 16) && n % 2 == 0) {
            const u32 cols = tokens == 1 ? 1 : 4;
            u32 tile = 1;
            if (k == 256 || (cols == 4 && n >= 512))
                tile = 2;
            else if (cols == 1 && n >= 1024 && n % 4 == 0)
                tile = 4;
            args.groups[0] = n / tile;
            args.groups[1] = tokens / cols;
            auto shape = k == 256 ? "_short" : "_r" + std::to_string(tile);
            std::string extra = (cols == 1 || (cols == 4 && tile == 2 && k != 256)) ? draftv_suffix() : std::string();
            return emit(shader + shape + "_c" + std::to_string(cols) + extra, args,
                        ggml_row_size(a->type, k) * n * args.groups[1]);
        }
        // Dense projections used for drafting and verification. All columns
        // share a weight row. Count its bytes only once for the stream budget.
        if (small && !id && tokens >= 1 && tokens <= 4 && !(args.buffers[0] % 16) && !(args.buffers[1] % 16)) {
            static const bool f32_verify = [] {
                const char *e = getenv("GGML_AGX_F32_VERIFY");
                return e && !strcmp(e, "1");
            }();
            if (f32_verify && a->type == GGML_TYPE_F32 && k == 2048 && (tokens == 4 || tokens == 1)) {
                if (n == 1) {
                    const std::string fn = "mv_f32_2048_c" + std::to_string(tokens) + "_r1_sk8";
                    if (dev->shaders.count(fn)) {
                        args.groups[0] = 1;
                        args.groups[1] = 1;
                        return emit(fn, args, ggml_row_size(a->type, k) * n);
                    }
                } else if (n % 2 == 0) {
                    const std::string fn = "mv_f32_2048_c" + std::to_string(tokens) + "_r2_sk2";
                    if (dev->shaders.count(fn)) {
                        args.groups[0] = n / 2;
                        args.groups[1] = 1;
                        return emit(fn, args, ggml_row_size(a->type, k) * n);
                    }
                }
            }
            static const bool bf16_verify = [] {
                const char *e = getenv("GGML_AGX_BF16_VERIFY");
                return e && !strcmp(e, "1");
            }();
            if (bf16_verify && a->type == GGML_TYPE_BF16 && k == 2048 && (tokens == 4 || tokens == 1) && n % 2 == 0) {
                const std::string fn = "mv_bf16_2048_c" + std::to_string(tokens) + "_r2_sk2";
                if (dev->shaders.count(fn)) {
                    args.groups[0] = n / 2;
                    args.groups[1] = 1;
                    return emit(fn, args, ggml_row_size(a->type, k) * n);
                }
            }
            const bool q6 = a->type == GGML_TYPE_Q6_K && k == 2048;
            const bool q8 = a->type == GGML_TYPE_Q8_0 && tokens >= 2 &&
                            (k == 256 || k == 512 || k == 2048 || k == 4096 || k == 8192);
            bool wide_head = tokens == 4;
#ifndef BA_AGX3
            wide_head = wide_head || tokens == 1;
#endif
            const RegCmatCfg &rc = regcmat_cfg();
            if (q6 && tokens == 4 && !rc.head_mode.empty()) {
                std::string rname;
                u32 rows_per_wg = 0;
                if (rc.head_mode == "rc") { rname = "mv_rc_q6_head_r2"; rows_per_wg = 16; }
                else if (rc.head_mode == "rc2") { rname = "mv_rc_q6_head_r2_sk2"; rows_per_wg = 16; }
                else if (rc.head_mode == "rc4") { rname = "mv_rc_q6_head_r1_sk4"; rows_per_wg = 8; }
                else if (rc.head_mode == "hfma4" && n % 4 == 0) { rname = "mv_q6_k_2048_c4_hfma4"; rows_per_wg = 4; }
                else if (rc.head_mode == "hfma2" && n % 2 == 0) { rname = "mv_q6_k_2048_c4_hfma2"; rows_per_wg = 2; }
                if (!rname.empty() && rows_per_wg && dev->shaders.count(rname)) {
                    args.groups[0] = (n + rows_per_wg - 1u) / rows_per_wg;
                    args.groups[1] = 1;
                    return emit(rname, args, ggml_row_size(a->type, k) * n);
                }
            }
            if (q8 && tokens == 4 && rc.q8 && (k == 256 || k == 512 || k == 2048 || k == 8192)) {
#ifndef BA_AGX3
                if (k == 2048 && (n == 256 || n == 512) && pair_q8(args, ggml_row_size(a->type, k) * n))
                    return true;
#endif
                std::string rname;
                u32 mr = 1;
                if (k == 8192) {
                    rname = rc.q8_sk16 ? "mv_rc_q8_8192_sk16" : "mv_rc_q8_8192_sk8";
                } else if (k == 2048) {
                    if (rc.q8_r2sk4 && n >= 2048) { mr = 2; rname = "mv_rc_q8_2048_r2_sk4"; }
                    else if (rc.q8_sk16 && n <= 512) rname = "mv_rc_q8_2048_r1_sk16";
                    else rname = "mv_rc_q8_2048_r1_sk8";
                } else if (k == 512) {
                    rname = "mv_rc_q8_512_r1_sk4";
                } else {
                    rname = "mv_rc_q8_256_r1_sk2";
                }
                if (dev->shaders.count(rname)) {
                    const u32 rows_per_wg = 8u * mr;
                    args.groups[0] = (n + rows_per_wg - 1u) / rows_per_wg;
                    args.groups[1] = 1;
                    return emit(rname, args, ggml_row_size(a->type, k) * n);
                }
            }
            // GGML_AGX_HEAD_R2=1: experiment, the two-row four-column head tile (fewer live registers).
            static const bool head_r2 = getenv("GGML_AGX_HEAD_R2") != nullptr;
            if (q6 && tokens == 4 && head_r2 && n % 2 == 0) {
                args.groups[0] = n / 2;
                args.groups[1] = 1;
                return emit(shader + "_2048_c4", args, ggml_row_size(a->type, k) * n);
            }
            // GGML_AGX_HEADV_SEL=tag:ROWS: experimental four-column head from GGML_AGX_HEADV in the pack.
            static const char *headv = getenv("GGML_AGX_HEADV_SEL");
            if (q6 && tokens == 4 && headv) {
                char tag[32];
                unsigned hr = 0;
                if (sscanf(headv, "%31[^:]:%u", tag, &hr) == 2 && hr && n % hr == 0) {
                    args.groups[0] = n / hr;
                    args.groups[1] = 1;
                    return emit(shader + "_2048_c4_h" + tag, args, ggml_row_size(a->type, k) * n);
                }
            }
            if (q6 && wide_head && n % 4 == 0) {
                args.groups[0] = n / 4;
                args.groups[1] = 1;
                std::string extra = tokens == 4 ? idv_suffix() : draftv_suffix();
                return emit(shader + "_2048_c" + std::to_string(tokens) + "_r4" + extra,
                            args, ggml_row_size(a->type, k) * n);
            }
            if (q8 && tokens == 4 && n % 2 == 0) {
                // GGML_AGX_Q8V_SEL="K:N:tag:ROWS:COLS,...": experimental four-token kernels from a pack built
                // with the same tags in GGML_AGX_Q8V / GGML_AGX_Q8OCC. N = 0 matches any row count.
                {
                    struct Sel { u32 k, n, rows, cols; std::string tag; };
                    static const std::vector<Sel> sels = [] {
                        std::vector<Sel> v;
                        const char *e = getenv("GGML_AGX_Q8V_SEL");
                        for (std::string rest = e ? e : ""; !rest.empty();) {
                            const size_t comma = rest.find(',');
                            const std::string entry = rest.substr(0, comma);
                            rest = comma == std::string::npos ? "" : rest.substr(comma + 1);
                            char tag[32];
                            Sel x;
                            if (sscanf(entry.c_str(), "%u:%u:%31[^:]:%u:%u", &x.k, &x.n, tag, &x.rows, &x.cols) == 5 &&
                                x.rows && (x.cols == 1 || x.cols == 2 || x.cols == 4)) {
                                x.tag = tag;
                                v.push_back(x);
                            }
                        }
                        return v;
                    }();
                    for (const auto &x : sels)
                        if (x.k == k && (!x.n || x.n == n) && n % x.rows == 0) {
                            args.groups[0] = n / x.rows * (4 / x.cols);
                            args.groups[1] = 1;
                            return emit(shader + "_verify_" + std::to_string(k) + "_" + x.tag, args,
                                        ggml_row_size(a->type, k) * n * (4 / x.cols));
                        }
                }
#ifdef BA_AGX3
                const u32 tile = 2;
#else
                static const char *verify = getenv("GGML_AGX_Q8_VERIFY");
                static const bool tuned = verify && strcmp(verify, "1") == 0;
                if (k == 2048 && (n == 256 || n == 512) && pair_q8(args, ggml_row_size(a->type, k) * n))
                    return true;
                const bool split_cols = k == 8192 && (n == 256 || n == 260);
                static const bool q8_u1 = [] {
                    const char *e = getenv("GGML_AGX_Q8_U1");
                    return e && strcmp(e, "1") == 0;
                }();
                if (q8_u1 && ((k == 2048 && (n == 2048 || n == 256 || n == 32)) || split_cols)) {
                    const std::string uname = shader + "_verify_" + std::to_string(k) + (split_cols ? "_u2" : "_u1");
                    if (dev->shaders.count(uname)) {
                        args.groups[0] = split_cols ? n : n / 4;
                        args.groups[1] = 1;
                        return emit(uname, args, ggml_row_size(a->type, k) * n * (split_cols ? 2 : 1));
                    }
                }
                if (tuned && (split_cols || (k == 256 && n == 8192) || (k == 512 && n == 2048) ||
                              (k == 2048 && (n == 2048 || n == 4096 || n == 6144)))) {
                    // Two groups of two columns per row pair, or one group
                    // of all four columns per four rows. Budget both reads.
                    args.groups[0] = split_cols ? n : n / 4;
                    args.groups[1] = 1;
                    return emit(shader + "_verify_" + std::to_string(k), args,
                                ggml_row_size(a->type, k) * n * (split_cols ? 2 : 1));
                }
                // The four-row kernel unrolls twice. Restrict it to long
                // dots and wide outputs with enough independent groups.
                const bool wide = (k == 2048 && n >= 4096) || (k == 4096 && n >= 2048);
                const u32 tile = wide && n % 4 == 0 ? 4 : 2;
#ifdef BA_G13
                // mv_q8_0_tile4_4 reads the weights once for its four columns, and so does an 8-column
                // tile of mmr.comp, which took 231 us against 378 us for a 4096 x 6656 product
                // (GGML_AGX_FAST_PREFILL). The tile takes the products it is modelled a quarter faster for.
                const FastPrefillCfg &fp = fast_prefill_cfg();
                const size_t bytes = ggml_row_size(a->type, k) * n;
                if (tile == 4 && fp.on && !fp.fixed && fp.min_cols <= 4 && bytes >= (1u << 20) &&
                    ggml_nbytes(a) <= UINT32_MAX && !(args.buffers[2] % 16)) {
                    mmr_plan::Request r = mmr_request(a->type, k, n, allow_half);
                    r.cols = 4;
                    const mmr_plan::Choice plan = r.fmt ? mmr_plan::choose(r) : mmr_plan::Choice();
                    if (!plan.parts.empty() && (r.rows || plan.us <= mmr_plan::unmeasured_margin * mmr_plan::tile4_us(k, n)))
                        return mmr_emit(plan, r.prec, args.buffers[0], args.buffers[1], args.buffers[2], 0, k, n, bytes);
                }
#endif
#endif
                args.groups[0] = n / tile;
                args.groups[1] = 1;
                return emit(shader + "_tile4_" + std::to_string(tile), args, ggml_row_size(a->type, k) * n);
            }
            // A narrow output with a long dot product needs more groups with the AGX3 pack.
#ifdef BA_AGX3
            const bool narrow = k == 8192 && n < 512;
#else
            const bool narrow = false;
#endif
            if ((q6 || q8) && n % 2 == 0 && !narrow) {
                args.groups[0] = n / 2;
                args.groups[1] = 1;
                auto name = shader;
                if (q6 || k <= 512)
                    name += "_" + std::to_string(k);
                std::string extra = (q6 && tokens == 1) ? draftv_suffix() : std::string();
                return emit(name + "_c" + std::to_string(tokens) + extra, args, ggml_row_size(a->type, k) * n);
            }
        }
        // G13S streaming tests favor four rows for short dot products.
        // For wide ones, keep enough workgroups to occupy the machine.
#ifdef BA_G13
        static const bool q4k_v3_any = [] {
            const char *e = getenv("GGML_AGX_Q4K_V3");
            return e && (!strcmp(e, "1") || !strcmp(e, "2") || !strcmp(e, "r8"));
        }();
        static const bool q4k_v3_r8 = [] {
            const char *e = getenv("GGML_AGX_Q4K_V3");
            return e && !strcmp(e, "r8");
        }();
        // Pair Muse attn_output is K=2048, N=6656 Q8_0 (Qwen4 K=2048 has N<=6144 or lm_head 248320).
        if (fast_dense_enabled() && dev->permits(BA_FAST_DENSE) && q4k_v3_any && !id && tokens == 1 &&
            a->type == GGML_TYPE_Q8_0 && k == 2048 && n > 6144 && n < 131072 && n % 8 == 0 && ggml_nbytes(a) <= UINT32_MAX &&
            !((args.buffers[0] | args.buffers[1] | args.buffers[2]) % 16) && dev->shaders.count("mv_q8_fast_r4")) {
            args.groups[0] = n / 8;
            args.groups[1] = 1;
            return emit("mv_q8_fast_r4", args, ggml_row_size(a->type, k) * n);
        }
        // GGML_AGX_Q36_TURBO=1: route 1-token dense Q8_0 projections (K >= 512, K % 256 == 0, N >= 16, N % 4 == 0)
        // to mv_q8_fast_r4/r2 instead of legacy mv_q8_0_2048_1/2, mv_q8_0_512_4, or generic mv_q8_0.
        if (q36_turbo_enabled() && !id && tokens == 1 && a->type == GGML_TYPE_Q8_0 &&
            k >= 512 && k % 256 == 0 && n >= 16 && n % 4 == 0 && ggml_nbytes(a) <= UINT32_MAX &&
            !((args.buffers[0] | args.buffers[1] | args.buffers[2]) % 16)) {
            const u32 rows = (n >= 512 && n % 8 == 0) ? 4u : 2u;
            const char *kname = rows == 4u ? "mv_q8_fast_r4" : "mv_q8_fast_r2";
            args.groups[0] = n / (2u * rows);
            args.groups[1] = 1;
            return emit(kname, args, ggml_row_size(a->type, k) * n);
        }
        // GGML_AGX_Q36_FAST=1: Qwen3.6 attn_output and ssm_out, which otherwise reach the generic mv_q8_0 at
        // the end of this branch (one row per workgroup). The same kernel already takes K=4096 with N > 2048.
        if (q36_fast_enabled() && dev->experiments() && !id && tokens == 1 && a->type == GGML_TYPE_Q8_0 &&
            k == 4096 && n == 2048 &&
            ggml_nbytes(a) <= UINT32_MAX && !((args.buffers[0] | args.buffers[1] | args.buffers[2]) % 16)) {
            if (!dev->shaders.count("mv_q8_fast_r4")) {
                fprintf(stderr, "[ggml-agx] GGML_AGX_Q36_FAST is on, but the kernel pack has no mv_q8_fast_r4: "
                                "rebuild the pack from this tree\n");
                return false;
            }
            args.groups[0] = n / 8;
            args.groups[1] = 1;
            return emit("mv_q8_fast_r4", args, ggml_row_size(a->type, k) * n);
        }
#endif
        if (!id && tokens == 1 && a->type == GGML_TYPE_Q8_0 && n % 4 == 0 &&
            (((k == 256 || k == 512) && n >= 2048) || (k == 2048 && n >= 512))) {
            const u32 block = k < 2048 ? 4 : (n >= 4096 ? 2 : 1);
            args.groups[0] = n / block;
            return emit(shader + "_" + std::to_string(k) + "_" + std::to_string(block), args,
                        ggml_row_size(a->type, k) * n);
        }
        // Dense models with other widths (Llama, Muse) would otherwise take the generic one-token kernels.
        // Power-of-two Q8_0 widths keep the kernels Qwen4 was measured with, except K=4096 with N > 2048
        // (Muse solo O is 4096x6656; all 41 Qwen4 K=4096 projections have N=2048 and remain unchanged).
        const bool dense_q8 = a->type == GGML_TYPE_Q8_0 && ((k & (k - 1)) != 0 || (k == 4096 && n > 2048));
        if (!id && tokens == 1 && (a->type == GGML_TYPE_Q4_K || a->type == GGML_TYPE_Q6_K || dense_q8) && k >= 512 &&
            k % 256 == 0 && n % 2 == 0 && !((args.buffers[0] | args.buffers[1]) % 16)) {
#ifdef BA_G13
            if (fast_dense_enabled() && dev->permits(BA_FAST_DENSE) && (a->type == GGML_TYPE_Q4_K || dense_q8) &&
                n % 4 == 0 && ggml_nbytes(a) <= UINT32_MAX && !(args.buffers[2] % 16)) {
                if (q4k_v3_any && a->type == GGML_TYPE_Q4_K && n % 8 == 0) {
                    const bool pick_r8 = (q4k_v3_r8 || k % 512 != 0) && dev->shaders.count("mv_q4k_v3_r8");
                    const char *kname = pick_r8 ? "mv_q4k_v3_r8" : (k % 512 == 0 && dev->shaders.count("mv_q4k_v3") ? "mv_q4k_v3" : nullptr);
                    if (kname) {
                        args.push[0] = k;
                        args.push[1] = k;
                        args.push[2] = k;
                        args.push[3] = n;
                        args.push[4] = 0x000f000fu;
                        args.push[5] = 0x00f000f0u;
                        args.push[6] = 0x003f003fu;
                        args.push[7] = 0x33800000u;
                        args.push[8] = 0x35800000u;
                        args.groups[0] = n / 8;
                        args.groups[1] = 1;
                        return emit(kname, args, ggml_row_size(a->type, k) * n);
                    }
                }
                const u32 rows = n >= 1024 && n % 8 == 0 ? 4 : 2;
                const std::string name = std::string(dense_q8 ? "mv_q8_fast_r" : "mv_q4k_fast_r") +
                                         std::to_string(rows);
                if (dev->shaders.count(name)) {
                    args.groups[0] = n / (2 * rows);
                    args.groups[1] = 1;
                    return emit(name, args, ggml_row_size(a->type, k) * n);
                }
            }
#endif
            const u32 rows = n >= 1024 && n % 4 == 0 ? 4 : 2;
            const std::string name = shader + "_r" + std::to_string(rows) + "_c1";
            if (dev->shaders.count(name)) {
                args.groups[0] = n / rows;
                args.groups[1] = 1;
                return emit(name, args, ggml_row_size(a->type, k) * n);
            }
        }
        // The upstream multi-column reduction shares a dequantized row across
        // four input vectors. Expert IDs vary by token, so only tile dense ops.
        bool tile = !id && (a->type == GGML_TYPE_Q4_K || a->type == GGML_TYPE_Q6_K ||
                            a->type == GGML_TYPE_Q8_0 || a->type == GGML_TYPE_F32);
        const size_t per_token = ggml_row_size(a->type, k) * n * slots;
        // The original aligned path keeps its arithmetic and MMV remainder.
        // Large dense HC projections can end mid-tile on both axes. These
        // variants clamp input reads and predicate fragment stores.
        static const bool dense = getenv("GGML_AGX_DISABLE_DENSE_MM") == nullptr;
        const bool matrix_fp = a->type == GGML_TYPE_F32 || a->type == GGML_TYPE_BF16;
        const bool can_round = allow_half || src_prec == GGML_PREC_Q8 || src_prec == GGML_PREC_Q4;
        const bool matrix_quant = can_round && (a->type == GGML_TYPE_Q5_K ||
                                                 (a->type == GGML_TYPE_Q8_0 && n % 64 != 0));
#ifdef BA_G13
        if (dflash_turbo_enabled() && !id && tokens == 1 && a->type == GGML_TYPE_Q4_0 &&
            k >= 64 && k % 64 == 0 && n % 8 == 0 && ggml_nbytes(a) <= UINT32_MAX &&
            !((args.buffers[0] | args.buffers[1] | args.buffers[2]) % 16) &&
            dev->shaders.count("mv_q40_fast_r4")) {
            ba_args q40 = {{args.buffers[0], args.buffers[1], args.buffers[2]},
                           {k, n},
                           {n / 8, 1, 1},
                           0};
            return emit("mv_q40_fast_r4", q40, ggml_row_size(a->type, k) * n);
        }
        // Decode-once kernels (GGML_AGX_DEQUANT_GEMM): the whole passes of 16 or 32 columns of a wide
        // batch. What is left of the batch goes on below, as the columns mm_* leaves do.
        if (!id && tokens >= 16 && per_token >= (1u << 20) && ggml_nbytes(a) <= UINT32_MAX &&
            size_t(n) * tokens <= UINT32_MAX && !((args.buffers[0] | args.buffers[1] | args.buffers[2]) % 16)) {
            if (const dqg_plan::Plan *dq = dqg_for(a->type, k, n, tokens, per_token, allow_half)) {
                const u32 taken = dq->cols;
                if (!dqg_emit(*dq, args.buffers[0], args.buffers[1], args.buffers[2]))
                    return false;
                if (taken == tokens)
                    return true;
                args.buffers[1] += size_t(taken) * k * 4;
                args.buffers[2] += size_t(taken) * n * 4;
                tokens -= taken;
            }
        }
        // Register-fed matrix-unit kernels (GGML_AGX_FAST_PREFILL). A step streams the matrix once per
        // column group of its tile. FP32 and split operands keep the accuracy class of tile_ and mv_,
        // which they replace.
        const FastPrefillCfg &fp = fast_prefill_cfg();
        mmr_plan::Request mmr; // fmt 0: not for these kernels
        const size_t mmr_min_bytes = (dflash_turbo_enabled() && a->type == GGML_TYPE_Q4_0) ? (1u << 19) : (1u << 20);
        if (fp.on && !id && tokens >= fp.min_cols && per_token >= mmr_min_bytes && ggml_nbytes(a) <= UINT32_MAX &&
            size_t(n) * tokens <= UINT32_MAX && !((args.buffers[0] | args.buffers[1] | args.buffers[2]) % 16))
            mmr = mmr_request(a->type, k, n, allow_half);
        // The plan for `cols` columns. Empty where the kernels cannot take them, and where those they
        // would replace are modelled faster (as fast, for a plan that was not measured): tile_ and mv_,
        // and for tiles of 32 columns what `blocks` says (mmr_plan::stock_us). A setting that names the
        // tiles takes every product they fit.
        auto mmr_for = [&](u32 cols, int blocks) {
            mmr_plan::Choice plan;
            if (!mmr.fmt || cols < fp.min_cols)
                return plan;
            mmr.cols = cols;
            plan = mmr_plan::choose(mmr);
            if (!plan.parts.empty() && !fp.fixed && !mmr.rows &&
                plan.us > (plan.measured ? 1.0 : mmr_plan::unmeasured_margin) *
                              mmr_plan::stock_us(mmr.fmt, k, n, cols, blocks))
                plan.parts.clear();
            return plan;
        };
        // Which of the two branches below takes tiles of 32 columns: 2 dense_*, 1 mm_*, 0 neither.
        const int blocks32 = id || !coop || tokens < 32 ? 0
                             : dense && n >= 32 && k % 32 == 0 && (matrix_fp || matrix_quant) ? 2
                             : allow_half && tile && a->type != GGML_TYPE_F32 && !(n % 64) && !(k % 256) ? 1 : 0;
        if (!(blocks32 && (a->type == GGML_TYPE_Q4_K ? fp.mm_q4k : fp.mm_q8))) {
            const mmr_plan::Choice plan = mmr_for(tokens, blocks32);
            if (!plan.parts.empty())
                return mmr_emit(plan, mmr.prec, args.buffers[0], args.buffers[1], args.buffers[2], 0, k, n, per_token);
        }
#endif
        if (!id && coop && dense && tokens >= 32 && n >= 32 && k % 32 == 0 && (matrix_fp || matrix_quant) &&
            !((args.buffers[0] | args.buffers[1] | args.buffers[2]) % 16)) {
            const MmTile &mt = mm_tile(false);
            const bool alt = mt.set && a->type == GGML_TYPE_Q8_0 && tokens >= mt.bn;
            ba_args mm = {{args.buffers[0], args.buffers[1], args.buffers[2]},
                          {n, tokens, k, k, k, n, k * n, k * tokens, n * tokens, 0, 1, k, 1, 1, 1, 1, tokens},
                          {ceildiv(n, alt ? mt.bm : 64), ceildiv(tokens, alt ? mt.bn : 32), 1},
                          0};
            return emit(std::string("dense_") + fmt + (alt ? mt.suffix : std::string()), mm,
                        size_t(ceildiv(tokens, 32)) * per_token);
        }
        // Aligned, non-batched dense weights. Feed whole 64 x 32 tiles
        // to ggml's cooperative-matrix shader. The remainder goes to MMV.
        if (coop && allow_half && tile && a->type != GGML_TYPE_F32 && !(n % 64) && !(k % 256) &&
            tokens >= 32) {
            const MmTile &mt = mm_tile(false);
            const bool alt = mt.set && a->type == GGML_TYPE_Q8_0 && n % mt.bm == 0 && tokens >= mt.bn;
            const u32 bm = alt ? mt.bm : 64, bn = alt ? mt.bn : 32;
            u32 cols = tokens - (tokens % bn);
            ba_args mm = {{args.buffers[0], args.buffers[1], args.buffers[2]},
                          {n, cols, k, k, k, n, k * n, k * cols, n * cols, 0, 1, k, 1, 1, 1, 1, cols},
                          {n / bm, cols / bn, 1},
                          0};
            if (!emit(std::string("mm_") + fmt + (alt ? mt.suffix : std::string()), mm, size_t(cols / 32) * per_token))
                return false;
            args.buffers[1] += size_t(cols) * k * 4;
            args.buffers[2] += size_t(cols) * n * 4;
            tokens -= cols;
            // A wider tile leaves up to bn - 1 columns. Give the whole 32-column blocks among them to the
            // standard kernel, so the split between this kernel family and MMV is the same as without the tile.
            if (alt && tokens >= 32) {
                cols = tokens - (tokens % 32);
                ba_args rest = {{args.buffers[0], args.buffers[1], args.buffers[2]},
                                {n, cols, k, k, k, n, k * n, k * cols, n * cols, 0, 1, k, 1, 1, 1, 1, cols},
                                {n / 64, cols / 32, 1},
                                0};
                if (!emit(std::string("mm_") + fmt, rest, size_t(cols / 32) * per_token))
                    return false;
                args.buffers[1] += size_t(cols) * k * 4;
                args.buffers[2] += size_t(cols) * n * 4;
                tokens -= cols;
            }
        }
#ifdef BA_G13
        // What the tiles of 32 columns left.
        {
            const mmr_plan::Choice plan = mmr_for(tokens, 0);
            if (!plan.parts.empty())
                return mmr_emit(plan, mmr.prec, args.buffers[0], args.buffers[1], args.buffers[2], 0, k, n, per_token);
        }
#endif
        // GGML_AGX_SMALL_DENSE=<min columns> (1 means 8; off by default): a batch of fewer than 32 columns,
        // or the columns left after the whole 32-column tiles above, would otherwise read the whole weight
        // matrix once per 4 columns (tile_) or once per column (mv_; the only choice for Q5_K). Give them to
        // the clamped 64 x 32 kernel as one partial tile: one pass over the weights. The arithmetic is that of
        // the large-batch kernels (FP16 inputs, FP32 accumulators), not of tile_/mv_, so results on these
        // columns change within rounding; it is opt-in and KL-gated. Batches of up to 4 columns (the MTP
        // verify and draft widths) never take this path.
        static const u32 small_dense = [] {
            const char *e = getenv("GGML_AGX_SMALL_DENSE");
            const int v = e ? atoi(e) : 0;
            return v == 1 ? 8u : u32(std::max(0, v));
        }();
        // The partial tile pays a fixed dispatch cost. Use it only where
        // streaming the weights dominates.
        if (small_dense >= 5 && !id && coop && dense && allow_half && tokens >= small_dense && tokens < 32 &&
            per_token >= (8u << 20) &&
            (a->type == GGML_TYPE_Q4_K || a->type == GGML_TYPE_Q5_K || a->type == GGML_TYPE_Q6_K ||
             a->type == GGML_TYPE_Q8_0) &&
            n >= 64 && k % 32 == 0 && !((args.buffers[0] | args.buffers[1] | args.buffers[2]) % 16) &&
            dev->shaders.count(std::string("dense_") + fmt)) {
            ba_args mm = {{args.buffers[0], args.buffers[1], args.buffers[2]},
                          {n, tokens, k, k, k, n, k * n, k * tokens, n * tokens, 0, 1, k, 1, 1, 1, 1, tokens},
                          {ceildiv(n, 64), 1, 1},
                          0};
            return emit(std::string("dense_") + fmt, mm, per_token);
        }
        const size_t limit = std::max(size_t(1), command_budget / per_token);
        // id_q8_fast_r4 reads the argument block of id_q8_0 and addresses tokens the same way, so only the
        // kernel and its row tile change: eight rows per workgroup, Y still one routed (token, slot) each.
        // Its inner loop covers 256 columns, and it hard-codes eight slots.
        const bool fast_id = id_q8_fast && slots == 8 && k % 256 == 0 && n % 8 == 0 &&
                             (b->ne[1] == 1 || b->ne[1] == slots) && ggml_nbytes(a) <= UINT32_MAX;
        for (u32 first = 0; first < tokens;) {
            u32 batch = std::min(limit, size_t(tokens - first));
            if (batch < tokens - first && batch % 4) {
                batch -= batch % 4;
                if (!batch)
                    return false;
            }
            // Q4_0 has the tile_ kernel only, so it joins here and not in the cooperative-matrix paths above.
            bool multi = (tile || tile_q4_0) && batch >= 4;
            if (multi)
                batch -= batch % 4;
            // Word loads of the IDs and vec4 loads of the input need aligned bases, per batch.
            const bool fast = fast_id &&
                              !((args.buffers[0] | args.buffers[1] | args.buffers[2] | args.buffers[5]) % 16);
            args.groups[0] = multi ? n : (fast ? n / 8 : ceildiv(n, rm));
            args.groups[1] = multi ? batch / 4 : batch * slots;
            if (!emit(multi ? std::string("tile_") + fmt : (fast ? std::string("id_q8_fast_r4") : shader), args,
                      batch * per_token))
                return false;
            args.buffers[1] += size_t(batch) * args.push[5] * 4;
            args.buffers[2] += size_t(batch) * args.push[6] * 4;
            if (id)
                args.buffers[5] += batch * c->nb[1];
            first += batch;
        }
        return true;
    }
    if (t->op == GGML_OP_GET_ROWS && a->type == GGML_TYPE_IQ4_NL)
        fmt = "iq4_nl";
    if (t->op == GGML_OP_GET_ROWS && fmt && ggml_is_quantized(a->type) && b->type == GGML_TYPE_I32 &&
        t->type == GGML_TYPE_F32 && ggml_is_contiguous(a) && ggml_nbytes(a) <= UINT32_MAX) {
        ba_args args = {{addr(a), addr(b), addr(t)},
                        {u32(ggml_nelements(t))},
                        {ceildiv(k, 1024), u32(b->ne[0]), u32(b->ne[1] * b->ne[2])},
                        0};
        u32 *p = args.push + 1;
        for (Tensor x : {a, b, t}) {
            for (auto dim : x->ne)
                *p++ = dim;
            for (auto stride : x->nb)
                *p++ = stride / ggml_type_size(x->type);
        }
        return emit(std::string("rows_") + fmt, args);
    }
    if (t->op == GGML_OP_ROPE && fp && a->nb[0] == 4 && t->nb[0] == 4 && b->type == GGML_TYPE_I32 &&
        (!c || c->type == GGML_TYPE_F32)) {
        const int *op = t->op_params;
        u32 mode = op[2], nd = op[1];
        if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX &&
            mode != GGML_ROPE_TYPE_MROPE && mode != GGML_ROPE_TYPE_IMROPE)
            return false;
        if (!dev)
            return true;
        float corr[2], base = param(t, 5);
        ggml_rope_yarn_corr_dims(nd, op[4], base, param(t, 9), param(t, 10), ggml_rope_get_truncate(t),
                                 corr);
        ba_args args = {{addr(a), addr(b), addr(c ? c : a), addr(t), addr(a)},
                        {mode,
                         rows,
                         nd,
                         u32(op[15]),
                         u32(op[6]),
                         u32(op[5]),
                         u32(op[7]),
                         u32(op[8]),
                         bits(corr[0]),
                         bits(corr[1]),
                         bits(powf(base, -2.f / nd)),
                         c != nullptr,
                         u32(op[11]),
                         u32(op[12]),
                         u32(op[13]),
                         u32(op[14]),
                         mode == GGML_ROPE_TYPE_IMROPE,
                         0,
                         0,
                         k,
                         n,
                         u32(a->ne[2]),
                         u32(a->nb[1] / 4),
                         u32(a->nb[2] / 4),
                         u32(a->nb[3] / 4),
                         u32(t->nb[1] / 4),
                         u32(t->nb[2] / 4),
                         u32(t->nb[3] / 4)},
                        {std::min(rows, 32768u), ceildiv(k, 512), ceildiv(rows, 32768)},
                        0};
        return emit(mode == 0                     ? "rope_norm"
                    : mode == GGML_ROPE_TYPE_NEOX ? "rope_neox"
                                                  : "rope_multi",
                    args);
    }
    if (t->op == GGML_OP_GATED_DELTA_NET && fp && (k == 128 || k == 64 || k == 32)) {
        Tensor g = t->src[3], beta = t->src[4], s = t->src[5];
        if (!n || !a->ne[3] || g->ne[0] != 1 || c->ne[0] != k || !ggml_are_same_shape(a, b) ||
            !ggml_are_same_stride(g, beta) || !ggml_is_contiguous(s) || !ggml_is_contiguous(t))
            return false;
        for (Tensor x : {a, b, c, g, beta, s})
            if (x->type != GGML_TYPE_F32 || x->nb[0] != 4)
                return false;
        u32 h = c->ne[1], tokens = c->ne[2], seq = c->ne[3];
        ba_args args = {{addr(a), addr(b), addr(c), addr(g), addr(beta), addr(s), addr(t)},
                        {h, tokens, seq, k * h * tokens * seq},
                        {h, seq, k},
                        0};
        u32 *p = args.push + 4;
        for (Tensor x : {a, b, c, beta})
            for (int i = 1; i <= 3; ++i)
                *p++ = x->nb[i] / 4;
        *p++ = n;
        *p++ = seq / a->ne[3];
        *p++ = bits(1.f / sqrtf(k));
        *p++ = t->op_params[0];
        if (t->src[6]) {
            // Speculative recurrent rollback. The shader derives the three
            // contiguous pending layouts from H, S_V and the pending count.
            Tensor pk = t->src[6], pv = t->src[7], gb = t->src[8], rep = t->src[9];
            if (!pv || !gb || !rep || t->op_params[0] != 1 || t->op_params[1] <= 0 ||
                rep->type != GGML_TYPE_I32 || !ggml_is_contiguous(rep) || ggml_nelements(rep) != seq ||
                a->ne[3] != seq || h % n != 0 || pk->ne[2] != t->op_params[1] ||
                pk->ne[0] != k || pk->ne[1] != n || pk->ne[3] != seq ||
                pv->ne[0] != k || pv->ne[1] != h || pv->ne[2] != pk->ne[2] || pv->ne[3] != seq ||
                gb->ne[0] != 1 || gb->ne[1] != h || gb->ne[2] != 2 * pk->ne[2] || gb->ne[3] != seq)
                return false;
            args.buffers[7] = addr(rep);
            if (args.buffers[7] % alignof(int32_t))
                return false;
            *p++ = t->op_params[1];
            *p++ = t->op_params[2];
            // The offline trace reader relocates these three addresses at push[22..27].
            for (Tensor pending : {pk, pv, gb}) {
                if (pending->type != GGML_TYPE_F32 || !ggml_is_contiguous(pending) ||
                    ggml_nelements(pending) > UINT32_MAX)
                    return false;
                const u64 va = addr(pending);
                if (va % alignof(float))
                    return false;
                *p++ = u32(va);
                *p++ = u32(va >> 32);
            }
            return emit("replay" + std::to_string(k), args);
        }
        return emit("gdn" + std::to_string(k), args);
    }
    if (t->op == GGML_OP_FLASH_ATTN_EXT && fp && (k == 64 || k == 128 || k == 256)) {
        Tensor m = t->src[3];
        if (t->src[4] || t->src[5] || t->src[6] || t->src[7] || param(t, 1) != 0 || param(t, 2) != 0 ||
            b->type != GGML_TYPE_F16 || c->type != GGML_TYPE_F16 || a->nb[0] != 4 || b->nb[0] != 2 ||
            c->nb[0] != 2 || !ggml_are_same_shape(b, c) || k != b->ne[0] || !ggml_is_contiguous(t) ||
            (m &&
             (m->type != GGML_TYPE_F16 || m->ne[0] < b->ne[1] || m->ne[1] < n || !ggml_is_contiguous(m))))
            return false;
        ba_args args = {{addr(a), addr(b), addr(c), addr(m ? m : b), addr(t)},
                        {},
                        {u32(a->ne[2]), n, u32(a->ne[3])},
                        0};
        u32 *p = args.push;
        unsigned index = 0;
        for (Tensor x : {a, b, c}) {
            if (index++ < 2)
                for (auto e : x->ne)
                    *p++ = e;
            for (auto s : x->nb)
                *p++ = s / ggml_type_size(x->type);
        }
        for (auto e : (m ? m : b)->ne)
            *p++ = e;
        *p++ = t->op_params[0];
        *p++ = m != nullptr;
        const size_t work = size_t(ggml_nelements(a)) * b->ne[1] * 4;
        const std::string width = std::to_string(k);
#ifdef BA_G13
        // Opt-in G13S batched GQA head_dim=128 FlashAttention (attn_batch.comp).
        // Default OFF leaves every baseline plan byte-for-byte unchanged.
        const AttnBatchCfg &ab = attn_batch_cfg();
        if (dev && ab.on && k == 128 && n >= ab.min_n && b->ne[1] >= 1 && b->ne[2] > 0 &&
            a->ne[2] >= b->ne[2] && a->ne[2] % b->ne[2] == 0 &&
            ((args.buffers[0] | args.buffers[1] | args.buffers[2] | args.buffers[4]) % 16 == 0) &&
            args.buffers[3] % 2 == 0) {
            bool vec_ok = true;
            for (Tensor x : {a, b, c})
                for (int i = 1; i < GGML_MAX_DIMS; ++i)
                    vec_ok = vec_ok && x->nb[i] % (4 * ggml_type_size(x->type)) == 0;
            const char *main_k = ab.bn8 ? "attn128_batch8" : "attn128_batch";
            const char *split_k = ab.bn8 ? "split128_batch8" : "split128_batch";
            if (vec_ok && dev->shaders.count(main_k)) {
                const u32 G = u32(a->ne[2] / b->ne[2]);
                const u32 q_tiles = ceildiv(G * n, 8u);
                const u32 base_wgs = u32(b->ne[2]) * q_tiles * u32(a->ne[3]);
                const bool want_split = ab.allow_split && dev->shaders.count(split_k) &&
                                        dev->shaders.count("merge128") && b->ne[1] >= 256 &&
                                        (ab.force_split || base_wgs < 32 ||
                                         (base_wgs < 64 && b->ne[1] >= 512) ||
                                         (base_wgs < 128 && b->ne[1] >= 1024));
                if (want_split) {
                    const u32 target_wgs = b->ne[1] >= 1024 ? 128u : 64u;
                    u32 parts = std::min({8u, ceildiv(target_wgs, base_wgs), u32(b->ne[1] / 128)});
                    if (ab.force_split && parts < 2)
                        parts = std::min(2u, u32(b->ne[1] / 128));
                    const size_t per_part = ggml_nrows(a) * (k + 2) * sizeof(float);
                    parts = std::min(parts, u32(BA_SCRATCH_BYTES / per_part));
                    if (parts >= 2 && parts * per_part <= BA_SCRATCH_BYTES && ba_prepare_scratch(dev->dev) == 0) {
                        const u32 orig_g0 = args.groups[0], orig_g1 = args.groups[1], orig_g2 = args.groups[2];
                        *p = parts;
                        args.buffers[5] = BA_SCRATCH_VA;
                        args.groups[0] = u32(b->ne[2]);
                        args.groups[1] = q_tiles;
                        args.groups[2] = orig_g2 * parts;
                        if (!emit(split_k, args, work))
                            return false;
                        args.groups[0] = orig_g0;
                        args.groups[1] = orig_g1;
                        args.groups[2] = orig_g2;
                        return emit("merge128", args);
                    }
                }
                args.groups[0] = u32(b->ne[2]);
                args.groups[1] = q_tiles;
                return emit(main_k, args, work);
            }
        }
        // solo3_attn.comp reads the query, keys, values and masks as vectors of
        // four and folds four keys per step: every stride, base address, and the
        // key count must be a multiple of four elements. One decode token only.
        bool quads = dev && dev->experiments() && (solo3() & S3_ATTN) && k == 128 && n == 1 && b->ne[1] % 4 == 0 &&
                     (!m || m->ne[0] % 4 == 0) &&
                     (args.buffers[0] | args.buffers[4]) % 16 == 0 &&
                     (args.buffers[1] | args.buffers[2]) % 8 == 0 &&
                     (!m || args.buffers[3] % 8 == 0);
        for (Tensor x : {a, b, c})
            for (int i = 1; i < GGML_MAX_DIMS; ++i)
                quads = quads && x->nb[i] % (4 * ggml_type_size(x->type)) == 0;
#else
        constexpr bool quads = false;
#endif
        // A short verification batch still exposes very few query groups.
        // Split the context per row and cap all partials to the same scratch.
        static const bool batch_split = getenv("GGML_AGX_DISABLE_BATCH_ATTN") == nullptr;
        if (dev && (n == 1 || (n <= 4 && batch_split)) && b->ne[1] >= 512) {
            // The paired kernel reads half4 vectors and shares the same
            // partial layout. Leave arbitrary strided views on the scalar path.
            static const bool pair = getenv("GGML_AGX_DISABLE_PAIR_ATTN") == nullptr;
            auto aligned = [](Tensor x) { return (x->nb[1] | x->nb[2] | x->nb[3]) % 8 == 0; };
            const bool paired = pair && k == 256 && n == 4 && aligned(b) && aligned(c) &&
                                (args.buffers[0] | args.buffers[1] | args.buffers[2] | args.buffers[3]) % 16 == 0;
            u32 parts = std::min(64u, ceildiv(b->ne[1], paired ? 80 : 128));
            const size_t per_part = ggml_nrows(a) * (k + 2) * sizeof(float);
            if (n > 1)
                parts = std::min(parts, u32(BA_SCRATCH_BYTES / per_part));
            if (parts >= 2 && parts * per_part <= BA_SCRATCH_BYTES && ba_prepare_scratch(dev->dev) == 0) {
                *p = parts;
                args.buffers[5] = BA_SCRATCH_VA;
                args.groups[2] *= parts;
                if (paired)
                    args.groups[1] /= 2;
                // Every part must also start and end on a multiple of four keys.
                const bool split4 = quads && !paired && b->ne[1] % (4 * parts) == 0 && dev->shaders.count("split128_w3");
                if (!emit(paired ? "paired256" : split4 ? "split128_w3" : "split" + width, args, work))
                    return false;
                args.groups[1] = n;
                args.groups[2] /= parts;
                return emit("merge" + width, args);
            }
        }
        return emit(quads && dev->shaders.count("attn128_w3") ? "attn128_w3" : "attn" + width, args, work);
    }

    if (t->op == GGML_OP_DSV4_HC_PRE || t->op == GGML_OP_DSV4_HC_POST) {
        // Upstream F32 kernels are specialized to four residual streams.
        static const bool disable = getenv("GGML_AGX_DISABLE_HC") != nullptr;
        const bool pre = t->op == GGML_OP_DSV4_HC_PRE;
        Tensor comb = t->src[3];
        if (disable || !fp || !b || (pre ? n != 4 : b->ne[1] != 4 || !c))
            return false;
        for (Tensor x : {a, b, c, comb, t}) {
            if (!x)
                continue;
            if (x->type != GGML_TYPE_F32 || ggml_nbytes(x) > UINT32_MAX)
                return false;
            for (size_t stride : x->nb)
                if (stride % 4)
                    return false;
        }
        if (!dev)
            return true;
        ba_args args = {{addr(a), addr(b)}, {k, u32(pre ? a->ne[2] : n)}, {ceildiv(k, 256), 1, 1}, 0};
        args.groups[1] = args.push[1];
        auto dst = args.push + 2;
        auto strides = [&](Tensor x, int dims) {
            for (int i = 0; i < dims; ++i)
                *dst++ = x ? x->nb[i] / 4 : 0;
        };
        if (pre) {
            args.buffers[2] = addr(t);
            strides(a, 3);
            strides(b, 3);
            strides(t, 2);
            args.push[13] = t->op_params[0]; // scale, after 3 zero offsets
            return emit(t->op_params[1] ? "hc_pre_gated" : "hc_pre", args);
        }
        args.buffers[2] = addr(c);
        args.buffers[3] = addr(comb ? comb : a);
        args.buffers[4] = addr(t);
        strides(a, 2);
        strides(b, 3);
        strides(c, 2);
        strides(comb, 3);
        strides(t, 3);
        args.push[21] = args.push[22] = 0x3f800000u; // gate disabled
        return emit(comb ? "hc_post_comb" : "hc_post", args);
    }
    if (t->op == GGML_OP_LIGHTNING_INDEXER && fp && k == 128) {
        Tensor m = t->src[3];
        if (!m || m->type != GGML_TYPE_F16 || (b->type != GGML_TYPE_F32 && b->type != GGML_TYPE_F16) ||
            c->type != GGML_TYPE_F32 || ggml_nbytes(b) > UINT32_MAX)
            return false;
        for (Tensor x : {a, b, c, m, t}) {
            if (!ggml_is_contiguous_rows(x))
                return false;
            for (int j = 1; j < 4; ++j)
                if (x->nb[j] % ggml_type_size(x->type))
                    return false;
        }
        ba_args args = {{addr(a), addr(b), addr(c), addr(m), addr(t)},
                        {u32(b->ne[2]), n, u32(a->ne[2]), u32(m->ne[3]), u32(a->nb[1] / 4),
                         u32(a->nb[2] / 4), u32(a->nb[3] / 4), u32(b->nb[2]), u32(b->nb[3]),
                         u32(c->nb[1] / 4), u32(c->nb[3] / 4), u32(m->nb[1] / 2), u32(m->nb[3] / 2),
                         u32(t->nb[1] / 4), u32(t->nb[3] / 4)},
                        {ceildiv(b->ne[2], 32), ceildiv(a->ne[2], 8), u32(a->ne[3])},
                        0};
        return emit(b->type == GGML_TYPE_F16 ? "index_f16" : "index_f32", args);
    }
    if (t->op == GGML_OP_TOP_K_MASK) {
        Tensor blocks = t->src[3], extra = t->src[4];
        if (a->type != t->type || (!fp && a->type != GGML_TYPE_F16) || !ggml_is_contiguous_rows(a) ||
            !ggml_is_contiguous_rows(t) || b->type != GGML_TYPE_I32 || (c && c->type != GGML_TYPE_F32) ||
            (blocks && blocks->type != GGML_TYPE_I32) || (extra && extra->type != GGML_TYPE_I32))
            return false;
        for (Tensor x : {b, c, blocks, extra})
            if (x && !ggml_is_contiguous(x))
                return false;
        ba_args args = {{addr(a), addr(b), addr(c ? c : b), addr(blocks ? blocks : b),
                         addr(extra ? extra : b), addr(t)},
                        {k, u32(b->ne[0]),
                         u32(blocks ? blocks->ne[1]
                             : c    ? c->ne[0]
                                    : k),
                         u32(blocks ? blocks->ne[0] : 0), u32(extra ? extra->ne[0] : 0), c != nullptr,
                         fp ? 0xff800000u : 0xfc00u, u32(t->ne[1]), u32(t->ne[2]), n, u32(a->ne[2]),
                         u32(a->ne[3])},
                        {u32(t->ne[1]), u32(t->ne[2]), u32(t->ne[3])},
                        0};
        auto dst = args.push + 12;
        for (Tensor x : {a, t})
            for (int j = 1; j < 4; ++j)
                *dst++ = x->nb[j] / ggml_type_size(t->type);
        return emit(fp ? "mask_f32" : "mask_f16", args);
    }
    // Draft sampling needs a small number of candidates from a wide
    // vocabulary. Each pass writes fewer IDs to the other half of scratch.
    if (t->op == GGML_OP_TOP_K && a->type == GGML_TYPE_F32 && t->type == GGML_TYPE_I32 &&
        k > 16384 && k <= (1u << 20) && t->ne[0] <= 64 && ggml_nelements(a) <= UINT32_MAX &&
        ggml_is_contiguous(a) && ggml_is_contiguous(t) && !getenv("GGML_AGX_DISABLE_TOP")) {
        const u32 keep = t->ne[0];
        if (size_t(rows) * ceildiv(k, 256) * keep * sizeof(u32) > BA_SCRATCH_BYTES / 2)
            return false;
        if (!dev)
            return true;
        if (ba_prepare_scratch(dev->dev))
            return false;
        const u64 src = addr(a), dst = addr(t);
        u64 prev = src, next = BA_SCRATCH_VA;
        for (u32 count = k;;) {
            const u32 groups = ceildiv(count, 256);
            ba_args top = {{src, prev, groups == 1 ? dst : next},
                           {k, count, keep, groups * keep, count == k}, {groups, rows, 1}, 0};
            if (!emit("top", top))
                return false;
            if (groups == 1)
                return true;
            count = groups * keep;
            prev = next;
            next = prev == BA_SCRATCH_VA ? BA_SCRATCH_VA + BA_SCRATCH_BYTES / 2 : BA_SCRATCH_VA;
        }
    }
    if (t->op == GGML_OP_TOP_K && a->type == GGML_TYPE_F32 && t->type == GGML_TYPE_I32 && k >= 256 &&
        k <= 16384 && t->ne[0] <= k && (k <= 4096 || t->ne[0] <= 2048) &&
        ggml_nelements(a) <= UINT32_MAX && ggml_is_contiguous(a) && ggml_is_contiguous(t)) {
        static const char *fast_sel = getenv("GGML_AGX_FAST_SEL");
        ba_args args = {{addr(a), addr(t)}, {k, u32(t->ne[0])}, {rows, 1, 1}, 0};
        // Falls back to the bitonic kernel when the pack was built without it.
        if (fast_sel && strcmp(fast_sel, "0") != 0 && t->ne[0] <= 2048 && k <= 16384 &&
            (!dev || (dev->permits(BA_FAST_SEL) && dev->shaders.count("selection_radix"))))
            return emit("selection_radix", args);
        return emit("selection", args);
    }

    // tensor.comp uses element strides and a common 3-tensor argument block.
    ba_args args = {};
    u32 *p = args.push;
    auto launch = [&](const std::string &shader, u32 op, u32 count, bool reduce = false,
                      Tensor rhs = nullptr) {
        if (!dev)
            return true;
        if (!rhs)
            rhs = a;
        for (Tensor x : {a, rhs, t}) {
            for (auto e : x->ne)
                *p++ = e;
            for (auto s : x->nb)
                *p++ = s / ggml_type_size(x->type);
        }
        if (shader == "linear_element")
            args.push[8] = ggml_nelements(rhs);
        *p++ = count;
        *p++ = op;
        memcpy(p, t->op_params, 6 * sizeof(u32));
        args.buffers[0] = addr(a);
        args.buffers[1] = addr(rhs);
        args.buffers[2] = addr(t);
        args.groups[0] = reduce ? count : ceildiv(count, 32);
        args.groups[1] = args.groups[2] = 1;
        return emit(shader, args);
    };
    auto elem = [&](u32 op, Tensor rhs = nullptr) {
        if (!fp || (rhs && rhs->type != GGML_TYPE_F32))
            return false;
        const bool linear =
            ggml_is_contiguous(a) && ggml_is_contiguous(t) && ggml_are_same_shape(a, t) &&
            (!rhs || (ggml_is_contiguous(rhs) && (ggml_are_same_shape(t, rhs) || ggml_is_vector(rhs))));
        return launch(linear ? "linear_element" : "element", op, ggml_nelements(t), false, rhs);
    };
    auto floating = [](Tensor x) { return x->type == GGML_TYPE_F16 || x->type == GGML_TYPE_F32; };
    auto tag = [](Tensor x) { return x->type == GGML_TYPE_F16 ? "h" : "f"; };
    switch (t->op) {
    case GGML_OP_PAD: {
        // llama.cpp gives inactive sampler chains a row of zero logits.
        // Accept contiguous matrices padded with whole zero rows only (fast linear path).
        const bool rows_only = fp && ggml_is_matrix(a) && ggml_is_matrix(t) && ggml_is_contiguous(a) &&
                               ggml_is_contiguous(t) && t->op_params[2] >= 0 && t->op_params[3] >= 0 &&
                               !t->op_params[0] && !t->op_params[1] && !t->op_params[4] && !t->op_params[5] &&
                               !t->op_params[6] && !t->op_params[7] && !t->op_params[8] &&
                               a->ne[0] == t->ne[0] && a->ne[1] + t->op_params[2] + t->op_params[3] == t->ne[1];
        if (rows_only) {
            const u32 count = ggml_nelements(t);
            // No input allocation is needed when all rows are padding.
            const u64 dst = addr(t);
            ba_args pad = {{ggml_is_empty(a) ? dst : addr(a), 0, dst}, {}, {ceildiv(count, 32), 1, 1}, 0};
            pad.push[24] = count;
            pad.push[25] = ggml_nelements(a);
            pad.push[26] = k * t->op_params[2];
            return emit("pad_rows", pad);
        }
        // General 1D..4D non-circular F32 zero-padding (GGML_AGX_DFLASH_TURBO=1): covers DFlash2
        // selector row packing (rp0=6384) and multi-block conv padding.
        if (!dflash_turbo_enabled() || !fp || t->op_params[8] != 0 || ggml_nelements(a) > UINT32_MAX)
            return false;
        for (int i = 0; i < 4; ++i) {
            const int lp = t->op_params[2 * i], rp = t->op_params[2 * i + 1];
            if (lp < 0 || rp < 0 || a->ne[i] + lp + rp != t->ne[i] || a->nb[i] % 4 || t->nb[i] % 4)
                return false;
        }
        if (!dev)
            return true;
        const u32 count = ggml_nelements(t);
        const u64 dst = addr(t);
        const u64 src = ggml_is_empty(a) ? dst : addr(a);
        ba_args pad = {{src, src, dst}, {}, {ceildiv(count, 32), 1, 1}, 0};
        u32 *pp = pad.push;
        for (Tensor x : {a, a, t}) {
            for (auto e : x->ne)
                *pp++ = e;
            for (auto s : x->nb)
                *pp++ = s / sizeof(float);
        }
        pad.push[24] = count;
        pad.push[25] = 0;
        pad.push[26] = u32(t->op_params[0]);
        pad.push[27] = u32(t->op_params[2]);
        pad.push[28] = u32(t->op_params[4]);
        pad.push[29] = u32(t->op_params[6]);
        return emit("pad_f32", pad);
    }
    case GGML_OP_RMS_NORM: {
        if (fp && k == 2048 && ggml_is_contiguous(a) && ggml_is_contiguous(t)) {
            ba_args norm = {{addr(a), addr(t)}, {}, {rows, 1, 1}, 0};
            memcpy(norm.push, t->op_params, sizeof(float));
            return emit("rms2048", norm);
        }
        static const char *r8k = getenv("GGML_AGX_RMS8192");
        if (r8k && strcmp(r8k, "1") == 0 && fp && k == 8192 && ggml_is_contiguous(a) && ggml_is_contiguous(t) &&
            a->view_offs % 16 == 0 && t->view_offs % 16 == 0 && dev && dev->shaders.count("rms8192")) {
            const u64 aa = addr(a), ad = addr(t);
            if ((aa | ad) % 16 == 0) {
                ba_args norm = {{aa, ad}, {}, {rows, 1, 1}, 0};
                memcpy(norm.push, t->op_params, sizeof(float));
                return emit("rms8192", norm);
            }
        }
        if (fp && k >= 512 && k % 256 == 0 && k != 8192 && ggml_is_contiguous(a) && ggml_is_contiguous(t) && dev &&
            dev->shaders.count("rms_wide")) {
            const u64 in = addr(a), out = addr(t);
            // The kernel reads each row twice, so only an exact in-place row may overlap its output.
            if (in == out || in + ggml_nbytes(a) <= out || out + ggml_nbytes(t) <= in) {
                ba_args norm = {{in, out}, {}, {rows, 1, 1}, 0};
                memcpy(norm.push, t->op_params, sizeof(float));
                norm.push[1] = k;
                return emit("rms_wide", norm);
            }
        }
        return fp && launch("reduce", 0, rows, true);
    }
    case GGML_OP_L2_NORM:
        return fp && launch("reduce", 1, rows, true);
    case GGML_OP_SUM_ROWS:
        return fp && launch("reduce", 2, rows, true);
    case GGML_OP_SOFT_MAX:
        return fp && !b && !c && param(t, 1) == 0 && launch("reduce", 3, rows, true);
    case GGML_OP_ADD:
        return elem(0, b);
    case GGML_OP_MUL:
        return elem(1, b);
    case GGML_OP_DIV:
        return elem(2, b);
    case GGML_OP_SCALE:
        return elem(3);
    case GGML_OP_CLAMP:
        return elem(4);
    case GGML_OP_REPEAT:
        return elem(10);
    case GGML_OP_FILL:
        if (a->type == GGML_TYPE_F16 && t->type == GGML_TYPE_F16)
            return launch("fill_h", 0, ggml_nelements(t));
        return elem(11);
    case GGML_OP_SQRT:
        return elem(14);
    case GGML_OP_UNARY:
        switch (ggml_get_unary_op(t)) {
        case GGML_UNARY_OP_ABS:
            return elem(12);
        case GGML_UNARY_OP_SGN:
            return elem(13);
        case GGML_UNARY_OP_SILU:
            return elem(5);
        case GGML_UNARY_OP_SIGMOID:
            return elem(6);
        case GGML_UNARY_OP_SOFTPLUS:
            return elem(7);
        case GGML_UNARY_OP_EXP:
            return elem(9);
        case GGML_UNARY_OP_TANH:
            return fp && ggml_are_same_shape(a, t) &&
                   launch(ggml_is_contiguous(a) && ggml_is_contiguous(t) ? "linear_tanh" : "tanh",
                          0, ggml_nelements(t));
        default:
            return false;
        }
    case GGML_OP_GLU:
        return ggml_get_glu_op(t) == GGML_GLU_OP_SWIGLU && b && !t->op_params[1] && elem(8, b);
    case GGML_OP_CONCAT:
        return fp && b->type == GGML_TYPE_F32 &&
               launch("concat", t->op_params[0], ggml_nelements(t), false, b);
    case GGML_OP_CONV_2D_DW:
        return floating(a) && b->type == GGML_TYPE_F32 && t->type == GGML_TYPE_F32 &&
               launch(std::string("dw_") + tag(a), 0, ggml_nelements(t), false, b);
    case GGML_OP_SSM_CONV:
        return fp && b->type == GGML_TYPE_F32 && launch("conv", 0, ggml_nelements(t), false, b);
    case GGML_OP_DUP:
    case GGML_OP_CPY:
    case GGML_OP_CONT:
        if (fp && ggml_is_contiguous(a) && ggml_is_contiguous(t))
            return launch("linear_copy", 0, ggml_nelements(t));
        if (dflash_turbo_enabled()) {
            if (a->type == GGML_TYPE_I32 && t->type == GGML_TYPE_I32)
                return launch("copy_ii", 0, ggml_nelements(t));
            if (a->type == GGML_TYPE_I32 && t->type == GGML_TYPE_F32)
                return launch("copy_if", 0, ggml_nelements(t));
        }
        return floating(a) && floating(t) &&
               launch(std::string("copy_") + tag(a) + tag(t), 0, ggml_nelements(t));
    case GGML_OP_GET_ROWS:
        if (a->type == GGML_TYPE_I32 && t->type == GGML_TYPE_I32 && b->type == GGML_TYPE_I32)
            return launch("get_rows_i", 0, ggml_nelements(t), false, b);
        if (a->type == GGML_TYPE_F16 && t->type == GGML_TYPE_F32 && b->type == GGML_TYPE_I32)
            return launch("get_rows_h", 0, ggml_nelements(t), false, b);
        return fp && b->type == GGML_TYPE_I32 && launch("get_rows", 0, ggml_nelements(t), false, b);
    case GGML_OP_SET_ROWS:
        // The destination aliases src[2] and can be nonempty even when the
        // update view has zero rows. A zero-workgroup dispatch is invalid.
        if (ggml_is_empty(a))
            return true;
        return floating(a) && floating(t) && (b->type == GGML_TYPE_I32 || b->type == GGML_TYPE_I64) &&
               launch(std::string("set_") + tag(a) + tag(t), b->type == GGML_TYPE_I64 ? 2 : 1,
                      ggml_nelements(a), false, b);
    case GGML_OP_ARGSORT:
    case GGML_OP_TOP_K:
        return a->type == GGML_TYPE_F32 && t->type == GGML_TYPE_I32 && k <= 1024 &&
               launch("sort", t->op == GGML_OP_TOP_K ? 1 : t->op_params[0], ggml_nelements(a));
    default:
        return false;
    }
}
// Seven consecutive adds over views of a single [width, 8, tokens] tensor.
// Match the actual dataflow, including offsets and strides. Preserve every
// observable intermediate by refusing fusion when ggml cannot elide it.
// verify: the weighted form at verify widths (1 to 16 tokens) for GGML_AGX_VERIFY_FUSE.
static bool sum_eight(Plan &p, const ggml_cgraph *graph, int first, bool weighted = false, bool verify = false)
{
    static const bool disable = getenv("GGML_AGX_DISABLE_SUM8") != nullptr;
    const auto add = GGML_OP_ADD;
    if (disable || !graph->use_counts || !graph->visited_hash_set.size ||
        !ggml_can_fuse(graph, first, {add, add, add, add, add, add, add}))
        return false;
    Tensor t = graph->nodes[first], dst = graph->nodes[first + 6];
    Tensor root = t->src[0]->view_src;
    // Unselected prompt positions can leave the final expert reduction
    // with zero output rows. Match Plan::node's no-op rule before fusion.
    if (!root || ggml_is_empty(dst) || root->type != GGML_TYPE_F32 || !ggml_is_contiguous(root) ||
        root->ne[1] != 8 || root->ne[3] != 1 || ggml_nelements(root) > UINT32_MAX ||
        !ggml_is_contiguous(dst) || dst->view_src || dst->ne[0] != root->ne[0] ||
        dst->ne[1] != root->ne[2] || !ggml_is_matrix(dst))
        return false;
    for (int i = 0; i < 8; ++i) {
        const int j = first + (i ? i - 1 : 0);
        Tensor node = graph->nodes[j], view = node->src[i != 0];
        if (node->type != GGML_TYPE_F32 || node->src[2] ||
            (i > 1 && node->src[0] != graph->nodes[j - 1]) || view->type != GGML_TYPE_F32 ||
            view->op != GGML_OP_VIEW || view->view_src != root ||
            view->view_offs != size_t(i) * root->nb[1] || view->nb[0] != 4 ||
            view->nb[1] != root->nb[2] || !ggml_are_same_shape(view, dst))
            return false;
    }
    if (weighted) {
        const int64_t lo = (verify || q36_turbo_enabled()) ? 1 : 256;
        const int64_t hi = (verify && !q36_turbo_enabled()) ? 16 : 1024;
        if (root != graph->nodes[first - 9] || !ggml_node_has_n_uses(graph, first - 9, 8) ||
            root->ne[0] != 2048 || root->ne[2] < lo || root->ne[2] > hi ||
            !(dst->flags & GGML_TENSOR_FLAG_COMPUTE) || !p.dev->shaders.count("weighted8"))
            return false;
        for (int i = 0; i < 8; ++i) {
            int v = first - 8 + i;
            Tensor view = graph->nodes[v];
            if (view != graph->nodes[first + (i ? i - 1 : 0)]->src[i != 0] ||
                view->src[0] != root || (view->flags & GGML_TENSOR_FLAG_OUTPUT) ||
                ggml_node_get_use_count(graph, v) != 1)
                return false;
        }
        Tensor x = root->src[0], w = root->src[1];
        if (!x || !w || x->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 ||
            !ggml_are_same_shape(x, root) || !ggml_is_contiguous(x) || !ggml_is_contiguous(w) ||
            w->ne[0] != 1 || w->ne[1] != 8 || w->ne[2] != root->ne[2] || w->ne[3] != 1)
            return false;
        const u64 a = p.addr(x), b = p.addr(w), d = p.addr(dst);
        auto overlaps = [&](u64 base, Tensor t) {
            return base < d + ggml_nbytes(dst) && d < base + ggml_nbytes(t);
        };
        if (!p.valid || overlaps(a, x) || overlaps(b, w))
            return false;
        ba_args args = {{a, b, d}, {}, {ceildiv(ggml_nelements(dst), 32), 1, 1}, 0};
        args.push[24] = ggml_nelements(dst);
        return p.emit("weighted8", args);
    }
    u64 src = p.addr(root), out = p.addr(dst);
    if (!p.valid || (src < out + ggml_nbytes(dst) && out < src + ggml_nbytes(root)))
        return false;
    ba_args args = {{src, src, out}, {u32(root->ne[0])}, {ceildiv(ggml_nelements(dst), 32), 1, 1}, 0};
    args.push[24] = ggml_nelements(dst);
    return p.emit("sum8", args);
}

#ifndef BA_AGX3
// A contiguous [2048, 4] gain can repeat across tokens. Keep the same
// reduction and FP32 normalization order, then scale before writing.
static bool rms_mul(Plan &p, const ggml_cgraph *graph, int first)
{
    static const char *option = getenv("GGML_AGX_RMS_MUL");
    static const bool enabled = option && !strcmp(option, "1");
    const int64_t k = graph->nodes[first]->ne[0];
    const bool wide = k >= 512 && k % 256 == 0 && k != 2048 && k != 8192 && p.dev->shaders.count("rms_wide_mul");
    if (!(wide || ((enabled || q36_turbo_enabled()) && k == 2048)) || !graph->use_counts || !graph->visited_hash_set.size ||
        !ggml_can_fuse(graph, first, {GGML_OP_RMS_NORM, GGML_OP_MUL}))
        return false;
    Tensor norm = graph->nodes[first], dst = graph->nodes[first + 1];
    Tensor src = norm->src[0], gain = dst->src[1];
    if (!src || !gain || dst->src[0] != norm || dst->src[2] || norm->src[1] ||
        !ggml_are_same_shape(src, dst) || ggml_nelements(dst) > UINT32_MAX ||
        !ggml_is_matrix(gain) || (gain->ne[1] != 1 && gain->ne[1] != 4) ||
        dst->ne[1] % gain->ne[1] != 0)
        return false;
    for (Tensor x : {src, norm, gain, dst})
        if (x->type != GGML_TYPE_F32 || x->ne[0] != k || !ggml_is_contiguous(x))
            return false;
    const u64 in = p.addr(src), weight = p.addr(gain), out = p.addr(dst);
    // Exact in-place rows are safe. Shifted views or an output that
    // clobbers a shared gain could race another workgroup.
    const u64 end = out + ggml_nbytes(dst);
    if (!p.valid || (in != out && in < end && out < in + ggml_nbytes(src)) ||
        (weight < end && out < weight + ggml_nbytes(gain)))
        return false;
    ba_args args = {{in, out, weight}, {}, {u32(ggml_nrows(dst)), 1, 1}, 0};
    memcpy(args.push, norm->op_params, sizeof(float));
    if (wide) {
        args.push[1] = k;
        args.push[2] = gain->ne[1] - 1;
        return p.emit("rms_wide_mul", args);
    }
    args.push[1] = gain->ne[1] - 1;
    return p.emit("rms2048_mul", args);
}
#endif
// All shared input rows must survive until the last workgroup has read
// them. Exact in-place overwrites are allowed only on pointwise operands.
static bool safe_output(Plan &p, Tensor dst, Tensor src, bool pointwise = false)
{
    const u64 d = p.addr(dst), s = p.addr(src);
    return p.valid && ((pointwise && d == s) || d + ggml_nbytes(dst) <= s || s + ggml_nbytes(src) <= d);
}

#ifdef BA_G13
// GGML_AGX_ID_Q4K_V3=1: routed Q4_K gate + up + SwiGLU as one launch of id_gu_q4k_v3. The graph pattern is that
// of expert_gu_swiglu below, which this precedes, with K any multiple of 256 and any number of tokens that the
// tiled id_mm path cannot take (it reuses an expert across 32 routed inputs, which wins on large batches).
// The two products are never stored: each has one use, the GLU, and is neither a view nor an output.
static bool expert_gu_q4k_v3(Plan &p, const ggml_cgraph *graph, int &j)
{
    if (!id_q4k_v3_enabled() || !p.dev->experiments() || !graph->use_counts || !graph->visited_hash_set.size ||
        j + 2 >= graph->n_nodes)
        return false;
    Tensor n0 = graph->nodes[j], n1 = graph->nodes[j + 1], glu = graph->nodes[j + 2];
    if (n0->op != GGML_OP_MUL_MAT_ID || n1->op != GGML_OP_MUL_MAT_ID || glu->op != GGML_OP_GLU ||
        has_matmul_scales(n0) || has_matmul_scales(n1) ||
        ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || glu->op_params[1] != 0 ||
        !ggml_node_has_n_uses(graph, j, 1) || !ggml_node_has_n_uses(graph, j + 1, 1) ||
        !(n1->flags & GGML_TENSOR_FLAG_COMPUTE) || !(glu->flags & GGML_TENSOR_FLAG_COMPUTE) ||
        ((n0->flags | n1->flags) & GGML_TENSOR_FLAG_OUTPUT))
        return false;
    Tensor gate = glu->src[0], up = glu->src[1];
    if (!((gate == n0 && up == n1) || (gate == n1 && up == n0)))
        return false;
    Tensor wg = gate->src[0], wu = up->src[0], x = gate->src[1], ids = gate->src[2];
    if (!wg || !wu || !x || !ids || up->src[1] != x || up->src[2] != ids ||
        gate->src[3] || up->src[3] || glu->src[2] ||
        wg->type != GGML_TYPE_Q4_K || wu->type != GGML_TYPE_Q4_K || x->type != GGML_TYPE_F32 ||
        ids->type != GGML_TYPE_I32 || gate->type != GGML_TYPE_F32 || up->type != GGML_TYPE_F32 ||
        glu->type != GGML_TYPE_F32 ||
        wg->ne[0] <= 0 || wg->ne[1] <= 0 || wg->ne[2] <= 0 || ids->ne[1] <= 0 ||
        wg->ne[0] != wu->ne[0] || wg->ne[1] != wu->ne[1] || wg->ne[2] != wu->ne[2] ||
        wg->ne[3] != 1 || wu->ne[3] != 1 || x->ne[0] != wg->ne[0] || x->ne[2] != ids->ne[1] || x->ne[3] != 1 ||
        ids->ne[0] != 8 || ids->ne[2] != 1 || ids->ne[3] != 1 ||
        (x->ne[1] != 1 && x->ne[1] != ids->ne[0]) || wg->ne[0] % 256 != 0 || wg->ne[1] % 4 != 0 ||
        glu->ne[0] != wg->ne[1] || glu->ne[1] != ids->ne[0] || glu->ne[2] != ids->ne[1] || glu->ne[3] != 1 ||
        ggml_is_empty(glu) ||
        !ggml_is_contiguous(wg) || !ggml_is_contiguous(wu) || !ggml_is_contiguous(x) ||
        !ggml_is_contiguous(glu) || ids->nb[0] != 4 || ids->nb[1] % 4 || wg->view_offs % 16 ||
        wu->view_offs % 16 || x->view_offs % 16 || ids->view_offs % 16 || glu->view_offs % 16)
        return false;
    const u32 k = wg->ne[0], n = wg->ne[1], experts = wg->ne[2], slots = ids->ne[0], tokens = ids->ne[1];
    const size_t work = ggml_row_size(GGML_TYPE_Q4_K, k) * n * slots * tokens * 2;
    if ((tokens >= 32 && tokens >= experts) || work > command_budget || ggml_nbytes(wg) > UINT32_MAX ||
        ggml_nbytes(wu) > UINT32_MAX || ggml_nbytes(x) > UINT32_MAX || ggml_nbytes(glu) > UINT32_MAX ||
        ggml_nbytes(ids) > UINT32_MAX)
        return false;
    const u64 awg = p.addr(wg), awu = p.addr(wu), ax = p.addr(x), aids = p.addr(ids), adst = p.addr(glu);
    if (!p.valid || (awg | awu | ax | aids | adst) % 16 || !safe_output(p, glu, wg) ||
        !safe_output(p, glu, wu) || !safe_output(p, glu, x) || !safe_output(p, glu, ids))
        return false;
    if (!id_q4k_v3_kernels(p.dev)) {
        // Fail the graph here: expert_gu_swiglu must not take the pattern quietly in its place.
        p.valid = false;
        return false;
    }
    ba_args args = id_q4k_v3_args(k, n, x->ne[1], experts, ids->nb[1] / 4);
    args.buffers[0] = awg;
    args.buffers[1] = ax;
    args.buffers[2] = adst;
    args.buffers[3] = awu;
    args.buffers[5] = aids;
    args.groups[0] = n / 4;
    args.groups[1] = slots * tokens;
    args.groups[2] = 1;
    if (!p.emit("id_gu_q4k_v3", args, work))
        return false;
    j += 2;
    return true;
}
#endif

// Fused routed-expert gate + up + SwiGLU (Q4_K / Q5_K, K=2048, width 1 or 4).
// Opt-in via GGML_AGX_EXPERT_GU=f32|hfma|pf32|phfma.
static bool expert_gu_swiglu(Plan &p, const ggml_cgraph *graph, int &j)
{
    static const char *opt = getenv("GGML_AGX_EXPERT_GU");
    if (!opt || !*opt || !strcmp(opt, "0") || !graph->use_counts || !graph->visited_hash_set.size ||
        j + 2 >= graph->n_nodes)
        return false;
    Tensor n0 = graph->nodes[j], n1 = graph->nodes[j + 1], glu = graph->nodes[j + 2];
    if (n0->op != GGML_OP_MUL_MAT_ID || n1->op != GGML_OP_MUL_MAT_ID || glu->op != GGML_OP_GLU ||
        has_matmul_scales(n0) || has_matmul_scales(n1) ||
        ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || glu->op_params[1] != 0 ||
        !ggml_node_has_n_uses(graph, j, 1) || !ggml_node_has_n_uses(graph, j + 1, 1) ||
        !(glu->flags & GGML_TENSOR_FLAG_COMPUTE))
        return false;
    Tensor gate = glu->src[0], up = glu->src[1];
    if (!((gate == n0 && up == n1) || (gate == n1 && up == n0)))
        return false;
    Tensor wg = gate->src[0], wu = up->src[0], x = gate->src[1], ids = gate->src[2];
    if (!wg || !wu || !x || !ids || up->src[1] != x || up->src[2] != ids ||
        wg->type != wu->type || (wg->type != GGML_TYPE_Q4_K && wg->type != GGML_TYPE_Q5_K) ||
        x->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 || glu->type != GGML_TYPE_F32 ||
        wg->ne[0] != 2048 || wg->ne[0] != wu->ne[0] || wg->ne[1] != wu->ne[1] || wg->ne[2] != wu->ne[2] ||
        wg->ne[1] % 2 != 0 || x->ne[1] != 1 || ids->ne[0] != 8 ||
        (ids->ne[1] != 4 && ids->ne[1] != 1) ||
        !ggml_is_contiguous(wg) || !ggml_is_contiguous(wu) || !ggml_is_contiguous(x) ||
        !ggml_is_contiguous(glu) || ids->nb[0] != 4 || ids->nb[1] % 4 ||
        wg->view_offs % 16 || wu->view_offs % 16 || x->view_offs % 16 ||
        ids->view_offs % 16 || glu->view_offs % 16)
        return false;
    const u32 n = wg->ne[1], experts = wg->ne[2], slots = ids->ne[0], tokens = ids->ne[1];
    std::string mode(opt);
    if (mode == "1") mode = "f32";
    u32 rows = 2;
    if (mode == "f32_r4") { mode = "f32"; rows = 4; }
    else if (mode == "l1_f32") { mode = "l1_f32"; rows = 1; }
    else if (mode == "l1_f32_r2") { mode = "l1_f32"; rows = 2; }
    else if (mode == "l1_pf32") { mode = "l1_pf32"; rows = 1; }
    else if (mode == "l1_pf32_r2") { mode = "l1_pf32"; rows = 2; }
    // PAIR_W4 requires 4 tokens x 8 slots = 32 lanes; fall back to non-paired at tokens==1.
    if (tokens != 4) {
        if (mode == "pf32" || mode == "phfma")
            mode = mode.substr(1);
        else if (mode == "l1_pf32")
            mode = "l1_f32";
    }
    if (n % rows != 0)
        return false;
    const std::string kname = std::string("id_gu_") + (wg->type == GGML_TYPE_Q4_K ? "q4_k_" : "q5_k_") + mode + "_r" + std::to_string(rows);
    if (!p.dev->shaders.count(kname))
        return false;
    const u64 awg = p.addr(wg), awu = p.addr(wu), ax = p.addr(x), aids = p.addr(ids), adst = p.addr(glu);
    if (!p.valid || (awg | awu | ax | aids | adst) % 16 ||
        !safe_output(p, glu, wg) || !safe_output(p, glu, wu) ||
        !safe_output(p, glu, x) || !safe_output(p, glu, ids))
        return false;
    ba_args args = {{awg, ax, adst, awu, 0, aids},
                    {2048u, 0u, 0u, n, 0u, 0u, 0u, 0u, slots, 1u, experts, u32(ids->nb[1] / 4), tokens},
                    {n / rows, slots * tokens, 1u}, 0};
    if (!p.emit(kname, args, ggml_row_size(wg->type, 2048) * n * slots * tokens * 2))
        return false;
    j += 2;
    return true;
}

#ifdef BA_G13
// Fused routed-expert gate + up + SwiGLU for Q8_0 (K a multiple of 256, one to four tokens).
// Opt-in via GGML_AGX_ID_Q8_FAST=gu. Larger batches keep the separate products.
static bool expert_gu_q8_fast(Plan &p, const ggml_cgraph *graph, int &j)
{
    if (id_q8_fast_mode() != 2 || !p.dev->experiments() || !graph->use_counts || !graph->visited_hash_set.size ||
        j + 2 >= graph->n_nodes)
        return false;
    Tensor n0 = graph->nodes[j], n1 = graph->nodes[j + 1], glu = graph->nodes[j + 2];
    if (n0->op != GGML_OP_MUL_MAT_ID || n1->op != GGML_OP_MUL_MAT_ID || glu->op != GGML_OP_GLU ||
        has_matmul_scales(n0) || has_matmul_scales(n1) ||
        ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || glu->op_params[1] != 0 ||
        !ggml_node_has_n_uses(graph, j, 1) || !ggml_node_has_n_uses(graph, j + 1, 1) ||
        !(n1->flags & GGML_TENSOR_FLAG_COMPUTE) || !(glu->flags & GGML_TENSOR_FLAG_COMPUTE))
        return false;
    Tensor gate = glu->src[0], up = glu->src[1];
    if (!((gate == n0 && up == n1) || (gate == n1 && up == n0)))
        return false;
    Tensor wg = gate->src[0], wu = up->src[0], x = gate->src[1], ids = gate->src[2];
    if (!wg || !wu || !x || !ids || up->src[1] != x || up->src[2] != ids || gate->src[3] || up->src[3] ||
        wg->type != GGML_TYPE_Q8_0 || wu->type != GGML_TYPE_Q8_0 ||
        x->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 || glu->type != GGML_TYPE_F32 ||
        gate->type != GGML_TYPE_F32 || up->type != GGML_TYPE_F32 ||
        wg->ne[0] % 256 != 0 || wg->ne[0] != wu->ne[0] || wg->ne[1] != wu->ne[1] || wg->ne[2] != wu->ne[2] ||
        wg->ne[3] != 1 || wu->ne[3] != 1 || wg->ne[1] % 4 != 0 || x->ne[0] != wg->ne[0] || x->ne[1] != 1 ||
        x->ne[3] != 1 || ids->ne[0] != 8 || ids->ne[1] < 1 || ids->ne[1] > 4 || x->ne[2] != ids->ne[1] ||
        glu->ne[0] != wg->ne[1] || glu->ne[1] != ids->ne[0] || glu->ne[2] != ids->ne[1] ||
        !ggml_is_contiguous(wg) || !ggml_is_contiguous(wu) || !ggml_is_contiguous(x) ||
        !ggml_is_contiguous(glu) || ids->nb[0] != 4 || ids->nb[1] % 4 ||
        wg->view_offs % 16 || wu->view_offs % 16 || x->view_offs % 16 ||
        ids->view_offs % 16 || glu->view_offs % 16 ||
        ggml_nbytes(wg) > UINT32_MAX || ggml_nbytes(wu) > UINT32_MAX || ggml_nbytes(ids) / 4 > UINT32_MAX)
        return false;
    const u32 k = wg->ne[0], n = wg->ne[1], experts = wg->ne[2], slots = ids->ne[0], tokens = ids->ne[1];
    if (!p.dev->shaders.count("id_gu_q8_fast_r2"))
        return false;
    const u64 awg = p.addr(wg), awu = p.addr(wu), ax = p.addr(x), aids = p.addr(ids), adst = p.addr(glu);
    if (!p.valid || (awg | awu | ax | aids | adst) % 16 ||
        !safe_output(p, glu, wg) || !safe_output(p, glu, wu) ||
        !safe_output(p, glu, x) || !safe_output(p, glu, ids))
        return false;
    // The argument block of id_q8_0, with one shared input row per token.
    ba_args args = {{awg, ax, adst, awu, 0, aids},
                    {k, k, k, n, k * n, k, slots * n, 0u, slots, 1u, experts, u32(ids->nb[1] / 4)},
                    {n / 4, slots * tokens, 1u}, 0};
    if (!p.emit("id_gu_q8_fast_r2", args, ggml_row_size(wg->type, k) * n * slots * tokens * 2))
        return false;
    j += 2;
    return true;
}
#endif

// Fused shared-expert Q8_0 gate + up + SwiGLU (K=2048, width 4).
// Opt-in via GGML_AGX_Q8_GU=f32|hfma|k2f32|k2hfma|k4hfma.
static bool q8_gu_swiglu(Plan &p, const ggml_cgraph *graph, int &j)
{
    static const char *opt = getenv("GGML_AGX_Q8_GU");
    if (!opt || !*opt || !strcmp(opt, "0") || !graph->use_counts || !graph->visited_hash_set.size ||
        j + 2 >= graph->n_nodes)
        return false;
    Tensor n0 = graph->nodes[j], n1 = graph->nodes[j + 1], glu = graph->nodes[j + 2];
    if (n0->op != GGML_OP_MUL_MAT || n1->op != GGML_OP_MUL_MAT || glu->op != GGML_OP_GLU ||
        has_matmul_scales(n0) || has_matmul_scales(n1) ||
        ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || glu->op_params[1] != 0 ||
        !ggml_node_has_n_uses(graph, j, 1) || !ggml_node_has_n_uses(graph, j + 1, 1) ||
        !(glu->flags & GGML_TENSOR_FLAG_COMPUTE))
        return false;
    Tensor gate = glu->src[0], up = glu->src[1];
    if (!((gate == n0 && up == n1) || (gate == n1 && up == n0)))
        return false;
    Tensor wg = gate->src[0], wu = up->src[0], x = gate->src[1];
    if (!wg || !wu || !x || up->src[1] != x ||
        wg->type != GGML_TYPE_Q8_0 || wu->type != GGML_TYPE_Q8_0 ||
        x->type != GGML_TYPE_F32 || glu->type != GGML_TYPE_F32 ||
        wg->ne[0] != 2048 || wu->ne[0] != 2048 || wg->ne[1] != wu->ne[1] ||
        wg->ne[1] % 2 != 0 || x->ne[0] != 2048 || (x->ne[1] != 4 && x->ne[1] != 1) ||
        !ggml_is_matrix(wg) || !ggml_is_matrix(wu) || !ggml_is_matrix(x) ||
        !ggml_is_contiguous(wg) || !ggml_is_contiguous(wu) || !ggml_is_contiguous(x) ||
        !ggml_is_contiguous(glu) || wg->view_offs % 16 || wu->view_offs % 16 ||
        x->view_offs % 16 || glu->view_offs % 16)
        return false;
    std::string mode(opt);
    if (mode == "1") mode = "f32";
    const u32 tokens = x->ne[1];
    std::string kname;
    u32 wg_rows = 2;
    if (mode == "uk2f32" || mode == "uk2hfma") {
        std::string m = (tokens == 1) ? "uk2f32" : mode;
        kname = "q8_gu_2048_c" + std::to_string(tokens) + "_" + m;
    } else {
        if (tokens != 4)
            return false;
        kname = "q8_gu_2048_" + mode + "_r2";
    }
    const u32 n = wg->ne[1];
    if (n % wg_rows != 0 || !p.dev->shaders.count(kname))
        return false;
    const u64 awg = p.addr(wg), awu = p.addr(wu), ax = p.addr(x), adst = p.addr(glu);
    if (!p.valid || (awg | awu | ax | adst) % 16 ||
        !safe_output(p, glu, wg) || !safe_output(p, glu, wu) || !safe_output(p, glu, x))
        return false;
    ba_args args = {{awg, ax, adst, awu}, {2048u, 0u, 0u, n}, {n / wg_rows, 1u, 1u}, 0};
    if (!p.emit(kname, args, ggml_row_size(GGML_TYPE_Q8_0, 2048) * n * 2))
        return false;
    j += 2;
    return true;
}

#ifdef BA_G13
// Gate, up and SwiGLU of a dense FFN of two or more columns in one kernel of mmr.comp (Q4_K and Q4_0;
// GGML_AGX_FAST_PREFILL=...,gu). A workgroup computes the same rows of both products with the plain
// kernel's arithmetic and stores silu(gate) * up: the two products are never written.
static bool mmr_gate_up_glu(Plan &p, const ggml_cgraph *graph, int &j)
{
    const FastPrefillCfg &fp = fast_prefill_cfg();
    if (!fp.on || !fp.gu || !graph->use_counts || !graph->visited_hash_set.size || j + 2 >= graph->n_nodes)
        return false;
    Tensor n0 = graph->nodes[j], n1 = graph->nodes[j + 1], glu = graph->nodes[j + 2];
    if (n0->op != GGML_OP_MUL_MAT || n1->op != GGML_OP_MUL_MAT || glu->op != GGML_OP_GLU ||
        has_matmul_scales(n0) || has_matmul_scales(n1) ||
        ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || glu->op_params[1] != 0 || glu->src[2] ||
        !ggml_node_has_n_uses(graph, j, 1) || !ggml_node_has_n_uses(graph, j + 1, 1) ||
        !(n1->flags & GGML_TENSOR_FLAG_COMPUTE) || !(glu->flags & GGML_TENSOR_FLAG_COMPUTE))
        return false;
    Tensor gate = glu->src[0], up = glu->src[1];
    if (!((gate == n0 && up == n1) || (gate == n1 && up == n0)))
        return false;
    Tensor wg = gate->src[0], wu = up->src[0], x = gate->src[1];
    if (!wg || !wu || !x || up->src[1] != x || gate->src[2] || up->src[2] || wg->type != wu->type ||
        x->type != GGML_TYPE_F32 || gate->type != GGML_TYPE_F32 || up->type != GGML_TYPE_F32 ||
        glu->type != GGML_TYPE_F32 || !ggml_is_matrix(wg) || !ggml_is_matrix(wu) || wg->ne[0] != wu->ne[0] ||
        wg->ne[1] != wu->ne[1] || x->ne[0] != wg->ne[0] || !ggml_are_same_shape(gate, up) ||
        !ggml_are_same_shape(gate, glu) || !ggml_is_contiguous(wg) || !ggml_is_contiguous(wu) ||
        !ggml_is_contiguous(x) || !ggml_is_contiguous(glu) || wg->view_offs % 16 || wu->view_offs % 16 ||
        x->view_offs % 16 || glu->view_offs % 16 || ggml_nelements(wg) > UINT32_MAX ||
        ggml_nbytes(wg) > UINT32_MAX || ggml_nelements(x) > UINT32_MAX || ggml_nelements(glu) > UINT32_MAX)
        return false;
    const u32 k = wg->ne[0], n = wg->ne[1], tokens = ggml_nrows(x);
    const size_t bytes = ggml_row_size(wg->type, k) * n;
    if (tokens < fp.min_cols || bytes < (1u << 20) || ggml_nelements(glu) != int64_t(n) * tokens)
        return false;
    // Where GGML_AGX_DEQUANT_GEMM takes the two products, they go to its kernels one by one.
    const auto half = [](Tensor product) {
        const auto prec = ggml_prec_get_src(product, 1);
        return prec == GGML_PREC_UNDEFINED || prec == GGML_PREC_F16;
    };
    if (p.dqg_for(wg->type, k, n, tokens, bytes, half(gate)) && p.dqg_for(wu->type, k, n, tokens, bytes, half(up)))
        return false;
    mmr_plan::Request r = p.mmr_request(wg->type, k, n, false, true);
    if (!r.fmt)
        return false;
    r.cols = tokens;
    const mmr_plan::Choice plan = mmr_plan::choose(r);
    const u64 awg = p.addr(wg), awu = p.addr(wu), ax = p.addr(x), ay = p.addr(glu);
    if (plan.parts.empty() || !p.valid || (awg | awu | ax | ay) % 16 || !safe_output(p, glu, wg) ||
        !safe_output(p, glu, wu))
        return false;
    u64 x_va = ax;
    const bool stage_x = !safe_output(p, glu, x);
    if (stage_x) {
        // ggml_gallocr may alias `glu` onto `x` when `x` is freed after `ffn_up` (happens on every
        // DFlash2 layer!). Under GGML_AGX_DFLASH_TURBO=1, stage the small `x` (208..416 KiB) into
        // BA_SCRATCH_VA before running the fused gate+up+SwiGLU kernel.
        if (!dflash_turbo_enabled() || ggml_nbytes(x) > BA_SCRATCH_BYTES || ba_prepare_scratch(p.dev->dev) != 0)
            return false;
        x_va = BA_SCRATCH_VA;
    }
    const size_t first = p.steps.size();
    if (stage_x) {
        const u32 count = ggml_nelements(x);
        ba_args cpy = {{ax, ax, BA_SCRATCH_VA}, {}, {ceildiv(count, 32u), 1u, 1u}, 0};
        cpy.push[24] = count;
        if (!p.emit("linear_copy", cpy))
            return false;
    }
    if (!p.mmr_emit(plan, r.prec, awg, x_va, ay, awu, k, n, bytes)) {
        p.steps.erase(p.steps.begin() + first, p.steps.end());
        return false;
    }
    j += 2;
    return true;
}
#endif

// Fuses GATED_DELTA_NET (replay128) + state VIEW + CPY into cache_s_l* by writing
// the updated state directly to state_dst via push[28..29], eliminating 30x 1-2 MB linear_copy.
// Fuses GATED_DELTA_NET (replay128) + state VIEW + CPY into cache_s_l* by writing
// the updated state directly to state_dst via push[28..29], eliminating 30x 1-2 MB linear_copy.
static bool gdn_replay_direct(Plan &p, const ggml_cgraph *graph, int &j)
{
    static const bool on = [] {
        const char *e = getenv("GGML_AGX_GDN_DIRECT");
        return e && !strcmp(e, "1");
    }();
    if (!on || !p.dev->shaders.count("replay128_direct") || !graph->use_counts || !graph->visited_hash_set.size)
        return false;
    Tensor t = graph->nodes[j];
    if (t->op != GGML_OP_GATED_DELTA_NET || t->type != GGML_TYPE_F32 || !t->src[6] ||
        t->op_params[0] != 1 || t->op_params[1] <= 0 || !ggml_is_contiguous(t))
        return false;
    Tensor a = t->src[0], b = t->src[1], c = t->src[2], g = t->src[3], beta = t->src[4], s = t->src[5];
    Tensor pk = t->src[6], pv = t->src[7], gb = t->src[8], rep = t->src[9];
    if (!a || !b || !c || !g || !beta || !s || !pv || !gb || !rep)
        return false;
    const u32 k = a->ne[0], n = a->ne[1], h = c->ne[1], tokens = c->ne[2], seq = c->ne[3];
    if (k != 128 || !n || !a->ne[3] || g->ne[0] != 1 || c->ne[0] != k || !ggml_are_same_shape(a, b) ||
        !ggml_are_same_stride(g, beta) || !ggml_is_contiguous(s) ||
        rep->type != GGML_TYPE_I32 || !ggml_is_contiguous(rep) || ggml_nelements(rep) != seq ||
        a->ne[3] != seq || h % n != 0 || pk->ne[2] != t->op_params[1] ||
        pk->ne[0] != k || pk->ne[1] != n || pk->ne[3] != seq ||
        pv->ne[0] != k || pv->ne[1] != h || pv->ne[2] != pk->ne[2] || pv->ne[3] != seq ||
        gb->ne[0] != 1 || gb->ne[1] != h || gb->ne[2] != 2 * pk->ne[2] || gb->ne[3] != seq)
        return false;
    for (Tensor x : {a, b, c, g, beta, s, pk, pv, gb})
        if (x->type != GGML_TYPE_F32 || x->nb[0] != 4)
            return false;
    int j_cpy = -1;
    for (int i = j + 1; i < graph->n_nodes && i <= j + 10; ++i) {
        Tensor u = graph->nodes[i];
        if (!(u->flags & GGML_TENSOR_FLAG_COMPUTE) || ggml_is_empty(u) ||
            u->op == GGML_OP_NONE || u->op == GGML_OP_VIEW || u->op == GGML_OP_RESHAPE ||
            u->op == GGML_OP_PERMUTE || u->op == GGML_OP_TRANSPOSE)
            continue;
        j_cpy = i;
        break;
    }
    if (j_cpy < 0)
        return false;
    Tensor cpy = graph->nodes[j_cpy];
    if (cpy->op != GGML_OP_CPY || cpy->type != GGML_TYPE_F32 || !ggml_is_contiguous(cpy))
        return false;
    Tensor ns = cpy->src[0];
    const size_t s_off_bytes = size_t(k) * h * tokens * seq * sizeof(float);
    const int64_t state_elems = int64_t(k) * k * h * seq;
    if (!ns || ns->op != GGML_OP_VIEW || ns->view_src != t || ns->type != GGML_TYPE_F32 ||
        (ns->flags & GGML_TENSOR_FLAG_OUTPUT) || (t->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        !ggml_is_contiguous(ns) || ns->view_offs != s_off_bytes ||
        ggml_nelements(ns) != state_elems || ggml_nelements(cpy) != state_elems)
        return false;
    int ns_refs = 0;
    for (int i = j + 1; i < graph->n_nodes; ++i) {
        Tensor u = graph->nodes[i];
        if (u == ns)
            continue;
        if (u->view_src == ns)
            return false;
        if (u->view_src == t && u->view_offs + ggml_nbytes(u) > s_off_bytes)
            return false;
        for (int m = 0; m < GGML_MAX_SRC; ++m) {
            if (u->src[m] == ns) {
                if (u != cpy || m != 0)
                    return false;
                ++ns_refs;
            }
            if (u->src[m] == t && u->op != GGML_OP_VIEW)
                return false;
        }
    }
    if (ns_refs != 1)
        return false;
    // Verify cpy destination is safe against all inputs (in-place identical to s is safe per-thread).
    for (Tensor x : {a, b, c, g, beta, s, pk, pv, gb, rep, t})
        if (!safe_output(p, cpy, x, x == s))
            return false;
    const u64 dst_va = p.addr(cpy);
    if (!p.valid || dst_va % alignof(float))
        return false;
    ba_args args = {{p.addr(a), p.addr(b), p.addr(c), p.addr(g), p.addr(beta), p.addr(s), p.addr(t), p.addr(rep)},
                    {h, tokens, seq, k * h * tokens * seq},
                    {h, seq, k},
                    0};
    if (!p.valid || args.buffers[7] % alignof(int32_t))
        return false;
    u32 *pp = args.push + 4;
    for (Tensor x : {a, b, c, beta})
        for (int i = 1; i <= 3; ++i)
            *pp++ = x->nb[i] / 4;
    *pp++ = n;
    *pp++ = seq / a->ne[3];
    *pp++ = bits(1.f / sqrtf(k));
    *pp++ = t->op_params[0];
    *pp++ = t->op_params[1];
    *pp++ = t->op_params[2];
    for (Tensor pending : {pk, pv, gb}) {
        if (!ggml_is_contiguous(pending) || ggml_nelements(pending) > UINT32_MAX)
            return false;
        const u64 va = p.addr(pending);
        if (!p.valid || va % alignof(float))
            return false;
        *pp++ = u32(va);
        *pp++ = u32(va >> 32);
    }
    *pp++ = u32(dst_va);
    *pp++ = u32(dst_va >> 32);
    if (!p.emit("replay128_direct", args))
        return false;
    j = j_cpy;
    return true;
}

// Fuses shared_expert_gate (F32 MUL_MAT 2048x1) + SIGMOID + MUL + ADD (prefill_shared).
// Opt-in via GGML_AGX_SHARED_GATE=1. Eliminates 40 serialized 1-wg launches per verify + 3 per draft.
static bool shared_gate_fused(Plan &p, const ggml_cgraph *graph, int &j)
{
    static const bool on = [] {
        const char *e = getenv("GGML_AGX_SHARED_GATE");
        return e && !strcmp(e, "1");
    }();
    if (!on || !p.dev->permits(BA_SHARED_GATE) || !p.dev->shaders.count("prefill_shared_gate") || !graph->use_counts ||
        !graph->visited_hash_set.size || j + 3 >= graph->n_nodes)
        return false;
    Tensor mm = graph->nodes[j], sig = graph->nodes[j + 1], mul = graph->nodes[j + 2], dst = graph->nodes[j + 3];
    if (mm->op != GGML_OP_MUL_MAT || sig->op != GGML_OP_UNARY || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID ||
        mul->op != GGML_OP_MUL || dst->op != GGML_OP_ADD ||
        sig->src[0] != mm || mul->src[1] != sig || dst->src[1] != mul ||
        !ggml_node_has_n_uses(graph, j, 1) || !ggml_node_has_n_uses(graph, j + 1, 1) ||
        !ggml_node_has_n_uses(graph, j + 2, 1) ||
        !(sig->flags & GGML_TENSOR_FLAG_COMPUTE) || !(mul->flags & GGML_TENSOR_FLAG_COMPUTE) ||
        !(dst->flags & GGML_TENSOR_FLAG_COMPUTE))
        return false;
    Tensor wg = mm->src[0], x = mm->src[1], expert = mul->src[0], routed = dst->src[0];
    if (!wg || !x || !expert || !routed || has_matmul_scales(mm))
        return false;
    const u32 n = x->ne[1];
    if (n < 1 || n > 16)
        return false;
    auto shape = [](Tensor t, u32 d0, u32 d1) {
        return t && t->type == GGML_TYPE_F32 && t->ne[0] == d0 && t->ne[1] == d1 &&
               t->ne[2] == 1 && t->ne[3] == 1 && ggml_is_contiguous(t);
    };
    if (!shape(wg, 2048, 1) || !shape(x, 2048, n) || !shape(mm, 1, n) || !shape(sig, 1, n) ||
        !shape(expert, 2048, n) || !shape(mul, 2048, n) || !shape(routed, 2048, n) || !shape(dst, 2048, n))
        return false;
    const u64 awg = p.addr(wg), ax = p.addr(x), ae = p.addr(expert), ar = p.addr(routed), ad = p.addr(dst);
    if (!p.valid || (awg | ax | ae | ar | ad) % 16 ||
        !safe_output(p, dst, wg) || !safe_output(p, dst, x) ||
        !safe_output(p, dst, expert, true) || !safe_output(p, dst, routed, true))
        return false;
    ba_args args = {{awg, ax, ae, ar, ad}, {}, {n, 1u, 1u}, 0};
    if (!p.emit("prefill_shared_gate", args))
        return false;
    j += 3;
    return true;
}

// verify: 0 for prefill, else a mask (1 = HC, 2 = shared) at verify widths, 1 to 16 tokens.
static bool prefill_gate(Plan &p, const ggml_cgraph *graph, int &j, unsigned verify = 0)
{
    static const auto enabled = [](const char *key) {
        const char *v = getenv(key);
        return v && !strcmp(v, "1");
    };
    static const bool prefill_hc = enabled("GGML_AGX_PREFILL_HC");
    static const bool prefill_shared = enabled("GGML_AGX_PREFILL_SHARED");
    const bool hc = verify ? (verify & 1) != 0 : prefill_hc && p.dev->permits(BA_PREFILL_HC);
    const bool shared = verify ? (verify & 2) != 0 : prefill_shared && p.dev->permits(BA_PREFILL_SHARED);
    const int64_t lo = verify ? 1 : 256, hi = verify ? 16 : 1024;
    if ((!hc && !shared) || !graph->use_counts || !graph->visited_hash_set.size || j+2 >= graph->n_nodes)
        return false;
    auto nodes = graph->nodes + j;
    Tensor sig = nodes[0], raw = sig->src[0], mid = nodes[1], dst = nodes[2];
    if (ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || !raw || !ggml_node_has_n_uses(graph, j, 1) ||
        !ggml_node_has_n_uses(graph, j+1, 1) || !(mid->flags & GGML_TENSOR_FLAG_COMPUTE) ||
        !(dst->flags & GGML_TENSOR_FLAG_COMPUTE) || raw->type != GGML_TYPE_F32 ||
        !ggml_is_matrix(raw) || raw->ne[1] < lo || raw->ne[1] > hi)
        return false;
    for (Tensor t : {sig, mid, dst})
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t))
            return false;
    const u32 n = raw->ne[1];
    auto shape = [](Tensor t, u32 x, u32 y, u32 z) {
        return t && t->type == GGML_TYPE_F32 && t->ne[0] == x && t->ne[1] == y &&
               t->ne[2] == z && t->ne[3] == 1 && ggml_is_contiguous(t);
    };
    if (shared && raw->ne[0] == 1 && mid->op == GGML_OP_MUL && dst->op == GGML_OP_ADD &&
        mid->src[1] == sig && dst->src[1] == mid && p.dev->shaders.count("prefill_shared")) {
        Tensor expert = mid->src[0], routed = dst->src[0];
        if (!shape(raw, 1, n, 1) || !shape(expert, 2048, n, 1) || !shape(routed, 2048, n, 1) ||
            !shape(dst, 2048, n, 1) || !safe_output(p, dst, raw) || !safe_output(p, dst, expert, true) ||
            !safe_output(p, dst, routed, true))
            return false;
        ba_args args = {{p.addr(raw), p.addr(expert), p.addr(routed), p.addr(dst)}, {}, {8*n, 1, 1}, 0};
        if (!p.emit("prefill_shared", args))
            return false;
        j += 2;
        return true;
    }
    if (!hc || raw->ne[0] != 4 || raw->nb[0] != 4 || raw->nb[1] % 4 || ggml_nbytes(raw) > UINT32_MAX ||
        mid->op != GGML_OP_SCALE || mid->src[0] != sig || param(mid, 0) != 2.f || param(mid, 1) != 0.f ||
        dst->op != GGML_OP_DSV4_HC_POST || dst->src[2] != mid || dst->src[3] ||
        !p.dev->shaders.count("prefill_gain") || j+4 >= graph->n_nodes)
        return false;
    // Some layers insert a shape-preserving alias before normalization.
    const int idx = nodes[3]->op == GGML_OP_RESHAPE && nodes[3]->src[0] == dst ? 4 : 3;
    if (j+idx+1 >= graph->n_nodes || !ggml_can_fuse(graph, j+idx, {GGML_OP_RMS_NORM, GGML_OP_MUL}))
        return false;
    Tensor x = dst->src[0], residual = dst->src[1], norm = nodes[idx], scaled = nodes[idx+1];
    Tensor gain = scaled->src[1];
    if (norm->src[0] != nodes[idx-1] || scaled->src[0] != norm ||
        !(norm->flags & GGML_TENSOR_FLAG_COMPUTE) || !(scaled->flags & GGML_TENSOR_FLAG_COMPUTE) ||
        !shape(x, 2048, n, 1) || !shape(gain, 2048, 4, 1) || !safe_output(p, dst, scaled))
        return false;
    for (Tensor t : {residual, dst, Tensor(norm->src[0]), norm, scaled})
        if (!shape(t, 2048, 4, n))
            return false;
    // In the tensor graph the final gain write often overlaps a shifted
    // slice of the old residual. Keep a dispatch boundary after HC_POST.
    if (!safe_output(p, dst, x) || !safe_output(p, dst, raw) || !safe_output(p, dst, gain) ||
        !safe_output(p, dst, residual, true) || !safe_output(p, scaled, gain))
        return false;
    if (!p.node(dst))
        return false;
    // HC_POST already supports a scaled sigmoid on its strided input.
    auto &post = p.steps.back().args;
    post.buffers[2] = p.addr(raw);
    post.push[7] = 1;
    post.push[8] = raw->nb[1] / 4;
    post.push[20] = 1;
    post.push[22] = 0x40000000u;
    ba_args args = {{p.addr(dst), p.addr(scaled), p.addr(gain)}, {}, {4*n, 1, 1}, 0};
    memcpy(args.push, norm->op_params, sizeof(float));
    args.push[1] = 3;
    if (!p.emit("prefill_gain", args))
        return false;
    j += idx+1;
    return true;
}

#include "verify-fuse.h"
#include "dense-fuse.h"
#include "dflash-turbo.h"
#include "q36-turbo.h"
#include "barrier-elide.h"
#include "solo3-block.h"

// Plan one compute node, advancing j only past operations covered by a
// successful match. The unfused path also serves as the comparison baseline.
// *dense reports a match of the opt-in dense graph fusion (dense-fuse.h). A fused attention block
// (solo3-block.h) reports itself in *block, and records the footprint of each of its launches in *fps.
static ggml_status plan_node(Plan &p, const ggml_cgraph *graph, int &j, bool *dense = nullptr,
                             std::vector<BeFootprint> *fps = nullptr, bool *block = nullptr)
{
    Tensor t = graph->nodes[j];
    if (p.allow_fusion) {
        bool done = false;
#ifdef BA_G13
        const bool attention = s3_block(p, graph, j, fps);
        const bool turbo = !attention && q36_turbo_fuse(p, graph, j);
        const bool fused = attention || (!turbo && dense_fuse(p, graph, j));
#else
        constexpr bool attention = false, turbo = false, fused = false;
        (void)fps;
#endif
        if (dense)
            *dense = fused;
        if (block)
            *block = attention;
        if (turbo || fused || dflash_turbo_fuse(p, graph, j) || verify_fuse(p, graph, j)) {
            done = true;
#ifdef BA_G13
        } else if (t->op == GGML_OP_MUL_MAT_ID && expert_gu_q4k_v3(p, graph, j)) {
            done = true;
#endif
        } else if (t->op == GGML_OP_MUL_MAT_ID && expert_gu_swiglu(p, graph, j)) {
            done = true;
#ifdef BA_G13
        } else if (t->op == GGML_OP_MUL_MAT_ID && expert_gu_q8_fast(p, graph, j)) {
            done = true;
#endif
        } else if (t->op == GGML_OP_MUL_MAT && q8_gu_swiglu(p, graph, j)) {
            done = true;
#ifdef BA_G13
        } else if (t->op == GGML_OP_MUL_MAT && mmr_gate_up_glu(p, graph, j)) {
            done = true;
#endif
        } else if (t->op == GGML_OP_MUL_MAT && shared_gate_fused(p, graph, j)) {
            done = true;
        } else if (t->op == GGML_OP_GATED_DELTA_NET && gdn_replay_direct(p, graph, j)) {
            done = true;
        }
#ifndef BA_AGX3
        else if (t->op == GGML_OP_RMS_NORM && rms_mul(p, graph, j)) {
            ++j;
            done = true;
        }
#endif
        else if (t->op == GGML_OP_UNARY && prefill_gate(p, graph, j)) {
            done = true;
        } else {
            static const char *weight_opt = getenv("GGML_AGX_WEIGHTED8");
            if (((weight_opt && !strcmp(weight_opt, "1")) || q36_turbo_enabled()) && t->op == GGML_OP_MUL &&
                j + 15 < graph->n_nodes && p.dev->permits(BA_WEIGHTED8) &&
                graph->nodes[j + 9]->op == GGML_OP_ADD && sum_eight(p, graph, j + 9, true)) {
                j += 15;
                done = true;
            } else if (t->op == GGML_OP_ADD && sum_eight(p, graph, j)) {
                j += 6;
                done = true;
            }
        }
        if (done)
            return GGML_STATUS_SUCCESS;
    }
    if (!p.node(t)) {
        dump("invalid", t);
        return GGML_STATUS_FAILED;
    }
    return GGML_STATUS_SUCCESS;
}

static bool allow_fusions(const ba_device *dev)
{
    static const char *disable = getenv("GGML_AGX_DISABLE_FUSIONS");
    return ba_feature_policy(dev, BA_FUSIONS) == BA_AUTO && (!disable || strcmp(disable, "1"));
}

static ggml_status compute(ggml_backend_t backend, ggml_cgraph *graph)
{
    auto *stream = instance(backend);
    auto d = stream->owner;
    std::lock_guard<std::mutex> lock(d->mutex);
    if (d->failed)
        return GGML_STATUS_FAILED;
#ifdef BA_G13
    if (q36_turbo_enabled() && !q36_turbo_kernels(d.get()))
        return GGML_STATUS_FAILED;
#endif
    // Profiling intentionally synchronizes between kernels. Report those
    // numbers separately from intact-stream timing and always label them.
    using Clock = std::chrono::steady_clock;
    static const bool isolate = getenv("GGML_AGX_PROFILE") != nullptr;
    static const char *marker = getenv("GGML_AGX_PROFILE_MARKER");
    static const bool full_profile = getenv("GGML_AGX_PROFILE_FULL") != nullptr;
    static const bool timing = isolate || marker || getenv("GGML_AGX_TIMING") != nullptr;
    auto start = timing ? Clock::now() : Clock::time_point{};
    auto elapsed = [](auto from) {
        return std::chrono::duration<double, std::micro>(Clock::now() - from).count();
    };
    const u64 t_compute = timeline.file ? Timeline::now() : 0;
    const bool elide = be_enabled() && d->permits(BA_ELIDE_BARRIERS);
    static const char *prefill_marker = getenv("GGML_AGX_PREFILL_MARKER");
    static const bool id_stats = getenv("GGML_AGX_ID_STATS") != nullptr;
    // A saved plan stands in for planning where nothing looks at the plan
    // or at the planner itself.
    const size_t nodes = size_t(ggml_graph_n_nodes(graph));
    const bool keep = plan_cache && !isolate && !marker && !prefill_marker && !id_stats && !trace && nodes &&
                      nodes <= Device::max_planned_nodes;
    const Device::Planned *saved = keep ? d->planned(graph) : nullptr;
    const bool plan = !saved || plan_cache == 2;
    Plan p;
    p.dev = d.get();
    p.allow_fusion = allow_fusions(d->dev);
    std::vector<BeFootprint> fps;
    if (plan) {
        p.steps.reserve(ggml_graph_n_nodes(graph));
        if (elide)
            fps.reserve(ggml_graph_n_nodes(graph));
    }
    for (int j = 0; plan && j < ggml_graph_n_nodes(graph); ++j) {
        auto t = ggml_graph_node(graph, j);
        if (!(t->flags & GGML_TENSOR_FLAG_COMPUTE) || ggml_is_empty(t))
            continue;
        if (trace)
            dump("run", t);
        const int j_start = j;
        const size_t s_start = p.steps.size();
        bool dense = false, block = false;
        if (plan_node(p, graph, j, &dense, elide ? &fps : nullptr, &block) != GGML_STATUS_SUCCESS)
            return GGML_STATUS_FAILED;
        if (elide && !block) {
            if (dense && p.steps.size() == s_start + 2) {
                // df_cache has two ordinary SSBO launches, with no private
                // scratch. Give the producer the entire conservative union,
                // so independent Q work can overlap it. Keep the consumer
                // opaque to force both KV visibility and the cache fence.
                be_record_footprint(p, fps, graph, j_start, j, s_start, s_start + 1);
                fps.emplace_back().opaque = true;
            } else {
                be_record_footprint(p, fps, graph, j_start, j, s_start, p.steps.size());
            }
        }
    }
    if (!saved && p.steps.empty())
        return GGML_STATUS_SUCCESS;
    // Optional separate diagnostic after intact requests on a resident
    // model. Keep the default cap unless explicitly profiling prefill.
    // Never turn an asynchronous queue synchronous via the marker.
    const bool profile = isolate || (marker && !stream->async && (full_profile || p.steps.size() <= 128) &&
                                     access(marker, F_OK) == 0);
    // Separate diagnostic request only. For Qwen4 graph cuts within a
    // large prefill, the host reduction between successive subgraphs
    // already drains both ranks. Small verify and draft graphs stay intact.
    if (stream->async && prefill_marker &&
        access(prefill_marker, F_OK) == 0) {
        std::vector<const char *> names;
        u32 tokens = 0;
        for (const auto &step : p.steps) {
            const char *name = nullptr;
            for (const auto &[key, kernel] : d->shaders) {
                if (&kernel != step.kernel)
                    continue;
                if (!key.compare(0, 6, "id_mm_") || !key.compare(0, 6, "dense_") ||
                    !key.compare(0, 3, "mm_") || key == "replay128" || key == "attn256" || key == "prep8") {
                    name = key.c_str();
                    tokens = std::max(tokens, step.args.push[1]);
                }
                break;
            }
            names.push_back(name);
        }
        if (tokens >= 256) {
            if (!d->drain())
                return GGML_STATUS_FAILED;
            for (size_t i = 0; i < names.size();) {
                size_t end = i + 1;
                size_t work = p.steps[i].work;
                // Fence the named kernels individually and amortize the
                // fence over each intervening run of pointwise operations.
                while (!names[i] && end < names.size() && !names[end] &&
                       end - i < max_steps && work + p.steps[end].work <= command_budget)
                    work += p.steps[end++].work;
                const auto before = Clock::now();
                if (!d->queue(p.steps.data() + i, end - i, false, false) || !d->drain())
                    return GGML_STATUS_FAILED;
                const auto us = elapsed(before);
                const auto &args = p.steps[i].args;
                const auto at = std::chrono::duration_cast<std::chrono::microseconds>(before.time_since_epoch());
                const u32 keys = names[i] && !strcmp(names[i], "attn256") ? args.push[9] : 0;
                fprintf(stderr, "PP_OP %lld %u %u %s %zu %u %u %u %.3f\n",
                        (long long) at.count(), tokens, keys, names[i] ? names[i] : "other",
                        end - i, args.groups[0], args.groups[1], args.groups[2], us);
                i = end;
            }
            return GGML_STATUS_SUCCESS;
        }
    }
    if (!profile) {
        // Synchronous and queued execution take the same road. Each command
        // of the graph is looked up by content among the saved streams,
        // recorded only if it is new, and submitted without waiting for the
        // one before it. A synchronous backend waits once, at the end. So a
        // graph that needs several commands is replayed like any other, and
        // the GPU runs them back to back.
        const size_t recorded = d->recorded, commands = d->recorded + d->replayed;
        const unsigned depth = stream->defer || d->check ? 0
                               : queue_depth >= 0        ? unsigned(queue_depth)
                               : stream->async           ? 0u
                                                         : 1u;
        // Where each command ends, and which barriers within it can go.
        std::vector<size_t> ends;
        for (size_t first = 0; first < p.steps.size();) {
            size_t end = first, work = 0;
            while (end < p.steps.size() && end - first < max_steps) {
                const auto &step = p.steps[end];
                if (end > first && work + step.work > command_budget)
                    break;
                work += step.work;
                end++;
            }
            if (elide)
                be_apply_chunk(p.steps.data(), fps.data(), first, end);
            ends.push_back(end);
            first = end;
        }
        if (saved && plan && (p.steps != saved->steps || ends != saved->ends))
            GGML_ABORT("AGX saved plan differs from a new one (GGML_AGX_PLAN_CACHE=verify)");
        if (keep && !saved)
            d->remember(graph, p.steps, ends);
        if (keep && stats)
            fprintf(stderr, "AGX plan %s\n", saved ? "reused" : "made");
        const std::vector<Step> &steps = saved ? saved->steps : p.steps;
        const std::vector<size_t> &cuts = saved ? saved->ends : ends;
        const auto queued = timing ? Clock::now() : Clock::time_point{};
        const double prepare = timing ? elapsed(start) : 0;
        bool ok = true;
        size_t first = 0;
        for (size_t i = 0; ok && i < cuts.size(); ++i) {
            ok = d->throttle(depth) && d->queue(steps.data() + first, cuts[i] - first, false, stream->defer);
            first = cuts[i];
        }
        // Whatever was submitted is waited for, also after a failure.
        if (!stream->async && !d->drain())
            ok = false;
        if (!ok)
            return GGML_STATUS_FAILED;
        // As before for a synchronous graph: one line for the whole of it.
        const char *how = d->recorded == recorded ? "replay" : "record";
        if (stats && !stream->async)
            fprintf(stderr, "AGX %s %zu dispatches\n", how, steps.size());
        if (timing && !stream->async)
            fprintf(stderr, "AGX_TIME %s %zu %zu %.3f %.3f %.3f\n", how, steps.size(),
                    d->recorded + d->replayed - commands, prepare, elapsed(queued), elapsed(start));
        if (timeline.file)
            timeline.add('C', t_compute, Timeline::now(), u32(ggml_graph_n_nodes(graph)), u32(steps.size()));
        // GGML_AGX_ID_STATS=1: diagnostic, synchronizes after every graph. For each routed expert matmul of a
        // large batch, read the expert IDs back and report how full the 32-column tiles are (IDs per tile
        // slot actually multiplied). IDs whose memory a later node reused fail the range check and are skipped.
        if (id_stats) {
            bool drained = false;
            for (int j = 0; j < ggml_graph_n_nodes(graph); ++j) {
                auto t = ggml_graph_node(graph, j);
                if (t->op != GGML_OP_MUL_MAT_ID || !t->src[2] || !t->src[2]->data || t->src[2]->type != GGML_TYPE_I32)
                    continue;
                const auto *a = t->src[0], *ids = t->src[2];
                const u32 experts = a->ne[2], slots = ids->ne[0], tokens = ids->ne[1];
                if (tokens < 32)
                    continue;
                if (!drained && !d->drain())
                    return GGML_STATUS_FAILED;
                drained = true;
                std::vector<u32> count(experts);
                const int32_t *v = (const int32_t *)ids->data;
                bool valid = true;
                for (size_t i = 0; valid && i < size_t(slots) * tokens; ++i)
                    if (v[i] < 0 || u32(v[i]) >= experts)
                        valid = false;
                    else
                        count[v[i]]++;
                if (!valid) {
                    fprintf(stderr, "AGX id stats: %s IDs not readable\n", t->name);
                    continue;
                }
                u32 active = 0, top = 0, t16 = 0, t32 = 0, t64 = 0;
                for (u32 c : count) {
                    active += c != 0;
                    top = std::max(top, c);
                    t16 += (c + 15) / 16;
                    t32 += (c + 31) / 32;
                    t64 += (c + 63) / 64;
                }
                static int shown = 0;
                if (shown < 6) {
                    ++shown;
                    fprintf(stderr, "AGX id stats: %s first IDs", t->name);
                    for (u32 i = 0; i < 24 && i < slots * tokens; ++i)
                        fprintf(stderr, " %d", v[i]);
                    fprintf(stderr, " src op %s\n", ggml_op_name(ids->op));
                }
                const double n = double(slots) * tokens;
                fprintf(stderr,
                        "AGX id stats: %s type %s k %u n %u tokens %u experts %u active %u top %u tiles32 %u "
                        "fill16 %.3f fill32 %.3f fill64 %.3f\n",
                        t->name, ggml_type_name(a->type), u32(a->ne[0]), u32(a->ne[1]), tokens, experts, active, top,
                        t32, n / (16.0 * t16), n / (32.0 * t32), n / (64.0 * t64));
            }
        }
        return GGML_STATUS_SUCCESS;
    }
    // Profiling only from here: one kernel per command, each waited for, in
    // slot 0. The saved streams go first, with everything that is in flight.
    if ((d->used || d->pending || d->nopen || !d->cache.empty()) && !d->invalidate())
        return GGML_STATUS_FAILED;
    const double prepare = elapsed(start);
    double submit = 0;
    for (size_t i = 0; i < p.steps.size(); ++i) {
        const Step &step = p.steps[i];
        ba_reset(d->dev);
        if (d->record(step)) {
            d->refused(step, i);
            return GGML_STATUS_FAILED;
        }
        const auto before = Clock::now();
        if (ba_run(d->dev)) {
            d->pending = ba_busy(d->dev);
            d->failed = true;
            return GGML_STATUS_FAILED;
        }
        const double us = elapsed(before);
        submit += us;
        for (const auto &entry : d->shaders)
            if (&entry.second == step.kernel) {
                fprintf(stderr, "AGX_SYNC %s %u %u %u %zu %.3f\n", entry.first.c_str(), step.args.groups[0],
                        step.args.groups[1], step.args.groups[2], step.work, us);
                break;
            }
    }
    fprintf(stderr, "AGX_TIME isolated %zu %zu %.3f %.3f %.3f\n", p.steps.size(), p.steps.size(), prepare, submit,
            elapsed(start));
    return GGML_STATUS_SUCCESS;
}
static const std::string &render_node()
{
    static const std::string path = [] {
        char node[256];
        return ba_probe(node, sizeof(node)) == 0 ? std::string(node) : std::string();
    }();
    return path;
}

static FILE *memory_limit()
{
    struct stat st;
    if (stat(render_node().c_str(), &st) || !S_ISCHR(st.st_mode))
        return nullptr;
    char path[128];
    snprintf(path, sizeof(path), "/sys/dev/char/%u:%u/device/gpu_mem_limit_pct",
             major(st.st_rdev), minor(st.st_rdev));
    return fopen(path, "r");
}

static void memory(ggml_backend_dev_t, size_t *available, size_t *total)
{
    size_t physical = sysconf(_SC_PHYS_PAGES) * sysconf(_SC_PAGESIZE);
    unsigned pct = 50;
    if (auto f = memory_limit()) {
        if (fscanf(f, "%u", &pct) != 1)
            pct = 50;
        else if (!pct || pct > 100)
            pct = 100; // the driver reads 0 and anything above 100 as no limit
        fclose(f);
    }
    *total = physical * pct / 100;
    *available = *total;
    if (auto f = fopen("/proc/meminfo", "r")) {
        char line[160];
        size_t kb;
        while (fgets(line, sizeof(line), f))
            if (sscanf(line, "MemAvailable: %zu", &kb) == 1)
                *available = std::min(kb * 1024, *total);
        fclose(f);
    }
}
static ggml_backend_t create(ggml_backend_dev_t dev, const char *)
{
    auto d = acquire();
    if (!d)
        return nullptr;
    static ggml_guid guid = {0x90, 0xaa, 0xb8, 0x59, 0x04, 0x5f, 0x46, 0x31,
                             0xbb, 0x91, 0x4f, 0x21, 0xc8, 0xa9, 0x1c, 0x21};
    ggml_backend_i i{};
    i.get_name = [](ggml_backend_t) { return "AGX0"; };
    i.free = [](ggml_backend_t b) {
        ba_synchronize(b);
        delete instance(b);
        delete b;
    };
    i.graph_compute = compute;
    i.synchronize = [](ggml_backend_t b) {
        if (!ba_synchronize(b))
            GGML_ABORT("AGX queued GPU execution failed");
    };
    const char *opt = getenv("GGML_AGX_ASYNC");
    return new ggml_backend{&guid, i, dev, new Backend{d, opt && !strcmp(opt, "1")}};
}
static ggml_backend_reg_t registry()
{
    static struct ggml_backend_reg reg{};
    static ggml_backend_device dev{};
    reg.api_version = GGML_BACKEND_API_VERSION;
    reg.iface.get_name = [](ggml_backend_reg_t) { return "AGX"; };
    reg.iface.get_device_count = [](ggml_backend_reg_t) { return size_t(!render_node().empty()); };
    reg.iface.get_device = [](ggml_backend_reg_t, size_t i) {
        return i || render_node().empty() ? nullptr : &dev;
    };
#ifdef GGML_AGX_COMM
    reg.iface.get_proc_address = [](ggml_backend_reg_t, const char *name) {
        return ba_comm_get_proc_address(name);
    };
#endif
    dev.reg = &reg;
    auto &i = dev.iface;
    i.get_name = [](ggml_backend_dev_t) { return "AGX0"; };
#ifdef BA_G15S
    i.get_description = [](ggml_backend_dev_t) { return "Apple G15S kernels (untested, native Aurora DRM)"; };
#elif defined(BA_G16)
    i.get_description = [](ggml_backend_dev_t) { return "Apple G16S kernels (native Aurora DRM)"; };
#elif defined(BA_G14X)
    i.get_description = [](ggml_backend_dev_t) { return "Apple G14X kernels (native Aurora DRM)"; };
#else
    i.get_description = [](ggml_backend_dev_t) { return "Apple G13S kernels (native Aurora DRM)"; };
#endif
    i.get_type = [](ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_GPU; };
    i.get_memory = memory;
    i.get_props = [](ggml_backend_dev_t d, ggml_backend_dev_props *p) {
        *p = {};
        p->name = d->iface.get_name(d);
        p->description = d->iface.get_description(d);
        p->type = d->iface.get_type(d);
        memory(d, &p->memory_free, &p->memory_total);
    };
    i.init_backend = create;
    i.get_buffer_type = [](ggml_backend_dev_t) { return &buft; };
    i.supports_buft = [](ggml_backend_dev_t, ggml_backend_buffer_type_t type) { return type == &buft; };
    i.supports_op = [](ggml_backend_dev_t, Tensor t) {
        bool ok = Plan{}.node(t);
        if (trace && !ok)
            dump("skip", t);
        return ok;
    };
    buft.device = &dev;
    buft.iface.get_name = [](ggml_backend_buffer_type_t) { return "AGX0"; };
    buft.iface.alloc_buffer = allocate;
    buft.iface.get_alignment = [](ggml_backend_buffer_type_t) { return size_t(256); };
    buft.iface.get_max_size = [](ggml_backend_buffer_type_t) { return size_t(1) << 31; };
    return &reg;
}
} // namespace
bool ba_tensor_mapping(const ggml_tensor *tensor, ba_mapping *out)
{
    return mapping(tensor, out, nullptr);
}

bool ba_async_enable(ggml_backend_t backend)
{
    auto *b = instance(backend);
    if (!b || getenv("GGML_AGX_PROFILE"))
        return false;
    std::lock_guard<std::mutex> lock(b->owner->mutex);
    b->async = !b->owner->failed;
    return b->async;
}

bool ba_is_async(ggml_backend_t backend)
{
    auto *b = instance(backend);
    if (!b)
        return false;
    std::lock_guard<std::mutex> lock(b->owner->mutex);
    return b->async;
}

bool ba_async_disable(ggml_backend_t backend)
{
    auto *b = instance(backend);
    if (!b)
        return false;
    std::lock_guard<std::mutex> lock(b->owner->mutex);
    if (b->defer)
        return false;
    const bool ok = b->owner->drain();
    b->async = false;
    return ok;
}

bool ba_defer(ggml_backend_t backend, bool enable)
{
    auto *b = instance(backend);
    if (!b)
        return false;
    std::lock_guard<std::mutex> lock(b->owner->mutex);
    if (!b->async || b->owner->failed || (enable && !b->owner->permits(BA_DEFER)) ||
        (!enable && !b->owner->cut()))
        return false;
    b->defer = enable;
    return true;
}

bool ba_cut(ggml_backend_t backend)
{
    auto *b = instance(backend);
    if (!b)
        return false;
    std::lock_guard<std::mutex> lock(b->owner->mutex);
    return b->async && b->owner->cut();
}

bool ba_chain(ggml_backend_t backend, bool enable)
{
    auto *b = instance(backend);
    if (!b)
        return false;
    Device &d = *b->owner;
    std::lock_guard<std::mutex> lock(d.mutex);
    // The open packet was collected under the limits that are about to change.
    const bool ok = d.cut();
    // Chaining is deferral with wider packets: both of the chip's policies have to allow it
    // (ba_wide asks for BA_JOIN_CDM itself).
    d.wide = ba_wide(d.dev, enable && ok && b->async && d.permits(BA_DEFER));
    return enable ? d.wide != 0 : ok;
}

int ba_try_cut(ggml_backend_t backend)
{
    auto *b = instance(backend);
    if (!b)
        return -1;
    Device &d = *b->owner;
    std::unique_lock<std::mutex> lock(d.mutex, std::try_to_lock);
    if (!lock.owns_lock())
        return 0;
    if (!b->async || d.failed)
        return -1;
    if (!d.nopen || !ba_queue_ready(d.dev))
        return 0;
    return d.cut() ? 1 : -1;
}

uint64_t ba_submitted(ggml_backend_t backend)
{
    auto *b = instance(backend);
    return b ? b->owner->submitted.load(std::memory_order_acquire) : 0;
}

bool ba_synchronize(ggml_backend_t backend)
{
    auto *b = instance(backend);
    if (!b)
        return false;
    std::lock_guard<std::mutex> lock(b->owner->mutex);
    return b->owner->drain();
}

bool ba_evict_buffer(ggml_backend_t backend, size_t bytes, uint64_t *gpu_address)
{
    if (!instance(backend) || !bytes || !gpu_address)
        return false;
    ggml_backend_buffer_t b = allocate(&buft, bytes);
    if (!b)
        return false;
    memset(storage(b)->base, 0, bytes);
    *gpu_address = storage(b)->va;
    return true;
}

void ba_timeline_flush(void)
{
    timeline.flush();
}
bool ba_set_completion_check(ggml_backend_t backend, bool (*check)(void *), void *arg)
{
    auto *b = instance(backend);
    if (!b)
        return false;
    Device &d = *b->owner;
    std::lock_guard<std::mutex> lock(d.mutex);
    if (check && d.check)
        return false;
    bool ok = d.drain();
    if (ok || !check) {
        d.check = check;
        d.check_arg = arg;
    }
    return ok;
}

bool ba_staging_alloc(ggml_backend_t backend, size_t bytes, ba_mapping *out)
{
    auto *b = instance(backend);
    if (!b || !out)
        return false;
    Device &d = *b->owner;
    std::lock_guard<std::mutex> lock(d.mutex);
    if (d.failed || d.staging.cpu_base)
        return false;
    // The GPU polls cache lines the CPU writes here, which has only been proven
    // on tested chips. Refusing makes both ranks agree on host staging.
    if (!d.permits(BA_GPU_DIRECT)) {
        fprintf(stderr, "[ggml-agx] GPU-direct communication is off for this chip\n");
        return false;
    }
    u32 handle;
    auto ptr = ba_alloc_shared(d.dev, bytes, &handle);
    if (!ptr)
        return false;
    *out = d.staging = {ptr, BA_STAGING_VA, bytes, 0, handle, ba_drm_fd(d.dev)};
    return true;
}

bool ba_staging_free(ggml_backend_t backend, ba_mapping *inout)
{
    auto *b = instance(backend);
    if (!b || !inout)
        return false;
    Device &d = *b->owner;
    std::lock_guard<std::mutex> lock(d.mutex);
    auto &m = d.staging;
    if (!m.cpu_base || m.cpu_base != inout->cpu_base || m.handle != inout->handle ||
        m.drm_fd != inout->drm_fd || d.check)
        return false;
    d.invalidate();
    if (d.pending)
        return false;
    if (ba_free(d.dev, m.cpu_base, m.gpu_base, m.size, m.handle))
        d.failed = true;
    m = *inout = {};
    return !d.failed;
}

bool ba_has_kernel(ggml_backend_t backend, const char *name)
{
    auto *b = instance(backend);
    if (!b || !name)
        return false;
    Device &d = *b->owner;
    std::lock_guard<std::mutex> lock(d.mutex);
    return d.shaders.find(name) != d.shaders.end();
}

bool ba_enqueue_many(ggml_backend_t backend, const char *const *names, const ba_args *args, size_t count,
                     uint64_t *packet)
{
    auto *b = instance(backend);
    if (!b || !names || !args || !count || count > max_steps)
        return false;
    Device &d = *b->owner;
    std::lock_guard<std::mutex> lock(d.mutex);
    if (!b->async || d.failed)
        return false;
    std::vector<Step> v;
    v.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        if (!names[i])
            return false;
        auto it = d.shaders.find(names[i]);
        if (it == d.shaders.end())
            return false;
        if (!strncmp(names[i], "comm_", 5))
            for (u64 address : args[i].buffers)
                if (address % 4)
                    return false;
        v.push_back({&it->second, args[i], 0});
    }
    const bool ok = d.queue(v.data(), count, true, b->defer);
    if (packet)
        *packet = d.last_packet;
    return ok;
}

bool ba_enqueue(ggml_backend_t backend, const char *name, const ba_args *args)
{
    return ba_enqueue_many(backend, &name, args, 1);
}

GGML_BACKEND_DL_IMPL(registry)
