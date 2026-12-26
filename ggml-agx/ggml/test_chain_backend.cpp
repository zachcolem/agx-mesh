// SPDX-License-Identifier: MIT
// How backend.cpp and runtime.c pack streams into GPU jobs, against the fake
// GPU of agx-runtime/tests/test-runtime.c. No GPU and no model:
// test_chain_backend.sh. With an argument it only prints every submission of
// a fixed pseudo-random run without chained packets, for comparing two trees.
#undef NDEBUG
#include "backend.cpp"
#include <cassert>
#include <thread>

extern "C" {
void ba_fail_submit(int);
void ba_fail_waits(int count);
int __real_agx_enqueue(struct agx *, unsigned, size_t, size_t);
int __real_agx_enqueue_many(struct agx *, unsigned, const size_t *, const size_t *, unsigned);
}
struct Job {
    unsigned commands;
    size_t offset, bytes;
};
static std::vector<Job> jobs;
static bool print_jobs = false;
static void log_job(unsigned slot, const size_t *offsets, const size_t *lengths, unsigned n)
{
    jobs.push_back({n, offsets[0], lengths[0]});
    if (!print_jobs)
        return;
    printf("slot %u:", slot);
    for (unsigned i = 0; i < n; ++i)
        printf(" %zu+%zu", offsets[i], lengths[i]);
    printf("\n");
}
extern "C" int __wrap_agx_enqueue(struct agx *ctx, unsigned slot, size_t offset, size_t length)
{
    log_job(slot, &offset, &length, 1);
    return __real_agx_enqueue(ctx, slot, offset, length);
}
extern "C" int __wrap_agx_enqueue_many(struct agx *ctx, unsigned slot, const size_t *offsets, const size_t *lengths,
                                       unsigned n)
{
    log_job(slot, offsets, lengths, n);
    return __real_agx_enqueue_many(ctx, slot, offsets, lengths, n);
}

// A graph slice of `n` launches that read `work` bytes in all. `tag` makes it distinct from others.
static std::vector<Step> slice(Device &d, size_t n, size_t work, u32 tag)
{
    std::vector<Step> v(n);
    for (size_t i = 0; i < n; ++i) {
        v[i].kernel = &d.shaders.at("layer");
        v[i].args.buffers[0] = BA_BUFFERS_VA + tag;
        v[i].args.push[0] = u32(i);
        v[i].args.groups[0] = v[i].args.groups[1] = v[i].args.groups[2] = 1;
        v[i].work = i ? 0 : work;
    }
    return v;
}

static void trace_run()
{
    print_jobs = true;
    ggml_backend_t b = ggml_backend_dev_init(ggml_backend_reg_dev_get(registry(), 0), nullptr);
    assert(b && ba_async_enable(b));
    Device &d = *instance(b)->owner;
    const ba_args op = {{4, 4, 4}, {}, {1, 1, 1}, 0};
    const char *names[] = {"comm_copy", "comm_mark"};
    u64 rng = 7;
    bool defer = false;
    for (int i = 0; i < 20000; ++i) {
        rng = rng * 6364136223846793005ull + 1442695040888963407ull;
        const u32 r = u32(rng >> 40);
        const ba_args two[] = {op, op};
        switch (r % 16) {
        case 0:
            assert(ba_synchronize(b));
            break;
        case 1:
            // Refused for good where the chip's policy has no deferred submission (G14X, G15S).
            if (ba_defer(b, !defer))
                defer = !defer;
            else
                assert(!defer && !d.permits(BA_DEFER));
            break;
        case 2:
        case 3:
        case 4:
            assert(ba_cut(b));
            break;
        case 5:
        case 6:
        case 7:
        case 8:
        case 9: {
            auto v = slice(d, 1 + (r >> 4) % 60, size_t(r % 5) << 31, (r >> 10) % 97);
            std::lock_guard<std::mutex> lock(d.mutex);
            assert(d.queue(v.data(), v.size(), false, defer));
            break;
        }
        default:
            assert(ba_enqueue_many(b, names, two, 2));
        }
    }
    assert(ba_synchronize(b));
    ggml_backend_free(b);
}

#ifndef TRACE_ONLY
static void chain_run()
{
    ggml_backend_t b = ggml_backend_dev_init(ggml_backend_reg_dev_get(registry(), 0), nullptr);
    assert(b);
    Device &d = *instance(b)->owner;
    assert(!ba_chain(b, true)); // needs asynchronous mode
    assert(ba_async_enable(b));
#ifndef BA_G13
    assert(!ba_chain(b, true) && !d.wide);
    ggml_backend_free(b);
    puts("PASS chained packets are refused on this target");
    return;
#endif
    const ba_args op = {{4, 4, 4}, {}, {1, 1, 1}, 0};
    const ba_args two[] = {op, op};
    const char *out[] = {"comm_copy", "comm_mark"}, *in[] = {"comm_wait", "comm_add"};
    auto graph = [&](size_t n, size_t work, u32 tag) {
        auto v = slice(d, n, work, tag);
        std::lock_guard<std::mutex> lock(d.mutex);
        assert(d.queue(v.data(), v.size(), false, true));
    };
    u64 packet = ~0ull;
    assert(ba_defer(b, true));
    // Deferred, as before: three streams close a packet.
    for (int i = 0; i < 3; ++i)
        assert(ba_enqueue_many(b, out, two, 2, &packet) && packet == 0);
    assert(jobs.size() == 1 && ba_submitted(b) == 1);

    assert(ba_chain(b, true) && d.wide == (256 << 10));
    jobs.clear();
    // One token of 32 reductions is one job until somebody cuts.
    const u64 base = ba_submitted(b);
    for (int i = 0; i < 32; ++i) {
        graph(20, 80 << 20, 1000 + i);
        assert(ba_enqueue_many(b, out, two, 2, &packet) && packet == base);
        assert(ba_enqueue_many(b, in, two, 2, &packet) && packet == base);
    }
    assert(jobs.empty() && ba_submitted(b) == base && ba_cut(b));
    assert(jobs.size() == 1 && jobs[0].commands == 1 && jobs[0].bytes == (32 * 24 * 9 + 2) * 4);
    assert(ba_submitted(b) == base + 1 && !d.open_bytes && !d.open_work);
    // An empty cut submits nothing and has no number.
    assert(ba_cut(b) && ba_try_cut(b) == 0 && ba_submitted(b) == base + 1 && ba_synchronize(b));

    // The work limit counts over the whole packet: 3 + 3 GiB fit into 8, the third slice opens a new job.
    jobs.clear();
    for (int i = 0; i < 5; ++i) {
        graph(4, size_t(3) << 30, 2000 + i);
        assert(ba_enqueue_many(b, out, two, 2, &packet) && packet == base + 1 + i / 2);
    }
    assert(jobs.size() == 2 && jobs[0].bytes == (2 * 6 * 9 + 2) * 4 && d.open_work == size_t(3) << 30);
    // A single slice above the limit still runs, alone.
    graph(4, size_t(20) << 30, 2100);
    graph(4, 1, 2101);
    assert(jobs.size() == 4 && jobs[3].bytes == (4 * 9 + 2) * 4 && ba_synchronize(b) && jobs.size() == 5);

    // The byte limit: 7281 launches and the termination fill 256 KiB.
    jobs.clear();
    for (int i = 0; i < 73; ++i)
        graph(100, 0, 3000 + i);
    assert(jobs.size() == 1 && jobs[0].bytes == (72 * 900 + 2) * 4 && ba_synchronize(b));
    // A graph longer than the region goes out as it is.
    jobs.clear();
    assert(ba_enqueue_many(b, in, two, 2));
    graph(8000, 0, 4000);
    assert(jobs.size() == 1);
    assert(ba_enqueue_many(b, out, two, 2) && jobs.size() == 2 && jobs[1].bytes == (8000 * 9 + 2) * 4);
    assert(ba_synchronize(b) && jobs.size() == 3);

    // The stream limit, and slot pressure: 5000 reductions in one go reuse the control slots several times.
    jobs.clear();
    for (int i = 0; i < 20000; ++i)
        assert(ba_enqueue_many(b, i & 1 ? in : out, two, 2));
    assert(ba_synchronize(b));
    size_t bytes = 0;
    for (const Job &j : jobs) {
        assert(j.commands == 1 && j.bytes <= (BA_SPANS_MAX * 18 + 2) * 4);
        bytes += j.bytes - 8;
    }
    assert(bytes == 20000u * 18 * 4 && jobs.size() <= 20000 / BA_SPANS_MAX + 8);

    // ba_try_cut: never behind the lock, never behind a job, otherwise a cut.
    assert(ba_enqueue_many(b, out, two, 2, &packet));
    {
        std::lock_guard<std::mutex> lock(d.mutex);
        int rc = 1;
        std::thread([&] { rc = ba_try_cut(b); }).join();
        assert(rc == 0 && ba_submitted(b) == packet);
    }
    assert(ba_try_cut(b) == 1 && ba_submitted(b) == packet + 1);
    for (unsigned i = 1; i < 32; ++i) // every fence slot in use
        assert(ba_enqueue_many(b, out, two, 2) && ba_cut(b));
    assert(ba_enqueue_many(b, out, two, 2, &packet));
    ba_fail_waits(-1); // and none of the jobs done
    assert(ba_try_cut(b) == 0 && ba_submitted(b) == packet && d.nopen == 1 && !d.failed);
    ba_fail_waits(0);
    assert(ba_try_cut(b) == 1 && ba_synchronize(b));

    // A token without comm_mark, as GGML_AGX_COMM_FAST_MARKLESS hands it over: one launch going out, the wait
    // with the short first lines and the sum coming in. It packs like the other, one launch shorter each.
    {
        const char *first[] = {"comm_copy"}, *fine[] = {"comm_wait_f", "comm_add"};
        const u64 at = ba_submitted(b);
        jobs.clear();
        for (int i = 0; i < 32; ++i) {
            graph(20, 80 << 20, 5000 + i);
            assert(ba_enqueue_many(b, first, two, 1, &packet) && packet == at);
            assert(ba_enqueue_many(b, fine, two, 2, &packet) && packet == at);
        }
        assert(jobs.empty() && ba_submitted(b) == at && ba_try_cut(b) == 1);
        assert(jobs.size() == 1 && jobs[0].commands == 1 && jobs[0].bytes == (32 * 23 * 9 + 2) * 4);
        assert(ba_submitted(b) == at + 1 && !d.open_bytes && !d.open_work && ba_synchronize(b));
    }

    // Back to deferred: three streams again. Then a refused submission.
    assert(ba_enqueue_many(b, out, two, 2) && ba_chain(b, false) && !d.wide);
    jobs.clear();
    for (int i = 0; i < 3; ++i)
        assert(ba_enqueue_many(b, out, two, 2));
    assert(jobs.size() == 1 && ba_chain(b, true) && ba_enqueue_many(b, out, two, 2));
    ba_fail_submit(1);
    assert(ba_try_cut(b) == -1 && ba_try_cut(b) == -1 && !ba_enqueue_many(b, out, two, 2) && !ba_chain(b, true));
    ba_fail_submit(0);
    assert(!ba_synchronize(b));
    ggml_backend_free(b);
    puts("PASS chained packets: work, byte and stream limits, slot reuse, packet numbers, try-cut, a token without "
         "marks and failure");
}
#endif

int main(int argc, char **)
{
#ifndef TRACE_ONLY
    if (argc < 2) {
        chain_run();
        return 0;
    }
#endif
    (void)argc;
    trace_run();
    return 0;
}
