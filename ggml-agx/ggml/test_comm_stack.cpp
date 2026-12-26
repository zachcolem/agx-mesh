// SPDX-License-Identifier: MIT
// Two ranks with everything of theirs but the GPU and the cable: the graphs go
// through backend.cpp (planner, plan cache, stream cache, packets), the sums
// through comm_direct.cpp, both through the real runtime and agx.c into a fake
// render node whose GPU runs the launches (test_comm_stack_node.c). Each rank
// is a process, a socket is the cable. The other suites replace either the
// backend (test_comm_direct_mock.cpp) or the transport (test_backend.cpp,
// test_chain_backend.cpp); here the plan cache, the queue, chained submission
// and its fast mode (GGML_AGX_COMM_FAST_CHAIN) meet. Every sum must equal the
// CPU's bit for bit.
//
// Built and run by test_comm_stack.sh. The settings are read once per process,
// so every case runs in two processes of its own: test_comm_stack [filter].
#undef NDEBUG
#include "backend.cpp"
#include "comm_direct.h"
#include "ggml-alloc.h"
#include "test_comm_stack_node.h"
#include <atomic>
#include <cassert>
#include <fcntl.h>
#include <poll.h>
#include <set>
#include <sys/socket.h>
#include <sys/wait.h>
#include <tb_xdma_uapi.h>
#include <thread>

// ------------------------------------------------------------------- the GPU

static uint32_t load(const uint32_t *p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
static void store(uint32_t *p, uint32_t v) { __atomic_store_n(p, v, __ATOMIC_RELEASE); }
template <class T> static T *mem(u64 va, size_t count) { return (T *)stack_node_memory(va, count * sizeof(T)); }

static u64 gpu_rng = 1;
static std::set<u64> job_lines; // slots and doorbell sets this command has used
static std::atomic<long> gpu_marks{0}, gpu_job_marks{0}, gpu_most_marks{0}, gpu_failures{0}, gpu_launches{0};
static std::atomic<long> gpu_waits{0}, gpu_fine_waits{0}, gpu_split_copies{0}, gpu_wait_limit{0};
static double gpu_wait_iter_ns = 0.0;
static int cable_delay_ms = 0;

static float element(u32 op, float a, float b, float p0, float p1)
{
    assert(op == 0 || op == 3);
    return op == 0 ? a + b : a * p0 + p1;
}
static void once(u64 va)
{
    // The GPU may hold a line it has used until its job ends.
    if (!job_lines.insert(va).second) {
        fprintf(stderr, "one GPU job uses a slot or a doorbell set twice\n");
        abort();
    }
}
static void gpu_launch(unsigned id, const ba_args *args)
{
    assert(id >= 1 && id <= stack_kernel_count);
    const std::string name = stack_kernels[id - 1];
    const u32 *p = args->push;
    ++gpu_launches;
    gpu_rng = gpu_rng * 6364136223846793005ull + 1442695040888963407ull;
    if (gpu_rng >> 60 == 0)
        usleep(useconds_t(gpu_rng >> 32) % 400);
    if (name == "linear_element") {
        const u32 count = p[24], other = p[8];
        const float *a = mem<float>(args->buffers[0], count), *b = mem<float>(args->buffers[1], other);
        float *d = mem<float>(args->buffers[2], count), p0, p1;
        memcpy(&p0, p + 26, 4);
        memcpy(&p1, p + 27, 4);
        for (u32 i = 0; i < count; ++i)
            d[i] = element(p[25], a[i], b[i % other], p0, p1);
        return;
    }
    const u32 count = p[BD_P_COUNT], seq = p[BD_P_SEQ];
    const u32 keep = p[BD_P_FLAGS] & BD_FLAG_ZERO ? 0u : ~0u;
    if (name.compare(0, 9, "comm_copy") == 0) {
        const bool fused = name.compare(0, 14, "comm_copy_mark") == 0;
        const u32 *src = mem<u32>(args->buffers[0], count);
        u32 *dst = mem<u32>(args->buffers[1], count), *w = mem<u32>(args->buffers[2], BD_PAGE / 4);
        once(args->buffers[1]);
        // The threads of a copy write where they like: the words land from some word on, around the end, and
        // now and then the GPU is busy elsewhere half way. Neither the first word of the slot nor the fused
        // mark has a place of its own in that order, which is what a host without comm_mark, and one with the
        // mark in the copy, has to cope with.
        assert(count);
        const u32 from = u32(gpu_rng >> 40) % count, stop = (gpu_rng >> 56) % 8 == 0 ? u32(gpu_rng >> 20) % count : count;
        const u32 at = fused ? u32(gpu_rng >> 12) % (count + 1) : count + 1;
        const bool dead = load(w + BD_C_FAIL);
        for (u32 n = 0; n <= count; ++n) {
            if (n == at)
                store(w + BD_C_OUT_SEQ, seq);
            if (n == count || dead)
                continue;
            if (n == stop) {
                ++gpu_split_copies;
                usleep(useconds_t(gpu_rng >> 44) % 300);
            }
            const u32 i = (from + n) % count, v = src[i] & keep;
            store(dst + i, v == BD_EMPTY ? 0x7fc00000u : v);
        }
        if (fused)
            ++gpu_marks, ++gpu_job_marks;
    } else if (name == "comm_mark") {
        store(mem<u32>(args->buffers[0], BD_PAGE / 4) + BD_C_OUT_SEQ, seq);
        ++gpu_marks, ++gpu_job_marks;
    } else if (name == "comm_wait" || name == "comm_wait_hb" || name == "comm_wait_f") {
        u32 *w = mem<u32>(args->buffers[0], BD_PAGE / 4);
        const u32 lines = p[BD_P_LINES];
        // The lines of comm_wait_f that do not grow. No other wait has them.
        const u32 fine = name == "comm_wait_f" ? p[BD_P_FINE] : 0;
        if (name == "comm_wait_f" ? !fine || fine > lines || !p[BD_P_FINE + 1] : p[BD_P_FINE] || p[BD_P_FINE + 1]) {
            fprintf(stderr, "%s with fine lines %u, %u idle iterations, of %u lines\n", name.c_str(), p[BD_P_FINE],
                    p[BD_P_FINE + 1], lines);
            abort();
        }
        ++gpu_waits;
        gpu_fine_waits += fine != 0;
        const u32 *bell = mem<u32>(args->buffers[1], size_t(lines) * (BD_BELL_STRIDE / 4));
        once(args->buffers[1]);
        if (load(w + BD_C_FAIL))
            return;
        u32 k = 0, v = 0;
        bool dead = false;
        if (gpu_wait_iter_ns > 0.0) {
            // Pace idle iterations from the real push constants (matching comm.comp).
            u32 n = fine ? p[BD_P_FINE + 1] : p[BD_P_PAUSE];
            const u32 dead_after = name == "comm_wait" ? 0 : p[BD_P_PAUSE + 3];
            u32 beat = 0;
            u64 iters = 0, still = 0;
            const auto start = std::chrono::steady_clock::now();
            for (; k < lines; ++k) {
                const u32 *line = bell + size_t(k) * (BD_BELL_STRIDE / 4);
                v = load(line);
                if (v - seq < 0x40000000u)
                    break;
                const u32 h = load(line + BD_BELL_BEAT);
                if (k == 0 || h != beat) {
                    beat = h;
                    still = 0;
                } else if (dead_after && still >= dead_after) {
                    dead = true;
                    break;
                }
                iters += n;
                still += n;
                const auto target = start + std::chrono::nanoseconds(int64_t(double(iters) * gpu_wait_iter_ns));
                if (target > std::chrono::steady_clock::now())
                    std::this_thread::sleep_until(target);
                if (k + 1 >= fine)
                    n = k + 1 == fine ? p[BD_P_PAUSE]
                                      : std::min(n + (n >> (p[BD_P_PAUSE + 1] & 31)), p[BD_P_PAUSE + 2]);
            }
        } else {
            // One new line per look, as the GPU needs it, for about four seconds in all, however few lines there are.
            double pause_us = 4;
            const u32 growing = lines - std::min(fine, lines - 1);
            const double growth = std::pow(1.13, 128.0 / growing), longest = 8e6 / growing;
            for (; k < lines; ++k) {
                v = load(bell + size_t(k) * (BD_BELL_STRIDE / 4));
                if (v - seq < 0x40000000u)
                    break;
                usleep(useconds_t(pause_us));
                if (k + 1 >= fine)
                    pause_us = std::min(pause_us * growth, longest);
            }
        }
        store(w + BD_C_SPINS, k);
        if (dead) {
            ++gpu_failures;
            store(w + BD_C_FAIL_SEQ, seq);
            store(w + BD_C_FAIL, BD_FAIL_DEAD);
        } else if (k == lines || v != seq) {
            ++gpu_failures;
            if (k == lines)
                ++gpu_wait_limit;
            store(w + BD_C_FAIL_SEQ, seq);
            store(w + BD_C_FAIL, k == lines ? BD_FAIL_WAIT : BD_FAIL_ABORT);
        }
    } else {
        assert(name == "comm_add" || name == "comm_add_c");
        const float *rx = mem<float>(args->buffers[0], count);
        float *dst = mem<float>(args->buffers[1], count);
        once(args->buffers[0]);
        if (load(mem<u32>(args->buffers[2], BD_PAGE / 4) + BD_C_FAIL))
            return;
        assert(!(p[BD_P_FLAGS] & BD_FLAG_CHECK));
        for (u32 i = 0; i < count; ++i)
            dst[i] = (keep ? dst[i] : 0.0f) + rx[i];
    }
}
static void gpu_command_end()
{
    gpu_most_marks = std::max(gpu_most_marks.load(), gpu_job_marks.exchange(0));
    job_lines.clear();
}

// ----------------------------------------------------------------- the cable

static int cable = -1;
static uint8_t *rings = nullptr;

static bool move_all(int fd, void *data, size_t n, bool out, int timeout_ms)
{
    uint8_t *p = (uint8_t *)data;
    while (n) {
        pollfd f = {fd, short(out ? POLLOUT : POLLIN), 0};
        if (poll(&f, 1, timeout_ms) <= 0)
            return false;
        const ssize_t k = out ? send(fd, p, n, MSG_NOSIGNAL) : recv(fd, p, n, 0);
        if (k <= 0)
            return false;
        p += k;
        n -= size_t(k);
    }
    return true;
}
static int cable_ioctl(int, unsigned long req, void *arg)
{
    if (req == TB_XDMA_IOCTL_REG) {
        ((tb_xdma_reg *)arg)->id = 1;
        return 0;
    }
    if (req == TB_XDMA_IOCTL_UNREG)
        return 0;
    if (req == TB_XDMA_IOCTL_EXCHANGE_REG) {
        auto *x = (tb_xdma_xreg *)arg;
        if (x->len > 64 && cable_delay_ms > 0)
            usleep(useconds_t(cable_delay_ms) * 1000u);
        u32 theirs = 0;
        // A slot fits the socket's buffer, so sending first cannot block both.
        const bool ok = move_all(cable, &x->len, 4, true, int(x->timeout_ms)) &&
                        move_all(cable, rings + x->tx_off, x->len, true, int(x->timeout_ms)) &&
                        move_all(cable, &theirs, 4, false, int(x->timeout_ms)) && theirs == x->len &&
                        move_all(cable, rings + x->rx_off, x->len, false, int(x->timeout_ms));
        x->rx_direct = (x->len + 4095) / 4096;
        x->rx_copied = 0;
        return ok ? 0 : -ETIMEDOUT;
    }
    // What is left is PRIME_HANDLE_TO_FD; the "dma-buf" is never looked at.
    ((int32_t *)arg)[2] = open("/dev/null", O_RDWR | O_CLOEXEC);
    return 0;
}

// ------------------------------------------------------------------ one rank

static const int layers = 26, reductions = 2 * layers, width = 1331, prompt = 40; // prompt tokens of a batch
static const int filler = 5; // launches of a slice that lead to no reduction of their own

static float weight(int rank, int slice, int i)
{
    return float((i * 37 + slice * 101 + rank * 7919) % 2003 - 1001) / 256.0f;
}
static float token_input(int token, int i) { return float((i * 13 + token * 211) % 997 - 498) / 64.0f; }

// One graph slice of a rank's layer, applied to what both ranks agreed on before it.
struct Slice {
    ggml_tensor *bias = nullptr, *out = nullptr, *scale = nullptr;
    ggml_cgraph *graph = nullptr;
};
static const int odd_slice = 17;
static float slice_scale(int slice, int token)
{
    // Every fourth token one slice has another parameter: its graph is planned again.
    return slice == odd_slice && token % 4 == 3 ? 0.4375f : 0.5f + 0.03125f * float(slice % 5);
}
static float expected(int rank, int slice, int token, float x, int i)
{
    float v = element(0, x, weight(rank, slice, i), 0, 0);
    for (int f = 0; f < filler; ++f)
        v = element(3, v, 0, f & 1 ? 1.25f : 0.8125f, 0);
    return element(3, v, 0, slice_scale(slice, token), 0);
}

struct Chain { // a token's slices, each on the sum of the one before
    ggml_tensor *input = nullptr;
    std::vector<Slice> slices;
    int rows = 1;
};
static Chain make_chain(ggml_context *ctx, int slices, int rows)
{
    Chain c;
    c.rows = rows;
    c.input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, rows);
    ggml_tensor *x = c.input;
    for (int s = 0; s < slices; ++s) {
        Slice sl;
        sl.bias = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, width);
        ggml_tensor *v = ggml_add(ctx, x, sl.bias);
        for (int f = 0; f < filler; ++f)
            v = ggml_scale(ctx, v, f & 1 ? 1.25f : 0.8125f);
        sl.scale = sl.out = ggml_scale(ctx, v, 1.0f);
        // What the reduction adds up lives in a tensor of its own, as a leaf of the next graph.
        sl.graph = ggml_new_graph_custom(ctx, 16, false);
        ggml_build_forward_expand(sl.graph, sl.out);
        ggml_tensor *next = ggml_view_2d(ctx, sl.out, width, rows, size_t(width) * 4, 0);
        next->op = GGML_OP_NONE;
        next->src[0] = nullptr;
        x = next;
        c.slices.push_back(sl);
    }
    return c;
}

static const float *data_of(const ggml_tensor *t) { return (const float *)t->data; }

static int run_rank(int rank, int tokens, int control)
{
    auto on = [](const char *name) { return getenv(name) && atoi(getenv(name)); };
    const bool chained = on("GGML_AGX_COMM_ONE_SUBMIT") || on("GGML_AGX_COMM_FAST_CHAIN");
    // What of the fast chained mode has to be in effect on this rank (BD_FAST_* without the pin, which
    // depends on the machine), and nothing else of it.
    const u32 want_fast = getenv("TEST_FAST") ? u32(atoi(getenv("TEST_FAST"))) : 0;
    const bool other_syncs = getenv("TEST_BOTH_READ") != nullptr;
    const int drop_every = getenv("TEST_DROP") ? atoi(getenv("TEST_DROP")) : 0;
    const int stall_after = getenv("TEST_STALL_AFTER") ? atoi(getenv("TEST_STALL_AFTER")) : 0;
    const std::string expect_mode = getenv("TEST_EXPECT") ? getenv("TEST_EXPECT") : "";
    if (const char *v = getenv("TEST_CASE_TOKENS"); v && atoi(v) > 0)
        tokens = atoi(v);
    if (const char *v = getenv("TEST_WAIT_ITER_NS"))
        gpu_wait_iter_ns = atof(v);
    if (const char *v = getenv("TEST_DELAY_MS"))
        cable_delay_ms = atoi(v);
    gpu_rng = u64(rank) * 977 + 5;
    const stack_gpu gpu = {gpu_launch, gpu_command_end};
    stack_node_start(&gpu);
    ba_comm_direct_ioctl = cable_ioctl;
    ggml_backend_t backend = ggml_backend_dev_init(ggml_backend_reg_dev_get(registry(), 0), nullptr);
    assert(backend);
    Device &d = *instance(backend)->owner;

    const size_t objects = size_t(reductions) * (filler + 8) + 64;
    ggml_context *ctx = ggml_init({objects * ggml_tensor_overhead() + size_t(reductions + 4) * ggml_graph_overhead_custom(16, false),
                                   nullptr, true});
    Chain decode = make_chain(ctx, reductions, 1), batch = make_chain(ctx, 3, prompt);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    assert(buffer);
    for (const Chain *c : {&decode, &batch})
        for (size_t s = 0; s < c->slices.size(); ++s) {
            std::vector<float> v(width);
            for (int i = 0; i < width; ++i)
                v[size_t(i)] = weight(rank, int(s), i);
            ggml_backend_tensor_set(c->slices[s].bias, v.data(), 0, v.size() * 4);
        }

    void *comm = ba_comm_direct_prepare_params(backend, rank, 1000, nullptr);
    assert(comm);
    rings = (uint8_t *)d.staging.cpu_base;
    uint8_t hello[24] = {}, peer[24];
    hello[0] = uint8_t(rank);
    assert(!ba_comm_direct_exchange24(comm, hello, peer, 10000) && peer[0] == 1 - rank);
    assert(ba_comm_direct_start(comm, true));
    ba_direct_counters n{};
    assert(ba_comm_direct_counters(comm, &n) && n.chained == chained);
    if ((n.fast & ~BD_FAST_PIN) != want_fast || ba_comm_direct_mode(comm) != (1u | (chained ? 2u : 0u) | n.fast << 8)) {
        fprintf(stderr, "rank %d: fast mechanisms %u in effect, %u expected\n", rank, n.fast, want_fast);
        abort();
    }
    const long marks_at_start = gpu_marks, waits_at_start = gpu_waits, fine_at_start = gpu_fine_waits;

    long verified = 0, graphs = 0, gpu_path = 0;
    std::set<std::pair<const ggml_cgraph *, bool>> distinct;
    auto verify = [&](const Chain &c, int token) {
        for (int i = 0; i < width * c.rows; i += 1) {
            float x = token_input(token, i);
            for (size_t s = 0; s < c.slices.size(); ++s)
                x = expected(0, int(s), token, x, i % width) + expected(1, int(s), token, x, i % width);
            const float got = data_of(c.slices.back().out)[i];
            if (memcmp(&got, &x, 4)) {
                fprintf(stderr, "rank %d token %d element %d: %a, expected %a\n", rank, token, i, double(got), double(x));
                abort();
            }
        }
        verified += long(c.slices.size());
    };
    const Chain *last = nullptr;
    if (!expect_mode.empty()) {
        // Negative/fault proof cases using the real production runtime + mock DRM:
        //   "wait_limit":    deferred mode with repeated slow exchanges + late stall hits BD_FAIL_WAIT
        //                    at error_seq == stall_after with ZERO DRM fence timeouts.
        //   "fence_timeout": chained mode with repeated slow exchanges exceeds the 2 s submission
        //                    fence deadline (DRM_SYNCOBJ_WAIT: Timer expired / ETIME).
        bool ok = true;
        for (int token = 0; token < tokens && ok; ++token) {
            const Chain &c = decode;
            std::vector<float> in(size_t(width) * size_t(c.rows));
            for (size_t i = 0; i < in.size(); ++i)
                in[i] = token_input(token, int(i));
            ggml_backend_tensor_set(c.input, in.data(), 0, in.size() * 4);
            for (size_t s = 0; s < c.slices.size() && ok; ++s) {
                if (rank == 1 && stall_after > 0 && graphs >= stall_after)
                    break;
                const Slice &sl = c.slices[s];
                const float scale = slice_scale(int(s), token);
                memcpy(sl.scale->op_params, &scale, sizeof(scale));
                if (ggml_backend_graph_compute_async(backend, sl.graph) != GGML_STATUS_SUCCESS) {
                    ok = false;
                    break;
                }
                ggml_tensor *sum[] = {sl.out, nullptr};
                if (!ba_comm_direct_allreduce(comm, sum)) {
                    ok = false;
                    break;
                }
                ++graphs;
            }
            if (rank == 1 && stall_after > 0) {
                assert(ba_synchronize(backend));
                // Alive stalled peer: keep cable open until rank 0 finishes observing the outcome.
                char done = 0;
                if (read(control, &done, 1) < 0)
                    done = 0;
                break;
            }
            if (ok && !ba_synchronize(backend))
                ok = false;
        }
        const stack_stats st = stack_node_stats();
        assert(ba_comm_direct_counters(comm, &n));
        if (rank == 1 && stall_after > 0) {
            printf("rank 1: stalled cleanly after %ld exchanges (fence_timeouts=%u, jobs=%lu)\n", graphs,
                   st.fence_timeouts, (unsigned long)n.jobs);
        } else if (expect_mode == "wait_limit") {
            assert(!ok);
            assert(n.error == ETIMEDOUT && n.error_seq == u64(stall_after));
            assert(gpu_wait_limit == 1 && gpu_failures == 1);
            assert(st.fence_timeouts == 0);
            printf("rank %d: deferred late stall at seq %lu tripped BD_FAIL_WAIT cleanly (error=%d, wait_limit=%ld, "
                   "fence_timeouts=%u, waits=%ld, jobs=%lu)\n",
                   rank, (unsigned long)n.error_seq, n.error, gpu_wait_limit.load(), st.fence_timeouts,
                   gpu_waits.load() - waits_at_start, (unsigned long)n.jobs);
            char done = 'd';
            if (write(control, &done, 1) < 0)
                done = 0;
        } else {
            assert(expect_mode == "fence_timeout");
            assert(!ok && st.fence_timeouts > 0);
            printf("rank %d: chained mode hit DRM fence timeout ETIME as expected (fence_timeouts=%u, wait_limit=%ld, "
                   "waits=%ld, jobs=%lu)\n",
                   rank, st.fence_timeouts, gpu_wait_limit.load(), gpu_waits.load() - waits_at_start,
                   (unsigned long)n.jobs);
            if (rank == 0 && stall_after > 0) {
                char done = 'd';
                if (write(control, &done, 1) < 0)
                    done = 0;
            }
        }
        fflush(stdout);
        if (rank == 1 && stall_after > 0) {
            ba_comm_direct_quiesce(comm);
            ba_comm_direct_free(comm);
            close(cable);
            cable = -1;
        } else {
            ba_comm_direct_quiesce(comm);
            ba_comm_direct_free(comm);
        }
        stack_node_wait_idle();
        ggml_backend_buffer_free(buffer);
        ggml_backend_free(backend);
        ggml_free(ctx);
        return 0;
    }
    for (int token = 0; token < tokens; ++token) {
        if (rank == 1 && token) {
            // As an rpc-server whose tensors nobody reads: until the client has read the other rank's result
            // and sends the next token, this rank does nothing, and nothing makes it wait for its GPU.
            char go;
            assert(read(control, &go, 1) == 1);
            assert(ba_synchronize(backend));
            verify(*last, token - 1);
        }
        const Chain &c = token % 6 == 2 ? batch : decode;
        last = &c;
        std::vector<float> in(size_t(width) * size_t(c.rows));
        for (size_t i = 0; i < in.size(); ++i)
            in[i] = token_input(token, int(i));
        ggml_backend_tensor_set(c.input, in.data(), 0, in.size() * 4);
        for (size_t s = 0; s < c.slices.size(); ++s) {
            const Slice &sl = c.slices[s];
            const float scale = slice_scale(int(s), token);
            memcpy(sl.scale->op_params, &scale, sizeof(scale));
            // A plan depends on every tensor its graph leads to, here all the slices before it.
            distinct.insert({sl.graph, int(s) >= odd_slice && slice_scale(odd_slice, token) != slice_scale(odd_slice, 0)});
            assert(ggml_backend_graph_compute_async(backend, sl.graph) == GGML_STATUS_SUCCESS);
            ggml_tensor *sum[] = {sl.out, nullptr};
            assert(ba_comm_direct_allreduce(comm, sum));
            ++graphs;
            gpu_path += c.rows == 1;
            if (drop_every && (graphs + rank * 3) % drop_every == 0) {
                // A buffer goes away in the middle of a token: every plan and stream is dropped, after a wait
                // for the GPU under the device lock while the comm thread has marks to submit and bells to ring.
                ggml_backend_buffer_t b = ggml_backend_alloc_buffer(backend, 4096);
                assert(b);
                ggml_backend_buffer_free(b);
            }
        }
        if (rank == 0 || other_syncs)
            assert(ba_synchronize(backend));
        if (rank == 0) {
            verify(c, token);
            assert(write(control, "g", 1) == 1);
        }
    }
    assert(ba_synchronize(backend));
    if (rank == 1)
        verify(*last, tokens - 1);
    assert(ba_comm_direct_counters(comm, &n) && !n.error && !gpu_failures);
    assert(n.gpu == u64(gpu_path) && verified == graphs);
    // With the plan cache every graph is planned once for each parameter it has had, and then reused.
    if (plan_cache && !drop_every)
        assert(d.plans.size() == distinct.size() && long(distinct.size()) < graphs);
    assert(plan_cache || d.plans.empty());
    assert(gpu_most_marks <= long(std::max<u64>(4, chained ? u64(ba_direct_default_params().ring_slots) : 1)));
    // One wait for every sum on the GPU. Without a mark none was stored for them, with it one each, by comm_mark
    // or in the copy; and the wait is comm_wait_f for all of them or for none.
    const long marks = gpu_marks - marks_at_start, waits = gpu_waits - waits_at_start, fine = gpu_fine_waits - fine_at_start;
    assert(waits == gpu_path && marks == (want_fast & BD_FAST_MARKLESS ? 0 : gpu_path));
    assert(fine == (want_fast & BD_FAST_WAIT ? gpu_path : 0));
    assert((n.fast & ~BD_FAST_PIN) == want_fast);
    if (chained)
        assert(n.jobs < n.gpu);
    const stack_stats st = stack_node_stats();
    printf("rank %d: %ld graphs, %lu plans, %lu sums on the GPU, %lu host chunks, %.2f jobs per sum, %lu by the comm "
           "thread, %ld marks (up to %ld in a job), %ld waits (%ld comm_wait_f), %ld launches, %lu late slots, %ld "
           "copies split, fast %u, %u deep\n",
           rank, graphs, (unsigned long)d.plans.size(), (unsigned long)n.gpu, (unsigned long)n.host_chunks,
           double(n.jobs) / double(n.gpu), (unsigned long)n.flushes, marks, gpu_most_marks.load(), waits, fine,
           gpu_launches.load(), (unsigned long)n.late, gpu_split_copies.load(), n.fast, st.depth_max);
    ba_comm_direct_quiesce(comm);
    ba_comm_direct_free(comm);
    ggml_backend_buffer_free(buffer);
    ggml_backend_free(backend);
    ggml_free(ctx);
    fflush(stdout);
    return 0;
}

// ------------------------------------------------------------------ the cases

struct Case {
    std::string name;
    std::vector<std::pair<std::string, std::string>> env, env1; // both ranks; rank 1 only
};

static bool run_case(const char *self, const Case &c, int tokens)
{
    const auto t0 = std::chrono::steady_clock::now();
    int link[2], control[2];
    assert(!socketpair(AF_UNIX, SOCK_STREAM, 0, link) && !socketpair(AF_UNIX, SOCK_STREAM, 0, control));
    FILE *out[2] = {tmpfile(), tmpfile()};
    pid_t pid[2];
    fflush(stdout);
    for (int r = 0; r < 2; ++r) {
        pid[r] = fork();
        assert(pid[r] >= 0);
        if (!pid[r]) {
            for (const auto &[k, v] : c.env)
                setenv(k.c_str(), v.c_str(), 1);
            if (r)
                for (const auto &[k, v] : c.env1)
                    setenv(k.c_str(), v.c_str(), 1);
            dup2(fileno(out[r]), 1);
            dup2(fileno(out[r]), 2);
            close(link[1 - r]);
            close(control[1 - r]);
            execl(self, self, "rank", std::to_string(r).c_str(), std::to_string(tokens).c_str(),
                  std::to_string(link[r]).c_str(), std::to_string(control[r]).c_str(), nullptr);
            _exit(127);
        }
    }
    for (int fd : {link[0], link[1], control[0], control[1]})
        close(fd);
    bool ok = true;
    for (int r = 0; r < 2; ++r) {
        int status;
        assert(waitpid(pid[r], &status, 0) == pid[r]);
        ok = ok && WIFEXITED(status) && !WEXITSTATUS(status);
    }
    printf("%s %-42s %.1f s\n", ok ? "ok  " : "FAIL", c.name.c_str(),
           std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    for (FILE *f : out) {
        char line[1024];
        rewind(f);
        while (fgets(line, sizeof(line), f))
            if (!strncmp(line, "rank ", 5) || !strncmp(line, "DRM_SYNCOBJ_WAIT:", 17) ||
                (!ok && !strstr(line, "] trace ")))
                printf("    %s", line);
        fclose(f);
    }
    fflush(stdout);
    return ok;
}

int main(int argc, char **argv)
{
    if (argc == 6 && !strcmp(argv[1], "rank")) {
        // A hang ends here, not with the test machine's patience.
        alarm(getenv("TEST_ALARM") ? unsigned(atoi(getenv("TEST_ALARM"))) : 300);
        cable = atoi(argv[4]);
        return run_rank(atoi(argv[2]), atoi(argv[3]), atoi(argv[5]));
    }
    const int tokens = getenv("TEST_TOKENS") ? atoi(getenv("TEST_TOKENS")) : 24;
    const std::vector<std::pair<std::string, std::string>> base = {
        {"GGML_AGX_CACHE", "1"},          {"GGML_AGX_FENCE_WAIT_MS", "20000"}, {"GGML_AGX_COMM_SLOT_BYTES", "32768"},
        {"GGML_AGX_COMM_RING", "32"},     {"GGML_AGX_COMM_STATS", "2"},        {"GGML_AGX_COMM_XCHG_MS", "20000"},
        {"GGML_AGX_COMM_LAND_MS", "20000"}, {"GGML_AGX_COMM_MARK_MS", "20000"}};
    std::vector<Case> cases;
    auto add = [&](const std::string &name, std::vector<std::pair<std::string, std::string>> env,
                   std::vector<std::pair<std::string, std::string>> env1 = {}) {
        env.insert(env.begin(), base.begin(), base.end());
        cases.push_back({name, env, env1});
    };
    const std::pair<const char *, const char *> submits[] = {
        {"two", "GGML_AGX_COMM_TWO"}, {"deferred", "GGML_AGX_COMM_DEFER"}, {"chained", "GGML_AGX_COMM_ONE_SUBMIT"}};
    for (const auto &[mode, variable] : submits)
        for (const char *plan : {"0", "1", "verify"})
            for (const char *fuse : {"0", "1"})
                add(std::string(mode) + ", plan cache " + plan + (*fuse == '1' ? ", fused mark" : ""),
                    {{variable, "1"}, {"GGML_AGX_PLAN_CACHE", plan}, {"GGML_AGX_COMM_FUSE_MARK", fuse}});
    const std::pair<std::string, std::string> one = {"GGML_AGX_COMM_ONE_SUBMIT", "1"}, plan = {"GGML_AGX_PLAN_CACHE", "1"},
                                              fuse = {"GGML_AGX_COMM_FUSE_MARK", "1"};
    for (const char *ring : {"2", "5", "64"})
        add(std::string("chained, plan cache 1, ring ") + ring, {one, plan, fuse, {"GGML_AGX_COMM_RING", ring}});
    add("chained, plan cache 1, 1 MiB jobs", {one, plan, {"GGML_AGX_COMMAND_BUDGET_MB", "1"}});
    add("chained, plan cache 1, no streams kept", {one, plan, {"GGML_AGX_CACHE", "0"}});
    add("chained, plan cache 1, barriers elided", {one, plan, {"GGML_AGX_ELIDE_BARRIERS", "1"}});
    add("chained, plan cache 1, both read", {one, plan, {"TEST_BOTH_READ", "1"}});
    add("chained, rank 1 deferred", {one, plan}, {{"GGML_AGX_COMM_ONE_SUBMIT", "0"}, {"GGML_AGX_COMM_DEFER", "1"}});
    add("chained, rank 1 without plans", {one, plan, fuse}, {{"GGML_AGX_PLAN_CACHE", "0"}, {"GGML_AGX_COMM_FUSE_MARK", "0"}});
    for (const char *p : {"1", "verify"})
        add(std::string("chained, plan cache ") + p + ", buffers dropped", {one, {"GGML_AGX_PLAN_CACHE", p}, {"TEST_DROP", "11"}});
    add("deferred, plan cache 1, buffers dropped", {{"GGML_AGX_COMM_DEFER", "1"}, plan, {"TEST_DROP", "11"}});
    // The fast chained mode beside the plan cache and the fused mark. TEST_FAST: the mechanisms a rank must
    // report (scan 1, markless 2, fine wait 4), and with them which launches its GPU must have seen.
    const std::pair<std::string, std::string> fast = {"GGML_AGX_COMM_FAST_CHAIN", "1"}, all = {"TEST_FAST", "7"},
                                              defer = {"GGML_AGX_COMM_DEFER", "1"},
                                              slow = {"GGML_AGX_COMM_FAST_CHAIN", "0"}, none = {"TEST_FAST", "0"};
    // Without a mark there is none to fuse: GGML_AGX_COMM_FUSE_MARK changes nothing then.
    for (const char *p : {"0", "1", "verify"})
        for (const char *f : {"0", "1"})
            add(std::string("fast chain, plan cache ") + p + (*f == '1' ? ", fused mark asked" : ""),
                {one, fast, all, {"GGML_AGX_PLAN_CACHE", p}, {"GGML_AGX_COMM_FUSE_MARK", f}});
    add("fast chain alone, plan cache 1", {fast, all, plan});
    add("chained, plan cache 1, fast scan only", {one, plan, {"GGML_AGX_COMM_FAST_SCAN", "1"}, {"TEST_FAST", "1"}});
    add("chained, plan cache 1, markless only", {one, plan, {"GGML_AGX_COMM_FAST_MARKLESS", "1"}, {"TEST_FAST", "2"}});
    add("chained, plan cache 1, fine wait only", {one, plan, {"GGML_AGX_COMM_FAST_WAIT", "1"}, {"TEST_FAST", "4"}});
    add("chained, fused mark, scan + fine wait",
        {one, plan, fuse, {"GGML_AGX_COMM_FAST_SCAN", "1"}, {"GGML_AGX_COMM_FAST_WAIT", "1"}, {"TEST_FAST", "5"}});
    add("fast chain, mark kept", {one, fast, plan, {"GGML_AGX_COMM_FAST_MARKLESS", "0"}, {"TEST_FAST", "5"}});
    add("fast chain, mark kept in the copy", {one, fast, plan, fuse, {"GGML_AGX_COMM_FAST_MARKLESS", "0"}, {"TEST_FAST", "5"}});
    add("fast chain, 8 fine lines of 16", {one, fast, all, plan, {"GGML_AGX_COMM_FAST_WAIT", "8,16"}});
    add("fast chain, no host heartbeat", {one, fast, all, plan, {"GGML_AGX_COMM_DEAD_ITERS", "0"}});
    for (const char *ring : {"2", "5", "64"})
        add(std::string("fast chain, plan cache 1, ring ") + ring, {one, fast, all, plan, fuse, {"GGML_AGX_COMM_RING", ring}});
    add("fast chain, plan cache 1, 1 MiB jobs", {one, fast, all, plan, {"GGML_AGX_COMMAND_BUDGET_MB", "1"}});
    add("fast chain, plan cache 1, no streams kept", {one, fast, all, plan, {"GGML_AGX_CACHE", "0"}});
    add("fast chain, plan cache 1, barriers elided", {one, fast, all, plan, {"GGML_AGX_ELIDE_BARRIERS", "1"}});
    add("fast chain, plan cache 1, both read", {one, fast, all, plan, {"TEST_BOTH_READ", "1"}});
    add("fast chain, rank 1 chained", {one, fast, all, plan}, {slow, none});
    add("fast chain, rank 1 chained, fused mark", {one, fast, all, plan}, {slow, none, fuse});
    add("chained, rank 1 fast chain", {one, plan}, {fast, all});
    add("fast chain, rank 1 deferred", {one, fast, all, plan}, {slow, none, {"GGML_AGX_COMM_ONE_SUBMIT", "0"}, defer});
    add("fast chain, rank 1 two submissions", {one, fast, all, plan}, {slow, none, {"GGML_AGX_COMM_ONE_SUBMIT", "0"}});
    add("fast chain, rank 1 without plans", {one, fast, all, plan}, {{"GGML_AGX_PLAN_CACHE", "0"}});
    add("fast switches without chaining", {defer, plan, {"GGML_AGX_COMM_FAST_SCAN", "1"}, {"GGML_AGX_COMM_FAST_MARKLESS", "1"},
                                           {"GGML_AGX_COMM_FAST_WAIT", "1"}, {"GGML_AGX_COMM_FAST_PIN", "1"}});
    for (const char *p : {"1", "verify"})
        add(std::string("fast chain, plan cache ") + p + ", buffers dropped",
            {one, fast, all, {"GGML_AGX_PLAN_CACHE", p}, {"TEST_DROP", "11"}});
    // Real-runtime repeated-delay (80 ms/exchange) + 2 s fence regression cases:
    // Deferred mode (1 wait/job) PASSES all 52 sums without stall and fails cleanly with BD_FAIL_WAIT
    // before the 2 s fence on a late stall; chained mode (32 slots/job) hits DRM_SYNCOBJ_WAIT ETIME.
    const std::vector<std::pair<std::string, std::string>> slow80 = {
        {"GGML_AGX_FENCE_WAIT_MS", "2000"}, {"GGML_AGX_COMM_XCHG_MS", "5000"},
        {"GGML_AGX_COMM_STATS", "1"},       {"TEST_DELAY_MS", "80"},
        {"TEST_WAIT_ITER_NS", "26.7"},      {"TEST_CASE_TOKENS", "1"},
    };
    auto add_slow = [&](const std::string &name, std::vector<std::pair<std::string, std::string>> env,
                        std::vector<std::pair<std::string, std::string>> env1 = {}) {
        env.insert(env.begin(), slow80.begin(), slow80.end());
        add(name, std::move(env), std::move(env1));
    };
    add_slow("repeated delay 80ms, deferred, 2s fence", {defer, plan, {"TEST_CASE_TOKENS", "2"}});
    add_slow("repeated delay 80ms, deferred, late stall, 2s fence",
             {defer, plan, {"TEST_STALL_AFTER", "31"}, {"TEST_EXPECT", "wait_limit"}});
    add_slow("repeated delay 80ms, fast chain, 2s fence (expect ETIME)",
             {fast, all, plan, {"TEST_EXPECT", "fence_timeout"}});
    add_slow("repeated delay 80ms, fast chain, late stall (expect ETIME)",
             {fast, all, plan, {"TEST_STALL_AFTER", "31"}, {"TEST_EXPECT", "fence_timeout"}},
             {{"GGML_AGX_FENCE_WAIT_MS", "20000"}});
    int failed = 0, run = 0;
    for (const Case &c : cases)
        if (argc < 2 || c.name.find(argv[1]) != std::string::npos) {
            ++run;
            failed += !run_case(argv[0], c, tokens);
        }
    printf("%s full stack, two ranks: %d of %d cases\n", failed || !run ? "FAIL" : "PASS", run - failed, run);
    return failed || !run;
}
