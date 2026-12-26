// SPDX-License-Identifier: MIT
// Two-machine A/B of the GPU-direct communicator's submission modes, no model.
//
//   bench_one_submit <rank 0|1> <host> <port> [--arms D5,C5,D32,C32] [--cuts 104]
//       [--work-us 600] [--elems 6656] [--bursts 6] [--seconds 45] [--cpu]
//
// One process per rank with the same options; rank 0 listens on <host>:<port>
// for the bootstrap messages, rank 1 connects to it. Set GGML_BACKEND_PATH and
// GGML_AGX_XDMA_DEV as for a real run. An arm is D (deferred, one GPU job per
// reduction) or C (chained, GGML_AGX_COMM_ONE_SUBMIT=1), the ring slots, and
// optionally w (GGML_AGX_COMM_COHERENT_WAIT=1). Checks are off (CHECK=0). The
// defaults are the cuts and the width of one Muse-Glimmer 30B token.
//
// F is the fast chained mode (GGML_AGX_COMM_FAST_CHAIN=1): chained, with the four mechanisms that have a
// switch each. s: the slot scan, m: no comm_mark, f: the short first lines of the wait, p: the comm thread
// on the largest cores.
//   F32          all four                     F32+m    chained with this one alone (any of smfp)
//   F32-mp       all but these                F32:16x64   the wait's short lines: 16 of 64 idle iterations
// An F arm is compared with the C arm of the same ring, so "--arms C32,F32" is the head-to-head, and
// "--arms C32,F32+s,F32+m,F32+f,F32+p,F32" says what each mechanism is worth. A mechanism this GPU or this
// pack cannot run is given up at start (comm_direct.cpp says why on stderr); the table names what ran.
//
// The arms alternate, in reverse order every other round, each on a new
// communicator in the same process, until the time is up. Per arm:
//   first prompt  tensors for the host path, then a decode burst on the GPU
//                 path that rank 1 does not read until rank 0 has: the
//                 sequence that hung when a mark could stay unsubmitted
//   work          <cuts> slices of GPU work without reductions
//   burst         <cuts> times a slice of work and a reduction, one
//                 synchronize at the end, as in one token
// Every value is checked exactly. A slice adds a rank's own number to half the
// tensor, so stale data, or one rank's data taken twice, changes the sums.
// Cost per cut = (burst - work) / cuts, the time the exchanges add to the GPU
// work. The communicator's own lines on stderr say which mode was in effect.
// A chained arm submits its work-only slices late (nothing cuts them), so its work time is longer than a
// deferred arm's and its cost per cut lower by that much: on two M1 Pro, C32 measured 18.25 us this way
// and 33.2 us over the work-only time of D32. The second table uses one baseline for all arms; put a D arm
// in the list ("--arms D32,C32,F32") to have it.
//
// --cpu checks this program itself without a GPU or cable: ggml's CPU backend
// and sums over the socket. BENCH_FAULT=<n> makes the n-th of them wrong, and
// BENCH_MODE=<bits> stands for a plugin that runs no more than these (as
// "ggml_agx_comm_direct_mode" reports them), whatever an arm asks for.
#include "ggml-backend.h"
#include "ggml.h"
#include <arpa/inet.h>
#include <csignal>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static int g_rank, g_sock = -1;

#define CHECK(e)                                                                              \
    do {                                                                                      \
        if (!(e)) {                                                                           \
            fprintf(stderr, "bench rank %d FAILED at line %d: %s\n", g_rank, __LINE__, #e);   \
            exit(1);                                                                          \
        }                                                                                     \
    } while (0)

static bool io_all(bool out, void *buf, size_t n)
{
    char *p = static_cast<char *>(buf);
    while (n) {
        const ssize_t r = out ? send(g_sock, p, n, MSG_NOSIGNAL) : recv(g_sock, p, n, 0);
        if (r <= 0)
            return false;
        p += r;
        n -= (size_t)r;
    }
    return true;
}
// Each rank passes size bytes; recv_buf gets both, in rank order. Rank 0 sends
// first: the sockets need not hold a whole message.
static bool bootstrap(void *, const void *send_buf, void *recv_buf, size_t size)
{
    char *out = static_cast<char *>(recv_buf);
    memcpy(out + (size_t)g_rank * size, send_buf, size);
    for (int turn = 0; turn < 2; ++turn)
        if (!io_all(turn == g_rank, out + (size_t)turn * size, size))
            return false;
    return true;
}
static void barrier()
{
    int mine = 0, both[2];
    CHECK(bootstrap(nullptr, &mine, both, sizeof(mine)));
}
// Rank 0 decides.
template <class T> static T agreed(T v)
{
    CHECK(io_all(g_rank == 0, &v, sizeof(v)));
    return v;
}
static void connect_ranks(const char *host, int port, const std::string &options)
{
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons((uint16_t)port);
    CHECK(inet_pton(AF_INET, host, &a.sin_addr) == 1);
    int one = 1;
    if (g_rank == 0) {
        const int l = socket(AF_INET, SOCK_STREAM, 0);
        CHECK(l >= 0 && !setsockopt(l, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one)));
        CHECK(!bind(l, (sockaddr *)&a, sizeof(a)) && !listen(l, 1));
        g_sock = accept(l, nullptr, nullptr);
        close(l);
    }
    for (int i = 0; g_rank && i < 300 && g_sock < 0; ++i) {
        const int s = socket(AF_INET, SOCK_STREAM, 0);
        if (!connect(s, (sockaddr *)&a, sizeof(a))) {
            g_sock = s;
        } else {
            close(s);
            usleep(100000);
        }
    }
    CHECK(g_sock >= 0);
    setsockopt(g_sock, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    char mine[256] = {}, both[512];
    snprintf(mine, sizeof(mine), "%s", options.c_str());
    CHECK(bootstrap(nullptr, mine, both, sizeof(mine)));
    CHECK(!memcmp(both, both + sizeof(mine), sizeof(mine)) && "the ranks have different options");
}
static double now_us()
{
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static double median(std::vector<double> v)
{
    if (v.empty())
        return 0;
    std::sort(v.begin(), v.end());
    return v.size() % 2 ? v[v.size() / 2] : (v[v.size() / 2 - 1] + v[v.size() / 2]) / 2;
}

// --cpu: the communicator, over the bootstrap socket.
static bool cpu_reduce(void *, ggml_tensor **t)
{
    static const char *fault = getenv("BENCH_FAULT");
    static long calls;
    const size_t n = (size_t)ggml_nelements(t[0]);
    std::vector<float> both(2 * n);
    if (!bootstrap(nullptr, t[0]->data, both.data(), n * 4))
        return false;
    if (fault && ++calls == atol(fault))
        memcpy(both.data(), both.data() + n, n * 4); // one rank's data twice
    for (size_t i = 0; i < n; ++i)
        ((float *)t[0]->data)[i] = both[i] + both[n + i];
    return true;
}

namespace {
// The mechanisms of the fast chained mode, as BD_FAST_* in comm_direct.h, and what the plugin reports
// under "ggml_agx_comm_direct_mode": bit 0 GPU-direct, bit 1 chained, these from bit 8.
constexpr uint32_t kScan = 1, kMarkless = 2, kWait = 4, kPin = 8, kAllFast = 15, kModeUnknown = ~0u;
struct Arm {
    std::string name;
    bool chained, coherent;
    int ring;
    uint32_t fast;        // mechanisms asked for
    std::string wait;     // GGML_AGX_COMM_FAST_WAIT
    std::vector<double> cost, total, work; // per round: us per cut, burst in ms, work alone in ms
    uint32_t mode = kModeUnknown;    // what ran, the same in every round
    bool mode_changed = false;
};
// "C32", "D5w", "F32", "F32+sm", "F32-p", "F32:16x64".
bool parse_arm(const std::string &s, Arm *out)
{
    if (s.empty() || (s[0] != 'D' && s[0] != 'C' && s[0] != 'F'))
        return false;
    size_t at = 1;
    while (at < s.size() && s[at] >= '0' && s[at] <= '9')
        ++at;
    const int ring = at > 1 ? atoi(s.substr(1, at - 1).c_str()) : 0;
    if (ring < 2 || ring > 64)
        return false;
    std::string rest = s.substr(at);
    *out = {s, s[0] != 'D', false, ring, 0, "0", {}, {}, {}};
    if (s[0] != 'F') {
        out->coherent = rest == "w";
        return rest.empty() || rest == "w";
    }
    out->fast = kAllFast;
    out->wait = "1";
    const size_t colon = rest.find(':');
    if (colon != std::string::npos) {
        unsigned lines = 0, idle = 0;
        char tail = 0;
        if (sscanf(rest.c_str() + colon + 1, "%ux%u%c", &lines, &idle, &tail) != 2 || !lines || lines > 128 || !idle)
            return false;
        out->wait = std::to_string(lines) + "," + std::to_string(idle);
        rest.resize(colon);
    }
    if (!rest.empty()) {
        uint32_t named = 0;
        for (size_t i = 1; i < rest.size(); ++i) {
            const char *const letters = "smfp", *hit = strchr(letters, rest[i]);
            if (!hit || !rest[i])
                return false;
            named |= 1u << (hit - letters);
        }
        if ((rest[0] != '+' && rest[0] != '-') || !named)
            return false;
        out->fast = rest[0] == '+' ? named : kAllFast & ~named;
    }
    // Numbers for a wait that is not asked for.
    return (out->fast & kWait) || colon == std::string::npos;
}
std::string mechanisms(uint32_t fast)
{
    std::string s;
    for (int i = 0; i < 4; ++i)
        if (fast & (1u << i))
            s += std::string(s.empty() ? "" : "+") + (i == 0 ? "scan" : i == 1 ? "markless" : i == 2 ? "wait" : "pin");
    return s.empty() ? "none" : s;
}

// The tensors, and one slice: `ops` passes over a large tensor, then the step on the reduced one.
struct Bench {
    static constexpr int64_t kWork = 1 << 20;   // F32 elements of the work tensor
    static constexpr int64_t kPrompt = 1 << 20; // 4 MiB: more than a slot, so it takes the host path
    ggml_backend_t b;
    size_t elems;
    ggml_context *ctx;
    ggml_tensor *work, *x, *prompt;
    ggml_backend_buffer_t buf;
    ggml_context *gctx = nullptr;
    ggml_cgraph *slice = nullptr, *prompt_slice = nullptr;
    int ops = 0;
    long passes = 0; // over the work tensor since reset()

    Bench(ggml_backend_t backend, size_t n) : b(backend), elems(n)
    {
        ctx = ggml_init({1u << 16, nullptr, true});
        work = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, kWork);
        x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (int64_t)n);
        prompt = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, kPrompt);
        x->flags |= GGML_TENSOR_FLAG_COMPUTE; // this rank contributes its values
        prompt->flags |= GGML_TENSOR_FLAG_COMPUTE;
        buf = ggml_backend_alloc_ctx_tensors(ctx, b);
        CHECK(buf);
    }
    ~Bench()
    {
        ggml_free(gctx);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    static float own(int rank) { return rank ? 3.0f : 1.0f; }
    ggml_cgraph *build(ggml_tensor *t)
    {
        ggml_cgraph *g = ggml_new_graph(gctx);
        for (int i = 0; i < ops; ++i)
            ggml_build_forward_expand(g, ggml_scale_bias_inplace(gctx, work, 1.0f, 1.0f));
        ggml_build_forward_expand(g, ggml_scale_bias_inplace(gctx, t, 0.5f, own(g_rank)));
        for (int i = 0; i < ggml_graph_n_nodes(g); ++i) {
            ggml_tensor *v = ggml_graph_node(g, i);
            if (!v->data)
                CHECK(ggml_backend_view_init(v) == GGML_STATUS_SUCCESS);
        }
        return g;
    }
    void set_ops(int n)
    {
        ggml_backend_synchronize(b);
        ggml_free(gctx);
        ops = n;
        gctx = ggml_init({4u << 20, nullptr, true});
        slice = build(x);
        prompt_slice = build(prompt);
    }
    static float start(int rank, size_t j) { return (float)(rank + 1) + (float)(j % 64) * 0.25f; }
    void reset(ggml_tensor *t)
    {
        std::vector<float> v((size_t)kWork, 0.0f);
        ggml_backend_tensor_set(work, v.data(), 0, (size_t)kWork * 4);
        passes = 0;
        const size_t n = (size_t)ggml_nelements(t);
        v.resize(n);
        for (size_t j = 0; j < n; ++j)
            v[j] = start(g_rank, j);
        ggml_backend_tensor_set(t, v.data(), 0, n * 4);
    }
    void run(ggml_cgraph *g)
    {
        CHECK(ggml_backend_graph_compute_async(b, g) == GGML_STATUS_SUCCESS);
        passes += ops;
    }
    // The tensor after `steps` slices with a reduction each. The first sum is of
    // the start values, every further one adds both ranks' numbers.
    void verify(ggml_tensor *t, int steps, const char *what)
    {
        const size_t n = (size_t)ggml_nelements(t);
        std::vector<float> got(std::max(n, (size_t)kWork));
        ggml_backend_tensor_get(t, got.data(), 0, n * 4);
        const float both = own(0) + own(1);
        for (size_t j = 0; j < n; ++j) {
            const float want = (start(0, j) + start(1, j)) * 0.5f + both * (float)steps;
            if (got[j] != want) {
                fprintf(stderr, "bench rank %d FAILED: %s, element %zu after %d reductions: got %a want %a\n", g_rank,
                        what, j, steps, got[j], want);
                exit(1);
            }
        }
        ggml_backend_tensor_get(work, got.data(), 0, (size_t)kWork * 4);
        for (size_t j = 0; j < (size_t)kWork; ++j)
            if (got[j] != (float)passes) {
                fprintf(stderr, "bench rank %d FAILED: %s, work element %zu: got %a want %ld\n", g_rank, what, j,
                        got[j], passes);
                exit(1);
            }
    }
    // Microseconds for `cuts` slices of work alone.
    double work_only(int cuts)
    {
        ggml_backend_synchronize(b);
        const double t0 = now_us();
        for (int i = 0; i < cuts; ++i)
            run(slice);
        ggml_backend_synchronize(b);
        return now_us() - t0;
    }
};
} // namespace

int main(int argc, char **argv)
{
    std::string arm_list = "D5,C5,D32,C32";
    int cuts = 104, bursts = 6, seconds = 45;
    double work_us = 600;
    size_t elems = 6656;
    bool cpu = false, usage = argc < 4;
    std::string options;
    for (int i = 4; i < argc; ++i) {
        const std::string o = argv[i];
        options += o + " ";
        if (o == "--cpu") {
            cpu = true;
            continue;
        }
        if (++i == argc) {
            usage = true;
            break;
        }
        const char *v = argv[i];
        options += std::string(v) + " ";
        if (o == "--arms") arm_list = v;
        else if (o == "--cuts") cuts = atoi(v);
        else if (o == "--work-us") work_us = atof(v);
        else if (o == "--elems") elems = (size_t)atol(v);
        else if (o == "--bursts") bursts = atoi(v);
        else if (o == "--seconds") seconds = atoi(v);
        else usage = true;
    }
    std::vector<Arm> arms;
    for (size_t at = 0; at < arm_list.size();) {
        const size_t end = std::min(arm_list.find(',', at), arm_list.size());
        const std::string s = arm_list.substr(at, end - at);
        at = end + 1;
        Arm arm;
        if (!parse_arm(s, &arm)) {
            usage = true;
            break;
        }
        arms.push_back(arm);
    }
    // 65535 elements and a header fit into a slot of the default size.
    if (usage || arms.empty() || cuts < 1 || bursts < 1 || seconds < 1 || work_us < 0 || !elems || elems > 65000) {
        fprintf(stderr, "usage: %s <rank 0|1> <host> <port> [--arms D5,C5,D32,C32] [--cuts n] [--work-us n] "
                        "[--elems n] [--bursts n] [--seconds n] [--cpu]\n"
                        "arms: D<ring>[w] deferred, C<ring>[w] chained, F<ring>[+smfp|-smfp][:<lines>x<idle>] fast chain "
                        "(s scan, m markless, f fine wait, p pin)\n", argv[0]);
        return 2;
    }
    g_rank = atoi(argv[1]);
    CHECK(g_rank == 0 || g_rank == 1);

    // Never hang with the hardware locks held. SIGTERM, not the alarm's own
    // end, so that the runtime can release a waiting GPU kernel first.
    signal(SIGALRM, [](int) {
        static const char text[] = "bench FAILED: out of time\n";
        (void)!write(2, text, sizeof(text) - 1);
        raise(SIGTERM);
    });
    alarm((unsigned)seconds + 40);
    setvbuf(stdout, nullptr, _IOLBF, 0);
    setenv("GGML_AGX_COMM_DIRECT", "1", 1);
    setenv("GGML_AGX_COMM_DEFER", "1", 1);
    setenv("GGML_AGX_COMM_CHECK", "0", 1);
    setenv("GGML_AGX_COMM_STATS", "1", 0);

    ggml_backend_load_all();
    ggml_backend_t b = ggml_backend_init_by_name(cpu ? "CPU" : "AGX0", nullptr);
    CHECK(b);
    ggml_backend_comm_init_rank_t init = nullptr;
    ggml_backend_comm_allreduce_tensor_t reduce = cpu_reduce;
    ggml_backend_comm_free_t release = nullptr;
    uint32_t (*mode_of)(void *) = nullptr; // a plugin from before the fast chained mode has none
    if (!cpu) {
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(b));
        mode_of = (uint32_t (*)(void *))ggml_backend_reg_get_proc_address(reg, "ggml_agx_comm_direct_mode");
        init = (ggml_backend_comm_init_rank_t)ggml_backend_reg_get_proc_address(reg, "ggml_backend_comm_init_rank");
        reduce = (ggml_backend_comm_allreduce_tensor_t)ggml_backend_reg_get_proc_address(
            reg, "ggml_backend_comm_allreduce_tensor");
        release = (ggml_backend_comm_free_t)ggml_backend_reg_get_proc_address(reg, "ggml_backend_comm_free");
        CHECK(init && reduce && release);
    }
    std::vector<double> work_all;
    {
        Bench w(b, elems);
        ggml_tensor *small[2] = {w.x, nullptr}, *large[2] = {w.prompt, nullptr};
        connect_ranks(argv[2], atoi(argv[3]), options);
        const double begin = now_us();
        double longest = 0;
        for (int round = 0;; ++round) {
            const double r0 = now_us();
            // Whole rounds only, so that every arm has as many.
            if (!agreed(round < 2 || (r0 - begin + longest) / 1e6 < seconds))
                break;
            for (size_t k = 0; k < arms.size(); ++k) {
                Arm &arm = arms[round % 2 ? arms.size() - 1 - k : k];
                fprintf(stderr, "bench rank %d round %d arm %s\n", g_rank, round, arm.name.c_str());
                setenv("GGML_AGX_COMM_ONE_SUBMIT", arm.chained ? "1" : "0", 1);
                setenv("GGML_AGX_COMM_COHERENT_WAIT", arm.coherent ? "1" : "0", 1);
                setenv("GGML_AGX_COMM_RING", std::to_string(arm.ring).c_str(), 1);
                // Each mechanism by its own switch, so that an arm is what its name says and nothing else.
                setenv("GGML_AGX_COMM_FAST_CHAIN", "0", 1);
                setenv("GGML_AGX_COMM_FAST_SCAN", arm.fast & kScan ? "1" : "0", 1);
                setenv("GGML_AGX_COMM_FAST_MARKLESS", arm.fast & kMarkless ? "1" : "0", 1);
                setenv("GGML_AGX_COMM_FAST_WAIT", arm.fast & kWait ? arm.wait.c_str() : "0", 1);
                setenv("GGML_AGX_COMM_FAST_PIN", arm.fast & kPin ? "1" : "0", 1);
                void *comm = cpu ? nullptr : init(b, g_rank, 2, bootstrap, nullptr);
                CHECK(cpu || comm);
                static const char *const pretend = cpu ? getenv("BENCH_MODE") : nullptr;
                if (mode_of || pretend) {
                    const uint32_t limit = pretend ? (uint32_t)strtoul(pretend, nullptr, 0) : 0;
                    const uint32_t mode = mode_of ? mode_of(comm)
                                                  : 1u | (arm.chained ? limit & 2u : 0u) | ((limit >> 8) & arm.fast) << 8;
                    if (!(mode & 1)) {
                        fprintf(stderr, "bench rank %d FAILED: arm %s runs without the GPU-direct reduction (the "
                                        "communicator's lines above say why): nothing to compare\n", g_rank, arm.name.c_str());
                        exit(1);
                    }
                    // A deferred arm that chains, or a mechanism nobody asked for, would be this program's fault.
                    CHECK((arm.chained || !(mode & 2)) && !((mode >> 8) & ~arm.fast));
                    arm.mode_changed = arm.mode_changed || (arm.mode != kModeUnknown && arm.mode != mode);
                    arm.mode = mode;
                }
                if (!w.slice) {
                    // Passes per slice for the wanted time, at the clock the GPU settles at.
                    w.set_ops(8);
                    double us = 0;
                    for (int i = 0; i < 5; ++i)
                        us = w.work_only(cuts) / cuts;
                    const int ops = agreed(std::clamp((int)(8 * work_us / us + 0.5), 1, 256));
                    w.set_ops(ops);
                    w.work_only(cuts);
                    printf("bench rank %d: %d passes per slice, %.1f us of work per cut (asked: %.0f)\n", g_rank, ops,
                           w.work_only(cuts) / cuts, work_us);
                }

                w.reset(w.prompt);
                for (int i = 0; i < 3; ++i) {
                    w.run(w.prompt_slice);
                    CHECK(reduce(comm, large));
                }
                w.verify(w.prompt, 3, "host-path reductions");
                w.reset(w.x);
                w.run(w.prompt_slice); // a prompt's last tensors
                CHECK(reduce(comm, large));
                for (int i = 0; i < cuts; ++i) {
                    w.run(w.slice);
                    CHECK(reduce(comm, small));
                }
                char done = 0;
                if (g_rank == 1)
                    CHECK(io_all(false, &done, 1)); // nothing here flushes the queue
                w.verify(w.x, cuts, "first burst after the prompt");
                if (g_rank == 0)
                    CHECK(io_all(true, &done, 1));

                std::vector<double> base, full, inside;
                w.work_only(cuts);
                for (int i = 0; i < 3; ++i)
                    base.push_back(w.work_only(cuts));
                for (int i = 0; i < bursts; ++i) {
                    w.reset(w.x);
                    ggml_backend_synchronize(b);
                    barrier();
                    const double t0 = now_us();
                    for (int j = 0; j < cuts; ++j) {
                        w.run(w.slice);
                        CHECK(reduce(comm, small));
                    }
                    const double t1 = now_us();
                    ggml_backend_synchronize(b);
                    full.push_back(now_us() - t0);
                    inside.push_back(t1 - t0);
                    w.verify(w.x, cuts, "burst");
                }
                const double cost = (median(full) - median(base)) / cuts;
                arm.cost.push_back(cost);
                arm.total.push_back(median(full) / 1e3);
                arm.work.push_back(median(base) / 1e3);
                work_all.insert(work_all.end(), base.begin(), base.end());
                printf("bench rank %d round %d arm %-4s burst %8.3f ms, work %8.3f ms, %6.2f us per cut, "
                       "caller done after %.3f ms\n",
                       g_rank, round, arm.name.c_str(), median(full) / 1e3, median(base) / 1e3, cost,
                       median(inside) / 1e3);
                if (arm.fast && arm.mode != kModeUnknown && (arm.mode >> 8) != arm.fast)
                    printf("bench rank %d round %d arm %s ran %s%s, asked for %s\n", g_rank, round, arm.name.c_str(),
                           arm.mode & 2 ? "chained with " : "deferred, ", arm.mode & 2 ? mechanisms(arm.mode >> 8).c_str() : "none",
                           mechanisms(arm.fast).c_str());
                barrier();
                if (!cpu)
                    release(comm);
                barrier();
            }
            longest = std::max(longest, now_us() - r0);
        }
    }
    printf("\nrank %d, %zu rounds, %d cuts per burst, %.1f us of GPU work per cut\n", g_rank, arms[0].cost.size(), cuts,
           median(work_all) / cuts);
    size_t width = 5;
    for (const Arm &a : arms)
        width = std::max(width, a.name.size());
    printf("%-*s  burst ms   us per cut (lowest..highest round)   ms per %d cuts\n", (int)width, "arm", cuts);
    for (const Arm &a : arms) {
        const auto [lo, hi] = std::minmax_element(a.cost.begin(), a.cost.end());
        printf("%-*s %9.3f %12.2f (%.2f..%.2f) %18.3f", (int)width, a.name.c_str(), median(a.total), median(a.cost),
               *lo, *hi, median(a.cost) * cuts / 1e3);
        for (const Arm &d : arms) {
            // C against D, either against itself with w, and F against C: the same ring each time.
            const bool plain = !d.coherent && !d.fast;
            if (d.ring != a.ring || !plain ||
                !(a.fast ? d.chained : a.coherent ? d.chained == a.chained : a.chained && !d.chained))
                continue;
            // Compared within each round, where the clocks and temperatures are closest. The bursts are
            // compared, not the costs: a chained arm's work alone is not submitted the way a deferred one's is.
            std::vector<double> diff;
            for (size_t i = 0; i < a.total.size(); ++i)
                diff.push_back(a.total[i] - d.total[i]);
            const auto better = std::count_if(diff.begin(), diff.end(), [](double v) { return v < 0; });
            printf("   against %s: %+.3f ms per burst (%+.2f us per cut), faster in %ld of %zu rounds", d.name.c_str(),
                   median(diff), median(diff) * 1e3 / cuts, (long)better, diff.size());
        }
        printf("\n");
    }
    // One baseline for every arm. Work alone is submitted as its mode submits: a deferred arm starts the GPU
    // with the first slices, a chained one only when its packet is full or at the end, after the caller has
    // enqueued the rest, so its own work-only time is longer and its "us per cut" above is that much lower.
    // Against the shortest work-only time of all arms a cut costs what it adds to the GPU's work.
    const Arm *ref = &arms[0];
    for (const Arm &a : arms)
        if (median(a.work) < median(ref->work))
            ref = &a;
    printf("\nover the work alone of %s, the shortest (%.3f ms; %s):\n", ref->name.c_str(), median(ref->work),
           ref->chained ? "a chained arm, whose work starts late: add a D arm for a baseline that starts at once"
                        : "a deferred arm: its GPU work starts at once");
    for (const Arm &a : arms)
        printf("%-*s work alone %8.3f ms, burst %+8.3f ms over the baseline: %6.2f us per cut\n", (int)width,
               a.name.c_str(), median(a.work), median(a.total) - median(ref->work),
               (median(a.total) - median(ref->work)) * 1e3 / cuts);
    // What each arm ran, which need not be what it asked for.
    for (const Arm &a : arms) {
        if (a.mode == kModeUnknown) {
            if (a.fast)
                printf("%-*s asked for %s; this %s does not say what ran\n", (int)width, a.name.c_str(),
                       mechanisms(a.fast).c_str(), cpu ? "CPU self-test" : "plugin");
            continue;
        }
        const uint32_t ran = a.mode >> 8;
        printf("%-*s ran %s", (int)width, a.name.c_str(), a.mode & 2 ? "chained" : "deferred");
        if (a.fast || ran)
            printf(", fast mechanisms: %s", mechanisms(ran).c_str());
        if (a.chained && !(a.mode & 2))
            printf("   NOT CHAINED: this GPU failed the start-up test");
        if (ran != a.fast)
            printf("   NOT IN EFFECT: %s%s", mechanisms(a.fast & ~ran).c_str(),
                   (a.fast & ~ran) == kPin ? " (nothing to choose when the process is confined to cores of one size)" : "");
        if (a.mode_changed)
            printf("   DIFFERENT IN SOME ROUNDS");
        printf("\n");
    }
    ggml_backend_free(b);
    close(g_sock);
    printf("rank %d PASS\n", g_rank);
    return 0;
}
