// SPDX-License-Identifier: MIT
// GPU-direct tensor-parallel reduction for ggml-agx.
//
// A step uses one copy and add per stripe, a shared mark and wait on the
// ordered GPU queue, and one TB_XDMA_IOCTL_EXCHANGE_REG per active cable.
// The calling thread only enqueues for mapped F32 tensors that fit a slot.
//
//   GPU   comm_copy  tensor -> transmit slot k
//         comm_mark  ctrl.out_seq = k+1
//   host  sees out_seq, waits until the slot holds no BD_EMPTY word, exchanges
//         transmit slot k for receive slot k over the cable, rings doorbell k
//   GPU   comm_wait  polls doorbell k, one new line per poll, bounded
//         comm_add   tensor += receive slot k
// With GGML_AGX_COMM_FUSE_MARK=1 and a pack that has comm_copy_mark, the last copy of a step also stores the
// mark: one launch less per step, the same words in the slot and the same host checks.
//
// One dma-buf (the backend's staging object) holds both rings, the control
// page and the doorbells; only the rings are registered with tb_xdma. Tensors
// that cannot take this path (not F32, not contiguous, not in a GPU buffer, or
// larger than a slot) are exchanged through the same slots by the host, in
// order with the GPU-path reductions, because a registered link refuses the
// pool calls.
//
// How reductions are cut into GPU jobs is local to a rank:
//   deferred (GGML_AGX_COMM_DEFER=1): one cut per reduction, between its mark
//   and its wait, so that the end of the job makes the mark visible;
//   chained (GGML_AGX_COMM_ONE_SUBMIT=1): no cut there. The full barrier after
//   the mark is enough on G13 (chain_probe checks it), and one job runs from
//   exchange to exchange. A mark is then not on the GPU until its job is
//   submitted, and the peer cannot go on without it. Nothing may therefore
//   wait on this side while a mark it depends on is still open: see feed().
//
// The fast chained mode (GGML_AGX_COMM_FAST_CHAIN=1) is chained submission with four additions, each with a
// switch of its own and each local to a rank. They take the time out of a cut that the cable does not need:
//   scan      the host follows a transmit slot sixteen words a step and looks at every word once, however
//             far the copy has got (comm_fast.h). Without it the one look at the whole slot is as fast, but
//             only good for a slot that is complete; behind a first word, as markless has it, most are not;
//   markless  no comm_mark. The slot is refilled with BD_EMPTY after every exchange, so its words say
//             themselves that the copy has run: one launch less, and the host starts that much earlier.
//             "Mark" below then stands for the copy, and a mark that is open for a copy not yet submitted;
//   wait      comm_wait_f, whose first lines keep a short pause, so that the GPU sees the ring sooner;
//   pin       the comm thread keeps to the largest cores this process may use.
// Without the mark the host depends on the copy's own stores being visible while the job runs on, which the
// start-up test asks of this GPU before anything relies on it (chain_probe); a GPU that fails it keeps the mark.
//
// Doorbells follow local queue order. Check headers follow cable order:
// the two endpoints can have different numbers of exchanges on other links.
#include "comm_direct.h"
#include "comm_fast.h"
#include "comm_ring.h"
#include "ggml.h"
#include <tb_xdma_sum.h>
#include <tb_xdma_uapi.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cinttypes>
#include <condition_variable>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <mutex>
#include <pthread.h>
#include <sched.h>
#include <string>
#include <sys/ioctl.h>
#include <system_error>
#include <thread>
#include <time.h>
#include <unistd.h>
#include <vector>

// backend.cpp: writes the GGML_AGX_TIMELINE events. Weak, since the offline mock has no such backend.
void ba_timeline_flush(void) __attribute__((weak));
// backend.cpp: a zeroed private GPU buffer for the eviction experiment (kept for the life of the process).
bool ba_evict_buffer(ggml_backend_t backend, size_t bytes, uint64_t *gpu_address) __attribute__((weak));
int (*ba_comm_direct_ioctl)(int fd, unsigned long request, void *arg) = nullptr;

namespace {

// Warm pinned boltlink/lib/tb_xdma_sum.h's x86_64 static AVX2/F16C dispatch
// cache once single-threaded at load time (harmless no-op on aarch64 NEON) so
// multi-rank in-process TSan runs never race on its lazy initialization.
[[maybe_unused]] const bool kTbxSumWarmed = [] {
    float z = 0.0f;
    tbx_sum_f32(&z, &z, &z, 1);
    return true;
}();

// DRM_IOCTL_PRIME_HANDLE_TO_FD, spelled out so this file needs no DRM headers.
struct PrimeHandle {
    uint32_t handle;
    uint32_t flags;
    int32_t fd;
};
constexpr unsigned long kPrimeHandleToFd = _IOWR('d', 0x2d, PrimeHandle);

constexpr uint32_t kHelloMagic = 0x44584741u; // "AGXD"
constexpr uint32_t kHelloVersion = 1;
constexpr uint32_t kProbeRounds = 4;                // chain_probe: exchanges in its job
constexpr size_t kProbeBytes = 3 * (size_t)BD_PAGE; // control page and data, doorbells, received copy
constexpr size_t kSampleCap = 8192;
constexpr size_t kSlowKeep = 40;
constexpr size_t kTraceCap = 200000; // statistics level 2: about five 256-token requests

struct Hello {
    uint8_t user[24]; // the caller's record (comm.cpp's LinkHello)
    uint32_t magic, version, slot_bytes, ring_slots, check, large_wire, reserved[4];
};
static_assert(sizeof(Hello) == 64, "hello record is 64 bytes");

struct Cable {
    int fd = -1;
    uint32_t reg_id = 0;
    bool hello_done = false;
    uint32_t sent = 0;
    uint64_t payload = 0;
};

struct Item {
    uint64_t seq;
    unsigned route;
    uint32_t wire_tag;
    uint32_t bytes; // payload bytes
    uint32_t unit;  // bytes per wire element
    bool gpu;       // false: the caller filled the transmit slot and adds on the CPU
};

struct Samples {
    uint64_t n = 0, sum = 0, max = 0;
    std::vector<uint64_t> v;
    void add(uint64_t ns)
    {
        if (v.size() < kSampleCap)
            v.push_back(ns);
        else
            v[n % kSampleCap] = ns;
        ++n;
        sum += ns;
        max = std::max(max, ns);
    }
    void print(const char *what, int rank) const
    {
        if (!n)
            return;
        std::vector<uint64_t> s(v);
        std::sort(s.begin(), s.end());
        auto at = [&](double q) { return (double)s[(size_t)(q * (double)(s.size() - 1))] / 1e3; };
        fprintf(stderr,
                "[ggml-agx comm direct] rank=%d %s: count=%" PRIu64
                " mean=%.2f us p50=%.2f us p95=%.2f us p99=%.2f us max=%.2f us\n",
                rank, what, n, (double)sum / (double)n / 1e3, at(0.50), at(0.95), at(0.99), (double)max / 1e3);
    }
};

struct Direct {
    ggml_backend_t backend = nullptr;
    int rank = -1;
    Cable cable[3];
    uint32_t lane_stride = 0;
    ba_ring_plan plan;
    ba_direct_params p{};
    uint32_t data_off = 0; // payload offset in a slot: one frame in check mode
    uint32_t cap = 0;      // payload bytes per exchange

    ba_mapping stage{};
    bool staged = false;
    uint8_t *ring = nullptr;   // transmit slots, then receive slots
    uint32_t *ctrl = nullptr;
    uint32_t *bells = nullptr;
    bool stop_hooked = false; // registered with the stop guard
    uint64_t ctrl_off = 0, bells_off = 0;

    // p.large_wire: FP32 tensors too large for one slot (prefill) cross the link in 16 bits. Both ranks
    // then add the two rounded contributions, so they still hold the same sum.
    uint64_t large16_chunks = 0, large16_clamped = 0;
    uint64_t host_ns = 0; // wall time inside host_reduce, for the stats line
    bool thread_started = false;
    bool check_set = false;
    bool started = false;
    bool quiesced = false;
    int stats = 0;

    std::mutex api_mu; // serialises allreduce callers; the comm thread never takes it
    std::mutex mu;     // everything below
    std::condition_variable cv_work, cv_done;
    std::deque<Item> q;
    // handed: written under mu; also read, without it, by the stop hook in a
    // signal handler.
    std::atomic<uint64_t> handed{0};
    uint64_t done = 0;
    bool stop = false;
    std::atomic<int> err{0};
    uint64_t err_seq = 0;
    std::atomic<uint64_t> sync_target{0}; // items whose comm_mark is on the GPU queue
    bool named = false;                   // the last exchange named this one's receive target
    ba_direct_counters n{};
    Samples t_ready, t_xchg;
    Samples t_chain, t_enq_mark, t_enq_wait; // doorbell to next mark (back to back only); time inside each enqueue
    // A burst is a run of reductions that were each queued before the exchange of the one before: one token of a
    // decode. t_chain_pos splits t_chain by the position of the reduction in its burst: [1] the 2nd, 4th, ...,
    // [0] the 3rd, 5th, ... With two reductions per layer these are the two kinds of graph slice. t_turn is the
    // time between two bursts, from the refilled slot of the last reduction to the first mark of the next burst
    // (everything a token costs outside its reductions: the last slice, the client's turn, the first slice).
    Samples t_chain_pos[2], t_turn;
    Samples t_scan, t_ring, t_refill; // mark seen to whole slot seen; exchange done to doorbells written; then to slot refilled
    uint64_t burst_pos = 0;           // comm thread
    // BD_C_SPINS of the last finished comm_wait, read once after each exchange: the doorbell lines it found not
    // rung before the one that was. 0: the host had rung before the GPU looked (the GPU side of that cut was the
    // slower one); more: the GPU waited for the host. Buckets: 0, 1, 2, 3-4, 5-8, 9-16, 17-32, 33-64, more.
    uint64_t spin_hist[9] = {};
    // Caller thread: the cut alone, wall and thread CPU time (a gap between
    // the two is time the caller was not running), and the time from the end
    // of one reduce call to the start of the next.
    Samples t_cut, t_cut_cpu, t_between, t_between_cpu;
    uint64_t t_prev_call = 0, t_prev_call_cpu = 0;
    // Statistics level 2: one line per reduction, kept in memory and printed at
    // shutdown so that logging does not disturb what it measures. Times in ns.
    struct Trace {
        uint64_t seq, mark, start, end, bell, freed;
        uint32_t bytes, gpu;
    };
    struct Handed {
        uint64_t seq, e0, e1, e2;
        uint64_t cpu; // caller thread CPU from the end of the previous reduce call to the start of this one
    };
    std::vector<Trace> trace;   // comm thread
    std::vector<Handed> handed_log; // caller thread, under mu
    // Statistics level 1: the longest GPU waits, so that a recurring stall is
    // visible and not just absorbed by the wait budget. wait = mark seen to
    // exchange done (the peer was behind by about that much); gap = previous
    // slot refilled to this mark seen (this rank's own kernels and caller).
    struct Slow {
        uint64_t seq, at, wait, ready, xchg, gap;
        uint32_t bytes;
    };
    std::mutex slow_mu;
    std::vector<Slow> slow;       // the kSlowKeep longest waits
    uint64_t wait_hist[28] = {};  // by log2 of the wait in microseconds
    uint64_t t_first = 0, t_prev_freed = 0; // comm thread
    bool deferring = false;
    // Chained submission. Under mu: the marks enqueued but, as far as is
    // known, not submitted yet, each with the submission it is part of.
    struct OpenMark {
        uint64_t ordinal, packet;
    };
    std::deque<OpenMark> open_marks;
    bool chain = false;
    uint32_t chain_marks = 0;     // most marks in one job
    uint64_t probe_off = 0;       // chain_probe's private pages in the staging buffer
    uint64_t jobs0 = UINT64_MAX;  // submissions before start
    bool solo = false;            // the four kernels as a job of their own, for the eviction experiment
    // Experiment: GGML_AGX_COMM_EVICT_KB=<n> adds a kernel touching n KiB of a private buffer between the mark
    // and the wait of a one-submission reduction (GGML_AGX_COMM_EVICT_W=1: it also writes each line).
    uint64_t evict_gpu = 0;
    uint32_t evict_lines = 0;
    bool evict_write = false;
    uint64_t t_bell = 0; // comm thread: doorbell of the previous reduction, when the next was already queued
    // The fast chained mode, settled by ba_comm_direct_start() and constant while reductions run.
    bool fast_scan = false;      // transmit slots are looked at sixteen words a step
    bool markless = false;       // no comm_mark: the first word of a transmit slot stands for it
    uint32_t fine[2] = {0, 0};   // comm_wait_f: lines that do not grow, and their idle count
    int pinned = 0;              // CPUs the comm thread was confined to (0: left where it was)
    std::thread thread;
    // Host heartbeat for comm_wait (see beat_thread).
    std::thread beat;
    const char *submit_mode = "not started"; // for the log
    const char *wait_kernel = "comm_wait"; // "comm_wait_hb" when the heartbeat is on and the pack has it
    const char *copy_mark_kernel = nullptr; // "comm_copy_mark[_c]" when p.fuse_mark is set and the pack has it
    uint64_t stall_at = 0; // GGML_AGX_COMM_STALL (comm_thread)
    uint32_t stall_ms = 0;
    bool beat_started = false;
    std::atomic<bool> beat_stop{false};

    uint64_t seq_of(uint64_t ordinal) const { return (uint64_t)p.seq_base + ordinal; }
    uint64_t tx_off(uint64_t seq) const { return (seq % p.ring_slots) * (uint64_t)p.slot_bytes; }
    uint64_t rx_off(uint64_t seq) const { return (p.ring_slots + seq % p.ring_slots) * (uint64_t)p.slot_bytes; }
    uint32_t *bell(uint64_t seq) const
    {
        return bells + (seq % p.bell_sets) * (size_t)(BD_BELL_SET_BYTES / 4);
    }
    uint64_t bell_off(uint64_t seq) const { return bells_off + (seq % p.bell_sets) * (uint64_t)BD_BELL_SET_BYTES; }
    uint64_t gpu(uint64_t off) const { return stage.gpu_base + off; }
};

inline uint32_t tag_of(uint64_t seq) { return (uint32_t)(seq + 1); }
inline uint32_t rd(const uint32_t *p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
inline void wr(uint32_t *p, uint32_t v) { __atomic_store_n(p, v, __ATOMIC_RELEASE); }
inline void relax()
{
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    __asm__ __volatile__("yield");
#endif
}
uint64_t now_ns()
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

uint64_t thread_cpu_ns()
{
    timespec ts;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}
int xioctl(int fd, unsigned long req, void *arg)
{
    if (ba_comm_direct_ioctl)
        return ba_comm_direct_ioctl(fd, req, arg);
    return ioctl(fd, req, arg) < 0 ? -errno : 0;
}
uint32_t env_u32(const char *name, uint32_t fallback)
{
    const char *v = getenv(name);
    if (!v || !*v)
        return fallback;
    char *end = nullptr;
    unsigned long long x = strtoull(v, &end, 0);
    return end && !*end && x <= UINT32_MAX ? (uint32_t)x : fallback;
}
bool params_ok(const ba_direct_params &p)
{
    return p.slot_bytes && p.slot_bytes % BD_PAGE == 0 && p.slot_bytes <= TB_XDMA_XREG_MAX_BYTES &&
           p.ring_slots >= 2 && p.ring_slots <= 64 &&
           2ull * p.ring_slots * p.slot_bytes <= TB_XDMA_REG_MAX_BYTES && p.bell_sets >= 1 &&
           p.bell_sets <= 1024 && p.wait_lines >= 1 && p.wait_lines <= BD_BELL_LINES && p.check <= 1 &&
           (!p.check || p.slot_bytes > BD_FRAME) && p.xchg_timeout_ms && p.mark_timeout_ms && p.land_timeout_ms &&
           // The shader adds pauses to a 32-bit count of idle iterations without a heartbeat.
           p.wait_pause[0] >= 1 && p.wait_pause[0] <= p.wait_pause[2] &&
           p.wait_pause[2] <= (1u << 30) && p.wait_pause[3] <= (1u << 30) &&
           (!p.wait_pause[3] || (p.beat_us >= 100 && p.beat_us <= 1000000)) &&
           p.fast_wait[0] <= BD_BELL_LINES && (!p.fast_wait[0] || (p.fast_wait[1] >= 1 && p.fast_wait[1] <= (1u << 30)));
}

struct WaitCost {
    uint64_t total_iters;   // all-miss idle iterations across every polled line
    uint64_t max_gap_iters; // longest uninterruptible pause between two bell/heartbeat polls
};

// Total and worst-case single-poll-gap idle iterations of a wait, as comm.comp runs it.
// `fine`: comm_wait_f's two words ({0, 0} for all other wait kernels).
// `coherent_wait`: comm_wait_c polls inside the pause in steps of 4 (ceil(n/4) serial loads).
WaitCost wait_cost(const ba_direct_params &p, const uint32_t *fine, bool coherent_wait)
{
    WaitCost cost{0, 0};
    uint32_t n = fine[0] ? fine[1] : p.wait_pause[0];
    for (uint32_t k = 0; k < p.wait_lines; ++k) {
        const uint64_t step = coherent_wait ? (((uint64_t)n + 3u) / 4u) * 4u : (uint64_t)n;
        cost.total_iters += step;
        if (step > cost.max_gap_iters)
            cost.max_gap_iters = step;
        if (k + 1 < fine[0])
            continue;
        n = k + 1 == fine[0] ? p.wait_pause[0] : std::min(n + (n >> (p.wait_pause[1] & 31)), p.wait_pause[2]);
    }
    return cost;
}

// Idle iterations of a wait that polls every line, as comm.comp counts them. `fine`: comm_wait_f's two words.
uint64_t wait_budget(const ba_direct_params &p, const uint32_t *fine)
{
    return wait_cost(p, fine, false).total_iters;
}

// Match agx.c's GGML_AGX_FENCE_WAIT_MS parsing so GPU wait budgets stay
// strictly below retire_slot()'s deadline (and Aurora's 2 s compute watchdog).
uint32_t fence_wait_ms()
{
    const char *v = getenv("GGML_AGX_FENCE_WAIT_MS");
    const int ms = v ? atoi(v) : 0;
    return ms > 0 ? (uint32_t)ms : BD_FENCE_WAIT_DEFAULT_MS;
}

struct WaitLimits {
    uint64_t max_total_ns;
    uint64_t max_gap_ns;
};

WaitLimits wait_limits_for_fence(uint32_t fence_ms)
{
    const uint64_t max_total_ns = (uint64_t)fence_ms * BD_WAIT_BUDGET_PCT * 10000ull;
    const uint64_t max_gap_ns = std::min<uint64_t>((uint64_t)BD_WAIT_POLL_GAP_MAX_MS * 1000000ull,
                                                   (uint64_t)fence_ms * 1000000ull / BD_WAIT_POLL_GAP_DIV);
    return {max_total_ns, max_gap_ns};
}

// Clamp wait_pause[2] so even at BD_WAIT_ITER_NS_MAX the default GPU wait finishes within
// BD_WAIT_BUDGET_PCT% of fence_ms and keeps each uninterruptible poll gap within max_gap_ns.
void fit_wait_to_fence(ba_direct_params &p, uint32_t fence_ms, bool custom_dead)
{
    const uint32_t none[2] = {0, 0};
    const bool coherent = p.coherent_wait != 0;
    const WaitLimits lim = wait_limits_for_fence(fence_ms);
    const auto fits = [&](const ba_direct_params &q) {
        const WaitCost cost = wait_cost(q, none, coherent);
        return cost.total_iters * BD_WAIT_ITER_NS_MAX <= lim.max_total_ns &&
               cost.max_gap_iters * BD_WAIT_ITER_NS_MAX <= lim.max_gap_ns;
    };
    if (!fits(p)) {
        uint32_t lo = p.wait_pause[0], hi = p.wait_pause[2];
        while (lo < hi) {
            const uint32_t mid = lo + (hi - lo + 1) / 2;
            ba_direct_params q = p;
            q.wait_pause[2] = mid;
            if (fits(q))
                lo = mid;
            else
                hi = mid - 1;
        }
        p.wait_pause[2] = lo;
    }
    if (!custom_dead && p.wait_pause[3]) {
        const uint64_t cap = wait_budget(p, none) / 2;
        if (p.wait_pause[3] > cap)
            p.wait_pause[3] = (uint32_t)std::max<uint64_t>(p.wait_pause[0], cap);
    }
}

// Release every comm_wait queued so far. A wait accepts its own tag or any
// later one; tags are handed out under mu, and none after err is set.
void release_waiters(Direct *c, uint64_t handed)
{
    const uint32_t tag = tag_of(c->seq_of(handed));
    for (size_t i = 0; i < (size_t)c->p.bell_sets * BD_BELL_LINES; ++i)
        wr(c->bells + i * (BD_BELL_STRIDE / 4), tag);
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
}

// Stop guard (agx.c): called from a signal handler when the process is about
// to die, before it waits for the GPU. No lock may be taken here; the read of
// handed can be a few tags old, so ring well past it (a wait accepts any later
// tag). The waits then end at their next poll and set FAIL_ABORT.
extern "C" int agx_stop_hook(void (*fn)(void *), void *arg, int add) __attribute__((weak));
void stop_release(void *arg)
{
    auto *c = static_cast<Direct *>(arg);
    // err first: the comm thread may be writing a bell set with an older tag
    // right now, over the release below. It checks err after every set it
    // writes and then releases the waiters again (comm_thread); with err set
    // no further reduction is handed either. No message: fail() is not used.
    int none = 0;
    c->err.compare_exchange_strong(none, ECANCELED);
    if (c->bells)
        release_waiters(c, c->handed.load() + 4096);
}

void print_slow(Direct *c);

// GPU waits cannot distinguish a slow peer from a host process that exited
// without running its stop guard. A host heartbeat bounds the wait before the
// driver can unmap the dead process's queue. It advances BD_BELL_BEAT on every
// line polled by queued waits. If the counter stalls for wait_pause[3] idle
// iterations, the wait reports BD_FAIL_DEAD and the queued kernels return.
// Stopping the whole host process can also trigger the timeout. The timeout
// can take a second window if the thread stopped midway through a pass.
//
// Which sets: the wait the GPU is in belongs to the oldest unfinished
// reduction or to one of the next few (the GPU can be at most a reduction or
// two ahead of `done`); host-staged items may sit in between, so cover
// everything handed and not done, and at least four.
void beat_thread(Direct *c)
{
    uint32_t n = 0;
    const struct timespec nap = {c->p.beat_us / 1000000, (long)(c->p.beat_us % 1000000) * 1000};
    while (!c->beat_stop.load(std::memory_order_acquire)) {
        uint64_t from, to;
        {
            std::lock_guard<std::mutex> lock(c->mu);
            from = c->done;
            to = std::max<uint64_t>(c->handed.load(), from + 4);
        }
        to = std::min<uint64_t>(to, from + c->p.bell_sets);
        ++n;
        for (uint64_t o = from; o < to; ++o) {
            uint32_t *b = c->bell(c->seq_of(o));
            for (uint32_t k = 0; k < BD_BELL_LINES; ++k)
                wr(b + k * (BD_BELL_STRIDE / 4) + BD_BELL_BEAT, n);
        }
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
        nanosleep(&nap, nullptr);
    }
}

// The first failure is the one reported. A failure is fatal by design: the
// completion check then fails, the backend marks the device failed and ggml
// aborts, so say here exactly what happened and where.
__attribute__((format(printf, 5, 6)))
void fail(Direct *c, uint64_t seq, const char *stage, int err, const char *fmt, ...)
{
    char detail[256] = "";
    if (fmt) {
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(detail, sizeof(detail), fmt, ap);
        va_end(ap);
    }
    uint64_t handed;
    {
        std::lock_guard<std::mutex> lock(c->mu);
        if (c->err.load())
            return;
        c->err.store(err ? err : EIO);
        c->err_seq = seq;
        c->n.error = err ? err : EIO;
        c->n.error_seq = seq;
        handed = c->handed;
        fprintf(stderr,
                "[ggml-agx comm direct] rank %d FAILED at reduction seq=%" PRIu64 ", stage: %s, errno %d (%s)%s%s\n"
                "[ggml-agx comm direct] rank %d view: handed=%" PRIu64 " exchanged=%" PRIu64
                " marks_queued=%" PRIu64 " gpu_out_seq=%u%s gpu_fail=%u gpu_fail_seq=%u gpu_wait_lines=%u"
                " (slot=%u ring=%u check=%u)\n",
                c->rank, seq, stage, err, strerror(err), detail[0] ? ": " : "", detail, c->rank, c->handed.load(),
                c->done, c->sync_target.load(), c->ctrl ? rd(c->ctrl + BD_C_OUT_SEQ) : 0,
                c->markless ? " (no comm_mark runs: it stays)" : "",
                c->ctrl ? rd(c->ctrl + BD_C_FAIL) : 0, c->ctrl ? rd(c->ctrl + BD_C_FAIL_SEQ) : 0,
                c->ctrl ? rd(c->ctrl + BD_C_SPINS) : 0, c->p.slot_bytes, c->p.ring_slots, c->p.check);
    }
    if (c->bells)
        release_waiters(c, handed);
    c->cv_work.notify_all();
    c->cv_done.notify_all();
    if (c->stats)
        print_slow(c);
}

// May run on any thread, also after a failure when no clean shutdown follows.
void print_slow(Direct *c)
{
    std::lock_guard<std::mutex> lock(c->slow_mu);
    if (c->slow.empty())
        return;
    char line[1024];
    int at = snprintf(line, sizeof(line), "[ggml-agx comm direct] rank=%d GPU wait histogram (mark seen to exchange done):",
                      c->rank);
    for (unsigned b = 0; b < 28 && at < (int)sizeof(line) - 40; ++b)
        if (c->wait_hist[b])
            at += snprintf(line + at, sizeof(line) - at, " <%uus:%" PRIu64, 1u << b, c->wait_hist[b]);
    fprintf(stderr, "%s\n", line);
    std::vector<Direct::Slow> v = c->slow;
    std::sort(v.begin(), v.end(), [](const Direct::Slow &x, const Direct::Slow &y) { return x.wait > y.wait; });
    for (const Direct::Slow &e : v)
        fprintf(stderr,
                "[ggml-agx comm direct] slow rank=%d seq=%" PRIu64 " bytes=%u at_ms=%.3f wait_us=%.1f"
                " (to_exchange=%.1f exchange=%.1f) own_gap_us=%.1f\n",
                c->rank, e.seq, e.bytes, e.at / 1e6, e.wait / 1e3, e.ready / 1e3, e.xchg / 1e3, e.gap / 1e3);
}

// The GPU records its own failures in the control page.
bool gpu_failed(Direct *c)
{
    const uint32_t bits = rd(c->ctrl + BD_C_FAIL);
    if (!bits)
        return false;
    const uint32_t tag = rd(c->ctrl + BD_C_FAIL_SEQ);
    // The tag is the low half of seq + 1; rebuild seq near the newest one.
    uint64_t newest;
    {
        std::lock_guard<std::mutex> lock(c->mu);
        newest = c->seq_of(c->handed);
    }
    const uint64_t seq = newest - (uint32_t)(tag_of(newest) - tag);
    if (bits == BD_FAIL_ABORT)
        // Never the first failure: fail() released that wait.
        fail(c, seq, "GPU wait released after an earlier failure", ECANCELED, "gpu_fail=0x%x", bits);
    else if (bits & BD_FAIL_DEAD)
        fail(c, seq, "GPU wait saw no host heartbeat (comm_wait gave up although this process is alive)", ETIMEDOUT,
             "gpu_fail=0x%x; the heartbeat thread did not run for %u idle iterations of the wait: raise "
             "GGML_AGX_COMM_DEAD_ITERS, or set it to 0 to wait the whole budget as before",
             bits, c->p.wait_pause[3]);
    else if (bits & BD_FAIL_WAIT)
        fail(c, seq, "GPU wait limit (comm_wait polled every doorbell line before the host rang)", ETIMEDOUT,
             "gpu_fail=0x%x; raise GGML_AGX_COMM_WAIT_PAUSE (and GGML_AGX_FENCE_WAIT_MS) if the peer is merely slow",
             bits);
    else
        fail(c, seq, "GPU read a stale receive slot (check mode header)", EIO, "gpu_fail=0x%x", bits);
    return true;
}

struct Stripe {
    uint32_t begin; // byte offset within the logical tensor chunk
    uint32_t bytes;
    uint32_t off;   // frame-aligned offset in a registered slot
};

Stripe stripe(const Direct *c, const Item &it, unsigned lane)
{
    if (!c->plan.mesh) return {0, it.bytes, 0};
    const uint32_t count = it.bytes / it.unit;
    const uint32_t begin = c->plan.boundary(count, lane) * it.unit;
    const uint32_t end = c->plan.boundary(count, lane + 1) * it.unit;
    return {begin, end - begin, lane * c->lane_stride};
}

bool exchange(Direct *c, const Item &it, const Item *next, tb_xdma_xreg *totals)
{
    tb_xdma_xreg transfers[3]{};
    auto send = [&](unsigned lane) -> int {
        const Stripe part = stripe(c, it, lane);
        if (!part.bytes) return 0;
        const Cable &link = c->cable[c->plan.cable(it.route, lane)];
        auto &x = transfers[lane];
        x.tx_id = x.rx_id = link.reg_id;
        x.tx_off = c->tx_off(it.seq) + part.off;
        x.rx_off = c->rx_off(it.seq) + part.off;
        x.len = c->data_off + part.bytes;
        x.timeout_ms = c->p.xchg_timeout_ms;
        if (next) {
            // The next round rotates stripes. Pre-post the target served by
            // this same controller, even when its stripe number changes.
            const unsigned dest = c->plan.mesh ? (lane + it.route + 3 - next->route) % 3 : 0;
            const Stripe target = stripe(c, *next, dest);
            if (target.bytes) {
                x.next_rx_id = link.reg_id;
                x.next_rx_off = c->rx_off(next->seq) + target.off;
                x.next_len = c->data_off + target.bytes;
            }
        }
        if (c->p.check) {
            auto *h = (uint32_t *)(c->ring + x.tx_off);
            h[BD_H_MAGIC] = BD_HEADER_MAGIC;
            h[BD_H_SEQ] = it.wire_tag;
            h[BD_H_LEN] = part.bytes;
        }
        return xioctl(link.fd, TB_XDMA_IOCTL_EXCHANGE_REG, &x);
    };
    // The worker barrier also keeps the buffers pinned until all outstanding
    // ioctls have returned, including when one of them fails.
    int rc = c->plan.mesh ? c->plan.mesh->run(send) : send(0);
    if (rc) {
        fail(c, it.seq, "exchange (TB_XDMA_IOCTL_EXCHANGE_REG)", -rc,
             "len=%u %s; the peer's view is unknown: ETIMEDOUT means it never arrived, EPROTO/EIO a different "
             "length or a damaged frame", it.bytes, it.gpu ? "GPU path" : "host path");
        return false;
    }
    *totals = {};
    for (unsigned lane = 0; lane < c->plan.lanes(); ++lane) {
        const auto &x = transfers[lane];
        if (!x.len) continue;
        if (c->stats && c->plan.mesh)
            c->cable[c->plan.cable(it.route, lane)].payload += x.len - c->data_off;
        totals->rx_direct += x.rx_direct;
        totals->rx_copied += x.rx_copied;
        if (c->p.check) {
            const auto *h = (const uint32_t *)(c->ring + x.rx_off);
            if (h[BD_H_MAGIC] != BD_HEADER_MAGIC || h[BD_H_SEQ] != it.wire_tag || h[BD_H_LEN] != x.len - c->data_off) {
                fail(c, it.seq, "check header mismatch (the ranks are out of step)", EPROTO,
                     "stripe=%u sent tag=%u len=%u; peer sent magic=0x%08x tag=%u len=%u",
                     lane, it.wire_tag, x.len - c->data_off, h[BD_H_MAGIC], h[BD_H_SEQ], h[BD_H_LEN]);
                return false;
            }
        }
    }
    return true;
}

// c->mu held. The first reduction whose mark is enqueued but not submitted.
uint64_t first_open(Direct *c)
{
    const uint64_t sent = ba_submitted(c->backend);
    while (!c->open_marks.empty() && c->open_marks.front().packet < sent)
        c->open_marks.pop_front();
    return c->open_marks.empty() ? UINT64_MAX : c->open_marks.front().ordinal;
}

// Chained submission, comm thread, while it waits for the mark of the oldest
// unfinished reduction. Submit the open job when that mark is in it, or when
// the GPU will run dry behind that mark.
//
// The first case is what keeps two ranks from waiting for each other. The
// caller cuts only now and then, and it may have no reason to come back: an
// rpc-server whose tensors nobody reads never synchronizes, while the peer
// cannot complete this exchange, nor anything queued behind it, without the
// mark. Only this thread knows that somebody waits, so it submits.
//
// It must not wait for the device lock: the holder may be draining the GPU,
// which can take until this thread has rung a doorbell. It need not, either.
// A holder that waits for the GPU waits for submitted jobs; those precede the
// open mark in the queue, so all their waits are for exchanges already done.
// It finishes without this thread and the next try succeeds.
bool feed(Direct *c)
{
    {
        std::lock_guard<std::mutex> lock(c->mu);
        if (first_open(c) > c->done + 1)
            return true;
    }
    const int rc = ba_try_cut(c->backend);
    if (rc > 0) {
        std::lock_guard<std::mutex> lock(c->mu);
        ++c->n.flushes;
    }
    return rc >= 0;
}

// Wait for the sign that the copy of this reduction has run, then for the slot itself. The sign is the mark
// (comm_mark or comm_copy_mark), which can reach memory before the last lines of the copy. Markless, it is the
// first word of the slot; the other words are waited for in the same way, and no slot is sent before every
// word is there.
bool wait_slot(Direct *c, const Item &it, uint64_t *t_mark, bool *late)
{
    const uint32_t tag = tag_of(it.seq);
    const uint64_t t0 = now_ns();
    // Markless: every stripe has a copy of its own, in this order, so the first word of the first is first.
    const uint32_t *first_word = nullptr;
    for (unsigned lane = 0; c->markless && lane < c->plan.lanes() && !first_word; ++lane) {
        const Stripe part = stripe(c, it, lane);
        if (part.bytes)
            first_word = (const uint32_t *)(c->ring + c->tx_off(it.seq) + part.off + c->data_off);
    }
    for (;;) {
        if (c->chain && !feed(c)) {
            fail(c, it.seq, "submission of an open mark refused by the backend", EIO, nullptr);
            return false;
        }
        for (int spin = 0; spin < 1024; ++spin) {
            if (c->markless ? !first_word || rd(first_word) != BD_EMPTY
                            : (int32_t)(rd(c->ctrl + BD_C_OUT_SEQ) - tag) >= 0)
                goto marked;
            relax();
        }
        if (c->err.load())
            return false;
        // Markless: a GPU that gave up a wait writes no slot from then on (comm_copy), and there is no mark
        // to show that its queue went on. The failure word shows it.
        if (c->markless && gpu_failed(c))
            return false;
        {
            std::lock_guard<std::mutex> lock(c->mu);
            if (c->stop)
                return false;
        }
        const uint64_t waited = now_ns() - t0;
        if (waited > (uint64_t)c->p.mark_timeout_ms * 1000000ull) {
            if (c->markless)
                fail(c, it.seq, "slot timeout (the GPU never ran comm_copy for this reduction)", ETIMEDOUT,
                     "waited %u ms", c->p.mark_timeout_ms);
            else
                fail(c, it.seq, "mark timeout (the GPU never ran comm_mark for this reduction)", ETIMEDOUT,
                     "waited %u ms", c->p.mark_timeout_ms);
            return false;
        }
        // The GPU is computing a layer: stay on the core for the first
        // millisecond, then let others run between looks.
        if (waited > 1000000ull)
            sched_yield();
    }
marked:
    *t_mark = now_ns();
    // A wait that gave up earlier already made this run invalid, and
    // comm_copy has left the slot alone since.
    if (gpu_failed(c))
        return false;
    for (unsigned lane = 0; lane < c->plan.lanes(); ++lane) {
        const Stripe part = stripe(c, it, lane);
        const uint32_t *slot = (const uint32_t *)(c->ring + c->tx_off(it.seq) + part.off + c->data_off);
        const size_t words = part.bytes / 4;
        size_t i = 0;
        if (!c->fast_scan) {
            // The usual case: every word is there at the first look (comm_fast.h). Otherwise word by word
            // from the start of the slot.
            if (ba_none_equal(slot, words, BD_EMPTY))
                continue;
            *late = true;
        }
        for (;;) {
            // fast_scan: sixteen words a step, and on from the word that was still empty, so that every word
            // is looked at once however far the copy has got.
            i = ba_first_empty(slot, i, words, BD_EMPTY, c->fast_scan);
            if (i == words)
                break;
            // Counted as late after a mark. Markless the host follows the copy as it lands, and this counts
            // the slots it had to wait for.
            *late = true;
            if (c->err.load())
                return false;
            if (now_ns() - *t_mark > (uint64_t)c->p.land_timeout_ms * 1000000ull) {
                fail(c, it.seq, c->markless ? "transmit slot incomplete after its first word" : "transmit slot incomplete after comm_mark",
                     ETIMEDOUT, "word %zu of %zu still empty after %u ms", i, words, c->p.land_timeout_ms);
                return false;
            }
            relax();
        }
    }
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    return true;
}

void comm_thread(Direct *c)
{
    for (;;) {
        Item it{}, next{};
        bool have_next = false, named;
        {
            std::unique_lock<std::mutex> lock(c->mu);
            c->cv_work.wait(lock, [&] { return c->stop || c->err.load() || !c->q.empty(); });
            if (c->stop || c->err.load())
                return;
            it = c->q.front();
            named = c->named;
        }
        uint64_t t_mark = now_ns(), t_landed = 0;
        bool late = false;
        if (it.gpu) {
            if (!wait_slot(c, it, &t_mark, &late))
                return;
            if (c->stats) {
                t_landed = now_ns();
                c->burst_pos = c->t_bell ? c->burst_pos + 1 : 0;
                std::lock_guard<std::mutex> lock(c->mu);
                if (c->t_bell && t_mark > c->t_bell) {
                    c->t_chain.add(t_mark - c->t_bell);
                    c->t_chain_pos[c->burst_pos & 1].add(t_mark - c->t_bell);
                } else if (!c->t_bell && c->t_prev_freed && t_mark > c->t_prev_freed) {
                    c->t_turn.add(t_mark - c->t_prev_freed);
                }
            }
        }
        c->t_bell = 0;
        {
            // Name the following receive target when it is already known. A
            // named target cannot be withdrawn; the queue is in order and
            // nothing leaves it except through here, so the next call uses it.
            std::lock_guard<std::mutex> lock(c->mu);
            // Never let one controller pre-post a slot for the other.
            if (c->q.size() > 1 && (c->plan.mesh || c->q[1].route == it.route)) {
                next = c->q[1];
                have_next = true;
            }
        }
        // Test knob, GGML_AGX_COMM_STALL="<ordinal>,<ms>": sleep before the
        // exchange of that reduction, once. The peer then waits on this rank
        // with both hosts alive, which is what a slow peer looks like.
        if (c->stall_ms && it.seq == c->seq_of(c->stall_at)) {
            fprintf(stderr, "[ggml-agx comm direct] rank %d: test stall of %u ms before the exchange of seq=%" PRIu64 "\n",
                    c->rank, c->stall_ms, it.seq);
            usleep((useconds_t)c->stall_ms * 1000);
            c->stall_ms = 0;
        }
        tb_xdma_xreg x;
        const uint64_t t_start = now_ns();
        if (!exchange(c, it, have_next ? &next : nullptr, &x))
            return;
        const uint64_t t_end = now_ns();
        uint64_t t_belled = t_end;
        if (it.gpu) {
            uint32_t *b = c->bell(it.seq);
            for (uint32_t k = 0; k < BD_BELL_LINES; ++k)
                wr(b + k * (BD_BELL_STRIDE / 4), tag_of(it.seq));
            __atomic_thread_fence(__ATOMIC_SEQ_CST);
            t_belled = now_ns();
            // A failure elsewhere may have released the waiters while this
            // set was being written with an older tag.
            if (c->err.load()) {
                uint64_t handed;
                {
                    std::lock_guard<std::mutex> lock(c->mu);
                    handed = c->handed;
                }
                release_waiters(c, handed);
                return;
            }
        }
        // The slot is free again: with at least two slots nothing writes it
        // before this thread has completed the following exchange, and a
        // GPU that gave up a wait writes no slot at all (comm_copy).
        for (unsigned lane = 0; lane < c->plan.lanes(); ++lane) {
            const Stripe part = stripe(c, it, lane);
            auto *tx = (uint32_t *)(c->ring + c->tx_off(it.seq) + part.off + c->data_off);
            std::fill_n(tx, (part.bytes + 3) / 4, (uint32_t)BD_EMPTY);
        }
        const uint64_t t_freed = now_ns();
        if (it.gpu && have_next && next.gpu)
            c->t_bell = t_freed;
        if (c->stats > 1 && c->trace.size() < kTraceCap)
            c->trace.push_back({it.seq, t_mark, t_start, t_end, t_belled, t_freed, (uint32_t)it.bytes, it.gpu ? 1u : 0u});
        if (c->stats && it.gpu) {
            if (!c->t_first)
                c->t_first = t_mark;
            const Direct::Slow e = {it.seq, t_mark - c->t_first, t_end - t_mark, t_start - t_mark, t_end - t_start,
                                    c->t_prev_freed ? t_mark - c->t_prev_freed : 0, (uint32_t)it.bytes};
            std::lock_guard<std::mutex> lock(c->slow_mu);
            unsigned b = 0;
            for (uint64_t us = e.wait / 1000; us && b < 27; us >>= 1)
                ++b;
            ++c->wait_hist[b];
            if (c->slow.size() < kSlowKeep) {
                c->slow.push_back(e);
            } else {
                auto m = std::min_element(c->slow.begin(), c->slow.end(),
                                          [](const Direct::Slow &x, const Direct::Slow &y) { return x.wait < y.wait; });
                if (m->wait < e.wait)
                    *m = e;
            }
        }
        c->t_prev_freed = t_freed;
        const uint32_t spins = rd(c->ctrl + BD_C_SPINS);
        {
            std::lock_guard<std::mutex> lock(c->mu);
            c->q.pop_front();
            ++c->done;
            c->named = have_next;
            ++c->n.exchanges;
            ++(it.gpu ? c->n.gpu : c->n.host_chunks);
            c->n.rx_direct += x.rx_direct;
            c->n.rx_copied += x.rx_copied;
            c->n.named += named;
            c->n.late += late;
            c->n.max_spins = std::max(c->n.max_spins, spins);
            if (c->stats) {
                c->t_ready.add(t_start - t_mark);
                c->t_xchg.add(t_end - t_start);
                if (it.gpu) {
                    c->t_scan.add(t_landed - t_mark);
                    c->t_ring.add(t_belled - t_end);
                    c->t_refill.add(t_freed - t_belled);
                    unsigned b = spins ? 1 : 0;
                    while (b && b < 8 && (1u << (b - 1)) < spins)
                        ++b;
                    ++c->spin_hist[b];
                }
            }
        }
        c->cv_done.notify_all();
    }
}

// Wait until the comm thread has completed `target` items. False on failure.
bool wait_done(Direct *c, uint64_t target, uint32_t timeout_ms, const char *what)
{
    std::unique_lock<std::mutex> lock(c->mu);
    bool ok = c->cv_done.wait_for(lock, std::chrono::milliseconds(timeout_ms),
                                  [&] { return c->err.load() || c->stop || c->done >= target; });
    if (c->err.load())
        return false;
    if (c->done >= target)
        return true;
    if (c->stop)
        return false; // shutting down with work left: nothing to report
    if (!ok) {
        const uint64_t seq = c->seq_of(c->done);
        lock.unlock();
        fail(c, seq, what, ETIMEDOUT, "waited %u ms for %" PRIu64 " exchanges", timeout_ms, target);
        return false;
    }
    return true;
}

// Runs under the backend lock after its GPU queue has drained. Must not call
// the backend. Every comm_mark queued so far has run, so only the exchanges
// in flight are still to come.
bool completion_check(void *arg)
{
    auto *c = static_cast<Direct *>(arg);
    if (c->err.load() || gpu_failed(c))
        return false;
    if (!wait_done(c, c->sync_target.load(), c->p.xchg_timeout_ms + c->p.land_timeout_ms + 1000,
                   "host comm thread still behind after the GPU queue drained"))
        return false;
    return !gpu_failed(c);
}

size_t elem_size(ggml_type type)
{
    switch (type) {
    case GGML_TYPE_F32:
        return 4;
    case GGML_TYPE_F16:
    case GGML_TYPE_BF16:
        return 2;
    default:
        return 0;
    }
}

// Element e of a tensor, in ggml's index order, for views with strides.
inline uint8_t *elem(const ggml_tensor *t, size_t e)
{
    uint8_t *p = (uint8_t *)t->data;
    for (int d = 0; d < 4; ++d) {
        const size_t n = (size_t)t->ne[d];
        p += (e % n) * t->nb[d];
        e /= n;
    }
    return p;
}

// 16-bit wire for large FP32 reductions. f16 saturates at the largest finite half; the caller counts such chunks.
static inline uint16_t wire16(float v, uint32_t kind)
{
    if (kind == 2)
        return tbx_f32_to_bf16(v);
    const float lim = 65504.0f;
    const _Float16 h = (_Float16)(v > lim ? lim : v < -lim ? -lim : v); // NaN passes through
    uint16_t u;
    memcpy(&u, &h, 2);
    return u;
}
static inline float unwire16(uint16_t u, uint32_t kind)
{
    if (kind == 2)
        return tbx_bf16_to_f32(u);
    _Float16 h;
    memcpy(&h, &u, 2);
    return (float)h;
}

// f16 wire, whole chunks. Returns whether any value was beyond the largest finite half.
static bool pack_f16(uint16_t *w, const float *f, size_t n)
{
    size_t e = 0;
    float peak = 0.0f;
#if defined(__aarch64__)
    const float32x4_t lim = vdupq_n_f32(65504.0f), nlim = vdupq_n_f32(-65504.0f);
    float32x4_t pk = vdupq_n_f32(0.0f);
    for (; e + 4 <= n; e += 4) {
        const float32x4_t v = vld1q_f32(f + e);
        pk = vmaxnmq_f32(pk, vabsq_f32(v));
        vst1_u16(w + e, vreinterpret_u16_f16(vcvt_f16_f32(vmaxq_f32(vminq_f32(v, lim), nlim))));
    }
    peak = vmaxvq_f32(pk);
#endif
    for (; e < n; ++e) {
        w[e] = wire16(f[e], 1);
        const float a = f[e] < 0 ? -f[e] : f[e];
        peak = a > peak ? a : peak;
    }
    return peak > 65504.0f;
}
// f[e] = f16(f[e]) + rx[e], both widened to FP32.
static void sum_f16_wire(float *f, const uint16_t *r, size_t n)
{
    size_t e = 0;
#if defined(__aarch64__)
    const float32x4_t lim = vdupq_n_f32(65504.0f), nlim = vdupq_n_f32(-65504.0f);
    for (; e + 4 <= n; e += 4) {
        const float16x4_t own = vcvt_f16_f32(vmaxq_f32(vminq_f32(vld1q_f32(f + e), lim), nlim));
        vst1q_f32(f + e, vaddq_f32(vcvt_f32_f16(own), vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(r + e)))));
    }
#endif
    for (; e < n; ++e)
        f[e] = unwire16(wire16(f[e], 1), 1) + unwire16(r[e], 1);
}

// Called under api_mu. Distinct edges use distinct tags even when their
// counters happen to coincide and the local receive slot is recycled.
uint32_t next_tag(Direct *c, unsigned link, uint64_t seq)
{
    if (!c->plan.count || c->plan.mesh)
        return tag_of(seq);
    return c->cable[link].sent++ * c->plan.world + c->plan.edge[link] + 1;
}

// Host-staged reduction through the registered slots. The comm thread has
// nothing queued and the GPU is idle on entry. Up to `window` chunks are on
// the way at once, so that each exchange can name the next receive target.
bool host_reduce(Direct *c, ggml_tensor *t, size_t esize, unsigned link, bool zero)
{
    const size_t count = (size_t)ggml_nelements(t);
    // A tensor at an address that is not a multiple of its element size is
    // bounced through an aligned copy, as a strided one is.
    const bool dense = ggml_is_contiguously_allocated(t) && ((uintptr_t)t->data % esize) == 0;
    // Only tensors that exceed a slot: a small FP32 tensor that is here for its layout stays exact.
    const uint32_t w16 = t->type == GGML_TYPE_F32 && count * esize > c->cap ? c->p.large_wire : 0;
    const size_t wsize = w16 ? 2 : esize; // bytes per element on the wire
    const size_t per = c->cap / wsize;
    const size_t chunks = (count + per - 1) / per;
    const size_t window = std::min<size_t>(3, c->p.ring_slots - 1);
    const uint32_t wait_ms = c->p.xchg_timeout_ms + 1000;
    uint64_t first_ordinal = 0;
    std::vector<uint8_t> own;
    if (!dense)
        own.resize(std::min(count, per) * esize);

    // Inactive inputs and broadcast recipients contribute zeros.
    if (zero) {
        if (dense)
            memset(t->data, 0, count * esize);
        else
            for (size_t e = 0; e < count; ++e)
                memset(elem(t, e), 0, esize);
    }
    auto consume = [&](size_t j) {
        if (!wait_done(c, first_ordinal + j + 1, wait_ms, "host-path exchange did not complete"))
            return false;
        const size_t at = j * per, n = std::min(per, count - at);
        const uint8_t *rx = c->ring + c->rx_off(c->seq_of(first_ordinal + j)) + c->data_off;
        uint8_t *dst = dense ? (uint8_t *)t->data + at * esize : own.data();
        if (!dense)
            for (size_t e = 0; e < n; ++e)
                memcpy(dst + e * esize, elem(t, at + e), esize);
        if (w16) {
            // own and peer contributions both rounded to the wire format, so the two ranks add the same pair
            float *f = (float *)dst;
            const uint16_t *r = (const uint16_t *)rx;
            if (w16 == 1)
                sum_f16_wire(f, r, n);
            else
                for (size_t e = 0; e < n; ++e)
                    f[e] = unwire16(wire16(f[e], w16), w16) + unwire16(r[e], w16);
        } else {
            const Item it{0, link, 0, (uint32_t)(n * esize), (uint32_t)esize, false};
            for (unsigned lane = 0; lane < c->plan.lanes(); ++lane) {
                const Stripe part = stripe(c, it, lane);
                auto *d = dst + part.begin;
                const auto *r = rx + part.off;
                const size_t elems = part.bytes / esize;
                if (t->type == GGML_TYPE_F32)
                    tbx_sum_f32((float *)d, (float *)d, (const float *)r, elems);
                else if (t->type == GGML_TYPE_F16)
                    tbx_sum_f16((_Float16 *)d, (_Float16 *)d, (const _Float16 *)r, elems);
                else
                    tbx_sum_bf16((uint16_t *)d, (uint16_t *)d, (const uint16_t *)r, elems);
            }
        }
        if (!dense)
            for (size_t e = 0; e < n; ++e)
                memcpy(elem(t, at + e), dst + e * esize, esize);
        return true;
    };
    size_t consumed = 0;
    for (size_t j = 0; j < chunks; ++j) {
        while (j - consumed >= window)
            if (!consume(consumed++))
                return false;
        const size_t at = j * per, n = std::min(per, count - at);
        uint64_t ordinal;
        {
            // Only this thread hands items while it holds api_mu.
            std::lock_guard<std::mutex> lock(c->mu);
            ordinal = c->handed;
        }
        if (!j)
            first_ordinal = ordinal;
        const uint64_t seq = c->seq_of(ordinal);
        // The comm thread released this slot at least `ring - window`
        // exchanges ago; nothing else touches it until the item is handed.
        uint8_t *tx = c->ring + c->tx_off(seq) + c->data_off;
        Item it{seq, link, next_tag(c, link, seq), (uint32_t)(n * wsize), (uint32_t)wsize, false};
        if (w16) {
            uint16_t *w = (uint16_t *)tx;
            if (w16 == 1 && dense) {
                c->large16_clamped += pack_f16(w, (const float *)t->data + at, n);
            } else {
                float peak = 0.0f;
                for (size_t e = 0; e < n; ++e) {
                    float v;
                    memcpy(&v, dense ? (const uint8_t *)t->data + (at + e) * 4 : elem(t, at + e), 4);
                    w[e] = wire16(v, w16);
                    const float a = v < 0 ? -v : v;
                    peak = a > peak ? a : peak;
                }
                c->large16_clamped += w16 == 1 && peak > 65504.0f;
            }
            ++c->large16_chunks;
        } else {
            for (unsigned lane = 0; lane < c->plan.lanes(); ++lane) {
                const Stripe part = stripe(c, it, lane);
                const size_t start = at + part.begin / esize;
                if (dense)
                    memcpy(tx + part.off, (const uint8_t *)t->data + start * esize, part.bytes);
                else
                    for (size_t e = 0; e < part.bytes / esize; ++e)
                        memcpy(tx + part.off + e * esize, elem(t, start + e), esize);
            }
        }
        {
            std::lock_guard<std::mutex> lock(c->mu);
            if (c->err.load())
                return false;
            c->q.push_back(it);
            ++c->handed;
        }
        c->cv_work.notify_one();
    }
    while (consumed < chunks)
        if (!consume(consumed++))
            return false;
    return true;
}

bool reduce_step(Direct *c, ggml_tensor *t, unsigned link, bool zero)
{
    const size_t nbytes = ggml_nbytes(t);
    if (!nbytes)
        return true; // stock rpc-server skips these too: no sequence number
    if (c->err.load() || gpu_failed(c))
        return false;
    const size_t esize = elem_size(t->type);
    if (!esize || !t->data) {
        fprintf(stderr, "[ggml-agx comm direct] rank %d cannot reduce a %s tensor\n", c->rank,
                ggml_type_name(t->type));
        return false;
    }
    const size_t count = (size_t)ggml_nelements(t);
    ba_mapping map{};
    const bool direct = t->type == GGML_TYPE_F32 && ggml_is_contiguously_allocated(t) && nbytes == count * 4 &&
                        nbytes <= c->cap && ba_tensor_mapping(t, &map) && map.cpu_base &&
                        map.offset <= map.size && nbytes <= map.size - map.offset &&
                        (const uint8_t *)t->data == (const uint8_t *)map.cpu_base + map.offset &&
                        // The kernels use 32-bit loads and stores on every binding.
                        ((map.gpu_base + map.offset) & 3) == 0;
    if (!direct) {
        // Chained: the marks of the queued reductions may still be open.
        if (c->chain && !ba_cut(c->backend)) {
            fail(c, c->seq_of(c->handed), "cut before a host-path reduction refused by the backend", EIO, nullptr);
            return false;
        }
        // Let the queued reductions finish, then take the GPU out of the way.
        uint64_t handed;
        {
            std::lock_guard<std::mutex> lock(c->mu);
            handed = c->handed;
        }
        if (!wait_done(c, handed, c->p.mark_timeout_ms + c->p.xchg_timeout_ms + c->p.land_timeout_ms + 1000,
                       "queued reductions did not finish before a host-path reduction"))
            return false;
        if (!ba_synchronize(c->backend)) {
            fail(c, c->seq_of(handed), "backend synchronize before a host-path reduction", EIO, nullptr);
            return false;
        }
        static const bool measure = getenv("GGML_AGX_PREFILL_REDUCE") != nullptr;
        const uint64_t h0 = now_ns();
        const bool ok = host_reduce(c, t, esize, link, zero);
        const uint64_t h1 = now_ns();
        c->host_ns += h1 - h0;
        if (measure)
            fprintf(stderr, "PP_REDUCE %" PRIu64 " %zu %.3f\n", h0, nbytes, (h1 - h0) / 1e3);
        return ok;
    }

    uint64_t ordinal;
    Item it{};
    {
        std::lock_guard<std::mutex> lock(c->mu);
        if (c->err.load())
            return false;
        ordinal = c->handed++;
        it = {c->seq_of(ordinal), link, next_tag(c, link, c->seq_of(ordinal)), (uint32_t)nbytes, 4, true};
        c->q.push_back(it);
    }
    // The comm thread owns the exchange from here. It must: an enqueue below
    // can block inside the backend until older jobs retire, and those jobs
    // wait for doorbells only that thread rings. No lock it needs is held.
    c->cv_work.notify_one();

    const uint64_t seq = c->seq_of(ordinal);
    const uint32_t flags = (zero ? BD_FLAG_ZERO : 0) |
                           (c->p.check ? BD_FLAG_CHECK : 0);
    const uint64_t tensor = map.gpu_base + map.offset;
    ba_args a[4] = {}, b[4] = {};
    const char *first[4]{}, *second[4]{};
    auto common = [&](ba_args &x, uint32_t groups) {
        x.push[BD_P_COUNT] = (uint32_t)count;
        x.push[BD_P_FLAGS] = flags;
        x.push[BD_P_SEQ] = tag_of(seq);
        x.push[BD_P_LINES] = c->p.wait_lines;
        for (int i = 0; i < 4; ++i)
            x.push[BD_P_PAUSE + i] = c->p.wait_pause[i];
        x.groups[0] = groups;
        x.groups[1] = x.groups[2] = 1;
    };
    common(b[0], 1);
    second[0] = c->wait_kernel;
    b[0].push[BD_P_FINE] = c->fine[0];
    b[0].push[BD_P_FINE + 1] = c->fine[1];
    b[0].buffers[0] = c->gpu(c->ctrl_off);
    b[0].buffers[1] = c->gpu(c->bell_off(seq));
    unsigned parts = 0;
    for (unsigned lane = 0; lane < c->plan.lanes(); ++lane) {
        const Stripe part = stripe(c, it, lane);
        if (!part.bytes) continue;
        auto &copy = a[parts];
        auto &add = b[parts + 1];
        first[parts] = c->p.coherent_data ? "comm_copy_c" : "comm_copy";
        second[parts + 1] = c->p.coherent_data ? "comm_add_c" : "comm_add";
        const uint32_t elems = part.bytes / 4;
        common(copy, (elems + 31) / 32);
        common(add, (elems + 31) / 32);
        copy.push[BD_P_COUNT] = add.push[BD_P_COUNT] = elems;
        copy.buffers[0] = add.buffers[1] = tensor + part.begin;
        copy.buffers[1] = c->gpu(c->tx_off(seq) + part.off + c->data_off);
        copy.buffers[2] = add.buffers[2] = c->gpu(c->ctrl_off);
        add.push[BD_P_SEQ] = it.wire_tag;
        add.buffers[0] = c->gpu(c->rx_off(seq) + part.off + c->data_off);
        add.buffers[3] = c->gpu(c->rx_off(seq) + part.off);
        ++parts;
    }
    // The mark: a launch of its own, or stored by the last copy (its control page is binding 2 already).
    // Markless: the copies are all of it, and the slot they fill is the mark.
    unsigned n_first = parts + 1;
    if (c->markless) {
        n_first = parts;
    } else if (c->copy_mark_kernel && parts) {
        first[parts - 1] = c->copy_mark_kernel;
        n_first = parts;
    } else {
        common(a[parts], 1);
        a[parts].buffers[0] = c->gpu(c->ctrl_off);
        first[parts] = "comm_mark";
    }
    if (c->solo) {
        // The eviction experiment: all kernels in one submission of their own.
        // comm_mark's coherent store must reach the host while comm_wait
        // spins later in the same job; if it does not, the wait limit ends it.
        ba_args ev{};
        common(ev, (c->evict_lines + 31) / 32);
        ev.push[BD_P_COUNT] = c->evict_lines;
        ev.buffers[0] = c->evict_gpu;
        ev.buffers[1] = c->gpu(c->ctrl_off);
        const bool evict = c->evict_lines != 0;
        const char *all[9]{};
        ba_args ops[9]{};
        unsigned used = 0;
        for (unsigned i = 0; i < n_first; ++i) {
            all[used] = first[i];
            ops[used++] = a[i];
        }
        if (evict) {
            all[used] = c->evict_write ? "comm_evict_w" : "comm_evict_r";
            ops[used++] = ev;
        }
        for (unsigned i = 0; i <= parts; ++i) {
            all[used] = second[i];
            ops[used++] = b[i];
        }
        c->sync_target.store(ordinal + 1);
        if (!ba_enqueue_many(c->backend, all, ops, used)) {
            fail(c, seq, "enqueue of reduction kernels refused by the backend", EIO, nullptr);
            return false;
        }
        return true;
    }
    const uint64_t e0 = c->stats ? now_ns() : 0, e0c = c->stats ? thread_cpu_ns() : 0;
    uint64_t packet = 0;
    if (!ba_enqueue_many(c->backend, first, a, n_first, &packet)) {
        fail(c, seq, c->markless ? "enqueue of comm_copy refused by the backend" : "enqueue of comm_copy + comm_mark refused by the backend",
             EIO, nullptr);
        return false;
    }
    // Deferred: the host must see this mark before the GPU starts waiting, and
    // a store is not visible to it from inside a submission: submit here.
    bool cut = c->deferring;
    if (c->chain) {
        // Chained: go on collecting while the GPU has more than the oldest
        // unfinished reduction ahead of it. A job must not come back to a ring
        // slot or a doorbell set it has used: the GPU may still hold those
        // lines, and only the job boundary is known to drop them.
        std::lock_guard<std::mutex> lock(c->mu);
        c->open_marks.push_back({ordinal, packet});
        cut = first_open(c) <= c->done + 1 || c->open_marks.size() >= c->chain_marks;
    }
    const uint64_t k0 = c->stats ? now_ns() : 0, k0c = c->stats ? thread_cpu_ns() : 0;
    if (cut && !ba_cut(c->backend)) {
        fail(c, seq, c->markless ? "cut after comm_copy refused by the backend" : "cut after comm_copy + comm_mark refused by the backend",
             EIO, nullptr);
        return false;
    }
    const uint64_t e1 = c->stats ? now_ns() : 0, k1c = c->stats ? thread_cpu_ns() : 0;
    c->sync_target.store(ordinal + 1);
    if (!ba_enqueue_many(c->backend, second, b, parts + 1)) {
        fail(c, seq, "enqueue of comm_wait + comm_add refused by the backend", EIO, nullptr);
        return false;
    }
    if (c->stats) {
        const uint64_t e2 = now_ns();
        std::lock_guard<std::mutex> lock(c->mu);
        c->t_enq_mark.add(e1 - e0);
        c->t_enq_wait.add(e2 - e1);
        if (cut) {
            c->t_cut.add(e1 - k0);
            c->t_cut_cpu.add(k1c - k0c);
        }
        const uint64_t between_cpu = c->t_prev_call ? e0c - c->t_prev_call_cpu : 0;
        if (c->t_prev_call) {
            c->t_between.add(e0 - c->t_prev_call);
            c->t_between_cpu.add(between_cpu);
        }
        c->t_prev_call = e2;
        c->t_prev_call_cpu = thread_cpu_ns();
        if (c->stats > 1 && c->handed_log.size() < kTraceCap)
            c->handed_log.push_back({seq, e0, e1, e2, between_cpu});
    }
    return true;
}

// Chained submission rests on one property of the GPU: what a kernel stores is
// visible to the host after the barrier that follows it, while the job runs on,
// and a wait in the same job sees the host's answer. Try exactly that, before
// anything depends on it, with one job of a few copy, mark, wait rounds on
// private pages, with the kernels the reductions will use: a mark stored by the
// copy itself (GGML_AGX_COMM_FUSE_MARK) has to pass as well. The host rings only
// after it has seen the mark and the whole copy, so a job without a failed wait
// proves both directions. The waits are bounded to about half a second, well
// inside the driver's fence deadline.
//
// Markless, the rounds are copy and wait alone, as the reductions will be: the
// host then has to see the copy with nothing behind it but the wait that it
// ends, which is more than the test with a mark shows. The wait is the kernel
// the reductions will use, with a few of its lines fine when it is comm_wait_f.
// 1: passed. 0: this GPU does not do it. -1: the backend failed.
int chain_probe(Direct *c, bool markless)
{
    constexpr uint32_t words = BD_FRAME / 4, lines = 32;
    uint8_t *base = (uint8_t *)c->stage.cpu_base + c->probe_off;
    auto *ctrl = (uint32_t *)base;
    auto *src = (uint32_t *)(base + BD_FRAME);
    auto *bells = (uint32_t *)(base + BD_PAGE);
    auto *dst = (uint32_t *)(base + 2 * BD_PAGE);
    memset(base, 0, kProbeBytes);
    ctrl[BD_C_HOT] = 1;
    for (uint32_t i = 0; i < words; ++i)
        src[i] = 0x5a000000u + i;
    std::fill_n(dst, kProbeRounds * words, (uint32_t)BD_EMPTY);
    __atomic_thread_fence(__ATOMIC_SEQ_CST);

    const char *names[3 * kProbeRounds];
    ba_args args[3 * kProbeRounds] = {};
    const uint32_t pause[4] = {256, 1, 1u << 20, 0};
    size_t used = 0;
    for (uint32_t r = 0; r < kProbeRounds; ++r) {
        auto add = [&](const char *name, uint32_t groups, uint64_t b0, uint64_t b1, uint64_t b2) -> ba_args & {
            ba_args &a = args[used];
            names[used++] = name;
            a.push[BD_P_COUNT] = words;
            a.push[BD_P_SEQ] = r + 1;
            a.push[BD_P_LINES] = lines;
            memcpy(a.push + BD_P_PAUSE, pause, sizeof(pause));
            a.buffers[0] = b0;
            a.buffers[1] = b1;
            a.buffers[2] = b2;
            a.groups[0] = groups;
            a.groups[1] = a.groups[2] = 1;
            return a;
        };
        const uint64_t page = c->gpu(c->probe_off);
        // The copy that stores the mark is no part of a markless reduction, and so none of its test.
        const char *mark_in_copy = markless ? nullptr : c->copy_mark_kernel;
        add(mark_in_copy ? mark_in_copy : c->p.coherent_data ? "comm_copy_c" : "comm_copy", words / 32,
            page + BD_FRAME, page + 2 * BD_PAGE + r * BD_FRAME, page);
        if (!markless && !mark_in_copy)
            add("comm_mark", 1, page, 0, 0);
        ba_args &wait = add(c->wait_kernel, 1, page, page + BD_PAGE + r * lines * BD_BELL_STRIDE, 0);
        // Four fine lines leave the wait most of its half second.
        wait.push[BD_P_FINE] = c->fine[0] ? 4 : 0;
        wait.push[BD_P_FINE + 1] = c->fine[0] ? pause[0] : 0;
    }
    const uint64_t t0 = now_ns();
    if (!ba_enqueue_many(c->backend, names, args, used))
        return -1;
    uint32_t seen = 0;
    uint64_t first = 0;
    for (; seen < kProbeRounds; ++seen) {
        const uint32_t *slot = dst + seen * words;
        uint32_t i = 0;
        while (!markless && rd(ctrl + BD_C_OUT_SEQ) < seen + 1 && !rd(ctrl + BD_C_FAIL) && now_ns() - t0 < 1500000000ull)
            relax();
        while (i < words && !rd(ctrl + BD_C_FAIL) && now_ns() - t0 < 1500000000ull)
            if (rd(slot + i) == src[i])
                ++i;
        if (i < words)
            break;
        if (!seen)
            first = now_ns() - t0;
        for (uint32_t k = 0; k < lines; ++k)
            wr(bells + (seen * lines + k) * (BD_BELL_STRIDE / 4), seen + 1);
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
    }
    const uint64_t t1 = now_ns();
    const bool drained = ba_synchronize(c->backend);
    const bool ok = drained && seen == kProbeRounds && !rd(ctrl + BD_C_FAIL);
    char how[64] = "";
    if (markless || c->fine[0])
        snprintf(how, sizeof(how), " (%s, %s)", markless ? "no mark" : "with mark", c->wait_kernel);
    fprintf(stderr,
            "[ggml-agx comm direct] rank %d: chained submission test%s: %u of %u exchanges inside one GPU job, "
            "first after %.1f us, all after %.1f us, %s\n",
            c->rank, how, seen, kProbeRounds, first / 1e3, (t1 - t0) / 1e3, ok ? "passed" : "FAILED");
    return ok ? 1 : drained ? 0 : -1;
}

// Counters that live elsewhere while the reductions run.
void count_jobs(Direct *c)
{
    std::lock_guard<std::mutex> lock(c->mu);
    if (c->quiesced || c->jobs0 == UINT64_MAX)
        return;
    c->n.jobs = ba_submitted(c->backend) - c->jobs0;
    c->n.polled = rd(c->ctrl + BD_C_POLLED);
}

// Teardown is two steps because only the caller may close the link, and after
// a failed exchange the driver keeps its registration (UNREG: EBUSY) until the
// link is closed:
//   quiesce()  link still open: stop the comm thread, drain the GPU, drop the
//              completion check, print statistics, try UNREG;
//   release()  after the caller closed the link, or with the link open once
//              UNREG has succeeded: give the staging object back.
// Nothing touches the staging memory between the two.
void quiesce(Direct *c, bool link_open)
{
    if (c->thread_started) {
        // Let reductions already queued finish while the comm thread lives.
        bool synced = true;
        if (c->started && !c->err.load())
            synced = ba_synchronize(c->backend);
        if (!synced) {
            int none = 0;
            c->err.compare_exchange_strong(none, ETIMEDOUT);
        }
        if (!synced || c->err.load() || !c->started) {
            // The GPU did not drain cleanly (for example, a fence wait timed
            // out before the completion check ran) or an error is already
            // latched. Release every spinning comm_wait right away so it does
            // not stay stuck on the GPU while we wait for comm_thread.
            uint64_t handed;
            {
                std::lock_guard<std::mutex> lock(c->mu);
                c->stop = true;
                handed = c->handed;
            }
            if (c->bells)
                release_waiters(c, handed);
            c->cv_work.notify_all();
            c->cv_done.notify_all();
        }
        if (c->deferring) {
            if (c->chain)
                ba_chain(c->backend, false);
            if (!ba_defer(c->backend, false))
                fprintf(stderr, "[ggml-agx comm direct] rank %d: could not leave deferred submission\n", c->rank);
            c->deferring = false;
        }
        uint64_t handed;
        {
            std::lock_guard<std::mutex> lock(c->mu);
            c->stop = true;
            handed = c->handed;
        }
        c->cv_work.notify_all();
        c->cv_done.notify_all();
        c->thread.join();
        c->thread_started = false;
        // Anything still queued on the GPU must not wait for a ring now.
        if (c->bells)
            release_waiters(c, handed);
    }
    c->started = false;
    // The check must go before the staging object does. This drains the GPU.
    if (c->check_set) {
        if (!ba_set_completion_check(c->backend, nullptr, nullptr))
            fprintf(stderr, "[ggml-agx comm direct] rank %d: GPU queue did not drain cleanly at shutdown\n",
                    c->rank);
        c->check_set = false;
    }
    // The heartbeat goes on until the GPU has drained: a wait still queued
    // must not take this process for dead.
    if (c->beat_started) {
        c->beat_stop.store(true, std::memory_order_release);
        c->beat.join();
        c->beat_started = false;
    }
    // Only now: until the GPU has drained, a kernel may still wait for the
    // host, and a stop must be able to release it. The removal returns once no
    // signal handler can still be inside stop_release with this object.
    if (c->stop_hooked) {
        agx_stop_hook(stop_release, c, 0);
        c->stop_hooked = false;
    }
    count_jobs(c);
    if (c->stats) {
        // Markless the first word of the slot is what the host sees first, and the copy is still landing then.
        c->t_ready.print(c->markless ? "first slot word seen to exchange start" : "mark seen to exchange start", c->rank);
        c->t_xchg.print("exchange", c->rank);
        c->t_chain.print(c->markless ? "doorbell to next first slot word seen (next already queued)"
                                     : "doorbell to next mark seen (next already queued)",
                         c->rank);
        c->t_chain_pos[1].print(c->markless ? "doorbell to next first slot word seen, 2nd, 4th, ... reduction of a burst"
                                            : "doorbell to next mark seen, 2nd, 4th, ... reduction of a burst",
                                c->rank);
        c->t_chain_pos[0].print(c->markless ? "doorbell to next first slot word seen, 3rd, 5th, ... reduction of a burst"
                                            : "doorbell to next mark seen, 3rd, 5th, ... reduction of a burst",
                                c->rank);
        c->t_turn.print(c->markless ? "between bursts: slot refilled to next first slot word seen (nothing was queued)"
                                    : "between bursts: slot refilled to next mark seen (nothing was queued)",
                        c->rank);
        c->t_scan.print(c->markless ? "first slot word seen to whole slot seen" : "mark seen to whole slot seen", c->rank);
        c->t_ring.print("exchange done to doorbells written", c->rank);
        c->t_refill.print("doorbells written to slot refilled", c->rank);
        fprintf(stderr,
                "[ggml-agx comm direct] rank=%d doorbell lines comm_wait found not rung (0: rung before its first look), "
                "sampled after each exchange: 0:%" PRIu64
                " 1:%" PRIu64 " 2:%" PRIu64 " 3-4:%" PRIu64 " 5-8:%" PRIu64 " 9-16:%" PRIu64 " 17-32:%" PRIu64 " 33-64:%" PRIu64
                " more:%" PRIu64 "\n",
                c->rank, c->spin_hist[0], c->spin_hist[1], c->spin_hist[2], c->spin_hist[3], c->spin_hist[4],
                c->spin_hist[5], c->spin_hist[6], c->spin_hist[7], c->spin_hist[8]);
        c->t_enq_mark.print(c->markless ? "inside enqueue of copy" : "inside enqueue of copy+mark", c->rank);
        c->t_enq_wait.print("inside enqueue of wait+add", c->rank);
        c->t_cut.print("inside the cut alone, wall", c->rank);
        c->t_cut_cpu.print("inside the cut alone, thread CPU", c->rank);
        c->t_between.print("caller: end of one reduce call to start of the next, wall", c->rank);
        c->t_between_cpu.print("caller: end of one reduce call to start of the next, thread CPU", c->rank);
        print_slow(c);
        if (!c->trace.empty()) {
            // Microseconds since the first entry. enq_*: the caller's two
            // enqueue calls; mark: host saw comm_mark; xchg: the ioctl;
            // bell: doorbell lines written; freed: transmit slot refilled.
            const uint64_t z = c->trace[0].mark;
            // The base on CLOCK_MONOTONIC, to line this trace up with GGML_AGX_TIMELINE and with a client on the
            // same host; two ranks line up on the end of the same exchange.
            fprintf(stderr, "[ggml-agx comm direct] trace base rank=%d mono_ns=%" PRIu64 "\n", c->rank, z);
            auto us = [&](uint64_t t) { return ((double)t - (double)z) / 1e3; };
            size_t h = 0;
            for (const Direct::Trace &t : c->trace) {
                while (h < c->handed_log.size() && c->handed_log[h].seq < t.seq)
                    ++h;
                const bool have = h < c->handed_log.size() && c->handed_log[h].seq == t.seq;
                fprintf(stderr,
                        "[ggml-agx comm direct] trace rank=%d seq=%" PRIu64
                        " enq_start=%.1f enq_mid=%.1f enq_end=%.1f mark=%.1f xchg_start=%.1f xchg_end=%.1f "
                        "bell=%.1f freed=%.1f caller_cpu=%.1f gpu=%u bytes=%u\n",
                        c->rank, t.seq, have ? us(c->handed_log[h].e0) : 0.0, have ? us(c->handed_log[h].e1) : 0.0,
                        have ? us(c->handed_log[h].e2) : 0.0, us(t.mark), us(t.start), us(t.end), us(t.bell),
                        us(t.freed), have ? c->handed_log[h].cpu / 1e3 : 0.0, t.gpu, t.bytes);
            }
        }
        fprintf(stderr,
                "[ggml-agx comm direct] rank=%d exchanges=%" PRIu64 " gpu=%" PRIu64 " host_chunks=%" PRIu64
                " rx_direct_frames=%" PRIu64 " rx_copied_frames=%" PRIu64 " named_targets=%" PRIu64
                " late_slots=%" PRIu64 " max_wait_lines=%u/%u\n",
                c->rank, c->n.exchanges, c->n.gpu, c->n.host_chunks, c->n.rx_direct, c->n.rx_copied,
                c->n.named, c->n.late, c->n.max_spins, c->p.wait_lines);
        fprintf(stderr,
                "[ggml-agx comm direct] rank=%d submit=%s gpu_jobs=%" PRIu64 " (%.2f per GPU-path reduction) "
                "flushed_by_comm_thread=%" PRIu64 " wait=%s one_line_rings=%" PRIu64 "\n",
                c->rank, c->submit_mode, c->n.jobs, c->n.gpu ? (double)c->n.jobs / (double)c->n.gpu : 0.0,
                c->n.flushes, c->wait_kernel, c->n.polled);
        if (c->n.fast)
            fprintf(stderr,
                    "[ggml-agx comm direct] rank=%d fast chain: scan=%d markless=%d fine_wait_lines=%u fine_wait_idle=%u "
                    "pinned_cpus=%d%s\n",
                    c->rank, (int)c->fast_scan, (int)c->markless, c->fine[0], c->fine[1], c->pinned,
                    c->markless ? " (late_slots: slots still landing when their first word was seen)" : "");
        fprintf(stderr,
                "[ggml-agx comm direct] rank=%d host_path_ms=%.1f large_wire=%s chunks16=%" PRIu64 " clamped16=%" PRIu64 "\n",
                c->rank, c->host_ns / 1e6, c->p.large_wire == 1 ? "f16" : c->p.large_wire == 2 ? "bf16" : "f32",
                c->large16_chunks, c->large16_clamped);
        if (c->plan.mesh)
            for (unsigned i = 0; i < 3; ++i)
                fprintf(stderr, "[ggml-agx comm direct] rank=%d mesh link=%u sent_payload_bytes=%" PRIu64 "\n",
                        c->rank, i, c->cable[i].payload);
        c->stats = 0;
    }
    if (ba_timeline_flush)
        ba_timeline_flush();
    for (auto &link : c->cable) {
        if (!link.reg_id || !link_open)
            continue;
        uint32_t id = link.reg_id;
        int rc = xioctl(link.fd, TB_XDMA_IOCTL_UNREG, &id);
        if (!rc)
            link.reg_id = 0;
        else if (rc != -EBUSY)
            fprintf(stderr, "[ggml-agx comm direct] rank %d UNREG: %s\n", c->rank, strerror(-rc));
        // EBUSY: the registration lives until the caller closes the link.
    }
    c->quiesced = true;
}

void release(Direct *c)
{
    if (!c->quiesced) {
        // Out of contract. The link may be closed already: do not touch it.
        fprintf(stderr, "[ggml-agx comm direct] rank %d: freed without quiesce\n", c->rank);
        quiesce(c, false);
    }
    // The exported dma-buf descriptor was closed right after registration.
    if (c->staged && !ba_staging_free(c->backend, &c->stage))
        fprintf(stderr,
                "[ggml-agx comm direct] rank %d: the backend kept the staging buffer (GPU work still pending)\n",
                c->rank);
    delete c;
}

} // namespace

ba_direct_params ba_direct_default_params()
{
    ba_direct_params p{};
    p.slot_bytes = env_u32("GGML_AGX_COMM_SLOT_BYTES", TB_XDMA_XREG_MAX_BYTES);
    p.ring_slots = env_u32("GGML_AGX_COMM_RING", 5);
    p.bell_sets = env_u32("GGML_AGX_COMM_BELLS", 64);
    p.check = env_u32("GGML_AGX_COMM_CHECK", 0) ? 1 : 0;
    p.coherent_data = env_u32("GGML_AGX_COMM_COHERENT", 0) ? 1 : 0;
    p.one_submit = env_u32("GGML_AGX_COMM_ONE_SUBMIT", 0) ? 1 : 0;
    p.coherent_wait = env_u32("GGML_AGX_COMM_COHERENT_WAIT", 0) ? 1 : 0;
    p.defer = env_u32("GGML_AGX_COMM_DEFER", 0) ? 1 : 0;
    p.fuse_mark = env_u32("GGML_AGX_COMM_FUSE_MARK", 0) ? 1 : 0;
    p.wait_lines = env_u32("GGML_AGX_COMM_WAIT_LINES", BD_BELL_LINES);
    // Initial idle count, growth shift, maximum count, and heartbeat timeout
    // in idle iterations. A zero heartbeat timeout uses the whole wait budget.
    // The default cap (3<<18 = 786432) keeps both comm_wait_hb (~1.17 s @ 26.7 ns,
    // <= 1.53 s @ 35 ns) and comm_wait_f (~0.67 s @ 26.7 ns, <= 0.87 s @ 35 ns)
    // strictly inside agx.c's 2000 ms fence wait (and Aurora's compute watchdog),
    // with the dead-host heartbeat timeout (1<<24 ~= 0.45 s) strictly below both.
    const char *dead_env = getenv("GGML_AGX_COMM_DEAD_ITERS");
    const bool custom_dead = dead_env && *dead_env;
    const uint32_t pause[4] = {64, 3, 3u << 18, env_u32("GGML_AGX_COMM_DEAD_ITERS", 1u << 24)};
    memcpy(p.wait_pause, pause, sizeof(pause));
    p.beat_us = env_u32("GGML_AGX_COMM_BEAT_US", 10000);
    bool custom_pause = false;
    if (const char *v = getenv("GGML_AGX_COMM_WAIT_PAUSE")) {
        unsigned long long a = 0, b = 0, c = 0;
        if (sscanf(v, "%llu,%llu,%llu", &a, &b, &c) == 3 && a >= 1 && b <= 31 && c >= a) {
            const uint32_t set[4] = {
                (uint32_t)std::min<unsigned long long>(a, UINT32_MAX),
                (uint32_t)b,
                (uint32_t)std::min<unsigned long long>(c, UINT32_MAX),
                p.wait_pause[3],
            };
            memcpy(p.wait_pause, set, sizeof(set));
            custom_pause = true;
        }
    }
    if (!custom_pause)
        fit_wait_to_fence(p, fence_wait_ms(), custom_dead);
    p.xchg_timeout_ms = env_u32("GGML_AGX_COMM_XCHG_MS", 5000);
    p.mark_timeout_ms = env_u32("GGML_AGX_COMM_MARK_MS", 30000);
    p.land_timeout_ms = env_u32("GGML_AGX_COMM_LAND_MS", 2000);
    if (const char *v = getenv("GGML_AGX_COMM_LARGE_WIRE"))
        p.large_wire = !strcmp(v, "f16") ? 1 : !strcmp(v, "bf16") ? 2 : 0;
    // The fast chained mode: one switch for chained submission with every mechanism, and one for each.
    const uint32_t fast = env_u32("GGML_AGX_COMM_FAST_CHAIN", 0) ? 1 : 0;
    if (fast)
        p.one_submit = 1;
    p.fast_scan = env_u32("GGML_AGX_COMM_FAST_SCAN", fast) ? 1 : 0;
    p.fast_markless = env_u32("GGML_AGX_COMM_FAST_MARKLESS", fast) ? 1 : 0;
    p.fast_pin = env_u32("GGML_AGX_COMM_FAST_PIN", fast) ? 1 : 0;
    // 24 lines at the first idle count cover a usual exchange and leave the wait a third of its budget.
    const uint32_t fine[2] = {24, p.wait_pause[0]};
    unsigned long long lines = 0, idle = 0;
    const char *v = getenv("GGML_AGX_COMM_FAST_WAIT");
    if (v && sscanf(v, "%llu,%llu", &lines, &idle) == 2) {
        p.fast_wait[0] = (uint32_t)std::min<unsigned long long>(lines, UINT32_MAX);
        p.fast_wait[1] = (uint32_t)std::min<unsigned long long>(idle, UINT32_MAX);
    } else if (env_u32("GGML_AGX_COMM_FAST_WAIT", fast)) {
        memcpy(p.fast_wait, fine, sizeof(fine));
    }
    return p;
}

static bool register_cable(Direct *c, Cable &link, int xdma_fd)
{
    const uint64_t ring_bytes = c->ctrl_off;
    // Share the rings with the Thunderbolt controller. The tensors stay private.
    PrimeHandle prime = {c->stage.handle, (uint32_t)(O_CLOEXEC | O_RDWR), -1};
    int rc = xioctl(c->stage.drm_fd, kPrimeHandleToFd, &prime);
    if (rc || prime.fd < 0) {
        fprintf(stderr, "[ggml-agx comm direct] rank %d: dma-buf export failed: %s\n", c->rank, strerror(-rc));
        return false;
    }
    tb_xdma_reg reg = {(uint64_t)prime.fd, ring_bytes, TB_XDMA_REG_DMABUF, 0};
    rc = xioctl(xdma_fd, TB_XDMA_IOCTL_REG, &reg);
    close(prime.fd); // the registration holds the buffer
    if (rc || !reg.id) {
        fprintf(stderr, "[ggml-agx comm direct] rank %d: TB_XDMA_IOCTL_REG of %" PRIu64 " bytes failed: %s\n",
                c->rank, ring_bytes, strerror(-rc));
        return false;
    }
    link.fd = xdma_fd;
    link.reg_id = reg.id;
    return true;
}

void *ba_comm_direct_prepare_params(ggml_backend_t backend, int rank, int xdma_fd, const ba_direct_params *params)
{
    const ba_direct_params p = params ? *params : ba_direct_default_params();
    if (!backend || xdma_fd < 0 || !params_ok(p)) {
        char fine[48] = "";
        if (p.fast_wait[0])
            snprintf(fine, sizeof(fine), " fast_wait=%u,%u", p.fast_wait[0], p.fast_wait[1]);
        fprintf(stderr, "[ggml-agx comm direct] rank %d: invalid settings (slot=%u ring=%u bells=%u lines=%u%s)\n",
                rank, p.slot_bytes, p.ring_slots, p.bell_sets, p.wait_lines, fine);
        return nullptr;
    }
    auto *c = new Direct();
    c->backend = backend;
    c->rank = rank;
    c->p = p;
    c->data_off = p.check ? BD_FRAME : 0;
    c->cap = p.slot_bytes - c->data_off;
    const uint64_t ring_bytes = 2ull * p.ring_slots * p.slot_bytes;
    c->ctrl_off = ring_bytes;
    c->bells_off = ring_bytes + BD_PAGE;
    c->probe_off = c->bells_off + (uint64_t)p.bell_sets * BD_BELL_SET_BYTES;
    const size_t total = (size_t)c->probe_off + (p.one_submit ? kProbeBytes : 0);
    if (!ba_staging_alloc(backend, total, &c->stage) || !c->stage.cpu_base || c->stage.offset ||
        c->stage.size < total) {
        fprintf(stderr, "[ggml-agx comm direct] rank %d: no staging buffer of %zu bytes\n", rank, total);
        if (c->stage.cpu_base)
            c->staged = true;
        quiesce(c, true);
        release(c);
        return nullptr;
    }
    c->staged = true;
    c->ring = (uint8_t *)c->stage.cpu_base;
    c->ctrl = (uint32_t *)(c->ring + c->ctrl_off);
    c->bells = (uint32_t *)(c->ring + c->bells_off);

    memset(c->ring, 0, total);
    std::fill_n((uint32_t *)c->ring, (size_t)p.ring_slots * p.slot_bytes / 4, (uint32_t)BD_EMPTY);
    // Doorbells start half a turn away from every tag in use, so none has rung.
    // The mark is compared by order, so it starts just before the first tag:
    // half a turn away, every reduction after the first would read as marked.
    const uint32_t idle = tag_of(c->seq_of(0)) + 0x80000000u;
    c->ctrl[BD_C_OUT_SEQ] = tag_of(c->seq_of(0)) - 1;
    c->ctrl[BD_C_HOT] = 1;
    for (size_t i = 0; i < (size_t)p.bell_sets * BD_BELL_SET_BYTES / 4; ++i)
        c->bells[i] = idle;
    __atomic_thread_fence(__ATOMIC_SEQ_CST);

    if (!register_cable(c, c->cable[0], xdma_fd)) {
        quiesce(c, true);
        release(c);
        return nullptr;
    }
    return c;
}

uint64_t ba_direct_wait_budget(const ba_direct_params *p, bool fine)
{
    const uint32_t none[2] = {0, 0};
    return p && params_ok(*p) ? wait_budget(*p, fine ? p->fast_wait : none) : 0;
}

bool ba_comm_direct_counters(void *direct_ctx, ba_direct_counters *out)
{
    auto *c = static_cast<Direct *>(direct_ctx);
    if (!c || !out)
        return false;
    count_jobs(c);
    std::lock_guard<std::mutex> lock(c->mu);
    *out = c->n;
    return true;
}

extern "C" {

void *ba_comm_direct_prepare(ggml_backend_t backend, int rank, int xdma_fd, uint32_t *out_slot_bytes,
                             uint32_t *out_ring_slots)
{
    if (!out_slot_bytes || !out_ring_slots)
        return nullptr;
    void *ctx = ba_comm_direct_prepare_params(backend, rank, xdma_fd, nullptr);
    if (ctx) {
        *out_slot_bytes = static_cast<Direct *>(ctx)->p.slot_bytes;
        *out_ring_slots = static_cast<Direct *>(ctx)->p.ring_slots;
    }
    return ctx;
}

bool ba_comm_direct_attach(void *ctx, int fd)
{
    auto *c = static_cast<Direct *>(ctx);
    if (!c || c->thread_started || c->quiesced || c->cable[2].reg_id)
        return false;
    const unsigned i = c->cable[1].reg_id ? 2 : 1;
    for (unsigned j = 0; j < i; ++j)
        if (c->cable[j].fd == fd) return false;
    if (i == 2) {
        // The driver owns whole frames, including padding after the payload.
        c->lane_stride = c->p.slot_bytes / (3 * BD_FRAME) * BD_FRAME;
        if (c->lane_stride <= c->data_off) return false;
        c->cap = 3 * (c->lane_stride - c->data_off);
    }
    // A multi-hop reduction must not re-round a forwarded partial sum.
    c->p.large_wire = 0;
    return register_cable(c, c->cable[i], fd);
}

void ba_comm_direct_set_ring(void *ctx, const ba_ring_plan *plan)
{
    static_cast<Direct *>(ctx)->plan = *plan;
}

// Each controller uses a separate frame for its concurrent hello. Normal
// traffic shares the rings in queue order under a single completion check.
static int exchange_hello(Direct *c, unsigned i, const void *tx24, void *rx24, uint32_t timeout_ms)
{
    if (!c || i >= 3 || !tx24 || !rx24 || c->thread_started || c->quiesced)
        return -EINVAL;
    Cable &link = c->cable[i];
    if (link.hello_done || !link.reg_id)
        return -EINVAL;
    link.hello_done = true;
    Hello mine{};
    memcpy(mine.user, tx24, sizeof(mine.user));
    mine.magic = kHelloMagic;
    mine.version = kHelloVersion;
    mine.slot_bytes = c->p.slot_bytes;
    mine.ring_slots = c->p.ring_slots;
    mine.check = c->p.check;
    mine.large_wire = c->p.large_wire;
    // Slot zero has at least four frames even with only two ring slots.
    const uint64_t off = i * BD_FRAME;
    memcpy(c->ring + off, &mine, sizeof(mine));
    tb_xdma_xreg x{};
    x.tx_id = x.rx_id = link.reg_id;
    x.tx_off = off;
    x.rx_off = c->rx_off(0) + off;
    x.len = sizeof(Hello);
    x.timeout_ms = timeout_ms;
    int rc = xioctl(link.fd, TB_XDMA_IOCTL_EXCHANGE_REG, &x);
    if (rc) {
        fprintf(stderr, "[ggml-agx comm direct] rank %d hello exchange failed: %s\n", c->rank, strerror(-rc));
        c->err.store(-rc);
        return rc;
    }
    Hello peer;
    memcpy(&peer, c->ring + x.rx_off, sizeof(peer));
    std::fill_n((uint32_t *)(c->ring + x.tx_off), sizeof(Hello) / 4, (uint32_t)BD_EMPTY);
    memcpy(rx24, peer.user, sizeof(peer.user));
    if (peer.magic != kHelloMagic || peer.version != kHelloVersion || peer.slot_bytes != mine.slot_bytes ||
        peer.ring_slots != mine.ring_slots || peer.check != mine.check || peer.large_wire != mine.large_wire) {
        fprintf(stderr,
                "[ggml-agx comm direct] rank %d hello mismatch: here version=%u slot=%u ring=%u check=%u large_wire=%u, "
                "peer magic=0x%08x version=%u slot=%u ring=%u check=%u large_wire=%u\n",
                c->rank, mine.version, mine.slot_bytes, mine.ring_slots, mine.check, mine.large_wire, peer.magic,
                peer.version, peer.slot_bytes, peer.ring_slots, peer.check, peer.large_wire);
        c->err.store(EPROTO);
        return -EPROTO;
    }
    return 0;
}

int ba_comm_direct_exchange24(void *ctx, const void *tx, void *rx, uint32_t ms)
{
    return exchange_hello(static_cast<Direct *>(ctx), 0, tx, rx, ms);
}

int ba_comm_direct_exchange24_link(void *ctx, unsigned index, const void *tx, void *rx, uint32_t ms)
{
    return exchange_hello(static_cast<Direct *>(ctx), index, tx, rx, ms);
}

bool ba_comm_direct_start(void *direct_ctx, bool stats)
{
    auto *c = static_cast<Direct *>(direct_ctx);
    if (!c || !c->cable[0].hello_done || (c->cable[1].reg_id && (!c->plan.count || !c->cable[1].hello_done)) ||
        (c->cable[2].reg_id && (!c->plan.mesh || !c->cable[2].hello_done)) ||
        c->err.load() || c->thread_started || c->quiesced)
        return false;
    c->stats = stats ? (env_u32("GGML_AGX_COMM_STATS", 1) > 1 ? 2 : 1) : 0;
    if (const char *v = getenv("GGML_AGX_COMM_STALL")) {
        unsigned long long at;
        unsigned ms;
        if (sscanf(v, "%llu,%u", &at, &ms) == 2 && ms <= 60000) {
            c->stall_at = at;
            c->stall_ms = ms;
        }
    }
    // A pack built before the heartbeat has only the old wait, which ignores
    // the fourth pause word: say so, and wait the whole budget as before.
    if (c->p.wait_pause[3]) {
        if (ba_has_kernel(c->backend, "comm_wait_hb")) {
            c->wait_kernel = "comm_wait_hb";
        } else {
            fprintf(stderr,
                    "[ggml-agx comm direct] rank %d: this pack has no comm_wait_hb; no host heartbeat, a wait runs its "
                    "whole budget even when this process is gone\n",
                    c->rank);
            c->p.wait_pause[3] = 0;
        }
    }
    // As for comm_wait_hb: a pack built before comm_copy_mark keeps the separate mark.
    if (c->p.fuse_mark) {
        const char *name = c->p.coherent_data ? "comm_copy_mark_c" : "comm_copy_mark";
        if (ba_has_kernel(c->backend, name)) {
            c->copy_mark_kernel = name;
        } else {
            fprintf(stderr, "[ggml-agx comm direct] rank %d: this pack has no %s; the mark stays a launch of its own\n",
                    c->rank, name);
            c->p.fuse_mark = 0;
        }
    }
    if (c->p.coherent_wait) {
        if (ba_has_kernel(c->backend, "comm_wait_c"))
            c->wait_kernel = "comm_wait_c";
        else
            fprintf(stderr, "[ggml-agx comm direct] rank %d: this pack has no comm_wait_c, using %s\n", c->rank,
                    c->wait_kernel);
    }
    try {
        c->thread = std::thread(comm_thread, c);
        c->thread_started = true;
        if (c->p.wait_pause[3] && !c->beat_started) {
            c->beat_stop.store(false, std::memory_order_release);
            c->beat = std::thread(beat_thread, c);
            c->beat_started = true;
        }
    } catch (const std::system_error &e) {
        // Return a failed vote to bootstrap even if only the first thread started.
        fprintf(stderr, "[ggml-agx comm direct] rank %d cannot start worker: %s\n", c->rank, e.what());
        return false;
    }
    if (agx_stop_hook && !c->stop_hooked) {
        // Without the hook a stop would wait out the whole limit on kernels
        // that wait for the host, and then die under them.
        if (agx_stop_hook(stop_release, c, 1)) {
            fprintf(stderr, "[ggml-agx comm direct] rank %d: the stop guard has no free hook entry\n", c->rank);
            return false;
        }
        c->stop_hooked = true;
    }
    const bool prev_async = ba_is_async(c->backend);
    if (!ba_async_enable(c->backend)) {
        fprintf(stderr, "[ggml-agx comm direct] rank %d: the backend refused asynchronous mode\n", c->rank);
        return false;
    }
    bool chain = false, markless = false;
    auto rollback = [&]() {
        if (c->deferring) {
            ba_defer(c->backend, false);
            c->deferring = false;
        }
        if (chain) {
            ba_chain(c->backend, false);
            chain = false;
        }
        if (c->check_set) {
            ba_set_completion_check(c->backend, nullptr, nullptr);
            c->check_set = false;
        }
        if (!prev_async)
            ba_async_disable(c->backend);
    };
    if (!ba_set_completion_check(c->backend, completion_check, c)) {
        fprintf(stderr, "[ggml-agx comm direct] rank %d: the backend refused the completion check\n", c->rank);
        rollback();
        return false;
    }
    c->check_set = true;
    const uint32_t evict_kb = c->p.one_submit ? env_u32("GGML_AGX_COMM_EVICT_KB", 0) : 0;
    c->solo = evict_kb != 0;
    // Chaining needs a GPU that joins streams and shows stores inside a job.
    // Without either, deferred submission does the same work with more jobs.
    const char *const plain_wait = c->wait_kernel;
    if (c->p.one_submit && !c->solo) {
        chain = ba_chain(c->backend, true);
        // The two fast mechanisms that change what the GPU runs are part of the test, and a GPU that fails
        // it gives them up one at a time: first the mark comes back, then the plain wait.
        bool fine = c->p.fast_wait[0] != 0;
        markless = c->p.fast_markless != 0;
        const bool poll_one = !strcmp(plain_wait, "comm_wait_c");
        if (chain && fine && (poll_one || !ba_has_kernel(c->backend, "comm_wait_f"))) {
            fprintf(stderr, "[ggml-agx comm direct] rank %d: %s, using %s\n", c->rank,
                    poll_one ? "comm_wait_c was asked for, which has no fine lines" : "this pack has no comm_wait_f",
                    plain_wait);
            fine = false;
        }
        while (chain) {
            c->wait_kernel = fine ? "comm_wait_f" : plain_wait;
            c->fine[0] = fine ? c->p.fast_wait[0] : 0;
            c->fine[1] = fine ? c->p.fast_wait[1] : 0;
            const int rc = chain_probe(c, markless);
            if (rc > 0)
                break;
            if (rc == 0 && markless) {
                fprintf(stderr,
                        "[ggml-agx comm direct] rank %d: this GPU does not show a copy to the host without comm_mark "
                        "behind it: keeping the mark\n",
                        c->rank);
                markless = false;
            } else if (rc == 0 && fine) {
                fprintf(stderr, "[ggml-agx comm direct] rank %d: comm_wait_f failed the test, using %s\n", c->rank,
                        plain_wait);
                fine = false;
            } else {
                ba_chain(c->backend, false);
                chain = false;
            }
        }
        if (!chain) {
            fprintf(stderr, "[ggml-agx comm direct] rank %d: no chained submission on this GPU, using deferred\n",
                    c->rank);
            c->wait_kernel = plain_wait;
            c->fine[0] = c->fine[1] = 0;
        }
    }
    if (!chain && (c->p.fast_scan || c->p.fast_markless || c->p.fast_wait[0] || c->p.fast_pin))
        fprintf(stderr, "[ggml-agx comm direct] rank %d: the fast chained mode needs chained submission: off\n", c->rank);
    // Validate the wait schedule AFTER selecting the actual wait kernel (comm_wait,
    // comm_wait_hb, comm_wait_f, or comm_wait_c). Refuse any override whose total
    // worst-case wait exceeds BD_WAIT_BUDGET_PCT% of GGML_AGX_FENCE_WAIT_MS or whose
    // longest single uninterruptible gap between polls exceeds the poll-gap limit
    // (which would delay abort tags and heartbeat checks). Never warn-and-continue.
    {
        const uint32_t fence_ms = fence_wait_ms();
        const WaitLimits lim = wait_limits_for_fence(fence_ms);
        const bool is_coherent = !strcmp(c->wait_kernel, "comm_wait_c");
        const WaitCost cost = wait_cost(c->p, c->fine, is_coherent);
        const uint64_t total_ns = cost.total_iters * BD_WAIT_ITER_NS_MAX;
        const uint64_t gap_ns = cost.max_gap_iters * BD_WAIT_ITER_NS_MAX;
        if (total_ns > lim.max_total_ns || gap_ns > lim.max_gap_ns) {
            rollback();
            fprintf(stderr,
                    "[ggml-agx comm direct] rank %d: refusing unsafe %s wait schedule: total budget %" PRIu64
                    " iters (%.1f ms @ %u ns/iter; limit %.1f ms = %u%% of GGML_AGX_FENCE_WAIT_MS=%u ms), "
                    "longest poll gap %" PRIu64 " iters (%.1f ms; limit %.1f ms); lower GGML_AGX_COMM_WAIT_PAUSE / "
                    "GGML_AGX_COMM_FAST_WAIT or raise GGML_AGX_FENCE_WAIT_MS\n",
                    c->rank, c->wait_kernel, cost.total_iters, (double)total_ns / 1e6, BD_WAIT_ITER_NS_MAX,
                    (double)lim.max_total_ns / 1e6, BD_WAIT_BUDGET_PCT, fence_ms, cost.max_gap_iters,
                    (double)gap_ns / 1e6, (double)lim.max_gap_ns / 1e6);
            return false;
        }
    }
    // Graph slices and reduction kernels then share submissions; reduce_step()
    // decides where they are cut.
    if ((c->p.defer || c->p.one_submit) && !c->solo) {
        if (!ba_defer(c->backend, true)) {
            rollback();
            fprintf(stderr, "[ggml-agx comm direct] rank %d: the backend refused deferred submission\n", c->rank);
            return false;
        }
        c->deferring = true;
    }
    if (chain) {
        c->chain_marks = std::min(c->p.ring_slots, c->p.bell_sets);
        if (c->p.fast_pin) {
            // Only ever fewer CPUs than the process was given, and none when they are all one size.
            const char *root = getenv("GGML_AGX_COMM_CPU_SYSFS"); // tests
            cpu_set_t allowed, big;
            if (!pthread_getaffinity_np(c->thread.native_handle(), sizeof(allowed), &allowed) &&
                ba_big_cpus(&allowed, &big, root && *root ? root : "/sys/devices/system/cpu") &&
                !pthread_setaffinity_np(c->thread.native_handle(), sizeof(big), &big))
                c->pinned = CPU_COUNT(&big);
        }
        std::lock_guard<std::mutex> lock(c->mu);
        c->chain = true;
        c->n.chained = true;
        c->fast_scan = c->p.fast_scan != 0;
        c->markless = markless;
        c->n.fast = (c->fast_scan ? BD_FAST_SCAN : 0) | (c->markless ? BD_FAST_MARKLESS : 0) |
                    (c->fine[0] ? BD_FAST_WAIT : 0) | (c->pinned ? BD_FAST_PIN : 0);
    }
    if (const uint32_t kb = evict_kb) {
        const size_t bytes = size_t(kb) << 10;
        if (!ba_evict_buffer || !ba_evict_buffer(c->backend, bytes, &c->evict_gpu)) {
            rollback();
            fprintf(stderr, "[ggml-agx comm direct] rank %d: no buffer for the eviction experiment\n", c->rank);
            return false;
        }
        c->evict_lines = uint32_t(bytes / 128);
        c->evict_write = env_u32("GGML_AGX_COMM_EVICT_W", 0) != 0;
        fprintf(stderr, "[ggml-agx comm direct] rank %d: eviction experiment, %u KiB (%u lines), %s\n", c->rank, kb,
                c->evict_lines, c->evict_write ? "read and write" : "read");
    }
    c->submit_mode = c->chain ? "chained" : c->deferring ? "deferred" : c->solo ? "one" : "two";
    c->jobs0 = ba_submitted(c->backend);
    c->started = true;
    fprintf(stderr,
            "[ggml-agx comm direct] rank %d started: %u slots of %u bytes each way, %u doorbell sets, check=%u, "
            "wait %u lines pause %u growing by >>%u to %u, heartbeat every %u us, dead after %u idle iterations, submit=%s, "
            "mark=%s\n",
            c->rank, c->p.ring_slots, c->p.slot_bytes, c->p.bell_sets, c->p.check, c->p.wait_lines,
            c->p.wait_pause[0], c->p.wait_pause[1], c->p.wait_pause[2], c->p.wait_pause[3] ? c->p.beat_us : 0,
            c->p.wait_pause[3],
            c->submit_mode, c->markless ? "none" : c->copy_mark_kernel ? "fused" : "own");
    if (c->chain)
        fprintf(stderr, "[ggml-agx comm direct] rank %d chains up to %u reductions into one GPU job\n", c->rank,
                c->chain_marks);
    if (c->chain && (c->p.fast_scan || c->p.fast_markless || c->p.fast_wait[0] || c->p.fast_pin)) {
        const uint32_t none[2] = {0, 0};
        char wait[160] = "as before", pin[64] = "not asked for";
        if (c->fine[0])
            snprintf(wait, sizeof(wait), "%u lines of %u idle iterations first, %" PRIu64 " in a whole wait (%" PRIu64 " without)",
                     c->fine[0], c->fine[1], wait_budget(c->p, c->fine), wait_budget(c->p, none));
        if (c->pinned)
            snprintf(pin, sizeof(pin), "on the %d largest CPUs", c->pinned);
        else if (c->p.fast_pin)
            snprintf(pin, sizeof(pin), "left alone, the CPUs it may use are one size");
        fprintf(stderr,
                "[ggml-agx comm direct] rank %d fast chain: slot scan %s, %s, wait %s (%s), comm thread %s\n",
                c->rank, c->fast_scan ? "sixteen words a step, every word once" : "one look, then word by word",
                c->markless ? "no comm_mark (the slot is the sign)" : c->copy_mark_kernel ? "mark kept, in the copy" : "comm_mark kept",
                c->wait_kernel, wait, pin);
    }
    return true;
}

uint32_t ba_comm_direct_mode(void *direct_ctx)
{
    auto *c = static_cast<Direct *>(direct_ctx);
    if (!c || !c->started)
        return 0;
    std::lock_guard<std::mutex> lock(c->mu);
    return 1u | (c->n.chained ? 2u : 0u) | c->n.fast << 8;
}

bool ba_comm_direct_allreduce(void *direct_ctx, struct ggml_tensor **tensors)
{
    auto *c = static_cast<Direct *>(direct_ctx);
    if (!c || !c->started || !tensors || !tensors[0])
        return false;
    std::lock_guard<std::mutex> api(c->api_mu);
    const bool inactive = !(tensors[0]->flags & GGML_TENSOR_FLAG_COMPUTE);
    for (unsigned i = 0; i < std::max(1u, c->plan.count); ++i) {
        const auto step = c->plan.steps[i];
        if (!reduce_step(c, tensors[0], step.route, step.replace || (!i && inactive)))
            return false;
    }
    return true;
}

void ba_comm_direct_quiesce(void *direct_ctx)
{
    auto *c = static_cast<Direct *>(direct_ctx);
    if (c && !c->quiesced)
        quiesce(c, true);
}

void ba_comm_direct_free(void *direct_ctx)
{
    if (direct_ctx)
        release(static_cast<Direct *>(direct_ctx));
}

} // extern "C"
