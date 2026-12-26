// SPDX-License-Identifier: MIT
// Offline two-rank test of the GPU-direct reduction (comm_direct.cpp). No GPU
// and no tb_xdma: this file is the backend (one "GPU" thread per rank that
// runs enqueued launches strictly in order, with C++ versions of the comm.comp
// kernels on the same memory layout) and the link is libtbxdma's TB_XDMA_FAKE
// socketpair, which enforces the registered-memory rules of tb_xdma_uapi.h,
// behind a layer that injects faults. Build and run: agx/ggml/test_comm_direct.sh
#undef NDEBUG
#include "comm_direct.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#include <libtbxdma.h>
#include <tb_xdma_sum.h>
#include <tb_xdma_uapi.h>

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <dirent.h>
#include <fcntl.h>
#include <functional>
#include <initializer_list>
#include <map>
#include <mutex>
#include <sched.h>
#include <set>
#include <string>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>

extern "C" {
extern void *(*tb_xdma_fake_dmabuf)(int fd, uint64_t len);
int tb_xdma_fake_ioctl(int fd, unsigned long req, void *arg);
}

using Clock = std::chrono::steady_clock;
static double since(Clock::time_point t)
{
    return std::chrono::duration<double>(Clock::now() - t).count();
}
static uint64_t mix(uint64_t z)
{
    z += 0x9e3779b97f4a7c15ull;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
// The partial result of `rank` for element i of reduction `seed`.
static float gen(int rank, uint32_t seed, size_t i)
{
    uint64_t r = mix(((uint64_t)seed << 34) ^ ((uint64_t)rank << 33) ^ i);
    // A few exact zeros, negative zeros and denormals among ordinary values.
    switch (r % 97) {
    case 0:
        return 0.0f;
    case 1:
        return -0.0f;
    case 2:
        return 1e-41f;
    default:
        return (float)(int64_t)(r >> 40) * (1.0f / 4194304.0f) - 2.0f;
    }
}
static int scale()
{
    const char *v = getenv("BD_TEST_SCALE"); // percent of the default sizes
    return v ? std::max(1, atoi(v)) : 100;
}
// How long the mock backend waits for a job. The real one waits two seconds, and no job there may take that
// long: a GPU wait that nobody ends is over after its budget, which is half a second on hardware for the
// start-up test, the longest there is. This mock GPU idles by spinning and yielding, though, so on a loaded
// machine or under a sanitizer the same budget can last several seconds: ten seconds here, and
// BD_TEST_JOB_MS=<ms> for a machine that needs more.
static unsigned job_ms()
{
    const char *v = getenv("BD_TEST_JOB_MS");
    return v ? (unsigned)std::max(100, atoi(v)) : 10000;
}
// An idle iteration of the mock GPU's wait is one load, a nanosecond or two in a plain build; a G13S takes
// 26.7 ns. Every wait budget is therefore many times shorter here than on hardware (the start-up test's is
// 25 ms, not half a second), and on a loaded machine a host thread can be off the CPU for longer than that:
// cases with nothing wrong then fail on a "GPU wait limit" or on a start-up test. BD_TEST_IDLE_X=<n> makes
// an idle iteration n loads. Nothing changes in a thread sanitizer build, where one load costs that already.
static unsigned idle_x()
{
    bool tsan = false;
#if defined(__SANITIZE_THREAD__)
    tsan = true;
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer)
    tsan = true;
#endif
#endif
    static const unsigned n = [] {
        const char *v = getenv("BD_TEST_IDLE_X");
        return v ? (unsigned)std::clamp(atoi(v), 1, 1024) : 1u;
    }();
    return tsan ? 1 : n;
}

static float ring_value(int rank, size_t element, ggml_type type = GGML_TYPE_F32)
{
    // Keep sums exact, with enough low bits to catch unintended BF16 wire rounding.
    return (float)(2 * rank - (int)(element % 13)) + (type == GGML_TYPE_F32 ? 1.0f / 1024 : 0);
}

// ---------------------------------------------------------------- mock GPU

constexpr uint64_t kGpuBias = 1ull << 62; // a CPU pointer is never a valid GPU address
constexpr unsigned long kPrime = _IOWR('d', 0x2d, int[3]);

struct Launch {
    std::string name;
    ba_args args;
};
struct MockDev;
static thread_local bool t_in_check = false;

struct Region {
    uint8_t *base;
    size_t size;
    MockDev *dev;
};
static std::mutex g_regions_mu;
static std::vector<Region> g_regions; // tensor buffers, for ba_tensor_mapping

struct MockDev {
    int rank = 0;
    std::mutex mu; // the device lock: held across enqueue, drain and the completion check
    std::mutex qmu;
    std::condition_variable qcv_work, qcv_idle;
    struct Job {
        uint64_t id = 0;
        std::vector<Launch> launches;
        bool started = false;
        Clock::time_point started_at{};
    };
    struct RetainedMem {
        uint8_t *base = nullptr;
        bool registered = false;
    };
    std::deque<Job> jobs;
    uint64_t next_job_id = 0;
    std::vector<RetainedMem> retained;
    bool quit = false;
    std::thread gpu;

    bool async = false, failed = false, pending = false;
    bool defer = false;                   // ba_defer: enqueues stay open until a cut, a drain or three streams
    std::vector<std::vector<Launch>> open; // not yet submitted
    long cuts = 0;
    bool wide = false;       // ba_chain: a cut joins everything open into one job
    std::atomic<uint64_t> submitted{0};
    uint64_t last_packet = 0;
    ba_mapping staging{};
    bool (*check)(void *) = nullptr;
    void *check_arg = nullptr;
    int drm_fd = -1;

    // Behaviour under test.
    unsigned job_timeout_ms = job_ms(); // the real backend waits two seconds for a job; here threads starve
    unsigned idle_loads = idle_x(); // loads in one idle iteration of a wait
    unsigned jitter_us = 0;         // random pauses between launches
    unsigned fence_slots = 0;       // enqueue blocks while this many jobs are outstanding
    bool drain_on_enqueue = false;  // enqueue first waits for every older job
    long fail_enqueue_at = -1;      // this enqueue call (0-based) is refused
    unsigned stale_launches = 0;    // a doorbell line read stays cached this many launches
    unsigned land_late_us = 0;      // part of comm_copy reaches memory after the mark, or after the next wait began
    unsigned first_copy_us = 0;     // the layer before the first copy (comm_copy or comm_copy_mark) takes this long
    unsigned late_pick = 0;         // which part: see late_word()
    uint32_t late_step = 0;         // instead: one word per copy is late, word (seq - 1) * late_step of it
    bool copy_needs_next = false;   // a copy reaches memory only when the launch behind it has run: never, when
                                    // that launch is a wait which nobody ends before the copy is seen
    bool wait_exact = false;        // a wait that nobody ends gives up after exactly its lines (test_fast_budget)
    std::set<std::string> missing;  // kernels this pack does not have
    std::atomic<unsigned> stall_fill_ms{0}; // the next test_fill takes this long
    int line_ms = 0; // comm_wait: every doorbell line takes this long, instead of its idle count
    double wait_iter_ns = 0.0;      // comm_wait: pace idle iterations at this ns/iter instead of CPU-spinning
    bool fail_defer = false;        // ba_defer(true) is refused
    bool can_chain = true;          // ba_chain works on this target
    bool midjob_visible = true;     // the host sees a kernel's stores before the job ends (false: as on G16S)
    size_t wide_launches = 0;       // most launches in a chained packet: stands for the byte and work limits

    // Observations.
    std::atomic<long> enqueues{0}, checks{0}, launches{0}, wait_limit{0}, wait_dead{0}, wait_abort{0}, stale_hits{0},
        max_outstanding{0};
    Clock::time_point gpu_last_done{};
    std::atomic<long> n_copy{0}, n_mark{0}, n_copy_mark{0}, n_copy_mark_c{0}; // launches by kernel
    std::atomic<long> marks{0}, waits{0}, fine_waits{0}, fine_lines{0}; // marks: stored by comm_mark or by a copy
    std::atomic<uint64_t> idle{0}; // idle iterations of all waits
    int staging_allocs = 0, staging_frees = 0;
    std::atomic<bool> job_timed_out{false};
    uint64_t rng = 1;
    std::unordered_map<uintptr_t, std::pair<uint32_t, long>> line_cache;
    std::unordered_map<uintptr_t, uint32_t> beat_cache;
    std::vector<std::pair<uint32_t *, uint32_t>> late;
    std::vector<std::pair<uint32_t *, uint32_t>> held; // !midjob_visible: stores of the running job
    std::vector<std::pair<uint32_t *, uint32_t>> behind; // copy_needs_next: stores of the copies that just ran
    std::set<uint64_t> job_slots; // slots and doorbell sets the running chained job has used
    // Reductions whose copy ran in one job: counted at the copy, so that a rank without comm_mark counts too.
    std::atomic<long> max_job_marks{0};
    long job_marks = 0, job_mark_launches = 0;
    uint32_t job_last_copy = 0;

    MockDev() { gpu = std::thread([this] { run(); }); }
    ~MockDev()
    {
        {
            std::lock_guard<std::mutex> lock(qmu);
            quit = true;
        }
        qcv_work.notify_all();
        gpu.join();
        for (const RetainedMem &m : retained) {
            if (m.registered) {
                std::lock_guard<std::mutex> lock(g_regions_mu);
                g_regions.erase(std::remove_if(g_regions.begin(), g_regions.end(),
                                               [&](const Region &r) { return r.base == m.base; }),
                                g_regions.end());
            }
            free(m.base);
        }
        if (staging.cpu_base)
            free(staging.cpu_base);
        if (drm_fd >= 0)
            close(drm_fd);
    }

    // A GPU address of this device, or an abort: the kernels have no bounds checks.
    uint8_t *resolve(uint64_t va, size_t bytes)
    {
        assert(va & kGpuBias);
        uint8_t *p = (uint8_t *)(uintptr_t)(va ^ kGpuBias);
        if (staging.cpu_base && p >= (uint8_t *)staging.cpu_base &&
            p + bytes <= (uint8_t *)staging.cpu_base + staging.size)
            return p;
        std::lock_guard<std::mutex> lock(g_regions_mu);
        for (const Region &r : g_regions)
            if (r.dev == this && p >= r.base && p + bytes <= r.base + r.size)
                return p;
        fprintf(stderr, "mock GPU %d: launch touches unmapped memory\n", rank);
        abort();
    }
    static uint32_t load(const uint32_t *p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
    static void store(uint32_t *p, uint32_t v) { __atomic_store_n(p, v, __ATOMIC_RELEASE); }

    // The words of a copy that land late when land_late_us is set.
    bool late_word(uint32_t i, uint32_t count)
    {
        switch (late_pick) {
        case 0:
            return i % 3 == 2;
        case 1:
            return i == 0; // without comm_mark this is the word the host waits for first
        case 2:
            return i + 1 == count;
        case 3:
            return true;
        case 4:
            return i % 16 == 15; // the last of every step of the fast scan
        case 5:
            return i % 16 == 0;
        case 6:
            return i >= count / 2;
        default:
            rng = mix(rng);
            return (rng >> 20) % 5 == 0;
        }
    }
    void land(std::vector<std::pair<uint32_t *, uint32_t>> &words, unsigned after_us)
    {
        if (words.empty())
            return;
        if (after_us)
            usleep(after_us);
        for (auto &e : words)
            __atomic_store_n(e.first, e.second, __ATOMIC_RELEASE);
        words.clear();
    }
    // Within one job the GPU may still hold every line it has read or written,
    // so a chained job must not come back to a slot or a doorbell set.
    void once_per_job(uint64_t va)
    {
        if (!job_slots.insert(va).second) {
            fprintf(stderr, "mock GPU %d: one job uses a slot or a doorbell set twice\n", rank);
            abort();
        }
    }
    void execute(const Launch &l)
    {
        const ba_args &a = l.args;
        const uint32_t count = a.push[BD_P_COUNT], flags = a.push[BD_P_FLAGS], seq = a.push[BD_P_SEQ];
        const uint32_t keep = (flags & 1u) - 1u;
        const size_t lanes = (size_t)a.groups[0] * a.groups[1] * a.groups[2] * 32;
        assert(a.groups[1] == 1 && a.groups[2] == 1 && a.groups[0] >= 1);
        // Every binding of a comm kernel is 4-byte aligned.
        if (l.name.compare(0, 5, "comm_") == 0)
            for (uint64_t va : a.buffers)
                assert((va & 3) == 0);
        const bool fused = l.name == "comm_copy_mark" || l.name == "comm_copy_mark_c";
        // The stores of a copy that needs the launch behind it include the mark it carries.
        auto mark = [&](uint32_t *w) {
            ++marks;
            ++job_mark_launches;
            if (!midjob_visible)
                held.push_back({w + BD_C_OUT_SEQ, seq});
            else if (fused && copy_needs_next)
                behind.push_back({w + BD_C_OUT_SEQ, seq});
            else
                store(w + BD_C_OUT_SEQ, seq);
        };
        if (l.name == "comm_copy" || l.name == "comm_copy_c" || fused) {
            // The fused kernels too: with one stripe, the first copy of a step is comm_copy_mark.
            if (first_copy_us)
                usleep(std::exchange(first_copy_us, 0));
            assert(lanes >= count && lanes < (size_t)count + 32);
            const uint32_t *src = (const uint32_t *)resolve(a.buffers[0], (size_t)count * 4);
            uint32_t *dst = (uint32_t *)resolve(a.buffers[1], (size_t)count * 4);
            assert((uint8_t *)dst >= (uint8_t *)staging.cpu_base);
            uint32_t *w = (uint32_t *)resolve(a.buffers[2], BD_PAGE);
            ++(l.name == "comm_copy_mark_c" ? n_copy_mark_c : fused ? n_copy_mark : n_copy);
            once_per_job(a.buffers[1]);
            // The stripes of one reduction carry its number, one copy each. Counted here, so that a rank
            // without a mark counts too.
            if (!job_marks || seq != job_last_copy)
                max_job_marks = std::max<long>(max_job_marks, ++job_marks);
            job_last_copy = seq;
            // comm_copy_mark: its first invocation stores the mark, whatever C_FAIL holds. The hardware gives no
            // order between that store and the words of the other invocations: first here for odd sequence
            // numbers, last for even ones. After the mark every word is stored as the late ones are.
            const bool mark_first = fused && (seq & 1u);
            if (mark_first)
                mark(w);
            if (!load(w + BD_C_FAIL)) {
                // Some lines reach memory only after the mark, or after the wait has begun when there is no mark.
                const uint32_t one_late = late_step ? (uint32_t)((uint64_t)(seq - 1) * late_step % count) : 0;
                std::vector<bool> is_late(count);
                uint32_t last = count; // the last word stored here and now
                for (uint32_t i = 0; i < count; ++i) {
                    is_late[i] = land_late_us && (late_step ? i == one_late : late_word(i, count));
                    if (!is_late[i])
                        last = i;
                }
                for (uint32_t i = 0; i < count; ++i) {
                    uint32_t v = src[i] & keep;
                    v = v == BD_EMPTY ? 0x7fc00000u : v;
                    if (!midjob_visible)
                        held.push_back({dst + i, v});
                    else if (copy_needs_next)
                        behind.push_back({dst + i, v});
                    else if (is_late[i])
                        late.push_back({dst + i, v});
                    else
                        // Nothing orders these stores for the host but the mark behind them. A host that goes by
                        // the slot alone has loaded every word, and the last store stands for the ones before it.
                        __atomic_store_n(dst + i, v, mark_first || i == last ? __ATOMIC_RELEASE : __ATOMIC_RELAXED);
                }
            }
            if (fused) {
                if (!mark_first)
                    mark(w);
                land(late, land_late_us);
            }
        } else if (l.name == "comm_mark") {
            ++n_mark;
            mark((uint32_t *)resolve(a.buffers[0], BD_PAGE));
            land(late, land_late_us);
        } else if (l.name == "comm_wait" || l.name == "comm_wait_hb" || l.name == "comm_wait_c" ||
                   l.name == "comm_wait_f") {
            const bool poll_one = l.name == "comm_wait_c";
            // comm_wait_f (WAIT_FINE in comm.comp); the other waits have no such words.
            const uint32_t fine_x = l.name == "comm_wait_f" ? a.push[BD_P_FINE] : 0;
            const uint32_t fine_y = l.name == "comm_wait_f" ? a.push[BD_P_FINE + 1] : 0;
            assert(l.name == "comm_wait_f" || (!a.push[BD_P_FINE] && !a.push[BD_P_FINE + 1]));
            ++waits;
            fine_waits += fine_x != 0;
            // Without a mark the rest of the copy lands while this wait is already running.
            land(late, land_late_us);
            once_per_job(a.buffers[1]);
            uint32_t *w = (uint32_t *)resolve(a.buffers[0], BD_PAGE);
            const uint32_t lines = a.push[BD_P_LINES];
            assert(lines >= 1 && lines <= BD_BELL_LINES);
            const uint32_t *bell = (const uint32_t *)resolve(a.buffers[1], BD_BELL_SET_BYTES);
            if (load(w + BD_C_FAIL) != 0)
                return;
            uint32_t k = 0, v = 0, n = a.push[BD_P_PAUSE], beat = 0;
            uint64_t still = 0;
            // The start-up test's waits last about half a second on the GPU. A few milliseconds here would be a race
            // against the host thread on a loaded machine.
            const bool startup = lines == 32 && a.push[BD_P_PAUSE + 1] == 1;
            const auto wait_start = Clock::now();
            auto beat_seen = wait_start;
            // On the GPU the limits below take from more than a second to many, here far less than one. Unless a case
            // tests the limits themselves, a thread that got no processor must not be taken for a dead one.
            const auto patience =
                std::chrono::seconds(line_ms || wait_iter_ns > 0.0 || stale_launches || startup || wait_exact ? 0 : 8);
            uint64_t this_wait = 0; // idle iterations of this wait
            const uint32_t dead_after = a.push[BD_P_PAUSE + 3];
            bool dead = false;
            if (fine_x)
                n = fine_y;
            for (; k < lines; ++k) {
                const uint32_t *line = bell + k * 32u + load(w + BD_C_ZERO);
                v = load(line);
                uint32_t h = load(line + BD_BELL_BEAT);
                if (stale_launches) {
                    // The hardware does not see a host store to a line it holds.
                    auto it = line_cache.find((uintptr_t)line);
                    if (it != line_cache.end() && launches.load() - it->second.second < (long)stale_launches) {
                        ++stale_hits; // served from the cache, whatever memory holds now
                        v = it->second.first;
                        h = beat_cache[(uintptr_t)line]; // the whole line is held, the heartbeat word too
                    } else {
                        line_cache[(uintptr_t)line] = {v, launches.load()};
                        beat_cache[(uintptr_t)line] = h;
                    }
                }
                if (v - seq < 0x40000000u)
                    break;
                // Host heartbeat, from the same line (comm.comp).
                if (k == 0 || h != beat) {
                    beat = h;
                    still = 0;
                    beat_seen = Clock::now();
                } else if (dead_after && still >= dead_after && Clock::now() - beat_seen >= patience) {
                    dead = true;
                    break;
                }
                uint32_t acc = 0;
                bool rung = false;
                for (int ms = 0; ms < line_ms && !(poll_one && rung); ++ms) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    v = poll_one ? load(bell) : v;
                    rung = poll_one && v - seq < 0x40000000u;
                }
                for (uint32_t j = (line_ms || wait_iter_ns > 0.0) ? n : 0; j < n && !rung; j += poll_one ? 4 : 1) {
                    if (poll_one) {
                        // A caching GPU gets its first copy of the line back every time.
                        const uint32_t one = stale_launches ? line_cache[(uintptr_t)bell].first : load(bell);
                        rung = one - seq < 0x40000000u;
                        v = rung ? one : v;
                    } else {
                        acc += load(w + BD_C_HOT);
                    }
                    for (unsigned x = 1; x < idle_loads; ++x) { // BD_TEST_IDLE_X: nearer a real GPU's pace
                        const uint32_t more = load(w + BD_C_HOT);
                        __asm__ __volatile__("" : : "r"(more)); // the load stays
                    }
                    if ((j & 2047) >= 2044 && (poll_one || (j & 3) == 3))
                        sched_yield(); // the test machine has fewer cores than threads
                }
                if (rung) {
                    store(w + BD_C_POLLED, load(w + BD_C_POLLED) + 1);
                    break;
                }
                if (!poll_one)
                    store(w + BD_C_SCRATCH, acc);
                still += n;
                idle += n;
                this_wait += n;
                if (wait_iter_ns > 0.0) {
                    const auto target =
                        wait_start + std::chrono::nanoseconds((int64_t)((double)this_wait * wait_iter_ns));
                    if (target > Clock::now())
                        std::this_thread::sleep_until(target);
                } else if (startup) {
                    std::this_thread::sleep_until(wait_start + std::chrono::nanoseconds(this_wait * 35));
                }
                fine_lines += k < fine_x;
                if (k + 1 == fine_x)
                    n = a.push[BD_P_PAUSE];
                else if (k + 1 > fine_x)
                    n = std::min(n + (n >> a.push[BD_P_PAUSE + 1]), a.push[BD_P_PAUSE + 2]);
                if (k + 1 == lines && Clock::now() - wait_start < patience) {
                    usleep(100);
                    --k;
                }
            }
            store(w + BD_C_SPINS, k);
            if (dead) {
                store(w + BD_C_FAIL_SEQ, seq);
                store(w + BD_C_FAIL, BD_FAIL_DEAD);
                ++wait_dead;
            } else if (k >= lines) {
                store(w + BD_C_FAIL_SEQ, seq);
                store(w + BD_C_FAIL, BD_FAIL_WAIT);
                ++wait_limit;
            } else if (v != seq) {
                store(w + BD_C_FAIL_SEQ, seq);
                store(w + BD_C_FAIL, BD_FAIL_ABORT);
                ++wait_abort;
            }
        } else if (l.name == "comm_add" || l.name == "comm_add_c") {
            assert(lanes >= count && lanes < (size_t)count + 32);
            const float *rx = (const float *)resolve(a.buffers[0], (size_t)count * 4);
            uint32_t *dst = (uint32_t *)resolve(a.buffers[1], (size_t)count * 4);
            uint32_t *w = (uint32_t *)resolve(a.buffers[2], BD_PAGE);
            once_per_job(a.buffers[0]);
            if (load(w + BD_C_FAIL))
                return;
            if (flags & 2u) {
                const uint32_t *h = (const uint32_t *)resolve(a.buffers[3], BD_FRAME);
                if (h[BD_H_SEQ] != seq) {
                    store(w + BD_C_FAIL_SEQ, seq);
                    store(w + BD_C_FAIL, load(w + BD_C_FAIL) | BD_FAIL_STALE);
                }
            }
            for (uint32_t i = 0; i < count; ++i) {
                uint32_t u = dst[i] & keep;
                float own, sum;
                memcpy(&own, &u, 4);
                sum = own + rx[i];
                memcpy(dst + i, &sum, 4);
            }
        } else if (l.name == "test_fill") {
            // Stands for the layer that produces this rank's partial result.
            float *dst = (float *)resolve(a.buffers[0], (size_t)count * 4);
            if (const unsigned ms = stall_fill_ms.exchange(0))
                usleep(ms * 1000);
            for (uint32_t i = 0; i < count; ++i)
                dst[i] = a.push[4] ? NAN : a.push[5] ? ring_value((int)a.push[3], i) : gen((int)a.push[3], a.push[2], i);
        } else {
            abort();
        }
    }
    void run()
    {
        for (;;) {
            std::vector<Launch> job;
            {
                std::unique_lock<std::mutex> lock(qmu);
                qcv_work.wait(lock, [&] { return quit || !jobs.empty(); });
                if (jobs.empty())
                    return;
                jobs.front().started = true;
                jobs.front().started_at = Clock::now();
                job = jobs.front().launches;
            }
            for (const Launch &l : job) {
                if (jitter_us) {
                    rng = mix(rng);
                    if (rng % 8 == 0)
                        usleep((useconds_t)((rng >> 8) % jitter_us));
                }
                execute(l);
                ++launches;
                // copy_needs_next: now the copies before this launch show, land_late_us after it has run.
                if (l.name.compare(0, 9, "comm_copy"))
                    land(behind, land_late_us);
            }
            // The end of a job shows everything it stored.
            land(held, 0);
            land(behind, 0);
            land(late, 0);
            // A job has a mark for each of its reductions, or none at all.
            assert(!job_mark_launches || job_mark_launches == job_marks);
            job_slots.clear();
            job_marks = job_mark_launches = 0;
            {
                std::lock_guard<std::mutex> lock(qmu);
                jobs.pop_front();
                gpu_last_done = Clock::now();
            }
            qcv_idle.notify_all();
        }
    }
    // Device lock held. Retires the oldest live submissions until fewer than
    // `below` remain. Each submission gets ONE absolute retirement deadline
    // (job_timeout_ms, never extended by intermediate launches inside the job),
    // matching agx.c's retire_slot(). Timed-out jobs stay live in `jobs` until
    // the mock GPU finishes them.
    bool wait_jobs(size_t below)
    {
        std::unique_lock<std::mutex> lock(qmu);
        while (jobs.size() >= below) {
            const uint64_t target_id = jobs.front().id;
            const auto now = Clock::now();
            const auto base = jobs.front().started ? std::min(now, jobs.front().started_at) : now;
            const auto deadline = base + std::chrono::milliseconds(job_timeout_ms);
            while (!jobs.empty() && jobs.front().id == target_id) {
                if (qcv_idle.wait_until(lock, deadline) == std::cv_status::timeout && !jobs.empty() &&
                    jobs.front().id == target_id) {
                    job_timed_out = true;
                    failed = true;
                    return false;
                }
            }
        }
        return true;
    }
    bool drain()
    {
        bool has_jobs = false;
        {
            std::lock_guard<std::mutex> q(qmu);
            has_jobs = !jobs.empty();
        }
        if (pending || has_jobs) {
            bool ok = wait_jobs(1);
            if (ok && check) {
                ++checks;
                t_in_check = true;
                ok = check(check_arg);
                t_in_check = false;
            }
            if (!ok)
                failed = true;
            std::lock_guard<std::mutex> q(qmu);
            pending = !jobs.empty();
        }
        return !failed;
    }
};

static bool link_pins_staging(MockDev *d);

static MockDev *dev_of(ggml_backend_t b)
{
    assert(!t_in_check && "the completion check re-entered the backend");
    return b ? static_cast<MockDev *>(b->context) : nullptr;
}
bool ba_tensor_mapping(const ggml_tensor *t, ba_mapping *out)
{
    if (!t || !out || !t->data)
        return false;
    std::lock_guard<std::mutex> lock(g_regions_mu);
    for (const Region &r : g_regions) {
        const uint8_t *p = (const uint8_t *)t->data;
        if (p >= r.base && p < r.base + r.size) {
            size_t off = (size_t)(p - r.base);
            if (ggml_nbytes(t) > r.size - off)
                return false;
            *out = {r.base, (uint64_t)(uintptr_t)r.base ^ kGpuBias, r.size, off, 7u, r.dev->drm_fd};
            return true;
        }
    }
    return false;
}
bool ba_staging_alloc(ggml_backend_t b, size_t bytes, ba_mapping *out)
{
    MockDev *d = dev_of(b);
    if (!d || !out)
        return false;
    std::lock_guard<std::mutex> lock(d->mu);
    // A positive multiple of 16384, one object per device, both maps at offset 0.
    if (d->failed || d->staging.cpu_base || !bytes || bytes % 16384)
        return false;
    void *p = aligned_alloc(16384, bytes);
    assert(p);
    memset(p, 0x5a, bytes);
    if (d->drm_fd < 0)
        d->drm_fd = open("/dev/null", O_RDWR | O_CLOEXEC);
    *out = d->staging = {p, (uint64_t)(uintptr_t)p ^ kGpuBias, bytes, 0, 42u + (uint32_t)d->rank, d->drm_fd};
    ++d->staging_allocs;
    return true;
}
bool ba_staging_free(ggml_backend_t b, ba_mapping *inout)
{
    MockDev *d = dev_of(b);
    if (!d || !inout)
        return false;
    std::lock_guard<std::mutex> lock(d->mu);
    // Refused while a completion check is registered.
    if (!d->staging.cpu_base || d->staging.cpu_base != inout->cpu_base || d->check)
        return false;
    d->drain();
    // With a job that never retired the real backend keeps the object.
    if (d->job_timed_out)
        return false;
    // The order under test: the controller's registration must be gone
    // (UNREG succeeded, or the link was closed) before the memory is.
    if (link_pins_staging(d)) {
        fprintf(stderr, "mock: staging freed while still registered with an open link\n");
        abort();
    }
    free(d->staging.cpu_base);
    d->staging = *inout = {};
    ++d->staging_frees;
    return true;
}
bool ba_async_enable(ggml_backend_t b)
{
    MockDev *d = dev_of(b);
    if (!d)
        return false;
    std::lock_guard<std::mutex> lock(d->mu);
    d->async = !d->failed;
    return d->async;
}
bool ba_is_async(ggml_backend_t b)
{
    MockDev *d = dev_of(b);
    if (!d)
        return false;
    std::lock_guard<std::mutex> lock(d->mu);
    return d->async;
}
// Submit what deferral kept open. Called with the device lock held.
static void flush_open(MockDev *d)
{
    if (d->open.empty())
        return;
    if (d->wide) {
        // As ba_queue_many with wide packets: one command for all of it.
        for (size_t i = 1; i < d->open.size(); ++i)
            for (Launch &l : d->open[i])
                d->open[0].push_back(std::move(l));
        d->open.resize(1);
    }
    for (auto &job : d->open) {
        // As the real backend: a submit waits for a free fence slot.
        if (d->fence_slots)
            d->wait_jobs(d->fence_slots);
        {
            std::lock_guard<std::mutex> q(d->qmu);
            d->jobs.push_back({++d->next_job_id, std::move(job), false, Clock::time_point{}});
            d->max_outstanding = std::max<long>(d->max_outstanding, (long)d->jobs.size());
        }
        d->pending = true;
        d->qcv_work.notify_one();
    }
    d->open.clear();
    d->submitted.fetch_add(1);
}
bool ba_async_disable(ggml_backend_t b)
{
    MockDev *d = dev_of(b);
    if (!d)
        return false;
    std::lock_guard<std::mutex> lock(d->mu);
    if (d->defer)
        return false;
    flush_open(d);
    const bool ok = d->drain();
    d->async = false;
    return ok;
}
bool ba_chain(ggml_backend_t b, bool enable)
{
    MockDev *d = dev_of(b);
    if (!d)
        return false;
    std::lock_guard<std::mutex> lock(d->mu);
    flush_open(d);
    d->wide = enable && d->can_chain && d->async && !d->failed;
    return enable ? d->wide : !d->failed;
}
int ba_try_cut(ggml_backend_t b)
{
    MockDev *d = dev_of(b);
    std::unique_lock<std::mutex> lock(d->mu, std::try_to_lock);
    if (!lock.owns_lock())
        return 0;
    if (!d->async || d->failed)
        return -1;
    if (d->open.empty())
        return 0;
    if (d->fence_slots) {
        std::lock_guard<std::mutex> q(d->qmu);
        if (d->jobs.size() >= d->fence_slots)
            return 0;
    }
    flush_open(d);
    return 1;
}
uint64_t ba_submitted(ggml_backend_t b)
{
    return static_cast<MockDev *>(b->context)->submitted.load();
}
bool ba_has_kernel(ggml_backend_t b, const char *name)
{
    MockDev *d = dev_of(b);
    return d && name && strncmp(name, "comm_", 5) == 0 && !d->missing.count(name);
}
bool ba_enqueue_many(ggml_backend_t b, const char *const *names, const ba_args *args, size_t count, uint64_t *packet)
{
    static const char *const known[] = {"comm_copy", "comm_copy_c", "comm_mark", "comm_wait", "comm_wait_hb",
                                        "comm_wait_c", "comm_wait_f", "comm_add", "comm_add_c", "comm_copy_mark",
                                        "comm_copy_mark_c", "test_fill"};
    MockDev *d = dev_of(b);
    if (!d || !names || !args || !count)
        return false;
    std::lock_guard<std::mutex> lock(d->mu);
    if (!d->async || d->failed)
        return false;
    std::vector<Launch> job;
    for (size_t i = 0; i < count; ++i) {
        // A kernel the pack does not hold cannot be launched.
        if (!names[i] || d->missing.count(names[i]) ||
            std::find_if(std::begin(known), std::end(known), [&](const char *k) {
                return !strcmp(k, names[i]);
            }) == std::end(known))
            return false;
        // As the backend: the comm kernels use 32-bit accesses on every binding.
        if (!strncmp(names[i], "comm_", 5))
            for (uint64_t va : args[i].buffers)
                if (va % 4)
                    return false;
        job.push_back({names[i], args[i]});
    }
    if (d->enqueues++ == d->fail_enqueue_at)
        return false;
    // The real backend can block here, holding its lock, until older jobs retire.
    if (d->drain_on_enqueue && !d->wait_jobs(1))
        return false;
    if (!d->defer && d->fence_slots && !d->wait_jobs(d->fence_slots))
        return false;
    if (d->wide && d->wide_launches) {
        size_t n = job.size();
        for (const auto &span : d->open)
            n += span.size();
        if (n > d->wide_launches)
            flush_open(d);
    }
    d->open.push_back(std::move(job));
    d->last_packet = d->submitted.load();
    if (packet)
        *packet = d->last_packet;
    if (!d->defer || (!d->wide && d->open.size() >= 3))
        flush_open(d);
    return true;
}
bool ba_defer(ggml_backend_t b, bool enable)
{
    MockDev *d = dev_of(b);
    if (!d)
        return false;
    std::lock_guard<std::mutex> lock(d->mu);
    if (!d->async || d->failed || (enable && d->fail_defer))
        return false;
    d->defer = enable;
    if (!enable)
        flush_open(d);
    return true;
}
bool ba_cut(ggml_backend_t b)
{
    MockDev *d = dev_of(b);
    if (!d)
        return false;
    std::lock_guard<std::mutex> lock(d->mu);
    if (!d->async || d->failed)
        return false;
    ++d->cuts;
    flush_open(d);
    return true;
}
bool ba_enqueue(ggml_backend_t b, const char *name, const ba_args *args)
{
    return ba_enqueue_many(b, &name, args, 1);
}
bool ba_synchronize(ggml_backend_t b)
{
    MockDev *d = dev_of(b);
    if (!d)
        return false;
    std::lock_guard<std::mutex> lock(d->mu);
    flush_open(d);
    return d->drain();
}
bool ba_set_completion_check(ggml_backend_t b, bool (*check)(void *), void *arg)
{
    MockDev *d = dev_of(b);
    if (!d)
        return false;
    std::lock_guard<std::mutex> lock(d->mu);
    if (check && d->check)
        return false;
    flush_open(d);
    bool ok = d->drain();
    if (ok || !check) {
        d->check = check;
        d->check_arg = arg;
    }
    return ok;
}

// The parts of ggml-base that comm.cpp and comm_direct.cpp call.
static size_t type_size(ggml_type t)
{
    return t == GGML_TYPE_F32 || t == GGML_TYPE_I32 ? 4 : 2;
}
extern "C" {
void ggml_backend_synchronize(ggml_backend_t b)
{
    ba_synchronize(b);
}
const char *ggml_backend_name(ggml_backend_t b)
{
    return b->iface.get_name(b);
}
const char *ggml_type_name(enum ggml_type t)
{
    return t == GGML_TYPE_F32 ? "f32" : t == GGML_TYPE_F16 ? "f16" : t == GGML_TYPE_BF16 ? "bf16" : "other";
}
int64_t ggml_nelements(const struct ggml_tensor *t)
{
    return t->ne[0] * t->ne[1] * t->ne[2] * t->ne[3];
}
size_t ggml_nbytes(const struct ggml_tensor *t)
{
    for (int i = 0; i < 4; ++i)
        if (t->ne[i] <= 0)
            return 0;
    size_t n = type_size(t->type);
    for (int i = 0; i < 4; ++i)
        n += (size_t)(t->ne[i] - 1) * t->nb[i];
    return n;
}
bool ggml_is_contiguously_allocated(const struct ggml_tensor *t)
{
    return ggml_nbytes(t) == (size_t)ggml_nelements(t) * type_size(t->type);
}
}

// ---------------------------------------------------------------- fake link

enum FaultKind { F_NONE, F_DELAY, F_TIMEOUT, F_EIO };
struct LinkState {
    MockDev *dev = nullptr;
    long exchanges = 0; // EXCHANGE_REG calls, the hello is number 1
    long fault_at = 0;
    FaultKind fault = F_NONE;
    unsigned delay_ms = 0;
    unsigned per_exchange_delay_ms = 0; // delay injected on every data exchange (exchanges > 1)
    bool broken = false;
    bool registered = false; // REG done and no successful UNREG since
    bool closed = false;     // the owner closed the link
    bool armed = false;      // the last exchange named a receive target
    long unreg_busy = 0;
    long violations = 0; // EINVAL from the fake: a uapi rule was broken
    long pool_calls = 0;
    uint32_t max_len = 0;
};
static std::mutex g_link_mu;
static std::map<int, LinkState> g_links;           // by tb_xdma descriptor
static std::map<int, MockDev *> g_drm;             // by DRM descriptor
static std::map<int, std::pair<void *, size_t>> g_dmabufs;
static std::vector<int> g_exported;

static void *fake_dmabuf(int fd, uint64_t len)
{
    std::lock_guard<std::mutex> lock(g_link_mu);
    auto it = g_dmabufs.find(fd);
    if (it == g_dmabufs.end() || fcntl(fd, F_GETFD) < 0 || len > it->second.second || len % 16384)
        return nullptr;
    return it->second.first;
}
static int test_ioctl(int fd, unsigned long req, void *arg)
{
    if (req == kPrime) {
        std::lock_guard<std::mutex> lock(g_link_mu);
        auto it = g_drm.find(fd);
        if (it == g_drm.end())
            return -ENOTTY;
        auto *p = (int32_t *)arg;
        MockDev *d = it->second;
        if ((uint32_t)p[0] != d->staging.handle || !(p[1] & O_CLOEXEC))
            return -ENOENT;
        int out = open("/dev/null", O_RDWR | O_CLOEXEC);
        g_dmabufs[out] = {d->staging.cpu_base, d->staging.size};
        g_exported.push_back(out);
        p[2] = out;
        return 0;
    }
    LinkState *s;
    FaultKind fault = F_NONE;
    unsigned delay = 0;
    {
        std::lock_guard<std::mutex> lock(g_link_mu);
        auto it = g_links.find(fd);
        if (it == g_links.end())
            return -ENOTTY;
        s = &it->second;
        if (req == TB_XDMA_IOCTL_EXCHANGE_REG) {
            if (s->broken)
                return -EPIPE;
            ++s->exchanges;
            s->max_len = std::max(s->max_len, ((tb_xdma_xreg *)arg)->len);
            if (s->exchanges > 1 && s->per_exchange_delay_ms)
                delay = s->per_exchange_delay_ms;
            if (s->exchanges == s->fault_at) {
                fault = s->fault;
                delay = s->delay_ms;
                if (fault == F_TIMEOUT || fault == F_EIO)
                    s->broken = true;
            }
        } else if (req == TB_XDMA_IOCTL_UNREG && s->broken) {
            ++s->unreg_busy; // as the driver: until the link is closed
            return -EBUSY;
        } else if (req != TB_XDMA_IOCTL_REG && req != TB_XDMA_IOCTL_UNREG) {
            ++s->pool_calls;
        }
    }
    if (fault == F_TIMEOUT)
        return -ETIMEDOUT;
    if (fault == F_EIO)
        return -EIO;
    if (delay)
        usleep(delay * 1000);
    assert(!s->closed && "ioctl on a link its owner has closed");
    int rc = tb_xdma_fake_ioctl(fd, req, arg);
    std::lock_guard<std::mutex> lock(g_link_mu);
    if (req == TB_XDMA_IOCTL_EXCHANGE_REG && rc) {
        s->violations += rc == -EINVAL;
        s->broken = s->broken || rc != -EINVAL;
    } else if (req == TB_XDMA_IOCTL_EXCHANGE_REG) {
        s->armed = ((tb_xdma_xreg *)arg)->next_len != 0;
    } else if (req == TB_XDMA_IOCTL_REG && !rc) {
        s->registered = true;
    } else if (req == TB_XDMA_IOCTL_UNREG && !rc) {
        s->registered = false;
    } else if (req == TB_XDMA_IOCTL_UNREG && rc == -EBUSY) {
        ++s->unreg_busy; // a named receive target is still posted
    }
    return rc;
}
static bool link_pins_staging(MockDev *d)
{
    std::lock_guard<std::mutex> lock(g_link_mu);
    for (auto &e : g_links)
        if (e.second.dev == d && e.second.registered && !e.second.closed)
            return true;
    return false;
}

// ---------------------------------------------------------------- harness

static int thread_count()
{
    int n = 0;
    DIR *d = opendir("/proc/self/task");
    assert(d);
    while (struct dirent *e = readdir(d))
        n += e->d_name[0] != '.';
    closedir(d);
    return n;
}
// A joined thread can stay listed for a moment.
// A joined thread can stay listed in /proc for a moment after pthread_join
// returns, so a baseline is the lowest count seen over a short quiet period.
static int thread_baseline()
{
    int low = thread_count();
    for (int quiet = 0; quiet < 20; ++quiet) {
        usleep(500);
        const int n = thread_count();
        if (n < low) {
            low = n;
            quiet = 0;
        }
    }
    return low;
}
// On a loaded machine even that can include a thread on its way out, so fewer than the baseline is settled too.
static bool threads_settle(int want)
{
    for (int i = 0; i < 2000 && thread_count() > want; ++i)
        usleep(1000);
    return thread_count() <= want;
}
static ba_direct_params test_params()
{
    ba_direct_params p{};
    p.slot_bytes = 262144;
    p.ring_slots = 5;
    p.bell_sets = 64;
    p.wait_lines = BD_BELL_LINES;
    // Generous: the ranks here are jittered threads on a shared machine.
    // BD_TEST_HEARTBEAT=1 runs the whole suite with the host heartbeat: a beat
    // every millisecond and a dead-host window of eight full pauses, far longer
    // than a descheduled test thread, so no case may end in BD_FAIL_DEAD.
    const char *hb = getenv("BD_TEST_HEARTBEAT");
    // Keep test defaults inside the production 2 s fence budget (patience=8 s in
    // MockDev handles injected host delays unless a test explicitly tests limits).
    const uint32_t pause[4] = {64, 3, 3u << 18, hb && atoi(hb) ? 1u << 24 : 0};
    memcpy(p.wait_pause, pause, sizeof(pause));
    p.beat_us = 1000;
    p.xchg_timeout_ms = 20000;
    p.mark_timeout_ms = 20000;
    p.land_timeout_ms = 20000;
    // Run the whole suite in the one-submission mode with this set.
    const char *one = getenv("GGML_AGX_COMM_ONE_SUBMIT");
    p.one_submit = one && atoi(one) ? 1 : 0;
    const char *coherent = getenv("GGML_AGX_COMM_COHERENT_WAIT");
    p.coherent_wait = coherent && atoi(coherent) ? 1 : 0;
    const char *defer = getenv("GGML_AGX_COMM_DEFER");
    p.defer = defer && atoi(defer) ? 1 : 0;
    // Run the whole suite with the mark stored by the last copy (comm_copy_mark) with this set.
    const char *fuse = getenv("GGML_AGX_COMM_FUSE_MARK");
    p.fuse_mark = fuse && atoi(fuse) ? 1 : 0;
    // GGML_AGX_COMM_FAST_CHAIN=1, or any of its switches, runs the whole suite in the fast chained mode.
    // The short first lines of comm_wait_f come out of the wait's budget, and several cases here stall a
    // rank for most of that budget on purpose: eight such lines, unless the environment names the numbers.
    const ba_direct_params env = ba_direct_default_params();
    p.one_submit = p.one_submit || env.one_submit;
    p.fast_scan = env.fast_scan;
    p.fast_markless = env.fast_markless;
    p.fast_pin = env.fast_pin;
    if (env.fast_wait[0]) {
        const char *w = getenv("GGML_AGX_COMM_FAST_WAIT");
        const bool named = w && strchr(w, ',');
        p.fast_wait[0] = named ? env.fast_wait[0] : 8;
        p.fast_wait[1] = named ? env.fast_wait[1] : p.wait_pause[0];
    }
    return p;
}

struct Rank {
    int rank = 0;
    MockDev dev;
    ggml_backend backend{};
    tb_xdma_ctx *link = nullptr;
    int fd = -1;
    void *ctx = nullptr;
    int hello_rc = 1;
    bool started = false;
};
struct Pair {
    Rank r[2];
    int threads_before;
    Pair() : threads_before(0)
    {
        int fds[2];
        assert(socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0);
        for (int i = 0; i < 2; ++i) {
            r[i].rank = r[i].dev.rank = i;
            r[i].dev.rng = 1234 + (uint64_t)i;
            r[i].backend.iface.get_name = [](ggml_backend_t) { return "AGX0"; };
            r[i].backend.context = &r[i].dev;
            r[i].link = tb_xdma_from_fd(fds[i]);
            assert(r[i].link);
            close(fds[i]);
            r[i].fd = tb_xdma_fd(r[i].link);
            std::lock_guard<std::mutex> lock(g_link_mu);
            g_links[r[i].fd] = LinkState{};
            g_links[r[i].fd].dev = &r[i].dev;
        }
        threads_before = thread_baseline();
    }
    LinkState &link(int i)
    {
        std::lock_guard<std::mutex> lock(g_link_mu);
        return g_links[r[i].fd];
    }
    // The hooks in the order comm.cpp calls them.
    bool prepare(int i, const ba_direct_params &p)
    {
        Rank &k = r[i];
        // comm.cpp syncs the link before the first registered exchange.
        assert(tb_xdma_sync(k.link, 1000) == 0);
        size_t exported;
        {
            std::lock_guard<std::mutex> lock(g_link_mu);
            if (k.dev.drm_fd < 0)
                k.dev.drm_fd = open("/dev/null", O_RDWR | O_CLOEXEC);
            g_drm[k.dev.drm_fd] = &k.dev;
            exported = g_exported.size();
        }
        k.ctx = ba_comm_direct_prepare_params(&k.backend, i, k.fd, &p);
        {
            std::lock_guard<std::mutex> lock(g_link_mu);
            // The exported dma-buf descriptor is closed once registered.
            for (size_t j = exported; j < g_exported.size(); ++j) {
                assert(fcntl(g_exported[j], F_GETFD) < 0 && errno == EBADF);
                g_dmabufs.erase(g_exported[j]);
            }
        }
        return k.ctx != nullptr;
    }
    bool up(const ba_direct_params &p0, const ba_direct_params &p1, bool stats = false, bool start = true)
    {
        if (!prepare(0, p0) || !prepare(1, p1))
            return false;
        std::thread t[2];
        for (int i = 0; i < 2; ++i)
            t[i] = std::thread([&, i] {
                uint8_t tx[24], rx[24] = {};
                for (int j = 0; j < 24; ++j)
                    tx[j] = (uint8_t)(i * 100 + j);
                r[i].hello_rc = ba_comm_direct_exchange24(r[i].ctx, tx, rx, 5000);
                if (r[i].hello_rc == 0) {
                    for (int j = 0; j < 24; ++j)
                        assert(rx[j] == (uint8_t)((i ^ 1) * 100 + j));
                    // A second hello is refused without touching the link.
                    assert(ba_comm_direct_exchange24(r[i].ctx, tx, rx, 100) == -EINVAL);
                }
            });
        for (auto &x : t)
            x.join();
        if (r[0].hello_rc || r[1].hello_rc)
            return false;
        if (!start)
            return true;
        for (int i = 0; i < 2; ++i)
            r[i].started = ba_comm_direct_start(r[i].ctx, stats);
        return r[0].started && r[1].started;
    }
    ba_direct_counters counters(int i)
    {
        ba_direct_counters c{};
        assert(ba_comm_direct_counters(r[i].ctx, &c));
        return c;
    }
    // Teardown as comm.cpp does it: quiesce with the link open, close the
    // link, then free. `link_stays_open` is the host-staged fallback after
    // bootstrap #1, where no exchange ran and the link is used afterwards.
    void down(bool link_stays_open = false)
    {
        for (int i = 0; i < 2; ++i) {
            if (!r[i].ctx)
                continue;
            ba_comm_direct_quiesce(r[i].ctx);
            ba_comm_direct_quiesce(r[i].ctx); // idempotent
            LinkState l = link(i);
            // Nothing can touch the staging memory any more, and it is still there.
            assert(!r[i].dev.check && r[i].dev.staging.cpu_base && r[i].dev.staging_frees == 0);
            // UNREG succeeded unless an exchange failed or a named receive
            // target is still posted; then it was tried once and left alone.
            assert(l.registered == (l.broken || l.armed) && l.unreg_busy == (l.registered ? 1 : 0));
            if (link_stays_open)
                assert(!l.registered);
        }
        // No thread of the communicator is left.
        assert(threads_settle(threads_before));
        if (!link_stays_open)
            close_links();
        for (int i = 0; i < 2; ++i) {
            if (!r[i].ctx)
                continue;
            ba_comm_direct_free(r[i].ctx);
            r[i].ctx = nullptr;
            // Freed exactly once (unless a GPU job never retired: then the backend keeps it).
            if (!r[i].dev.job_timed_out)
                assert(!r[i].dev.staging.cpu_base && r[i].dev.staging_allocs == 1 && r[i].dev.staging_frees == 1);
            r[i].dev.staging_allocs = r[i].dev.staging_frees = 0;
        }
    }
    void close_links()
    {
        for (int i = 0; i < 2; ++i) {
            if (!r[i].link)
                continue;
            {
                std::lock_guard<std::mutex> lock(g_link_mu);
                g_links[r[i].fd].closed = true;
            }
            tb_xdma_close(r[i].link);
            r[i].link = nullptr;
        }
    }
    ~Pair()
    {
        down();
        close_links();
        std::lock_guard<std::mutex> lock(g_link_mu);
        for (int i = 0; i < 2; ++i) {
            g_links.erase(r[i].fd);
            g_drm.erase(r[i].dev.drm_fd);
        }
    }
};

// One reduction of a script. Both ranks run the same script.
enum Kind { K_PLAIN, K_STRIDED, K_UNMAPPED, K_MISALIGNED };
struct Op {
    ggml_type type = GGML_TYPE_F32;
    size_t n = 0;
    int inactive = -1; // the rank that did not compute this tensor
    Kind kind = K_PLAIN;
    bool sync_after = false;
    size_t n_rank1 = 0; // nonzero: rank 1 reduces this many elements instead
};
struct Tensor {
    uint8_t *mem = nullptr;
    size_t bytes = 0, stride = 0;
    ggml_tensor t{};
    bool registered = false;
};
constexpr size_t kGuard = 256;

static Tensor make_tensor(MockDev *dev, const Op &op, size_t n)
{
    Tensor x;
    const size_t es = type_size(op.type);
    x.stride = op.kind == K_STRIDED ? es * 3 : es;
    x.bytes = 2 * kGuard + std::max<size_t>(n, 1) * x.stride;
    x.mem = (uint8_t *)aligned_alloc(256, (x.bytes + 255) & ~(size_t)255);
    assert(x.mem);
    memset(x.mem, 0xa5, x.bytes);
    x.t.type = op.type;
    x.t.ne[0] = (int64_t)n;
    x.t.ne[1] = x.t.ne[2] = x.t.ne[3] = 1;
    x.t.nb[0] = x.stride;
    x.t.nb[1] = x.t.nb[2] = x.t.nb[3] = x.stride * n;
    x.t.data = x.mem + kGuard + (op.kind == K_MISALIGNED ? 2 : 0);
    if (op.kind != K_UNMAPPED) {
        std::lock_guard<std::mutex> lock(g_regions_mu);
        g_regions.push_back({x.mem, x.bytes, dev});
        x.registered = true;
    }
    return x;
}
static void free_tensor(Tensor &x)
{
    if (x.registered) {
        std::lock_guard<std::mutex> lock(g_regions_mu);
        g_regions.erase(std::remove_if(g_regions.begin(), g_regions.end(),
                                       [&](const Region &r) { return r.base == x.mem; }),
                        g_regions.end());
    }
    free(x.mem);
    x.mem = nullptr;
}
static void put(ggml_type type, uint8_t *p, float v)
{
    if (type == GGML_TYPE_F32) {
        memcpy(p, &v, 4);
    } else if (type == GGML_TYPE_F16) {
        _Float16 h = (_Float16)v;
        memcpy(p, &h, 2);
    } else {
        uint16_t b = tbx_f32_to_bf16(v);
        memcpy(p, &b, 2);
    }
}
// ba_direct_params.large_wire of the running case and its payload bytes per slot.
static uint32_t g_wire16 = 0;
static size_t g_wire_cap = 0;
static float round16(float v)
{
    if (g_wire16 == 2)
        return tbx_bf16_to_f32(tbx_f32_to_bf16(v));
    return (float)(_Float16)(v > 65504.0f ? 65504.0f : v < -65504.0f ? -65504.0f : v);
}
// What both ranks must hold after the reduction, from the CPU alone.
static void expect(const Op &op, uint32_t seed, size_t i, uint8_t *out)
{
    uint8_t a[4], b[4];
    put(op.type, a, op.inactive == 0 ? 0.0f : gen(0, seed, i));
    put(op.type, b, op.inactive == 1 ? 0.0f : gen(1, seed, i));
    if (op.type == GGML_TYPE_F32) {
        float x, y, s;
        memcpy(&x, a, 4);
        memcpy(&y, b, 4);
        if (g_wire16 && op.n * 4 > g_wire_cap) {
            x = round16(x);
            y = round16(y);
        }
        s = x + y;
        memcpy(out, &s, 4);
    } else if (op.type == GGML_TYPE_F16) {
        tbx_sum_f16_scalar((_Float16 *)(void *)out, (const _Float16 *)(void *)a, (const _Float16 *)(void *)b, 1);
    } else {
        tbx_sum_bf16_scalar((uint16_t *)(void *)out, (const uint16_t *)(void *)a, (const uint16_t *)(void *)b, 1);
    }
}

struct Result {
    long failed_at = -1; // script index whose allreduce returned false
    bool sync_ok = true;
    long verified = 0;
    double seconds = 0;
};
struct RunOpts {
    uint32_t seed0 = 0;
    long stop_rank1_after = -1; // rank 1 simply stops calling (the peer never arrives)
    unsigned main_jitter_us = 0;
    bool expect_gpu_fill = true;
    // The rank whose tensors nobody reads: at a sync_after it does nothing until the other rank has synchronized,
    // as an rpc-server that waits for its client's next command. `read` counts the other rank's synchronizations.
    int unread_rank = -1;
    std::atomic<long> *read = nullptr;
};

static Result run_rank(Rank &k, const std::vector<Op> &script, const RunOpts &o)
{
    Result res;
    auto t0 = Clock::now();
    std::vector<Tensor> live;
    std::vector<size_t> live_op;
    long syncs = 0;
    uint64_t rng = 99 + (uint64_t)k.rank;
    auto verify = [&] {
        for (size_t j = 0; j < live.size(); ++j) {
            const Op &op = script[live_op[j]];
            Tensor &x = live[j];
            const size_t n = (size_t)x.t.ne[0], es = type_size(op.type);
            const uint32_t seed = o.seed0 + (uint32_t)live_op[j];
            const uint8_t *data = (const uint8_t *)x.t.data;
            for (size_t i = 0; i < n; ++i) {
                uint8_t want[4];
                expect(op, seed, i, want);
                if (memcmp(data + i * x.stride, want, es)) {
                    fprintf(stderr, "rank %d op %zu element %zu of %zu differs\n", k.rank, live_op[j], i, n);
                    abort();
                }
                for (size_t g = es; g < x.stride; ++g)
                    assert(data[i * x.stride + g] == 0xa5); // between the elements of a view
            }
            for (const uint8_t *g = x.mem; g < data; ++g)
                assert(*g == 0xa5);
            for (const uint8_t *g = data + n * x.stride; g < x.mem + x.bytes; ++g)
                assert(*g == 0xa5);
            ++res.verified;
        }
    };
    auto drop = [&] {
        for (Tensor &x : live)
            free_tensor(x);
        live.clear();
        live_op.clear();
    };
    for (size_t idx = 0; idx < script.size(); ++idx) {
        const Op &op = script[idx];
        if (k.rank == 1 && o.stop_rank1_after >= 0 && (long)idx >= o.stop_rank1_after)
            break;
        const size_t n = k.rank == 1 && op.n_rank1 ? op.n_rank1 : op.n;
        const uint32_t seed = o.seed0 + (uint32_t)idx;
        Tensor x = make_tensor(&k.dev, op, n);
        const bool active = op.inactive != k.rank;
        x.t.flags = active ? GGML_TENSOR_FLAG_COMPUTE : 0;
        const bool on_gpu = op.type == GGML_TYPE_F32 && op.kind == K_PLAIN && n && o.expect_gpu_fill;
        if (on_gpu) {
            // The partial result does not exist yet when allreduce is called.
            ba_args fill{};
            fill.buffers[0] = (uint64_t)(uintptr_t)x.t.data ^ kGpuBias;
            fill.push[BD_P_COUNT] = (uint32_t)n;
            fill.push[2] = seed;
            fill.push[3] = (uint32_t)k.rank;
            fill.push[4] = active ? 0 : 1; // an inactive rank holds NaN
            fill.groups[0] = (uint32_t)((n + 31) / 32);
            fill.groups[1] = fill.groups[2] = 1;
            if (!ba_enqueue(&k.backend, "test_fill", &fill)) {
                free_tensor(x);
                res.failed_at = (long)idx;
                break;
            }
        } else {
            for (size_t i = 0; i < n; ++i)
                put(op.type, (uint8_t *)x.t.data + i * x.stride, active ? gen(k.rank, seed, i) : NAN);
        }
        live.push_back(x);
        live_op.push_back(idx);
        // rpc-server passes a tensor that lives only for the call.
        ggml_tensor *scratch = new ggml_tensor(x.t);
        bool ok = ba_comm_direct_allreduce(k.ctx, &scratch);
        memset((void *)scratch, 0xee, sizeof(*scratch));
        delete scratch;
        if (!ok) {
            res.failed_at = (long)idx;
            break;
        }
        if (o.main_jitter_us) {
            rng = mix(rng);
            if (rng % 16 == 0)
                usleep((useconds_t)((rng >> 8) % o.main_jitter_us));
        }
        if (op.sync_after) {
            ++syncs;
            if (k.rank == o.unread_rank)
                while (o.read->load() >= 0 && o.read->load() < syncs)
                    usleep(200);
            const bool ok = ba_synchronize(&k.backend);
            if (o.read && k.rank != o.unread_rank)
                o.read->store(ok ? syncs : -1);
            if (!ok) {
                res.sync_ok = false;
                break;
            }
            verify();
            drop();
        }
    }
    if (res.sync_ok && !ba_synchronize(&k.backend))
        res.sync_ok = false;
    if (res.sync_ok && res.failed_at < 0)
        verify();
    // If a job timed out, it stays live on the mock GPU until completion: retain
    // tensor buffers on MockDev (as production keeps GPU bindings live until VM
    // teardown) so a timed-out job never touches unmapped memory.
    if (!k.dev.job_timed_out) {
        std::lock_guard<std::mutex> lock(k.dev.mu);
        k.dev.wait_jobs(1);
    }
    bool gpu_busy = false;
    {
        std::lock_guard<std::mutex> lock(k.dev.qmu);
        gpu_busy = !k.dev.jobs.empty();
    }
    if (gpu_busy) {
        std::lock_guard<std::mutex> lock(k.dev.mu);
        for (Tensor &x : live) {
            k.dev.retained.push_back({x.mem, x.registered});
            x.mem = nullptr;
            x.registered = false;
        }
        live.clear();
        live_op.clear();
    } else {
        drop();
    }
    res.seconds = since(t0);
    return res;
}
static void run_both(Pair &p, const std::vector<Op> &script, const RunOpts &o, Result out[2])
{
    std::thread t[2];
    for (int i = 0; i < 2; ++i)
        t[i] = std::thread([&, i] { out[i] = run_rank(p.r[i], script, o); });
    for (auto &x : t)
        x.join();
}
// How a script must have split between the GPU path and host chunks.
static void expected_split(const std::vector<Op> &script, const ba_direct_params &p, uint64_t *gpu, uint64_t *host)
{
    const size_t cap = p.slot_bytes - (p.check ? BD_FRAME : 0);
    *gpu = *host = 0;
    for (const Op &op : script) {
        const size_t es = type_size(op.type), bytes = op.n * es;
        if (!bytes)
            continue;
        if (op.type == GGML_TYPE_F32 && op.kind == K_PLAIN && bytes <= cap)
            ++*gpu;
        else
        {
            const size_t per = cap / (op.type == GGML_TYPE_F32 && p.large_wire && bytes > cap ? 2 : es);
            *host += (op.n + per - 1) / per;
        }
    }
}
static void expect_clean(Pair &p, const std::vector<Op> &script, const ba_direct_params &prm, Result res[2])
{
    uint64_t gpu, host;
    expected_split(script, prm, &gpu, &host);
    for (int i = 0; i < 2; ++i) {
        assert(res[i].failed_at < 0 && res[i].sync_ok);
        ba_direct_counters c = p.counters(i);
        assert(c.error == 0 && c.gpu == gpu && c.host_chunks == host && c.exchanges == gpu + host);
        LinkState &l = p.link(i);
        assert(l.violations == 0 && !l.broken && l.exchanges == (long)(gpu + host) + 1);
        assert(l.max_len <= TB_XDMA_XREG_MAX_BYTES && l.max_len <= prm.slot_bytes);
        assert(l.pool_calls == 0); // never a pool ioctl from this layer
        assert(!p.r[i].dev.job_timed_out && !p.r[i].dev.failed && p.r[i].dev.wait_limit == 0);
        // Every frame is accounted for as placed directly or copied.
        assert(c.rx_direct + c.rx_copied >= c.exchanges);
    }
}

// ---------------------------------------------------------------- cases

// Thousands of decode-sized reductions, a synchronize per "token", jitter on
// every thread. The sums must be the CPU reference bit for bit.
static void test_decode(const char *name, ba_direct_params prm, int tokens, bool blocking_enqueue,
                        unsigned fence_slots)
{
    auto t0 = Clock::now();
    Pair p;
    for (int i = 0; i < 2; ++i) {
        p.r[i].dev.jitter_us = 150;
        p.r[i].dev.drain_on_enqueue = blocking_enqueue;
        p.r[i].dev.fence_slots = fence_slots;
    }
    assert(p.up(prm, prm, true));
    std::vector<Op> script;
    for (int t = 0; t < tokens; ++t)
        for (int j = 0; j < 80; ++j) {
            Op op;
            op.n = 5120;
            op.sync_after = j == 79;
            script.push_back(op);
        }
    RunOpts o;
    o.main_jitter_us = 100;
    Result res[2];
    run_both(p, script, o, res);
    expect_clean(p, script, prm, res);
    for (int i = 0; i < 2; ++i) {
        assert(res[i].verified == (long)script.size());
        assert(p.r[i].dev.checks >= tokens);
        if (fence_slots)
            assert(p.r[i].dev.max_outstanding <= (long)fence_slots);
    }
    ba_direct_counters c = p.counters(0);
    printf("ok %-28s %zu reductions, %.1f s, named targets %lu, late slots %lu, max wait lines %u\n", name,
           script.size(), since(t0), (unsigned long)c.named, (unsigned long)c.late, c.max_spins);
}

// comm_copy_mark: the last copy of a reduction also stores the mark. The decode of the Pair (two reductions per
// layer, 104 of 6656 elements per token) with the kernel on the ranks of `fused`, and a pack without it on the
// ranks of `old_pack` (bit i: rank i). The sums must be the CPU reference bit for bit, and a rank that fuses must
// run one launch less per reduction and never a comm_mark.
static void test_fused_mark(const char *name, ba_direct_params prm, int fused, int old_pack, int tokens)
{
    auto t0 = Clock::now();
    Pair p;
    ba_direct_params q[2] = {prm, prm};
    for (int i = 0; i < 2; ++i) {
        p.r[i].dev.jitter_us = 150;
        if ((old_pack >> i) & 1)
            p.r[i].dev.missing.insert({"comm_copy_mark", "comm_copy_mark_c"});
        q[i].fuse_mark = (fused >> i) & 1;
        // The mark is the subject here, also when the environment runs the suite without one (test_fast_fused).
        q[i].fast_markless = 0;
    }
    assert(p.up(q[0], q[1], true));
    for (Rank &k : p.r) {
        // Chained submission has run its start-up test, with the kernels of this rank.
        const bool fuses = k.dev.n_copy_mark + k.dev.n_copy_mark_c != 0, copies = k.dev.n_copy + k.dev.n_mark != 0;
        const bool on = ((fused >> k.rank) & 1) && !((old_pack >> k.rank) & 1);
        assert(p.counters(k.rank).chained == (prm.one_submit != 0));
        assert(fuses == (prm.one_submit && on) && copies == (prm.one_submit && !on));
        k.dev.launches = k.dev.n_copy = k.dev.n_mark = k.dev.n_copy_mark = k.dev.n_copy_mark_c = 0;
    }
    std::vector<Op> script;
    for (int t = 0; t < tokens; ++t)
        for (int j = 0; j < 104; ++j) {
            Op op;
            op.n = 6656;
            op.sync_after = j == 103;
            script.push_back(op);
        }
    RunOpts o;
    o.main_jitter_us = 100;
    Result res[2];
    run_both(p, script, o, res);
    expect_clean(p, script, prm, res);
    const long n = (long)script.size();
    for (int i = 0; i < 2; ++i) {
        MockDev &d = p.r[i].dev;
        const bool on = ((fused >> i) & 1) && !((old_pack >> i) & 1);
        assert(res[i].verified == n);
        assert(d.n_copy_mark + d.n_copy_mark_c == (on ? n : 0) && d.n_mark == (on ? 0 : n) && d.n_copy == (on ? 0 : n));
        // The variant follows the data kernels (GGML_AGX_COMM_COHERENT).
        assert(prm.coherent_data ? d.n_copy_mark == 0 : d.n_copy_mark_c == 0);
        // test_fill, copy and mark, wait, add.
        assert(d.launches == n * (on ? 4 : 5));
        if (prm.one_submit)
            assert(p.counters(i).chained && d.max_job_marks <= (long)std::max(4u, std::min(prm.ring_slots, prm.bell_sets)));
    }
    ba_direct_counters c = p.counters(0);
    printf("ok %-28s %ld reductions, %.1f s, launches per reduction %ld / %ld, late slots %lu / %lu, GPU jobs %lu / %lu\n",
           name, n, since(t0), p.r[0].dev.launches.load() / n - 1, p.r[1].dev.launches.load() / n - 1,
           (unsigned long)c.late, (unsigned long)p.counters(1).late, (unsigned long)c.jobs,
           (unsigned long)p.counters(1).jobs);
}

// One word of every copy reaches memory after the mark: at each position of small slots, and at every position
// within a block of the host's first look (comm_fast.h) in a decode-sized one. A look that missed the word would
// send BD_EMPTY, and the peer's sum would not be the reference.
static void test_late_word(const char *name, const ba_direct_params &prm)
{
    auto t0 = Clock::now();
    static const size_t sizes[] = {1, 2, 15, 16, 17, 31, 32, 33, 47, 48, 49, 6656};
    unsigned long late = 0, total = 0;
    unsigned land_us = 300;
    for (size_t k = 0; k < sizeof(sizes) / sizeof(sizes[0]);) {
        const size_t n = sizes[k];
        Pair p;
        for (int i = 0; i < 2; ++i) {
            p.r[i].dev.land_late_us = land_us;
            // 97 is odd: the late word of a large slot visits every position of a 16-word block.
            p.r[i].dev.late_step = n > 64 ? 97 : 1;
        }
        assert(p.up(prm, prm));
        std::vector<Op> script(n > 64 ? 160 : 2 * n);
        for (Op &op : script)
            op.n = n;
        Result res[2];
        run_both(p, script, RunOpts{}, res);
        expect_clean(p, script, prm, res);
        // Without the mark the host goes by the first word of a slot, and a slot of one word is never incomplete then.
        const bool counts[2] = {n > 1 || !(p.counters(0).fast & BD_FAST_MARKLESS),
                                n > 1 || !(p.counters(1).fast & BD_FAST_MARKLESS)};
        // On a loaded machine the host may look at both slots of a short script after the word has landed.
        if (!((p.counters(0).late || !counts[0]) && (p.counters(1).late || !counts[1])) && land_us < 100000) {
            land_us *= 4;
            continue;
        }
        land_us = 300;
        ++k;
        for (int i = 0; i < 2; ++i) {
            assert(res[i].verified == (long)script.size());
            assert(p.counters(i).late > 0 || !counts[i]);
            late += p.counters(i).late;
            total += script.size();
        }
    }
    printf("ok %-28s %zu slot sizes, %.1f s, late slots %lu of %lu\n", name, sizeof(sizes) / sizeof(sizes[0]), since(t0), late, total);
}

// Chained submission (GGML_AGX_COMM_ONE_SUBMIT=1).
static ba_direct_params chain_params(uint32_t ring)
{
    ba_direct_params p = test_params();
    p.one_submit = p.defer = 1;
    p.ring_slots = ring;
    p.slot_bytes = 32768;
    return p;
}
// The fast chained mode with exactly these mechanisms (BD_FAST_*), whatever the environment selects. Where a
// mark stays it is the one the environment selects (GGML_AGX_COMM_FUSE_MARK): test_fast_fused has both.
constexpr uint32_t kFastGpu = BD_FAST_SCAN | BD_FAST_MARKLESS | BD_FAST_WAIT; // all but the pin
static ba_direct_params fast_params(uint32_t ring, uint32_t what)
{
    ba_direct_params p = chain_params(ring);
    p.coherent_wait = 0; // comm_wait_c has no short lines: test_fast_degraded
    p.fast_scan = (what & BD_FAST_SCAN) != 0;
    p.fast_markless = (what & BD_FAST_MARKLESS) != 0;
    p.fast_wait[0] = what & BD_FAST_WAIT ? 8 : 0;
    p.fast_wait[1] = what & BD_FAST_WAIT ? p.wait_pause[0] : 0;
    p.fast_pin = (what & BD_FAST_PIN) != 0;
    return p;
}
// What a rank must have run since its device was made, by what it reports: no comm_mark at all without
// the mark, one for every reduction (and for the four rounds of the start-up test) with it, and
// comm_wait_f for every wait or for none.
// `retried`: start-up tests without the mark that this GPU failed before the one that passed.
static void expect_fast(Pair &p, int rank, uint32_t want, long retried = 0)
{
    const ba_direct_counters c = p.counters(rank);
    MockDev &d = p.r[rank].dev;
    if ((c.fast & ~BD_FAST_PIN) != want)
        fprintf(stderr, "rank %d: fast mechanisms 0x%x in effect, expected 0x%x\n", rank, c.fast, want);
    assert((c.fast & ~BD_FAST_PIN) == want);
    assert(c.chained || !c.fast);
    // And what a tool is told (bench_one_submit).
    assert(ba_comm_direct_mode(p.r[rank].ctx) == (1u | (c.chained ? 2u : 0u) | c.fast << 8));
    const long probes = c.chained ? 4 : 0;
    assert(d.marks == (want & BD_FAST_MARKLESS ? 0 : probes + (long)c.gpu));
    assert(d.waits == probes * (1 + retried) + (long)c.gpu);
    assert(d.fine_waits == (want & BD_FAST_WAIT ? d.waits.load() : 0));
}
static void expect_chained(Pair &p, int rank, const ba_direct_params &prm)
{
    assert(p.counters(rank).chained);
    // Never more than the ring inside one job (once_per_job checks the slots themselves), and really more than one.
    assert(p.r[rank].dev.max_job_marks <= (long)std::max(4u, std::min(prm.ring_slots, prm.bell_sets)));
}

// A rank whose tensors nobody reads never synchronizes. When its caller leaves
// the last marks of a graph in an open packet, only the comm thread can submit
// them, and the rank that is read waits for them on the GPU. `lengths`: one
// graph each, in reductions, with a read on the other rank after each. This is
// how sparse cuts hung on two Macs: 162 reductions handed, the last cut at 160.
static void test_unread_rank(const char *name, ba_direct_params prm, const std::vector<int> &lengths, int unread,
                             size_t wide_launches = 0)
{
    auto t0 = Clock::now();
    Pair p;
    for (int i = 0; i < 2; ++i) {
        p.r[i].dev.jitter_us = 60;
        p.r[i].dev.wide_launches = wide_launches;
    }
    assert(p.up(prm, prm));
    std::vector<Op> script;
    for (int n : lengths)
        for (int j = 0; j < n; ++j) {
            Op op;
            op.n = 1331;
            op.sync_after = j == n - 1;
            script.push_back(op);
        }
    std::atomic<long> read{0};
    RunOpts o;
    o.seed0 = 7100;
    o.unread_rank = unread;
    o.read = &read;
    Result res[2];
    run_both(p, script, o, res);
    expect_clean(p, script, prm, res);
    uint64_t flushes = 0;
    for (int i = 0; i < 2; ++i) {
        if (prm.one_submit)
            expect_chained(p, i, prm);
        assert(res[i].verified == (long)script.size());
        flushes += p.counters(i).flushes;
    }
    printf("ok %-28s %zu graphs, %zu reductions, %.1f s, GPU jobs %lu and %lu, %lu by the comm threads\n", name,
           lengths.size(), script.size(), since(t0), (unsigned long)p.counters(0).jobs,
           (unsigned long)p.counters(1).jobs, (unsigned long)flushes);
}

// Prefill and decode in one run: tensors too large for a slot (host chunks)
// between short and long runs of GPU-path reductions. The host path has to get
// the open marks out before it waits for them. mode[i]: whether rank i chains;
// the wire does not depend on it, so the two ranks need not agree.
static void test_prefill_decode(const char *name, ba_direct_params prm, const bool chain[2], size_t wide_launches,
                                unsigned fence_slots, int unread)
{
    auto t0 = Clock::now();
    Pair p;
    ba_direct_params q[2] = {prm, prm};
    for (int i = 0; i < 2; ++i) {
        q[i].one_submit = chain[i];
        p.r[i].dev.jitter_us = 60;
        p.r[i].dev.wide_launches = wide_launches;
        p.r[i].dev.fence_slots = fence_slots;
    }
    assert(p.up(q[0], q[1]));
    const size_t slot = prm.slot_bytes / 4;
    std::vector<Op> script;
    auto add = [&](size_t n, bool sync = false) {
        Op op;
        op.n = n;
        op.sync_after = sync;
        script.push_back(op);
    };
    const int rounds = std::max(2, 6 * scale() / 100);
    for (int r = 0; r < rounds; ++r) {
        for (int part = 0; part < 6; ++part) { // a prompt in batches of many tokens
            for (int j = 0; j < part * 3 % 7; ++j)
                add(1024 + (size_t)j);
            add(3 * slot + 77);
            add(slot + 1);
        }
        add(900, r % 2 == 0);
        for (int j = 0; j < 104; ++j) // one token of a 52-layer model
            add(1331, j == 103);
    }
    std::atomic<long> read{0};
    RunOpts o;
    o.seed0 = 300;
    o.main_jitter_us = 60;
    o.unread_rank = unread;
    o.read = unread >= 0 ? &read : nullptr;
    Result res[2];
    run_both(p, script, o, res);
    expect_clean(p, script, prm, res);
    for (int i = 0; i < 2; ++i) {
        assert(p.counters(i).chained == chain[i]);
        if (chain[i])
            expect_chained(p, i, prm);
    }
    printf("ok %-28s %zu reductions, %lu host chunks, %.1f s, GPU jobs %lu and %lu\n", name, script.size(),
           (unsigned long)p.counters(0).host_chunks, since(t0), (unsigned long)p.counters(0).jobs,
           (unsigned long)p.counters(1).jobs);
}

// A run that starts with host-path reductions, as a long first prompt does:
// they leave no mark. The first GPU-path reduction behind them has to be waited
// for like any other, here longer than a marked slot may take to land.
static void test_host_path_first(bool chain, const ba_direct_params *with = nullptr)
{
    Pair p;
    ba_direct_params prm = with ? *with : chain_params(5);
    prm.one_submit = chain;
    prm.land_timeout_ms = 500;
    assert(p.up(prm, prm));
    std::vector<Op> script(12);
    for (size_t i = 0; i < script.size(); ++i)
        script[i].n = i < 3 ? 3 * prm.slot_bytes / 4 : 2000;
    std::vector<Op> prompt(script.begin(), script.begin() + 3), token(script.begin() + 3, script.end());
    Result res[2];
    run_both(p, prompt, RunOpts{}, res);
    p.r[0].dev.stall_fill_ms = 2000; // the layer in front of the first GPU-path reduction
    RunOpts o;
    o.seed0 = 50;
    run_both(p, token, o, res);
    expect_clean(p, script, prm, res);
    // A mark taken too early would have run into the landing limit above. With a mark of its own no slot is even
    // late; the copy that stores the mark itself may do so before its words, and without the mark the host follows
    // the copy and may well see it land.
    for (int i = 0; i < 2; ++i)
        assert(p.counters(i).late == 0 || prm.fuse_mark || (p.counters(i).fast & BD_FAST_MARKLESS));
    printf("ok first GPU-path reduction after host-path ones waits for its %s, %s\n",
           p.counters(0).fast & BD_FAST_MARKLESS ? "copy" : "mark", !chain ? "deferred" : with ? "fast chain" : "chained");
}

// How a 104-reduction token is packed when the caller runs ahead of the GPU:
// the first exchange is held back until everything is enqueued. The first two
// marks go out at once so that the GPU never starves, then whole rings.
static void test_chain_packing(uint32_t ring, bool chain, uint32_t fast = 0)
{
    Pair p;
    ba_direct_params prm = fast ? fast_params(ring, fast) : chain_params(ring);
    prm.one_submit = chain;
    prm.xchg_timeout_ms = 20000;
    p.r[0].dev.job_timeout_ms = p.r[1].dev.job_timeout_ms = 20000;
    assert(p.up(prm, prm));
    {
        LinkState &l = p.link(0);
        std::lock_guard<std::mutex> lock(g_link_mu);
        l.fault = F_DELAY;
        l.fault_at = 2; // hello + the first reduction
        l.delay_ms = 1200; // long enough to enqueue the whole token, also with a sanitizer on a loaded machine
    }
    std::vector<Op> script(104);
    for (Op &op : script)
        op.n = 256;
    RunOpts o;
    o.expect_gpu_fill = false;
    Result res[2];
    run_both(p, script, o, res);
    expect_clean(p, script, prm, res);
    const uint64_t cap = std::min(prm.ring_slots, prm.bell_sets);
    for (int i = 0; i < 2; ++i) {
        // Marks 1 and 2, full rings of the other 102, the tail with the last wait. Deferred: every mark, and the tail.
        const uint64_t want = chain ? 2 + 102 / cap + 1 : 104 + 1;
        const uint64_t jobs = p.counters(i).jobs;
        if (jobs != want)
            fprintf(stderr, "rank %d ring %u: %lu GPU jobs, expected %lu\n", i, ring, (unsigned long)jobs,
                    (unsigned long)want);
        assert(jobs == want);
        assert(!chain || p.r[i].dev.max_job_marks == (long)std::max<uint64_t>(cap, 4)); // 4: the start-up test
    }
    if (fast)
        for (int i = 0; i < 2; ++i)
            expect_fast(p, i, fast);
    printf("ok 104 queued reductions, ring %2u, %s: %lu GPU jobs\n", ring,
           !chain ? "deferred" : fast ? "fast chain" : "chained ", (unsigned long)p.counters(0).jobs);
}

// A GPU that shows a job's stores only when the job ends (G16S), or a target
// without joined streams: the start-up test finds out, and the rank defers.
static void test_chain_fallback(bool visible, bool can_chain, bool fused, const ba_direct_params *with = nullptr)
{
    Pair p;
    for (int i = 0; i < 2; ++i) {
        p.r[i].dev.midjob_visible = visible;
        p.r[i].dev.can_chain = can_chain;
    }
    ba_direct_params prm = with ? *with : chain_params(5);
    prm.defer = 0; // chaining implies it, and so does the fallback
    prm.fuse_mark = fused;
    assert(p.up(prm, prm));
    // The start-up test's own wait ran out, once, and nothing else may. The fast chained mode tries again
    // with the mark, and then with the plain wait, before it gives chaining up.
    const long tries = 1 + (prm.fast_markless ? 1 : 0) + (prm.fast_wait[0] && !prm.coherent_wait ? 1 : 0);
    for (int i = 0; i < 2; ++i)
        assert(p.r[i].dev.wait_limit.exchange(0) == (visible || !can_chain ? 0 : tries));
    std::vector<Op> script(300);
    for (size_t i = 0; i < script.size(); ++i) {
        script[i].n = 700 + i;
        script[i].sync_after = i % 100 == 99;
    }
    Result res[2];
    run_both(p, script, RunOpts{}, res);
    expect_clean(p, script, prm, res);
    for (int i = 0; i < 2; ++i)
        assert(!p.counters(i).chained && !p.counters(i).fast && !p.r[i].dev.wide && p.r[i].dev.defer &&
               (p.r[i].dev.n_mark == 0) == fused);
    printf("ok %s falls back to deferred: %s%s\n", with ? "the fast chained mode" : "chained submission",
           can_chain ? "stores invisible inside a job" : "no joined streams on this target", fused ? ", fused mark" : "");
}

// comm_wait_c on a GPU whose coherent loads see the host's store, and on one
// that keeps serving its first copy of the line: the fresh lines still work.
static void test_one_line_wait(bool stale)
{
    Pair p;
    ba_direct_params prm = chain_params(8);
    prm.coherent_wait = 1;
    for (int i = 0; i < 2; ++i)
        p.r[i].dev.stale_launches = stale ? 200 : 0;
    assert(p.up(prm, prm));
    std::vector<Op> script(400);
    for (size_t i = 0; i < script.size(); ++i) {
        script[i].n = 300;
        script[i].sync_after = i % 80 == 79;
    }
    Result res[2];
    run_both(p, script, RunOpts{}, res);
    expect_clean(p, script, prm, res);
    const uint64_t polled = p.counters(0).polled + p.counters(1).polled;
    assert(stale ? polled == 0 : polled > 0);
    printf("ok one-line wait, %s: %lu of %zu rings seen there\n",
           stale ? "line held by the GPU" : "coherent line", (unsigned long)polled, 2 * script.size());
}


// ---------------------------------------------------------------- the fast chained mode

// Graphs of reductions around the sizes where the slot scan changes its step, every second one behind a
// prompt in host chunks, and a read after each.
static std::vector<Op> fast_script(const ba_direct_params &prm, int graphs)
{
    std::vector<Op> script;
    auto add = [&](size_t n, bool sync = false) {
        Op op;
        op.n = n;
        op.sync_after = sync;
        script.push_back(op);
    };
    const size_t slot = (prm.slot_bytes - (prm.check ? BD_FRAME : 0)) / 4;
    for (int g = 0; g < graphs; ++g) {
        if (g % 2 == 0) {
            add(3 * slot + 77);
            add(slot + 1);
        }
        for (size_t n : {size_t(1), size_t(15), size_t(16), size_t(17), size_t(31), size_t(32), size_t(33),
                         size_t(255), size_t(256), size_t(257), slot - 1, slot})
            add(n);
        for (int j = 0; j < 60; ++j)
            add(1331 + (size_t)(j % 7), j == 59);
    }
    return script;
}

// Both ranks with settings of their own: the mechanisms are local, and the wire does not show them.
// want[i]: what must be in effect on rank i.
static void test_fast_pair(const char *name, const ba_direct_params &q0, const ba_direct_params &q1, uint32_t want0,
                           uint32_t want1, int graphs = 2)
{
    auto t0 = Clock::now();
    const ba_direct_params q[2] = {q0, q1};
    const uint32_t want[2] = {want0, want1};
    Pair p;
    for (int i = 0; i < 2; ++i)
        p.r[i].dev.jitter_us = 60;
    assert(p.up(q[0], q[1], true));
    const std::vector<Op> script = fast_script(q[0], graphs);
    RunOpts o;
    o.seed0 = 4200;
    o.main_jitter_us = 60;
    Result res[2];
    run_both(p, script, o, res);
    expect_clean(p, script, q[0], res);
    for (int i = 0; i < 2; ++i) {
        assert(res[i].verified == (long)script.size());
        assert(p.counters(i).chained == (q[i].one_submit != 0));
        if (q[i].one_submit)
            expect_chained(p, i, q[i]);
        expect_fast(p, i, want[i]);
    }
    printf("ok %-46s %zu reductions, %.1f s, late slots %lu and %lu, max wait lines %u and %u\n", name, script.size(),
           since(t0), (unsigned long)p.counters(0).late, (unsigned long)p.counters(1).late, p.counters(0).max_spins,
           p.counters(1).max_spins);
}

// The copy lands in pieces, whichever piece comes last, with a mark to be late for and without one.
static void test_fast_late()
{
    auto t0 = Clock::now();
    long cases = 0;
    for (uint32_t what : {BD_FAST_SCAN, BD_FAST_MARKLESS, BD_FAST_SCAN | BD_FAST_MARKLESS, kFastGpu})
        for (unsigned pick = 0; pick < 8; ++pick) {
            Pair p;
            ba_direct_params prm = fast_params(8, what);
            for (int i = 0; i < 2; ++i) {
                p.r[i].dev.land_late_us = 200;
                p.r[i].dev.late_pick = pick;
            }
            assert(p.up(prm, prm));
            std::vector<Op> script(64);
            for (size_t i = 0; i < script.size(); ++i) {
                script[i].n = i % 8 == 7 ? 1 + i / 8 * 5 : 3000 + i; // a few of less than three steps, too
                script[i].sync_after = i % 32 == 31;
            }
            RunOpts o;
            o.seed0 = 5200 + pick;
            Result res[2];
            run_both(p, script, o, res);
            expect_clean(p, script, prm, res);
            for (int i = 0; i < 2; ++i) {
                expect_fast(p, i, what);
                // A mark is there before the late words. Without one the host goes by the first word of the
                // slot: when that one is late, all the others may be there with it.
                if (!(what & BD_FAST_MARKLESS) || pick == 0 || pick == 2 || pick == 4 || pick == 6)
                    assert(p.counters(i).late > 0);
            }
            ++cases;
        }
    printf("ok fast chain: a copy that lands in pieces is waited for, %ld cases, %.1f s\n", cases, since(t0));
}

// What the mechanisms fall back to, one at a time.
static void test_fast_degraded()
{
    std::vector<Op> script(160);
    for (size_t i = 0; i < script.size(); ++i) {
        script[i].n = 900 + 13 * i;
        script[i].sync_after = i % 80 == 79;
    }
    {
        // A pack built before comm_wait_f on one rank.
        Pair p;
        ba_direct_params prm = fast_params(8, kFastGpu);
        p.r[0].dev.missing.insert("comm_wait_f");
        assert(p.up(prm, prm));
        Result res[2];
        run_both(p, script, RunOpts{}, res);
        expect_clean(p, script, prm, res);
        expect_fast(p, 0, BD_FAST_SCAN | BD_FAST_MARKLESS);
        expect_fast(p, 1, kFastGpu);
        printf("ok fast chain with a pack that has no comm_wait_f: the plain wait, the rest as asked\n");
    }
    {
        // The one-line wait was asked for as well: it has no short lines, and it stays.
        Pair p;
        ba_direct_params prm = fast_params(8, kFastGpu);
        prm.coherent_wait = 1;
        assert(p.up(prm, prm));
        Result res[2];
        run_both(p, script, RunOpts{}, res);
        expect_clean(p, script, prm, res);
        for (int i = 0; i < 2; ++i)
            expect_fast(p, i, BD_FAST_SCAN | BD_FAST_MARKLESS);
        assert(p.counters(0).polled + p.counters(1).polled > 0);
        printf("ok fast chain with comm_wait_c: that wait stays, the rest as asked\n");
    }
    {
        // A GPU that shows a copy to the host only once the launch behind it has run. Behind a copy without
        // a mark that is the wait, which nobody ends: the start-up test fails, once, and the mark stays.
        // The mark is comm_mark here, the launch such a GPU needs (the one in the copy: test_fast_fused).
        Pair p;
        ba_direct_params prm = fast_params(8, kFastGpu);
        prm.fuse_mark = 0;
        p.r[1].dev.copy_needs_next = true;
        // Long enough behind the mark for a host on a busy machine to look in between at least once.
        p.r[1].dev.land_late_us = 200;
        assert(p.up(prm, prm));
        assert(p.r[0].dev.wait_limit == 0 && p.r[1].dev.wait_limit.exchange(0) == 1);
        Result res[2];
        run_both(p, script, RunOpts{}, res);
        expect_clean(p, script, prm, res);
        expect_fast(p, 0, kFastGpu);
        expect_fast(p, 1, BD_FAST_SCAN | BD_FAST_WAIT, 1);
        assert(p.counters(1).late > 0); // on that GPU the mark is always there first
        printf("ok fast chain on a GPU that needs comm_mark behind a copy: the mark stays, the rest as asked\n");
    }
    {
        // No store visible inside a job at all, as on G16S: three start-up tests, then deferred.
        const ba_direct_params prm = fast_params(5, kFastGpu);
        test_chain_fallback(false, true, prm.fuse_mark != 0, &prm);
        test_chain_fallback(true, false, prm.fuse_mark != 0, &prm);
    }
}

// GGML_AGX_COMM_FUSE_MARK together with the fast chained mode. Markless takes the place of the mark, whichever
// kernel would have stored it. Where the mark stays, because markless was not asked for or the GPU refused it,
// it is the mark the settings select, with the other mechanisms around it.
static void test_fast_fused()
{
    std::vector<Op> script(160);
    for (size_t i = 0; i < script.size(); ++i) {
        script[i].n = 900 + 13 * i;
        script[i].sync_after = i % 80 == 79;
    }
    auto in_copy = [](MockDev &d) { return d.n_copy_mark + d.n_copy_mark_c; };
    {
        // Both asked for: neither comm_mark nor comm_copy_mark is ever launched, not in the start-up test either.
        Pair p;
        ba_direct_params prm = fast_params(8, kFastGpu);
        prm.fuse_mark = 1;
        assert(p.up(prm, prm));
        Result res[2];
        run_both(p, script, RunOpts{}, res);
        expect_clean(p, script, prm, res);
        for (int i = 0; i < 2; ++i) {
            MockDev &d = p.r[i].dev;
            expect_fast(p, i, kFastGpu);
            assert(d.marks == 0 && d.n_mark == 0 && in_copy(d) == 0 && d.n_copy == 4 + (long)p.counters(i).gpu);
        }
        printf("ok fast chain with the fused mark asked for as well: no mark at all, the slot is the sign\n");
    }
    {
        // The mark in the copy with the scan and comm_wait_f around it; rank 1 has a pack without comm_copy_mark.
        Pair p;
        ba_direct_params prm = fast_params(8, BD_FAST_SCAN | BD_FAST_WAIT);
        prm.fuse_mark = 1;
        p.r[1].dev.missing.insert({"comm_copy_mark", "comm_copy_mark_c"});
        assert(p.up(prm, prm));
        Result res[2];
        run_both(p, script, RunOpts{}, res);
        expect_clean(p, script, prm, res);
        for (int i = 0; i < 2; ++i) {
            MockDev &d = p.r[i].dev;
            const long marks = 4 + (long)p.counters(i).gpu; // the start-up test's, and one for each reduction
            expect_fast(p, i, BD_FAST_SCAN | BD_FAST_WAIT);
            assert(d.marks == marks && in_copy(d) == (i ? 0 : marks) && d.n_mark == (i ? marks : 0) &&
                   d.n_copy == (i ? marks : 0));
        }
        printf("ok fast chain around the fused mark: scan and comm_wait_f, the mark stored by the copy where the pack has it\n");
    }
    {
        // The GPU of test_fast_degraded that needs a launch behind a copy, asked for both. The copy that stores the
        // mark has only the wait behind it, as the copy without a mark has: the start-up test fails without the
        // mark, with it, and with it and the plain wait, and that rank defers, as it does with the fused mark alone.
        Pair p;
        ba_direct_params prm = fast_params(8, kFastGpu);
        prm.fuse_mark = 1;
        p.r[1].dev.copy_needs_next = true;
        p.r[1].dev.land_late_us = 200;
        assert(p.up(prm, prm));
        assert(p.r[0].dev.wait_limit == 0 && p.r[1].dev.wait_limit.exchange(0) == 3);
        Result res[2];
        run_both(p, script, RunOpts{}, res);
        expect_clean(p, script, prm, res);
        expect_fast(p, 0, kFastGpu);
        MockDev &d = p.r[1].dev;
        assert(!p.counters(1).chained && !p.counters(1).fast && d.defer && !d.wide);
        // Two start-up tests with the mark, then every reduction.
        assert(d.n_mark == 0 && in_copy(d) == 2 * 4 + (long)p.counters(1).gpu && d.fine_waits == 2 * 4);
        printf("ok fast chain and fused mark on a GPU that needs a launch behind a copy: that rank defers\n");
    }
}

// The peer is late by more than the wait allows (test_spin_limit), and there is no mark to show the host
// that the GPU's queue ran on.
// behind_host_path: five reductions, then one too large for a slot. Its caller waits for the queued ones and
// reads no failure word while it does, so only the comm thread can report. That thread waits for the fifth
// slot, which the GPU leaves alone once the fourth wait has given up: it has to see the failure word and name
// the fourth reduction, not report, a mark timeout later, that the slot of the fifth never came.
static void test_fast_limit(bool behind_host_path)
{
    Pair p;
    ba_direct_params prm = fast_params(8, kFastGpu);
    prm.wait_lines = 32;
    prm.xchg_timeout_ms = 8000;
    if (behind_host_path)
        prm.mark_timeout_ms = 6000; // far longer than a slot takes here, and the wrong report comes sooner
    assert(p.up(prm, prm));
    p.r[0].dev.line_ms = p.r[1].dev.line_ms = 25;
    {
        LinkState &l = p.link(0);
        std::lock_guard<std::mutex> lock(g_link_mu);
        l.fault = F_DELAY;
        l.fault_at = 5; // hello + 3 reductions, so reduction seq 3
        l.delay_ms = 2500;
    }
    std::vector<Op> script(behind_host_path ? 6 : 20);
    for (Op &op : script)
        op.n = 4096;
    if (behind_host_path)
        script.back().n = 20000; // 80 KB: three chunks of a 32 KiB slot
    Result res[2];
    run_both(p, script, RunOpts{}, res);
    for (int i = 0; i < 2; ++i) {
        ba_direct_counters c = p.counters(i);
        assert(res[i].failed_at >= 0 || !res[i].sync_ok);
        assert(c.error == ETIMEDOUT && c.error_seq == 3);
        assert(p.r[i].dev.wait_limit == 1 && !p.r[i].dev.job_timed_out && p.r[i].dev.marks == 0);
    }
    printf("ok fast chain: GPU wait limit reported at the right reduction on both ranks, without a mark%s\n",
           behind_host_path ? ", by the comm thread while the caller waits before a host-path reduction" : "");
}

// The budget comm_direct.cpp reports for a wait, against what the kernel does when nobody rings: every
// line polled and the pauses added up.
static void test_fast_budget()
{
    struct Case {
        uint32_t lines, pause[3], fine[2];
    };
    const Case cases[] = {
        {40, {3, 1, 100}, {0, 0}},   {40, {3, 1, 100}, {5, 2}},     {40, {3, 1, 100}, {1, 9}},
        {40, {3, 1, 100}, {39, 2}},  {40, {3, 1, 100}, {40, 7}},    {40, {3, 1, 100}, {128, 7}},
        {1, {3, 1, 100}, {1, 5}},    {128, {64, 3, 4096}, {24, 64}}, {128, {1, 0, 50}, {100, 5}},
        {128, {64, 3, 1u << 23}, {24, 64}}, // the settings of a Mac: computed only, it would take a second here
    };
    MockDev dev;
    dev.wait_exact = true; // these waits are counted line by line
    const size_t bytes = BD_PAGE + BD_BELL_SET_BYTES;
    auto *mem = (uint32_t *)aligned_alloc(BD_PAGE, bytes);
    assert(mem);
    {
        std::lock_guard<std::mutex> lock(g_regions_mu);
        g_regions.push_back({(uint8_t *)mem, bytes, &dev});
    }
    for (const Case &k : cases) {
        ba_direct_params prm = test_params();
        prm.wait_lines = k.lines;
        memcpy(prm.wait_pause, k.pause, sizeof(k.pause));
        prm.wait_pause[3] = 0;
        memcpy(prm.fast_wait, k.fine, sizeof(k.fine));
        // What the host computes: the fine lines as comm_wait_f runs them, and none for the other waits.
        uint64_t want[2] = {0, 0};
        for (int fine = 0; fine < 2; ++fine) {
            uint32_t n = fine && k.fine[0] ? k.fine[1] : k.pause[0];
            for (uint32_t line = 0; line < k.lines; ++line) {
                want[fine] += n;
                const bool fine_line = fine && line < k.fine[0];
                if (fine_line && line + 1 < k.fine[0])
                    continue;
                n = fine_line ? k.pause[0] : std::min(n + (n >> k.pause[1]), k.pause[2]);
            }
            assert(ba_direct_wait_budget(&prm, fine != 0) == want[fine]);
        }
        if (k.pause[2] > 4096)
            continue;
        for (int fine = 0; fine < 2; ++fine) {
            memset(mem, 0, bytes);
            mem[BD_C_HOT] = 1;
            Launch l;
            l.name = fine ? "comm_wait_f" : "comm_wait_hb";
            l.args = ba_args{};
            l.args.buffers[0] = (uint64_t)(uintptr_t)mem ^ kGpuBias;
            l.args.buffers[1] = (uint64_t)(uintptr_t)(mem + BD_PAGE / 4) ^ kGpuBias;
            l.args.push[BD_P_SEQ] = 7;
            l.args.push[BD_P_LINES] = k.lines;
            memcpy(l.args.push + BD_P_PAUSE, prm.wait_pause, sizeof(prm.wait_pause));
            l.args.push[BD_P_FINE] = fine ? k.fine[0] : 0;
            l.args.push[BD_P_FINE + 1] = fine ? k.fine[1] : 0;
            l.args.groups[0] = l.args.groups[1] = l.args.groups[2] = 1;
            dev.idle = 0;
            dev.job_slots.clear();
            dev.execute(l);
            assert(mem[BD_C_FAIL] == BD_FAIL_WAIT && mem[BD_C_SPINS] == k.lines && mem[BD_C_FAIL_SEQ] == 7);
            if (dev.idle != want[fine])
                fprintf(stderr, "wait of %u lines, fine %u,%u: %lu idle iterations, the host says %lu\n", k.lines,
                        fine ? k.fine[0] : 0, fine ? k.fine[1] : 0, (unsigned long)dev.idle.load(),
                        (unsigned long)want[fine]);
            assert(dev.idle == want[fine]);
        }
    }
    {
        std::lock_guard<std::mutex> lock(g_regions_mu);
        g_regions.erase(std::remove_if(g_regions.begin(), g_regions.end(),
                                       [&](const Region &r) { return r.base == (uint8_t *)mem; }),
                        g_regions.end());
    }
    free(mem);
    // The fine lines must exist, and a pause is at least one idle iteration.
    ba_direct_params bad = test_params();
    bad.fast_wait[0] = BD_BELL_LINES + 1;
    bad.fast_wait[1] = 64;
    assert(ba_direct_wait_budget(&bad, true) == 0);
    bad.fast_wait[0] = 8;
    bad.fast_wait[1] = 0;
    assert(ba_direct_wait_budget(&bad, true) == 0);
    {
        Pair p;
        assert(!ba_comm_direct_prepare_params(&p.r[0].backend, 0, p.r[0].fd, &bad));
    }
    const ba_direct_params mac = [] {
        ba_direct_params q = test_params();
        const uint32_t pause[4] = {64, 3, 1u << 23, 0};
        memcpy(q.wait_pause, pause, sizeof(pause));
        q.fast_wait[0] = 24;
        q.fast_wait[1] = 64;
        return q;
    }();
    printf("ok fast chain: the wait budget the host reports is what the kernel runs (a Mac's settings: %lu idle "
           "iterations, %lu with 24 short lines)\n",
           (unsigned long)ba_direct_wait_budget(&mac, false), (unsigned long)ba_direct_wait_budget(&mac, true));
}

// GGML_AGX_COMM_FAST_* as ba_direct_default_params() reads them. Before any thread exists: it changes the
// environment, and puts it back.
static void test_fast_env()
{
    static const char *const names[] = {"GGML_AGX_COMM_FAST_CHAIN", "GGML_AGX_COMM_FAST_SCAN", "GGML_AGX_COMM_FAST_MARKLESS",
                                        "GGML_AGX_COMM_FAST_WAIT",  "GGML_AGX_COMM_FAST_PIN",  "GGML_AGX_COMM_ONE_SUBMIT",
                                        "GGML_AGX_COMM_WAIT_PAUSE", "GGML_AGX_COMM_DEAD_ITERS", "GGML_AGX_FENCE_WAIT_MS"};
    std::vector<std::pair<std::string, bool>> saved;
    for (const char *n : names) {
        const char *v = getenv(n);
        saved.push_back({v ? v : "", v != nullptr});
        unsetenv(n);
    }
    auto with = [](std::initializer_list<std::pair<const char *, const char *>> env) {
        for (const auto &e : env)
            setenv(e.first, e.second, 1);
        const ba_direct_params p = ba_direct_default_params();
        for (const auto &e : env)
            unsetenv(e.first);
        return p;
    };
    ba_direct_params p = with({});
    assert(!p.one_submit && !p.fast_scan && !p.fast_markless && !p.fast_wait[0] && !p.fast_pin);
    p = with({{"GGML_AGX_COMM_FAST_CHAIN", "1"}});
    assert(p.one_submit && p.fast_scan && p.fast_markless && p.fast_pin);
    assert(p.fast_wait[0] == 24 && p.fast_wait[1] == p.wait_pause[0] && p.wait_pause[0] == 64);
    p = with({{"GGML_AGX_COMM_FAST_CHAIN", "0"}});
    assert(!p.one_submit && !p.fast_scan && !p.fast_markless && !p.fast_wait[0] && !p.fast_pin);
    // Each mechanism can be taken out of the mode, and asked for without it.
    p = with({{"GGML_AGX_COMM_FAST_CHAIN", "1"}, {"GGML_AGX_COMM_FAST_MARKLESS", "0"}});
    assert(p.one_submit && p.fast_scan && !p.fast_markless && p.fast_wait[0] == 24 && p.fast_pin);
    p = with({{"GGML_AGX_COMM_FAST_CHAIN", "1"}, {"GGML_AGX_COMM_FAST_SCAN", "0"}, {"GGML_AGX_COMM_FAST_PIN", "0"}});
    assert(p.one_submit && !p.fast_scan && p.fast_markless && p.fast_wait[0] == 24 && !p.fast_pin);
    p = with({{"GGML_AGX_COMM_FAST_CHAIN", "1"}, {"GGML_AGX_COMM_FAST_WAIT", "0"}});
    assert(p.fast_scan && p.fast_markless && !p.fast_wait[0]);
    p = with({{"GGML_AGX_COMM_FAST_CHAIN", "1"}, {"GGML_AGX_COMM_FAST_WAIT", "16,32"}});
    assert(p.fast_wait[0] == 16 && p.fast_wait[1] == 32);
    p = with({{"GGML_AGX_COMM_FAST_WAIT", "12,40"}});
    assert(!p.one_submit && !p.fast_scan && p.fast_wait[0] == 12 && p.fast_wait[1] == 40);
    p = with({{"GGML_AGX_COMM_ONE_SUBMIT", "1"}, {"GGML_AGX_COMM_FAST_SCAN", "1"}});
    assert(p.one_submit && p.fast_scan && !p.fast_markless && !p.fast_wait[0] && !p.fast_pin);
    p = with({{"GGML_AGX_COMM_ONE_SUBMIT", "1"}, {"GGML_AGX_COMM_FAST_WAIT", "1"}});
    assert(p.fast_wait[0] == 24 && p.fast_wait[1] == 64 && !p.fast_scan);
    // Default GPU wait budgets must fit strictly below agx.c's fence_wait_ms even at BD_WAIT_ITER_NS_MAX.
    p = with({{"GGML_AGX_COMM_FAST_CHAIN", "1"}});
    assert(ba_direct_wait_budget(&p, false) * BD_WAIT_ITER_NS_MAX < (uint64_t)BD_FENCE_WAIT_DEFAULT_MS * 1000000ull);
    assert(ba_direct_wait_budget(&p, true) * BD_WAIT_ITER_NS_MAX < (uint64_t)BD_FENCE_WAIT_DEFAULT_MS * 1000000ull);
    assert(p.wait_pause[3] > 0 && p.wait_pause[3] < ba_direct_wait_budget(&p, true));
    // Lowering GGML_AGX_FENCE_WAIT_MS tightens the default GPU wait budget to stay underneath it.
    p = with({{"GGML_AGX_COMM_FAST_CHAIN", "1"}, {"GGML_AGX_FENCE_WAIT_MS", "1000"}});
    assert(ba_direct_wait_budget(&p, false) * BD_WAIT_ITER_NS_MAX < 1000ull * 1000000ull);
    assert(ba_direct_wait_budget(&p, true) * BD_WAIT_ITER_NS_MAX < 1000ull * 1000000ull);
    for (size_t i = 0; i < saved.size(); ++i)
        if (saved[i].second)
            setenv(names[i], saved[i].first.c_str(), 1);
    printf("ok GGML_AGX_COMM_FAST_CHAIN and its switches, as the settings read them\n");
}

// GGML_AGX_COMM_FAST_PIN with a made-up cpu_capacity tree: the comm thread of a chained rank keeps to the
// largest of the CPUs this process may use, and is left alone when there is nothing to choose.
static void test_fast_pin()
{
    cpu_set_t allowed;
    assert(sched_getaffinity(0, sizeof(allowed), &allowed) == 0);
    std::vector<int> cpus;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu)
        if (CPU_ISSET(cpu, &allowed))
            cpus.push_back(cpu);
    if (cpus.size() < 2) {
        printf("ok fast chain pin: SKIPPED, this process may use one CPU only\n");
        return;
    }
    const char *tmp = getenv("TMPDIR");
    std::string root = std::string(tmp && *tmp ? tmp : "/tmp") + "/bd-cpu-XXXXXX";
    assert(mkdtemp(&root[0]));
    auto write_tree = [&](const std::function<int(size_t)> &capacity) {
        for (size_t i = 0; i < cpus.size(); ++i) {
            const std::string dir = root + "/cpu" + std::to_string(cpus[i]);
            mkdir(dir.c_str(), 0700);
            const int value = capacity(i);
            if (value < 0) {
                unlink((dir + "/cpu_capacity").c_str());
                continue;
            }
            FILE *f = fopen((dir + "/cpu_capacity").c_str(), "w");
            assert(f);
            fprintf(f, "%d\n", value);
            fclose(f);
        }
    };
    // Threads of this process confined to exactly these CPUs.
    auto threads_on = [&](const cpu_set_t &want) {
        int n = 0;
        DIR *d = opendir("/proc/self/task");
        assert(d);
        while (struct dirent *e = readdir(d)) {
            cpu_set_t have;
            if (e->d_name[0] != '.' && sched_getaffinity(atoi(e->d_name), sizeof(have), &have) == 0)
                n += CPU_EQUAL(&have, &want);
        }
        closedir(d);
        return n;
    };
    cpu_set_t big;
    CPU_ZERO(&big);
    for (size_t i = cpus.size() / 2; i < cpus.size(); ++i)
        CPU_SET(cpus[i], &big);
    setenv("GGML_AGX_COMM_CPU_SYSFS", root.c_str(), 1);
    std::vector<Op> script(40);
    for (Op &op : script)
        op.n = 700;
    for (int tree = 0; tree < 3; ++tree) {
        // 0: efficiency cores first, then performance cores. 1: all one size. 2: one CPU without a capacity.
        write_tree([&](size_t i) { return tree == 1 ? 1024 : tree == 2 && i == 0 ? -1 : i < cpus.size() / 2 ? 367 : 1024; });
        Pair p;
        const ba_direct_params all = fast_params(8, kFastGpu | BD_FAST_PIN), none = fast_params(8, kFastGpu);
        assert(threads_on(big) == 0);
        // Rank 1 is not asked to: its thread stays where it is whatever the tree says.
        assert(p.up(all, none));
        const bool pinned = tree == 0;
        assert(p.counters(0).fast == (kFastGpu | (pinned ? BD_FAST_PIN : 0)) && p.counters(1).fast == kFastGpu);
        assert(threads_on(big) == (pinned ? 1 : 0));
        Result res[2];
        run_both(p, script, RunOpts{}, res);
        expect_clean(p, script, all, res);
        assert(threads_on(big) == (pinned ? 1 : 0));
    }
    unsetenv("GGML_AGX_COMM_CPU_SYSFS");
    for (int cpu : cpus) {
        const std::string dir = root + "/cpu" + std::to_string(cpu);
        unlink((dir + "/cpu_capacity").c_str());
        rmdir(dir.c_str());
    }
    rmdir(root.c_str());
    printf("ok fast chain pin: the comm thread keeps to the %zu largest of %zu CPUs, and only when some are larger\n",
           cpus.size() - cpus.size() / 2, cpus.size());
}

static void test_mixed(const char *name, ba_direct_params prm)
{
    auto t0 = Clock::now();
    g_wire16 = prm.large_wire;
    g_wire_cap = prm.slot_bytes - (prm.check ? BD_FRAME : 0);
    Pair p;
    assert(p.up(prm, prm));
    std::vector<Op> script;
    auto add = [&](ggml_type type, size_t n, int inactive = -1, Kind kind = K_PLAIN, bool sync = false) {
        Op op;
        op.type = type;
        op.n = n;
        op.inactive = inactive;
        op.kind = kind;
        op.sync_after = sync;
        script.push_back(op);
    };
    const size_t slot = prm.slot_bytes / 4;
    // One frame and less, exact multiples of 4096 bytes, the slot size and beyond.
    for (size_t n : {size_t(1), size_t(2), size_t(31), size_t(32), size_t(33), size_t(1023), size_t(1024),
                     size_t(1025), size_t(2048), size_t(8192), slot - 1024, slot - 1, slot, slot + 1,
                     slot + 1024, 3 * slot, 3 * slot + 5, 7 * slot + 1})
        add(GGML_TYPE_F32, n);
    add(GGML_TYPE_F32, 0); // empty: no exchange, no sequence number
    add(GGML_TYPE_F32, 5120, 0);
    add(GGML_TYPE_F32, 5120, 1);
    add(GGML_TYPE_F16, 3000);
    add(GGML_TYPE_F32, 700);
    add(GGML_TYPE_BF16, 2 * slot + 77, -1, K_PLAIN, true);
    add(GGML_TYPE_F32, 5120);
    add(GGML_TYPE_F32, 1000, -1, K_STRIDED);
    add(GGML_TYPE_F32, 5120);
    add(GGML_TYPE_F32, 2 * slot + 3, 1, K_STRIDED);
    add(GGML_TYPE_F16, 4 * slot + 9, 0);
    add(GGML_TYPE_F32, 4096, -1, K_UNMAPPED); // not in a GPU buffer
    add(GGML_TYPE_F32, 5120, 0, K_UNMAPPED);
    add(GGML_TYPE_F32, 5120, -1, K_MISALIGNED); // in a GPU buffer, two bytes off: host path
    add(GGML_TYPE_F32, 640, 1, K_MISALIGNED);
    add(GGML_TYPE_BF16, 999, 1, K_STRIDED);
    for (int i = 0; i < 12; ++i) // a run long enough to wrap every ring
        add(GGML_TYPE_F32, 300 + (size_t)i);
    add(GGML_TYPE_F16, 17, -1, K_STRIDED, true);
    for (int i = 0; i < 9; ++i)
        add(i % 3 == 1 ? GGML_TYPE_F16 : GGML_TYPE_F32, i % 3 == 2 ? slot + 2 : 640, i % 4 == 3 ? i % 2 : -1);
    RunOpts o;
    o.seed0 = 5000;
    Result res[2];
    run_both(p, script, o, res);
    expect_clean(p, script, prm, res);
    uint64_t gpu, host;
    expected_split(script, prm, &gpu, &host);
    assert(gpu > 20 && host > 20);
    g_wire16 = 0;
    printf("ok %-28s %zu reductions: %lu on the GPU path, %lu host chunks, %.1f s\n", name, script.size(),
           (unsigned long)gpu, (unsigned long)host, since(t0));
}

// A type the communicator does not handle is refused without consuming a
// sequence number, and the ranks stay in step.
static void test_unsupported()
{
    Pair p;
    ba_direct_params prm = test_params();
    assert(p.up(prm, prm));
    for (int i = 0; i < 2; ++i) {
        Op op;
        op.type = GGML_TYPE_I32;
        Tensor x = make_tensor(&p.r[i].dev, op, 64);
        ggml_tensor *t = &x.t;
        assert(!ba_comm_direct_allreduce(p.r[i].ctx, &t));
        assert(!ba_comm_direct_allreduce(p.r[i].ctx, nullptr));
        free_tensor(x);
    }
    std::vector<Op> script(6);
    for (Op &op : script)
        op.n = 777;
    Result res[2];
    run_both(p, script, RunOpts{}, res);
    expect_clean(p, script, prm, res);
    printf("ok unsupported type refused, ranks stay in step\n");
}

// Every fault must end with allreduce or synchronize returning false on both
// ranks, in bounded time, with the GPU queues empty and free still working.
struct FaultCase {
    const char *name;
    FaultKind kind = F_NONE;
    int fault_rank = 0;
    long at = 0;                // EXCHANGE_REG number on that rank (the hello is 1)
    unsigned delay_ms = 0;
    long stop_rank1_after = -1; // peer never arrives
    long mismatch_at = -1;      // script index where rank 1 uses another length
    long fail_enqueue_at = -1;
    bool host_path = false;     // reductions too large for a slot
    bool expect_failure = true;
    int expect_errno[2] = {0, 0}; // 0: any
};
static void test_fault(const FaultCase &fc)
{
    auto t0 = Clock::now();
    Pair p;
    ba_direct_params prm = test_params();
    prm.slot_bytes = 32768;
    prm.xchg_timeout_ms = fc.expect_failure ? 400 : 20000;
    prm.mark_timeout_ms = fc.expect_failure ? 1500 : 20000;
    prm.land_timeout_ms = fc.expect_failure ? 1000 : 20000;
    assert(p.up(prm, prm));
    if (fc.kind != F_NONE) {
        LinkState &l = p.link(fc.fault_rank);
        std::lock_guard<std::mutex> lock(g_link_mu);
        l.fault = fc.kind;
        l.fault_at = fc.at;
        l.delay_ms = fc.delay_ms;
    }
    p.r[0].dev.enqueues = 0; // chained submission has enqueued its start-up test
    p.r[0].dev.fail_enqueue_at = fc.fail_enqueue_at;
    std::vector<Op> script(30);
    for (size_t i = 0; i < script.size(); ++i) {
        script[i].n = fc.host_path ? 20000 + i : 2000 + i; // 80 KB: three chunks of a 32 KiB slot
        if ((long)i == fc.mismatch_at)
            script[i].n_rank1 = script[i].n + 8;
    }
    RunOpts o;
    o.seed0 = 900;
    o.stop_rank1_after = fc.stop_rank1_after;
    Result res[2];
    run_both(p, script, o, res);
    for (int i = 0; i < 2; ++i) {
        ba_direct_counters c = p.counters(i);
        const bool stopped_early = i == 1 && fc.stop_rank1_after >= 0;
        if (!fc.expect_failure) {
            assert(res[i].failed_at < 0 && res[i].sync_ok && c.error == 0);
        } else if (stopped_early) {
            // This rank did everything it was asked to and saw no error.
            assert(res[i].failed_at < 0);
        } else {
            assert(res[i].failed_at >= 0 || !res[i].sync_ok);
            assert(c.error != 0);
            if (fc.expect_errno[i])
                assert(c.error == fc.expect_errno[i]);
            // Once recorded, the error is what every later call reports.
            Op op;
            Tensor x = make_tensor(&p.r[i].dev, op, 64);
            x.t.flags = GGML_TENSOR_FLAG_COMPUTE;
            ggml_tensor *t = &x.t;
            assert(!ba_comm_direct_allreduce(p.r[i].ctx, &t));
            free_tensor(x);
            // A rank whose host saw the failure itself released its GPU at
            // once: no wait ran to its limit. (The other rank's host is
            // still inside its exchange when its GPU gives up.)
            const bool host_knew = fc.kind == F_TIMEOUT || fc.kind == F_EIO ? i == fc.fault_rank
                                   : fc.fail_enqueue_at >= 0 ? i == 0
                                   : false;
            if (host_knew)
                assert(p.r[i].dev.wait_limit == 0);
            assert(!p.r[i].dev.job_timed_out);
        }
        assert(p.link(i).violations == 0);
        assert(res[i].seconds < 15);
    }
    ba_direct_counters c0 = p.counters(0), c1 = p.counters(1);
    const long busy = p.link(0).unreg_busy + p.link(1).unreg_busy;
    p.down(); // quiesce, close, free: the threads are gone, staging freed once
    printf("ok fault %-30s rank0 errno %d seq %lu, rank1 errno %d seq %lu, %.1f s\n", fc.name, c0.error,
           (unsigned long)c0.error_seq, c1.error, (unsigned long)c1.error_seq, since(t0));
    (void)busy;
}

// Delay the first GPU wait. Advance to a nonzero sequence with synchronous
// host exchanges so a late test thread cannot exhaust the short GPU wait
// budget on a reduction before the injected delay.
static void check_delayed_wait(ba_direct_params prm, bool expect_dead, int line_ms)
{
    Pair p;
    prm.xchg_timeout_ms = 8000;
    assert(p.up(prm, prm));
    // The limit of the wait in real time: far less than the delay, and far more than any other exchange
    // takes, even on a busy host or under a sanitizer.
    p.r[0].dev.line_ms = p.r[1].dev.line_ms = line_ms;
    constexpr int prefix = 3;
    LinkState &l = p.link(0);
    {
        std::lock_guard<std::mutex> lock(g_link_mu);
        l.fault = F_DELAY;
        l.fault_at = 1 + prefix + 1; // hello, prefix, first GPU exchange
        l.delay_ms = 2500;
    }
    std::vector<Op> script(20, {GGML_TYPE_F32, 4096});
    for (int i = 0; i < prefix; ++i)
        script[i].type = GGML_TYPE_F16; // one host chunk per reduction
    script[prefix - 1].sync_after = true; // verify the sums before the fault
    Result res[2];
    run_both(p, script, RunOpts{}, res);
    {
        std::lock_guard<std::mutex> lock(g_link_mu);
        assert(l.exchanges == l.fault_at);
    }
    for (int i = 0; i < 2; ++i) {
        ba_direct_counters c = p.counters(i);
        assert(res[i].verified == prefix && c.host_chunks == prefix);
        assert(res[i].failed_at >= 0 || !res[i].sync_ok);
        assert(c.error == ETIMEDOUT && c.error_seq == prefix && !p.r[i].dev.job_timed_out);
        // Sticky: exactly one wait failed, the rest returned at once.
        if (expect_dead)
            assert(p.r[i].dev.wait_dead == 1 && p.r[i].dev.wait_limit == 0);
        else
            assert(p.r[i].dev.wait_limit == 1 && p.r[i].dev.wait_dead == 0);
    }
}

static void test_spin_limit()
{
    ba_direct_params prm = test_params();
    prm.wait_lines = 32;
    const uint32_t brief[4] = {1u << 20, 31, 1u << 20, 0};
    memcpy(prm.wait_pause, brief, sizeof(brief));
    check_delayed_wait(prm, false, 25); // 0.8 s in all
    printf("ok GPU wait limit reported at the right reduction on both ranks\n");
}

// The host heartbeat. Same delayed exchange as test_spin_limit, twice:
//  - heartbeat running (every 1 ms) and a short dead-host window: the wait
//    must not give up early. It runs to its ordinary line limit, as it would
//    without the heartbeat (a slow peer is treated exactly as before).
//  - heartbeat far too slow for the window (one beat a second), which is what
//    a dead host looks like to the GPU: the first wait gives up after the
//    window with BD_FAIL_DEAD, long before its line limit, and the kernels
//    behind it return at once.
static void test_heartbeat(bool beating)
{
    ba_direct_params prm = test_params();
    prm.wait_lines = 64;
    // No heartbeat for 24 lines ends the wait: 240 ms, see below. A late wake-up of
    // the heartbeat thread on a busy test host must not look like a dead host.
    const uint32_t brief[4] = {1u << 19, 31, 1u << 19, 24u << 19};
    memcpy(prm.wait_pause, brief, sizeof(brief));
    prm.beat_us = beating ? 1000 : 1000000;
    check_delayed_wait(prm, !beating, 10); // 0.64 s in all, and 240 ms without a beat
    printf("ok host heartbeat: %s\n", beating ? "a live host's wait runs to its line limit, not shorter"
                                               : "without a beat the wait gives up after the dead-host window");
}

static void test_hello_mismatch()
{
    for (int what = 0; what < 4; ++what) {
        Pair p;
        ba_direct_params a = test_params(), b = test_params();
        if (what == 3)
            b.large_wire = 1;
        else if (what == 0)
            b.ring_slots = 4;
        else if (what == 1)
            b.slot_bytes = 131072;
        else
            b.check = 1;
        assert(!p.up(a, b));
        assert(p.r[0].hello_rc == -EPROTO && p.r[1].hello_rc == -EPROTO);
        assert(p.r[0].dev.gpu.joinable() && !p.r[0].dev.async && !p.r[0].dev.check);
        // comm.cpp frees on this path without having called start.
        for (int i = 0; i < 2; ++i) {
            assert(!ba_comm_direct_start(p.r[i].ctx, false));
            Op op;
            Tensor x = make_tensor(&p.r[i].dev, op, 8);
            ggml_tensor *t = &x.t;
            assert(!ba_comm_direct_allreduce(p.r[i].ctx, &t));
            free_tensor(x);
        }
    }
    printf("ok hello mismatch (ring, slot size, check mode, large wire) fails init on both ranks\n");
}

// Ranks one reduction apart exchange equal lengths and would add the wrong
// tensors. Only the check mode header can tell.
static void test_check_off_by_one()
{
    Pair p;
    ba_direct_params a = test_params(), b = test_params();
    a.check = b.check = 1;
    a.xchg_timeout_ms = b.xchg_timeout_ms = 500;
    b.seq_base = 1;
    assert(p.up(a, b));
    std::vector<Op> script(10);
    for (Op &op : script)
        op.n = 1500;
    Result res[2];
    run_both(p, script, RunOpts{}, res);
    for (int i = 0; i < 2; ++i) {
        ba_direct_counters c = p.counters(i);
        assert(res[i].failed_at >= 0 || !res[i].sync_ok);
        assert(c.error == EPROTO && c.exchanges == 0 && c.error_seq == (uint64_t)i);
        assert(p.r[i].dev.wait_limit == 0);
    }
    printf("ok check mode catches ranks that are one sequence number apart\n");
}

// The hardware keeps a doorbell line it has read. With enough sets a line is
// old enough when its turn comes again; with one set the lines run out.
static void test_stale_lines()
{
    {
        Pair p;
        ba_direct_params prm = test_params();
        for (int i = 0; i < 2; ++i)
            p.r[i].dev.stale_launches = 200; // 50 reductions
        assert(p.up(prm, prm));
        std::vector<Op> script(std::max(300, 1500 * scale() / 100));
        for (Op &op : script)
            op.n = 256;
        Result res[2];
        run_both(p, script, RunOpts{}, res);
        expect_clean(p, script, prm, res);
    }
    {
        Pair p;
        ba_direct_params prm = test_params();
        prm.bell_sets = 1;
        prm.wait_lines = 32;
        // Long enough per line that a fresh line would always see the ring.
        const uint32_t slow[4] = {1u << 18, 31, 1u << 18, 0};
        memcpy(prm.wait_pause, slow, sizeof(slow));
        prm.xchg_timeout_ms = 4000; // the GPU has to run out of lines first, also on a loaded machine
        for (int i = 0; i < 2; ++i)
            p.r[i].dev.stale_launches = 1000000;
        assert(p.up(prm, prm));
        // These lines are measured against that timeout in the mock's own time: a wait walks every stale line
        // before a fresh one, and slowed by BD_TEST_IDLE_X the exchange would time out before a wait has run
        // out of lines.
        for (int i = 0; i < 2; ++i)
            p.r[i].dev.idle_loads = 1;
        std::vector<Op> script(200);
        for (Op &op : script)
            op.n = 256;
        Result res[2];
        run_both(p, script, RunOpts{}, res);
        for (int i = 0; i < 2; ++i) {
            assert(res[i].failed_at >= 0 || !res[i].sync_ok);
            assert(p.counters(i).error != 0);
        }
        assert(p.r[0].dev.wait_limit + p.r[1].dev.wait_limit >= 1);
        assert(p.r[0].dev.stale_hits + p.r[1].dev.stale_hits >= 1);
    }
    printf("ok doorbell lines: fresh line per poll survives a caching GPU, one set does not\n");
}

// comm_mark visible before the copy has landed: the host must wait for the slot.
static void test_late_landing()
{
    Pair p;
    ba_direct_params prm = test_params();
    for (int i = 0; i < 2; ++i)
        p.r[i].dev.land_late_us = 300;
    assert(p.up(prm, prm));
    std::vector<Op> script(120);
    for (size_t i = 0; i < script.size(); ++i)
        script[i].n = 3000 + i;
    Result res[2];
    run_both(p, script, RunOpts{}, res);
    expect_clean(p, script, prm, res);
    assert(p.counters(0).late > 0 && p.counters(1).late > 0);
    printf("ok slot data landing after the mark is waited for (%lu late slots)\n",
           (unsigned long)p.counters(0).late);
}

// Host-path reductions first, then a layer slower than the landing limit: until
// the GPU marks its first slot, no later reduction may read as marked. Without a
// mark the first word of the slot stands for it, and has its time limit as well.
// In the mode of the environment, and in the fast chained mode with a mark and
// without one, whatever the environment selects.
static void test_slow_first_layer()
{
    constexpr uint32_t kEnv = ~0u;
    for (uint32_t what : {kEnv, uint32_t(BD_FAST_SCAN | BD_FAST_WAIT), kFastGpu})
        for (size_t host_first : {0, 1, 3}) {
            Pair p;
            ba_direct_params prm = what == kEnv ? test_params() : fast_params(5, what);
            prm.land_timeout_ms = 100; // the mark timeout is far longer
            assert(p.up(prm, prm));
            // Only now: a chained rank has just run the copies of its start-up test, and the slow layer has to be
            // the one before the first reduction on the GPU path.
            for (int i = 0; i < 2; ++i)
                p.r[i].dev.first_copy_us = 300000;
            std::vector<Op> script(12, Op{GGML_TYPE_F32, 4096});
            for (size_t i = 0; i < host_first; ++i)
                script[i].type = GGML_TYPE_F16;
            Result res[2];
            run_both(p, script, RunOpts{}, res);
            expect_clean(p, script, prm, res);
            for (int i = 0; i < 2; ++i) {
                assert(!p.r[i].dev.first_copy_us); // a copy on the GPU path took the delay
                if (what != kEnv)
                    expect_fast(p, i, what);
            }
        }
    printf("ok a slow first layer after host-path reductions is waited for\n");
    printf("ok a slow first layer is waited for in the fast chained mode as well, with a mark and without one\n");
}

// prepare then free and nothing else: what comm.cpp does when the peer did
// not offer direct mode. The link must still work in pool mode afterwards.
static void test_prepare_free()
{
    Pair p;
    ba_direct_params prm = test_params();
    uint32_t slot = 0, ring = 0;
    assert(p.prepare(0, prm) && p.prepare(1, prm));
    assert(p.link(0).registered && p.link(1).registered);
    // A second staging object on the same device is refused by the backend.
    assert(!ba_comm_direct_prepare(&p.r[0].backend, 0, p.r[0].fd, &slot, &ring));
    p.down(true); // quiesce then free, the link stays open
    assert(p.link(0).exchanges == 0 && !p.link(0).registered);
    // The public hook reports the settings for the bootstrap message.
    void *ctx = ba_comm_direct_prepare(&p.r[0].backend, 0, p.r[0].fd, &slot, &ring);
    assert(ctx && slot == TB_XDMA_XREG_MAX_BYTES && ring == 5);
    {
        std::lock_guard<std::mutex> lock(g_link_mu);
        for (int fd : g_exported)
            g_dmabufs.erase(fd);
    }
    ba_comm_direct_quiesce(ctx);
    ba_comm_direct_free(ctx);
    ba_comm_direct_quiesce(nullptr);
    ba_comm_direct_free(nullptr);
    assert(p.r[0].dev.staging_allocs == 1 && p.r[0].dev.staging_frees == 1 && !p.link(0).registered);
    p.r[0].dev.staging_allocs = p.r[0].dev.staging_frees = 0;
    std::thread t[2];
    for (int i = 0; i < 2; ++i)
        t[i] = std::thread([&, i] {
            assert(tb_xdma_sync(p.r[i].link, 1000) == 0);
            float in[64], out[64];
            for (int j = 0; j < 64; ++j)
                in[j] = (float)(i * 1000 + j);
            assert(tb_xdma_all_sum_f32(p.r[i].link, in, out, 64, 2000) == 0);
            for (int j = 0; j < 64; ++j)
                assert(out[j] == (float)(1000 + 2 * j));
        });
    for (auto &x : t)
        x.join();
    // Bad settings are refused before anything is allocated.
    ba_direct_params bad = prm;
    bad.ring_slots = 1;
    assert(!ba_comm_direct_prepare_params(&p.r[0].backend, 0, p.r[0].fd, &bad));
    bad = prm;
    bad.slot_bytes = 20000;
    assert(!ba_comm_direct_prepare_params(&p.r[0].backend, 0, p.r[0].fd, &bad));
    bad = prm;
    bad.slot_bytes = 2 * TB_XDMA_XREG_MAX_BYTES;
    assert(!ba_comm_direct_prepare_params(&p.r[0].backend, 0, p.r[0].fd, &bad));
    assert(!p.r[0].dev.staging.cpu_base && p.r[0].dev.staging_allocs == 0);
    printf("ok prepare, quiesce, free with the link open: UNREG done, pool mode still works\n");
}

// Teardown at every stage comm.cpp can abandon an init, and after a broken
// exchange, where UNREG stays EBUSY until the owner closes the link. The
// Pair asserts the order: the staging object is freed exactly once, and only
// when the registration is gone or the link is closed.
static void test_teardown()
{
    ba_direct_params prm = test_params();
    {
        Pair p; // hello passed, start never ran (bootstrap failed in between)
        assert(p.up(prm, prm, false, false));
        p.down();
    }
    {
        Pair p; // started on one rank only
        assert(p.up(prm, prm, false, false));
        assert(ba_comm_direct_start(p.r[0].ctx, false));
        assert(!ba_comm_direct_start(p.r[0].ctx, false));
        p.down();
    }
    {
        Pair p; // started, nothing reduced
        assert(p.up(prm, prm));
        p.down();
    }
    {
        Pair p; // freed with reductions queued and never synchronized
        assert(p.up(prm, prm));
        std::thread t[2];
        for (int i = 0; i < 2; ++i)
            t[i] = std::thread([&, i] {
                Op op;
                std::vector<Tensor> ts;
                for (int j = 0; j < 20; ++j) {
                    ts.push_back(make_tensor(&p.r[i].dev, op, 4000));
                    ts.back().t.flags = GGML_TENSOR_FLAG_COMPUTE;
                    ggml_tensor *t = &ts.back().t;
                    assert(ba_comm_direct_allreduce(p.r[i].ctx, &t));
                }
                ba_comm_direct_quiesce(p.r[i].ctx); // drains the GPU first
                for (Tensor &x : ts)
                    free_tensor(x);
            });
        for (auto &x : t)
            x.join();
        assert(p.counters(0).exchanges == 20 && p.counters(1).exchanges == 20);
        p.down();
    }
    {
        Pair p; // broken exchange: UNREG is EBUSY, quiesce leaves staging, close, free
        prm.xchg_timeout_ms = 300;
        assert(p.up(prm, prm));
        {
            LinkState &l = p.link(1);
            std::lock_guard<std::mutex> lock(g_link_mu);
            l.fault = F_EIO;
            l.fault_at = 4;
        }
        std::vector<Op> script(8);
        for (Op &op : script)
            op.n = 1000;
        Result res[2];
        run_both(p, script, RunOpts{}, res);
        assert(p.counters(0).error && p.counters(1).error);
        p.down();
        assert(p.link(0).unreg_busy == 1 && p.link(1).unreg_busy == 1);
    }
    printf("ok teardown: quiesce / close / free at every stage, staging freed exactly once\n");
}

// Startup rollback: if ba_defer(true) fails after ba_chain(true) succeeded in
// ba_comm_direct_start(), ba_chain(false), completion check, and previous async state (0 or 1)
// must all be rolled back with no leaks on the shared device.
static void test_chain_defer_cleanup()
{
    for (bool init_async : {false, true}) {
        Pair p;
        ba_direct_params prm = chain_params(8);
        p.r[0].dev.fail_defer = true;
        assert(p.up(prm, prm, false, false));
        if (init_async)
            assert(ba_async_enable(&p.r[0].backend));
        assert(ba_is_async(&p.r[0].backend) == init_async);
        assert(!ba_comm_direct_start(p.r[0].ctx, false));
        if (p.r[0].dev.wide || p.r[0].dev.defer || p.r[0].dev.async != init_async || p.r[0].dev.check) {
            fprintf(stderr,
                    "FAIL test_chain_defer_cleanup (init_async=%d): wide=%d defer=%d async=%d check=%d after ba_defer(true) failure\n",
                    (int)init_async, (int)p.r[0].dev.wide, (int)p.r[0].dev.defer, (int)p.r[0].dev.async,
                    p.r[0].dev.check != nullptr);
            assert(!p.r[0].dev.wide && !p.r[0].dev.defer && p.r[0].dev.async == init_async && !p.r[0].dev.check);
        }
        p.down();
        assert(!p.r[0].dev.wide && !p.r[0].dev.defer && p.r[0].dev.async == init_async && !p.r[0].dev.check);
    }
    // Also verify rollback when ba_set_completion_check fails (pre-existing check registered)
    // preserves both the pre-existing check and the previous async mode (0 or 1).
    auto dummy_check = [](void *) -> bool { return true; };
    for (bool init_async : {false, true}) {
        Pair p;
        ba_direct_params prm = test_params();
        assert(p.up(prm, prm, false, false));
        if (init_async)
            assert(ba_async_enable(&p.r[0].backend));
        assert(ba_set_completion_check(&p.r[0].backend, dummy_check, &p));
        assert(ba_is_async(&p.r[0].backend) == init_async);
        assert(!ba_comm_direct_start(p.r[0].ctx, false));
        assert(p.r[0].dev.async == init_async && p.r[0].dev.check == dummy_check && !p.r[0].dev.wide && !p.r[0].dev.defer);
        assert(ba_set_completion_check(&p.r[0].backend, nullptr, nullptr));
        p.down();
        assert(p.r[0].dev.async == init_async && !p.r[0].dev.check);
    }
    printf("ok ba_defer(true) and completion-check failures roll back wide, check, and async (0->0 and 1->1)\n");
}

// Stalled-peer wait budget: an alive stalled peer under production default wait budgets (both comm_wait_hb
// and comm_wait_f with COMM_RING=32) must trip BD_FAIL_WAIT cleanly inside the GPU wait
// kernel BEFORE agx.c's 2000 ms fence wait hits ETIME. Also tests the quiesce()
// ba_synchronize() timeout path: release_waiters() must be called immediately on timeout
// rather than leaving comm_wait spinning until comm_thread.join() returns.
static void test_stalled_peer()
{
    // Capture real production defaults from ba_direct_default_params() before spawning any threads.
    static const char *const env_names[] = {
        "GGML_AGX_COMM_RING",       "GGML_AGX_COMM_SLOT_BYTES", "GGML_AGX_COMM_WAIT_LINES",
        "GGML_AGX_COMM_WAIT_PAUSE", "GGML_AGX_COMM_DEAD_ITERS", "GGML_AGX_COMM_BEAT_US",
        "GGML_AGX_COMM_XCHG_MS",    "GGML_AGX_COMM_ONE_SUBMIT", "GGML_AGX_COMM_FAST_CHAIN",
        "GGML_AGX_COMM_FAST_SCAN",  "GGML_AGX_COMM_FAST_MARKLESS", "GGML_AGX_COMM_FAST_WAIT",
        "GGML_AGX_COMM_FAST_PIN",   "GGML_AGX_COMM_COHERENT_WAIT", "GGML_AGX_FENCE_WAIT_MS",
    };
    std::vector<std::pair<std::string, bool>> saved;
    for (const char *n : env_names) {
        const char *v = getenv(n);
        saved.push_back({v ? v : "", v != nullptr});
        unsetenv(n);
    }
    ba_direct_params prod_hb = ba_direct_default_params();
    setenv("GGML_AGX_COMM_FAST_CHAIN", "1", 1);
    ba_direct_params prod_fast = ba_direct_default_params();
    unsetenv("GGML_AGX_COMM_FAST_CHAIN");
    for (size_t i = 0; i < saved.size(); ++i)
        if (saved[i].second)
            setenv(env_names[i], saved[i].first.c_str(), 1);

    int failures = 0;

    // Subtests A & B: scale hardware wall time by 4x (2000 ms fence -> 500 ms mock job timeout;
    // 26.7 ns/iter on M1 Pro -> 6.675 ns/iter) so the exact hardware ratio is exercised fast and
    // deterministically with zero CPU-spin noise across plain, ASan and TSan builds.
    constexpr double kTimeScale = 4.0;
    constexpr unsigned kFenceMs = 2000;
    constexpr double kIterNsNominal = 26.7;
    constexpr unsigned kScaledFenceMs = (unsigned)(kFenceMs / kTimeScale); // 500 ms

    for (int fast = 0; fast < 2; ++fast) {
        const char *label = fast ? "comm_wait_f (FAST_CHAIN=1, COMM_RING=32)"
                                 : "comm_wait_hb (ONE_SUBMIT=1, COMM_RING=32)";
        ba_direct_params prm = fast ? prod_fast : prod_hb;
        prm.one_submit = 1;
        prm.ring_slots = 32;
        prm.slot_bytes = 32768;
        prm.beat_us = std::max(100u, (unsigned)(prm.beat_us / kTimeScale));
        prm.xchg_timeout_ms = 1500; // > kScaledFenceMs (models 5000 ms xchg > 2000 ms fence)

        const uint64_t iters = ba_direct_wait_budget(&prm, fast != 0);
        const double nominal_ms = (double)iters * kIterNsNominal / 1e6;
        const double worst_ms = (double)iters * 35.0 / 1e6;

        Pair p;
        assert(p.up(prm, prm));
        // Arm hardware-proportional pacing AFTER chain_probe() completed.
        p.r[0].dev.job_timeout_ms = kScaledFenceMs;
        p.r[0].dev.wait_iter_ns = kIterNsNominal / kTimeScale;

        std::vector<Op> script(40);
        for (Op &op : script)
            op.n = 2048;
        RunOpts o;
        o.seed0 = 8100 + (uint32_t)fast * 100;
        o.stop_rank1_after = 6; // peer completes 0..5 then stops producing while rank 0 stays alive
        Result res[2];
        run_both(p, script, o, res);

        const ba_direct_counters c0 = p.counters(0);
        const bool timed_out = p.r[0].dev.job_timed_out.load();
        const long wlim = p.r[0].dev.wait_limit.load();
        const long wdead = p.r[0].dev.wait_dead.load();
        const bool ok = (res[0].failed_at >= 0 || !res[0].sync_ok) && !timed_out && wlim == 1 && wdead == 0 &&
                        c0.error == ETIMEDOUT && c0.error_seq == 6 && worst_ms < (double)kFenceMs;
        if (!ok) {
            fprintf(stderr,
                    "FAIL stalled peer %s: budget=%lu iters (%.0f ms @26.7ns, %.0f ms @35ns vs %u ms fence), "
                    "job_timed_out=%d wait_limit=%ld wait_dead=%ld error=%d error_seq=%lu\n",
                    label, (unsigned long)iters, nominal_ms, worst_ms, kFenceMs, (int)timed_out, wlim, wdead,
                    c0.error, (unsigned long)c0.error_seq);
            ++failures;
        } else {
            printf("ok stalled peer %-44s budget %.0f ms (max %.0f ms < %u ms), BD_FAIL_WAIT at seq %lu, no fence timeout\n",
                   label, nominal_ms, worst_ms, kFenceMs, (unsigned long)c0.error_seq);
        }
        p.down();
    }

    // Subtest C: quiesce() ba_synchronize() timeout path.
    // Force a fence timeout inside quiesce()'s ba_synchronize() (150 ms) while comm_wait has a
    // 1000 ms budget (20 lines * 50 ms) and comm_thread's EXCHANGE_REG blocks for 1600 ms.
    // quiesce() MUST call release_waiters() immediately when ba_synchronize() fails (BEFORE
    // comm_thread.join()), releasing comm_wait with BD_FAIL_ABORT (~200 ms) instead of letting
    // it spin to BD_FAIL_WAIT (1000 ms) while waiting for comm_thread.join() (1600 ms).
    {
        Pair p;
        ba_direct_params prm = test_params();
        prm.one_submit = prm.defer = 0;
        prm.fast_scan = prm.fast_markless = prm.fast_wait[0] = prm.fast_wait[1] = prm.fast_pin = 0;
        prm.wait_lines = 20;
        const uint32_t slow_pause[4] = {1u << 18, 31, 1u << 18, 0};
        memcpy(prm.wait_pause, slow_pause, sizeof(slow_pause));
        prm.xchg_timeout_ms = 1600;
        assert(p.up(prm, prm));

        p.r[0].dev.line_ms = 50; // 20 * 50 ms = 1000 ms GPU wait budget
        p.r[0].dev.job_timeout_ms = 150; // ba_synchronize() in quiesce() times out at 150 ms

        Op op;
        op.n = 2048;
        Tensor x = make_tensor(&p.r[0].dev, op, op.n);
        x.t.flags = GGML_TENSOR_FLAG_COMPUTE;
        ggml_tensor *t = &x.t;
        assert(ba_comm_direct_allreduce(p.r[0].ctx, &t));

        const auto t_quiesce = Clock::now();
        ba_comm_direct_quiesce(p.r[0].ctx);

        // Wait for mock GPU queue to empty before reading gpu_last_done and freeing tensor.
        Clock::time_point gpu_done;
        {
            std::unique_lock<std::mutex> lock(p.r[0].dev.qmu);
            p.r[0].dev.qcv_idle.wait(lock, [&] { return p.r[0].dev.jobs.empty(); });
            gpu_done = p.r[0].dev.gpu_last_done;
        }
        const double gpu_ms = std::chrono::duration<double, std::milli>(gpu_done - t_quiesce).count();
        const bool timed_out = p.r[0].dev.job_timed_out.load();
        const long wabort = p.r[0].dev.wait_abort.load();
        const long wlim = p.r[0].dev.wait_limit.load();
        free_tensor(x);
        p.down();

        const bool ok = timed_out && wabort == 1 && wlim == 0 && gpu_ms < 750.0;
        if (!ok) {
            fprintf(stderr,
                    "FAIL quiesce() ba_synchronize timeout path: job_timed_out=%d wait_abort=%ld wait_limit=%ld "
                    "gpu_done=%.1f ms after quiesce start (expected wait_abort=1, wait_limit=0, gpu_done<750 ms)\n",
                    (int)timed_out, wabort, wlim, gpu_ms);
            ++failures;
        } else {
            printf("ok quiesce() ba_synchronize timeout path: release_waiters() aborted comm_wait in %.1f ms (before thread.join)\n",
                   gpu_ms);
        }
    }

    assert(failures == 0);
}

// Unsafe wait overrides (both GGML_AGX_COMM_FAST_WAIT
// such as 1,1073741824 and raw GGML_AGX_COMM_WAIT_PAUSE, including comm_wait_c) must
// be REFUSED after selecting the actual wait kernel, returning false from
// ba_comm_direct_start() with zero leaked d.wide or defer state.
static void test_unsafe_wait_rejected()
{
    static const char *const names[] = {
        "GGML_AGX_COMM_FAST_CHAIN",    "GGML_AGX_COMM_FAST_SCAN",   "GGML_AGX_COMM_FAST_MARKLESS",
        "GGML_AGX_COMM_FAST_WAIT",     "GGML_AGX_COMM_FAST_PIN",    "GGML_AGX_COMM_ONE_SUBMIT",
        "GGML_AGX_COMM_DEFER",         "GGML_AGX_COMM_WAIT_PAUSE",  "GGML_AGX_COMM_WAIT_LINES",
        "GGML_AGX_COMM_DEAD_ITERS",    "GGML_AGX_COMM_COHERENT_WAIT", "GGML_AGX_FENCE_WAIT_MS",
    };
    std::vector<std::pair<std::string, bool>> saved;
    for (const char *n : names) {
        const char *v = getenv(n);
        saved.push_back({v ? v : "", v != nullptr});
        unsetenv(n);
    }

    auto check_case = [&](const char *label, std::initializer_list<std::pair<const char *, const char *>> env,
                          bool expect_ok, const char *missing_kernel = nullptr) {
        // Modify environment single-threaded before Pair spawns MockDev::gpu threads (TSan hygiene).
        for (const auto &e : env)
            setenv(e.first, e.second, 1);
        ba_direct_params prm = ba_direct_default_params();
        prm.ring_slots = 8;
        prm.slot_bytes = 32768;
        for (bool init_async : {false, true}) {
            if (expect_ok && init_async)
                continue;
            Pair p;
            if (missing_kernel)
                p.r[0].dev.missing.insert(missing_kernel);
            assert(p.up(prm, prm, false, false));
            if (init_async)
                assert(ba_async_enable(&p.r[0].backend));
            assert(ba_is_async(&p.r[0].backend) == init_async);
            const bool started = ba_comm_direct_start(p.r[0].ctx, false);
            if (started != expect_ok) {
                fprintf(stderr, "FAIL test_unsafe_wait_rejected (%s, init_async=%d): started=%d expected=%d\n", label,
                        (int)init_async, (int)started, (int)expect_ok);
                assert(started == expect_ok);
            }
            if (!expect_ok) {
                if (p.r[0].dev.wide || p.r[0].dev.defer || p.r[0].dev.async != init_async || p.r[0].dev.check) {
                    fprintf(stderr,
                            "FAIL test_unsafe_wait_rejected (%s, init_async=%d): leaked wide=%d defer=%d async=%d check=%d\n",
                            label, (int)init_async, (int)p.r[0].dev.wide, (int)p.r[0].dev.defer, (int)p.r[0].dev.async,
                            p.r[0].dev.check != nullptr);
                    assert(!p.r[0].dev.wide && !p.r[0].dev.defer && p.r[0].dev.async == init_async && !p.r[0].dev.check);
                }
            }
            p.down();
            assert(!p.r[0].dev.wide && !p.r[0].dev.defer && !p.r[0].dev.check);
            if (!expect_ok)
                assert(p.r[0].dev.async == init_async);
        }
        for (const auto &e : env)
            unsetenv(e.first);
        printf("ok wait validation %-48s -> %s\n", label, expect_ok ? "accepted" : "refused (no leaked wide/defer/async)");
    };

    // 1. Oversized single-line wait override: COMM_FAST_WAIT=1,1073741824 (~28.7 s blind gap)
    check_case("FAST_CHAIN=1, FAST_WAIT=1,1073741824",
               {{"GGML_AGX_COMM_FAST_CHAIN", "1"}, {"GGML_AGX_COMM_FAST_WAIT", "1,1073741824"}}, false);
    // 2. Total <= 78% of 2 s fence (350 ms <= 1560 ms), but single poll gap 350 ms > 250 ms limit
    check_case("FAST_CHAIN=1, WAIT_LINES=1, FAST_WAIT=1,10000000",
               {{"GGML_AGX_COMM_FAST_CHAIN", "1"}, {"GGML_AGX_COMM_WAIT_LINES", "1"}, {"GGML_AGX_COMM_FAST_WAIT", "1,10000000"}},
               false);
    // 3. Raw oversized GGML_AGX_COMM_WAIT_PAUSE (old 1<<23 default) in deferred and chained modes
    check_case("DEFER=1, WAIT_PAUSE=64,3,8388608",
               {{"GGML_AGX_COMM_DEFER", "1"}, {"GGML_AGX_COMM_WAIT_PAUSE", "64,3,8388608"}}, false);
    check_case("FAST_CHAIN=1, WAIT_PAUSE=64,3,8388608",
               {{"GGML_AGX_COMM_FAST_CHAIN", "1"}, {"GGML_AGX_COMM_WAIT_PAUSE", "64,3,8388608"}}, false);
    // 4. Gap OK (70 ms <= 250 ms) but total (~3680 ms) > 78% of 2 s fence -> refused; accepted when fence=6000 ms
    check_case("DEFER=1, WAIT_PAUSE=64,3,2000000 (2 s fence)",
               {{"GGML_AGX_COMM_DEFER", "1"}, {"GGML_AGX_COMM_WAIT_PAUSE", "64,3,2000000"}}, false);
    check_case("DEFER=1, WAIT_PAUSE=64,3,2000000 (6 s fence)",
               {{"GGML_AGX_COMM_DEFER", "1"}, {"GGML_AGX_COMM_WAIT_PAUSE", "64,3,2000000"}, {"GGML_AGX_FENCE_WAIT_MS", "6000"}},
               true);
    // 5. Raised 20 s fence still refuses > 250 ms uninterruptible poll gap (8M * 35 ns = 280 ms)
    check_case("DEFER=1, WAIT_PAUSE=64,3,8000000 (20 s fence)",
               {{"GGML_AGX_COMM_DEFER", "1"}, {"GGML_AGX_COMM_WAIT_PAUSE", "64,3,8000000"}, {"GGML_AGX_FENCE_WAIT_MS", "20000"}},
               false);
    // 6. Coherent wait (comm_wait_c) validates both total budget and poll gap
    check_case("COHERENT_WAIT=1, WAIT_PAUSE=64,3,2000000",
               {{"GGML_AGX_COMM_COHERENT_WAIT", "1"}, {"GGML_AGX_COMM_WAIT_PAUSE", "64,3,2000000"}}, false);
    check_case("COHERENT_WAIT=1, LINES=1, PAUSE=10000000,31,10000000",
               {{"GGML_AGX_COMM_COHERENT_WAIT", "1"},
                {"GGML_AGX_COMM_WAIT_LINES", "1"},
                {"GGML_AGX_COMM_WAIT_PAUSE", "10000000,31,10000000"}},
               false);
    // 7. Post-selection proof: WAIT_PAUSE=64,3,1000000 fits comm_wait_f (~1095 ms <= 1560 ms)
    //    but exceeds 2 s fence on comm_wait_hb (~1960 ms > 1560 ms) when comm_wait_f is absent.
    check_case("FAST_CHAIN=1, WAIT_PAUSE=64,3,1000000 (comm_wait_f)",
               {{"GGML_AGX_COMM_FAST_CHAIN", "1"}, {"GGML_AGX_COMM_WAIT_PAUSE", "64,3,1000000"}}, true);
    check_case("FAST_CHAIN=1, WAIT_PAUSE=64,3,1000000 (fallback hb)",
               {{"GGML_AGX_COMM_FAST_CHAIN", "1"}, {"GGML_AGX_COMM_WAIT_PAUSE", "64,3,1000000"}}, false, "comm_wait_f");

    for (size_t i = 0; i < saved.size(); ++i)
        if (saved[i].second)
            setenv(names[i], saved[i].first.c_str(), 1);
}

// Submission-timed repeated-delay regression tests.
// With ONE absolute retirement deadline per submission (no per-launch clock reset)
// and 20 ms scaled per-exchange delay (models 80 ms real at 4x scale vs 500 ms scaled
// / 2000 ms real fence):
//   - Deferred mode (COMM_DEFER=1, 32 slots): PASSES all 40 slow-but-successful sums
//     without stall AND fails cleanly with BD_FAIL_WAIT (before fence timeout) on late stall.
//   - Chained mode (COMM_FAST_CHAIN=1, 32 slots): FAILS by hitting the submission fence
//     deadline (job_timed_out=1) BOTH without stall (32*20ms=640ms > 500ms) AND with late
//     stall, while keeping timed-out jobs and buffers live cleanly through teardown.
static void test_repeated_delay()
{
    static const char *const env_names[] = {
        "GGML_AGX_COMM_RING",       "GGML_AGX_COMM_SLOT_BYTES", "GGML_AGX_COMM_WAIT_LINES",
        "GGML_AGX_COMM_WAIT_PAUSE", "GGML_AGX_COMM_DEAD_ITERS", "GGML_AGX_COMM_BEAT_US",
        "GGML_AGX_COMM_XCHG_MS",    "GGML_AGX_COMM_ONE_SUBMIT", "GGML_AGX_COMM_DEFER",
        "GGML_AGX_COMM_FAST_CHAIN", "GGML_AGX_COMM_FAST_SCAN",  "GGML_AGX_COMM_FAST_MARKLESS",
        "GGML_AGX_COMM_FAST_WAIT",  "GGML_AGX_COMM_FAST_PIN",   "GGML_AGX_COMM_COHERENT_WAIT",
        "GGML_AGX_FENCE_WAIT_MS",
    };
    std::vector<std::pair<std::string, bool>> saved;
    for (const char *n : env_names) {
        const char *v = getenv(n);
        saved.push_back({v ? v : "", v != nullptr});
        unsetenv(n);
    }
    setenv("GGML_AGX_COMM_DEFER", "1", 1);
    const ba_direct_params prod_defer = ba_direct_default_params();
    unsetenv("GGML_AGX_COMM_DEFER");
    setenv("GGML_AGX_COMM_FAST_CHAIN", "1", 1);
    const ba_direct_params prod_fast = ba_direct_default_params();
    unsetenv("GGML_AGX_COMM_FAST_CHAIN");
    for (size_t i = 0; i < saved.size(); ++i)
        if (saved[i].second)
            setenv(env_names[i], saved[i].first.c_str(), 1);

    constexpr double kTimeScale = 4.0;
    constexpr unsigned kFenceMs = 2000;
    constexpr unsigned kScaledFenceMs = (unsigned)(kFenceMs / kTimeScale); // 500 ms
    constexpr unsigned kDelayMs = 20;                                      // models 80 ms per exchange
    constexpr double kScaledIterNs = 26.7 / kTimeScale;                    // 6.675 ns/iter

    int failures = 0;
    for (int late_stall = 0; late_stall < 2; ++late_stall) {
        for (int chained = 0; chained < 2; ++chained) {
            const char *mode = chained ? "chained (FAST_CHAIN=1, ring=32)" : "deferred (COMM_DEFER=1, ring=32)";
            const char *kind = late_stall ? "repeated 80ms delay + late stall@31" : "repeated 80ms delay, no stall";
            ba_direct_params prm = chained ? prod_fast : prod_defer;
            prm.ring_slots = 32;
            prm.slot_bytes = 32768;
            prm.beat_us = std::max(100u, (unsigned)(prm.beat_us / kTimeScale));
            prm.xchg_timeout_ms = 1250; // models 5000 ms > 2000 ms fence

            Pair p;
            assert(p.up(prm, prm));
            // Arm submission fence deadline, wait pacing, and repeated per-exchange delay AFTER startup probe.
            p.r[0].dev.job_timeout_ms = kScaledFenceMs;
            p.r[1].dev.job_timeout_ms = late_stall ? 5000u : kScaledFenceMs;
            p.r[0].dev.wait_iter_ns = p.r[1].dev.wait_iter_ns = kScaledIterNs;
            {
                std::lock_guard<std::mutex> lock(g_link_mu);
                g_links[p.r[0].fd].per_exchange_delay_ms = kDelayMs;
                g_links[p.r[1].fd].per_exchange_delay_ms = kDelayMs;
            }

            std::vector<Op> script(40);
            for (Op &op : script)
                op.n = 2048;
            RunOpts o;
            o.seed0 = 9100 + (uint32_t)(late_stall * 200 + chained * 100);
            o.stop_rank1_after = late_stall ? 31 : -1;
            Result res[2];
            run_both(p, script, o, res);

            const ba_direct_counters c0 = p.counters(0);
            const bool timed_out = p.r[0].dev.job_timed_out.load();
            const long wlim = p.r[0].dev.wait_limit.load();
            const long wdead = p.r[0].dev.wait_dead.load();

            if (!chained && !late_stall) {
                expect_clean(p, script, prm, res);
                assert(res[0].verified == 40 && res[1].verified == 40);
                printf("ok %-36s %-34s -> PASS (40/40 verified, 0 fence timeouts, jobs=%lu)\n", kind, mode,
                       (unsigned long)c0.jobs);
            } else if (!chained && late_stall) {
                const bool ok = (res[0].failed_at >= 0 || !res[0].sync_ok) && !timed_out && wlim == 1 && wdead == 0 &&
                                c0.error == ETIMEDOUT && c0.error_seq == 31;
                if (!ok) {
                    fprintf(stderr,
                            "FAIL %s %s: timed_out=%d wait_limit=%ld wait_dead=%ld error=%d error_seq=%lu\n", kind,
                            mode, (int)timed_out, wlim, wdead, c0.error, (unsigned long)c0.error_seq);
                    ++failures;
                } else {
                    printf("ok %-36s %-34s -> PASS (clean BD_FAIL_WAIT at seq %lu, 0 fence timeouts, jobs=%lu)\n", kind,
                           mode, (unsigned long)c0.error_seq, (unsigned long)c0.jobs);
                }
            } else {
                // Chained mode: single 32-slot submission exceeds the absolute retirement deadline.
                const bool ok = timed_out && !res[0].sync_ok;
                if (!ok) {
                    fprintf(stderr,
                            "FAIL %s %s: expected submission fence timeout, got timed_out=%d sync_ok=%d wait_limit=%ld\n",
                            kind, mode, (int)timed_out, (int)res[0].sync_ok, wlim);
                    ++failures;
                } else {
                    printf("ok %-36s %-34s -> EXPECTED FAIL (hit submission fence deadline, max_job_marks=%ld, jobs=%lu)\n",
                           kind, mode, p.r[0].dev.max_job_marks.load(), (unsigned long)c0.jobs);
                }
            }
            p.down();
        }
    }
    assert(failures == 0);
}

// The stop guard of agx.c is not linked into this suite: this stands in for
// its hook table, and test_stop_hook plays the signal handler.
static std::mutex g_hook_mu;
static std::vector<std::pair<void (*)(void *), void *>> g_hooks;
extern "C" int agx_stop_hook(void (*fn)(void *), void *arg, int add)
{
    std::lock_guard<std::mutex> lock(g_hook_mu);
    if (add) {
        g_hooks.push_back({fn, arg});
        return 0;
    }
    for (size_t i = 0; i < g_hooks.size(); ++i)
        if (g_hooks[i].first == fn && g_hooks[i].second == arg) {
            g_hooks.erase(g_hooks.begin() + (long)i);
            return 0;
        }
    return -1;
}

// A stop while GPU kernels wait for a peer that never arrives: the hook, called
// once as from the signal handler, must end the waits long before any timeout,
// also when the comm thread is writing bell sets at that moment.
static void test_stop_hook()
{
    for (int round = 0; round < 6; ++round) {
        auto t0 = Clock::now();
        Pair p;
        ba_direct_params prm = test_params();
        prm.xchg_timeout_ms = prm.mark_timeout_ms = prm.land_timeout_ms = 20000;
        assert(p.up(prm, prm));
        {
            std::lock_guard<std::mutex> lock(g_hook_mu);
            assert(g_hooks.size() == 2); // one per started rank
        }
        std::vector<Op> script(400);
        for (size_t i = 0; i < script.size(); ++i)
            script[i].n = 2000 + i;
        RunOpts o;
        o.seed0 = 4100;
        o.stop_rank1_after = 300; // rank 0 queues on; its kernels wait for rank 1
        std::thread handler([&] {
            usleep(useconds_t(1000 + round * 7000)); // early rounds land among live exchanges
            std::vector<std::pair<void (*)(void *), void *>> hooks;
            {
                std::lock_guard<std::mutex> lock(g_hook_mu);
                hooks = g_hooks;
            }
            for (auto &h : hooks)
                h.first(h.second);
        });
        Result res[2];
        run_both(p, script, o, res);
        handler.join();
        assert(res[0].failed_at >= 0 || !res[0].sync_ok);
        assert(since(t0) < 8.0);
        p.down();
        {
            std::lock_guard<std::mutex> lock(g_hook_mu);
            assert(g_hooks.empty()); // removed at quiesce, after the drain
        }
    }
    printf("ok stop hook: waits released once, no timeout needed, hook removed at quiesce\n");
}

static bool g_count_mesh_links = false;
static std::mutex g_mesh_mu;
static std::condition_variable g_mesh_ready;
static std::map<int, unsigned> g_mesh_exchanges;
static std::atomic<bool> g_mesh_fault{false};

static int comm_test_ioctl(int fd, unsigned long req, void *arg)
{
    if (req == kPrime)
        return test_ioctl(fd, req, arg);
    // The first data exchange must be able to enter all three ioctls before
    // any one returns. The 64-byte setup hello alone proves no data moved.
    const bool data = g_count_mesh_links && req == TB_XDMA_IOCTL_EXCHANGE_REG &&
                      static_cast<const tb_xdma_xreg *>(arg)->len > 64;
    if (data) {
        std::unique_lock<std::mutex> lock(g_mesh_mu);
        if (++g_mesh_exchanges[fd] == 1) {
            g_mesh_ready.notify_all();
            assert(g_mesh_ready.wait_for(lock, std::chrono::seconds(20), [] { return g_mesh_exchanges.size() == 3; }));
        }
    }
    int rc = tb_xdma_fake_ioctl(fd, req, arg);
    // Simulate uncertain completion on one cable while its siblings drain.
    return data && !rc && g_mesh_fault.exchange(false) ? -EIO : rc;
}

// Through comm.cpp itself: ggml's three hooks, the bootstrap callback and
// the negotiation, one process per rank as rpc-server runs them.
static void test_through_comm(bool rank1_offers, bool check)
{
    auto init_rank = (ggml_backend_comm_init_rank_t)ba_comm_get_proc_address("ggml_backend_comm_init_rank");
    auto allreduce =
        (ggml_backend_comm_allreduce_tensor_t)ba_comm_get_proc_address("ggml_backend_comm_allreduce_tensor");
    auto comm_free = (ggml_backend_comm_free_t)ba_comm_get_proc_address("ggml_backend_comm_free");
    assert(init_rank && allreduce && comm_free);
    int fds[2], p01[2], p10[2];
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0 && pipe(p01) == 0 && pipe(p10) == 0);
    fflush(nullptr);
    pid_t pid = fork();
    assert(pid >= 0);
    const int rank = pid == 0 ? 1 : 0;
    close(fds[rank ^ 1]);
    struct Boot {
        int rank, rfd, wfd;
    } boot{rank, rank == 0 ? p10[0] : p01[0], rank == 0 ? p01[1] : p10[1]};
    close(rank == 0 ? p10[1] : p01[1]);
    close(rank == 0 ? p01[0] : p10[0]);
    auto cb = [](void *ud, const void *s, void *r, size_t n) -> bool {
        auto *b = static_cast<Boot *>(ud);
        auto wr = [](int fd, const void *p, size_t sz) {
            const auto *c = (const uint8_t *)p;
            while (sz) {
                ssize_t w = write(fd, c, sz);
                if (w <= 0)
                    return false;
                c += w;
                sz -= (size_t)w;
            }
            return true;
        };
        auto rd = [](int fd, void *p, size_t sz) {
            auto *c = (uint8_t *)p;
            while (sz) {
                ssize_t g = read(fd, c, sz);
                if (g <= 0)
                    return false;
                c += g;
                sz -= (size_t)g;
            }
            return true;
        };
        auto *dst = (uint8_t *)r;
        if (b->rank == 0) {
            memcpy(dst, s, n);
            return rd(b->rfd, dst + n, n) && wr(b->wfd, dst, 2 * n);
        }
        return wr(b->wfd, s, n) && rd(b->rfd, dst, 2 * n);
    };
    char fdstr[16];
    snprintf(fdstr, sizeof(fdstr), "%d", fds[rank]);
    setenv("GGML_AGX_XDMA_FD", fdstr, 1);
    setenv("GGML_AGX_COMM_STATS", "1", 1);
    if (rank == 0 || rank1_offers)
        setenv("GGML_AGX_COMM_DIRECT", "1", 1);
    else
        unsetenv("GGML_AGX_COMM_DIRECT");
    setenv("GGML_AGX_COMM_CHECK", check ? "1" : "0", 1);
    setenv("GGML_AGX_COMM_WAIT_PAUSE", "64,3,786432", 1);
    {
        MockDev dev;
        dev.rank = rank;
        dev.drm_fd = open("/dev/null", O_RDWR | O_CLOEXEC);
        g_drm[dev.drm_fd] = &dev;
        ggml_backend backend{};
        backend.iface.get_name = [](ggml_backend_t) { return "AGX0"; };
        backend.context = &dev;
        ba_comm_direct_ioctl = comm_test_ioctl;
        void *comm = init_rank(&backend, rank, 2, cb, &boot);
        assert(comm);
        // Direct mode only when both ranks offered it.
        assert(dev.async == rank1_offers && (dev.check != nullptr) == rank1_offers);
        {
            // What the environment asks for is what a tool is told runs: this mock GPU can do all of it.
            // (The pin depends on the machine the test runs on.)
            auto mode = (uint32_t (*)(void *))ba_comm_get_proc_address("ggml_agx_comm_direct_mode");
            const ba_direct_params env = ba_direct_default_params();
            const uint32_t fast = (env.fast_scan ? BD_FAST_SCAN : 0) | (env.fast_markless ? BD_FAST_MARKLESS : 0) |
                                  (env.fast_wait[0] && !env.coherent_wait ? BD_FAST_WAIT : 0);
            assert(mode && mode(nullptr) == 0);
            assert((mode(comm) & ~(BD_FAST_PIN << 8)) == (!rank1_offers ? 0 : 1u | (env.one_submit ? 2u | fast << 8 : 0u)));
        }
        assert((dev.staging.cpu_base != nullptr) == rank1_offers);
        std::vector<Tensor> ts;
        std::vector<Op> ops;
        for (int j = 0; j < 40; ++j) {
            Op op;
            op.n = j % 7 == 3 ? 70000 : 5120;
            op.type = j % 11 == 5 ? GGML_TYPE_F16 : GGML_TYPE_F32;
            Tensor x = make_tensor(&dev, op, op.n);
            x.t.flags = GGML_TENSOR_FLAG_COMPUTE;
            for (size_t i = 0; i < op.n; ++i)
                put(op.type, (uint8_t *)x.t.data + i * x.stride, gen(rank, 70 + (uint32_t)j, i));
            ggml_tensor *t = &x.t;
            assert(allreduce(comm, &t));
            ts.push_back(x);
            ops.push_back(op);
        }
        assert(ba_synchronize(&backend));
        for (size_t j = 0; j < ts.size(); ++j) {
            for (size_t i = 0; i < ops[j].n; ++i) {
                uint8_t want[4];
                expect(ops[j], 70 + (uint32_t)j, i, want);
                assert(!memcmp((uint8_t *)ts[j].t.data + i * ts[j].stride, want, type_size(ops[j].type)));
            }
            free_tensor(ts[j]);
        }
        const int threads = thread_baseline();
        comm_free(comm);
        assert(!dev.check && !dev.staging.cpu_base && dev.staging_allocs == dev.staging_frees);
        assert(threads_settle(threads - (rank1_offers ? 2 : 0))); // comm thread and heartbeat thread
        g_drm.erase(dev.drm_fd);
        ba_comm_direct_ioctl = test_ioctl;
    }
    close(boot.rfd);
    close(boot.wfd);
    close(fds[rank]);
    if (rank == 1) {
        fflush(nullptr);
        _exit(0);
    }
    int status = 0;
    assert(waitpid(pid, &status, 0) == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0);
    unsetenv("GGML_AGX_XDMA_FD");
    unsetenv("GGML_AGX_COMM_DIRECT");
    unsetenv("GGML_AGX_COMM_CHECK");
    unsetenv("GGML_AGX_COMM_STATS");
    unsetenv("GGML_AGX_COMM_WAIT_PAUSE");
    printf("ok through comm.cpp: %s%s\n",
           rank1_offers ? "both ranks offer direct mode" : "the peer does not offer it, both run host-staged",
           check ? ", check mode" : "");
}

struct RingBoot {
    int rank;
    std::vector<int> peers;
};

static bool transfer_boot(int fd, void *buffer, size_t size, bool sending)
{
    auto *pos = static_cast<uint8_t *>(buffer);
    while (size) {
        const ssize_t moved = sending ? write(fd, pos, size) : read(fd, pos, size);
        if (moved < 0 && errno == EINTR)
            continue;
        if (moved <= 0)
            return false;
        pos += moved;
        size -= (size_t)moved;
    }
    return true;
}

static bool ring_bootstrap(void *opaque, const void *send, void *receive, size_t size)
{
    auto &boot = *static_cast<RingBoot *>(opaque);
    auto *gathered = static_cast<uint8_t *>(receive);
    memcpy(gathered + boot.rank * size, send, size);
    if (boot.rank != 0) {
        return transfer_boot(boot.peers[0], gathered + boot.rank * size, size, true) &&
               transfer_boot(boot.peers[0], gathered, size * boot.peers.size(), false);
    }
    for (size_t rank = 1; rank < boot.peers.size(); ++rank)
        if (!transfer_boot(boot.peers[rank], gathered + rank * size, size, false))
            return false;
    for (size_t rank = 1; rank < boot.peers.size(); ++rank)
        if (!transfer_boot(boot.peers[rank], gathered, size * boot.peers.size(), true))
            return false;
    return true;
}

enum class RingMode { Host, Direct, Fallback, Invalid, Mismatch, MixedLinks };

static void run_ring_rank(int world, RingMode mode, bool check, RingBoot &boot, const std::vector<int> &links, bool mesh)
{
    const int rank = boot.rank;
    const bool direct = mode == RingMode::Direct;
    std::string fds;
    for (int fd : links) {
        if (!fds.empty())
            fds += ',';
        fds += std::to_string(fd);
    }
    setenv("GGML_AGX_XDMA_FD", fds.c_str(), 1);
    g_count_mesh_links = mesh && direct;
    const bool mismatch = mode == RingMode::Mismatch;
    setenv("GGML_AGX_COMM_DIRECT", direct || mismatch || (mode == RingMode::Fallback && rank != 1) ? "1" : "0", 1);
    if (mismatch) check = rank == 1;
    if (mesh) setenv("GGML_AGX_COMM_STATS", "1", 1);
    if (mesh && check) {
        setenv("GGML_AGX_COMM_RING", "2", 1);
        setenv("GGML_AGX_COMM_SLOT_BYTES", "32768", 1);
    }
    setenv("GGML_AGX_COMM_DEFER", check ? "1" : "0", 1);
    setenv("GGML_AGX_COMM_CHECK", check ? "1" : "0", 1);
    setenv("GGML_AGX_COMM_WAIT_PAUSE", "64,3,786432", 1);
    setenv("GGML_AGX_COMM_WIRE_BF16", "1", 1);
    setenv("GGML_AGX_COMM_LARGE_WIRE", "bf16", 1);

    auto init_rank = (ggml_backend_comm_init_rank_t)ba_comm_get_proc_address("ggml_backend_comm_init_rank");
    auto allreduce =
        (ggml_backend_comm_allreduce_tensor_t)ba_comm_get_proc_address("ggml_backend_comm_allreduce_tensor");
    auto comm_free = (ggml_backend_comm_free_t)ba_comm_get_proc_address("ggml_backend_comm_free");
    assert(init_rank && allreduce && comm_free);

    MockDev dev;
    dev.rank = rank;
    dev.drm_fd = open("/dev/null", O_RDWR | O_CLOEXEC);
    assert(dev.drm_fd >= 0);
    g_drm[dev.drm_fd] = &dev;
    ggml_backend backend{};
    backend.iface.get_name = [](ggml_backend_t) { return "AGX0"; };
    backend.context = &dev;
    ba_comm_direct_ioctl = comm_test_ioctl;
    const int threads = thread_baseline();
    void *comm = init_rank(&backend, rank, world, ring_bootstrap, &boot);
    assert((comm != nullptr) == (mode != RingMode::Invalid && mode != RingMode::MixedLinks && !mismatch));
    if (comm) {
        assert(dev.async == direct && (dev.check != nullptr) == direct);
        assert((dev.staging.cpu_base != nullptr) == direct);

        // Queue small reductions together, including a GPU-produced partial result.
        std::vector<Tensor> tensors;
        std::vector<Op> operations;
        for (int j = 0; j < 12; ++j) {
            Op op;
            op.n = 1537 + j;
            op.inactive = j % 2 ? world - 1 : -1;
            operations.push_back(op);
        }
        const size_t gpu_ops = operations.size();
        if (mesh) {
            if (direct) {
                operations.push_back({GGML_TYPE_F32, 4097, 0, K_STRIDED});
                operations.push_back({GGML_TYPE_BF16, 37, 1, K_MISALIGNED});
            }
            operations.insert(operations.end(), {{GGML_TYPE_F32, 1, -1},
                                                {GGML_TYPE_F32, 2, 1},
                                                {GGML_TYPE_F32, 7, 2}});
        }
        operations.push_back({GGML_TYPE_F32, 200003, 1});
        operations.push_back({GGML_TYPE_F16, 70003, world - 1});
        operations.push_back({GGML_TYPE_BF16, 70001, 0});
        for (size_t j = 0; j < operations.size(); ++j) {
            const Op &op = operations[j];
            tensors.push_back(make_tensor(&dev, op, op.n));
            Tensor &x = tensors.back();
            const bool active = rank != op.inactive;
            x.t.flags = active ? GGML_TENSOR_FLAG_COMPUTE : 0;
            if (direct && j < gpu_ops) {
                ba_args fill{};
                fill.buffers[0] = (uint64_t)(uintptr_t)x.t.data ^ kGpuBias;
                fill.push[BD_P_COUNT] = (uint32_t)op.n;
                fill.push[3] = (uint32_t)rank;
                fill.push[4] = active ? 0 : 1;
                fill.push[5] = 1;
                fill.groups[0] = (uint32_t)((op.n + 31) / 32);
                fill.groups[1] = fill.groups[2] = 1;
                assert(ba_enqueue(&backend, "test_fill", &fill));
            } else {
                for (size_t i = 0; i < op.n; ++i)
                    put(op.type, (uint8_t *)x.t.data + i * x.stride, active ? ring_value(rank, i, op.type) : NAN);
            }
            ggml_tensor *t = &x.t;
            assert(allreduce(comm, &t));
        }
        assert(ba_synchronize(&backend));
        for (size_t j = 0; j < operations.size(); ++j) {
            const Op &op = operations[j];
            Tensor &x = tensors[j];
            for (size_t i = 0; i < op.n; ++i) {
                float sum = 0;
                for (int peer = 0; peer < world; ++peer)
                    if (peer != op.inactive)
                        sum += ring_value(peer, i, op.type);
                uint8_t expected[4];
                put(op.type, expected, sum);
                assert(!memcmp((uint8_t *)x.t.data + i * x.stride, expected, type_size(op.type)));
            }
            free_tensor(x);
        }
        assert((dev.checks > 0) == direct);
        if (g_count_mesh_links) {
            {
                std::lock_guard<std::mutex> lock(g_mesh_mu);
                assert(g_mesh_exchanges.size() == 3);
                for (const auto &link : g_mesh_exchanges)
                    assert(link.second >= 2 * gpu_ops);
            }
            // F16 uses the synchronous registered path, so failure must be
            // observable at return and no later collectives may be accepted.
            Op op{GGML_TYPE_F16, 1024, -1};
            Tensor x = make_tensor(&dev, op, op.n);
            ggml_tensor *t = &x.t;
            g_mesh_fault.store(true);
            assert(!allreduce(comm, &t) && !g_mesh_fault.load());
            assert(!allreduce(comm, &t));
            free_tensor(x);
        }
        comm_free(comm);
        g_count_mesh_links = false;
    }
    assert(!dev.check && !dev.staging.cpu_base && dev.staging_allocs == dev.staging_frees);
    assert(threads_settle(threads));
    assert(g_hooks.empty());
    g_drm.erase(dev.drm_fd);
}

struct SocketPair {
    int fd[2];
};

static void test_ring(int world, RingMode mode, bool check = false, bool mesh = false)
{
    std::vector<std::pair<int, int>> edges;
    if (mesh) {
        assert(world == 4);
        for (int a = 0; a < world; ++a)
            for (int b = a + 1; b < world; ++b) {
                if (mode == RingMode::MixedLinks && a == 0 && b == 2)
                    continue;
                if (mode == RingMode::Invalid && ((a == 0 && b == 2) || (a == 1 && b == 3)))
                    edges.emplace_back(a == 0 ? 0 : 2, a == 0 ? 1 : 3);
                else
                    edges.emplace_back(a, b);
            }
    } else {
        for (int rank = 0; rank < world; ++rank)
            edges.emplace_back(rank, (rank + 1) % world);
    }
    std::vector<SocketPair> links(edges.size()), boots(world - 1);
    for (auto &link : links)
        assert(socketpair(AF_UNIX, SOCK_STREAM, 0, link.fd) == 0);
    for (auto &boot : boots)
        assert(socketpair(AF_UNIX, SOCK_STREAM, 0, boot.fd) == 0);
    fflush(nullptr);
    std::vector<pid_t> children;
    for (int physical = 0; physical < world; ++physical) {
        pid_t pid = fork();
        assert(pid >= 0);
        if (pid != 0) {
            children.push_back(pid);
            continue;
        }

        alarm(30);
        int rank = physical;
        if (!mesh && mode == RingMode::Invalid && (rank == 1 || rank == 2))
            rank = 3 - rank;
        std::vector<int> local_links;
        for (size_t i = 0; i < links.size(); ++i) {
            const int endpoints[] = {edges[i].first, edges[i].second};
            for (int end = 0; end < 2; ++end) {
                const int fd = links[i].fd[end];
                if (physical == endpoints[end])
                    local_links.push_back(fd);
                else
                    close(fd);
            }
        }
        if (mesh)
            std::rotate(local_links.begin(), local_links.begin() + rank % local_links.size(), local_links.end());
        else if (rank % 2 == 0 && physical != 0)
            std::reverse(local_links.begin(), local_links.end());

        RingBoot boot{rank, std::vector<int>(world, -1)};
        for (int peer = 1; peer < world; ++peer) {
            const auto &pair = boots[peer - 1];
            if (rank == 0)
                boot.peers[peer] = pair.fd[0];
            else
                close(pair.fd[0]);
            if (rank == peer)
                boot.peers[0] = pair.fd[1];
            else
                close(pair.fd[1]);
        }
        run_ring_rank(world, mode, check, boot, local_links, mesh);
        for (int fd : local_links)
            close(fd);
        for (int fd : boot.peers)
            if (fd >= 0)
                close(fd);
        fflush(nullptr);
        _exit(0);
    }
    for (const auto *pairs : {&links, &boots})
        for (const auto &pair : *pairs)
            for (int fd : pair.fd)
                close(fd);
    for (pid_t child : children) {
        int status = 0;
        assert(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0);
    }
    const char *names[] = {"host", "direct", "direct offer declined", "invalid topology", "direct hello mismatch",
                           "mixed two- and three-link topology"};
    printf("ok %d-rank comm.cpp %s: %s%s\n", world, mesh ? "mesh" : "ring", names[(int)mode],
           check ? ", check mode" : "");
}

int main()
{
    setvbuf(stdout, nullptr, _IOLBF, 0);
    alarm(60 * 30); // a hang is a failure
    // Warm pinned boltlink/lib/tb_xdma_sum.h's x86_64 lazy AVX2/F16C dispatch
    // cache once single-threaded before spawning rank threads (TSan hygiene).
    {
        float z = 0.0f;
        tbx_sum_f32(&z, &z, &z, 1);
        (void)tb_xdma_sum_impl();
    }
    tb_xdma_fake_dmabuf = fake_dmabuf;
    ba_comm_direct_ioctl = test_ioctl;
    const int s = scale();

    test_fast_env();
    test_unsafe_wait_rejected();
    // Before any thread exists: these fork.
    test_through_comm(true, false);
    test_through_comm(true, true);
    test_through_comm(false, false);
    test_ring(3, RingMode::Host);
    test_ring(3, RingMode::Direct);
    test_ring(3, RingMode::Direct, true);
    test_ring(4, RingMode::Host);
    test_ring(4, RingMode::Direct, true);
    test_ring(5, RingMode::Direct, true);
    test_ring(5, RingMode::Fallback);
    test_ring(4, RingMode::Invalid);
    // Rank 3 passes both hellos. It must still abort with the rest of the group.
    test_ring(4, RingMode::Mismatch);
    test_ring(4, RingMode::Host, false, true);
    test_ring(4, RingMode::Direct, false, true);
    test_ring(4, RingMode::Direct, true, true);
    test_ring(4, RingMode::Fallback, false, true);
    test_ring(4, RingMode::Invalid, false, true);
    test_ring(4, RingMode::MixedLinks, false, true);

    test_prepare_free();
    test_teardown();
    test_stalled_peer();
    test_repeated_delay();
    test_chain_defer_cleanup();
    test_stop_hook();
    test_hello_mismatch();
    test_unsupported();

    // Chained submission, whatever mode the environment selects for the rest.
    test_unread_rank("unread rank, run 30", chain_params(8), {82, 80}, 1);
    test_unread_rank("unread rank 0", chain_params(8), {82, 80}, 0);
    {
        std::vector<int> tails;
        for (int n = 1; n <= std::max(8, 40 * s / 100); ++n)
            tails.push_back(n);
        for (uint32_t ring : {2u, 5u, 32u, 64u})
            test_unread_rank(("unread rank, tails, ring " + std::to_string(ring)).c_str(), chain_params(ring), tails, 1);
        test_unread_rank("unread rank, small packets", chain_params(32), tails, 1, 11);
    }
    {
        const bool both[2] = {true, true}, first[2] = {true, false}, second[2] = {false, true};
        for (uint32_t ring : {2u, 5u, 32u, 64u})
            test_prefill_decode(("prefill+decode, ring " + std::to_string(ring)).c_str(), chain_params(ring), both, 0, 0,
                                -1);
        test_prefill_decode("prefill+decode, budget 7", chain_params(32), both, 7, 0, -1);
        test_prefill_decode("prefill+decode, budget 40", chain_params(64), both, 40, 0, 1);
        test_prefill_decode("prefill+decode, one fence", chain_params(16), both, 0, 1, 1);
        test_prefill_decode("prefill+decode, two fences", chain_params(16), both, 0, 2, 0);
        test_prefill_decode("prefill+decode, rank 0 only", chain_params(16), first, 0, 0, 1);
        test_prefill_decode("prefill+decode, rank 1 only", chain_params(16), second, 0, 0, 1);
    }
    test_host_path_first(false);
    test_host_path_first(true);
    test_chain_packing(5, false);
    for (uint32_t ring : {5u, 32u, 64u})
        test_chain_packing(ring, true);
    for (bool fused : {false, true}) {
        test_chain_fallback(false, true, fused);
        test_chain_fallback(true, false, fused);
    }
    test_one_line_wait(false);
    test_one_line_wait(true);

    // The fast chained mode, whatever mode the environment selects for the rest: each mechanism alone, all
    // of them, ranks that differ, and what they fall back to.
    test_fast_budget();
    for (uint32_t what : {(uint32_t)BD_FAST_SCAN, (uint32_t)BD_FAST_MARKLESS, (uint32_t)BD_FAST_WAIT, kFastGpu}) {
        const std::string name = std::string("fast chain,") + (what & BD_FAST_SCAN ? " scan" : "") +
                                 (what & BD_FAST_MARKLESS ? " markless" : "") + (what & BD_FAST_WAIT ? " wait" : "");
        test_fast_pair((name + ", ring 32").c_str(), fast_params(32, what), fast_params(32, what), what, what);
    }
    test_fast_pair("fast chain, all, ring 2", fast_params(2, kFastGpu), fast_params(2, kFastGpu), kFastGpu, kFastGpu);
    {
        ba_direct_params q = fast_params(64, kFastGpu);
        q.check = 1;
        q.coherent_data = 1;
        test_fast_pair("fast chain, all, ring 64, check, coherent", q, q, kFastGpu, kFastGpu);
        // The short lines of a Mac's settings, and a wait that is short lines only.
        q = fast_params(16, kFastGpu);
        q.fast_wait[0] = 24;
        q.fast_wait[1] = 64;
        test_fast_pair("fast chain, all, 24 lines of 64", q, q, kFastGpu, kFastGpu);
        ba_direct_params plain = chain_params(16), deferred = chain_params(16);
        plain.fast_scan = plain.fast_markless = plain.fast_pin = plain.fast_wait[0] = plain.fast_wait[1] = 0;
        deferred = plain;
        deferred.one_submit = 0;
        q = fast_params(16, kFastGpu);
        test_fast_pair("fast chain on rank 0, chained on rank 1", q, plain, kFastGpu, 0);
        test_fast_pair("chained on rank 0, fast chain on rank 1", plain, q, 0, kFastGpu);
        test_fast_pair("fast chain on rank 0, deferred on rank 1", q, deferred, kFastGpu, 0);
        test_fast_pair("markless on rank 0, scan and wait on rank 1", fast_params(16, BD_FAST_MARKLESS),
                       fast_params(16, BD_FAST_SCAN | BD_FAST_WAIT), BD_FAST_MARKLESS, BD_FAST_SCAN | BD_FAST_WAIT);
        // Asked for without chained submission: nothing of it runs.
        ba_direct_params off = fast_params(16, kFastGpu);
        off.one_submit = 0;
        test_fast_pair("fast switches without chained submission", off, off, 0, 0);
    }
    test_fast_late();
    test_fast_degraded();
    test_fast_fused();
    test_fast_limit(false);
    test_fast_limit(true);
    test_fast_pin();
    test_unread_rank("unread rank, fast chain", fast_params(8, kFastGpu), {82, 80}, 1);
    test_unread_rank("unread rank 0, fast chain", fast_params(32, kFastGpu), {82, 80, 3, 1}, 0);
    {
        const bool both[2] = {true, true};
        test_prefill_decode("prefill+decode, fast chain", fast_params(32, kFastGpu), both, 0, 0, -1);
        test_prefill_decode("prefill+decode, fast, budget 7", fast_params(32, kFastGpu), both, 7, 0, 1);
        test_prefill_decode("prefill+decode, fast, one fence", fast_params(16, kFastGpu), both, 0, 1, 1);
        const ba_direct_params q = fast_params(5, kFastGpu);
        test_host_path_first(true, &q);
    }
    for (uint32_t ring : {5u, 32u})
        test_chain_packing(ring, true, kFastGpu);

    ba_direct_params prm = test_params();
    test_decode("decode", prm, std::max(2, 50 * s / 100), false, 0);
    prm.check = 1;
    prm.coherent_data = 1;
    test_decode("decode check coherent", prm, std::max(2, 15 * s / 100), false, 0);
    prm = test_params();
    prm.ring_slots = 2;
    prm.bell_sets = 2;
    prm.slot_bytes = 32768;
    test_decode("decode ring 2", prm, std::max(2, 15 * s / 100), false, 0);
    prm = test_params();
    // The backend blocks in enqueue until older jobs, which wait for the
    // host's doorbell, have retired. The comm thread must not depend on the
    // enqueuing thread.
    test_decode("decode blocking enqueue", prm, std::max(2, 10 * s / 100), true, 0);
    test_decode("decode one fence slot", prm, std::max(2, 10 * s / 100), false, 1);
    test_decode("decode two fence slots", prm, std::max(2, 10 * s / 100), false, 2);

    prm = test_params();
    test_mixed("mixed", prm);
    prm.check = 1;
    test_mixed("mixed check", prm);
    prm.large_wire = 1;
    test_mixed("mixed check, f16 large wire", prm);
    prm.check = 0;
    test_mixed("mixed, f16 large wire", prm);
    prm.large_wire = 2;
    test_mixed("mixed, bf16 large wire", prm);
    prm.large_wire = 0;
    prm = test_params();
    prm.slot_bytes = 16384;
    prm.ring_slots = 2;
    prm.bell_sets = 3;
    test_mixed("mixed 16 KiB slots ring 2", prm);
    prm.ring_slots = 3;
    prm.check = 1;
    test_mixed("mixed 16 KiB ring 3 check", prm);

    test_late_landing();
    test_slow_first_layer();
    test_late_word("late word", test_params());
    prm = test_params();
    prm.fuse_mark = 1;
    test_late_word("late word, fused mark", prm);
    test_mixed("mixed, fused mark", prm);
    prm.check = 1;
    test_mixed("mixed check, fused mark", prm);
    // The mark stored by the last copy, in each submission mode, on both ranks, on one, and with an older pack.
    prm = test_params();
    prm.one_submit = prm.defer = 0;
    test_fused_mark("fused mark", prm, 3, 0, std::max(2, 12 * s / 100));
    prm.defer = 1;
    test_fused_mark("fused mark, deferred", prm, 3, 0, std::max(2, 12 * s / 100));
    test_fused_mark("fused mark, rank 0 only", prm, 1, 0, std::max(2, 6 * s / 100));
    test_fused_mark("fused mark, rank 1 old pack", prm, 3, 2, std::max(2, 6 * s / 100));
    test_fused_mark("fused mark, not asked", prm, 0, 0, std::max(2, 6 * s / 100));
    prm.check = prm.coherent_data = 1;
    test_fused_mark("fused mark, check coherent", prm, 3, 0, std::max(2, 6 * s / 100));
    // Chained: the mark and the wait it announces are in one job, for each way the two ranks can be set up.
    prm = test_params();
    prm.defer = 0;
    prm.one_submit = 1;
    prm.ring_slots = 32;
    prm.slot_bytes = 32768;
    test_fused_mark("fused mark, chained", prm, 3, 0, std::max(2, 12 * s / 100));
    test_fused_mark("chained, rank 0 fuses", prm, 1, 0, std::max(2, 6 * s / 100));
    test_fused_mark("chained, rank 1 old pack", prm, 3, 2, std::max(2, 6 * s / 100));
    test_fused_mark("chained, not asked", prm, 0, 0, std::max(2, 6 * s / 100));
    prm.check = prm.coherent_data = 1;
    test_fused_mark("chained, check coherent", prm, 3, 0, std::max(2, 6 * s / 100));
    prm = chain_params(8);
    test_late_word("late word, chained", prm);
    prm.fuse_mark = 1;
    test_late_word("late word, chained and fused", prm);
    test_unread_rank("unread rank, fused mark", prm, {82, 80}, 1);
    test_stale_lines();
    test_spin_limit();
    test_heartbeat(true);
    test_heartbeat(false);
    test_check_off_by_one();

    FaultCase f;
    f = FaultCase{};
    f.name = "delay 60 ms (no failure)";
    f.kind = F_DELAY;
    f.at = 6;
    f.delay_ms = 60;
    f.expect_failure = false;
    test_fault(f);
    for (int host = 0; host < 2; ++host) {
        for (int fr = 0; fr < 2; ++fr) {
            f = FaultCase{};
            f.name = host ? (fr ? "timeout rank 1, host path" : "timeout rank 0, host path")
                          : (fr ? "timeout rank 1, GPU path" : "timeout rank 0, GPU path");
            f.kind = F_TIMEOUT;
            f.fault_rank = fr;
            f.at = 9;
            f.host_path = host;
            f.expect_errno[fr] = ETIMEDOUT;
            test_fault(f);
            f.name = host ? (fr ? "EIO rank 1, host path" : "EIO rank 0, host path")
                          : (fr ? "EIO rank 1, GPU path" : "EIO rank 0, GPU path");
            f.kind = F_EIO;
            f.at = 2; // the very first reduction
            f.expect_errno[fr] = EIO;
            test_fault(f);
        }
        f = FaultCase{};
        f.name = host ? "peer never arrives, host path" : "peer never arrives, GPU path";
        f.stop_rank1_after = 11;
        f.host_path = host;
        f.expect_errno[0] = ETIMEDOUT;
        test_fault(f);
        f = FaultCase{};
        f.name = host ? "length mismatch, host path" : "length mismatch, GPU path";
        f.mismatch_at = 13;
        f.host_path = host;
        test_fault(f);
    }
    f = FaultCase{};
    f.name = "backend refuses copy+mark";
    f.fail_enqueue_at = 3 * 7 + 1; // per reduction: fill, copy+mark, wait+add
    f.expect_errno[0] = EIO;
    test_fault(f);
    f.name = "backend refuses wait+add";
    f.fail_enqueue_at = 3 * 7 + 2;
    test_fault(f);

    printf("PASS ggml-agx GPU-direct comm offline mock suite\n");
    return 0;
}
