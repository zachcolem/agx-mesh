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
#include <map>
#include <mutex>
#include <string>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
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
    std::deque<std::vector<Launch>> jobs;
    Clock::time_point progress = Clock::now();
    bool quit = false;
    std::thread gpu;

    bool async = false, failed = false, pending = false;
    bool defer = false;                   // ba_defer: enqueues stay open until a cut, a drain or three streams
    std::vector<std::vector<Launch>> open; // not yet submitted
    long cuts = 0;
    ba_mapping staging{};
    bool (*check)(void *) = nullptr;
    void *check_arg = nullptr;
    int drm_fd = -1;

    // Behaviour under test.
    unsigned job_timeout_ms = 2000; // the real backend waits two seconds for a job
    unsigned jitter_us = 0;         // random pauses between launches
    unsigned fence_slots = 0;       // enqueue blocks while this many jobs are outstanding
    bool drain_on_enqueue = false;  // enqueue first waits for every older job
    long fail_enqueue_at = -1;      // this enqueue call (0-based) is refused
    unsigned stale_launches = 0;    // a doorbell line read stays cached this many launches
    unsigned land_late_us = 0;      // part of comm_copy reaches memory after comm_mark
    // comm_wait spends this long on each line instead of its pause in loads,
    // whose real length depends on how busy the test machine is. For tests in
    // which the wait must run out.
    unsigned line_ms = 0;

    // Observations.
    std::atomic<long> enqueues{0}, checks{0}, launches{0}, wait_limit{0}, wait_dead{0}, stale_hits{0}, max_outstanding{0};
    int staging_allocs = 0, staging_frees = 0;
    std::atomic<bool> job_timed_out{false};
    uint64_t rng = 1;
    std::unordered_map<uintptr_t, std::pair<uint32_t, long>> line_cache;
    std::unordered_map<uintptr_t, uint32_t> beat_cache;
    std::vector<std::pair<uint32_t *, uint32_t>> late;

    MockDev() { gpu = std::thread([this] { run(); }); }
    ~MockDev()
    {
        {
            std::lock_guard<std::mutex> lock(qmu);
            quit = true;
        }
        qcv_work.notify_all();
        gpu.join();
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
        if (l.name == "comm_copy" || l.name == "comm_copy_c") {
            assert(lanes >= count && lanes < (size_t)count + 32);
            const uint32_t *src = (const uint32_t *)resolve(a.buffers[0], (size_t)count * 4);
            uint32_t *dst = (uint32_t *)resolve(a.buffers[1], (size_t)count * 4);
            assert((uint8_t *)dst >= (uint8_t *)staging.cpu_base);
            if (load((const uint32_t *)resolve(a.buffers[2], BD_PAGE) + BD_C_FAIL))
                return;
            for (uint32_t i = 0; i < count; ++i) {
                uint32_t v = src[i] & keep;
                v = v == BD_EMPTY ? 0x7fc00000u : v;
                // Some lines reach memory only after the mark.
                if (land_late_us && i % 3 == 2)
                    late.push_back({dst + i, v});
                else
                    __atomic_store_n(dst + i, v, __ATOMIC_RELAXED);
            }
        } else if (l.name == "comm_mark") {
            uint32_t *w = (uint32_t *)resolve(a.buffers[0], BD_PAGE);
            store(w + BD_C_OUT_SEQ, seq);
            if (!late.empty()) {
                usleep(land_late_us);
                for (auto &e : late)
                    __atomic_store_n(e.first, e.second, __ATOMIC_RELEASE);
                late.clear();
            }
        } else if (l.name == "comm_wait" || l.name == "comm_wait_hb") {
            uint32_t *w = (uint32_t *)resolve(a.buffers[0], BD_PAGE);
            const uint32_t lines = a.push[BD_P_LINES];
            assert(lines >= 1 && lines <= BD_BELL_LINES);
            const uint32_t *bell = (const uint32_t *)resolve(a.buffers[1], BD_BELL_SET_BYTES);
            if (load(w + BD_C_FAIL) != 0)
                return;
            uint32_t k = 0, v = 0, n = a.push[BD_P_PAUSE], beat = 0, still = 0;
            const uint32_t dead_after = a.push[BD_P_PAUSE + 3];
            bool dead = false;
            const auto t0 = Clock::now();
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
                } else if (dead_after && still >= dead_after) {
                    dead = true;
                    break;
                }
                uint32_t acc = 0;
                if (line_ms)
                    std::this_thread::sleep_until(t0 + std::chrono::milliseconds((k + 1) * line_ms));
                for (uint32_t j = 0; !line_ms && j < n; ++j) {
                    acc += load(w + BD_C_HOT);
                    if ((j & 2047) == 2047)
                        sched_yield(); // the test machine has fewer cores than threads
                }
                store(w + BD_C_SCRATCH, acc);
                still += n;
                n = std::min(n + (n >> a.push[BD_P_PAUSE + 1]), a.push[BD_P_PAUSE + 2]);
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
            }
        } else if (l.name == "comm_add" || l.name == "comm_add_c") {
            assert(lanes >= count && lanes < (size_t)count + 32);
            const float *rx = (const float *)resolve(a.buffers[0], (size_t)count * 4);
            uint32_t *dst = (uint32_t *)resolve(a.buffers[1], (size_t)count * 4);
            uint32_t *w = (uint32_t *)resolve(a.buffers[2], BD_PAGE);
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
                job = jobs.front();
            }
            for (const Launch &l : job) {
                if (jitter_us) {
                    rng = mix(rng);
                    if (rng % 8 == 0)
                        usleep((useconds_t)((rng >> 8) % jitter_us));
                }
                execute(l);
                ++launches;
            }
            {
                std::lock_guard<std::mutex> lock(qmu);
                jobs.pop_front();
                progress = Clock::now();
            }
            qcv_idle.notify_all();
        }
    }
    // Device lock held. Waits for the queue; a job that makes no progress for
    // job_timeout_ms fails the device, as the real fence wait does.
    bool wait_jobs(size_t below)
    {
        std::unique_lock<std::mutex> lock(qmu);
        while (jobs.size() >= below) {
            if (qcv_idle.wait_for(lock, std::chrono::milliseconds(20)) == std::cv_status::timeout &&
                jobs.size() >= below &&
                Clock::now() - progress > std::chrono::milliseconds(job_timeout_ms)) {
                job_timed_out = true;
                failed = true;
                return false;
            }
        }
        return true;
    }
    bool drain()
    {
        if (pending) {
            bool ok = wait_jobs(1);
            if (ok && check) {
                ++checks;
                t_in_check = true;
                ok = check(check_arg);
                t_in_check = false;
            }
            if (!ok)
                failed = true;
            pending = false;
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
// Submit what deferral kept open. Called with the device lock held.
static void flush_open(MockDev *d)
{
    if (d->open.empty())
        return;
    for (auto &job : d->open) {
        // As the real backend: a submit waits for a free fence slot.
        if (d->fence_slots)
            d->wait_jobs(d->fence_slots);
        {
            std::lock_guard<std::mutex> q(d->qmu);
            if (d->jobs.empty())
                d->progress = Clock::now();
            d->jobs.push_back(std::move(job));
            d->max_outstanding = std::max<long>(d->max_outstanding, (long)d->jobs.size());
        }
        d->pending = true;
        d->qcv_work.notify_one();
    }
    d->open.clear();
}
bool ba_has_kernel(ggml_backend_t b, const char *name)
{
    return dev_of(b) && name && strncmp(name, "comm_", 5) == 0;
}
bool ba_enqueue_many(ggml_backend_t b, const char *const *names, const ba_args *args, size_t count)
{
    static const char *const known[] = {"comm_copy", "comm_copy_c", "comm_mark", "comm_wait", "comm_wait_hb",
                                        "comm_add",  "comm_add_c",  "test_fill"};
    MockDev *d = dev_of(b);
    if (!d || !names || !args || !count)
        return false;
    std::lock_guard<std::mutex> lock(d->mu);
    if (!d->async || d->failed)
        return false;
    std::vector<Launch> job;
    for (size_t i = 0; i < count; ++i) {
        if (!names[i] || std::find_if(std::begin(known), std::end(known), [&](const char *k) {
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
    d->open.push_back(std::move(job));
    if (!d->defer || d->open.size() >= 3)
        flush_open(d);
    return true;
}
bool ba_defer(ggml_backend_t b, bool enable)
{
    MockDev *d = dev_of(b);
    if (!d)
        return false;
    std::lock_guard<std::mutex> lock(d->mu);
    if (!d->async || d->failed)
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
    if (fault == F_DELAY)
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
static bool threads_settle(int want)
{
    for (int i = 0; i < 2000 && thread_count() != want; ++i)
        usleep(1000);
    return thread_count() == want;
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
    // The simulated GPU can poll all 128 lines in less than the injected
    // 60 ms link delay on fast CPUs. Use the production per-line ceiling.
    const uint32_t pause[4] = {256, 3, 1u << 23, hb && atoi(hb) ? 1u << 26 : 0};
    memcpy(p.wait_pause, pause, sizeof(pause));
    p.beat_us = 1000;
    p.xchg_timeout_ms = 20000;
    p.mark_timeout_ms = 20000;
    p.land_timeout_ms = 5000;
    // Run the whole suite in the one-submission mode with this set.
    const char *one = getenv("GGML_AGX_COMM_ONE_SUBMIT");
    p.one_submit = one && atoi(one) ? 1 : 0;
    const char *defer = getenv("GGML_AGX_COMM_DEFER");
    p.defer = defer && atoi(defer) ? 1 : 0;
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
};

static Result run_rank(Rank &k, const std::vector<Op> &script, const RunOpts &o)
{
    Result res;
    auto t0 = Clock::now();
    std::vector<Tensor> live;
    std::vector<size_t> live_op;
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
            if (!ba_synchronize(&k.backend)) {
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
    // Whatever happened, the GPU queue is empty before the tensors go.
    {
        std::lock_guard<std::mutex> lock(k.dev.mu);
        k.dev.wait_jobs(1);
    }
    drop();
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
    prm.xchg_timeout_ms = 400;
    prm.mark_timeout_ms = 1500;
    prm.land_timeout_ms = 1000;
    assert(p.up(prm, prm));
    if (fc.kind != F_NONE) {
        LinkState &l = p.link(fc.fault_rank);
        std::lock_guard<std::mutex> lock(g_link_mu);
        l.fault = fc.kind;
        l.fault_at = fc.at;
        l.delay_ms = fc.delay_ms;
    }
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
static void check_delayed_wait(ba_direct_params prm, bool expect_dead)
{
    Pair p;
    prm.xchg_timeout_ms = 8000;
    // The dead-host window is 360 ms, so a busy machine does not starve the
    // heartbeat for that long, and the line limits (480 and 960 ms) are well
    // short of the injected delay.
    for (auto &rank : p.r)
        rank.dev.line_ms = 15;
    assert(p.up(prm, prm));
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
    check_delayed_wait(prm, false);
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
    // Pauses as in test_spin_limit; no heartbeat for 24 of them ends the wait.
    // That is 360 ms (check_delayed_wait), against a beat every millisecond: a
    // late wake-up of the heartbeat thread on a busy test host must not look
    // like a dead host.
    const uint32_t brief[4] = {1u << 20, 31, 1u << 20, 24u << 20};
    memcpy(prm.wait_pause, brief, sizeof(brief));
    prm.beat_us = beating ? 1000 : 1000000;
    check_delayed_wait(prm, !beating);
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
        // Long enough per line that a fresh line would see the ring, and in all
        // well short of the exchange and job timeouts, which also end a wait.
        const uint32_t slow[4] = {1u << 18, 31, 1u << 18, 0};
        memcpy(prm.wait_pause, slow, sizeof(slow));
        prm.xchg_timeout_ms = 500;
        for (int i = 0; i < 2; ++i) {
            p.r[i].dev.stale_launches = 1000000;
            p.r[i].dev.line_ms = 5;
        }
        assert(p.up(prm, prm));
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
            assert(g_mesh_ready.wait_for(lock, std::chrono::seconds(2), [] { return g_mesh_exchanges.size() == 3; }));
        }
    }
    int rc = tb_xdma_fake_ioctl(fd, req, arg);
    // Simulate uncertain completion on one cable while its siblings drain.
    return data && !rc && g_mesh_fault.exchange(false) ? -EIO : rc;
}

// Limits for the communicators that comm.cpp sets up: the production pause per
// line, as in test_params, and 32 of those without a heartbeat. Up to five ranks
// of several threads share the machine here, and none may look late or dead.
static void set_patient_waits()
{
    setenv("GGML_AGX_COMM_WAIT_PAUSE", "256,3,8388608", 1);
    setenv("GGML_AGX_COMM_DEAD_ITERS", "268435456", 1);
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
    set_patient_waits();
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
    unsetenv("GGML_AGX_COMM_DEAD_ITERS");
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
    set_patient_waits();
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
    tb_xdma_fake_dmabuf = fake_dmabuf;
    ba_comm_direct_ioctl = test_ioctl;
    const int s = scale();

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
    test_stop_hook();
    test_hello_mismatch();
    test_unsupported();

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
    if (test_params().one_submit) {
        f.name = "backend refuses the four kernels";
        f.fail_enqueue_at = 2 * 7 + 1; // per reduction: fill, then all four
        f.expect_errno[0] = EIO;
        test_fault(f);
    } else {
        f.name = "backend refuses copy+mark";
        f.fail_enqueue_at = 3 * 7 + 1; // per reduction: fill, copy+mark, wait+add
        f.expect_errno[0] = EIO;
        test_fault(f);
        f.name = "backend refuses wait+add";
        f.fail_enqueue_at = 3 * 7 + 2;
        test_fault(f);
    }

    printf("PASS ggml-agx GPU-direct comm offline mock suite\n");
    return 0;
}
