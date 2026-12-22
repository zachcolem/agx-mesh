// SPDX-License-Identifier: MIT
// Offline two-rank test for ggml/comm.cpp using libtbxdma's TB_XDMA_FAKE socketpair.
#undef NDEBUG
#include "comm.h"
#include "comm_direct_hooks.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <pthread.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

// Mock AGX buffer registration for ba_tensor_mapping().
struct MockBuf {
    void  *base;
    size_t size;
};

static std::mutex g_buf_mu;
static std::vector<MockBuf> g_bufs;

bool ba_tensor_mapping(const ggml_tensor *t, ba_mapping *out) {
    if (!t || !out || !t->data)
        return false;
    std::lock_guard<std::mutex> lk(g_buf_mu);
    for (const auto &b : g_bufs) {
        uintptr_t p = (uintptr_t)t->data;
        uintptr_t lo = (uintptr_t)b.base;
        if (p >= lo && p < lo + b.size) {
            size_t off = p - lo;
            if (ggml_nbytes(t) > b.size - off)
                return false;
            *out = {b.base, 0x100000000ull, b.size, off, 1u, -1};
            return true;
        }
    }
    return false;
}

static void register_buf(void *base, size_t size) {
    std::lock_guard<std::mutex> lk(g_buf_mu);
    g_bufs.push_back({base, size});
}

static void unregister_buf(void *base) {
    std::lock_guard<std::mutex> lk(g_buf_mu);
    g_bufs.erase(std::remove_if(g_bufs.begin(), g_bufs.end(),
                                [&](const MockBuf &b) { return b.base == base; }),
                 g_bufs.end());
}

// Synchronized in-memory bootstrap callback matching rpc_server::comm_bootstrap_exchange.
struct SharedBoot {
    int world = 2;
    pthread_barrier_t b1;
    pthread_barrier_t b2;
    std::vector<uint8_t> buf;
    size_t cur_size = 0;

    explicit SharedBoot(int w) : world(w) {
        pthread_barrier_init(&b1, nullptr, (unsigned)w);
        pthread_barrier_init(&b2, nullptr, (unsigned)w);
    }
    ~SharedBoot() {
        pthread_barrier_destroy(&b1);
        pthread_barrier_destroy(&b2);
    }
};

struct RankBoot {
    SharedBoot *shared;
    int rank;
};

static bool mock_bootstrap(void *ud, const void *send_buf, void *recv_buf, size_t size) {
    auto *rb = static_cast<RankBoot *>(ud);
    SharedBoot *s = rb->shared;
    if (rb->rank == 0) {
        s->cur_size = size;
        s->buf.assign((size_t)s->world * size, 0);
    }
    pthread_barrier_wait(&s->b1);
    assert(size == s->cur_size);
    memcpy(s->buf.data() + (size_t)rb->rank * size, send_buf, size);
    pthread_barrier_wait(&s->b2);
    memcpy(recv_buf, s->buf.data(), (size_t)s->world * size);
    pthread_barrier_wait(&s->b1);
    return true;
}

static uint64_t splitmix64(uint64_t &st) {
    uint64_t z = (st += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

static uint16_t f32_to_bf16(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u)
        return (uint16_t)((u >> 16) | 0x0040u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static float bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static void convert_from_f32(ggml_type type, const float *src, void *dst, size_t n) {
    if (type == GGML_TYPE_F32) {
        memcpy(dst, src, n * sizeof(float));
    } else if (type == GGML_TYPE_F16) {
        auto *d = (_Float16 *)dst;
        for (size_t i = 0; i < n; ++i)
            d[i] = (_Float16)src[i];
    } else if (type == GGML_TYPE_BF16) {
        auto *d = (uint16_t *)dst;
        for (size_t i = 0; i < n; ++i)
            d[i] = f32_to_bf16(src[i]);
    } else {
        abort();
    }
}

static void convert_to_f32(ggml_type type, const void *src, float *dst, size_t n) {
    if (type == GGML_TYPE_F32) {
        memcpy(dst, src, n * sizeof(float));
    } else if (type == GGML_TYPE_F16) {
        const auto *s = (const _Float16 *)src;
        for (size_t i = 0; i < n; ++i)
            dst[i] = (float)s[i];
    } else if (type == GGML_TYPE_BF16) {
        const auto *s = (const uint16_t *)src;
        for (size_t i = 0; i < n; ++i)
            dst[i] = bf16_to_f32(s[i]);
    } else {
        abort();
    }
}

static double unit_roundoff(ggml_type type) {
    switch (type) {
    case GGML_TYPE_F32:  return std::ldexp(1.0, -8);
    case GGML_TYPE_F16:  return std::ldexp(1.0, -10);
    case GGML_TYPE_BF16: return std::ldexp(1.0, -7);
    default: return 0.0;
    }
}

static double max_nmse(ggml_type type) {
    switch (type) {
    case GGML_TYPE_F32:  return 5e-5;
    case GGML_TYPE_F16:  return 2e-6;
    case GGML_TYPE_BF16: return 1e-4;
    default: return 0.0;
    }
}

static ggml_tensor make_tensor(ggml_type type, int64_t ne0, void *data, bool compute) {
    ggml_tensor t{};
    t.type = type;
    t.ne[0] = ne0;
    t.ne[1] = t.ne[2] = t.ne[3] = 1;
    size_t ts = (type == GGML_TYPE_F32 || type == GGML_TYPE_I32) ? 4 : 2;
    t.nb[0] = ts;
    t.nb[1] = ts * (size_t)ne0;
    t.nb[2] = t.nb[1];
    t.nb[3] = t.nb[1];
    t.data = data;
    t.flags = compute ? GGML_TENSOR_FLAG_COMPUTE : 0;
    return t;
}

static const char *agx_name(ggml_backend_t) { return "AGX0"; }
static const char *cpu_name(ggml_backend_t) { return "CPU"; }

static uint64_t g_sync_calls = 0;

// Minimal ggml-base helpers needed by comm.cpp without linking libggml-base.
extern "C" {
void ggml_backend_synchronize(ggml_backend_t) {
    ++g_sync_calls;
}
const char *ggml_backend_name(ggml_backend_t backend) {
    return backend->iface.get_name(backend);
}
const char *ggml_type_name(enum ggml_type type) {
    switch (type) {
    case GGML_TYPE_F32:  return "f32";
    case GGML_TYPE_F16:  return "f16";
    case GGML_TYPE_BF16: return "bf16";
    case GGML_TYPE_I32:  return "i32";
    default: return "?";
    }
}
int64_t ggml_nelements(const struct ggml_tensor *t) {
    return t->ne[0] * t->ne[1] * t->ne[2] * t->ne[3];
}
size_t ggml_nbytes(const struct ggml_tensor *t) {
    size_t ts = (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_I32) ? 4 : 2;
    return (size_t)ggml_nelements(t) * ts;
}
bool ggml_is_contiguously_allocated(const struct ggml_tensor *t) {
    size_t ts = (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_I32) ? 4 : 2;
    return t->nb[0] == ts &&
           t->nb[1] == t->nb[0] * (size_t)t->ne[0] &&
           t->nb[2] == t->nb[1] * (size_t)t->ne[1] &&
           t->nb[3] == t->nb[2] * (size_t)t->ne[2];
}
} // extern "C"

static void run_two_rank_suite(bool wire_bf16) {
    g_sync_calls = 0;
    setenv("GGML_AGX_COMM_WIRE_BF16", wire_bf16 ? "1" : "0", 1);
    setenv("GGML_AGX_COMM_STATS", "1", 1);

    auto init_rank = (ggml_backend_comm_init_rank_t)ba_comm_get_proc_address("ggml_backend_comm_init_rank");
    auto allreduce = (ggml_backend_comm_allreduce_tensor_t)ba_comm_get_proc_address("ggml_backend_comm_allreduce_tensor");
    auto comm_free = (ggml_backend_comm_free_t)ba_comm_get_proc_address("ggml_backend_comm_free");
    assert(init_rank && allreduce && comm_free);
    assert(ba_comm_get_proc_address("unknown_symbol") == nullptr);

    int fds[2];
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0);

    // Serialize init_rank env read via a tiny mutex so each rank grabs its own socket fd.
    ggml_backend b0{}, b1{};
    b0.iface.get_name = agx_name;
    b1.iface.get_name = agx_name;
    ggml_backend_t backends[2] = {&b0, &b1};

    SharedBoot sb(2);
    RankBoot rb[2] = {{&sb, 0}, {&sb, 1}};
    void *comms[2] = {nullptr, nullptr};

    // Pass each rank's socket fd via a barrier-gated init.
    // Because getenv is process-global, spawn two processes with fork() instead of threads!
    // Wait: using fork() + a pipe-backed bootstrap tests true cross-process semantics AND
    // gives each rank its own isolated environment!
    int p01[2], p10[2];
    assert(pipe(p01) == 0 && pipe(p10) == 0);

    auto pipe_bootstrap = [](int rank, int rfd, int wfd, const void *send_buf, void *recv_buf, size_t size) -> bool {
        auto write_all = [](int fd, const void *p, size_t n) {
            const auto *b = (const uint8_t *)p;
            while (n) {
                ssize_t w = write(fd, b, n);
                if (w <= 0) return false;
                b += w; n -= (size_t)w;
            }
            return true;
        };
        auto read_all = [](int fd, void *p, size_t n) {
            auto *b = (uint8_t *)p;
            while (n) {
                ssize_t r = read(fd, b, n);
                if (r <= 0) return false;
                b += r; n -= (size_t)r;
            }
            return true;
        };
        auto *dst = (uint8_t *)recv_buf;
        if (rank == 0) {
            memcpy(dst, send_buf, size);
            if (!read_all(rfd, dst + size, size)) return false;
            return write_all(wfd, dst, 2 * size);
        }
        if (!write_all(wfd, send_buf, size)) return false;
        return read_all(rfd, dst, 2 * size);
    };

    struct PipeBoot { int rank, rfd, wfd; };
    auto cb = [](void *ud, const void *s, void *r, size_t n) -> bool {
        auto *pb = static_cast<PipeBoot *>(ud);
        auto write_all = [](int fd, const void *p, size_t sz) {
            const auto *b = (const uint8_t *)p;
            while (sz) { ssize_t w = write(fd, b, sz); if (w <= 0) return false; b += w; sz -= (size_t)w; }
            return true;
        };
        auto read_all = [](int fd, void *p, size_t sz) {
            auto *b = (uint8_t *)p;
            while (sz) { ssize_t r = read(fd, b, sz); if (r <= 0) return false; b += r; sz -= (size_t)r; }
            return true;
        };
        auto *dst = (uint8_t *)r;
        if (pb->rank == 0) {
            memcpy(dst, s, n);
            if (!read_all(pb->rfd, dst + n, n)) return false;
            return write_all(pb->wfd, dst, 2 * n);
        }
        if (!write_all(pb->wfd, s, n)) return false;
        return read_all(pb->rfd, dst, 2 * n);
    };
    (void)pipe_bootstrap;
    (void)comms;
    (void)rb;
    (void)backends;

    const ggml_type types[] = {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16};
    const size_t sizes[] = {0, 8, 256, 4104, 32768, 65544, 262144, 1048584};

    pid_t pid = fork();
    assert(pid >= 0);
    const int rank = pid == 0 ? 1 : 0;
    close(fds[rank ^ 1]);
    int rfd = rank == 0 ? p10[0] : p01[0];
    int wfd = rank == 0 ? p01[1] : p10[1];
    close(rank == 0 ? p10[1] : p01[1]);
    close(rank == 0 ? p01[0] : p10[0]);

    char fdstr[32];
    snprintf(fdstr, sizeof(fdstr), "%d", fds[rank]);
    setenv("GGML_AGX_XDMA_FD", fdstr, 1);

    PipeBoot pboot{rank, rfd, wfd};
    ggml_backend b{};
    b.iface.get_name = agx_name;

    void *comm = init_rank(&b, rank, 2, cb, &pboot);
    assert(comm != nullptr);

    // Negative cases (rank-local, no cable traffic).
    {
        std::vector<uint8_t> raw(1024, 0);
        // Unregistered buffer must fail.
        ggml_tensor t_unreg = make_tensor(GGML_TYPE_F32, 16, raw.data(), true);
        ggml_tensor *pt = &t_unreg;
        assert(!allreduce(comm, &pt));

        register_buf(raw.data(), raw.size());
        // Unsupported type must fail.
        ggml_tensor t_i32 = make_tensor(GGML_TYPE_I32, 16, raw.data(), true);
        pt = &t_i32;
        assert(!allreduce(comm, &pt));

        // Non-contiguous tensor must fail.
        ggml_tensor t_nc = make_tensor(GGML_TYPE_F32, 16, raw.data(), true);
        t_nc.nb[0] = 8;
        pt = &t_nc;
        assert(!allreduce(comm, &pt));
        unregister_buf(raw.data());
    }

    // View offset + guard bytes check + all (type, size, inactive) combinations.
    const size_t kGuard = 64;
    for (ggml_type type : types) {
        const size_t ts = type == GGML_TYPE_F32 ? 4 : 2;
        for (size_t ne : sizes) {
            for (int inactive : {-1, 0, 1}) {
                const size_t nbytes = ne * ts;
                std::vector<uint8_t> backing(kGuard * 2 + std::max<size_t>(nbytes, 16), 0xA5);
                register_buf(backing.data(), backing.size());
                uint8_t *ptr = backing.data() + kGuard;

                std::vector<float> xf(ne);
                if (rank == inactive) {
                    std::fill(xf.begin(), xf.end(), NAN);
                } else {
                    uint64_t st = (uint64_t)ne * 1000003ull + (uint64_t)type * 101ull + (uint64_t)rank;
                    for (size_t i = 0; i < ne; ++i)
                        xf[i] = (float)(splitmix64(st) >> 40) * (2.0f / (1 << 24)) - 1.0f;
                }
                if (ne)
                    convert_from_f32(type, xf.data(), ptr, ne);

                ggml_tensor t = make_tensor(type, (int64_t)ne, ptr, rank != inactive);
                ggml_tensor *pt = &t;
                assert(allreduce(comm, &pt));

                // Guard bytes before and after the view must be untouched.
                for (size_t g = 0; g < kGuard; ++g) {
                    assert(backing[g] == 0xA5);
                    assert(backing[kGuard + std::max<size_t>(nbytes, 16) + g] == 0xA5);
                }

                // Verify against exact reference and verify bit-identical across ranks.
                if (ne) {
                    std::vector<double> ref(ne, 0.0), abs_sum(ne, 0.0);
                    double in_sq = 0.0;
                    for (int r = 0; r < 2; ++r) {
                        if (r == inactive) continue;
                        std::vector<float> rf(ne);
                        std::vector<uint8_t> rraw(nbytes);
                        uint64_t st = (uint64_t)ne * 1000003ull + (uint64_t)type * 101ull + (uint64_t)r;
                        for (size_t i = 0; i < ne; ++i)
                            rf[i] = (float)(splitmix64(st) >> 40) * (2.0f / (1 << 24)) - 1.0f;
                        convert_from_f32(type, rf.data(), rraw.data(), ne);
                        convert_to_f32(type, rraw.data(), rf.data(), ne);
                        for (size_t i = 0; i < ne; ++i) {
                            ref[i] += rf[i];
                            abs_sum[i] += std::fabs(rf[i]);
                            in_sq += (double)rf[i] * rf[i];
                        }
                    }
                    std::vector<float> got(ne);
                    convert_to_f32(type, ptr, got.data(), ne);
                    const double bound = 3.0 * unit_roundoff(type);
                    double err_sq = 0.0;
                    for (size_t i = 0; i < ne; ++i) {
                        assert(std::isfinite(got[i]));
                        double err = (double)got[i] - ref[i];
                        assert(std::fabs(err) <= bound * abs_sum[i]);
                        err_sq += err * err;
                    }
                    double nmse = in_sq > 0.0 ? err_sq / in_sq : err_sq;
                    assert(nmse <= max_nmse(type));

                    // Exchange a 64-bit FNV hash over bootstrap pipe to assert ranks=identical!
                    uint64_t h = 14695981039346656037ull;
                    for (size_t i = 0; i < nbytes; ++i)
                        h = (h ^ ptr[i]) * 1099511628211ull;
                    uint64_t hashes[2] = {0, 0};
                    assert(cb(&pboot, &h, hashes, sizeof(h)));
                    assert(hashes[0] == hashes[1]);
                }
                unregister_buf(backing.data());
            }
        }
    }

    assert(g_sync_calls == 63);
    comm_free(comm);
    close(rfd);
    close(wfd);

    if (rank == 1)
        _exit(0);
    int status = 0;
    assert(waitpid(pid, &status, 0) == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0);
}

static void run_failure_init_tests() {
    auto init_rank = (ggml_backend_comm_init_rank_t)ba_comm_get_proc_address("ggml_backend_comm_init_rank");
    assert(init_rank != nullptr);

    // Test 1: a ring with no second endpoint fails cleanly on all ranks without hanging.
    {
        SharedBoot sb(3);
        void *res[3] = {(void *)1, (void *)1, (void *)1};
        ggml_backend b{};
        b.iface.get_name = agx_name;
        std::vector<std::thread> ts;
        for (int r = 0; r < 3; ++r) {
            ts.emplace_back([&, r]() {
                RankBoot rb{&sb, r};
                res[r] = init_rank(&b, r, 3, mock_bootstrap, &rb);
            });
        }
        for (auto &t : ts) t.join();
        assert(!res[0] && !res[1] && !res[2]);
    }

    // Test 2: wrong backend name on rank 1 fails cleanly on BOTH ranks without hanging.
    {
        int fds[2];
        assert(socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0);
        int p01[2], p10[2];
        assert(pipe(p01) == 0 && pipe(p10) == 0);
        pid_t pid = fork();
        assert(pid >= 0);
        const int rank = pid == 0 ? 1 : 0;
        close(fds[rank ^ 1]);
        int rfd = rank == 0 ? p10[0] : p01[0];
        int wfd = rank == 0 ? p01[1] : p10[1];
        close(rank == 0 ? p10[1] : p01[1]);
        close(rank == 0 ? p01[0] : p10[0]);
        char fdstr[32];
        snprintf(fdstr, sizeof(fdstr), "%d", fds[rank]);
        setenv("GGML_AGX_XDMA_FD", fdstr, 1);

        struct PipeBoot { int rank, rfd, wfd; } pb{rank, rfd, wfd};
        auto cb = [](void *ud, const void *s, void *r, size_t n) -> bool {
            auto *p = static_cast<PipeBoot *>(ud);
            auto wa = [](int fd, const void *buf, size_t sz) {
                const auto *b = (const uint8_t *)buf;
                while (sz) { ssize_t w = write(fd, b, sz); if (w <= 0) return false; b += w; sz -= (size_t)w; }
                return true;
            };
            auto ra = [](int fd, void *buf, size_t sz) {
                auto *b = (uint8_t *)buf;
                while (sz) { ssize_t rv = read(fd, b, sz); if (rv <= 0) return false; b += rv; sz -= (size_t)rv; }
                return true;
            };
            auto *dst = (uint8_t *)r;
            if (p->rank == 0) {
                memcpy(dst, s, n);
                return ra(p->rfd, dst + n, n) && wa(p->wfd, dst, 2 * n);
            }
            return wa(p->wfd, s, n) && ra(p->rfd, dst, 2 * n);
        };
        ggml_backend b{};
        b.iface.get_name = (rank == 0) ? agx_name : cpu_name;
        void *comm = init_rank(&b, rank, 2, cb, &pb);
        assert(comm == nullptr);
        close(rfd);
        close(wfd);
        if (rank == 1) _exit(0);
        int status = 0;
        assert(waitpid(pid, &status, 0) == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0);
    }
}

#ifdef TEST_DIRECT_HOOKS
#include <fcntl.h>

struct MockDirectState {
    int rank = -1;
    int fd = -1;
    bool started = false;
    bool quiesced = false;
    int exchange24_calls = 0;
    int allreduce_calls = 0;
};

static int g_direct_mode = 0; // 0=off, 1=both_ok, 2=rank0_only, 3=slot_mismatch, 4=start_fail
static int g_direct_prepare_calls = 0;
static int g_direct_exchange24_calls = 0;
static int g_direct_start_calls = 0;
static int g_direct_allreduce_calls = 0;
static int g_direct_quiesce_calls = 0;
static int g_direct_quiesce_fd_open = 0;
static int g_direct_free_calls = 0;
static int g_direct_free_fd_closed = 0;

extern "C" {

void *ba_comm_direct_prepare(ggml_backend_t backend, int rank, int xdma_fd,
                             uint32_t *out_slot_bytes, uint32_t *out_ring_slots) {
    (void)backend;
    ++g_direct_prepare_calls;
    if (g_direct_mode == 0)
        return nullptr;
    if (g_direct_mode == 2 && rank == 1)
        return nullptr;
    *out_slot_bytes = (g_direct_mode == 3 && rank == 1) ? 131072u : 65536u;
    *out_ring_slots = 8u;
    auto *st = new MockDirectState();
    st->rank = rank;
    st->fd = xdma_fd;
    return st;
}

int ba_comm_direct_exchange24(void *direct_ctx, const void *tx24, void *rx24, uint32_t timeout_ms) {
    (void)timeout_ms;
    auto *st = static_cast<MockDirectState *>(direct_ctx);
    ++g_direct_exchange24_calls;
    ++st->exchange24_calls;
    // Exchange 24 bytes directly over the fake socketpair fd (never calling pool ioctls).
    auto wa = [](int fd, const void *buf, size_t sz) {
        const auto *b = (const uint8_t *)buf;
        while (sz) { ssize_t w = write(fd, b, sz); if (w <= 0) return false; b += w; sz -= (size_t)w; }
        return true;
    };
    auto ra = [](int fd, void *buf, size_t sz) {
        auto *b = (uint8_t *)buf;
        while (sz) { ssize_t r = read(fd, b, sz); if (r <= 0) return false; b += r; sz -= (size_t)r; }
        return true;
    };
    if (st->rank == 0) {
        if (!wa(st->fd, tx24, 24) || !ra(st->fd, rx24, 24)) return -EIO;
    } else {
        if (!ra(st->fd, rx24, 24) || !wa(st->fd, tx24, 24)) return -EIO;
    }
    return 0;
}

bool ba_comm_direct_start(void *direct_ctx, bool stats) {
    (void)stats;
    auto *st = static_cast<MockDirectState *>(direct_ctx);
    ++g_direct_start_calls;
    if (g_direct_mode == 4 && st->rank == 1)
        return false;
    st->started = true;
    return true;
}

bool ba_comm_direct_allreduce(void *direct_ctx, struct ggml_tensor **tensors) {
    auto *st = static_cast<MockDirectState *>(direct_ctx);
    assert(st && st->started && !st->quiesced && tensors && tensors[0]);
    ++g_direct_allreduce_calls;
    ++st->allreduce_calls;
    auto *f = (float *)tensors[0]->data;
    const size_t ne = (size_t)ggml_nelements(tensors[0]);
    for (size_t i = 0; i < ne; ++i)
        f[i] += 100.0f;
    return true;
}

void ba_comm_direct_quiesce(void *direct_ctx) {
    auto *st = static_cast<MockDirectState *>(direct_ctx);
    if (!st) return;
    ++g_direct_quiesce_calls;
    st->quiesced = true;
    // Phase 1: xdma_fd MUST still be open during quiesce.
    if (st->fd >= 0 && fcntl(st->fd, F_GETFD) != -1)
        ++g_direct_quiesce_fd_open;
}

void ba_comm_direct_free(void *direct_ctx) {
    auto *st = static_cast<MockDirectState *>(direct_ctx);
    if (!st) return;
    assert(st->quiesced);
    ++g_direct_free_calls;
    if (st->fd >= 0 && fcntl(st->fd, F_GETFD) == -1)
        ++g_direct_free_fd_closed;
    delete st;
}

} // extern "C"

static void run_direct_hook_case(int mode) {
    auto init_rank = (ggml_backend_comm_init_rank_t)ba_comm_get_proc_address("ggml_backend_comm_init_rank");
    auto allreduce = (ggml_backend_comm_allreduce_tensor_t)ba_comm_get_proc_address("ggml_backend_comm_allreduce_tensor");
    auto comm_free = (ggml_backend_comm_free_t)ba_comm_get_proc_address("ggml_backend_comm_free");

    int fds[2];
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0);
    int p01[2], p10[2];
    assert(pipe(p01) == 0 && pipe(p10) == 0);

    pid_t pid = fork();
    assert(pid >= 0);
    const int rank = (pid == 0) ? 1 : 0;
    close(fds[rank ^ 1]);
    int rfd = (rank == 0) ? p10[0] : p01[0];
    int wfd = (rank == 0) ? p01[1] : p10[1];
    close(rank == 0 ? p10[1] : p01[1]);
    close(rank == 0 ? p01[0] : p10[0]);

    char fdstr[32];
    snprintf(fdstr, sizeof(fdstr), "%d", fds[rank]);
    setenv("GGML_AGX_XDMA_FD", fdstr, 1);
    setenv("GGML_AGX_COMM_DIRECT", "1", 1);
    unsetenv("GGML_AGX_COMM_WIRE_BF16");

    g_direct_mode = mode;
    g_direct_prepare_calls = g_direct_exchange24_calls = g_direct_start_calls = 0;
    g_direct_allreduce_calls = g_direct_quiesce_calls = g_direct_quiesce_fd_open = 0;
    g_direct_free_calls = g_direct_free_fd_closed = 0;

    struct PipeBoot { int rank, rfd, wfd; } pb{rank, rfd, wfd};
    auto cb = [](void *ud, const void *s, void *r, size_t n) -> bool {
        auto *p = static_cast<PipeBoot *>(ud);
        auto wa = [](int fd, const void *buf, size_t sz) {
            const auto *b = (const uint8_t *)buf;
            while (sz) { ssize_t w = write(fd, b, sz); if (w <= 0) return false; b += w; sz -= (size_t)w; }
            return true;
        };
        auto ra = [](int fd, void *buf, size_t sz) {
            auto *b = (uint8_t *)buf;
            while (sz) { ssize_t rv = read(fd, b, sz); if (rv <= 0) return false; b += rv; sz -= (size_t)rv; }
            return true;
        };
        auto *dst = (uint8_t *)r;
        if (p->rank == 0) {
            memcpy(dst, s, n);
            return ra(p->rfd, dst + n, n) && wa(p->wfd, dst, 2 * n);
        }
        return wa(p->wfd, s, n) && ra(p->rfd, dst, 2 * n);
    };

    ggml_backend b{};
    b.iface.get_name = agx_name;
    void *comm = init_rank(&b, rank, 2, cb, &pb);

    if (mode == 4) {
        // Rank 1 failed direct_start -> bootstrap #2 aborts BOTH ranks with:
        // quiesce (fd open) -> close(link) -> free (fd closed).
        assert(comm == nullptr);
        assert(g_direct_prepare_calls == 1);
        assert(g_direct_exchange24_calls == 1);
        assert(g_direct_start_calls == 1);
        assert(g_direct_quiesce_calls == 1);
        assert(g_direct_quiesce_fd_open == 1);
        assert(g_direct_free_calls == 1);
        assert(g_direct_free_fd_closed == 1);
    } else {
        assert(comm != nullptr);

        std::vector<float> buf(64, rank == 0 ? 1.0f : 2.0f);
        register_buf(buf.data(), buf.size() * sizeof(float));
        ggml_tensor t{};
        t.type = GGML_TYPE_F32;
        t.ne[0] = 64; t.ne[1] = t.ne[2] = t.ne[3] = 1;
        t.nb[0] = 4; t.nb[1] = t.nb[2] = t.nb[3] = 256;
        t.flags = GGML_TENSOR_FLAG_COMPUTE;
        t.data = buf.data();
        ggml_tensor *ts[1] = {&t};
        assert(allreduce(comm, ts));

        if (mode == 1) {
            assert(g_direct_prepare_calls == 1);
            assert(g_direct_exchange24_calls == 1);
            assert(g_direct_start_calls == 1);
            assert(g_direct_allreduce_calls == 1);
            assert(buf[0] == (rank == 0 ? 101.0f : 102.0f));
        } else {
            assert(g_direct_prepare_calls == 1);
            assert(g_direct_exchange24_calls == 0);
            assert(g_direct_start_calls == 0);
            assert(g_direct_allreduce_calls == 0);
            assert(buf[0] == 3.0f);
        }

        unregister_buf(buf.data());
        comm_free(comm);

        if (mode == 1) {
            assert(g_direct_quiesce_calls == 1);
            assert(g_direct_quiesce_fd_open == 1);
            assert(g_direct_free_calls == 1);
            assert(g_direct_free_fd_closed == 1);
        } else if (mode == 3 || (mode == 2 && rank == 0)) {
            assert(g_direct_quiesce_calls == 1);
            assert(g_direct_quiesce_fd_open == 1);
            assert(g_direct_free_calls == 1);
            assert(g_direct_free_fd_closed == 0); // link stayed open during fallback
        } else {
            assert(g_direct_quiesce_calls == 0);
            assert(g_direct_free_calls == 0);
        }
    }

    close(rfd);
    close(wfd);
    if (rank == 1) _exit(0);
    int status = 0;
    assert(waitpid(pid, &status, 0) == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0);
}
#endif

int main() {
    run_two_rank_suite(false);
    run_two_rank_suite(true);
    run_failure_init_tests();
#ifdef TEST_DIRECT_HOOKS
    run_direct_hook_case(1); // both direct, matching params (quiesce->close->free)
    run_direct_hook_case(2); // rank 0 direct, rank 1 fallback -> both host-staged
    run_direct_hook_case(3); // slot_bytes mismatch -> both host-staged
    run_direct_hook_case(4); // rank 1 direct_start fails -> both abort cleanly (quiesce->close->free)
    printf("PASS ggml-agx comm direct-hook mock suite (negotiated, 1-rank fallback, param-mismatch, bootstrap2-abort quiesce->close->free)\n");
#else
    printf("PASS ggml-agx comm offline two-rank mock suite (F32/F16/BF16, wire_bf16=0/1, "
           "inactive NaN ranks, view guards, error/bootstrap paths)\n");
#endif
    return 0;
}
