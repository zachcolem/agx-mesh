// SPDX-License-Identifier: MIT
// Tensor-parallel communicator for ggml-agx over Thunderbolt XDomain DMA (libtbxdma).
// Exports ggml_backend_comm_{init_rank,allreduce_tensor,free} via ba_comm_get_proc_address().
#include "comm.h"
#include "comm_ring.h"
#include "comm_direct_hooks.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#include <libtbxdma.h>
#include <tb_xdma_uapi.h>

#include <algorithm>
#include <cerrno>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <string>
#include <thread>
#include <system_error>
#include <time.h>
#include <unistd.h>
#include <vector>

namespace {

constexpr uint32_t kBootMagic     = 0x41475843u; // "AGXC"
constexpr uint32_t kBootVersion   = 2u;
constexpr uint32_t kLinkMagic     = 0x4147584Cu; // "AGXL"
constexpr uint32_t kCommTimeoutMs = 15000u;
constexpr size_t   kWireBf16MinNe = 32768u;
constexpr size_t   kSmallMaxBytes = 65536u;
constexpr size_t   kSampleCap     = 8192u;

struct BootMsg {
    uint32_t magic;
    uint32_t version;
    uint32_t ok;
    uint32_t rank;
    uint32_t n_links;
    uint32_t wire_bf16;
    uint32_t direct;
    uint32_t direct_slot_bytes;
    uint32_t direct_ring_slots;
    uint32_t reserved;
    uint64_t session_id;
    char     host[32];
};

struct LinkHello {
    uint32_t magic;
    uint32_t rank;
    uint32_t sess_lo;
    uint32_t sess_hi;
    uint32_t wire_bf16;
    uint32_t direct;
};
static_assert(sizeof(LinkHello) == 24, "LinkHello is 24 bytes");

static int exchange24_pool_link(void *ctx, const void *tx24, void *rx24, uint32_t timeout_ms) {
    auto *link = static_cast<tb_xdma_ctx *>(ctx);
    memcpy(tb_xdma_tx_buf(link), tx24, sizeof(LinkHello));
    int rc = tb_xdma_exchange_inplace(link, 0, sizeof(LinkHello), timeout_ms);
    if (rc < 0)
        return rc;
    memcpy(rx24, tb_xdma_rx_buf(link), sizeof(LinkHello));
    return 0;
}

static int exchange24_pair(void *ctx, const void *tx24, void *rx24, uint32_t timeout_ms) {
    auto *pair = static_cast<tb_xdma_pair *>(ctx);
    return tb_xdma_pair_exchange(pair, tx24, rx24, sizeof(LinkHello), timeout_ms);
}

template<class Exchange24Fn>
static bool verify_link_hello(int rank, uint64_t session_id, uint32_t wire_bf16,
                              uint32_t direct, Exchange24Fn exch_fn, void *exch_ctx,
                              uint32_t *peer = nullptr) {
    LinkHello tx_hello = {
        kLinkMagic, (uint32_t)rank, (uint32_t)(session_id & 0xffffffffu),
        (uint32_t)(session_id >> 32), wire_bf16, direct
    };
    LinkHello rx_hello{};
    int rc = exch_fn(exch_ctx, &tx_hello, &rx_hello, kCommTimeoutMs);
    if (rc < 0) {
        fprintf(stderr, "[ggml-agx comm] rank %d link handshake failed: %s\n", rank, strerror(-rc));
        return false;
    }
    const uint64_t rx_sess = ((uint64_t)rx_hello.sess_hi << 32) | rx_hello.sess_lo;
    if (rx_hello.magic != kLinkMagic || (!peer && rx_hello.rank != (uint32_t)(rank ^ 1)) ||
        rx_sess != session_id || rx_hello.wire_bf16 != wire_bf16 ||
        rx_hello.direct != direct) {
        fprintf(stderr,
                "[ggml-agx comm] rank %d peer verification mismatch "
                "(magic=0x%08x rank=%u sess=0x%016" PRIx64 " expected 0x%016" PRIx64 " direct=%u)\n",
                rank, rx_hello.magic, rx_hello.rank, rx_sess, session_id, rx_hello.direct);
        return false;
    }
    if (peer)
        *peer = rx_hello.rank;
    return true;
}

struct LatencyBucket {
    uint64_t count     = 0;
    uint64_t bytes     = 0;
    uint64_t total_ns  = 0;
    uint64_t min_ns    = UINT64_MAX;
    uint64_t max_ns    = 0;
    uint64_t samples[kSampleCap] = {};

    void record(size_t nbytes, uint64_t ns) {
        samples[count % kSampleCap] = ns;
        ++count;
        bytes += nbytes;
        total_ns += ns;
        if (ns < min_ns) min_ns = ns;
        if (ns > max_ns) max_ns = ns;
    }

    void dump(const char *label, int rank) const {
        if (!count)
            return;
        const size_t n = std::min<size_t>(count, kSampleCap);
        std::vector<uint64_t> s(samples, samples + n);
        std::sort(s.begin(), s.end());
        auto pct = [&](double q) {
            size_t idx = (size_t)std::floor(q * (double)(n - 1));
            return (double)s[std::min(idx, n - 1)] / 1e3;
        };
        double avg_us = (double)total_ns / (double)count / 1e3;
        double avg_b  = (double)bytes / (double)count;
        fprintf(stderr,
                "[ggml-agx comm] rank=%d %s: count=%" PRIu64 " avg_bytes=%.0f "
                "mean=%.2f us p50=%.2f us p95=%.2f us p99=%.2f us min=%.2f us max=%.2f us "
                "total=%.2f ms\n",
                rank, label, count, avg_b, avg_us, pct(0.50), pct(0.95), pct(0.99),
                (double)min_ns / 1e3, (double)max_ns / 1e3, (double)total_ns / 1e6);
    }
};

struct AgxComm {
    ggml_backend_t  backend   = nullptr;
    int             rank      = -1;
    int             world     = 0;
    bool            wire_bf16 = false;
    bool            stats     = false;
    bool            failed    = false;
    tb_xdma_ctx    *links[3]  = {};
    ba_parallel_links workers;
    uint64_t mesh_bytes[3] = {};
    ba_ring_plan    ring;
    tb_xdma_pair   *pair      = nullptr;
    void           *direct    = nullptr;
    std::string     dev_desc;
    std::string     peer_host;
    std::vector<uint16_t> bf16_own;
    std::vector<uint16_t> bf16_peer;
    LatencyBucket   small_stats;
    LatencyBucket   large_stats;
    LatencyBucket   sync_small_stats;
    LatencyBucket   sync_large_stats;
};

static uint64_t now_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static uint64_t make_session_id() {
    uint64_t z = now_ns() ^ ((uint64_t)getpid() << 32) ^ (uintptr_t)&z;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    z ^= z >> 31;
    return z ? z : 1ull;
}

static inline uint16_t f32_to_bf16_rne(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u)
        return (uint16_t)((u >> 16) | 0x0040u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static inline float bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

// Symmetric BF16-wire reduction for large F32 tensors: both ranks round their
// own partial to BF16 before adding to peer's BF16 so rank 0 and rank 1 produce
// bit-identical FP32 outputs while halving Thunderbolt wire bytes.
static int all_sum_f32_wire_bf16(AgxComm *comm, float *data, size_t count, uint32_t timeout_ms) {
    constexpr size_t kMaxChunkElems = TB_XDMA_BUF_SIZE / sizeof(uint16_t);
    if (comm->pair) {
        const size_t cap = std::min(count, kMaxChunkElems * 2);
        if (comm->bf16_own.size() < cap) {
            comm->bf16_own.resize(cap);
            comm->bf16_peer.resize(cap);
        }
        uint16_t *own_buf = comm->bf16_own.data();
        uint16_t *peer_buf = comm->bf16_peer.data();
        size_t done = 0;
        while (done < count) {
            size_t chunk = std::min(count - done, cap);
            for (size_t i = 0; i < chunk; ++i)
                own_buf[i] = f32_to_bf16_rne(data[done + i]);
            int rc = tb_xdma_pair_exchange(comm->pair, own_buf, peer_buf,
                                           chunk * sizeof(uint16_t), timeout_ms);
            if (rc < 0)
                return rc;
            for (size_t i = 0; i < chunk; ++i)
                data[done + i] = bf16_to_f32(own_buf[i]) + bf16_to_f32(peer_buf[i]);
            done += chunk;
        }
        return 0;
    }

    const size_t cap = std::min(count, kMaxChunkElems);
    if (comm->bf16_own.size() < cap)
        comm->bf16_own.resize(cap);
    uint16_t *own_buf = comm->bf16_own.data();
    uint16_t *tx = (uint16_t *)tb_xdma_tx_buf(comm->links[0]);
    const uint16_t *rx = (const uint16_t *)tb_xdma_rx_buf(comm->links[0]);
    size_t done = 0;
    while (done < count) {
        size_t chunk = std::min(count - done, kMaxChunkElems);
        for (size_t i = 0; i < chunk; ++i) {
            uint16_t b = f32_to_bf16_rne(data[done + i]);
            own_buf[i] = b;
            tx[i] = b;
        }
        int rc = tb_xdma_exchange_inplace(comm->links[0], 0, (uint32_t)(chunk * sizeof(uint16_t)), timeout_ms);
        if (rc < 0)
            return rc;
        for (size_t i = 0; i < chunk; ++i)
            data[done + i] = bf16_to_f32(own_buf[i]) + bf16_to_f32(rx[i]);
        done += chunk;
    }
    return 0;
}

static bool parse_devices(const std::string &spec, std::string dev[3], uint32_t &count) {
    count = 0;
    for (size_t pos = 0; count < 3;) {
        size_t comma = spec.find(',', pos);
        auto name = spec.substr(pos, comma - pos);
        if (name.empty() || std::find(dev, dev + count, name) != dev + count) return false;
        dev[count++] = name;
        if (comma == std::string::npos) return true;
        pos = comma + 1;
    }
    return false;
}

static bool env_enabled(const char *name) {
    const char *v = getenv(name);
    return v && *v && strcmp(v, "0") != 0;
}

static void destroy_comm(AgxComm *comm) {
    if (!comm)
        return;
    // Phase 1: quiesce direct worker / completion check / best-effort UNREG
    // BEFORE closing the XDMA fd.
    if (comm->direct)
        ba_comm_direct_quiesce(comm->direct);
    if (comm->stats) {
        comm->sync_small_stats.dump("sync_small(<=64KiB)", comm->rank);
        comm->small_stats.dump("small(<=64KiB)", comm->rank);
        comm->sync_large_stats.dump("sync_large(>64KiB)", comm->rank);
        comm->large_stats.dump("large(>64KiB)", comm->rank);
        for (unsigned i = 0; i < 3; ++i) {
            auto *link = comm->pair && !i ? tb_xdma_pair_link(comm->pair, 0) : comm->links[i];
            if (!link) continue;
            if (comm->ring.mesh && !comm->direct)
                fprintf(stderr, "[ggml-agx comm] rank=%d mesh link=%u sent_payload_bytes=%" PRIu64 "\n",
                        comm->rank, i, comm->mesh_bytes[i]);
            struct tb_xdma_info info{};
            if (tb_xdma_get_info(link, &info) == 0) {
                fprintf(stderr,
                        "[ggml-agx comm] rank=%d link=%u crc_errors=%" PRIu64 " overrun_errors=%" PRIu64 "\n",
                        comm->rank, i, (uint64_t)info.crc_errors, (uint64_t)info.overrun_errors);
            }
        }
    }
    // Phase 2: close XDMA link(s), releasing any kernel dma-buf pins held by a broken EXCHANGE_REG.
    if (comm->pair) {
        tb_xdma_pair_close(comm->pair);
        comm->pair = nullptr;
    }
    for (auto *link : comm->links)
        if (link) tb_xdma_close(link);
    // Phase 3: release the staging GEM once all controllers have let go.
    if (comm->direct) {
        ba_comm_direct_free(comm->direct);
        comm->direct = nullptr;
    }
    delete comm;
}

// Device numbering is local. Synchronizing one device at a time could leave
// every rank waiting on the wrong neighbour, even on a correctly wired ring.
static bool verify_ring(AgxComm *comm, uint64_t session, bool stats) {
    uint32_t peers[3] = {UINT32_MAX, UINT32_MAX, UINT32_MAX};
    auto hello = [&](unsigned i) -> int {
        auto *link = comm->links[i];
        int rc = tb_xdma_sync(link, kCommTimeoutMs);
        if (rc < 0) {
            fprintf(stderr, "[ggml-agx comm] rank %d link %u sync: %s\n", comm->rank, i, strerror(-rc));
            return rc;
        }
        auto exchange = [&](void *, const void *tx, void *rx, uint32_t ms) {
            if (comm->direct)
                return ba_comm_direct_exchange24_link(comm->direct, i, tx, rx, ms);
            return exchange24_pool_link(link, tx, rx, ms);
        };
        return verify_link_hello(comm->rank, session, 0, comm->direct != nullptr,
                                 exchange, nullptr, &peers[i]) ? 0 : -EPROTO;
    };
    if (comm->links[2]) {
        if (comm->workers.run(hello) || !comm->ring.configure_mesh(comm->rank, peers, comm->workers)) {
            fprintf(stderr, "[ggml-agx comm] rank %d expected three distinct peers, got %u,%u,%u\n",
                    comm->rank, peers[0], peers[1], peers[2]);
            return false;
        }
        fprintf(stderr, "[ggml-agx comm] rank %d full mesh %s -> ranks %u,%u,%u\n",
                comm->rank, comm->dev_desc.c_str(), peers[0], peers[1], peers[2]);
    } else {
        try {
            std::thread other(hello, 1);
            hello(0);
            other.join();
        } catch (const std::system_error &e) {
            fprintf(stderr, "[ggml-agx comm] ring handshake: %s\n", e.what());
            return false;
        }
        const uint32_t next = (comm->rank + 1) % comm->world;
        const uint32_t prev = comm->rank ? comm->rank - 1 : comm->world - 1;
        const unsigned out = peers[0] == next ? 0 : 1;
        if (peers[out] != next || peers[1 - out] != prev) {
            fprintf(stderr, "[ggml-agx comm] rank %d expected neighbours %u,%u, got %u,%u\n",
                    comm->rank, prev, next, peers[0], peers[1]);
            return false;
        }
        comm->ring.configure(comm->rank, comm->world, out);
        fprintf(stderr, "[ggml-agx comm] rank %d devices %s -> ranks %u,%u\n",
                comm->rank, comm->dev_desc.c_str(), peers[0], peers[1]);
    }
    if (!comm->direct) return true;
    ba_comm_direct_set_ring(comm->direct, &comm->ring);
    return ba_comm_direct_start(comm->direct, stats);
}

static void *agx_comm_init_rank(ggml_backend_t backend, int rank, int world_size,
                                ggml_backend_comm_bootstrap_callback cb, void *cb_data) {
    if (!backend || !cb || world_size < 1 || rank < 0 || rank >= world_size) {
        fprintf(stderr, "[ggml-agx comm] invalid init args (rank=%d world=%d)\n", rank, world_size);
        return nullptr;
    }

    try {
        std::unique_ptr<AgxComm, decltype(&destroy_comm)> comm(new AgxComm(), destroy_comm);
        comm->backend = backend;
        comm->rank    = rank;
        comm->world   = world_size;

        BootMsg local{};
        local.magic     = kBootMagic;
        local.version   = kBootVersion;
        local.rank      = (uint32_t)rank;
        local.wire_bf16 = env_enabled("GGML_AGX_COMM_WIRE_BF16") ? 1u : 0u;
        gethostname(local.host, sizeof(local.host) - 1);
        if (rank == 0)
            local.session_id = make_session_id();

        const char *env = getenv("GGML_AGX_XDMA_DEV");
        if (!env || !*env) env = getenv("GGML_XDMA_DEV");
        comm->dev_desc = env && *env ? env : "/dev/tb_xdma0";
        bool local_ok = true;
        const bool want_stats = env_enabled("GGML_AGX_COMM_STATS");
        const bool want_direct = env_enabled("GGML_AGX_COMM_DIRECT");

        const char *bname = ggml_backend_name(backend);
        const bool ring = world_size > 2;
        if (world_size < 2 || !bname || strcmp(bname, "AGX0") != 0) {
            fprintf(stderr, "[ggml-agx comm] need at least two AGX0 ranks\n");
            local_ok = false;
        }

#ifdef TB_XDMA_FAKE
        const char *fake = getenv("GGML_AGX_XDMA_FD");
        if (fake && *fake) comm->dev_desc = fake;
#endif
        std::string devices[3];
        if (!parse_devices(comm->dev_desc, devices, local.n_links) ||
            (ring && local.n_links < 2) || (local.n_links == 3 && world_size != 4)) {
            fprintf(stderr, "[ggml-agx comm] rank %d invalid device list for %d ranks: %s\n",
                    rank, world_size, comm->dev_desc.c_str());
            local_ok = false;
        }
        // Only a striped two-rank pair performs its own handshake on open.
        for (unsigned i = 0; local_ok && i < local.n_links; ++i) {
            if (!ring && local.n_links == 2) {
                local_ok = !access(devices[i].c_str(), R_OK | W_OK);
            } else {
#ifdef TB_XDMA_FAKE
                if (fake && *fake)
                    comm->links[i] = tb_xdma_from_fd(atoi(devices[i].c_str()));
                else
#endif
                    comm->links[i] = tb_xdma_open(devices[i].c_str());
                local_ok = comm->links[i] != nullptr;
            }
            if (!local_ok)
                fprintf(stderr, "[ggml-agx comm] rank %d cannot open %s: %s\n",
                        rank, devices[i].c_str(), strerror(errno));
        }
        if (local_ok && local.n_links == 3)
            local_ok = comm->workers.start();

        // Prepare optional GPU-direct staging + dma-buf REG before bootstrap #1.
        // A striped two-rank pair stays host-staged.
        if (local_ok && comm->links[0] && want_direct) {
            uint32_t slot_bytes = 0u;
            uint32_t ring_slots = 0u;
            comm->direct = ba_comm_direct_prepare(backend, rank, tb_xdma_fd(comm->links[0]),
                                                  &slot_bytes, &ring_slots);
            bool ready = comm->direct && slot_bytes && ring_slots;
            for (unsigned i = 1; ready && i < local.n_links; ++i)
                ready = ba_comm_direct_attach(comm->direct, tb_xdma_fd(comm->links[i]));
            if (ready) {
                local.direct = 1u;
                local.direct_slot_bytes = slot_bytes;
                local.direct_ring_slots = ring_slots;
            } else if (comm->direct) {
                ba_comm_direct_quiesce(comm->direct);
                ba_comm_direct_free(comm->direct);
                comm->direct = nullptr;
            }
        }
        local.ok = local_ok ? 1u : 0u;

        // Bootstrap exchange #1: every rank participates unconditionally so neither side hangs.
        std::vector<BootMsg> all((size_t)world_size);
        std::vector<uint32_t> all_link_ok((size_t)world_size);
        if (!cb(cb_data, &local, all.data(), sizeof(local))) {
            fprintf(stderr, "[ggml-agx comm] rank %d bootstrap #1 failed\n", rank);
            return nullptr;
        }

        bool direct_active = comm->direct != nullptr;
        // A rounded partial sum forwarded between hops need not equal the
        // full-precision total at its sender. Keep multi-rank F32 lossless.
        uint32_t wire_bf16 = !ring;
        for (int i = 0; i < world_size; ++i) {
            const auto &m = all[i];
            if (m.magic != kBootMagic || m.version != kBootVersion || m.ok != 1u ||
                m.rank != (uint32_t)i || m.n_links != local.n_links || !all[0].session_id) {
                fprintf(stderr, "[ggml-agx comm] rank %d aborted: invalid setup at rank %d\n", rank, i);
                return nullptr;
            }
            direct_active = direct_active && m.direct && m.direct_slot_bytes == local.direct_slot_bytes &&
                            m.direct_ring_slots == local.direct_ring_slots;
            wire_bf16 = wire_bf16 && m.wire_bf16;
        }
        const uint64_t session_id = all[0].session_id;
        comm->wire_bf16 = wire_bf16;
        const char *ph = all[(rank + 1) % world_size].host;
        comm->peer_host.assign(ph, strnlen(ph, sizeof(all[0].host)));

        if (want_direct && !direct_active)
            fprintf(stderr, "[ggml-agx comm] rank %d: no group agreement on direct mode, using host staging\n", rank);
        if (!direct_active && comm->direct) {
            // EXCHANGE_REG has not run yet, so UNREG succeeds cleanly while link stays open.
            ba_comm_direct_quiesce(comm->direct);
            ba_comm_direct_free(comm->direct);
            comm->direct = nullptr;
        }

        // Verify physical Thunderbolt peer identity using rank 0's session_id.
        uint32_t link_ok = 0u;
        if (ring) {
            link_ok = verify_ring(comm.get(), session_id, want_stats);
        } else if (direct_active) {
            int rc = tb_xdma_sync(comm->links[0], kCommTimeoutMs);
            if (rc < 0) {
                fprintf(stderr, "[ggml-agx comm] rank %d tb_xdma_sync failed: %s\n", rank, strerror(-rc));
            } else if (verify_link_hello(rank, session_id, wire_bf16, 1u,
                                         ba_comm_direct_exchange24, comm->direct)) {
                if (ba_comm_direct_start(comm->direct, want_stats))
                    link_ok = 1u;
                else
                    fprintf(stderr, "[ggml-agx comm] rank %d direct start failed\n", rank);
            }
        } else if (local.n_links == 2u) {
            comm->pair = tb_xdma_pair_open(devices[0].c_str(), devices[1].c_str(), 0, kCommTimeoutMs);
            if (!comm->pair) {
                fprintf(stderr, "[ggml-agx comm] rank %d tb_xdma_pair_open(%s,%s) failed: %s\n",
                        rank, devices[0].c_str(), devices[1].c_str(), strerror(errno));
            } else if (verify_link_hello(rank, session_id, wire_bf16, 0u, exchange24_pair, comm->pair)) {
                link_ok = 1u;
            }
        } else {
            int rc = tb_xdma_sync(comm->links[0], kCommTimeoutMs);
            if (rc < 0) {
                fprintf(stderr, "[ggml-agx comm] rank %d tb_xdma_sync failed: %s\n", rank, strerror(-rc));
            } else if (verify_link_hello(rank, session_id, wire_bf16, 0u, exchange24_pool_link, comm->links[0])) {
                link_ok = 1u;
            }
        }

        // Every rank votes, including those whose local hello or worker failed.
        if (!cb(cb_data, &link_ok, all_link_ok.data(), sizeof(link_ok)) ||
            !std::all_of(all_link_ok.begin(), all_link_ok.end(), [](uint32_t v) { return v == 1; })) {
            fprintf(stderr, "[ggml-agx comm] rank %d link verification failed\n", rank);
            return nullptr;
        }

        comm->stats = want_stats;
        fprintf(stderr,
                "[ggml-agx comm] rank %d/%d ready (%s <-> %s, dev=%s, mode=%s, sum=%s, wire_bf16=%u)\n",
                rank, world_size, local.host, comm->peer_host.c_str(),
                comm->dev_desc.c_str(), comm->direct ? "direct" : "host-staged",
                tb_xdma_sum_impl(), wire_bf16);
        return comm.release();
    } catch (const std::bad_alloc &) {
        fprintf(stderr, "[ggml-agx comm] rank %d out of memory during init\n", rank);
        return nullptr;
    }
}

static void agx_comm_free(void *comm_ctx_v) {
    destroy_comm(static_cast<AgxComm *>(comm_ctx_v));
}

// See ba_comm_direct_mode(). 0 on the host-staged path.
static uint32_t agx_comm_direct_mode(void *comm_ctx_v) {
    auto *comm = static_cast<AgxComm *>(comm_ctx_v);
    return comm && comm->direct ? ba_comm_direct_mode(comm->direct) : 0;
}

static bool agx_comm_allreduce_tensor(void *comm_ctx_v, struct ggml_tensor **tensors) {
    if (!comm_ctx_v || !tensors || !tensors[0])
        return false;
    auto *comm = static_cast<AgxComm *>(comm_ctx_v);
    if (comm->failed)
        return false;

    if (comm->direct) {
        if (!ba_comm_direct_allreduce(comm->direct, tensors)) {
            comm->failed = true;
            return false;
        }
        return true;
    }

    ggml_tensor *t = tensors[0];
    const size_t nbytes = ggml_nbytes(t);
    if (nbytes == 0)
        return true;

    if (!t->data || !ggml_is_contiguously_allocated(t))
        return false;

    if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16 && t->type != GGML_TYPE_BF16)
        return false;

    ba_mapping map{};
    if (!ba_tensor_mapping(t, &map))
        return false;
    if (!map.cpu_base || map.offset > map.size || nbytes > map.size - map.offset ||
        (const uint8_t *)t->data != (const uint8_t *)map.cpu_base + map.offset)
        return false;

    // Wait for any producing GPU work on this backend before host access / DMA.
    const uint64_t ts0 = comm->stats ? now_ns() : 0;
    ggml_backend_synchronize(comm->backend);
    const uint64_t ts_dt = comm->stats ? (now_ns() - ts0) : 0;

    // Inactive ranks may hold uninitialized/NaN data and must contribute zeros.
    if ((t->flags & GGML_TENSOR_FLAG_COMPUTE) == 0)
        memset(t->data, 0, nbytes);

    const size_t ne = (size_t)ggml_nelements(t);
    const uint64_t t0 = comm->stats ? now_ns() : 0;
    int rc = 0;

    // A striped pair and the single-link transport have just one step.
    for (unsigned i = 0; i < std::max(1u, comm->ring.count); ++i) {
        const auto step = comm->ring.steps[i];
        if (step.replace) memset(t->data, 0, nbytes);
        auto sum = [&](unsigned lane) -> int {
            auto *link = comm->links[comm->ring.cable(step.route, lane)];
            size_t begin = comm->ring.boundary(ne, lane);
            size_t count = comm->ring.boundary(ne, lane + 1) - begin;
            if (!count) return 0;
            if (t->type == GGML_TYPE_F32) {
                auto *p = (float *)t->data + begin;
                if (comm->wire_bf16 && count >= kWireBf16MinNe)
                    return all_sum_f32_wire_bf16(comm, p, count, kCommTimeoutMs);
                return comm->pair ? tb_xdma_pair_all_sum_f32(comm->pair, p, p, count, kCommTimeoutMs)
                                  : tb_xdma_all_sum_f32(link, p, p, count, kCommTimeoutMs);
            }
            if (t->type == GGML_TYPE_F16) {
                auto *p = (_Float16 *)t->data + begin;
                return comm->pair ? tb_xdma_pair_all_sum_f16(comm->pair, p, p, count, kCommTimeoutMs)
                                  : tb_xdma_all_sum_f16(link, p, p, count, kCommTimeoutMs);
            }
            auto *p = (uint16_t *)t->data + begin;
            return comm->pair ? tb_xdma_pair_all_sum_bf16(comm->pair, p, p, count, kCommTimeoutMs)
                              : tb_xdma_all_sum_bf16(link, p, p, count, kCommTimeoutMs);
        };
        rc = comm->ring.mesh ? comm->workers.run(sum) : sum(0);
        if (rc < 0) break;
        if (comm->stats && comm->ring.mesh && ne) {
            for (unsigned lane = 0; lane < 3; ++lane) {
                const size_t count = comm->ring.boundary(ne, lane + 1) - comm->ring.boundary(ne, lane);
                comm->mesh_bytes[comm->ring.cable(step.route, lane)] += count * (nbytes / ne);
            }
        }
    }

    if (rc < 0) {
        fprintf(stderr, "[ggml-agx comm] rank=%d allreduce failed (%s, ne=%zu): %s\n",
                comm->rank, ggml_type_name(t->type), ne, strerror(-rc));
        comm->failed = true;
        return false;
    }

    if (comm->stats) {
        const uint64_t dt = now_ns() - t0;
        if (nbytes <= kSmallMaxBytes) {
            comm->sync_small_stats.record(nbytes, ts_dt);
            comm->small_stats.record(nbytes, dt);
        } else {
            comm->sync_large_stats.record(nbytes, ts_dt);
            comm->large_stats.record(nbytes, dt);
        }
    }
    return true;
}

} // namespace

extern "C" {

__attribute__((weak)) bool ba_comm_direct_attach(void *, int) { return false; }
__attribute__((weak)) int ba_comm_direct_exchange24_link(void *, unsigned, const void *, void *, uint32_t) {
    return -ENOSYS;
}
__attribute__((weak)) void ba_comm_direct_set_ring(void *, const ba_ring_plan *) {}

__attribute__((weak)) void *ba_comm_direct_prepare(ggml_backend_t, int, int,
                                                   uint32_t *, uint32_t *) {
    return nullptr;
}

__attribute__((weak)) int ba_comm_direct_exchange24(void *, const void *, void *, uint32_t) {
    return -ENOSYS;
}

__attribute__((weak)) bool ba_comm_direct_start(void *, bool) {
    return true;
}

__attribute__((weak)) bool ba_comm_direct_allreduce(void *, struct ggml_tensor **) {
    return false;
}

__attribute__((weak)) uint32_t ba_comm_direct_mode(void *) { return 0; }

__attribute__((weak)) void ba_comm_direct_quiesce(void *) {}

__attribute__((weak)) void ba_comm_direct_free(void *) {}

} // extern "C"

void *ba_comm_get_proc_address(const char *name) {
    if (!name)
        return nullptr;
    if (strcmp(name, "ggml_backend_comm_init_rank") == 0)
        return (void *)agx_comm_init_rank;
    if (strcmp(name, "ggml_backend_comm_free") == 0)
        return (void *)agx_comm_free;
    if (strcmp(name, "ggml_backend_comm_allreduce_tensor") == 0)
        return (void *)agx_comm_allreduce_tensor;
    if (strcmp(name, "ggml_agx_comm_direct_mode") == 0)
        return (void *)agx_comm_direct_mode;
    return nullptr;
}
