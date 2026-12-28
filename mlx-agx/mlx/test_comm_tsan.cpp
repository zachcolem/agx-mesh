// SPDX-License-Identifier: MIT
// Pure C++ (no uninstrumented libmlx.so) ThreadSanitizer test harness for
// AgxCommEngine, AgxXdmaTransport, MockXdmaPair, and AgxVulkanBridge comm paths.
#include "agx_bridge.h"
#include "agx_chip_config.h"
#include "agx_comm_engine.h"
#include "agx_device.h"
#include "mock_agx_driver.h"
#include "mock_xdma_peer.h"

#include <atomic>
#include <chrono>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <sys/eventfd.h>
#include <unistd.h>

namespace {

int g_failures = 0;

void check(bool cond, const std::string &msg)
{
    if (!cond) {
        std::fprintf(stderr, "  [FAIL] %s\n", msg.c_str());
        ++g_failures;
    }
}

class MiniVkHarness {
public:
    explicit MiniVkHarness(uint64_t va_base) : next_va_(va_base) {}

    ~MiniVkHarness()
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto &[id, b] : bufs_) {
            (void)id;
            if (b.mapped_va) mlx_agx::mock_agx_unregister_external_va(b.mapped_va);
        }
    }

    uint64_t create(size_t bytes)
    {
        const size_t aligned = (bytes + 16383u) & ~size_t{16383};
        std::lock_guard<std::mutex> lk(mu_);
        const uint64_t id = next_id_++;
        Buf b{};
        b.data.assign(aligned, 0u);
        b.bytes = aligned;
        bufs_[id] = std::move(b);
        return id;
    }

    void *ptr(uint64_t id)
    {
        std::lock_guard<std::mutex> lk(mu_);
        return bufs_.at(id).data.data();
    }

    MlxAgxBufferDesc desc(uint64_t id, size_t off, size_t view_bytes)
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto &b = bufs_.at(id);
        MlxAgxBufferDesc d{};
        d.buf_id = id;
        d.cpu_ptr = b.data.data();
        d.alloc_bytes = b.bytes;
        d.byte_offset = off;
        d.view_bytes = view_bytes;
        return d;
    }

    MlxAgxVulkanCallbacks callbacks()
    {
        MlxAgxVulkanCallbacks cb{};
        cb.user_ctx = this;
        cb.export_dmabuf = &MiniVkHarness::export_dmabuf;
        cb.vk_flush_export_sync_fd = [](void *, uint64_t) -> int { return -2; };
        cb.vk_enqueue_wait_sync_fd = [](void *, uint64_t, int fd) -> int {
            if (fd >= 0) ::close(fd);
            return 0;
        };
        cb.vk_wait_stream_idle = [](void *, uint64_t) -> int { return 0; };
        return cb;
    }

    mlx_agx::AgxInteropOps interop_ops()
    {
        mlx_agx::AgxInteropOps ops{};
        ops.import_dmabuf = [this](struct ba_device *, int fd, size_t, size_t bytes,
                                   uint64_t *va_out, uint32_t *h_out) -> int {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = fd_to_buf_.find(fd);
            if (it == fd_to_buf_.end()) return -1;
            auto &b = bufs_.at(it->second);
            const uint64_t va = next_va_;
            next_va_ += ((bytes + 16383u) & ~size_t{16383}) + 16384u;
            const uint32_t h = next_handle_++;
            mlx_agx::mock_agx_register_external_va(va, b.data.data(), bytes);
            b.mapped_va = va;
            va_to_buf_[va] = it->second;
            *va_out = va;
            *h_out = h;
            return 0;
        };
        ops.release_dmabuf = [this](struct ba_device *dev, uint64_t va, uint32_t) -> int {
            if (ba_busy(dev)) return -1;
            std::lock_guard<std::mutex> lk(mu_);
            mlx_agx::mock_agx_unregister_external_va(va);
            auto it = va_to_buf_.find(va);
            if (it != va_to_buf_.end()) {
                auto bit = bufs_.find(it->second);
                if (bit != bufs_.end() && bit->second.mapped_va == va) {
                    bit->second.mapped_va = 0;
                }
                va_to_buf_.erase(it);
            }
            return 0;
        };
        ops.submit_sync = [](struct ba_device *dev, const struct ba_span *spans,
                                 unsigned count, int in_fd, int *out_fd) -> int {
            if (in_fd >= 0) ::close(in_fd);
            if (out_fd) *out_fd = ::eventfd(1, EFD_CLOEXEC);
            return ba_queue_many(dev, spans, count);
        };
        return ops;
    }

private:
    static int export_dmabuf(void *ctx, uint64_t id)
    {
        auto *self = static_cast<MiniVkHarness *>(ctx);
        int fd = ::eventfd(0, EFD_CLOEXEC);
        if (fd < 0) return -1;
        std::lock_guard<std::mutex> lk(self->mu_);
        self->fd_to_buf_[fd] = id;
        return fd;
    }

    struct Buf {
        std::vector<uint8_t> data;
        size_t bytes{0};
        uint64_t mapped_va{0};
    };

    std::mutex mu_;
    uint64_t next_id_{1};
    uint64_t next_va_;
    uint32_t next_handle_{500};
    std::unordered_map<uint64_t, Buf> bufs_;
    std::unordered_map<int, uint64_t> fd_to_buf_;
    std::unordered_map<uint64_t, uint64_t> va_to_buf_;
};

void test_two_rank_pipeline_tsan(const std::string &pack_path)
{
    std::printf("=== TSan 1: Two-rank 24-op all_sum + all_gather + 0x7fc0dead escape ===\n");
    auto dev0 = std::make_shared<mlx_agx::AgxDevice>(pack_path);
    auto dev1 = std::make_shared<mlx_agx::AgxDevice>(pack_path);
    const auto cfg0 = mlx_agx::query_chip_config(dev0->raw(), false);
    const auto cfg1 = mlx_agx::query_chip_config(dev1->raw(), false);
    MiniVkHarness vk0(0x500000000ULL), vk1(0x600000000ULL);
    mlx_agx::AgxVulkanBridge br0(dev0, cfg0, vk0.callbacks(), vk0.interop_ops());
    mlx_agx::AgxVulkanBridge br1(dev1, cfg1, vk1.callbacks(), vk1.interop_ops());

    mlx_agx::MockXdmaPair xdma;
    mlx_agx::CommEngineConfig ccfg{};
    ccfg.slot_bytes = 16384u;
    ccfg.ring_slots = 4u;
    ccfg.bell_sets = 4u;
    ccfg.check_header = true;
    br0.attach_comm(std::make_unique<mlx_agx::AgxCommEngine>(dev0, 0, xdma.endpoint(0), ccfg));
    br1.attach_comm(std::make_unique<mlx_agx::AgxCommEngine>(dev1, 1, xdma.endpoint(1), ccfg));

    auto run_rank = [&](int rank, MiniVkHarness &vk, mlx_agx::AgxVulkanBridge &br) {
        const uint64_t bi = vk.create(16384);
        const uint64_t bo = vk.create(16384);
        const uint64_t bgi = vk.create(16384);
        const uint64_t bgo = vk.create(16384);
        auto *fp = static_cast<float *>(vk.ptr(bi));
        for (uint32_t i = 0; i < 64u; ++i) fp[i] = static_cast<float>(rank * 100 + i);
        auto *gp = static_cast<uint32_t *>(vk.ptr(bgi));
        gp[0] = 0x7fc0deadu;
        gp[1] = static_cast<uint32_t>(0x12340000u | rank);

        for (int iter = 0; iter < 12; ++iter) {
            MlxAgxAllSumDesc s{};
            s.count = 64u;
            s.dtype = MLX_AGX_DTYPE_F32;
            s.in_buf = vk.desc(bi, 0, 64u * 4u);
            s.out_buf = vk.desc(bo, 0, 64u * 4u);
            check(br.try_eval_all_sum(0, s) == 1, "tsan1 all_sum");

            MlxAgxAllGatherDesc g{};
            g.in_bytes = 8u;
            g.in_buf = vk.desc(bgi, 0, 8u);
            g.out_buf = vk.desc(bgo, 0, 16u);
            check(br.try_eval_all_gather(iter & 1, g) == 1, "tsan1 multi-stream all_gather");
        }
        check(br.synchronize_stream(0) == 0, "tsan1 sync 0");
        check(br.synchronize_stream(1) == 0, "tsan1 sync 1");
        auto *out_f = static_cast<const float *>(vk.ptr(bo));
        check(out_f[0] == 100.0f && out_f[63] == 226.0f, "tsan1 all_sum exact");
        auto *out_g = static_cast<const uint32_t *>(vk.ptr(bgo));
        check(out_g[0] == 0x7fc0deadu && out_g[1] == 0x12340000u &&
              out_g[2] == 0x7fc0deadu && out_g[3] == 0x12340001u,
              "tsan1 all_gather 0x7fc0dead bit-exact");
    };

    std::thread t0([&]() { run_rank(0, vk0, br0); });
    std::thread t1([&]() { run_rank(1, vk1, br1); });
    t0.join();
    t1.join();
    std::printf("  [PASS] TSan 1 passed\n");
}

void test_stop_and_abort_tsan(const std::string &pack_path)
{
    std::printf("=== TSan 2: Comm stop() during mark-wait, land-wait & multi-item cancel ===\n");
    using Clock = std::chrono::steady_clock;

    for (int mode = 0; mode < 3; ++mode) {
        auto dev = std::make_shared<mlx_agx::AgxDevice>(pack_path);
        mlx_agx::CommEngineConfig ccfg{};
        ccfg.slot_bytes = 16384u;
        ccfg.ring_slots = 4u;
        ccfg.bell_sets = 4u;
        ccfg.check_header = true;
        ccfg.enable_heartbeat = true;
        ccfg.mark_timeout_ms = 2000u;
        ccfg.land_timeout_ms = 2000u;
        auto xchg = [](const void *tx, void *rx, size_t nbytes, uint32_t) -> int {
            std::memcpy(rx, tx, nbytes);
            return 0;
        };
        auto comm = std::make_unique<mlx_agx::AgxCommEngine>(dev, 0, xchg, ccfg);
        auto submit = [&](const std::vector<mlx_agx::AgxDevice::Dispatch> &ds, bool cut) -> int {
            if (mode == 1 && cut) {
                for (const auto &d : ds) {
                    if (d.kernel_name == "comm_mark") {
                        dev->enqueue_batch({d}, true);
                    }
                }
            }
            return 0;
        };
        auto drain = []() -> int { return 0; };
        check(comm->enqueue_all_sum_va(0x100000000ULL, 0x100000000ULL, 4u, MLX_AGX_DTYPE_F32, submit, drain) == 0,
              "tsan2 enqueue 1");
        if (mode == 2) {
            check(comm->enqueue_all_sum_va(0x100000000ULL, 0x100000000ULL, 4u, MLX_AGX_DTYPE_F32, submit, drain) == 0,
                  "tsan2 enqueue 2");
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        const auto t0 = Clock::now();
        comm->stop();
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count();
        check(ms < 250, "tsan2 stop mode " + std::to_string(mode) + " prompt (<250ms)");
    }
    std::printf("  [PASS] TSan 2 passed\n");
}

void test_peer_mismatch_tsan(const std::string &pack_path)
{
    std::printf("=== TSan 3: Peer rank/op mismatch rejection & 2B slices (§11) ===\n");
    auto dev0 = std::make_shared<mlx_agx::AgxDevice>(pack_path);
    auto dev1 = std::make_shared<mlx_agx::AgxDevice>(pack_path);
    MiniVkHarness vk0(0x700000000ULL), vk1(0x800000000ULL);
    mlx_agx::AgxVulkanBridge br0(dev0, mlx_agx::query_chip_config(dev0->raw(), false), vk0.callbacks(), vk0.interop_ops());
    mlx_agx::AgxVulkanBridge br1(dev1, mlx_agx::query_chip_config(dev1->raw(), false), vk1.callbacks(), vk1.interop_ops());
    mlx_agx::MockXdmaPair xdma;
    mlx_agx::CommEngineConfig ccfg{};
    ccfg.slot_bytes = 16384u;
    ccfg.ring_slots = 4u;
    ccfg.bell_sets = 4u;
    ccfg.check_header = true;
    ccfg.mark_timeout_ms = 500u;
    ccfg.land_timeout_ms = 500u;
    ccfg.xchg_timeout_ms = 500u;
    br0.attach_comm(std::make_unique<mlx_agx::AgxCommEngine>(dev0, 0, xdma.endpoint(0), ccfg));
    br1.attach_comm(std::make_unique<mlx_agx::AgxCommEngine>(dev1, 0, xdma.endpoint(1), ccfg));
    check(br0.comm_rank() == 0 && br1.comm_rank() == 0, "tsan3 comm_rank query");

    std::atomic<int> s0{0}, s1{0};
    auto run_dup = [&](MiniVkHarness &vk, mlx_agx::AgxVulkanBridge &br, std::atomic<int> &rc_out) {
        uint64_t bi = vk.create(16384), bo = vk.create(16384);
        MlxAgxAllGatherDesc g{};
        g.in_bytes = 2u;
        g.in_buf = vk.desc(bi, 2u, 2u);
        g.out_buf = vk.desc(bo, 2u, 4u);
        (void)br.try_eval_all_gather(0, g);
        rc_out.store(br.synchronize_stream(0));
    };
    std::thread t0(run_dup, std::ref(vk0), std::ref(br0), std::ref(s0));
    std::thread t1(run_dup, std::ref(vk1), std::ref(br1), std::ref(s1));
    t0.join();
    t1.join();
    check(s0.load() != 0 && s1.load() != 0, "tsan3 duplicate rank rejected");
    std::printf("  [PASS] TSan 3 passed\n");
}

} // namespace

int main(int argc, char **argv)
{
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <pack-g13s.bin>\n", argv[0]);
        return 2;
    }
    try {
        test_two_rank_pipeline_tsan(argv[1]);
        test_stop_and_abort_tsan(argv[1]);
        test_peer_mismatch_tsan(argv[1]);
    } catch (const std::exception &e) {
        std::fprintf(stderr, "EXCEPTION: %s\n", e.what());
        return 1;
    }
    if (g_failures != 0) {
        std::fprintf(stderr, "FAILED: %d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("ALL COMM TSAN TESTS PASSED (0 failures)\n");
    return 0;
}
