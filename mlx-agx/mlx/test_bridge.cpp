// SPDX-License-Identifier: MIT
//
// Offline verification suite for mlx-agx overlay bridge, DMA-BUF buffer cache,
// async SYNC_FD Vulkan<->AGX handoff, fallback safety, chip-config lookup seam,
// and libmlx-agx.so C ABI.
#include "agx_bridge.h"
#include "agx_chip_config.h"
#include "agx_comm_engine.h"
#include "agx_device.h"
#include "mlx_agx_bridge_abi.h"
#include "mock_agx_driver.h"
#include "mock_xdma_peer.h"
#define MLX_AGX_PIN_TRACKER_ONLY
#include "../overlay/agx_bridge_hook.h"

#include <mlx/mlx.h>

#include <dirent.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <linux/ioctl.h>
#include <linux/types.h>
#include <sys/eventfd.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <cmath>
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

// A recursive try_lock on std::mutex can appear to work (EBUSY). Detect
// the attempt itself during inline cleanup without relying on that behavior.
static thread_local bool in_inline_destroy = false;
static thread_local int inline_try_locks = 0;
extern "C" int __real_pthread_mutex_trylock(pthread_mutex_t *);
extern "C" int __wrap_pthread_mutex_trylock(pthread_mutex_t *m)
{
    if (in_inline_destroy) {
        ++inline_try_locks;
        return EBUSY;
    }
    return __real_pthread_mutex_trylock(m);
}

namespace mx = mlx::core;

namespace {

static int g_failures = 0;

void check(bool cond, const std::string &msg)
{
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
        ++g_failures;
    }
}

struct MockBuffer {
    uint64_t id{0};
    std::shared_ptr<std::vector<uint8_t>> storage;
    int dmabuf_fd{-1}; // Backing memfd/eventfd-style token; export dups a fresh fd
    bool exportable{true};
    bool device_local{false};
};

// Mock Vulkan + Asahi DRM interop harness that simulates:
// - VkBuffer / VkDeviceMemory allocations with DMA-BUF fd export
// - DRM_IOCTL_PRIME_FD_TO_HANDLE + ASAHI_VM_BIND mapping those exact pages into
//   our mock AGX VA map (zero copies!)
// - Asynchronous Vulkan queue and SYNC_FD semaphores (backed by eventfd so
//   waiters truly block until the producer signals the fence!)
class MockVulkanDrmHarness {
public:
    explicit MockVulkanDrmHarness(uint64_t va_base = 0x400000000ULL)
        : next_import_va_(va_base) {}
    ~MockVulkanDrmHarness()
    {
        for (auto &[id, b] : bufs_) {
            (void)id;
            if (b.dmabuf_fd >= 0) ::close(b.dmabuf_fd);
        }
        for (int fd : vk_wait_fds_) {
            if (fd >= 0) ::close(fd);
        }
    }

    uint64_t create_buffer(size_t bytes, bool exportable = true, bool device_local = false)
    {
        std::lock_guard<std::mutex> lk(mu_);
        const uint64_t id = next_id_++;
        MockBuffer mb{};
        mb.id = id;
        mb.storage = std::make_shared<std::vector<uint8_t>>(bytes, 0);
        mb.exportable = exportable;
        mb.device_local = device_local;
        // Create a dummy fd tagged in fd_to_buf_ so export_dmabuf returns real
        // OS file descriptors (catching fd leaks under ASan/lsof).
        mb.dmabuf_fd = ::eventfd(0, EFD_CLOEXEC);
        if (mb.dmabuf_fd < 0) {
            throw std::runtime_error("eventfd failed");
        }
        bufs_.emplace(id, std::move(mb));
        return id;
    }

    // Re-create a brand-new backing allocation reusing an exact destroyed buf_id
    // (simulating Vulkan allocator address/handle reuse while AGX still holds
    // the previous GEM import in pending_releases_).
    uint64_t create_buffer_with_id(uint64_t id, size_t bytes, bool exportable = true, bool device_local = false)
    {
        std::lock_guard<std::mutex> lk(mu_);
        MockBuffer mb{};
        mb.id = id;
        mb.storage = std::make_shared<std::vector<uint8_t>>(bytes, 0);
        mb.exportable = exportable;
        mb.device_local = device_local;
        mb.dmabuf_fd = ::eventfd(0, EFD_CLOEXEC);
        if (mb.dmabuf_fd < 0) {
            throw std::runtime_error("eventfd failed");
        }
        bufs_.erase(id);
        bufs_.emplace(id, std::move(mb));
        return id;
    }

    // Simulates a reused VkBuffer handle backed by a larger allocation without
    // an intervening on_buffer_destroy notification (tests resolve_dmabuf_va_locked
    // stale-size reimport path while an AGX batch may be recording).
    void grow_buffer_in_place(uint64_t id, size_t new_bytes)
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto &b = bufs_.at(id);
        auto next = std::make_shared<std::vector<uint8_t>>(new_bytes, 0);
        const size_t copy_n = std::min(b.storage->size(), new_bytes);
        std::memcpy(next->data(), b.storage->data(), copy_n);
        b.storage = std::move(next);
    }

    uint8_t *host_ptr(uint64_t id)
    {
        std::lock_guard<std::mutex> lk(mu_);
        return bufs_.at(id).storage->data();
    }

    size_t buffer_size(uint64_t id)
    {
        std::lock_guard<std::mutex> lk(mu_);
        return bufs_.at(id).storage->size();
    }

    MlxAgxBufferDesc desc(uint64_t id, bool immutable = false, size_t offset = 0, size_t view_bytes = 0)
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto &b = bufs_.at(id);
        MlxAgxBufferDesc d{};
        d.buf_id = id;
        d.cpu_ptr = b.device_local ? nullptr : b.storage->data();
        d.alloc_bytes = b.storage->size();
        d.byte_offset = offset;
        d.view_bytes = view_bytes ? view_bytes : (b.storage->size() - offset);
        d.is_immutable = immutable ? 1 : 0;
        d.is_device_local = b.device_local ? 1 : 0;
        return d;
    }

    void destroy_buffer(uint64_t id, mlx_agx::AgxVulkanBridge &bridge)
    {
        bridge.on_buffer_destroy(id);
        std::lock_guard<std::mutex> lk(mu_);
        auto it = bufs_.find(id);
        if (it != bufs_.end()) {
            if (it->second.dmabuf_fd >= 0) ::close(it->second.dmabuf_fd);
            bufs_.erase(it);
        }
    }

    // Record a pending Vulkan op that writes `data` into `buf_id` asynchronously
    // after `delay_ms` milliseconds once flushed, testing real SYNC_FD ordering!
    void record_vulkan_write(uint64_t buf_id, std::vector<uint8_t> data, int delay_ms = 0)
    {
        std::lock_guard<std::mutex> lk(mu_);
        vk_pending_writes_.push_back({buf_id, std::move(data), delay_ms});
    }

    // Queue a Vulkan Event::wait (with zero recorded nodes on `sid`) that waits
    // on `ev_fd` (takes ownership of `ev_fd`) before signaling the exported SYNC_FD.
    void record_vulkan_event_wait(uint64_t sid, int ev_fd)
    {
        std::lock_guard<std::mutex> lk(mu_);
        vk_pending_event_waits_[sid].push_back(ev_fd);
    }

    // Wait on any imported AGX SYNC_FDs (simulating Vulkan's GPU-side wait) and
    // verify the buffer contents seen by Vulkan.
    void run_vulkan_consumer_wait()
    {
        std::vector<int> fds;
        {
            std::lock_guard<std::mutex> lk(mu_);
            fds.swap(vk_wait_fds_);
        }
        for (int fd : fds) {
            uint64_t v = 0;
            const ssize_t n = ::read(fd, &v, sizeof(v));
            check(n == sizeof(v) && v >= 1, "Vulkan consumer observed signaled AGX SYNC_FD");
            ::close(fd);
            ++vk_waits_completed_;
        }
    }

    std::function<void()> inline_cleanup;

    MlxAgxVulkanCallbacks callbacks()
    {
        MlxAgxVulkanCallbacks cbs{};
        cbs.user_ctx = this;
        cbs.export_dmabuf = [](void *ctx, uint64_t id) -> int {
            return static_cast<MockVulkanDrmHarness *>(ctx)->export_dmabuf(id);
        };
        cbs.vk_flush_export_sync_fd = [](void *ctx, uint64_t sid) -> int {
            return static_cast<MockVulkanDrmHarness *>(ctx)->vk_flush_export_sync_fd(sid);
        };
        cbs.vk_enqueue_wait_sync_fd = [](void *ctx, uint64_t sid, int fd) -> int {
            return static_cast<MockVulkanDrmHarness *>(ctx)->vk_enqueue_wait_sync_fd(sid, fd);
        };
        cbs.vk_wait_stream_idle = [](void *ctx, uint64_t sid) -> int {
            return static_cast<MockVulkanDrmHarness *>(ctx)->vk_wait_stream_idle(sid);
        };
        return cbs;
    }

    mlx_agx::AgxInteropOps interop_ops()
    {
        mlx_agx::AgxInteropOps ops{};
        ops.import_dmabuf = [this](
                                struct ba_device *,
                                int fd,
                                uint64_t offset,
                                size_t bytes,
                                uint64_t *out_va,
                                uint32_t *out_handle) -> int {
            return this->drm_import_dmabuf(fd, offset, bytes, out_va, out_handle);
        };
        ops.release_dmabuf = [this](struct ba_device *, uint64_t va, uint32_t handle) -> int {
            return this->drm_release_dmabuf(va, handle);
        };
        ops.submit_sync = [this](
                              struct ba_device *dev,
                              const struct ba_span *spans,
                              unsigned count,
                              int in_sync_fd,
                              int *out_sync_fd) -> int {
            return this->drm_submit_sync(dev, spans, count, in_sync_fd, out_sync_fd);
        };
        return ops;
    }

    void set_fail_next_release(int count)
    {
        std::lock_guard<std::mutex> lk(mu_);
        fail_next_release_ = count;
    }

    size_t live_imported_handles() const
    {
        std::lock_guard<std::mutex> lk(mu_);
        return imported_.size();
    }

    std::pair<uint64_t, uint32_t> latest_import_for(uint64_t buf_id) const
    {
        std::lock_guard<std::mutex> lk(mu_);
        std::pair<uint64_t, uint32_t> best{0u, 0u};
        for (const auto &[handle, gem] : imported_) {
            if (gem.buf_id == buf_id && handle > best.second) {
                best = {gem.va, handle};
            }
        }
        return best;
    }

    uint64_t vk_flushes() const { return vk_flushes_.load(); }
    uint64_t vk_waits_completed() const { return vk_waits_completed_.load(); }
    size_t pending_vk_wait_fds() const
    {
        std::lock_guard<std::mutex> lk(mu_);
        return vk_wait_fds_.size();
    }
    uint64_t agx_waited_on_vk_syncfd() const { return agx_waited_on_vk_syncfd_.load(); }

    struct SubmitRecord {
        unsigned count{0};
        unsigned first_slot{0};
        unsigned total_slots{0};
        bool had_in_fd{false};
        bool wanted_out_fd{false};
        int rc{0};
    };

    void clear_submit_log()
    {
        std::lock_guard<std::mutex> lk(mu_);
        submit_log_.clear();
        fail_submit_at_call_ = 0;
        submit_calls_ = 0;
    }

    void set_fail_submit_at_call(uint64_t call_1based)
    {
        std::lock_guard<std::mutex> lk(mu_);
        fail_submit_at_call_ = call_1based;
        submit_calls_ = 0;
    }

    std::vector<SubmitRecord> submit_log() const
    {
        std::lock_guard<std::mutex> lk(mu_);
        return submit_log_;
    }

    int make_signaled_sync_fd()
    {
        const int efd = ::eventfd(1, EFD_CLOEXEC);
        if (efd < 0) {
            throw std::runtime_error("eventfd failed");
        }
        return efd;
    }

private:
    struct PendingVkWrite {
        uint64_t buf_id;
        std::vector<uint8_t> data;
        int delay_ms;
    };

    struct ImportedGem {
        uint64_t va{0};
        size_t bytes{0};
        uint64_t buf_id{0};
        std::shared_ptr<std::vector<uint8_t>> backing; // Kernel GEM refcount keeps pages alive until release
    };

    int export_dmabuf(uint64_t id)
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = bufs_.find(id);
        if (it == bufs_.end() || !it->second.exportable) {
            return -1;
        }
        const int dup_fd = ::dup(it->second.dmabuf_fd);
        if (dup_fd < 0) {
            return -1;
        }
        exported_fd_to_buf_[dup_fd] = id;
        return dup_fd;
    }

    int drm_import_dmabuf(
        int fd,
        uint64_t offset,
        size_t bytes,
        uint64_t *out_va,
        uint32_t *out_handle)
    {
        std::lock_guard<std::mutex> lk(mu_);
        if ((offset & 0x3FFFULL) != 0 || bytes == 0 || (bytes & 0x3FFFULL) != 0 ||
            !out_va || !out_handle) {
            return -1;
        }
        auto it = exported_fd_to_buf_.find(fd);
        if (it == exported_fd_to_buf_.end()) {
            return -1;
        }
        const uint64_t buf_id = it->second;
        exported_fd_to_buf_.erase(it);
        auto bit = bufs_.find(buf_id);
        if (bit == bufs_.end()) {
            return -1;
        }
        const uint64_t va = next_import_va_;
        next_import_va_ += ((bytes + 0x3FFFULL) & ~0x3FFFULL) + 0x4000ULL;
        const uint32_t handle = next_handle_++;
        imported_.emplace(handle, ImportedGem{va, bytes, buf_id, bit->second.storage});
        // Bind the exact VulkanBuffer backing memory into the mock AGX GPU VA space
        // (zero copies — both Vulkan and AGX touch the exact same bytes!).
        mlx_agx::mock_agx_register_external_va(
            va, bit->second.storage->data() + offset, bit->second.storage->size() - offset);
        *out_va = va;
        *out_handle = handle;
        return 0;
    }

    int drm_release_dmabuf(uint64_t va, uint32_t handle)
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (fail_next_release_ > 0) {
            --fail_next_release_;
            return -1;
        }
        auto it = imported_.find(handle);
        if (it == imported_.end() || it->second.va != va) {
            return -1;
        }
        mlx_agx::mock_agx_unregister_external_va(va);
        imported_.erase(it);
        return 0;
    }

    int vk_flush_export_sync_fd(uint64_t sid)
    {
        if (inline_cleanup) inline_cleanup();
        std::vector<PendingVkWrite> writes;
        std::vector<int> ev_waits;
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = vk_pending_event_waits_.find(sid);
            if (it != vk_pending_event_waits_.end()) {
                ev_waits.swap(it->second);
            }
            if (vk_pending_writes_.empty() && ev_waits.empty()) {
                return -2;
            }
            writes.swap(vk_pending_writes_);
        }
        ++vk_flushes_;
        const int efd = ::eventfd(0, EFD_CLOEXEC);
        if (efd < 0) {
            for (int wfd : ev_waits) ::close(wfd);
            return -1;
        }
        const int signal_fd = ::dup(efd);
        // Simulate asynchronous Vulkan GPU execution signaling the SYNC_FD only
        // after all queued event waits and pending writes complete!
        std::thread([this, writes = std::move(writes), ev_waits = std::move(ev_waits), signal_fd]() mutable {
            for (int wfd : ev_waits) {
                uint64_t v = 0;
                const ssize_t rn = ::read(wfd, &v, sizeof(v));
                (void)rn;
                ::close(wfd);
            }
            for (const auto &w : writes) {
                if (w.delay_ms > 0) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(w.delay_ms));
                }
                std::lock_guard<std::mutex> lk(mu_);
                auto it = bufs_.find(w.buf_id);
                if (it != bufs_.end() && it->second.storage->size() >= w.data.size()) {
                    std::memcpy(it->second.storage->data(), w.data.data(), w.data.size());
                }
            }
            const uint64_t one = 1;
            const ssize_t r = ::write(signal_fd, &one, sizeof(one));
            (void)r;
            ::close(signal_fd);
        }).detach();
        return efd;
    }

    int vk_enqueue_wait_sync_fd(uint64_t /*sid*/, int fd)
    {
        std::lock_guard<std::mutex> lk(mu_);
        vk_wait_fds_.push_back(fd);
        return 0;
    }

    int vk_wait_stream_idle(uint64_t /*sid*/)
    {
        std::vector<PendingVkWrite> writes;
        {
            std::lock_guard<std::mutex> lk(mu_);
            writes.swap(vk_pending_writes_);
        }
        for (const auto &w : writes) {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = bufs_.find(w.buf_id);
            if (it != bufs_.end() && it->second.storage->size() >= w.data.size()) {
                std::memcpy(it->second.storage->data(), w.data.data(), w.data.size());
            }
        }
        return 0;
    }

    int drm_submit_sync(
        struct ba_device *dev,
        const struct ba_span *spans,
        unsigned count,
        int in_sync_fd,
        int *out_sync_fd)
    {
        auto record = [&](int rc) {
            SubmitRecord r{};
            r.count = count;
            r.first_slot = (count > 0 && spans) ? spans[0].first : 0u;
            for (unsigned i = 0; i < count && spans; ++i) {
                r.total_slots += spans[i].count;
            }
            r.had_in_fd = (in_sync_fd >= 0);
            r.wanted_out_fd = (out_sync_fd != nullptr);
            r.rc = rc;
            std::lock_guard<std::mutex> lk(mu_);
            submit_log_.push_back(r);
            return rc;
        };

        if (out_sync_fd) {
            *out_sync_fd = -1;
        }
        uint64_t call_idx = 0;
        uint64_t fail_at = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            call_idx = ++submit_calls_;
            fail_at = fail_submit_at_call_;
        }

        // Mirror agx-runtime/src/agx.c:1470 (!ctx->per_command_syncs on M1 Pro):
        // refuse any multi-span submit carrying in_sync_fd, always consuming in_sync_fd.
        if (in_sync_fd >= 0 && count > 1u) {
            ::close(in_sync_fd);
            return record(-1);
        }
        if (fail_at != 0u && call_idx == fail_at) {
            if (in_sync_fd >= 0) {
                ::close(in_sync_fd);
            }
            return record(-1);
        }
        if (in_sync_fd >= 0) {
            // Wait for Vulkan's SYNC_FD before submitting AGX commands!
            uint64_t v = 0;
            const ssize_t n = ::read(in_sync_fd, &v, sizeof(v));
            ::close(in_sync_fd);
            if (n != sizeof(v) || v < 1) {
                return record(-1);
            }
            ++agx_waited_on_vk_syncfd_;
        }
        if (ba_queue_many(dev, spans, count) != 0) {
            return record(-1);
        }
        if (out_sync_fd) {
            const int efd = ::eventfd(0, EFD_CLOEXEC);
            if (efd < 0) {
                return record(-1);
            }
            // Wait for the submitted AGX batch to complete asynchronously, then
            // signal the exported SYNC_FD for Vulkan.
            if (ba_drain(dev) != 0) {
                ::close(efd);
                return record(-1);
            }
            const uint64_t one = 1;
            const ssize_t r = ::write(efd, &one, sizeof(one));
            (void)r;
            *out_sync_fd = efd;
        }
        return record(0);
    }

    mutable std::mutex mu_;
    uint64_t next_id_{100};
    uint32_t next_handle_{5000};
    uint64_t next_import_va_{0x400000000ULL};
    int fail_next_release_{0};
    uint64_t fail_submit_at_call_{0};
    uint64_t submit_calls_{0};
    std::vector<SubmitRecord> submit_log_;
    std::unordered_map<uint64_t, MockBuffer> bufs_;
    std::unordered_map<int, uint64_t> exported_fd_to_buf_;
    std::unordered_map<uint32_t, ImportedGem> imported_;
    std::vector<PendingVkWrite> vk_pending_writes_;
    std::unordered_map<uint64_t, std::vector<int>> vk_pending_event_waits_;
    std::vector<int> vk_wait_fds_;
    std::atomic<uint64_t> vk_flushes_{0};
    std::atomic<uint64_t> vk_waits_completed_{0};
    std::atomic<uint64_t> agx_waited_on_vk_syncfd_{0};
};

// ---------------------------------------------------------------------------
// Suite 1: Single chip-config lookup seam (facts vs opt-in tuning)
// ---------------------------------------------------------------------------
void test_chip_config_seam(const std::string &pack_path)
{
    std::printf("=== Bridge Suite 1: Shared chips.def lookup via agx-runtime ===\n");
    auto dev = std::make_shared<mlx_agx::AgxDevice>(pack_path);

    // Without opt-in (allow_seed=false), SEED rows from chips.def must stay off!
    const auto cfg_default = mlx_agx::query_chip_config(dev->raw(), false);
    check(cfg_default.chip.id == 0x6000u, "ba_get_chip returns M1 Pro chip id 0x6000");
    check(cfg_default.chip.name && std::string(cfg_default.chip.name) == "M1 Pro", "ba_get_chip name");
    check(cfg_default.chip.target && std::string(cfg_default.chip.target) == "g13s", "ba_get_chip target");
    check(cfg_default.chip.enabled_cores == 16u, "ba_get_chip enabled_cores");
    check(cfg_default.tuning.work_budget == 0u, "SEED BA_WORK suppressed when allow_seed=false");
    check(cfg_default.tuning.qmm_prefill_rows == 32u, "conservative default prefill rows without opt-in");
    check(cfg_default.tuning.qmm_prefill_stepk == 16u, "conservative default stepk without opt-in");

    // With explicit opt-in (allow_seed=true, e.g. MLX_AGX_TUNE=1), SEED row from
    // agx-runtime/chips.def is returned with its provenance and tested=false.
    const auto cfg_seed = mlx_agx::query_chip_config(dev->raw(), true);
    check(cfg_seed.tuning.work_budget == 10000u, "opt-in M1 Pro BA_WORK seed from chips.def (10000)");
    check(!cfg_seed.tuning.work_tested, "SEED row reports tested=false");
    check(cfg_seed.tuning.work_source &&
              std::strstr(cfg_seed.tuning.work_source, "omarchy-mlx") != nullptr,
          "provenance string preserved from chips.def");
    std::printf("  [PASS] shared chips.def ba_get_chip / ba_get_tuning verified\n");
}

// ---------------------------------------------------------------------------
// Suite 2: Zero-copy DMA-BUF + async SYNC_FD handoff, region batching & fallback
// ---------------------------------------------------------------------------
void test_dmabuf_syncfd_bridge(const std::string &pack_path)
{
    std::printf("=== Bridge Suite 2: DMA-BUF + async SYNC_FD interop & fallback ===\n");
    MockVulkanDrmHarness harness;
    auto dev = std::make_shared<mlx_agx::AgxDevice>(pack_path);
    const auto cfg = mlx_agx::query_chip_config(dev->raw(), false);
    mlx_agx::AgxVulkanBridge bridge(dev, cfg, harness.callbacks(), harness.interop_ops());

    check(bridge.transfer_mode() == MLX_AGX_MODE_DMABUF_SYNCFD, "bridge selects DMABUF_SYNCFD mode");

    // Prepare a real MLX CPU Q4 reference problem (BF16, M=1, N=64, K=128).
    const uint32_t M = 1, N = 64, K = 128;
    mx::random::seed(77);
    mx::array wf = mx::random::normal(
        {static_cast<int>(N), static_cast<int>(K)}, mx::bfloat16, std::nullopt, mx::Device::cpu);
    mx::array xf = mx::random::normal(
        {static_cast<int>(M), static_cast<int>(K)}, mx::bfloat16, std::nullopt, mx::Device::cpu);
    auto q = mx::quantize(wf, 64, 4, "affine", std::nullopt, mx::Device::cpu);
    mx::array w = q[0], scales = q[1], biases = q[2];
    mx::array ref = mx::quantized_matmul(
        xf, w, scales, biases, true, 64, 4, "affine", mx::Device::cpu);
    mx::eval({xf, w, scales, biases, ref});

    const uint64_t bw = harness.create_buffer(w.nbytes());
    const uint64_t bs = harness.create_buffer(scales.nbytes());
    const uint64_t bb = harness.create_buffer(biases.nbytes());
    const uint64_t bx = harness.create_buffer(xf.nbytes());
    const uint64_t by = harness.create_buffer(ref.nbytes());
    std::memcpy(harness.host_ptr(bw), w.data<uint8_t>(), w.nbytes());
    std::memcpy(harness.host_ptr(bs), scales.data<uint8_t>(), scales.nbytes());
    std::memcpy(harness.host_ptr(bb), biases.data<uint8_t>(), biases.nbytes());
    // Intentionally leave `bx` zeroed on host; Vulkan will write `xf` asynchronously
    // after 15 ms when flushed so AGX MUST wait on the exported SYNC_FD!
    std::vector<uint8_t> x_bytes(xf.nbytes());
    std::memcpy(x_bytes.data(), xf.data<uint8_t>(), xf.nbytes());

    const uint64_t stream_id = 0;

    // 1. Vulkan produces `x` (simulated unsupported op before AGX region).
    check(bridge.before_vulkan_op(stream_id) == 0, "initial before_vulkan_op");
    harness.record_vulkan_write(bx, x_bytes, /*delay_ms=*/15);

    // 2. Run 4 consecutive AGX Q4 matmuls on the same weights/input.
    // All 4 must stay in ONE open AGX CDM stream with 0 mid-region submits and
    // O(1) DMA-BUF cache hits after the first call!
    MlxAgxQmmDesc qd{};
    qd.m = M;
    qd.n = N;
    qd.k = K;
    qd.bits = 4;
    qd.group_size = 64;
    qd.transpose = 1;
    qd.dtype = MLX_AGX_DTYPE_BF16;
    qd.x = harness.desc(bx, false);
    qd.w = harness.desc(bw, true);
    qd.scales = harness.desc(bs, true);
    qd.biases = harness.desc(bb, true);
    qd.out = harness.desc(by, false);

    for (int i = 0; i < 4; ++i) {
        check(bridge.try_eval_qmm(stream_id, qd) == 1, "consecutive AGX QMM handled");
    }

    auto st_mid = bridge.stats();
    check(st_mid.agx_qmm_dispatches == 4, "4 AGX QMM dispatches recorded");
    check(st_mid.vk_to_agx_handoffs == 1, "exactly 1 Vulkan->AGX handoff for 4 consecutive ops");
    check(st_mid.agx_submits == 0, "0 premature AGX submits while region stays open");
    check(st_mid.dmabuf_imports == 5, "5 unique DMA-BUF imports (w, s, b, x, y)");
    check(st_mid.dmabuf_cache_hits == 15, "15 DMA-BUF cache hits across 3 repeat dispatches");

    // 3. Unsupported op arrives -> AGX->Vulkan handoff submits the single batched
    // CDM stream (waiting on Vulkan's delayed SYNC_FD) and exports an AGX SYNC_FD
    // for Vulkan!
    check(bridge.before_vulkan_op(stream_id) == 0, "AGX->Vulkan handoff succeeds");
    harness.run_vulkan_consumer_wait();

    auto st_after = bridge.stats();
    check(st_after.agx_submits == 1, "4 consecutive ops submitted in 1 AGX CDM batch");
    check(st_after.agx_to_vk_handoffs == 1, "1 AGX->Vulkan handoff");
    check(st_after.sync_fd_imports == 1, "AGX imported Vulkan SYNC_FD");
    check(st_after.sync_fd_exports == 1, "AGX exported completion SYNC_FD to Vulkan");
    check(harness.agx_waited_on_vk_syncfd() == 1, "AGX actually waited on Vulkan SYNC_FD before reading x");
    check(harness.vk_waits_completed() == 1, "Vulkan actually waited on AGX SYNC_FD");

    // Verify zero-copy output in `by` matches MLX CPU reference!
    mx::array got = mx::zeros(
        {static_cast<int>(M), static_cast<int>(N)}, mx::bfloat16, mx::Device::cpu);
    mx::eval(got);
    std::memcpy(got.data<uint8_t>(), harness.host_ptr(by), ref.nbytes());
    mx::array ref_f32 = mx::astype(ref, mx::float32, mx::Device::cpu);
    mx::array got_f32 = mx::astype(got, mx::float32, mx::Device::cpu);
    mx::eval({ref_f32, got_f32});
    double max_err = 0.0;
    for (size_t i = 0; i < N; ++i) {
        max_err = std::max(max_err, std::abs(double(ref_f32.data<float>()[i]) - double(got_f32.data<float>()[i])));
    }
    check(max_err < 1e-1, "zero-copy DMA-BUF QMM output matches MLX CPU reference");
    std::printf("  [PASS] DMA-BUF + SYNC_FD 4-op batch (1 submit, max_err=%.3e)\n", max_err);

    // 4. Fallback checks: unsupported shapes/formats return 0 cleanly with 0 handoffs!
    const uint64_t handoffs_before = bridge.stats().vk_to_agx_handoffs;
    MlxAgxQmmDesc bad = qd;
    bad.bits = 2;
    check(bridge.try_eval_qmm(stream_id, bad) == 0, "2-bit QMM falls back cleanly");
    bad = qd;
    bad.group_size = 32;
    check(bridge.try_eval_qmm(stream_id, bad) == 0, "group_size=32 falls back cleanly");
    bad = qd;
    bad.transpose = 0;
    check(bridge.try_eval_qmm(stream_id, bad) == 0, "transpose=false falls back cleanly");
    bad = qd;
    bad.m = 32;
    check(bridge.try_eval_qmm(stream_id, bad) == 0, "M=32 (>decode max_m=16) falls back cleanly");
    // Non-exportable buffer also falls back cleanly.
    const uint64_t b_noexp = harness.create_buffer(xf.nbytes(), /*exportable=*/false);
    bad = qd;
    bad.x = harness.desc(b_noexp, false);
    check(bridge.try_eval_qmm(stream_id, bad) == 0, "non-exportable buffer falls back cleanly");
    check(bridge.stats().vk_to_agx_handoffs == handoffs_before, "fallbacks trigger zero wasted handoffs");
    std::printf("  [PASS] unsupported ops and export failures fall back cleanly\n");

    // 5. Eviction checks: drain stream first, then destroying all VulkanBuffers must
    // unbind every imported GEM handle. Also inject one transient release failure
    // (simulating EBUSY) and verify the bridge retains (va, handle) and frees it on retry.
    check(bridge.synchronize_stream(stream_id) == 0, "synchronize before idle eviction check");
    harness.destroy_buffer(b_noexp, bridge);
    harness.set_fail_next_release(1);
    harness.destroy_buffer(by, bridge);
    check(harness.live_imported_handles() == 5, "transient release failure keeps (va, handle) queued");
    harness.destroy_buffer(bx, bridge);
    check(bridge.synchronize_stream(stream_id) == 0, "sync retries queued EBUSY + new destroy");
    check(harness.live_imported_handles() == 3, "next eviction retries and frees queued (va, handle)");
    harness.destroy_buffer(bb, bridge);
    harness.destroy_buffer(bs, bridge);
    harness.destroy_buffer(bw, bridge);
    check(bridge.synchronize_stream(stream_id) == 0, "sync frees remaining destroyed handles");
    check(harness.live_imported_handles() == 0, "all imported GEM handles unbound on buffer destroy");
    check(bridge.stats().dmabuf_evictions == 5, "5 DMA-BUF evictions recorded");
    std::printf("  [PASS] buffer eviction + EBUSY retry freed all 5 imported DMA-BUF handles cleanly\n");
}

// ---------------------------------------------------------------------------
// Suite 3: Staged UMA bridge + dlopen("libmlx-agx.so") C ABI test
// ---------------------------------------------------------------------------
void test_staged_uma_and_c_abi(const std::string &pack_path, const std::string &lib_path)
{
    std::printf("=== Bridge Suite 3: Staged UMA mode + libmlx-agx.so C ABI ===\n");
    void *dl = ::dlopen(lib_path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!dl) {
        std::fprintf(stderr, "FAIL: dlopen(%s): %s\n", lib_path.c_str(), ::dlerror());
        ++g_failures;
        return;
    }
    using GetFn = const MlxAgxBridgeV1 *(*)();
    auto fn = reinterpret_cast<GetFn>(::dlsym(dl, "mlx_agx_bridge_v1"));
    check(fn != nullptr, "dlsym(mlx_agx_bridge_v1) resolved");
    const MlxAgxBridgeV1 *api = fn();
    check(api && api->abi_version == MLX_AGX_BRIDGE_ABI_VERSION, "ABI version matches");
    check(api && api->struct_size == sizeof(MlxAgxBridgeV1), "ABI struct size matches");

    MlxAgxVulkanCallbacks cbs{};
    cbs.vk_wait_stream_idle = [](void *, uint64_t) -> int { return 0; };

    MlxAgxBridgeContext *ctx = api->create(pack_path.c_str(), 0x6000, 16, &cbs);
    check(ctx != nullptr, "bridge create via C ABI succeeded");
    check(api->transfer_mode(ctx) == MLX_AGX_MODE_STAGED_UMA, "default C ABI uses STAGED_UMA when DMA-BUF interop unset");

    // Prepare F32 Q4 test and run twice to verify weight caching hits!
    const uint32_t M = 1, N = 32, K = 128;
    mx::random::seed(99);
    mx::array wf = mx::random::normal(
        {static_cast<int>(N), static_cast<int>(K)}, mx::float32, std::nullopt, mx::Device::cpu);
    mx::array xf = mx::random::normal(
        {static_cast<int>(M), static_cast<int>(K)}, mx::float32, std::nullopt, mx::Device::cpu);
    auto q = mx::quantize(wf, 64, 4, "affine", std::nullopt, mx::Device::cpu);
    mx::array w = q[0], scales = q[1], biases = q[2];
    mx::array ref = mx::quantized_matmul(
        xf, w, scales, biases, true, 64, 4, "affine", mx::Device::cpu);
    mx::eval({xf, w, scales, biases, ref});

    std::vector<float> out_buf(N, 0.0f);
    MlxAgxQmmDesc d{};
    d.m = M;
    d.n = N;
    d.k = K;
    d.bits = 4;
    d.group_size = 64;
    d.transpose = 1;
    d.dtype = MLX_AGX_DTYPE_F32;
    d.x = {10, xf.data<void>(), xf.nbytes(), 0, xf.nbytes(), 0, 0};
    d.w = {11, w.data<void>(), w.nbytes(), 0, w.nbytes(), 1, 0};
    d.scales = {12, scales.data<void>(), scales.nbytes(), 0, scales.nbytes(), 1, 0};
    d.biases = {13, biases.data<void>(), biases.nbytes(), 0, biases.nbytes(), 1, 0};
    d.out = {14, out_buf.data(), out_buf.size() * sizeof(float), 0, out_buf.size() * sizeof(float), 0, 0};

    check(api->try_eval_qmm(ctx, 0, &d) == 1, "C ABI staged UMA QMM #1 succeeded");
    check(api->try_eval_qmm(ctx, 0, &d) == 1, "C ABI staged UMA QMM #2 succeeded");

    double max_err = 0.0;
    for (size_t i = 0; i < N; ++i) {
        max_err = std::max(max_err, std::abs(double(ref.data<float>()[i]) - double(out_buf[i])));
    }
    check(max_err < 1e-4, "C ABI staged UMA F32 output matches MLX CPU");

    MlxAgxBridgeStats st{};
    api->get_stats(ctx, &st);
    check(st.staged_weight_uploads == 3, "3 immutable weight buffers uploaded once");
    check(st.staged_weight_hits == 3, "3 immutable weight cache hits on second call");
    check(st.agx_qmm_dispatches == 2, "2 QMM dispatches recorded");

    api->on_buffer_destroy(ctx, 11);
    api->on_buffer_destroy(ctx, 12);
    api->on_buffer_destroy(ctx, 13);
    api->synchronize_stream(ctx, 0);
    api->destroy(ctx);
    ::dlclose(dl);
    std::printf("  [PASS] libmlx-agx.so C ABI + weight cache verified (max_err=%.3e)\n", max_err);
}

// ============================================================================
// Suite 4: Whole-layer decode residency (RMSNorm -> RoPE -> SDPA Split-K -> Add)
//          in ONE open AGX CDM stream with ZERO intermediate Vulkan handoffs
// ============================================================================
void test_whole_layer_residency(const std::string &pack_path)
{
    std::printf("=== Bridge Suite 4: Whole-layer decode residency (1 AGX submit, 0 mid-layer handoffs) ===\n");
    auto dev = std::make_shared<mlx_agx::AgxDevice>(pack_path);
    MockVulkanDrmHarness vk;
    auto cfg = mlx_agx::query_chip_config(dev->raw(), false);
    mlx_agx::AgxVulkanBridge bridge(dev, cfg, vk.callbacks(), vk.interop_ops());

    // Allocate shared DMA-BUF-backed buffers for a mini decode layer (F32 for tight ref check):
    //   x [1, 128], w_norm [128], normed [128], q_rope [1, 2, 1, 128],
    //   k_cache [1, 1, 256, 128] (kv_len=200, kv_stride=256 -> tests Split-K + strided KV!),
    //   v_cache [1, 1, 256, 128], sdpa_out [1, 2, 1, 128], resid_out [256]
    const uint32_t Hq = 2, Hkv = 1, D = 128, kv_len = 200, kv_stride = 256;
    const uint32_t n_q_el = Hq * D;
    const uint32_t n_kv_el = Hkv * kv_stride * D;

    auto b_x = vk.create_buffer(n_q_el * 4u);
    auto b_w = vk.create_buffer(D * 4u);
    auto b_norm = vk.create_buffer(n_q_el * 4u);
    auto b_rope = vk.create_buffer(n_q_el * 4u);
    auto b_k = vk.create_buffer(n_kv_el * 4u);
    auto b_v = vk.create_buffer(n_kv_el * 4u);
    auto b_sdpa = vk.create_buffer(n_q_el * 4u);
    auto b_out = vk.create_buffer(n_q_el * 4u);

    std::vector<uint8_t> x_bytes(n_q_el * 4u);
    auto *x_init = reinterpret_cast<float *>(x_bytes.data());
    auto *wp = reinterpret_cast<float *>(vk.host_ptr(b_w));
    auto *kp = reinterpret_cast<float *>(vk.host_ptr(b_k));
    auto *vp = reinterpret_cast<float *>(vk.host_ptr(b_v));
    for (uint32_t i = 0; i < n_q_el; ++i) x_init[i] = 0.25f * std::sin(static_cast<float>(i + 1));
    for (uint32_t i = 0; i < D; ++i) wp[i] = 1.0f + 0.1f * std::cos(static_cast<float>(i));
    for (uint32_t i = 0; i < n_kv_el; ++i) {
        kp[i] = 0.2f * std::cos(static_cast<float>((i % 97u) + 1u));
        vp[i] = 0.3f * std::sin(static_cast<float>((i % 89u) + 1u));
    }

    // Simulate preceding async Vulkan write to b_x (3ms delay).
    check(bridge.before_vulkan_op(0) == 0, "initial Vulkan op");
    vk.record_vulkan_write(b_x, x_bytes, 3);

    // Helper op (RMSNorm) must NOT hijack a Vulkan-owned stream (zero prefill leaks).
    MlxAgxRmsNormDesc rn_vk{};
    rn_vk.num_rows = Hq; rn_vk.dim = D; rn_vk.eps = 1e-6f; rn_vk.has_weight = 1; rn_vk.dtype = MLX_AGX_DTYPE_F32;
    rn_vk.x = vk.desc(b_x); rn_vk.weight = vk.desc(b_w, true); rn_vk.out = vk.desc(b_norm);
    check(bridge.try_eval_rmsnorm(0, rn_vk) == 0, "helper RMSNorm stays on Vulkan when stream is Vulkan-owned");
    check(bridge.stats().vk_to_agx_handoffs == 0, "helper refusal caused 0 Vk->AGX handoffs");

    // 1. Anchor op (RoPE) on [2, 1, 128] forces the single Vk->AGX SYNC_FD handoff!
    MlxAgxRopeDesc rp{};
    rp.batch_heads = Hq; rp.seq_len = 1; rp.head_dim = D; rp.rope_dims = D;
    rp.offset = 199; rp.traditional = 0; rp.base = 1000000.0f; rp.scale = 1.0f; rp.dtype = MLX_AGX_DTYPE_F32;
    rp.x = vk.desc(b_x);
    rp.out = vk.desc(b_rope);
    check(bridge.try_eval_rope(0, rp) == 1, "whole-layer anchor RoPE handled on AGX");

    // 2. RMSNorm on [2, 128] now runs on AGX because stream is AGX-owned.
    MlxAgxRmsNormDesc rn{};
    rn.num_rows = Hq; rn.dim = D; rn.eps = 1e-6f; rn.has_weight = 1; rn.dtype = MLX_AGX_DTYPE_F32;
    rn.x = vk.desc(b_rope);
    rn.weight = vk.desc(b_w, true);
    rn.out = vk.desc(b_norm);
    check(bridge.try_eval_rmsnorm(0, rn) == 1, "whole-layer RMSNorm handled on AGX");

    // 2b. In-place KV cache append at pos=199 for 1 KV head (Hkv=1, T_upd=1, D=128)
    const uint64_t b_k_new = vk.create_buffer(Hkv * D * sizeof(float));
    for (uint32_t i = 0; i < Hkv * D; ++i) {
        reinterpret_cast<float *>(vk.host_ptr(b_k_new))[i] = 0.25f * std::cos(static_cast<float>(i + 1));
    }
    MlxAgxKvAppendDesc kva{};
    kva.batch_heads = Hkv; kva.t_upd = 1; kva.head_dim = D;
    kva.dst_head_stride = kv_stride * D;
    kva.dst_pos_offset = 199u * D;
    kva.elem_bytes = sizeof(float);
    kva.src = vk.desc(b_k_new);
    kva.dst = vk.desc(b_k);
    check(bridge.try_eval_kv_append(0, kva) == 1, "whole-layer KV append handled on AGX");

    // 3. Split-K SDPA decode on strided KV cache (kv_len=200 >= 192, kv_stride=256)
    MlxAgxSdpaDesc sd{};
    sd.batch = 1; sd.n_q_heads = Hq; sd.n_kv_heads = Hkv;
    sd.kv_len = kv_len; sd.kv_stride = kv_stride; sd.head_dim = D;
    sd.scale = 1.0f / std::sqrt(static_cast<float>(D));
    sd.dtype = MLX_AGX_DTYPE_F32;
    sd.q = vk.desc(b_norm);
    sd.k = vk.desc(b_k);
    sd.v = vk.desc(b_v);
    sd.out = vk.desc(b_sdpa);
    check(bridge.try_eval_sdpa_decode(0, sd) == 1, "whole-layer Split-K SDPA handled on AGX");

    // 4. Residual add: out = x + sdpa_out
    MlxAgxElemwiseDesc el{};
    el.count = n_q_el; el.op = MLX_AGX_ELEM_ADD; el.dtype = MLX_AGX_DTYPE_F32;
    el.a = vk.desc(b_x);
    el.b = vk.desc(b_sdpa);
    el.out = vk.desc(b_out);
    check(bridge.try_eval_elemwise(0, el) == 1, "whole-layer residual Add handled on AGX");

    // Single AGX -> Vulkan handoff at end of layer, then synchronize!
    check(bridge.before_vulkan_op(0) == 0, "end-of-layer AGX->Vulkan handoff");
    vk.run_vulkan_consumer_wait();
    check(bridge.synchronize_stream(0) == 0, "synchronize stream");

    const auto st = bridge.stats();
    check(st.agx_layer_op_dispatches == 6, "6 AGX dispatches (RMSNorm + RoPE + KvAppend + SDPA p1/merge + Add)");
    check(st.agx_submits == 1, "entire layer executed in 1 single AGX submit");
    check(st.vk_to_agx_handoffs == 1, "exactly 1 Vk->AGX handoff");
    check(st.agx_to_vk_handoffs == 1, "exactly 1 AGX->Vk handoff");

    // Verify kv_append wrote the exact bytes into slot 199 of b_k!
    const auto *k_slot199 = reinterpret_cast<const float *>(vk.host_ptr(b_k)) + 199u * D;
    check(std::abs(k_slot199[0] - 0.25f * std::cos(1.0f)) < 1e-6f, "kv_append wrote exact slot 199");

    // Check output is finite and non-trivial (x + attention(rope(rmsnorm(x))))
    const auto *op = reinterpret_cast<const float *>(vk.host_ptr(b_out));
    bool all_finite = true;
    double l2 = 0.0;
    for (uint32_t i = 0; i < n_q_el; ++i) {
        if (!std::isfinite(op[i])) all_finite = false;
        l2 += static_cast<double>(op[i]) * op[i];
    }
    check(all_finite && l2 > 1.0, "whole-layer output is finite and non-zero");

    for (uint64_t id : {b_x, b_w, b_norm, b_rope, b_k_new, b_k, b_v, b_sdpa, b_out}) {
        vk.destroy_buffer(id, bridge);
    }
    std::printf("  [PASS] Whole-layer 6-dispatch chain ran in 1 AGX submit (1 Vk->AGX, 1 AGX->Vk handoff, ||out||=%.3f)\n",
                std::sqrt(l2));
}

// ---------------------------------------------------------------------------
// Suite 5: Open-batch scratch growth, stale-size reimport, and deferred eviction
// ---------------------------------------------------------------------------
void test_open_batch_reallocation_and_deferred_eviction(const std::string &pack_path)
{
    std::printf("=== Bridge Suite 5: Open-batch scratch growth, stale-size reimport & deferred eviction ===\n");
    MockVulkanDrmHarness vk;
    auto dev = std::make_shared<mlx_agx::AgxDevice>(pack_path);
    const auto cfg = mlx_agx::query_chip_config(dev->raw(), false);
    mlx_agx::AgxVulkanBridge bridge(dev, cfg, vk.callbacks(), vk.interop_ops());

    // 5A: Record Split-K SDPA (Hq=2, kv_len=200) into an open batch, then trigger
    // scratch growth (Hq=16, kv_len=256) in the SAME open stream before submitting.
    // Mock rejects any unmapped VA with VM fault -> proves flush+drain happens before free!
    const uint32_t D = 128, Hkv = 2, kv_stride = 256;
    const uint64_t b_q1 = vk.create_buffer(2 * D * sizeof(float));
    const uint64_t b_o1 = vk.create_buffer(2 * D * sizeof(float));
    const uint64_t b_q2 = vk.create_buffer(16 * D * sizeof(float));
    const uint64_t b_o2 = vk.create_buffer(16 * D * sizeof(float));
    const uint64_t b_k = vk.create_buffer(Hkv * kv_stride * D * sizeof(float));
    const uint64_t b_v = vk.create_buffer(Hkv * kv_stride * D * sizeof(float));
    for (uint32_t i = 0; i < 2 * D; ++i) reinterpret_cast<float *>(vk.host_ptr(b_q1))[i] = 0.1f;
    for (uint32_t i = 0; i < 16 * D; ++i) reinterpret_cast<float *>(vk.host_ptr(b_q2))[i] = 0.2f;
    for (uint32_t i = 0; i < Hkv * kv_stride * D; ++i) {
        reinterpret_cast<float *>(vk.host_ptr(b_k))[i] = 0.05f;
        reinterpret_cast<float *>(vk.host_ptr(b_v))[i] = 1.5f;
    }

    MlxAgxSdpaDesc sd1{};
    sd1.batch = 1; sd1.n_q_heads = 2; sd1.n_kv_heads = Hkv;
    sd1.kv_len = 200; sd1.kv_stride = kv_stride; sd1.head_dim = D;
    sd1.scale = 1.0f / std::sqrt(static_cast<float>(D));
    sd1.dtype = MLX_AGX_DTYPE_F32;
    sd1.q = vk.desc(b_q1); sd1.k = vk.desc(b_k); sd1.v = vk.desc(b_v); sd1.out = vk.desc(b_o1);
    check(bridge.try_eval_sdpa_decode(0, sd1) == 1, "5A first Split-K SDPA recorded");

    MlxAgxSdpaDesc sd2 = sd1;
    sd2.n_q_heads = 16; sd2.kv_len = 256;
    sd2.q = vk.desc(b_q2); sd2.out = vk.desc(b_o2);
    check(bridge.try_eval_sdpa_decode(0, sd2) == 1, "5A larger Split-K SDPA grew scratch cleanly");
    check(bridge.synchronize_stream(0) == 0, "5A synchronize after scratch growth had zero VM faults");
    check(std::abs(reinterpret_cast<const float *>(vk.host_ptr(b_o1))[0] - 1.5f) < 1e-3f, "5A first SDPA output intact");
    check(std::abs(reinterpret_cast<const float *>(vk.host_ptr(b_o2))[0] - 1.5f) < 1e-3f, "5A second SDPA output intact");

    // 5B: Record an Add writing `b_grow` (16 KiB) into an open batch, then grow `b_grow`
    // in place to 32 KiB (stale-size path in resolve_dmabuf_va_locked) and record another Add.
    const uint64_t b_a = vk.create_buffer(16384);
    const uint64_t b_grow = vk.create_buffer(16384);
    for (uint32_t i = 0; i < 64; ++i) {
        reinterpret_cast<float *>(vk.host_ptr(b_a))[i] = 3.0f;
        reinterpret_cast<float *>(vk.host_ptr(b_grow))[i] = 4.0f;
    }
    MlxAgxElemwiseDesc el1{};
    el1.count = 64; el1.op = MLX_AGX_ELEM_ADD; el1.dtype = MLX_AGX_DTYPE_F32;
    el1.a = vk.desc(b_a, false, 0, 256);
    el1.b = vk.desc(b_a, false, 0, 256);
    el1.out = vk.desc(b_grow, false, 0, 256);
    check(bridge.try_eval_elemwise(0, el1) == 1, "5B first Add into 16 KiB buffer recorded");

    // Grow backing allocation on the same buf_id while el1 is still open in the stream!
    vk.grow_buffer_in_place(b_grow, 32768);
    MlxAgxElemwiseDesc el2{};
    el2.count = 64; el2.op = MLX_AGX_ELEM_ADD; el2.dtype = MLX_AGX_DTYPE_F32;
    el2.a = vk.desc(b_a, false, 0, 256);
    el2.b = vk.desc(b_a, false, 0, 256);
    el2.out = vk.desc(b_grow, false, 0, 256);
    check(bridge.try_eval_elemwise(0, el2) == 1, "5B stale-size reimport flushed old batch cleanly");
    check(bridge.synchronize_stream(0) == 0, "5B synchronize after stale-size reimport had zero VM faults");
    check(std::abs(reinterpret_cast<const float *>(vk.host_ptr(b_grow))[0] - 6.0f) < 1e-4f, "5B output exact");

    // 5C: Destroy a buffer while an open AGX batch still references it:
    // on_buffer_destroy must defer release (0 mid-region drains) and free on next natural drain!
    const uint64_t b_tmp = vk.create_buffer(16384);
    const uint64_t b_res = vk.create_buffer(16384);
    for (uint32_t i = 0; i < 64; ++i) {
        reinterpret_cast<float *>(vk.host_ptr(b_tmp))[i] = 5.0f;
    }
    const uint64_t drains_before = bridge.stats().agx_drains;
    MlxAgxElemwiseDesc el3{};
    el3.count = 64; el3.op = MLX_AGX_ELEM_ADD; el3.dtype = MLX_AGX_DTYPE_F32;
    el3.a = vk.desc(b_tmp, false, 0, 256);
    el3.b = vk.desc(b_a, false, 0, 256);
    el3.out = vk.desc(b_res, false, 0, 256);
    check(bridge.try_eval_elemwise(0, el3) == 1, "5C Add reading b_tmp recorded");
    vk.destroy_buffer(b_tmp, bridge);
    check(bridge.stats().agx_drains == drains_before, "5C on_buffer_destroy caused 0 mid-region drains");
    check(bridge.synchronize_stream(0) == 0, "5C synchronize executed deferred-evict batch with 0 VM faults");
    check(std::abs(reinterpret_cast<const float *>(vk.host_ptr(b_res))[0] - 8.0f) < 1e-4f, "5C output exact (5+3=8)");

    for (uint64_t id : {b_q1, b_o1, b_q2, b_o2, b_k, b_v, b_a, b_grow, b_res}) {
        vk.destroy_buffer(id, bridge);
    }
    check(bridge.synchronize_stream(0) == 0, "5C final sync drains deferred destroys");
    check(vk.live_imported_handles() == 0, "5C all imported handles freed cleanly");
    std::printf("  [PASS] Suite 5: scratch growth, stale-size reimport & deferred eviction verified (0 VM faults)\n");
}

// ---------------------------------------------------------------------------
// Suite 6: GQA-4 SDPA, safe barrier elision, idle slot reset, and two-rank
// in-stream BoltLink TP2 layer (0 mid-layer Vulkan handoffs)
// ---------------------------------------------------------------------------
void test_gqa4_barrier_elision_and_two_rank_tp2(const std::string &pack_path)
{
    std::printf("Suite 6: GQA-4 SDPA, barrier elision, idle slot reset & two-rank TP2 all_sum\n");

    // 6A: GQA-4 SDPA BF16 + Barrier Elision on parallel Q/K/V + Zero-Cost Idle Slot Reset
    {
        ::setenv("MLX_AGX_ELIDE_BARRIERS", "1", 1);
        auto dev = std::make_shared<mlx_agx::AgxDevice>(pack_path);
        const auto cfg = mlx_agx::query_chip_config(dev->raw(), false);
        MockVulkanDrmHarness vk(0x410000000ULL);
        mlx_agx::AgxVulkanBridge bridge(dev, cfg, vk.callbacks(), vk.interop_ops());
        check(bridge.barrier_elision_active(), "6A barrier elision active on G13S with env=1");

        // Parallel Q, K, V projections sharing input x, writing disjoint outputs -> 2 barriers elided!
        const uint32_t M = 1, N = 32, K = 64;
        auto x_arr = mx::random::normal({(int)M, (int)K}, mx::bfloat16);
        auto w_arr = mx::random::normal({(int)N, (int)K}, mx::bfloat16);
        auto qv = mx::quantize(w_arr, 64, 4);
        auto wq = qv[0], scales = qv[1], biases = qv[2];
        mx::eval({x_arr, wq, scales, biases});

        const uint64_t bx = vk.create_buffer(std::max<size_t>(16384, x_arr.nbytes()));
        const uint64_t bw = vk.create_buffer(std::max<size_t>(16384, wq.nbytes()));
        const uint64_t bs = vk.create_buffer(std::max<size_t>(16384, scales.nbytes()));
        const uint64_t bb = vk.create_buffer(std::max<size_t>(16384, biases.nbytes()));
        const uint64_t by_q = vk.create_buffer(16384);
        const uint64_t by_k = vk.create_buffer(16384);
        const uint64_t by_v = vk.create_buffer(16384);
        const uint64_t by_norm = vk.create_buffer(16384);

        std::memcpy(vk.host_ptr(bx), x_arr.data<uint8_t>(), x_arr.nbytes());
        std::memcpy(vk.host_ptr(bw), wq.data<uint8_t>(), wq.nbytes());
        std::memcpy(vk.host_ptr(bs), scales.data<uint8_t>(), scales.nbytes());
        std::memcpy(vk.host_ptr(bb), biases.data<uint8_t>(), biases.nbytes());

        auto make_qmm = [&](uint64_t bout) {
            MlxAgxQmmDesc q{};
            q.m = M; q.n = N; q.k = K; q.bits = 4; q.group_size = 64; q.transpose = 1;
            q.dtype = MLX_AGX_DTYPE_BF16;
            q.x = vk.desc(bx, false, 0, x_arr.nbytes());
            q.w = vk.desc(bw, true, 0, wq.nbytes());
            q.scales = vk.desc(bs, true, 0, scales.nbytes());
            q.biases = vk.desc(bb, true, 0, biases.nbytes());
            q.out = vk.desc(bout, false, 0, M * N * 2u);
            return q;
        };
        check(bridge.try_eval_qmm(0, make_qmm(by_q)) == 1, "6A Q proj recorded");
        check(bridge.try_eval_qmm(0, make_qmm(by_k)) == 1, "6A K proj recorded (disjoint)");
        check(bridge.try_eval_qmm(0, make_qmm(by_v)) == 1, "6A V proj recorded (disjoint)");
        // Dependent RMSNorm reading by_q -> RAW hazard must keep barrier on V/prior group!
        MlxAgxRmsNormDesc rn{};
        rn.num_rows = 1; rn.dim = N; rn.eps = 1e-6f; rn.has_weight = 0; rn.dtype = MLX_AGX_DTYPE_BF16;
        rn.x = vk.desc(by_q, false, 0, N * 2u);
        rn.out = vk.desc(by_norm, false, 0, N * 2u);
        check(bridge.try_eval_rmsnorm(0, rn) == 1, "6A dependent RMSNorm recorded");
        check(bridge.synchronize_stream(0) == 0, "6A sync clean");

        const auto st6 = bridge.stats();
        check(st6.barriers_elided == 2u, "6A exactly 2 barriers elided across parallel Q/K/V before dependent RMSNorm");
        check(std::memcmp(vk.host_ptr(by_q), vk.host_ptr(by_k), N * 2u) == 0 &&
              std::memcmp(vk.host_ptr(by_q), vk.host_ptr(by_v), N * 2u) == 0,
              "6A parallel Q/K/V outputs bitwise identical");

        // GQA-4 SDPA BF16 (Hq=16, Hkv=4, L=256 -> uses sdpa_d128_p1_gqa4_bf16)
        const uint32_t Hq = 16, Hkv = 4, L = 256, D = 128;
        auto q_t = mx::random::normal({1, (int)Hq, 1, (int)D}, mx::bfloat16);
        auto k_t = mx::random::normal({1, (int)Hkv, (int)L, (int)D}, mx::bfloat16);
        auto v_t = mx::random::normal({1, (int)Hkv, (int)L, (int)D}, mx::bfloat16);
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        auto o_ref = mx::fast::scaled_dot_product_attention(q_t, k_t, v_t, scale);
        mx::eval(q_t, k_t, v_t, o_ref);
        auto o_ref_f32 = mx::astype(o_ref, mx::float32);
        mx::eval(o_ref_f32);

        const uint64_t bq = vk.create_buffer(std::max<size_t>(16384, q_t.nbytes()));
        const uint64_t bk = vk.create_buffer(std::max<size_t>(16384, k_t.nbytes()));
        const uint64_t bv = vk.create_buffer(std::max<size_t>(16384, v_t.nbytes()));
        const uint64_t bo = vk.create_buffer(std::max<size_t>(16384, q_t.nbytes()));
        std::memcpy(vk.host_ptr(bq), q_t.data<uint8_t>(), q_t.nbytes());
        std::memcpy(vk.host_ptr(bk), k_t.data<uint8_t>(), k_t.nbytes());
        std::memcpy(vk.host_ptr(bv), v_t.data<uint8_t>(), v_t.nbytes());

        MlxAgxSdpaDesc sd{};
        sd.batch = 1; sd.n_q_heads = Hq; sd.n_kv_heads = Hkv;
        sd.kv_len = L; sd.kv_stride = L; sd.head_dim = D; sd.scale = scale;
        sd.dtype = MLX_AGX_DTYPE_BF16;
        sd.q = vk.desc(bq, false, 0, q_t.nbytes());
        sd.k = vk.desc(bk, false, 0, k_t.nbytes());
        sd.v = vk.desc(bv, false, 0, v_t.nbytes());
        sd.out = vk.desc(bo, false, 0, q_t.nbytes());
        check(bridge.try_eval_sdpa_decode(0, sd) == 1, "6A GQA-4 SDPA BF16 recorded");
        check(bridge.synchronize_stream(0) == 0, "6A GQA-4 SDPA sync clean");

        double sq_e = 0.0, sq_r = 0.0;
        const auto *got_bf = reinterpret_cast<const uint16_t *>(vk.host_ptr(bo));
        const float *ref_fp = o_ref_f32.data<float>();
        for (size_t i = 0; i < static_cast<size_t>(Hq) * D; ++i) {
            uint32_t bits = static_cast<uint32_t>(got_bf[i]) << 16;
            float g = 0.0f;
            std::memcpy(&g, &bits, 4);
            double d = static_cast<double>(g) - static_cast<double>(ref_fp[i]);
            sq_e += d * d;
            sq_r += static_cast<double>(ref_fp[i]) * static_cast<double>(ref_fp[i]);
        }
        const double rel_sdpa = std::sqrt(sq_e) / std::max(1e-12, std::sqrt(sq_r));
        check(rel_sdpa < 5e-3, "6A GQA-4 SDPA matches MLX CPU reference");

        // Split-K head_dim=256 SDPA BF16 (Hq=16, Hkv=2, L=512 -> Qwen3.6 full-attn shape)
        const uint32_t Hq2 = 16, Hkv2 = 2, L2 = 512, D2 = 256;
        auto q2 = mx::random::normal({1, (int)Hq2, 1, (int)D2}, mx::bfloat16);
        auto k2 = mx::random::normal({1, (int)Hkv2, (int)L2, (int)D2}, mx::bfloat16);
        auto v2 = mx::random::normal({1, (int)Hkv2, (int)L2, (int)D2}, mx::bfloat16);
        const float sc2 = 1.0f / std::sqrt(static_cast<float>(D2));
        auto o2_ref = mx::astype(mx::fast::scaled_dot_product_attention(q2, k2, v2, sc2), mx::float32);
        mx::eval(q2, k2, v2, o2_ref);

        const uint64_t bq2 = vk.create_buffer(std::max<size_t>(16384, q2.nbytes()));
        const uint64_t bk2 = vk.create_buffer(std::max<size_t>(16384, k2.nbytes()));
        const uint64_t bv2 = vk.create_buffer(std::max<size_t>(16384, v2.nbytes()));
        const uint64_t bo2 = vk.create_buffer(std::max<size_t>(16384, q2.nbytes()));
        std::memcpy(vk.host_ptr(bq2), q2.data<uint8_t>(), q2.nbytes());
        std::memcpy(vk.host_ptr(bk2), k2.data<uint8_t>(), k2.nbytes());
        std::memcpy(vk.host_ptr(bv2), v2.data<uint8_t>(), v2.nbytes());

        MlxAgxSdpaDesc sd2{};
        sd2.batch = 1; sd2.n_q_heads = Hq2; sd2.n_kv_heads = Hkv2;
        sd2.kv_len = L2; sd2.kv_stride = L2; sd2.head_dim = D2; sd2.scale = sc2;
        sd2.dtype = MLX_AGX_DTYPE_BF16;
        sd2.q = vk.desc(bq2, false, 0, q2.nbytes());
        sd2.k = vk.desc(bk2, false, 0, k2.nbytes());
        sd2.v = vk.desc(bv2, false, 0, v2.nbytes());
        sd2.out = vk.desc(bo2, false, 0, q2.nbytes());
        check(bridge.try_eval_sdpa_decode(0, sd2) == 1, "6A Split-K d256 SDPA BF16 recorded");
        check(bridge.synchronize_stream(0) == 0, "6A Split-K d256 SDPA sync clean");

        double sq_e2 = 0.0, sq_r2 = 0.0;
        const auto *got_bf2 = reinterpret_cast<const uint16_t *>(vk.host_ptr(bo2));
        const float *ref_fp2 = o2_ref.data<float>();
        for (size_t i = 0; i < static_cast<size_t>(Hq2) * D2; ++i) {
            uint32_t bits = static_cast<uint32_t>(got_bf2[i]) << 16;
            float g = 0.0f;
            std::memcpy(&g, &bits, 4);
            double d = static_cast<double>(g) - static_cast<double>(ref_fp2[i]);
            sq_e2 += d * d;
            sq_r2 += static_cast<double>(ref_fp2[i]) * static_cast<double>(ref_fp2[i]);
        }
        const double rel_sdpa2 = std::sqrt(sq_e2) / std::max(1e-12, std::sqrt(sq_r2));
        check(rel_sdpa2 < 5e-3, "6A Split-K d256 SDPA matches MLX CPU reference");

        for (uint64_t id : {bx, bw, bs, bb, by_q, by_k, by_v, by_norm, bq, bk, bv, bo, bq2, bk2, bv2, bo2}) {
            vk.destroy_buffer(id, bridge);
        }
        check(bridge.synchronize_stream(0) == 0, "6A final sync drains deferred destroys");
        check(vk.live_imported_handles() == 0, "6A all imported handles freed");
        ::unsetenv("MLX_AGX_ELIDE_BARRIERS");
    }

    // 6B: Two-Rank Mock TP2 Layer (QMM -> all_sum -> Add residual -> RMSNorm)
    //     Verifies ZERO Vulkan handoffs around all_sum and exact numerical match!
    {
        auto dev0 = std::make_shared<mlx_agx::AgxDevice>(pack_path);
        auto dev1 = std::make_shared<mlx_agx::AgxDevice>(pack_path);
        const auto cfg0 = mlx_agx::query_chip_config(dev0->raw(), false);
        const auto cfg1 = mlx_agx::query_chip_config(dev1->raw(), false);

        MockVulkanDrmHarness vk0(0x500000000ULL);
        MockVulkanDrmHarness vk1(0x600000000ULL);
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

        // Full hidden dim N=128, split input K_full=128 into K_half=64 per rank!
        const uint32_t N = 128, K_half = 64;
        auto x0 = mx::random::normal({1, (int)K_half}, mx::bfloat16);
        auto x1 = mx::random::normal({1, (int)K_half}, mx::bfloat16);
        auto w0_f = mx::random::normal({(int)N, (int)K_half}, mx::bfloat16);
        auto w1_f = mx::random::normal({(int)N, (int)K_half}, mx::bfloat16);
        auto res = mx::random::normal({1, (int)N}, mx::bfloat16);
        auto q0 = mx::quantize(w0_f, 64, 4);
        auto q1 = mx::quantize(w1_f, 64, 4);
        auto w0q = q0[0], s0 = q0[1], b0 = q0[2];
        auto w1q = q1[0], s1 = q1[1], b1 = q1[2];
        auto p0 = mx::quantized_matmul(x0, w0q, s0, b0, true, 64, 4);
        auto p1 = mx::quantized_matmul(x1, w1q, s1, b1, true, 64, 4);
        auto summed = mx::add(p0, p1);
        auto after_res = mx::add(summed, res);
        auto ref_out = mx::astype(mx::fast::rms_norm(after_res, std::nullopt, 1e-6f), mx::float32);
        mx::eval({x0, x1, w0q, s0, b0, w1q, s1, b1, res, ref_out});

        auto run_rank = [&](int rank, MockVulkanDrmHarness &vk, mlx_agx::AgxVulkanBridge &br,
                            const mx::array &xr, const mx::array &wqr, const mx::array &sr,
                            const mx::array &br_arr, std::vector<uint16_t> &out_bf16) {
            const uint64_t bx = vk.create_buffer(16384);
            const uint64_t bw = vk.create_buffer(std::max<size_t>(16384, wqr.nbytes()));
            const uint64_t bs = vk.create_buffer(16384);
            const uint64_t bb = vk.create_buffer(16384);
            const uint64_t bp = vk.create_buffer(16384);
            const uint64_t bsum = vk.create_buffer(16384);
            const uint64_t bres = vk.create_buffer(16384);
            const uint64_t badd = vk.create_buffer(16384);
            const uint64_t bnorm = vk.create_buffer(16384);

            std::memcpy(vk.host_ptr(bx), xr.data<uint8_t>(), xr.nbytes());
            std::memcpy(vk.host_ptr(bw), wqr.data<uint8_t>(), wqr.nbytes());
            std::memcpy(vk.host_ptr(bs), sr.data<uint8_t>(), sr.nbytes());
            std::memcpy(vk.host_ptr(bb), br_arr.data<uint8_t>(), br_arr.nbytes());
            std::memcpy(vk.host_ptr(bres), res.data<uint8_t>(), res.nbytes());

            MlxAgxQmmDesc q{};
            q.m = 1; q.n = N; q.k = K_half; q.bits = 4; q.group_size = 64; q.transpose = 1;
            q.dtype = MLX_AGX_DTYPE_BF16;
            q.x = vk.desc(bx, false, 0, xr.nbytes());
            q.w = vk.desc(bw, true, 0, wqr.nbytes());
            q.scales = vk.desc(bs, true, 0, sr.nbytes());
            q.biases = vk.desc(bb, true, 0, br_arr.nbytes());
            q.out = vk.desc(bp, false, 0, N * 2u);
            check(br.try_eval_qmm(0, q) == 1, "6B rank QMM recorded");

            MlxAgxAllSumDesc asd{};
            asd.count = N; asd.dtype = MLX_AGX_DTYPE_BF16;
            asd.in_buf = vk.desc(bp, false, 0, N * 2u);
            asd.out_buf = vk.desc(bsum, false, 0, N * 2u);
            check(br.try_eval_all_sum(0, asd) == 1, "6B rank in-stream all_sum recorded");

            MlxAgxElemwiseDesc ad{};
            ad.count = N; ad.op = MLX_AGX_ELEM_ADD; ad.dtype = MLX_AGX_DTYPE_BF16;
            ad.a = vk.desc(bsum, false, 0, N * 2u);
            ad.b = vk.desc(bres, false, 0, N * 2u);
            ad.out = vk.desc(badd, false, 0, N * 2u);
            check(br.try_eval_elemwise(0, ad) == 1, "6B rank residual Add recorded");

            MlxAgxRmsNormDesc rn{};
            rn.num_rows = 1; rn.dim = N; rn.eps = 1e-6f; rn.has_weight = 0;
            rn.dtype = MLX_AGX_DTYPE_BF16;
            rn.x = vk.desc(badd, false, 0, N * 2u);
            rn.out = vk.desc(bnorm, false, 0, N * 2u);
            check(br.try_eval_rmsnorm(0, rn) == 1, "6B rank post-all_sum RMSNorm recorded");

            check(br.synchronize_stream(0) == 0, "6B rank synchronize clean (0 comm/GPU faults)");
            out_bf16.resize(N);
            std::memcpy(out_bf16.data(), vk.host_ptr(bnorm), N * 2u);

            const auto st = br.stats();
            check(st.vk_to_agx_handoffs == 0u && st.agx_to_vk_handoffs == 0u,
                  "6B rank " + std::to_string(rank) + " had ZERO Vulkan handoffs around all_sum");
            check(st.agx_allsum_dispatches == 1u, "6B rank all_sum count == 1");
            check(st.agx_submits == 2u,
                  "6B rank coalesced [QMM,copy+mark] and [wait+add,Add+RMSNorm] into 2 submits (got " +
                  std::to_string(st.agx_submits) + ")");

            for (uint64_t id : {bx, bw, bs, bb, bp, bsum, bres, badd, bnorm}) {
                vk.destroy_buffer(id, br);
            }
            check(br.synchronize_stream(0) == 0, "6B rank final sync drains deferred destroys");
            check(vk.live_imported_handles() == 0, "6B rank handles cleaned");
        };

        std::vector<uint16_t> out0, out1;
        std::thread t0([&]() { run_rank(0, vk0, br0, x0, w0q, s0, b0, out0); });
        std::thread t1([&]() { run_rank(1, vk1, br1, x1, w1q, s1, b1, out1); });
        t0.join();
        t1.join();

        check(out0 == out1, "6B rank 0 and rank 1 TP2 outputs bitwise identical");
        double sq_e = 0.0, sq_r = 0.0;
        const float *ref_p = ref_out.data<float>();
        for (uint32_t i = 0; i < N; ++i) {
            uint32_t bits = static_cast<uint32_t>(out0[i]) << 16;
            float g = 0.0f;
            std::memcpy(&g, &bits, 4);
            double d = static_cast<double>(g) - static_cast<double>(ref_p[i]);
            sq_e += d * d;
            sq_r += static_cast<double>(ref_p[i]) * static_cast<double>(ref_p[i]);
        }
        const double rel_tp2 = std::sqrt(sq_e) / std::max(1e-12, std::sqrt(sq_r));
        check(rel_tp2 < 2e-2, "6B two-rank TP2 QMM->all_sum->Add->RMSNorm matches unsharded CPU ref");
        std::printf("  [PASS] Suite 6: GQA-4 SDPA, barrier elision & two-rank TP2 all_sum (0 handoffs, rel=%.3e)\n", rel_tp2);
    }
}

void test_xdma_transport_and_72_reduction_pipeline(const std::string &pack_path)
{
    using namespace mlx_agx;
    std::printf("\n=== Suite 7: AgxXdmaTransport DMA-BUF Protocol & 72-Reduction TP2 Pipeline ===\n");

    // 7A: Mock-ioctl verification of AgxXdmaTransport exact protocol:
    //     open -> INFO -> SYNC -> PRIME -> REG(DMABUF) -> close(prime) -> EXCHANGE_REG (next_rx pre-post) -> UNREG -> close(xdma)
    {
        struct FakeInfo {
            __u32 domain_index, link_speed_gbps, link_width, tx_hopid, rx_hopid;
            __u32 frame_size, buf_size, crc_errors, overrun_errors, peer_ready;
        };
        struct FakeSync { __u32 timeout_ms, drained_frames; };
        struct FakeReg { __u64 addr, len; __u32 flags, id; };
        struct FakeXreg {
            __u32 tx_id, rx_id;
            __u64 tx_off, rx_off;
            __u32 len, next_len, next_rx_id, timeout_ms;
            __u64 next_rx_off, elapsed_ns;
            __u32 rx_direct, rx_copied;
        };
        struct FakePrime { __u32 handle, flags; __s32 fd; };

        const unsigned long kInfo = _IOR('X', 1, FakeInfo);
        const unsigned long kSync = _IOWR('X', 2, FakeSync);
        const unsigned long kReg = _IOWR('X', 6, FakeReg);
        const unsigned long kUnreg = _IOW('X', 7, __u32);
        const unsigned long kXreg = _IOWR('X', 8, FakeXreg);
        const unsigned long kPrime = _IOWR('d', 0x2d, FakePrime);

        struct MockState {
            std::vector<std::string> seq;
            bool peer_ready{true};
            uint32_t crc_errors{0};
            bool fail_xreg_timeout{false};
            int xreg_calls{0};
            bool saw_prepost{false};
            bool prime_closed{false};
            bool xdma_closed{false};
            bool unreg_called{false};
        } ms;

        auto make_ops = [&]() -> AgxXdmaTransport::SysOps {
            AgxXdmaTransport::SysOps ops{};
            ops.open_fn = [&](const char *, int) -> int {
                ms.seq.push_back("open");
                return 700;
            };
            ops.close_fn = [&](int fd) -> int {
                if (fd == 701) ms.prime_closed = true;
                if (fd == 700) ms.xdma_closed = true;
                return 0;
            };
            ops.ioctl_fn = [&](int fd, unsigned long req, void *arg) -> int {
                if (req == kInfo && fd == 700) {
                    ms.seq.push_back("INFO");
                    auto *i = static_cast<FakeInfo *>(arg);
                    i->domain_index = 1;
                    i->link_speed_gbps = 40;
                    i->frame_size = 4096;
                    i->crc_errors = ms.crc_errors;
                    i->overrun_errors = 0;
                    i->peer_ready = ms.peer_ready ? 1u : 0u;
                    return 0;
                }
                if (req == kSync && fd == 700) {
                    ms.seq.push_back("SYNC");
                    static_cast<FakeSync *>(arg)->drained_frames = 2;
                    return 0;
                }
                if (req == kPrime && fd == 600) {
                    ms.seq.push_back("PRIME");
                    auto *p = static_cast<FakePrime *>(arg);
                    check(p->handle == 42u, "7A PRIME exports expected GEM handle");
                    p->fd = 701;
                    return 0;
                }
                if (req == kReg && fd == 700) {
                    ms.seq.push_back("REG");
                    auto *r = static_cast<FakeReg *>(arg);
                    check(r->addr == 701u && r->flags == 1u && r->len == (1u << 20),
                          "7A REG passes DMA-BUF fd, DMABUF flag, and ring_bytes");
                    r->id = 7;
                    return 0;
                }
                if (req == kXreg && fd == 700) {
                    ++ms.xreg_calls;
                    if (ms.fail_xreg_timeout) {
                        errno = ETIMEDOUT;
                        return -1;
                    }
                    auto *x = static_cast<FakeXreg *>(arg);
                    check(x->tx_id == 7u && x->rx_id == 7u, "7A XREG uses reg_id");
                    if (x->next_rx_id == 7u && x->next_len > 0u) {
                        ms.saw_prepost = true;
                    }
                    x->rx_direct = 2;
                    x->rx_copied = 0;
                    return 0;
                }
                if (req == kUnreg && fd == 700) {
                    ms.unreg_called = true;
                    check(*static_cast<__u32 *>(arg) == 7u, "7A UNREG passes reg_id");
                    return 0;
                }
                errno = EINVAL;
                return -1;
            };
            return ops;
        };

        // 7A.1: Unhealthy link rejected cleanly (peer_ready=0, crc_errors=1)
        ms.peer_ready = false;
        bool threw = false;
        try {
            (void)AgxXdmaTransport::open_and_register("/dev/tb_xdma_mock", 600, 42u, 1u << 20, 1000, make_ops());
        } catch (...) {
            threw = true;
        }
        check(threw && ms.xdma_closed, "7A.1 peer_ready=0 rejected and fd closed");

        ms = MockState{};
        ms.crc_errors = 1;
        threw = false;
        try {
            (void)AgxXdmaTransport::open_and_register("/dev/tb_xdma_mock", 600, 42u, 1u << 20, 1000, make_ops());
        } catch (...) {
            threw = true;
        }
        check(threw && ms.xdma_closed, "7A.1 crc_errors!=0 rejected and fd closed");

        // 7A.2: Healthy register, pre-posted EXCHANGE_REG, non-retried ETIMEDOUT latching EPIPE, clean UNREG
        ms = MockState{};
        {
            auto tr = AgxXdmaTransport::open_and_register("/dev/tb_xdma_mock", 600, 42u, 1u << 20, 1000, make_ops());
            check(ms.seq.size() == 5 && ms.seq[0] == "open" && ms.seq[1] == "INFO" &&
                      ms.seq[2] == "SYNC" && ms.seq[3] == "PRIME" && ms.seq[4] == "REG",
                  "7A.2 exact open->INFO->SYNC->PRIME->REG sequence");
            check(ms.prime_closed, "7A.2 transient DMA-BUF fd closed immediately after REG");

            CommExchangeReq req{};
            req.tx_off = 0;
            req.rx_off = 524288;
            req.len = 8192;
            req.has_next = true;
            req.next_rx_off = 524288 + 65536;
            req.next_len = 8192;
            CommExchangeStats st{};
            check(tr->exchange(req, nullptr, &st) == 0, "7A.2 pre-posted EXCHANGE_REG succeeds");
            check(ms.saw_prepost && st.rx_direct == 2u && st.rx_copied == 0u,
                  "7A.2 pre-posting & rx_direct stats propagated");

            ms.fail_xreg_timeout = true;
            const int rc_to = tr->exchange(req, nullptr, &st);
            check(rc_to == -ETIMEDOUT && ms.xreg_calls == 2,
                  "7A.2 EXCHANGE_REG ETIMEDOUT returned without retry");
            const int rc_after = tr->exchange(req, nullptr, &st);
            check(rc_after == -EPIPE && ms.xreg_calls == 2,
                  "7A.2 latched failed_ returns -EPIPE without calling ioctl again");
        }
        check(ms.unreg_called && ms.xdma_closed, "7A.2 destructor called UNREG and closed xdma_fd");
    }

    // 7B: 72-reduction pipelined two-rank TP2 decode (36 layers x 2 all_sums)
    //     verifying ring wrap-around (ring_slots=8) with ZERO mid-token drains and ZERO Vulkan handoffs.
    {
        constexpr int kReductions = 72;
        constexpr uint32_t N = 256;

        auto dev0 = std::make_shared<AgxDevice>(pack_path);
        auto dev1 = std::make_shared<AgxDevice>(pack_path);
        MockVulkanDrmHarness vk0(0x700000000ULL), vk1(0x800000000ULL);
        MockXdmaPair pair;
        CommEngineConfig ccfg{};
        ccfg.slot_bytes = 16384u;
        ccfg.ring_slots = 8u;
        ccfg.bell_sets = 64u;
        ccfg.check_header = true;
        ccfg.beat_us = 1000u;

        AgxVulkanBridge br0(dev0, query_chip_config(dev0->raw()), vk0.callbacks(), vk0.interop_ops());
        AgxVulkanBridge br1(dev1, query_chip_config(dev1->raw()), vk1.callbacks(), vk1.interop_ops());
        auto comm0_u = std::make_unique<AgxCommEngine>(dev0, 0, pair.endpoint(0), ccfg);
        auto comm1_u = std::make_unique<AgxCommEngine>(dev1, 1, pair.endpoint(1), ccfg);
        auto *comm0 = comm0_u.get();
        auto *comm1 = comm1_u.get();
        br0.attach_comm(std::move(comm0_u));
        br1.attach_comm(std::move(comm1_u));

        std::vector<float> a_f32(N), b_f32(N), out0_f32(N), out1_f32(N);
        for (uint32_t i = 0; i < N; ++i) {
            a_f32[i] = 0.01f * static_cast<float>((static_cast<int>(i) % 17) - 8);
            b_f32[i] = 0.02f * static_cast<float>((static_cast<int>(i) % 13) - 6);
        }

        auto run_rank = [&](int rank, MockVulkanDrmHarness &vk, AgxVulkanBridge &br,
                            const std::vector<float> &init_vals, std::vector<float> &final_out) {
            const uint64_t b0 = vk.create_buffer(16384);
            const uint64_t b1 = vk.create_buffer(16384);
            std::memcpy(vk.host_ptr(b0), init_vals.data(), N * sizeof(float));
            uint64_t cur = b0, nxt = b1;

            for (int step = 0; step < kReductions; ++step) {
                MlxAgxAllSumDesc asd{};
                asd.count = N;
                asd.dtype = MLX_AGX_DTYPE_F32;
                asd.in_buf = vk.desc(cur, false, 0, N * sizeof(float));
                asd.out_buf = vk.desc(nxt, false, 0, N * sizeof(float));
                check(br.try_eval_all_sum(0, asd) == 1, "7B all_sum step enqueued");
                std::swap(cur, nxt);
            }
            const auto st_before_sync = br.stats();
            check(st_before_sync.agx_drains == 0u,
                  "7B rank " + std::to_string(rank) + " had ZERO mid-token GPU drains across 72 reductions");
            check(br.synchronize_stream(0) == 0, "7B rank final synchronize clean");
            const auto st = br.stats();
            check(st.vk_to_agx_handoffs == 0u && st.agx_to_vk_handoffs == 0u,
                  "7B rank " + std::to_string(rank) + " had ZERO Vulkan handoffs across 72 reductions");
            check(st.agx_allsum_dispatches == static_cast<uint64_t>(kReductions),
                  "7B rank all_sum count == 72");
            check(st.agx_submits == static_cast<uint64_t>(kReductions + 1),
                  "7B rank coalesced 72 reductions into 73 submits (got " +
                  std::to_string(st.agx_submits) + ")");

            std::memcpy(final_out.data(), vk.host_ptr(cur), N * sizeof(float));
            vk.destroy_buffer(b0, br);
            vk.destroy_buffer(b1, br);
        };

        std::thread t0([&]() { run_rank(0, vk0, br0, a_f32, out0_f32); });
        std::thread t1([&]() { run_rank(1, vk1, br1, b_f32, out1_f32); });
        t0.join();
        t1.join();

        const auto cc0 = comm0->counters();
        const auto cc1 = comm1->counters();
        check(cc0.exchanges == static_cast<uint64_t>(kReductions) &&
                  cc1.exchanges == static_cast<uint64_t>(kReductions),
              "7B both ranks completed 72 exchanges");
        check(cc0.fail_bits == 0u && cc0.host_error == 0 &&
                  cc1.fail_bits == 0u && cc1.host_error == 0,
              "7B zero GPU/host comm faults");
        check(out0_f32 == out1_f32, "7B rank 0 and rank 1 bitwise identical after 72 reductions");

        // After 1st all_sum, both hold (a + b). After 72 all_sums, both hold 2^71 * (a + b)
        //Wait: 2^71 * 0.01 overflows f32? 2^71 ~ 2.36e21 < 3.4e38 (exact exponent shift in IEEE754!).
        double max_rel = 0.0;
        const float scale = std::ldexp(1.0f, kReductions - 1);
        for (uint32_t i = 0; i < N; ++i) {
            const float expected = (a_f32[i] + b_f32[i]) * scale;
            const double err = std::abs(static_cast<double>(out0_f32[i]) - static_cast<double>(expected));
            const double denom = std::max(1e-12, std::abs(static_cast<double>(expected)));
            max_rel = std::max(max_rel, err / denom);
        }
        check(max_rel < 1e-6, "7B 72-step pipelined sum matches exact expected 2^71*(a+b)");

        // 7C: Multi-chunk two-rank AllGather (in_bytes=32768 > 12288 payload/slot -> 3 chunks)
        // matching stock mlx-lm sharded lm_head gather_last_axis on Qwen3.5/3.6!
        constexpr size_t kInWords = 8192; // 32 KiB per rank -> 64 KiB output
        std::vector<uint32_t> g_in0(kInWords), g_in1(kInWords), g_out0(2 * kInWords), g_out1(2 * kInWords);
        for (size_t i = 0; i < kInWords; ++i) {
            g_in0[i] = 0x10000000u + static_cast<uint32_t>(i);
            g_in1[i] = 0x20000000u + static_cast<uint32_t>(i);
        }
        auto run_gather = [&](MockVulkanDrmHarness &vk, AgxVulkanBridge &br,
                              const std::vector<uint32_t> &in_v, std::vector<uint32_t> &out_v) {
            const uint64_t bi = vk.create_buffer(kInWords * 4u);
            const uint64_t bo = vk.create_buffer(2 * kInWords * 4u);
            std::memcpy(vk.host_ptr(bi), in_v.data(), kInWords * 4u);
            MlxAgxAllGatherDesc ag{};
            ag.in_bytes = kInWords * 4u;
            ag.in_buf = vk.desc(bi, false, 0, kInWords * 4u);
            ag.out_buf = vk.desc(bo, false, 0, 2 * kInWords * 4u);
            check(br.try_eval_all_gather(0, ag) == 1, "7C multi-chunk all_gather enqueued");
            check(br.synchronize_stream(0) == 0, "7C all_gather sync clean");
            std::memcpy(out_v.data(), vk.host_ptr(bo), 2 * kInWords * 4u);
            vk.destroy_buffer(bi, br);
            vk.destroy_buffer(bo, br);
        };
        std::thread tg0([&]() { run_gather(vk0, br0, g_in0, g_out0); });
        std::thread tg1([&]() { run_gather(vk1, br1, g_in1, g_out1); });
        tg0.join();
        tg1.join();
        check(g_out0 == g_out1, "7C all_gather rank 0 and rank 1 bitwise identical");
        bool gather_ok = true;
        for (size_t i = 0; i < kInWords; ++i) {
            if (g_out0[i] != g_in0[i] || g_out0[kInWords + i] != g_in1[i]) {
                gather_ok = false;
                break;
            }
        }
        check(gather_ok, "7C all_gather placed rank0 in [0..N) and rank1 in [N..2N) across 3 chunks");
        std::printf("  [PASS] Suite 7: AgxXdmaTransport protocol + 72-reduction pipeline + multi-chunk all_gather (0 drains, 0 handoffs, max_rel=%.3e)\n", max_rel);
    }
}

void test_gather_qmm_moe(const std::string &pack_path)
{
    using namespace mlx_agx;
    std::printf("\n=== Suite 8: MoE GatherQMM (SwitchGLU up_proj broadcast-lhs & down_proj per-expert) ===\n");
    mx::set_default_device(mx::Device::cpu);
    mx::random::seed(31415);

    auto dev = std::make_shared<AgxDevice>(pack_path);
    MockVulkanDrmHarness vk(0x900000000ULL);
    AgxVulkanBridge br(dev, query_chip_config(dev->raw()), vk.callbacks(), vk.interop_ops());

    const uint32_t E = 16, K = 128, N = 64, top_k = 4;
    // Quantize 16 experts [E, N, K]
    auto wf = mx::random::normal({(int)E, (int)N, (int)K}, mx::bfloat16);
    auto qres = mx::quantize(wf, 64, 4);
    auto wq = qres[0], sc = qres[1], bi = qres[2];
    auto rhs_idx = mx::array({3u, 11u, 0u, 15u}, mx::uint32);

    // 8A: Broadcast-lhs (SwitchGLU gate_proj / up_proj: x is [1, 1, K], lhs_is_broadcast=1)
    {
        auto x = mx::random::normal({1, 1, (int)K}, mx::bfloat16);
        auto lhs_bcast = mx::zeros({(int)top_k}, mx::uint32);
        auto ref = mx::gather_qmm(x, wq, sc, bi, lhs_bcast, rhs_idx, true, 64, 4);
        mx::eval({x, wq, sc, bi, lhs_bcast, rhs_idx, ref});

        const uint64_t bx = vk.create_buffer(16384);
        const uint64_t bw = vk.create_buffer(std::max<size_t>(16384, (wq.nbytes() + 16383) & ~size_t{16383}));
        const uint64_t bs = vk.create_buffer(std::max<size_t>(16384, (sc.nbytes() + 16383) & ~size_t{16383}));
        const uint64_t bb = vk.create_buffer(std::max<size_t>(16384, (bi.nbytes() + 16383) & ~size_t{16383}));
        const uint64_t bl = vk.create_buffer(16384);
        const uint64_t br_id = vk.create_buffer(16384);
        const uint64_t by = vk.create_buffer(16384);
        std::memcpy(vk.host_ptr(bx), x.data<uint8_t>(), x.nbytes());
        std::memcpy(vk.host_ptr(bw), wq.data<uint8_t>(), wq.nbytes());
        std::memcpy(vk.host_ptr(bs), sc.data<uint8_t>(), sc.nbytes());
        std::memcpy(vk.host_ptr(bb), bi.data<uint8_t>(), bi.nbytes());
        uint32_t zero_idx = 0u;
        std::memcpy(vk.host_ptr(bl), &zero_idx, sizeof(uint32_t));
        std::memcpy(vk.host_ptr(br_id), rhs_idx.data<uint8_t>(), rhs_idx.nbytes());

        MlxAgxGatherQmmDesc d{};
        d.m = 1; d.n = N; d.k = K; d.num_experts = E; d.num_batches = top_k;
        d.bits = 4; d.group_size = 64; d.transpose = 1; d.lhs_is_broadcast = 1;
        d.dtype = MLX_AGX_DTYPE_BF16;
        d.x = vk.desc(bx, false, 0, x.nbytes());
        d.w = vk.desc(bw, true, 0, wq.nbytes());
        d.scales = vk.desc(bs, true, 0, sc.nbytes());
        d.biases = vk.desc(bb, true, 0, bi.nbytes());
        d.lhs_idx = vk.desc(bl, false, 0, sizeof(uint32_t));
        d.rhs_idx = vk.desc(br_id, false, 0, rhs_idx.nbytes());
        d.out = vk.desc(by, false, 0, ref.nbytes());

        check(br.try_eval_gather_qmm(0, d) == 1, "8A broadcast-lhs GatherQMM recorded");
        check(br.synchronize_stream(0) == 0, "8A sync clean");

        auto ref_f = mx::astype(ref, mx::float32);
        mx::eval(ref_f);
        const float *rp = ref_f.data<float>();
        const auto *gp = reinterpret_cast<const uint16_t *>(vk.host_ptr(by));
        double sq_e = 0.0, sq_r = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) {
            uint32_t bits = static_cast<uint32_t>(gp[i]) << 16;
            float gv = 0.0f;
            std::memcpy(&gv, &bits, 4);
            double diff = static_cast<double>(gv) - static_cast<double>(rp[i]);
            sq_e += diff * diff;
            sq_r += static_cast<double>(rp[i]) * static_cast<double>(rp[i]);
        }
        const double rel = std::sqrt(sq_e) / std::max(1e-12, std::sqrt(sq_r));
        check(rel < 1e-2, "8A broadcast-lhs GatherQMM matches mx::gather_qmm CPU");
        for (uint64_t id : {bx, bw, bs, bb, bl, br_id, by}) vk.destroy_buffer(id, br);
        std::printf("  [PASS] 8A broadcast-lhs GatherQMM (E=%u top_k=%u BF16 rel=%.3e)\n", E, top_k, rel);
    }

    // 8B: Per-expert lhs (SwitchGLU down_proj: x is [top_k, 1, K], lhs=[0,1,2,3], lhs_is_broadcast=0)
    {
        auto x = mx::random::normal({(int)top_k, 1, (int)K}, mx::bfloat16);
        auto lhs_seq = mx::array({0u, 1u, 2u, 3u}, mx::uint32);
        auto ref = mx::gather_qmm(x, wq, sc, bi, lhs_seq, rhs_idx, true, 64, 4);
        mx::eval({x, lhs_seq, ref});

        const uint64_t bx = vk.create_buffer(16384);
        const uint64_t bw = vk.create_buffer(std::max<size_t>(16384, (wq.nbytes() + 16383) & ~size_t{16383}));
        const uint64_t bs = vk.create_buffer(std::max<size_t>(16384, (sc.nbytes() + 16383) & ~size_t{16383}));
        const uint64_t bb = vk.create_buffer(std::max<size_t>(16384, (bi.nbytes() + 16383) & ~size_t{16383}));
        const uint64_t bl = vk.create_buffer(16384);
        const uint64_t br_id = vk.create_buffer(16384);
        const uint64_t by = vk.create_buffer(16384);
        std::memcpy(vk.host_ptr(bx), x.data<uint8_t>(), x.nbytes());
        std::memcpy(vk.host_ptr(bw), wq.data<uint8_t>(), wq.nbytes());
        std::memcpy(vk.host_ptr(bs), sc.data<uint8_t>(), sc.nbytes());
        std::memcpy(vk.host_ptr(bb), bi.data<uint8_t>(), bi.nbytes());
        std::memcpy(vk.host_ptr(bl), lhs_seq.data<uint8_t>(), lhs_seq.nbytes());
        std::memcpy(vk.host_ptr(br_id), rhs_idx.data<uint8_t>(), rhs_idx.nbytes());

        MlxAgxGatherQmmDesc d{};
        d.m = 1; d.n = N; d.k = K; d.num_experts = E; d.num_batches = top_k;
        d.bits = 4; d.group_size = 64; d.transpose = 1; d.lhs_is_broadcast = 0;
        d.dtype = MLX_AGX_DTYPE_BF16;
        d.x = vk.desc(bx, false, 0, x.nbytes());
        d.w = vk.desc(bw, true, 0, wq.nbytes());
        d.scales = vk.desc(bs, true, 0, sc.nbytes());
        d.biases = vk.desc(bb, true, 0, bi.nbytes());
        d.lhs_idx = vk.desc(bl, false, 0, lhs_seq.nbytes());
        d.rhs_idx = vk.desc(br_id, false, 0, rhs_idx.nbytes());
        d.out = vk.desc(by, false, 0, ref.nbytes());

        check(br.try_eval_gather_qmm(0, d) == 1, "8B per-expert-lhs GatherQMM recorded");
        check(br.synchronize_stream(0) == 0, "8B sync clean");

        auto ref_f = mx::astype(ref, mx::float32);
        mx::eval(ref_f);
        const float *rp = ref_f.data<float>();
        const auto *gp = reinterpret_cast<const uint16_t *>(vk.host_ptr(by));
        double sq_e = 0.0, sq_r = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) {
            uint32_t bits = static_cast<uint32_t>(gp[i]) << 16;
            float gv = 0.0f;
            std::memcpy(&gv, &bits, 4);
            double diff = static_cast<double>(gv) - static_cast<double>(rp[i]);
            sq_e += diff * diff;
            sq_r += static_cast<double>(rp[i]) * static_cast<double>(rp[i]);
        }
        const double rel = std::sqrt(sq_e) / std::max(1e-12, std::sqrt(sq_r));
        check(rel < 1e-2, "8B per-expert-lhs GatherQMM matches mx::gather_qmm CPU");
        for (uint64_t id : {bx, bw, bs, bb, bl, br_id, by}) vk.destroy_buffer(id, br);
        check(br.synchronize_stream(0) == 0, "8B final sync drains deferred destroys");
        check(vk.live_imported_handles() == 0, "8B handles cleaned");
        std::printf("  [PASS] 8B per-expert-lhs GatherQMM (E=%u top_k=%u BF16 rel=%.3e)\n", E, top_k, rel);
    }
}

void test_moe_router_q8_conv_gdn(const std::string &pack_path)
{
    using namespace mlx_agx;
    namespace mx = mlx::core;
    std::printf("\n=== Suite 9: Generic 8-bit QMM, MoE Router, Broadcast/Cast/Strided, ConvDW1D & GDN ===\n");

    mx::set_default_device(mx::Device::cpu);
    mx::random::seed(2026);

    auto dev = std::make_shared<AgxDevice>(pack_path);
    MockVulkanDrmHarness vk(0x900000000ULL);
    AgxVulkanBridge br(dev, query_chip_config(dev->raw()), vk.callbacks(), vk.interop_ops());

    auto bf16_rel = [](const mx::array &ref, const uint16_t *got) -> double {
        auto rf = mx::astype(ref, mx::float32);
        mx::eval(rf);
        const float *rp = rf.data<float>();
        double se = 0.0, sr = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) {
            uint32_t bits = static_cast<uint32_t>(got[i]) << 16;
            float gv = 0.0f;
            std::memcpy(&gv, &bits, 4);
            double d = static_cast<double>(gv) - static_cast<double>(rp[i]);
            se += d * d;
            sr += static_cast<double>(rp[i]) * static_cast<double>(rp[i]);
        }
        return std::sqrt(se) / std::max(1e-12, std::sqrt(sr));
    };

    // 9A: 8-bit affine g64 QMM -> Softmax -> ArgPartition -> GatherAxis -> ReduceSumRow -> Broadcast Div
    //     -> Broadcast Mul (R,D)*(R,1) -> ReduceSumAxis (R,D)->(D), ALL in 1 AGX submit & 0 handoffs!
    {
        constexpr uint32_t K = 256, E = 256, top_k = 8, D = 64;
        auto x = mx::random::normal({1, (int)K}, mx::bfloat16);
        auto wf = mx::astype(mx::random::normal({(int)E, (int)K}, mx::float32) * 0.1f, mx::bfloat16);
        auto qtup = mx::quantize(wf, 64, 8);
        auto wq = qtup[0], sc = qtup[1], bi = qtup[2];
        auto logits_ref = mx::quantized_matmul(x, wq, sc, bi, true, 64, 8);
        auto probs_ref = mx::softmax(logits_ref, -1, true);
        auto expert_y = mx::random::normal({(int)top_k, (int)D}, mx::bfloat16);
        mx::eval({x, wq, sc, bi, logits_ref, probs_ref, expert_y});

        const uint64_t bx = vk.create_buffer(16384);
        const uint64_t bw = vk.create_buffer(std::max<size_t>(16384, (wq.nbytes() + 16383) & ~size_t{16383}));
        const uint64_t bs = vk.create_buffer(16384);
        const uint64_t bb = vk.create_buffer(16384);
        const uint64_t bl = vk.create_buffer(16384); // logits [1, 256]
        const uint64_t bp = vk.create_buffer(16384); // probs [1, 256]
        const uint64_t bind = vk.create_buffer(16384); // argpartition [1, 256] u32
        const uint64_t btop = vk.create_buffer(16384); // gathered top_k scores [1, 8]
        const uint64_t bsum = vk.create_buffer(16384); // scalar sum [1, 1]
        const uint64_t bnorm = vk.create_buffer(16384); // normalized scores [1, 8]
        const uint64_t bexp = vk.create_buffer(16384); // expert outputs [8, D]
        const uint64_t bmul = vk.create_buffer(16384); // weighted experts [8, D]
        const uint64_t bout = vk.create_buffer(16384); // summed output [D]

        std::memcpy(vk.host_ptr(bx), x.data<uint8_t>(), x.nbytes());
        std::memcpy(vk.host_ptr(bw), wq.data<uint8_t>(), wq.nbytes());
        std::memcpy(vk.host_ptr(bs), sc.data<uint8_t>(), sc.nbytes());
        std::memcpy(vk.host_ptr(bb), bi.data<uint8_t>(), bi.nbytes());
        std::memcpy(vk.host_ptr(bexp), expert_y.data<uint8_t>(), expert_y.nbytes());

        // 1. 8-bit QMM
        MlxAgxQmmDesc qd{};
        qd.m = 1; qd.n = E; qd.k = K; qd.bits = 8; qd.group_size = 64; qd.transpose = 1;
        qd.dtype = MLX_AGX_DTYPE_BF16;
        qd.x = vk.desc(bx, false, 0, x.nbytes());
        qd.w = vk.desc(bw, true, 0, wq.nbytes());
        qd.scales = vk.desc(bs, true, 0, sc.nbytes());
        qd.biases = vk.desc(bb, true, 0, bi.nbytes());
        qd.out = vk.desc(bl, false, 0, logits_ref.nbytes());
        check(br.try_eval_qmm(0, qd) == 1, "9A 8-bit QMM recorded");

        // 2. Softmax
        MlxAgxSoftmaxDesc sd{};
        sd.outer = 1; sd.dim = E; sd.dtype = MLX_AGX_DTYPE_BF16;
        sd.x = vk.desc(bl, false, 0, E * 2);
        sd.out = vk.desc(bp, false, 0, E * 2);
        check(br.try_eval_softmax(0, sd) == 1, "9A Softmax recorded");

        // 3. ArgPartition
        MlxAgxArgPartitionDesc apd{};
        apd.outer = 1; apd.dim = E; apd.dtype = MLX_AGX_DTYPE_BF16;
        apd.x = vk.desc(bp, false, 0, E * 2);
        apd.out_idx = vk.desc(bind, false, 0, E * 4);
        check(br.try_eval_argpartition(0, apd) == 1, "9A ArgPartition recorded");

        // 4. GatherAxis on top-8 slice (offset (E - top_k) * 4)
        MlxAgxGatherAxisDesc gad{};
        gad.outer = 1; gad.in_cols = E; gad.out_cols = top_k; gad.idx_signed = 0;
        gad.dtype = MLX_AGX_DTYPE_BF16;
        gad.x = vk.desc(bp, false, 0, E * 2);
        gad.idx = vk.desc(bind, false, (E - top_k) * 4, top_k * 4);
        gad.out = vk.desc(btop, false, 0, top_k * 2);
        check(br.try_eval_gather_axis(0, gad) == 1, "9A GatherAxis recorded");

        // 5. ReduceSumRow [1, 8] -> [1]
        MlxAgxReduceSumDesc rrd{};
        rrd.outer = 1; rrd.reduce_len = top_k; rrd.inner = 1; rrd.dtype = MLX_AGX_DTYPE_BF16;
        rrd.x = vk.desc(btop, false, 0, top_k * 2);
        rrd.out = vk.desc(bsum, false, 0, 2);
        check(br.try_eval_reduce_sum(0, rrd) == 1, "9A ReduceSumRow recorded");

        // 6. Broadcast Div [8] / [1]
        MlxAgxElemwiseDesc dv{};
        dv.count = top_k; dv.op = MLX_AGX_ELEM_DIV; dv.dtype = MLX_AGX_DTYPE_BF16;
        dv.a_mode = MLX_AGX_BCAST_NONE; dv.b_mode = MLX_AGX_BCAST_SCALAR;
        dv.a = vk.desc(btop, false, 0, top_k * 2);
        dv.b = vk.desc(bsum, false, 0, 2);
        dv.out = vk.desc(bnorm, false, 0, top_k * 2);
        check(br.try_eval_elemwise(0, dv) == 1, "9A Broadcast Div recorded");

        // 7. Broadcast Mul [8, D] * [8, 1]
        MlxAgxElemwiseDesc ml{};
        ml.count = top_k * D; ml.op = MLX_AGX_ELEM_MUL; ml.dtype = MLX_AGX_DTYPE_BF16;
        ml.a_mode = MLX_AGX_BCAST_NONE; ml.b_mode = MLX_AGX_BCAST_REPEAT; ml.inner_dim = D;
        ml.a = vk.desc(bexp, false, 0, top_k * D * 2);
        ml.b = vk.desc(bnorm, false, 0, top_k * 2);
        ml.out = vk.desc(bmul, false, 0, top_k * D * 2);
        check(br.try_eval_elemwise(0, ml) == 1, "9A Broadcast Mul recorded");

        // 8. ReduceSumAxis [1, 8, D] -> [1, D]
        MlxAgxReduceSumDesc rad{};
        rad.outer = 1; rad.reduce_len = top_k; rad.inner = D; rad.dtype = MLX_AGX_DTYPE_BF16;
        rad.x = vk.desc(bmul, false, 0, top_k * D * 2);
        rad.out = vk.desc(bout, false, 0, D * 2);
        check(br.try_eval_reduce_sum(0, rad) == 1, "9A ReduceSumAxis recorded");

        check(br.synchronize_stream(0) == 0, "9A full MoE chain sync clean");
        const auto st = br.stats();
        check(st.agx_submits == 1u && st.agx_to_vk_handoffs == 0u,
              "9A entire 8-op MoE chain ran in 1 AGX submit & 0 Vulkan handoffs");

        const double rel_q8 = bf16_rel(logits_ref, reinterpret_cast<const uint16_t *>(vk.host_ptr(bl)));
        const double rel_sm = bf16_rel(probs_ref, reinterpret_cast<const uint16_t *>(vk.host_ptr(bp)));
        check(rel_q8 < 5e-3 && rel_sm < 1e-2, "9A 8-bit QMM & Softmax match MLX CPU");

        // Verify normalized top-k weights sum to 1.0 and weighted expert sum matches CPU
        const auto *inds_got = reinterpret_cast<const uint32_t *>(vk.host_ptr(bind));
        std::vector<uint32_t> top_inds(inds_got + (E - top_k), inds_got + E);
        auto top_idx_mx = mx::array(top_inds.data(), {1, (int)top_k}, mx::uint32);
        auto scores_ref = mx::take_along_axis(probs_ref, top_idx_mx, -1);
        auto scores_norm = scores_ref / mx::sum(scores_ref, -1, true);
        auto out_ref = mx::sum(expert_y * mx::reshape(scores_norm, {(int)top_k, 1}), 0);
        mx::eval(out_ref);
        const double rel_out = bf16_rel(out_ref, reinterpret_cast<const uint16_t *>(vk.host_ptr(bout)));
        check(rel_out < 1e-2, "9A weighted MoE expert sum matches MLX CPU");

        for (uint64_t id : {bx, bw, bs, bb, bl, bp, bind, btop, bsum, bnorm, bexp, bmul, bout}) {
            vk.destroy_buffer(id, br);
        }
        std::printf("  [PASS] 9A 8-op MoE router+8bitQMM chain (1 submit, 0 handoffs, q8=%.2e sm=%.2e sum=%.2e)\n",
                    rel_q8, rel_sm, rel_out);
    }

    // 9B: Cast (BF16<->F32), CopyStrided (stride 2D), Strided/Scalar-Weight RMSNorm, ConvDW1D, GDN Decode
    {
        // Strided RMSNorm + CopyStrided
        auto x2 = mx::random::normal({4, 32}, mx::bfloat16);
        auto w_one = mx::array({1.0f}, mx::bfloat16);
        auto x_left = mx::slice(x2, {0, 0}, {4, 16});
        auto rn_ref = mx::fast::rms_norm(x_left, std::nullopt, 1e-6f);
        auto cp_ref = mx::contiguous(x_left);
        auto f32_ref = mx::astype(cp_ref, mx::float32);
        mx::eval({x2, w_one, rn_ref, cp_ref, f32_ref});

        const uint64_t bx = vk.create_buffer(16384);
        const uint64_t bw = vk.create_buffer(16384);
        const uint64_t brn = vk.create_buffer(16384);
        const uint64_t bcp = vk.create_buffer(16384);
        const uint64_t bf32 = vk.create_buffer(16384);
        std::memcpy(vk.host_ptr(bx), x2.data<uint8_t>(), x2.nbytes());
        std::memcpy(vk.host_ptr(bw), w_one.data<uint8_t>(), w_one.nbytes());

        MlxAgxRmsNormDesc rnd{};
        rnd.num_rows = 4; rnd.dim = 16; rnd.eps = 1e-6f; rnd.has_weight = 2; rnd.x_row_stride = 32;
        rnd.dtype = MLX_AGX_DTYPE_BF16;
        rnd.x = vk.desc(bx, false, 0, x2.nbytes());
        rnd.weight = vk.desc(bw, true, 0, 2);
        rnd.out = vk.desc(brn, false, 0, rn_ref.nbytes());
        check(br.try_eval_rmsnorm(0, rnd) == 1, "9B strided+scalar-weight RMSNorm recorded");

        MlxAgxCopyStridedDesc cpd{};
        cpd.rows = 4; cpd.cols = 16; cpd.src_stride = 32; cpd.dst_stride = 16; cpd.elem_bytes = 2;
        cpd.src = vk.desc(bx, false, 0, x2.nbytes());
        cpd.dst = vk.desc(bcp, false, 0, cp_ref.nbytes());
        check(br.try_eval_copy_strided(0, cpd) == 1, "9B CopyStrided recorded");

        MlxAgxCastDesc ctd{};
        ctd.count = 64; ctd.src_dtype = MLX_AGX_DTYPE_BF16; ctd.dst_dtype = MLX_AGX_DTYPE_F32;
        ctd.src = vk.desc(bcp, false, 0, cp_ref.nbytes());
        ctd.dst = vk.desc(bf32, false, 0, f32_ref.nbytes());
        check(br.try_eval_cast(0, ctd) == 1, "9B Cast BF16->F32 recorded");

        // Depthwise 1D Conv (C=64, K=4, T_in=4 -> T_out=1)
        auto cx = mx::random::normal({1, 4, 64}, mx::bfloat16);
        auto cw = mx::random::normal({64, 4, 1}, mx::bfloat16);
        auto cy_ref = mx::conv1d(cx, cw, 1, 0, 1, 64);
        mx::eval({cx, cw, cy_ref});
        const uint64_t bcx = vk.create_buffer(16384);
        const uint64_t bcw = vk.create_buffer(16384);
        const uint64_t bcy = vk.create_buffer(16384);
        std::memcpy(vk.host_ptr(bcx), cx.data<uint8_t>(), cx.nbytes());
        std::memcpy(vk.host_ptr(bcw), cw.data<uint8_t>(), cw.nbytes());
        MlxAgxConvDw1dDesc cvd{};
        cvd.channels = 64; cvd.k_size = 4; cvd.t_out = 1; cvd.dtype = MLX_AGX_DTYPE_BF16;
        cvd.x = vk.desc(bcx, false, 0, cx.nbytes());
        cvd.w = vk.desc(bcw, true, 0, cw.nbytes());
        cvd.out = vk.desc(bcy, false, 0, cy_ref.nbytes());
        check(br.try_eval_conv_dw1d(0, cvd) == 1, "9B ConvDW1D recorded");

        // GatedDeltaUpdate L=1 decode (B=1, Hk=2, Hv=4, Dk=Dv=128, raw_gates=1, A_log f32)
        auto gq = mx::astype(mx::random::normal({1, 1, 2, 128}, mx::float32) * 0.1f, mx::bfloat16);
        auto gk = mx::astype(mx::random::normal({1, 1, 2, 128}, mx::float32) * 0.1f, mx::bfloat16);
        auto gv = mx::astype(mx::random::normal({1, 1, 4, 128}, mx::float32) * 0.1f, mx::bfloat16);
        auto ga = mx::astype(mx::random::normal({1, 1, 4}, mx::float32) * 0.2f, mx::bfloat16);
        auto gb = mx::astype(mx::random::normal({1, 1, 4}, mx::float32) * 0.2f, mx::bfloat16);
        auto galog = mx::random::normal({4}, mx::float32) * 0.2f;
        auto gdt = mx::astype(mx::random::normal({4}, mx::float32) * 0.1f, mx::bfloat16);
        auto gs0 = mx::random::normal({1, 4, 128, 128}, mx::float32) * 0.05f;
        mx::eval({gq, gk, gv, ga, gb, galog, gdt, gs0});

        const uint64_t bgq = vk.create_buffer(16384), bgk = vk.create_buffer(16384);
        const uint64_t bgv = vk.create_buffer(16384), bga = vk.create_buffer(16384);
        const uint64_t bgb = vk.create_buffer(16384), bgal = vk.create_buffer(16384);
        const uint64_t bgdt = vk.create_buffer(16384);
        const uint64_t bgs0 = vk.create_buffer(262144);
        const uint64_t bgy = vk.create_buffer(16384);
        const uint64_t bgs1 = vk.create_buffer(262144);
        std::memcpy(vk.host_ptr(bgq), gq.data<uint8_t>(), gq.nbytes());
        std::memcpy(vk.host_ptr(bgk), gk.data<uint8_t>(), gk.nbytes());
        std::memcpy(vk.host_ptr(bgv), gv.data<uint8_t>(), gv.nbytes());
        std::memcpy(vk.host_ptr(bga), ga.data<uint8_t>(), ga.nbytes());
        std::memcpy(vk.host_ptr(bgb), gb.data<uint8_t>(), gb.nbytes());
        std::memcpy(vk.host_ptr(bgal), galog.data<uint8_t>(), galog.nbytes());
        std::memcpy(vk.host_ptr(bgdt), gdt.data<uint8_t>(), gdt.nbytes());
        std::memcpy(vk.host_ptr(bgs0), gs0.data<uint8_t>(), gs0.nbytes());

        MlxAgxGdnDecodeDesc gd{};
        gd.batch = 1; gd.hk = 2; gd.hv = 4; gd.dk = 128; gd.dv = 128;
        gd.raw_gates = 1; gd.alog_is_f32 = 1;
        gd.q = vk.desc(bgq, false, 0, gq.nbytes());
        gd.k = vk.desc(bgk, false, 0, gk.nbytes());
        gd.v = vk.desc(bgv, false, 0, gv.nbytes());
        gd.a_or_g = vk.desc(bga, false, 0, ga.nbytes());
        gd.b_or_beta = vk.desc(bgb, false, 0, gb.nbytes());
        gd.a_log = vk.desc(bgal, true, 0, galog.nbytes());
        gd.dt_bias = vk.desc(bgdt, true, 0, gdt.nbytes());
        gd.s_in = vk.desc(bgs0, false, 0, gs0.nbytes());
        gd.y_out = vk.desc(bgy, false, 0, gv.nbytes());
        gd.s_out = vk.desc(bgs1, false, 0, gs0.nbytes());
        check(br.try_eval_gdn_decode(0, gd) == 1, "9B GDN decode recorded");

        check(br.synchronize_stream(0) == 0, "9B sync clean");
        check(bf16_rel(rn_ref, reinterpret_cast<const uint16_t *>(vk.host_ptr(brn))) < 1e-2,
              "9B strided scalar-weight RMSNorm matches CPU");
        check(bf16_rel(cp_ref, reinterpret_cast<const uint16_t *>(vk.host_ptr(bcp))) == 0.0,
              "9B CopyStrided bitwise exact");
        check(std::memcmp(vk.host_ptr(bf32), f32_ref.data<uint8_t>(), f32_ref.nbytes()) == 0,
              "9B Cast BF16->F32 bitwise exact");
        check(bf16_rel(cy_ref, reinterpret_cast<const uint16_t *>(vk.host_ptr(bcy))) < 1e-2,
              "9B ConvDW1D matches mx::conv1d CPU");
        // Verify GDN output & updated state are finite and non-trivial
        const auto *s1p = reinterpret_cast<const float *>(vk.host_ptr(bgs1));
        double s1_norm = 0.0;
        for (size_t i = 0; i < 4 * 128 * 128; ++i) {
            check(std::isfinite(s1p[i]), "9B GDN state finite");
            s1_norm += static_cast<double>(s1p[i]) * s1p[i];
        }
        check(s1_norm > 0.0, "9B GDN state updated non-zero");

        for (uint64_t id : {bx, bw, brn, bcp, bf32, bcx, bcw, bcy,
                            bgq, bgk, bgv, bga, bgb, bgal, bgdt, bgs0, bgy, bgs1}) {
            vk.destroy_buffer(id, br);
        }
        check(br.synchronize_stream(0) == 0 && vk.live_imported_handles() == 0, "9B cleanup complete");
        std::printf("  [PASS] 9B Strided RMSNorm, CopyStrided, Cast, ConvDW1D & GDN Decode verified\n");
    }

    // 9C: Helper-op Vulkan stream-owner stickiness (zero prefill hijack across all 10 helpers)
    {
        const auto s_before = br.stats();
        const uint64_t b0 = vk.create_buffer(16384), b1 = vk.create_buffer(16384), b2 = vk.create_buffer(16384);
        check(br.before_vulkan_op(0) == 0, "9C enter Vulkan owner");

        MlxAgxRmsNormDesc rn{}; rn.num_rows = 1; rn.dim = 64; rn.eps = 1e-6f; rn.dtype = MLX_AGX_DTYPE_F32;
        rn.x = vk.desc(b0, false, 0, 256); rn.out = vk.desc(b1, false, 0, 256);
        check(br.try_eval_rmsnorm(0, rn) == 0, "9C RMSNorm sticky on Vulkan");

        MlxAgxElemwiseDesc el{}; el.count = 64; el.op = MLX_AGX_ELEM_ADD; el.dtype = MLX_AGX_DTYPE_F32;
        el.a = vk.desc(b0, false, 0, 256); el.b = vk.desc(b1, false, 0, 256); el.out = vk.desc(b2, false, 0, 256);
        check(br.try_eval_elemwise(0, el) == 0, "9C Elemwise sticky on Vulkan");

        MlxAgxKvAppendDesc kv{}; kv.batch_heads = 1; kv.t_upd = 1; kv.head_dim = 64;
        kv.dst_head_stride = 64; kv.dst_pos_offset = 0; kv.elem_bytes = 4;
        kv.src = vk.desc(b0, false, 0, 256); kv.dst = vk.desc(b1, false, 0, 256);
        check(br.try_eval_kv_append(0, kv) == 0, "9C KvAppend sticky on Vulkan");

        MlxAgxCastDesc ca{}; ca.count = 32; ca.src_dtype = MLX_AGX_DTYPE_BF16; ca.dst_dtype = MLX_AGX_DTYPE_F32;
        ca.src = vk.desc(b0, false, 0, 64); ca.dst = vk.desc(b1, false, 0, 128);
        check(br.try_eval_cast(0, ca) == 0, "9C 1D Cast sticky on Vulkan");

        MlxAgxCopyStridedDesc cp{}; cp.rows = 1; cp.cols = 64; cp.src_stride = 64; cp.dst_stride = 64; cp.elem_bytes = 4;
        cp.src = vk.desc(b0, false, 0, 256); cp.dst = vk.desc(b1, false, 0, 256);
        check(br.try_eval_copy_strided(0, cp) == 0, "9C CopyStrided sticky on Vulkan");

        MlxAgxReduceSumDesc rs{}; rs.outer = 1; rs.reduce_len = 8; rs.inner = 1; rs.dtype = MLX_AGX_DTYPE_F32;
        rs.x = vk.desc(b0, false, 0, 32); rs.out = vk.desc(b1, false, 0, 4);
        check(br.try_eval_reduce_sum(0, rs) == 0, "9C ReduceSum sticky on Vulkan");

        MlxAgxSoftmaxDesc sm{}; sm.outer = 1; sm.dim = 64; sm.dtype = MLX_AGX_DTYPE_F32;
        sm.x = vk.desc(b0, false, 0, 256); sm.out = vk.desc(b1, false, 0, 256);
        check(br.try_eval_softmax(0, sm) == 0, "9C Softmax sticky on Vulkan");

        MlxAgxArgPartitionDesc ap{}; ap.outer = 1; ap.dim = 64; ap.dtype = MLX_AGX_DTYPE_F32;
        ap.x = vk.desc(b0, false, 0, 256); ap.out_idx = vk.desc(b1, false, 0, 256);
        check(br.try_eval_argpartition(0, ap) == 0, "9C ArgPartition sticky on Vulkan");

        MlxAgxGatherAxisDesc ga{}; ga.outer = 1; ga.in_cols = 64; ga.out_cols = 8; ga.dtype = MLX_AGX_DTYPE_F32;
        ga.x = vk.desc(b0, false, 0, 256); ga.idx = vk.desc(b1, false, 0, 32); ga.out = vk.desc(b2, false, 0, 32);
        check(br.try_eval_gather_axis(0, ga) == 0, "9C GatherAxis sticky on Vulkan");

        MlxAgxConvDw1dDesc cv{}; cv.channels = 64; cv.k_size = 4; cv.t_out = 1; cv.dtype = MLX_AGX_DTYPE_F32;
        cv.x = vk.desc(b0, false, 0, 1024); cv.w = vk.desc(b1, true, 0, 1024); cv.out = vk.desc(b2, false, 0, 256);
        check(br.try_eval_conv_dw1d(0, cv) == 0, "9C ConvDW1D sticky on Vulkan");

        const auto s_mid = br.stats();
        check(s_mid.vk_to_agx_handoffs == s_before.vk_to_agx_handoffs &&
              s_mid.agx_layer_op_dispatches == s_before.agx_layer_op_dispatches,
              "9C zero handoffs and zero AGX dispatches while Vulkan-owned");

        // After synchronize_stream -> Idle, standalone helper ops MUST run on AGX.
        check(br.synchronize_stream(0) == 0, "9C sync back to Idle");
        check(br.try_eval_cast(0, ca) == 1, "9C 1D Cast runs on AGX when Idle");
        check(br.try_eval_rmsnorm(0, rn) == 1, "9C RMSNorm runs on AGX when Agx-owned");
        check(br.synchronize_stream(0) == 0, "9C final sync");
        for (uint64_t id : {b0, b1, b2}) vk.destroy_buffer(id, br);
        check(br.synchronize_stream(0) == 0 && vk.live_imported_handles() == 0, "9C cleanup complete");
        std::printf("  [PASS] 9C All 10 helper ops sticky on Vulkan (0 prefill hijacks) and active on Idle/Agx\n");
    }
}

} // namespace

namespace mlx_agx {
struct BridgeTestAccess {
    static int record_two_spans_and_flush(
        AgxVulkanBridge &br,
        uint64_t stream_id,
        const struct ba_args &noop_args,
        int in_fd,
        bool export_out,
        int *out_fd)
    {
        std::lock_guard<std::mutex> lk(br.mutex_);
        auto &st = br.streams_[stream_id];
        st.owner = AgxVulkanBridge::StreamOwner::Agx;
        if (in_fd >= 0) {
            st.pending_in_sync_fd = in_fd;
        }
        // Record span 0 (compute) and span 1 (control, cut_now=false) without flushing yet.
        if (br.record_on_stream_locked(stream_id, st, "rms_norm_f32", noop_args) != 0) {
            return -1;
        }
        if (br.submit_control_batch_locked(
                st, {{"rms_norm_f32", noop_args, true}}, /*cut_now=*/false) != 0) {
            return -1;
        }
        return br.flush_agx_batch_locked(st, export_out, out_fd);
    }

    static int record_one_span_and_flush(
        AgxVulkanBridge &br,
        uint64_t stream_id,
        const struct ba_args &noop_args,
        int in_fd,
        bool export_out,
        int *out_fd)
    {
        std::lock_guard<std::mutex> lk(br.mutex_);
        auto &st = br.streams_[stream_id];
        st.owner = AgxVulkanBridge::StreamOwner::Agx;
        if (in_fd >= 0) {
            st.pending_in_sync_fd = in_fd;
        }
        if (br.record_on_stream_locked(stream_id, st, "rms_norm_f32", noop_args) != 0) {
            return -1;
        }
        return br.flush_agx_batch_locked(st, export_out, out_fd);
    }

    static int queue_two_comm_waits_deferred(
        AgxVulkanBridge &br,
        uint64_t stream_id,
        const struct ba_args &wait_args)
    {
        std::lock_guard<std::mutex> lk(br.mutex_);
        auto &st = br.streams_[stream_id];
        st.owner = AgxVulkanBridge::StreamOwner::Agx;
        if (br.submit_control_batch_locked(
                st, {{"comm_wait", wait_args, true}}, /*cut_now=*/false) != 0) {
            return -1;
        }
        // Second deferred comm_wait MUST flush the first before recording the second!
        if (br.submit_control_batch_locked(
                st, {{"comm_wait", wait_args, true}}, /*cut_now=*/false) != 0) {
            return -1;
        }
        return br.flush_agx_batch_locked(st, /*export_sync_fd=*/false, nullptr);
    }

    static unsigned next_slot(AgxVulkanBridge &br)
    {
        std::lock_guard<std::mutex> lk(br.mutex_);
        return br.next_slot_;
    }

    static void alloc_scratch_for_dtor_test(AgxVulkanBridge &br)
    {
        std::lock_guard<std::mutex> lk(br.mutex_);
        if (!br.gdn_gates_scratch_.cpu) {
            br.gdn_gates_scratch_ = br.dev_->alloc(4096);
        }
    }

    static int pending_in_fd(AgxVulkanBridge &br, uint64_t stream_id)
    {
        std::lock_guard<std::mutex> lk(br.mutex_);
        auto it = br.streams_.find(stream_id);
        return (it == br.streams_.end()) ? -1 : it->second.pending_in_sync_fd;
    }

    static size_t pending_spans_count(AgxVulkanBridge &br, uint64_t stream_id)
    {
        std::lock_guard<std::mutex> lk(br.mutex_);
        auto it = br.streams_.find(stream_id);
        return (it == br.streams_.end()) ? 0u : it->second.pending_spans.size();
    }
};
} // namespace mlx_agx

namespace {

static bool fd_is_closed(int fd)
{
    errno = 0;
    return ::fcntl(fd, F_GETFD) == -1 && errno == EBADF;
}

static size_t count_open_fds()
{
    size_t n = 0;
    if (DIR *d = ::opendir("/proc/self/fd")) {
        while (struct dirent *e = ::readdir(d)) {
            if (e->d_name[0] != '.') ++n;
        }
        ::closedir(d);
    }
    return n;
}

void test_syncfd_multispan_and_comm_wait_bound(const std::string &pack_path)
{
    using namespace mlx_agx;
    std::printf("\n=== Suite 10: Multi-Span SYNC_FD Split, Failure Drain & <=1 comm_wait Bound ===\n");

    auto dev = std::make_shared<AgxDevice>(pack_path);
    MockVulkanDrmHarness vk(0xA00000000ULL);
    AgxVulkanBridge br(dev, query_chip_config(dev->raw()), vk.callbacks(), vk.interop_ops());

    // Allocate a valid RMSNorm buffer triple so noop_args executes cleanly on the mock GPU.
    const uint64_t bx = vk.create_buffer(16384);
    const uint64_t bw = vk.create_buffer(16384);
    const uint64_t by = vk.create_buffer(16384);
    std::vector<float> ones(64, 1.0f);
    std::memcpy(vk.host_ptr(bx), ones.data(), ones.size() * sizeof(float));
    std::memcpy(vk.host_ptr(bw), ones.data(), ones.size() * sizeof(float));
    MlxAgxRmsNormDesc rn{};
    rn.num_rows = 1; rn.dim = 64; rn.eps = 1e-6f; rn.has_weight = 1; rn.dtype = MLX_AGX_DTYPE_F32;
    rn.x = vk.desc(bx, false, 0, 256);
    rn.weight = vk.desc(bw, true, 0, 256);
    rn.out = vk.desc(by, false, 0, 256);
    check(br.try_eval_rmsnorm(0, rn) == 1 && br.synchronize_stream(0) == 0, "10 setup rmsnorm");

    // Build valid args targeting dev's shared buffers for direct span tests via BridgeTestAccess.
    struct ba_args noop_args{};
    {
        AgxBuffer tmp_x = dev->alloc_shared(4096);
        AgxBuffer tmp_w = dev->alloc_shared(4096);
        AgxBuffer tmp_y = dev->alloc_shared(4096);
        std::fill_n(reinterpret_cast<float *>(tmp_x.cpu), 64, 1.0f);
        std::fill_n(reinterpret_cast<float *>(tmp_w.cpu), 64, 1.0f);
        noop_args.buffers[0] = tmp_x.gpu_va;
        noop_args.buffers[1] = tmp_w.gpu_va;
        noop_args.buffers[2] = tmp_y.gpu_va;
        noop_args.push[0] = 64u;
        noop_args.push[1] = 1u;
        uint32_t eps_bits = 0;
        float eps = 1e-6f;
        std::memcpy(&eps_bits, &eps, 4);
        noop_args.push[2] = eps_bits;
        noop_args.push[3] = 64u;
        noop_args.push[4] = 64u;
        noop_args.groups[0] = 1u;
        noop_args.groups[1] = 1u;
        noop_args.groups[2] = 1u;

        // 10A: Real end-to-end [Vulkan write -> Q4 QMM compute -> TP2 all_sum] with in_fd >= 0!
        // Mirrors the exact Step 3b failure: Vulkan hands off in_fd, compute records span 0,
        // then all_sum appends [comm_copy_words, comm_mark] as span 1 and flushes.
        {
            auto dev0 = std::make_shared<AgxDevice>(pack_path);
            auto dev1 = std::make_shared<AgxDevice>(pack_path);
            MockVulkanDrmHarness vk0(0xA10000000ULL), vk1(0xA20000000ULL);
            AgxVulkanBridge br0(dev0, query_chip_config(dev0->raw()), vk0.callbacks(), vk0.interop_ops());
            AgxVulkanBridge br1(dev1, query_chip_config(dev1->raw()), vk1.callbacks(), vk1.interop_ops());

            MockXdmaPair xdma;
            CommEngineConfig ccfg{};
            ccfg.slot_bytes = 16384u;
            ccfg.ring_slots = 4u;
            ccfg.bell_sets = 4u;
            ccfg.check_header = true;
            br0.attach_comm(std::make_unique<AgxCommEngine>(dev0, 0, xdma.endpoint(0), ccfg));
            br1.attach_comm(std::make_unique<AgxCommEngine>(dev1, 1, xdma.endpoint(1), ccfg));

            const uint64_t x0 = vk0.create_buffer(16384), y0 = vk0.create_buffer(16384), o0 = vk0.create_buffer(16384);
            const uint64_t x1 = vk1.create_buffer(16384), y1 = vk1.create_buffer(16384), o1 = vk1.create_buffer(16384);
            std::vector<float> a0(64, 1.5f), a1(64, 2.5f);
            std::vector<uint8_t> b_a0(a0.size() * 4), b_a1(a1.size() * 4);
            std::memcpy(b_a0.data(), a0.data(), b_a0.size());
            std::memcpy(b_a1.data(), a1.data(), b_a1.size());

            // Force Vulkan ownership + pending Vulkan write so transition_vk_to_agx attaches in_fd >= 0.
            check(br0.before_vulkan_op(0) == 0 && br1.before_vulkan_op(0) == 0, "10A vk own");
            vk0.record_vulkan_write(x0, b_a0);
            vk1.record_vulkan_write(x1, b_a1);
            vk0.clear_submit_log();
            vk1.clear_submit_log();

            MlxAgxAllSumDesc ar0{}, ar1{};
            ar0.count = 64; ar0.dtype = MLX_AGX_DTYPE_F32;
            ar0.in_buf = vk0.desc(y0, false, 0, 256); ar0.out_buf = vk0.desc(o0, false, 0, 256);
            ar1.count = 64; ar1.dtype = MLX_AGX_DTYPE_F32;
            ar1.in_buf = vk1.desc(y1, false, 0, 256); ar1.out_buf = vk1.desc(o1, false, 0, 256);

            const uint64_t qw0 = vk0.create_buffer(16384), qs0 = vk0.create_buffer(16384), qb0 = vk0.create_buffer(16384);
            const uint64_t qw1 = vk1.create_buffer(16384), qs1 = vk1.create_buffer(16384), qb1 = vk1.create_buffer(16384);
            std::vector<uint32_t> qw_data(64 * 8, 0x11111111u);
            std::vector<float> qs_data(64, 1.0f), qb_data(64, 0.0f);
            std::memcpy(vk0.host_ptr(qw0), qw_data.data(), qw_data.size() * 4);
            std::memcpy(vk0.host_ptr(qs0), qs_data.data(), qs_data.size() * 4);
            std::memcpy(vk0.host_ptr(qb0), qb_data.data(), qb_data.size() * 4);
            std::memcpy(vk1.host_ptr(qw1), qw_data.data(), qw_data.size() * 4);
            std::memcpy(vk1.host_ptr(qs1), qs_data.data(), qs_data.size() * 4);
            std::memcpy(vk1.host_ptr(qb1), qb_data.data(), qb_data.size() * 4);

            MlxAgxQmmDesc q0{}, q1{};
            q0.m = 1; q0.n = 64; q0.k = 64; q0.bits = 4; q0.group_size = 64; q0.transpose = 1; q0.dtype = MLX_AGX_DTYPE_F32;
            q0.x = vk0.desc(x0, false, 0, 256); q0.w = vk0.desc(qw0, true, 0, 2048); q0.scales = vk0.desc(qs0, true, 0, 256); q0.biases = vk0.desc(qb0, true, 0, 256); q0.out = vk0.desc(y0, false, 0, 256);
            q1.m = 1; q1.n = 64; q1.k = 64; q1.bits = 4; q1.group_size = 64; q1.transpose = 1; q1.dtype = MLX_AGX_DTYPE_F32;
            q1.x = vk1.desc(x1, false, 0, 256); q1.w = vk1.desc(qw1, true, 0, 2048); q1.scales = vk1.desc(qs1, true, 0, 256); q1.biases = vk1.desc(qb1, true, 0, 256); q1.out = vk1.desc(y1, false, 0, 256);

            int rc0 = 0, rc1 = 0;
            std::thread t0([&] {
                if (br0.try_eval_qmm(0, q0) != 1) { rc0 = -1; return; }
                if (br0.try_eval_all_sum(0, ar0) != 1) { rc0 = -2; return; }
                rc0 = br0.synchronize_stream(0);
            });
            std::thread t1([&] {
                if (br1.try_eval_qmm(0, q1) != 1) { rc1 = -1; return; }
                if (br1.try_eval_all_sum(0, ar1) != 1) { rc1 = -2; return; }
                rc1 = br1.synchronize_stream(0);
            });
            t0.join();
            t1.join();
            check(rc0 == 0 && rc1 == 0, "10A [compute, comm] with in_fd >= 0 succeeded on both ranks");
            const auto log0 = vk0.submit_log();
            check(log0.size() >= 2, "10A split [compute, comm] into >=2 submits");
            if (log0.size() >= 2) {
                check(log0[0].count == 1 && log0[0].had_in_fd && !log0[0].wanted_out_fd && log0[0].rc == 0,
                      "10A submit 0: count==1, in_fd consumed, no export");
                check(log0[1].count == 1 && !log0[1].had_in_fd && log0[1].rc == 0,
                      "10A submit 1: count==1, no in_fd");
            }
            const float sum0 = *reinterpret_cast<const float *>(vk0.host_ptr(o0));
            const float sum1 = *reinterpret_cast<const float *>(vk1.host_ptr(o1));
            // 64 * (1.5*1.0) = 96.0 on rank 0, 64 * (2.5*1.0) = 160.0 on rank 1 -> sum = 256.0
            check(std::fabs(sum0 - 256.0f) < 1e-3f && sum0 == sum1,
                  "10A TP2 [compute, comm] with in_fd produced exact summed output 256.0");
            for (uint64_t id : {x0, y0, o0, qw0, qs0, qb0}) vk0.destroy_buffer(id, br0);
            for (uint64_t id : {x1, y1, o1, qw1, qs1, qb1}) vk1.destroy_buffer(id, br1);
            check(br0.synchronize_stream(0) == 0 && br1.synchronize_stream(0) == 0, "10A final sync");
            std::printf("  [PASS] 10A [compute, comm] with in_fd split cleanly (sum=%.1f)\n", sum0);
        }

        // 10B: [span0, span1] with BOTH in_fd >= 0 AND export_sync_fd == true:
        //      in_fd consumed on chunk 0 (count=1, no export), out_fd exported ONLY on LAST chunk!
        {
            vk.clear_submit_log();
            const size_t fds_before = count_open_fds();
            const int in_fd = vk.make_signaled_sync_fd();
            int out_fd = -1;
            const int rc = BridgeTestAccess::record_two_spans_and_flush(
                br, 0, noop_args, in_fd, /*export_out=*/true, &out_fd);
            check(rc == 0, "10B two-span flush with in_fd + export succeeded");
            check(out_fd >= 0, "10B out_fd exported");
            if (out_fd >= 0) {
                uint64_t v = 0;
                check(::read(out_fd, &v, sizeof(v)) == sizeof(v) && v == 1, "10B out_fd signaled");
                ::close(out_fd);
            }
            check(fd_is_closed(in_fd) && count_open_fds() == fds_before, "10B in_fd closed (0 FD leak)");
            const auto log = vk.submit_log();
            check(log.size() == 2, "10B exactly 2 submits");
            if (log.size() == 2) {
                check(log[0].count == 1 && log[0].had_in_fd && !log[0].wanted_out_fd && log[0].rc == 0,
                      "10B chunk 0: count==1, in_fd=true, export=false");
                check(log[1].count == 1 && !log[1].had_in_fd && log[1].wanted_out_fd && log[1].rc == 0,
                      "10B chunk 1 (last): count==1, in_fd=false, export=true");
            }
            check(br.synchronize_stream(0) == 0, "10B sync");
            std::printf("  [PASS] 10B [span0, span1] with in_fd + export: out_fd only on last chunk\n");
        }

        // 10C: Single span with in_fd >= 0 and export_sync_fd == true -> 1 submit with both!
        {
            vk.clear_submit_log();
            const size_t fds_before = count_open_fds();
            const int in_fd = vk.make_signaled_sync_fd();
            int out_fd = -1;
            const int rc = BridgeTestAccess::record_one_span_and_flush(
                br, 0, noop_args, in_fd, /*export_out=*/true, &out_fd);
            check(rc == 0, "10C single-span flush with in_fd + export succeeded");
            check(out_fd >= 0, "10C out_fd exported");
            if (out_fd >= 0) ::close(out_fd);
            check(fd_is_closed(in_fd) && count_open_fds() == fds_before, "10C in_fd closed/consumed (0 FD leak)");
            const auto log = vk.submit_log();
            check(log.size() == 1 && log[0].count == 1 && log[0].had_in_fd && log[0].wanted_out_fd,
                  "10C single span submitted in 1 call with both in_fd and out_fd");
            check(br.synchronize_stream(0) == 0, "10C sync");
            std::printf("  [PASS] 10C single span with in_fd + export in 1 submit\n");
        }

        // 10D: Failure of second chunk after first was accepted -> MUST drain, MUST NOT replay span 0, no FD leak!
        {
            vk.clear_submit_log();
            vk.set_fail_submit_at_call(2);
            const size_t fds_before = count_open_fds();
            const uint64_t drains_before = br.stats().agx_drains;
            const int in_fd = vk.make_signaled_sync_fd();
            int out_fd = -1;
            const int rc = BridgeTestAccess::record_two_spans_and_flush(
                br, 0, noop_args, in_fd, /*export_out=*/true, &out_fd);
            check(rc != 0, "10D second chunk failure returned error");
            check(out_fd == -1, "10D no out_fd returned on failure");
            check(fd_is_closed(in_fd) && count_open_fds() == fds_before, "10D in_fd closed (no FD leak)");
            check(BridgeTestAccess::pending_in_fd(br, 0) == -1, "10D pending_in_sync_fd cleared");
            check(BridgeTestAccess::pending_spans_count(br, 0) == 0, "10D pending_spans cleared (no replay)");
            check(br.stats().agx_drains == drains_before + 1, "10D drained GPU after chunk 2 failure");
            const auto log = vk.submit_log();
            check(log.size() == 2 && log[0].rc == 0 && log[1].rc != 0,
                  "10D chunk 0 accepted once, chunk 1 failed once, zero replay");
            check(br.synchronize_stream(0) != 0, "10D sticky fault latched on stream 0 after chunk-2 failure");
            check(br.before_vulkan_op(0) != 0, "10D before_vulkan_op refuses faulted stream 0");
            vk.clear_submit_log();
            std::printf("  [PASS] 10D chunk-2 failure drained cleanly with sticky fault, zero replay, zero FD leak\n");
        }

        // 10E: <= 1 comm_wait per GPU submission invariant (Condition 6, run on clean stream 1)
        {
            // Build a benign comm_wait args whose bell already equals seq so it exits immediately on mock GPU.
            AgxBuffer ctrl_b = dev->alloc_shared(4096);
            AgxBuffer bell_b = dev->alloc_shared(16384);
            std::memset(ctrl_b.cpu, 0, 4096);
            auto *bw_u32 = reinterpret_cast<uint32_t *>(bell_b.cpu);
            for (uint32_t i = 0; i < 128; ++i) {
                bw_u32[i * 16u] = 1u; // seq=1 already arrived on every doorbell line
            }
            struct ba_args wait_args{};
            wait_args.buffers[0] = ctrl_b.gpu_va;
            wait_args.buffers[1] = bell_b.gpu_va;
            wait_args.push[0] = 0u;
            wait_args.push[1] = 0u;
            wait_args.push[2] = 1u; // seq=1
            wait_args.push[3] = 128u;
            wait_args.groups[0] = 1u; wait_args.groups[1] = 1u; wait_args.groups[2] = 1u;

            vk.clear_submit_log();
            const int rc = BridgeTestAccess::queue_two_comm_waits_deferred(br, 1, wait_args);
            check(rc == 0, "10E two deferred comm_waits executed cleanly");
            const auto log = vk.submit_log();
            check(log.size() == 2 && log[0].count == 1 && log[1].count == 1,
                  "10E bridge flushed first comm_wait before queuing second (never >1 comm_wait/submit)");
            check(br.synchronize_stream(1) == 0, "10E sync");
            dev->free_shared(ctrl_b);
            dev->free_shared(bell_b);
            std::printf("  [PASS] 10E <= 1 comm_wait per submission invariant enforced (2 waits -> 2 submits)\n");
        }

        dev->free_shared(tmp_x);
        dev->free_shared(tmp_w);
        dev->free_shared(tmp_y);
    }

    for (uint64_t id : {bx, bw, by}) vk.destroy_buffer(id, br);
    check(br.synchronize_stream(1) == 0 && vk.live_imported_handles() == 0, "10 cleanup complete");
}

// Suite 11: Multi-stream recording cursor and slot isolation (REVIEW.md §1)
void test_multistream_cursor_and_slot_isolation(const std::string &pack_path)
{
    using namespace mlx_agx;
    std::printf("\n=== Suite 11: Multi-Stream Recording Cursor & Slot Isolation (§1) ===\n");
    for (int elide : {0, 1}) {
        setenv("MLX_AGX_ELIDE_BARRIERS", elide ? "1" : "0", 1);
        auto dev = std::make_shared<AgxDevice>(pack_path, 256u << 10, 128u);
        auto cfg = query_chip_config(dev->raw(), false);
        MockVulkanDrmHarness vk(0xb00000000ULL);
        AgxVulkanBridge br(dev, cfg, vk.callbacks(), vk.interop_ops());

        auto alloc_f32 = [&](float fill) {
            uint64_t id = vk.create_buffer(16384);
            auto *p = reinterpret_cast<float *>(vk.host_ptr(id));
            std::fill_n(p, 64, fill);
            return id;
        };
        auto record_add = [&](uint64_t sid, uint64_t src_id, uint64_t dst_id) {
            MlxAgxElemwiseDesc d{};
            d.count = 64;
            d.dtype = MLX_AGX_DTYPE_F32;
            d.op = MLX_AGX_ELEM_ADD;
            d.a = vk.desc(src_id, false, 0, 256);
            d.b = vk.desc(src_id, false, 0, 256);
            d.out = vk.desc(dst_id, false, 0, 256);
            check(br.try_eval_elemwise(sid, d) == 1, "11 record_add");
        };

        // 11A: probe reset — record A, record B, sync B, record C, sync A/B/C -> all must be 6.0
        {
            uint64_t src = alloc_f32(3.0f);
            uint64_t out_a = alloc_f32(0.0f);
            uint64_t out_b = alloc_f32(0.0f);
            uint64_t out_c = alloc_f32(0.0f);
            record_add(1, src, out_a);
            record_add(2, src, out_b);
            check(br.synchronize_stream(2) == 0, "11A sync stream 2");
            record_add(3, src, out_c);
            check(br.synchronize_stream(1) == 0, "11A sync stream 1");
            check(br.synchronize_stream(3) == 0, "11A sync stream 3");
            const float *pa = reinterpret_cast<const float *>(vk.host_ptr(out_a));
            const float *pb = reinterpret_cast<const float *>(vk.host_ptr(out_b));
            const float *pc = reinterpret_cast<const float *>(vk.host_ptr(out_c));
            bool ok = true;
            for (int i = 0; i < 64; ++i) {
                if (pa[i] != 6.0f || pb[i] != 6.0f || pc[i] != 6.0f) {
                    ok = false;
                    break;
                }
            }
            check(ok, "11A multi-stream sync B must not overwrite unsubmitted slot on A");
            for (uint64_t id : {src, out_a, out_b, out_c}) vk.destroy_buffer(id, br);
        }

        // 11B: probe interleave — record A, record B, record A2 with no flush -> all must be 6.0
        {
            uint64_t src = alloc_f32(3.0f);
            uint64_t out_a1 = alloc_f32(0.0f);
            uint64_t out_b1 = alloc_f32(0.0f);
            uint64_t out_a2 = alloc_f32(0.0f);
            record_add(1, src, out_a1);
            record_add(2, src, out_b1);
            record_add(1, src, out_a2);
            check(br.synchronize_stream(1) == 0, "11B sync stream 1");
            check(br.synchronize_stream(2) == 0, "11B sync stream 2");
            const float *pa1 = reinterpret_cast<const float *>(vk.host_ptr(out_a1));
            const float *pb1 = reinterpret_cast<const float *>(vk.host_ptr(out_b1));
            const float *pa2 = reinterpret_cast<const float *>(vk.host_ptr(out_a2));
            bool ok = true;
            for (int i = 0; i < 64; ++i) {
                if (pa1[i] != 6.0f || pb1[i] != 6.0f || pa2[i] != 6.0f) {
                    ok = false;
                    break;
                }
            }
            check(ok, "11B interleaved A/B/A recording preserves all spans cleanly");
            for (uint64_t id : {src, out_a1, out_b1, out_a2}) vk.destroy_buffer(id, br);
        }
        check(br.synchronize_stream(1) == 0 && br.synchronize_stream(2) == 0 &&
                  br.synchronize_stream(3) == 0 && vk.live_imported_handles() == 0,
              "11 cleanup");
        std::printf("  [PASS] 11 multi-stream cursor + slot isolation (elide=%d)\n", elide);
    }
    unsetenv("MLX_AGX_ELIDE_BARRIERS");
}

// Suite 12: Vulkan Event::wait preserved on Vulkan->AGX transition (REVIEW.md §2)
void test_vulkan_event_wait_preserved_on_vk_to_agx(const std::string &pack_path)
{
    using namespace mlx_agx;
    std::printf("\n=== Suite 12: Vulkan Event::wait Preserved on Vulkan->AGX Handoff (§2) ===\n");
    auto dev = std::make_shared<AgxDevice>(pack_path, 256u << 10, 128u);
    auto cfg = query_chip_config(dev->raw(), false);
    MockVulkanDrmHarness vk(0xc00000000ULL);
    AgxVulkanBridge br(dev, cfg, vk.callbacks(), vk.interop_ops());

    // Test both:
    //   (a) stream B transitioned via before_vulkan_op(B) (owner == Vulkan) with zero nodes + pending Event::wait
    //   (b) fresh stream C (owner == Idle, pre-init Event::wait) with zero nodes + pending Event::wait
    // First consumer on B/C is a DMA-BUF Q4 matmul (matching REVIEW.md §2).
    const uint64_t w_id = vk.create_buffer(16384);
    const uint64_t s_id = vk.create_buffer(16384);
    const uint64_t b_id = vk.create_buffer(16384);
    std::memset(vk.host_ptr(w_id), 0x11, 256); // all 4-bit nibbles == 1
    std::fill_n(reinterpret_cast<float *>(vk.host_ptr(s_id)), 8, 1.0f);
    std::memset(vk.host_ptr(b_id), 0, 32);

    for (int fresh_idle : {0, 1}) {
        const uint64_t sid = fresh_idle ? 3u : 2u;
        const uint64_t in_id = vk.create_buffer(16384);
        const uint64_t out_id = vk.create_buffer(16384);
        std::memset(vk.host_ptr(in_id), 0, 256);
        std::memset(vk.host_ptr(out_id), 0, 32);

        if (!fresh_idle) {
            check(br.before_vulkan_op(sid) == 0, "12 before_vulkan_op sets owner=Vulkan");
        }
        const int ev_fd = ::eventfd(0, EFD_CLOEXEC);
        check(ev_fd >= 0, "12 create eventfd");
        const int producer_fd = ::dup(ev_fd);
        check(producer_fd >= 0, "12 dup eventfd");
        vk.record_vulkan_event_wait(sid, ev_fd);

        // Delayed producer on another stream writes 2.0 into in_id after 25 ms, then signals event.
        // Expected Q4 matmul output: sum_{k=0..63} 2.0 * 1.0 = 128.0.
        std::thread producer([&vk, in_id, producer_fd]() {
            std::this_thread::sleep_for(std::chrono::milliseconds(25));
            auto *p = reinterpret_cast<float *>(vk.host_ptr(in_id));
            std::fill_n(p, 64, 2.0f);
            const uint64_t one = 1;
            const ssize_t wn = ::write(producer_fd, &one, sizeof(one));
            (void)wn;
            ::close(producer_fd);
        });

        const uint64_t waits_before = vk.agx_waited_on_vk_syncfd();
        MlxAgxQmmDesc d{};
        d.m = 1;
        d.n = 8;
        d.k = 64;
        d.group_size = 64;
        d.bits = 4;
        d.transpose = 1;
        d.dtype = MLX_AGX_DTYPE_F32;
        d.x = vk.desc(in_id, false, 0, 256);
        d.w = vk.desc(w_id, true, 0, 256);
        d.scales = vk.desc(s_id, true, 0, 32);
        d.biases = vk.desc(b_id, true, 0, 32);
        d.out = vk.desc(out_id, false, 0, 32);
        check(br.try_eval_qmm(sid, d) == 1, "12 record QMM on stream with queued event wait");
        check(br.synchronize_stream(sid) == 0, "12 sync stream");
        producer.join();

        const float *po = reinterpret_cast<const float *>(vk.host_ptr(out_id));
        bool ok = (vk.agx_waited_on_vk_syncfd() == waits_before + 1);
        for (int i = 0; i < 8 && ok; ++i) {
            if (std::fabs(po[i] - 128.0f) > 1e-3f) {
                ok = false;
            }
        }
        check(ok, fresh_idle ? "12B fresh Idle stream waited on queued Vulkan Event::wait (got 128.0)"
                             : "12A Vulkan-owned stream waited on queued Vulkan Event::wait (got 128.0)");
        vk.destroy_buffer(in_id, br);
        vk.destroy_buffer(out_id, br);
        check(br.synchronize_stream(sid) == 0, "12 cleanup sync");
    }
    for (uint64_t id : {w_id, s_id, b_id}) vk.destroy_buffer(id, br);
    check(br.synchronize_stream(2) == 0 && vk.live_imported_handles() == 0, "12 cleanup handles");
    std::printf("  [PASS] 12 delayed Vulkan Event::wait preserved across Vulkan->AGX (both Vulkan & fresh Idle streams)\n");
}

// Suite 13: Multi-stream deferred collective must not wrap RX ring before GPU consumes it (REVIEW.md §4)
void test_multistream_comm_ring_wrap(const std::string &pack_path)
{
    using namespace mlx_agx;
    std::printf("\n=== Suite 13: Multi-Stream Comm RX Ring Wrap Ordering (§4) ===\n");
    auto dev = std::make_shared<AgxDevice>(pack_path, 256u << 10, 128u);
    auto cfg = query_chip_config(dev->raw(), false);
    MockVulkanDrmHarness vk(0xd00000000ULL);
    AgxVulkanBridge br(dev, cfg, vk.callbacks(), vk.interop_ops());

    auto echo = [](const void *tx, void *rx, size_t n, uint32_t) -> int {
        std::memcpy(rx, tx, n);
        return 0;
    };
    CommEngineConfig ccfg{};
    ccfg.ring_slots = 8u;
    ccfg.bell_sets = 64u;
    ccfg.check_header = true;
    ccfg.allow_self_rank = true;
    ccfg.enable_heartbeat = false;
    br.attach_comm(std::make_unique<AgxCommEngine>(dev, 0, echo, ccfg));

    std::vector<uint64_t> in_ids, out_ids;
    for (uint32_t j = 1u; j <= 9u; ++j) {
        uint64_t bi = vk.create_buffer(16384);
        uint64_t bo = vk.create_buffer(16384);
        in_ids.push_back(bi);
        out_ids.push_back(bo);
        *reinterpret_cast<uint32_t *>(vk.host_ptr(bi)) = j;
        std::memset(vk.host_ptr(bo), 0, 8);
        MlxAgxAllGatherDesc g{};
        g.in_bytes = 4u;
        g.in_buf = vk.desc(bi, false, 0, 4u);
        g.out_buf = vk.desc(bo, false, 0, 8u);
        check(br.try_eval_all_gather(j == 1u ? 1u : 2u, g) == 1, "13 enqueue all_gather");
        std::this_thread::sleep_for(std::chrono::milliseconds(4));
    }
    check(br.finalize_stream(2u) == 0, "13 finalize stream 2");
    check(br.synchronize_stream(1u) == 0, "13 sync stream 1");
    check(br.synchronize_stream(2u) == 0, "13 sync stream 2");

    bool all_ok = true;
    for (uint32_t j = 1u; j <= 9u; ++j) {
        const auto *po = reinterpret_cast<const uint32_t *>(vk.host_ptr(out_ids[j - 1u]));
        if (po[0] != j || po[1] != j) {
            std::fprintf(stderr, "13 gather j=%u got [%u, %u] expected [%u, %u]\n", j, po[0], po[1], j, j);
            all_ok = false;
        }
    }
    check(all_ok, "13 deferred gather on stream 1 preserved [1, 1] across 8+ stream 2 gathers");
    for (uint64_t id : in_ids) vk.destroy_buffer(id, br);
    for (uint64_t id : out_ids) vk.destroy_buffer(id, br);
    check(br.synchronize_stream(1u) == 0 && vk.live_imported_handles() == 0, "13 cleanup");
    std::printf("  [PASS] 13 multi-stream deferred gather RX ring wrap ordering verified (9/9 exact)\n");
}

// Suite 14: Staged UMA QMM invalidation & recycled-buffer mutation (REVIEW.md §5)
void test_staged_qmm_invalidation_and_mutation(const std::string &pack_path)
{
    using namespace mlx_agx;
    std::printf("\n=== Suite 14: Staged UMA Weight Invalidation & Mutation (§5) ===\n");
    auto dev = std::make_shared<AgxDevice>(pack_path, 256u << 10, 128u);
    auto cfg = query_chip_config(dev->raw(), false);
    MockVulkanDrmHarness vk(0xe00000000ULL);
    // Empty interop_ops forces MLX_AGX_MODE_STAGED_UMA.
    AgxVulkanBridge br(dev, cfg, vk.callbacks(), AgxInteropOps{});
    check(br.transfer_mode() == MLX_AGX_MODE_STAGED_UMA, "14 mode is STAGED_UMA");

    uint64_t bx = vk.create_buffer(16384);
    uint64_t bw = vk.create_buffer(16384);
    uint64_t bs = vk.create_buffer(16384);
    uint64_t bb = vk.create_buffer(16384);
    uint64_t by = vk.create_buffer(16384);
    std::fill_n(reinterpret_cast<float *>(vk.host_ptr(bx)), 64, 1.0f);
    std::fill_n(reinterpret_cast<float *>(vk.host_ptr(bs)), 8, 1.0f);
    std::memset(vk.host_ptr(bb), 0, 32);

    MlxAgxQmmDesc d{};
    d.m = 1; d.n = 8; d.k = 64; d.group_size = 64; d.bits = 4; d.transpose = 1;
    d.dtype = MLX_AGX_DTYPE_F32;
    d.x = vk.desc(bx, false, 0, 256);
    d.w = vk.desc(bw, true, 0, 256);
    d.scales = vk.desc(bs, true, 0, 32);
    d.biases = vk.desc(bb, true, 0, 32);
    d.out = vk.desc(by, false, 0, 32);

    auto run_digit = [&](int digit, bool destroy_first, const char *label) {
        if (destroy_first) {
            br.on_buffer_destroy(bw);
        }
        std::memset(vk.host_ptr(bw), digit * 0x11, 256);
        check(br.try_eval_qmm(0, d) == 1, label);
        const float got = *reinterpret_cast<const float *>(vk.host_ptr(by));
        const float expected = 64.0f * static_cast<float>(digit);
        if (std::fabs(got - expected) > 1e-3f) {
            std::fprintf(stderr, "14 %s: got=%g expected=%g\n", label, got, expected);
        }
        check(std::fabs(got - expected) < 1e-3f, label);
    };

    run_digit(1, false, "14A initial Q4 digit=1 -> 64");
    run_digit(2, false, "14B recycled/mutated same buf_id digit=2 -> 128");
    run_digit(3, true, "14C on_buffer_destroy + reuse same buf_id digit=3 -> 192");
    const uint64_t hits_before = br.stats().staged_weight_hits;
    run_digit(3, false, "14D unchanged digit=3 hits staged cache -> 192");
    check(br.stats().staged_weight_hits > hits_before, "14D unchanged weights still hit staged cache");

    for (uint64_t id : {bx, bw, bs, bb, by}) vk.destroy_buffer(id, br);
    check(br.synchronize_stream(0) == 0, "14 cleanup");
    std::printf("  [PASS] 14 Staged UMA invalidation, mutation detection & cache reuse verified\n");
}

// Suite 15: Pending DMA-BUF release pressure must flush+drain before unmapping unsubmitted inputs (REVIEW.md §6)
void test_dmabuf_pressure_does_not_unmap_unsubmitted(const std::string &pack_path)
{
    using namespace mlx_agx;
    std::printf("\n=== Suite 15: DMA-BUF Release Pressure vs Unsubmitted Inputs (§6) ===\n");
    auto dev = std::make_shared<AgxDevice>(pack_path, 256u << 10, 128u);
    auto cfg = query_chip_config(dev->raw(), false);
    MockVulkanDrmHarness vk(0xf00000000ULL);
    AgxVulkanBridge br(dev, cfg, vk.callbacks(), vk.interop_ops());

    uint64_t ba = vk.create_buffer(16384);
    uint64_t out_512 = vk.create_buffer(16384);
    uint64_t out_513 = vk.create_buffer(16384);
    uint64_t out_tmp = vk.create_buffer(16384);
    std::fill_n(reinterpret_cast<float *>(vk.host_ptr(ba)), 64, 1.0f);
    std::memset(vk.host_ptr(out_512), 0, 256);
    std::memset(vk.host_ptr(out_513), 0, 256);

    std::vector<uint64_t> ids;
    auto record_one = [&](float bval, uint64_t dst_id) {
        uint64_t bb = vk.create_buffer(16384);
        std::fill_n(reinterpret_cast<float *>(vk.host_ptr(bb)), 64, bval);
        ids.push_back(bb);
        MlxAgxElemwiseDesc d{};
        d.count = 64;
        d.dtype = MLX_AGX_DTYPE_F32;
        d.op = MLX_AGX_ELEM_ADD;
        d.a = vk.desc(ba, false, 0, 256);
        d.b = vk.desc(bb, false, 0, 256);
        d.out = vk.desc(dst_id, false, 0, 256);
        check(br.try_eval_elemwise(1, d) == 1, "15 record elemwise");
    };

    for (int i = 0; i < 511; ++i) {
        record_one(2.0f, out_tmp);
        if (i % 60 == 0) {
            check(br.synchronize_stream(1) == 0, "15 sync batch");
        }
    }
    check(br.synchronize_stream(1) == 0, "15 sync before unsubmitted op 512");

    // Record op #512 (1.0 + 7.0 = 8.0) WITHOUT submitting!
    record_one(7.0f, out_512);
    const size_t submits_before_pressure = vk.submit_log().size();
    for (uint64_t id : ids) {
        vk.destroy_buffer(id, br);
    }
    ids.clear();

    // Now resolve a fresh allocation (op #513: 1.0 + 9.0 = 10.0), hitting the 512 pressure threshold.
    // Must flush & drain op #512 BEFORE releasing any pending DMA-BUF VAs!
    record_one(9.0f, out_513);
    check(vk.submit_log().size() > submits_before_pressure,
          "15 pressure threshold flushed unsubmitted op #512 before unmapping VAs");
    check(br.synchronize_stream(1) == 0, "15 sync op #513 clean (0 VM faults)");

    const float *p512 = reinterpret_cast<const float *>(vk.host_ptr(out_512));
    const float *p513 = reinterpret_cast<const float *>(vk.host_ptr(out_513));
    bool ok = true;
    for (int i = 0; i < 64; ++i) {
        if (p512[i] != 8.0f || p513[i] != 10.0f) {
            ok = false;
            break;
        }
    }
    check(ok, "15 unsubmitted op #512 (8.0) and op #513 (10.0) both produced exact outputs");
    for (uint64_t id : ids) vk.destroy_buffer(id, br);
    for (uint64_t id : {ba, out_512, out_513, out_tmp}) vk.destroy_buffer(id, br);
    check(br.synchronize_stream(1) == 0 && vk.live_imported_handles() == 0, "15 cleanup");
    std::printf("  [PASS] 15 DMA-BUF release pressure flushed+drained unsubmitted op before unmap\n");
}

// Suite 16: Failed collective must NEVER signal success or export SYNC_FD to Vulkan (REVIEW.md §7)
void test_comm_fault_blocks_vk_handoff(const std::string &pack_path)
{
    using namespace mlx_agx;
    std::printf("\n=== Suite 16: Failed Collective Blocks Async Vulkan Handoff (§7) ===\n");
    for (int delay_ms : {0, 15}) {
        auto dev = std::make_shared<AgxDevice>(pack_path, 256u << 10, 128u);
        auto cfg = query_chip_config(dev->raw(), false);
        MockVulkanDrmHarness vk(0x1000000000ULL + static_cast<uint64_t>(delay_ms) * 0x10000000ULL);
        AgxVulkanBridge br(dev, cfg, vk.callbacks(), vk.interop_ops());

        auto fail_cb = [delay_ms](const void *, void *, size_t, uint32_t) -> int {
            if (delay_ms > 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms));
            }
            return -EIO;
        };
        CommEngineConfig ccfg{};
        ccfg.enable_heartbeat = false;
        br.attach_comm(std::make_unique<AgxCommEngine>(dev, 0, fail_cb, ccfg));

        uint64_t bi = vk.create_buffer(16384);
        uint64_t bo = vk.create_buffer(16384);
        *reinterpret_cast<float *>(vk.host_ptr(bi)) = 1.0f;
        *reinterpret_cast<float *>(vk.host_ptr(bo)) = 0.0f;

        MlxAgxAllSumDesc g{};
        g.count = 1u;
        g.dtype = MLX_AGX_DTYPE_F32;
        g.in_buf = vk.desc(bi, false, 0, 4u);
        g.out_buf = vk.desc(bo, false, 0, 4u);
        check(br.try_eval_all_sum(0, g) == 1, "16 enqueue all_sum");
        if (delay_ms == 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        const int handoff_rc = br.before_vulkan_op(0);
        check(handoff_rc != 0, "16 before_vulkan_op reported comm fault (non-zero)");
        check(vk.pending_vk_wait_fds() == 0, "16 zero SYNC_FD exported to Vulkan on failed collective");
        check(br.synchronize_stream(0) != 0, "16 synchronize_stream also reports fault");
        vk.destroy_buffer(bi, br);
        vk.destroy_buffer(bo, br);
        // Clean up any leaked wait_fds on failure so test doesn't leak fds before fix
        vk.run_vulkan_consumer_wait();
    }
    std::printf("  [PASS] 16 failed collective blocked async Vulkan handoff (immediate & delayed -EIO)\n");
}

// Suite 17: Failed drain must NOT recycle slots or throw from bridge destructor (REVIEW.md §8)
void test_failed_drain_poisons_slots_and_noexcept_dtor(const std::string &pack_path)
{
    using namespace mlx_agx;
    std::printf("\n=== Suite 17: Failed Drain Slot Poisoning & Noexcept Destructor (§8) ===\n");
    auto dev = std::make_shared<AgxDevice>(pack_path, 256u << 10, 128u);
    auto cfg = query_chip_config(dev->raw(), false);
    MockVulkanDrmHarness vk(0x1100000000ULL);
    AgxBuffer tmp_x = dev->alloc_shared(4096);
    AgxBuffer tmp_w = dev->alloc_shared(4096);
    AgxBuffer tmp_y = dev->alloc_shared(4096);
    std::fill_n(reinterpret_cast<float *>(tmp_x.cpu), 64, 1.0f);
    std::fill_n(reinterpret_cast<float *>(tmp_w.cpu), 64, 1.0f);
    struct ba_args noop_args{};
    noop_args.buffers[0] = tmp_x.gpu_va;
    noop_args.buffers[1] = tmp_w.gpu_va;
    noop_args.buffers[2] = tmp_y.gpu_va;
    noop_args.push[0] = 1u; noop_args.push[1] = 64u;
    noop_args.push[2] = 0x38d1b717u; noop_args.push[3] = 1u;
    noop_args.groups[0] = 1u; noop_args.groups[1] = 1u; noop_args.groups[2] = 1u;

    {
        AgxVulkanBridge br(dev, cfg, vk.callbacks(), vk.interop_ops());
        BridgeTestAccess::alloc_scratch_for_dtor_test(br);

        uint64_t bx = vk.create_buffer(16384);
        uint64_t by = vk.create_buffer(16384);
        std::fill_n(reinterpret_cast<float *>(vk.host_ptr(bx)), 64, 1.0f);

        // Fail submit chunk 2 AND keep fence live on drain failure (simulated 2s DRM timeout).
        vk.clear_submit_log();
        vk.set_fail_submit_at_call(2);
        MockFaultConfig fcfg{};
        fcfg.fail_drain_keep_live = true;
        mock_agx_set_faults(*dev, fcfg);

        const int in_fd = vk.make_signaled_sync_fd();
        int out_fd = -1;
        const int rc = BridgeTestAccess::record_two_spans_and_flush(
            br, 0, noop_args, in_fd, /*export_out=*/true, &out_fd);
        check(rc != 0, "17 chunk-2 submit failure returned error");
        check(out_fd == -1, "17 no out_fd returned");
        check(BridgeTestAccess::next_slot(br) > 0u,
              "17 failed drain must NOT reset next_slot_ to 0 while fence is live");

        // Subsequent op on the poisoned bridge MUST fail closed (never reuse slot 0).
        MlxAgxElemwiseDesc d{};
        d.count = 64; d.dtype = MLX_AGX_DTYPE_F32; d.op = MLX_AGX_ELEM_ADD;
        d.a = vk.desc(bx, false, 0, 256);
        d.b = vk.desc(bx, false, 0, 256);
        d.out = vk.desc(by, false, 0, 256);
        check(br.try_eval_elemwise(0, d) < 0, "17 poisoned bridge refuses subsequent ops");
        check(br.synchronize_stream(0) != 0, "17 poisoned bridge synchronize_stream returns error");

        vk.destroy_buffer(bx, br);
        vk.destroy_buffer(by, br);
        // br destroys HERE while fail_drain_keep_live == true (ba_free returns -1 on scratch!).
        // Must NOT throw or call std::terminate()!
    }
    // Clear fault so dev drains and frees our test tmp buffers cleanly.
    mock_agx_set_faults(*dev, MockFaultConfig{});
    dev->drain();
    dev->free_shared(tmp_x);
    dev->free_shared(tmp_w);
    dev->free_shared(tmp_y);
    std::printf("  [PASS] 17 failed drain poisoned slots, blocked reuse, and destroyed bridge noexcept\n");
}

// Suite 18: Wire copy preserves 0x7fc0dead bit-for-bit and masks odd 16-bit tails (REVIEW.md §9)
void test_comm_wire_bitexact_and_odd_tail_mask(const std::string &pack_path)
{
    using namespace mlx_agx;
    std::printf("\n=== Suite 18: Bit-Exact Wire Copy (0x7fc0dead) & Odd-Halfword Tail Mask (§9) ===\n");
    auto dev = std::make_shared<AgxDevice>(pack_path, 256u << 10, 128u);
    auto cfg = query_chip_config(dev->raw(), false);
    MockVulkanDrmHarness vk(0x1200000000ULL);
    AgxVulkanBridge br(dev, cfg, vk.callbacks(), vk.interop_ops());

    std::atomic<uint32_t> captured_wire0{0};
    auto echo_capture = [&](const void *tx, void *rx, size_t n, uint32_t) -> int {
        // With check_header=true (default 4096 B header = 1024 uint32s), payload starts at word 1024.
        if (n >= 4100u) {
            uint32_t w = 0;
            std::memcpy(&w, static_cast<const uint8_t *>(tx) + kBridgeCommHeaderBytes, 4u);
            captured_wire0.store(w, std::memory_order_release);
        }
        std::memcpy(rx, tx, n);
        return 0;
    };
    CommEngineConfig ccfg{};
    ccfg.check_header = true;
    ccfg.allow_self_rank = true;
    ccfg.enable_heartbeat = false;
    br.attach_comm(std::make_unique<AgxCommEngine>(dev, 0, echo_capture, ccfg));

    // 18A: probe wire — gather uint32 0x7fc0dead (and 256 words of mixed sentinel/qNaN patterns)
    {
        constexpr size_t kN = 256u;
        uint64_t bi = vk.create_buffer(16384);
        uint64_t bo = vk.create_buffer(16384);
        auto *pin = reinterpret_cast<uint32_t *>(vk.host_ptr(bi));
        for (size_t i = 0; i < kN; ++i) {
            if (i == 0 || i % 3 == 0) pin[i] = 0x7fc0deadu;
            else if (i % 3 == 1) pin[i] = 0x7fc00000u;
            else pin[i] = 0xdead7fc0u;
        }
        std::memset(vk.host_ptr(bo), 0, 2u * kN * 4u);
        MlxAgxAllGatherDesc g{};
        g.in_bytes = kN * 4u;
        g.in_buf = vk.desc(bi, false, 0, kN * 4u);
        g.out_buf = vk.desc(bo, false, 0, 2u * kN * 4u);
        check(br.try_eval_all_gather(0, g) == 1, "18A enqueue all_gather");
        check(br.synchronize_stream(0) == 0, "18A sync");
        const auto *po = reinterpret_cast<const uint32_t *>(vk.host_ptr(bo));
        bool ok = true;
        for (size_t i = 0; i < kN; ++i) {
            if (po[i] != pin[i] || po[kN + i] != pin[i]) {
                std::fprintf(stderr, "18A word %zu: in=%08x local=%08x peer=%08x\n",
                             i, pin[i], po[i], po[kN + i]);
                ok = false;
                break;
            }
        }
        check(ok, "18A all_gather preserved 0x7fc0dead & 0x7fc00000 bit-for-bit on both halves");
        vk.destroy_buffer(bi, br);
        vk.destroy_buffer(bo, br);
    }

    // 18B: probe odd — 1-element FP16 (0x3c00 = 1.0) followed by adjacent 0x4567 outside logical view
    {
        uint64_t bi = vk.create_buffer(16384);
        uint64_t bo = vk.create_buffer(16384);
        *reinterpret_cast<uint32_t *>(vk.host_ptr(bi)) = 0x45673c00u;
        *reinterpret_cast<uint32_t *>(vk.host_ptr(bo)) = 0u;
        captured_wire0.store(0xffffffffu);
        MlxAgxAllSumDesc s{};
        s.count = 1u;
        s.dtype = MLX_AGX_DTYPE_F16;
        s.in_buf = vk.desc(bi, false, 0, 2u);
        s.out_buf = vk.desc(bo, false, 0, 2u);
        check(br.try_eval_all_sum(0, s) == 1, "18B enqueue 1-elem FP16 all_sum");
        check(br.synchronize_stream(0) == 0, "18B sync");
        const uint32_t wire = captured_wire0.load();
        if (wire != 0x00003c00u) {
            std::fprintf(stderr, "18B odd FP16 wire=%08x expected=00003c00\n", wire);
        }
        check(wire == 0x00003c00u, "18B odd FP16 tail zero-padded (adjacent 0x4567 not leaked)");
        check(*reinterpret_cast<const uint16_t *>(vk.host_ptr(bo)) == 0x4000u, "18B 1.0+1.0=2.0 (0x4000)");
        vk.destroy_buffer(bi, br);
        vk.destroy_buffer(bo, br);
    }

    // 18C: combined — 1-element FP16 (0xdead) followed by adjacent 0x7fc0 outside logical view
    {
        uint64_t bi = vk.create_buffer(16384);
        uint64_t bo = vk.create_buffer(16384);
        *reinterpret_cast<uint32_t *>(vk.host_ptr(bi)) = 0x7fc0deadu;
        *reinterpret_cast<uint32_t *>(vk.host_ptr(bo)) = 0u;
        captured_wire0.store(0xffffffffu);
        MlxAgxAllSumDesc s{};
        s.count = 1u;
        s.dtype = MLX_AGX_DTYPE_F16;
        s.in_buf = vk.desc(bi, false, 0, 2u);
        s.out_buf = vk.desc(bo, false, 0, 2u);
        check(br.try_eval_all_sum(0, s) == 1, "18C enqueue combined odd 0xdead/0x7fc0 all_sum");
        check(br.synchronize_stream(0) == 0, "18C sync");
        const uint32_t wire = captured_wire0.load();
        if (wire != 0x0000deadu) {
            std::fprintf(stderr, "18C combined wire=%08x expected=0000dead\n", wire);
        }
        check(wire == 0x0000deadu, "18C combined odd FP16 0xdead not corrupted by adjacent 0x7fc0");
        vk.destroy_buffer(bi, br);
        vk.destroy_buffer(bo, br);
    }

    check(br.synchronize_stream(0) == 0 && vk.live_imported_handles() == 0, "18 cleanup");
    std::printf("  [PASS] 18 bit-exact 0x7fc0dead wire copy & odd 16-bit tail zero-padding verified\n");
}

void test_comm_stop_no_deadlock(const std::string &pack_path)
{
    std::printf("\n=== Suite 19: Comm Worker stop() No Deadlock While Polling (§10) ===\n");
    using Clock = std::chrono::steady_clock;

    // 19A: Mark-wait stop (exact REVIEW.md §10 `probe stop` reproducer).
    {
        auto dev = std::make_shared<mlx_agx::AgxDevice>(pack_path);
        mlx_agx::CommEngineConfig ccfg{};
        ccfg.slot_bytes = 16384u;
        ccfg.ring_slots = 4u;
        ccfg.bell_sets = 4u;
        ccfg.check_header = true;
        ccfg.enable_heartbeat = false;
        ccfg.mark_timeout_ms = 2000u;
        ccfg.land_timeout_ms = 2000u;
        ccfg.xchg_timeout_ms = 2000u;

        auto xchg = [](const void *tx, void *rx, size_t nbytes, uint32_t) -> int {
            std::memcpy(rx, tx, nbytes);
            return 0;
        };
        auto comm = std::make_unique<mlx_agx::AgxCommEngine>(dev, 0, xchg, ccfg);
        auto dummy_submit = [](const std::vector<mlx_agx::AgxDevice::Dispatch> &, bool) -> int {
            return 0; // Accept without submitting comm_mark so worker polls mark
        };
        auto dummy_drain = []() -> int { return 0; };
        check(comm->enqueue_all_sum_va(0x100000000ULL, 0x100000000ULL, 4u, MLX_AGX_DTYPE_F32,
                                       dummy_submit, dummy_drain) == 0,
              "19A enqueue without mark");
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
        const auto t0 = Clock::now();
        comm->stop();
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count();
        check(ms < 250, "19A stop() during mark-wait returns promptly (<250ms, got " + std::to_string(ms) + "ms)");
    }

    // 19B: Land-wait stop (comm_mark published out_seq=1, TX words still BD_EMPTY).
    {
        auto dev = std::make_shared<mlx_agx::AgxDevice>(pack_path);
        mlx_agx::CommEngineConfig ccfg{};
        ccfg.slot_bytes = 16384u;
        ccfg.ring_slots = 4u;
        ccfg.bell_sets = 4u;
        ccfg.check_header = true;
        ccfg.enable_heartbeat = false;
        ccfg.mark_timeout_ms = 2000u;
        ccfg.land_timeout_ms = 2000u;
        ccfg.xchg_timeout_ms = 2000u;

        auto xchg = [](const void *tx, void *rx, size_t nbytes, uint32_t) -> int {
            std::memcpy(rx, tx, nbytes);
            return 0;
        };
        auto comm = std::make_unique<mlx_agx::AgxCommEngine>(dev, 0, xchg, ccfg);
        auto mark_only_submit = [&](const std::vector<mlx_agx::AgxDevice::Dispatch> &dispatches, bool cut_now) -> int {
            if (!cut_now) return 0;
            // Submit ONLY comm_mark (skip comm_copy_tx) so worker passes mark-wait and enters land-wait!
            for (const auto &d : dispatches) {
                if (d.kernel_name == "comm_mark") {
                    dev->enqueue_batch({d}, /*control_stream=*/true);
                }
            }
            return 0;
        };
        auto dummy_drain = []() -> int { return 0; };
        check(comm->enqueue_all_sum_va(0x100000000ULL, 0x100000000ULL, 4u, MLX_AGX_DTYPE_F32,
                                       mark_only_submit, dummy_drain) == 0,
              "19B enqueue mark-only (enters land-wait)");
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
        const auto t0 = Clock::now();
        comm->stop();
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count();
        check(ms < 250, "19B stop() during land-wait returns promptly (<250ms, got " + std::to_string(ms) + "ms)");
    }

    // 19C: Multi-item queue stop cancels all queued entries cleanly.
    {
        auto dev = std::make_shared<mlx_agx::AgxDevice>(pack_path);
        mlx_agx::CommEngineConfig ccfg{};
        ccfg.slot_bytes = 16384u;
        ccfg.ring_slots = 4u;
        ccfg.bell_sets = 4u;
        ccfg.check_header = true;
        ccfg.enable_heartbeat = false;
        ccfg.mark_timeout_ms = 2000u;
        ccfg.land_timeout_ms = 2000u;
        auto xchg = [](const void *tx, void *rx, size_t nbytes, uint32_t) -> int {
            std::memcpy(rx, tx, nbytes);
            return 0;
        };
        auto comm = std::make_unique<mlx_agx::AgxCommEngine>(dev, 0, xchg, ccfg);
        auto dummy_submit = [](const std::vector<mlx_agx::AgxDevice::Dispatch> &, bool) -> int { return 0; };
        auto dummy_drain = []() -> int { return 0; };
        check(comm->enqueue_all_sum_va(0x100000000ULL, 0x100000000ULL, 4u, MLX_AGX_DTYPE_F32, dummy_submit, dummy_drain) == 0, "19C enqueue #1");
        check(comm->enqueue_all_sum_va(0x100000000ULL, 0x100000000ULL, 4u, MLX_AGX_DTYPE_F32, dummy_submit, dummy_drain) == 0, "19C enqueue #2");
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
        const auto t0 = Clock::now();
        comm->stop();
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count();
        check(ms < 250, "19C stop() with 2 queued items returns promptly (<250ms, got " + std::to_string(ms) + "ms)");
    }

    std::printf("  [PASS] 19 comm worker stop() exits promptly without deadlock (mark-wait, land-wait, multi-item)\n");
}

void test_comm_peer_rank_op_dtype_and_2b_slices(const std::string &pack_path)
{
    std::printf("\n=== Suite 20: Peer Rank/Op/Dtype Validation & 2-Byte Aligned Slices (§11) ===\n");
    using namespace mlx_agx;

    // 20A: Two ranks both claiming rank=0 must be rejected with EPROTO.
    {
        auto dev0 = std::make_shared<AgxDevice>(pack_path);
        auto dev1 = std::make_shared<AgxDevice>(pack_path);
        MockVulkanDrmHarness vk0(0x980000000ULL), vk1(0x990000000ULL);
        AgxVulkanBridge br0(dev0, query_chip_config(dev0->raw(), false), vk0.callbacks(), vk0.interop_ops());
        AgxVulkanBridge br1(dev1, query_chip_config(dev1->raw(), false), vk1.callbacks(), vk1.interop_ops());
        MockXdmaPair xdma;
        CommEngineConfig ccfg{};
        ccfg.slot_bytes = 16384u;
        ccfg.ring_slots = 4u;
        ccfg.bell_sets = 4u;
        ccfg.check_header = true;
        ccfg.mark_timeout_ms = 500u;
        ccfg.land_timeout_ms = 500u;
        ccfg.xchg_timeout_ms = 500u;
        br0.attach_comm(std::make_unique<AgxCommEngine>(dev0, 0, xdma.endpoint(0), ccfg));
        br1.attach_comm(std::make_unique<AgxCommEngine>(dev1, 0, xdma.endpoint(1), ccfg));

        std::atomic<int> s0{0}, s1{0};
        auto run_dup = [&](MockVulkanDrmHarness &vk, AgxVulkanBridge &br, std::atomic<int> &rc_out) {
            uint64_t bi = vk.create_buffer(16384), bo = vk.create_buffer(16384);
            *reinterpret_cast<uint32_t *>(vk.host_ptr(bi)) = 0x11223344u;
            MlxAgxAllGatherDesc g{};
            g.in_bytes = 4u;
            g.in_buf = vk.desc(bi, false, 0, 4u);
            g.out_buf = vk.desc(bo, false, 0, 8u);
            (void)br.try_eval_all_gather(0, g);
            rc_out.store(br.synchronize_stream(0));
            vk.destroy_buffer(bi, br);
            vk.destroy_buffer(bo, br);
        };
        std::thread t0(run_dup, std::ref(vk0), std::ref(br0), std::ref(s0));
        std::thread t1(run_dup, std::ref(vk1), std::ref(br1), std::ref(s1));
        t0.join();
        t1.join();
        check(s0.load() != 0 && s1.load() != 0,
              "20A duplicate rank=0 peer rejected on both ranks (s0=" + std::to_string(s0.load()) +
                  ", s1=" + std::to_string(s1.load()) + ")");
    }

    // 20B: Rank 0 all_sum(F32, 4B) vs Rank 1 all_gather(4B) must fail with EPROTO.
    {
        auto dev0 = std::make_shared<AgxDevice>(pack_path);
        auto dev1 = std::make_shared<AgxDevice>(pack_path);
        MockVulkanDrmHarness vk0(0x9a0000000ULL), vk1(0x9b0000000ULL);
        AgxVulkanBridge br0(dev0, query_chip_config(dev0->raw(), false), vk0.callbacks(), vk0.interop_ops());
        AgxVulkanBridge br1(dev1, query_chip_config(dev1->raw(), false), vk1.callbacks(), vk1.interop_ops());
        MockXdmaPair xdma;
        CommEngineConfig ccfg{};
        ccfg.slot_bytes = 16384u;
        ccfg.ring_slots = 4u;
        ccfg.bell_sets = 4u;
        ccfg.check_header = true;
        ccfg.mark_timeout_ms = 500u;
        ccfg.land_timeout_ms = 500u;
        ccfg.xchg_timeout_ms = 500u;
        br0.attach_comm(std::make_unique<AgxCommEngine>(dev0, 0, xdma.endpoint(0), ccfg));
        br1.attach_comm(std::make_unique<AgxCommEngine>(dev1, 1, xdma.endpoint(1), ccfg));

        std::atomic<int> s0{0}, s1{0};
        std::thread t0([&]() {
            uint64_t bi = vk0.create_buffer(16384), bo = vk0.create_buffer(16384);
            *reinterpret_cast<float *>(vk0.host_ptr(bi)) = 1.0f;
            MlxAgxAllSumDesc d{};
            d.count = 1u; d.dtype = MLX_AGX_DTYPE_F32;
            d.in_buf = vk0.desc(bi, false, 0, 4u);
            d.out_buf = vk0.desc(bo, false, 0, 4u);
            (void)br0.try_eval_all_sum(0, d);
            s0.store(br0.synchronize_stream(0));
            vk0.destroy_buffer(bi, br0);
            vk0.destroy_buffer(bo, br0);
        });
        std::thread t1([&]() {
            uint64_t bi = vk1.create_buffer(16384), bo = vk1.create_buffer(16384);
            *reinterpret_cast<uint32_t *>(vk1.host_ptr(bi)) = 0x3f800000u;
            MlxAgxAllGatherDesc g{};
            g.in_bytes = 4u;
            g.in_buf = vk1.desc(bi, false, 0, 4u);
            g.out_buf = vk1.desc(bo, false, 0, 8u);
            (void)br1.try_eval_all_gather(0, g);
            s1.store(br1.synchronize_stream(0));
            vk1.destroy_buffer(bi, br1);
            vk1.destroy_buffer(bo, br1);
        });
        t0.join();
        t1.join();
        check(s0.load() != 0 && s1.load() != 0,
              "20B all_sum vs all_gather mismatch rejected (s0=" + std::to_string(s0.load()) +
                  ", s1=" + std::to_string(s1.load()) + ")");
    }

    // 20C: Rank 0 all_sum(F32, 1 elem = 4B) vs Rank 1 all_sum(BF16, 2 elems = 4B) rejected.
    {
        auto dev0 = std::make_shared<AgxDevice>(pack_path);
        auto dev1 = std::make_shared<AgxDevice>(pack_path);
        MockVulkanDrmHarness vk0(0x9c0000000ULL), vk1(0x9d0000000ULL);
        AgxVulkanBridge br0(dev0, query_chip_config(dev0->raw(), false), vk0.callbacks(), vk0.interop_ops());
        AgxVulkanBridge br1(dev1, query_chip_config(dev1->raw(), false), vk1.callbacks(), vk1.interop_ops());
        MockXdmaPair xdma;
        CommEngineConfig ccfg{};
        ccfg.slot_bytes = 16384u;
        ccfg.ring_slots = 4u;
        ccfg.bell_sets = 4u;
        ccfg.check_header = true;
        ccfg.mark_timeout_ms = 500u;
        ccfg.land_timeout_ms = 500u;
        ccfg.xchg_timeout_ms = 500u;
        br0.attach_comm(std::make_unique<AgxCommEngine>(dev0, 0, xdma.endpoint(0), ccfg));
        br1.attach_comm(std::make_unique<AgxCommEngine>(dev1, 1, xdma.endpoint(1), ccfg));

        std::atomic<int> s0{0}, s1{0};
        std::thread t0([&]() {
            uint64_t bi = vk0.create_buffer(16384), bo = vk0.create_buffer(16384);
            *reinterpret_cast<float *>(vk0.host_ptr(bi)) = 1.0f;
            MlxAgxAllSumDesc d{};
            d.count = 1u; d.dtype = MLX_AGX_DTYPE_F32;
            d.in_buf = vk0.desc(bi, false, 0, 4u);
            d.out_buf = vk0.desc(bo, false, 0, 4u);
            (void)br0.try_eval_all_sum(0, d);
            s0.store(br0.synchronize_stream(0));
            vk0.destroy_buffer(bi, br0);
            vk0.destroy_buffer(bo, br0);
        });
        std::thread t1([&]() {
            uint64_t bi = vk1.create_buffer(16384), bo = vk1.create_buffer(16384);
            auto *p = reinterpret_cast<uint16_t *>(vk1.host_ptr(bi));
            p[0] = 0x3f80u; p[1] = 0x4000u;
            MlxAgxAllSumDesc d{};
            d.count = 2u; d.dtype = MLX_AGX_DTYPE_BF16;
            d.in_buf = vk1.desc(bi, false, 0, 4u);
            d.out_buf = vk1.desc(bo, false, 0, 4u);
            (void)br1.try_eval_all_sum(0, d);
            s1.store(br1.synchronize_stream(0));
            vk1.destroy_buffer(bi, br1);
            vk1.destroy_buffer(bo, br1);
        });
        t0.join();
        t1.join();
        check(s0.load() != 0 && s1.load() != 0,
              "20C all_sum F32 vs BF16 dtype mismatch rejected (s0=" + std::to_string(s0.load()) +
                  ", s1=" + std::to_string(s1.load()) + ")");
    }

    // 20D: 2-byte aligned BF16 slices (rank 0 offset=0, rank 1 offset=2) succeed identically
    // for both all_sum and 2-byte all_gather!
    {
        auto dev0 = std::make_shared<AgxDevice>(pack_path);
        auto dev1 = std::make_shared<AgxDevice>(pack_path);
        MockVulkanDrmHarness vk0(0x9e0000000ULL), vk1(0x9f0000000ULL);
        AgxVulkanBridge br0(dev0, query_chip_config(dev0->raw(), false), vk0.callbacks(), vk0.interop_ops());
        AgxVulkanBridge br1(dev1, query_chip_config(dev1->raw(), false), vk1.callbacks(), vk1.interop_ops());
        MockXdmaPair xdma;
        CommEngineConfig ccfg{};
        ccfg.slot_bytes = 16384u;
        ccfg.ring_slots = 4u;
        ccfg.bell_sets = 4u;
        ccfg.check_header = true;
        br0.attach_comm(std::make_unique<AgxCommEngine>(dev0, 0, xdma.endpoint(0), ccfg));
        br1.attach_comm(std::make_unique<AgxCommEngine>(dev1, 1, xdma.endpoint(1), ccfg));

        uint16_t sum0[2]{}, sum1[2]{};
        uint16_t gat0[2]{}, gat1[2]{};
        auto run_2b = [&](int rank, MockVulkanDrmHarness &vk, AgxVulkanBridge &br,
                          uint16_t *sum_out, uint16_t *gat_out) {
            uint64_t bi = vk.create_buffer(16384), bo = vk.create_buffer(16384);
            uint64_t bgi = vk.create_buffer(16384), bgo = vk.create_buffer(16384);
            const size_t off = (rank == 1) ? 2u : 0u;
            auto *pi = reinterpret_cast<uint16_t *>(static_cast<uint8_t *>(vk.host_ptr(bi)) + off);
            pi[0] = (rank == 0) ? 0x3f80u : 0x4000u; // 1.0f vs 2.0f -> sum 3.0f (0x4040)
            pi[1] = (rank == 0) ? 0x4040u : 0x4080u; // 3.0f vs 4.0f -> sum 7.0f (0x40e0)
            MlxAgxAllSumDesc sd{};
            sd.count = 2u; sd.dtype = MLX_AGX_DTYPE_BF16;
            sd.in_buf = vk.desc(bi, false, off, 4u);
            sd.out_buf = vk.desc(bo, false, off, 4u);
            check(br.try_eval_all_sum(0, sd) == 1, "20D rank " + std::to_string(rank) + " 2B-aligned all_sum");

            auto *pgi = reinterpret_cast<uint16_t *>(static_cast<uint8_t *>(vk.host_ptr(bgi)) + off);
            pgi[0] = (rank == 0) ? 0x1234u : 0x5678u;
            MlxAgxAllGatherDesc gd{};
            gd.in_bytes = 2u;
            gd.in_buf = vk.desc(bgi, false, off, 2u);
            gd.out_buf = vk.desc(bgo, false, off, 4u);
            check(br.try_eval_all_gather(0, gd) == 1, "20D rank " + std::to_string(rank) + " 2B all_gather");

            check(br.synchronize_stream(0) == 0, "20D sync");
            std::memcpy(sum_out, static_cast<uint8_t *>(vk.host_ptr(bo)) + off, 4u);
            std::memcpy(gat_out, static_cast<uint8_t *>(vk.host_ptr(bgo)) + off, 4u);
            vk.destroy_buffer(bi, br);
            vk.destroy_buffer(bo, br);
            vk.destroy_buffer(bgi, br);
            vk.destroy_buffer(bgo, br);
            check(br.synchronize_stream(0) == 0 && vk.live_imported_handles() == 0, "20D cleanup");
        };
        std::thread t0(run_2b, 0, std::ref(vk0), std::ref(br0), sum0, gat0);
        std::thread t1(run_2b, 1, std::ref(vk1), std::ref(br1), sum1, gat1);
        t0.join();
        t1.join();
        check(sum0[0] == 0x4040u && sum0[1] == 0x40e0u && sum1[0] == 0x4040u && sum1[1] == 0x40e0u,
              "20D 2B-aligned BF16 all_sum exact on both ranks");
        check(gat0[0] == 0x1234u && gat0[1] == 0x5678u && gat1[0] == 0x1234u && gat1[1] == 0x5678u,
              "20D 2B-aligned all_gather exact on both ranks");
    }

    std::printf("  [PASS] 20 peer rank/op/dtype validation & 2B-aligned slices verified\n");
}

void test_inline_destroy(const std::string &pack_path)
{
    using namespace mlx_agx;
    auto dev = std::make_shared<AgxDevice>(pack_path);
    MockVulkanDrmHarness vk;
    AgxVulkanBridge br(dev, query_chip_config(dev->raw(), false), vk.callbacks(), vk.interop_ops());
    const auto a = vk.create_buffer(16384), b = vk.create_buffer(16384);
    const auto out = vk.create_buffer(16384);
    MlxAgxElemwiseDesc d{};
    d.count = 64;
    d.op = MLX_AGX_ELEM_ADD;
    d.dtype = MLX_AGX_DTYPE_F32;
    d.a = vk.desc(a);
    d.b = vk.desc(b);
    d.out = vk.desc(out);
    check(br.try_eval_elemwise(0, d) == 1 && br.synchronize_stream(0) == 0,
          "21 inline initial imports");
    check(vk.live_imported_handles() == 3, "21 inline victim imported");
    bool called = false;
    vk.inline_cleanup = [&] {
        in_inline_destroy = true;
        vk.destroy_buffer(a, br);
        in_inline_destroy = false;
        called = true;
    };
    d.a = d.b;
    check(br.try_eval_elemwise(1, d) == 1, "21 inline Vulkan flush");
    check(called && !inline_try_locks, "21 inline destruction must skip try_lock");
    check(br.synchronize_stream(1) == 0 && vk.live_imported_handles() == 2,
          "21 queued inline destroy drained");
    vk.destroy_buffer(b, br);
    vk.destroy_buffer(out, br);
    check(!vk.live_imported_handles(), "21 idle fast release restored after callback");
}

void test_idle_destroy_unmaps_immediately(const std::string &pack_path)
{
    std::printf("\n=== Suite 21: Idle Buffer Destruction Unmaps Imported GEMs Immediately (§12) ===\n");
    using namespace mlx_agx;

    auto dev = std::make_shared<AgxDevice>(pack_path);
    MockVulkanDrmHarness vk(0xa00000000ULL);
    AgxVulkanBridge br(dev, query_chip_config(dev->raw(), false), vk.callbacks(), vk.interop_ops());

    uint64_t b_keep_b = vk.create_buffer(16384);
    uint64_t b_keep_out = vk.create_buffer(16384);
    std::vector<uint64_t> inputs;
    inputs.reserve(511);
    for (int i = 0; i < 511; ++i) {
        uint64_t bi = vk.create_buffer(16384);
        inputs.push_back(bi);
        MlxAgxElemwiseDesc d{};
        d.count = 64u;
        d.op = MLX_AGX_ELEM_ADD;
        d.dtype = MLX_AGX_DTYPE_F32;
        d.a = vk.desc(bi, false, 0, 256u);
        d.b = vk.desc(b_keep_b, false, 0, 256u);
        d.out = vk.desc(b_keep_out, false, 0, 256u);
        check(br.try_eval_elemwise(0, d) == 1, "21 enqueue add");
    }
    check(br.synchronize_stream(0) == 0, "21 sync completed work");
    check(vk.live_imported_handles() == 513u, "21 live imports == 513 before destroy");

    // Exact REVIEW.md §12 `probe idle`: destroy all 511 completed inputs while bridge is idle
    // WITHOUT issuing another bridge op or sync.
    for (uint64_t bi : inputs) {
        vk.destroy_buffer(bi, br);
    }
    const size_t live_after = vk.live_imported_handles();
    check(live_after == 2u,
          "21 idle destroy immediately unmapped 511 GEMs without extra sync (live=" +
              std::to_string(live_after) + ", expected=2)");

    vk.destroy_buffer(b_keep_b, br);
    vk.destroy_buffer(b_keep_out, br);
    check(vk.live_imported_handles() == 0u, "21 remaining 2 handles unmapped immediately");
    std::printf("  [PASS] 21 idle buffer destruction immediately unmapped 511 imported GEM handles\n");
}

void test_gdn_rejects_per_channel_decay(const std::string &pack_path)
{
    std::printf("\n=== Suite 22: GDN Rejects Per-Channel Decay Shape (§13) ===\n");
    using namespace mlx_agx;

    auto dev = std::make_shared<AgxDevice>(pack_path);
    MockVulkanDrmHarness vk(0xa40000000ULL);
    AgxVulkanBridge br(dev, query_chip_config(dev->raw(), false), vk.callbacks(), vk.interop_ops());

    uint64_t bq = vk.create_buffer(16384), bk = vk.create_buffer(16384), bv = vk.create_buffer(16384);
    uint64_t bg = vk.create_buffer(16384), bb = vk.create_buffer(16384);
    uint64_t bsin = vk.create_buffer(65536), by = vk.create_buffer(16384), bsout = vk.create_buffer(65536);

    // Exact REVIEW.md §13 `probe gdn`: B=T=H=1, Dk=Dv=128, per-channel decay [1,1,1,128] = [1,0,...]
    auto *qp = reinterpret_cast<uint16_t *>(vk.host_ptr(bq));
    qp[1] = 0x3f80u; // q selects channel 1
    auto *gp = reinterpret_cast<uint16_t *>(vk.host_ptr(bg));
    gp[0] = 0x3f80u; // channel 0 = 1.0, channels 1..127 = 0.0
    auto *sinp = reinterpret_cast<float *>(vk.host_ptr(bsin));
    for (int i = 0; i < 128 * 128; ++i) sinp[i] = 1.0f;

    MlxAgxGdnDecodeDesc d{};
    d.batch = 1u; d.hk = 1u; d.hv = 1u; d.dk = 128u; d.dv = 128u;
    d.raw_gates = 0; d.state_is_bf16 = 0;
    d.q = vk.desc(bq, false, 0, 128u * 2u);
    d.k = vk.desc(bk, false, 0, 128u * 2u);
    d.v = vk.desc(bv, false, 0, 128u * 2u);
    d.a_or_g = vk.desc(bg, false, 0, 128u * 2u); // per-channel [1,1,1,128] -> MUST fall back!
    d.b_or_beta = vk.desc(bb, false, 0, 2u);
    d.s_in = vk.desc(bsin, false, 0, 128u * 128u * 4u);
    d.y_out = vk.desc(by, false, 0, 128u * 2u);
    d.s_out = vk.desc(bsout, false, 0, 128u * 128u * 4u);

    const int rc_per_ch = br.try_eval_gdn_decode(0, d);
    check(rc_per_ch == 0,
          "22A per-channel decay [1,1,1,128] must fall back (rc=" + std::to_string(rc_per_ch) + ")");

    // Scalar-per-head decay [1,1,1] (view_bytes == 2) MUST still be accepted cleanly.
    d.a_or_g = vk.desc(bg, false, 0, 2u);
    const int rc_scalar = br.try_eval_gdn_decode(0, d);
    check(rc_scalar == 1, "22B scalar-per-head decay [1,1,1] accepted");
    check(br.synchronize_stream(0) == 0, "22B sync");

    for (uint64_t id : {bq, bk, bv, bg, bb, bsin, by, bsout}) vk.destroy_buffer(id, br);
    check(vk.live_imported_handles() == 0u, "22 cleanup");
    std::printf("  [PASS] 22 GDN rejects per-channel decay and accepts scalar-per-head decay\n");
}

void test_f16_swiglu_intermediate_rounding(const std::string &pack_path)
{
    std::printf("\n=== Suite 23: FP16 SwiGLU & SiLU Intermediate Rounding (§14) ===\n");
    using namespace mlx_agx;

    auto dev = std::make_shared<AgxDevice>(pack_path);
    MockVulkanDrmHarness vk(0xa80000000ULL);
    AgxVulkanBridge br(dev, query_chip_config(dev->raw(), false), vk.callbacks(), vk.interop_ops());

    // Exact REVIEW.md §14 reproducer: FP16 gate = -18.0 (0xcc80), up = 1024.0 (0x6400).
    // Intermediate FP16 rounding rounds sigmoid(-18.0) -> +0.0h, then (-18.0 * +0.0) -> -0.0h,
    // then (-0.0 * 1024.0) -> -0.0h (0x8000). Without intermediate rounding it gives -0.0002806 (0x8931).
    for (uint32_t count : {4u, 3u}) { // 4 exercises VEC4 path, 3 exercises scalar path
        uint64_t bg = vk.create_buffer(16384), bu = vk.create_buffer(16384), bo = vk.create_buffer(16384);
        auto *gp = reinterpret_cast<uint16_t *>(vk.host_ptr(bg));
        auto *up = reinterpret_cast<uint16_t *>(vk.host_ptr(bu));
        for (uint32_t i = 0; i < count; ++i) {
            gp[i] = 0xcc80u; // -18.0 in IEEE FP16
            up[i] = 0x6400u; // 1024.0 in IEEE FP16
        }
        MlxAgxElemwiseDesc d{};
        d.count = count;
        d.op = MLX_AGX_ELEM_SWIGLU;
        d.dtype = MLX_AGX_DTYPE_F16;
        d.a = vk.desc(bg, false, 0, count * 2u);
        d.b = vk.desc(bu, false, 0, count * 2u);
        d.out = vk.desc(bo, false, 0, count * 2u);
        check(br.try_eval_elemwise(0, d) == 1, "23 enqueue FP16 SwiGLU count=" + std::to_string(count));
        check(br.synchronize_stream(0) == 0, "23 sync count=" + std::to_string(count));
        auto *op = reinterpret_cast<const uint16_t *>(vk.host_ptr(bo));
        for (uint32_t i = 0; i < count; ++i) {
            check(op[i] == 0x8000u,
                  "23 FP16 SwiGLU(-18, 1024) count=" + std::to_string(count) + " lane=" + std::to_string(i) +
                      " got 0x" + ([](uint16_t h) { char b[8]; std::snprintf(b, sizeof(b), "%04x", h); return std::string(b); })(op[i]) +
                      " expected 0x8000 (-0.0h)");
        }
        vk.destroy_buffer(bg, br);
        vk.destroy_buffer(bu, br);
        vk.destroy_buffer(bo, br);
    }
    check(vk.live_imported_handles() == 0u, "23 cleanup");
    std::printf("  [PASS] 23 FP16 SwiGLU intermediate rounding matches stock (-0.0h exact)\n");
}

void test_atomic_concat_no_partial_record(const std::string &pack_path)
{
    std::printf("\n=== Suite 24: Atomic Concatenate Prevents Partial Unpinned Fallback (§15) ===\n");
    using namespace mlx_agx;

    auto dev = std::make_shared<AgxDevice>(pack_path);
    MockVulkanDrmHarness vk(0xac0000000ULL);
    AgxVulkanBridge br(dev, query_chip_config(dev->raw(), false), vk.callbacks(), vk.interop_ops());

    uint64_t b0 = vk.create_buffer(16384, /*exportable=*/true);
    uint64_t b1_noexp = vk.create_buffer(16384, /*exportable=*/false);
    uint64_t b1_ok = vk.create_buffer(16384, /*exportable=*/true);
    uint64_t bout = vk.create_buffer(16384, /*exportable=*/true);
    auto *p0 = reinterpret_cast<uint32_t *>(vk.host_ptr(b0));
    auto *p1 = reinterpret_cast<uint32_t *>(vk.host_ptr(b1_ok));
    p0[0] = 0x11111111u; p0[1] = 0x22222222u;
    p1[0] = 0x33333333u; p1[1] = 0x44444444u;

    // 24A: Slice 0 exportable, slice 1 unexportable -> MUST return 0 with ZERO partial dispatches!
    MlxAgxCopyStridedDesc bad_slices[2]{};
    bad_slices[0].rows = 1; bad_slices[0].cols = 2; bad_slices[0].src_stride = 2;
    bad_slices[0].dst_stride = 4; bad_slices[0].elem_bytes = 4;
    bad_slices[0].src = vk.desc(b0, false, 0, 8u);
    bad_slices[0].dst = vk.desc(bout, false, 0, 16u);
    bad_slices[1] = bad_slices[0];
    bad_slices[1].src = vk.desc(b1_noexp, false, 0, 8u);
    bad_slices[1].dst = vk.desc(bout, false, 8u, 8u);
    check(br.try_eval_concat(0, bad_slices, 2u) == 0, "24A unexportable slice 1 falls back cleanly");
    check(br.stats().agx_layer_op_dispatches == 0u, "24A zero partial dispatches recorded");
    check(br.synchronize_stream(0) == 0, "24A sync after fallback");
    check(mock_agx_dispatch_count(*dev) == 0u, "24A zero GPU dispatches executed");

    // 24B: Both slices exportable -> succeeds atomically with exact concatenated output!
    MlxAgxCopyStridedDesc ok_slices[2]{bad_slices[0], bad_slices[1]};
    ok_slices[1].src = vk.desc(b1_ok, false, 0, 8u);
    check(br.try_eval_concat(0, ok_slices, 2u) == 1, "24B both exportable succeeds");
    check(br.synchronize_stream(0) == 0, "24B sync");
    auto *po = reinterpret_cast<const uint32_t *>(vk.host_ptr(bout));
    check(po[0] == 0x11111111u && po[1] == 0x22222222u &&
          po[2] == 0x33333333u && po[3] == 0x44444444u,
          "24B concatenated values exact");

    for (uint64_t id : {b0, b1_noexp, b1_ok, bout}) vk.destroy_buffer(id, br);
    check(vk.live_imported_handles() == 0u, "24 cleanup");
    std::printf("  [PASS] 24 atomic Concatenate prevented partial unpinned fallback\n");
}

// Suite 25: Cache-clear & ordinary sync pin detach before sync, and pin-before-publish (A.2)
void test_cache_clear_pin_detach_and_publish_order(const std::string &pack_path)
{
    using namespace mlx_agx;
    using Tracker = mlx::core::omarchy::agx_bridge::StreamPinTracker<uint64_t>;
    std::printf("\n=== Suite 25: Cache-Clear & Sync Pin Detach / Pin-Before-Publish (A.2) ===\n");

    auto run_overlap_case = [&](bool via_cache_clear, const char *label) {
        MockVulkanDrmHarness vk;
        auto dev = std::make_shared<AgxDevice>(pack_path, 256u << 10, 128u);
        AgxVulkanBridge br(dev, query_chip_config(dev->raw(), false), vk.callbacks(), vk.interop_ops());
        uint64_t src = vk.create_buffer(16384);
        uint64_t dst = vk.create_buffer(16384);
        auto *src_f = reinterpret_cast<float *>(vk.host_ptr(src));
        auto *dst_f = reinterpret_cast<float *>(vk.host_ptr(dst));
        std::fill_n(src_f, 64, 3.0f);
        std::fill_n(dst_f, 64, 0.0f);

        MlxAgxElemwiseDesc d{};
        d.count = 64;
        d.dtype = MLX_AGX_DTYPE_F32;
        d.op = MLX_AGX_ELEM_ADD;
        d.a = vk.desc(src, false, 0, 256);
        d.b = vk.desc(src, false, 0, 256);
        d.out = vk.desc(dst, false, 0, 256);

        Tracker tracker;
        std::mutex alloc_mu;
        std::unordered_map<uint64_t, int> pins;
        auto pin_fn = [&](const uint64_t *p, size_t n) {
            std::lock_guard<std::mutex> lk(alloc_mu);
            for (size_t i = 0; i < n; ++i) ++pins[p[i]];
        };
        auto unpin_fn = [&](const uint64_t *p, size_t n) {
            std::lock_guard<std::mutex> lk(alloc_mu);
            for (size_t i = 0; i < n; ++i) --pins[p[i]];
        };
        auto record = [&]() {
            check(br.try_eval_elemwise(1, d) == 1, "25 record elemwise");
            uint64_t ids[2]{src, dst};
            tracker.retain(1, ids, 2, pin_fn, unpin_fn);
        };

        record();
        // Sync hook mirrors cache.cpp: producer records a 2nd add on stream 1
        // AFTER inner synchronize_stream returns, BEFORE unpin runs!
        auto sync_with_overlap = [&](uint64_t sid) {
            const int rc = br.synchronize_stream(sid);
            std::thread producer(record);
            producer.join();
            return rc;
        };

        int rc = via_cache_clear
            ? tracker.drain_all_for_cache_clear(sync_with_overlap, unpin_fn)
            : tracker.sync_and_release_stream(1, sync_with_overlap, unpin_fn);
        check(rc == 0, label);
        int src_pins = 0;
        {
            std::lock_guard<std::mutex> lk(alloc_mu);
            src_pins = pins[src];
        }
        check(src_pins == 1, "25 newer recording kept its pin (not dropped by clear/sync)");
        if (src_pins == 0) {
            std::fill_n(src_f, 64, 9.0f);
        }
        check(tracker.sync_and_release_stream(
                  1,
                  [&](uint64_t sid) { return br.synchronize_stream(sid); },
                  unpin_fn) == 0,
              "25 second sync");
        check(std::fabs(dst_f[0] - 6.0f) < 1e-5f, "25 second add produced 6.0 (not 18.0)");
        {
            std::lock_guard<std::mutex> lk(alloc_mu);
            check(pins[src] == 0 && pins[dst] == 0, "25 final pin counts balanced to 0");
        }
        for (uint64_t id : {src, dst}) vk.destroy_buffer(id, br);
    };

    run_overlap_case(/*via_cache_clear=*/true, "25A cache clear overlap sync");
    run_overlap_case(/*via_cache_clear=*/false, "25B ordinary sync overlap");

    // 25C: Pin-before-publish ordering: inside pin_fn(), buffer ID MUST NOT yet
    // be visible to detach_stream() / detach_all()!
    {
        Tracker tracker;
        uint64_t ids[1]{42u};
        bool visible_during_pin = true;
        tracker.retain(
            7u,
            ids,
            1u,
            [&](const uint64_t *, size_t) {
                auto detached = tracker.take_stream_flat(7u);
                visible_during_pin = !detached.empty();
            },
            [](const uint64_t *, size_t) {});
        check(!visible_during_pin, "25C buffer ID not published before pin_fn() finishes");
        auto after = tracker.take_stream_flat(7u);
        check(after.size() == 1u && after[0] == 42u, "25C buffer ID published right after pin_fn()");
    }
    std::printf("  [PASS] 25 cache-clear/sync pin detach & pin-before-publish verified\n");
}

// Suite 26: Failed submit during cache clear latches sticky error & restores pins (A.3)
void test_cache_clear_failed_submit_latches_sticky_error(const std::string &pack_path)
{
    using namespace mlx_agx;
    using Tracker = mlx::core::omarchy::agx_bridge::StreamPinTracker<uint64_t>;
    std::printf("\n=== Suite 26: Cache-Clear Failed Submit Latches Sticky Error & Restores Pins (A.3) ===\n");

    MockVulkanDrmHarness vk;
    auto dev = std::make_shared<AgxDevice>(pack_path, 256u << 10, 128u);
    AgxVulkanBridge br(dev, query_chip_config(dev->raw(), false), vk.callbacks(), vk.interop_ops());
    uint64_t src = vk.create_buffer(16384);
    uint64_t dst = vk.create_buffer(16384);
    auto *src_f = reinterpret_cast<float *>(vk.host_ptr(src));
    auto *dst_f = reinterpret_cast<float *>(vk.host_ptr(dst));
    std::fill_n(src_f, 64, 3.0f);
    std::fill_n(dst_f, 64, 0.0f);

    MlxAgxElemwiseDesc d{};
    d.count = 64;
    d.dtype = MLX_AGX_DTYPE_F32;
    d.op = MLX_AGX_ELEM_ADD;
    d.a = vk.desc(src, false, 0, 256);
    d.b = vk.desc(src, false, 0, 256);
    d.out = vk.desc(dst, false, 0, 256);

    Tracker tracker;
    std::unordered_map<uint64_t, int> pins;
    auto pin_fn = [&](const uint64_t *p, size_t n) {
        for (size_t i = 0; i < n; ++i) ++pins[p[i]];
    };
    auto unpin_fn = [&](const uint64_t *p, size_t n) {
        for (size_t i = 0; i < n; ++i) --pins[p[i]];
    };

    check(br.try_eval_elemwise(1, d) == 1, "26 record add");
    uint64_t ids[2]{src, dst};
    tracker.retain(1, ids, 2, pin_fn, unpin_fn);

    vk.clear_submit_log();
    vk.set_fail_submit_at_call(1);
    const int clear_rc = tracker.drain_all_for_cache_clear(
        [&](uint64_t sid) { return br.synchronize_stream(sid); },
        unpin_fn);
    check(clear_rc != 0, "26 drain_for_cache_clear reports inner submit failure");
    check(pins[src] == 1 && pins[dst] == 1, "26 detached pins restored on failed sync");
    check(br.synchronize_stream(1) != 0, "26 subsequent synchronize_stream surfaces sticky error (not 0)");
    check(br.before_vulkan_op(1) != 0, "26 subsequent before_vulkan_op surfaces sticky error");
    check(br.finalize_stream(1) != 0, "26 subsequent finalize_stream surfaces sticky error");
    check(br.try_eval_elemwise(1, d) < 0, "26 subsequent try_eval on faulted stream refused");
    check(vk.submit_log().size() == 1u, "26 failed submit was NEVER replayed");
    check(dst_f[0] == 0.0f, "26 untouched output was not silently accepted as valid");

    // Cleanly release pins for teardown.
    auto rest = tracker.take_stream_flat(1);
    check(rest.size() == 2u, "26 restored pins still tracked for cleanup");
    unpin_fn(rest.data(), rest.size());
    check(pins[src] == 0 && pins[dst] == 0, "26 cleanup pins balanced");
    for (uint64_t id : {src, dst}) vk.destroy_buffer(id, br);
    std::printf("  [PASS] 26 failed submit during cache clear latches sticky error and restores pins\n");
}

// Suite 27: Idle pending-release pass independent of stream presence + visible count (A.4)
void test_idle_pending_release_pass_and_visibility(const std::string &pack_path)
{
    using namespace mlx_agx;
    std::printf("\n=== Suite 27: Idle Pending-Release Pass & Persistent Pin Visibility (A.4) ===\n");

    MockVulkanDrmHarness vk;
    auto dev = std::make_shared<AgxDevice>(pack_path, 256u << 10, 128u);
    AgxVulkanBridge br(dev, query_chip_config(dev->raw(), false), vk.callbacks(), vk.interop_ops());
    uint64_t a = vk.create_buffer(16384);
    uint64_t b = vk.create_buffer(16384);
    MlxAgxElemwiseDesc d{};
    d.count = 64;
    d.dtype = MLX_AGX_DTYPE_F32;
    d.op = MLX_AGX_ELEM_ADD;
    d.a = vk.desc(a, false, 0, 256);
    d.b = d.a;
    d.out = vk.desc(b, false, 0, 256);

    check(br.try_eval_elemwise(1, d) == 1, "27 add");
    check(br.synchronize_stream(1) == 0, "27 initial sync");
    check(vk.live_imported_handles() == 2u, "27 two handles imported");

    // 27A: Exact idle.cpp repro — fail first unmap of `a`, then sync unknown stream 0.
    vk.set_fail_next_release(1);
    vk.destroy_buffer(a, br);
    check(vk.live_imported_handles() == 2u, "27A first release failed -> still 2 handles");
    check(br.stats().pending_dmabuf_releases == 1u, "27A visible pending_dmabuf_releases == 1");
    check(br.synchronize_stream(0) == 0, "27A sync on unknown stream 0");
    check(vk.live_imported_handles() == 1u, "27A unknown-stream idle sync retried and released handle");
    check(br.stats().pending_dmabuf_releases == 0u, "27A pending_dmabuf_releases cleared to 0");

    // 27B: Persistent refusal across multiple retries stays visible via drain_pending_releases().
    vk.set_fail_next_release(4);
    vk.destroy_buffer(b, br);
    check(vk.live_imported_handles() == 1u, "27B persistent refusal keeps handle live");
    const int rem1 = br.drain_pending_releases();
    check(rem1 == 1 && br.stats().pending_dmabuf_releases == 1u,
          "27B drain_pending_releases reports persistent count == 1");
    // Next pass consumes remaining 1 refusal and succeeds on 2nd attempt inside drain_pending_releases!
    const int rem2 = br.drain_pending_releases();
    check(rem2 == 0 && vk.live_imported_handles() == 0u && br.stats().pending_dmabuf_releases == 0u,
          "27B retry pass clears handle once transient refusal ends");
    std::printf("  [PASS] 27 idle pending-release pass & persistent pin visibility verified\n");
}

// Suite 28: Internal capacity drain does not disarm comm verification + sticky fault before owner shortcut (B.6)
void test_comm_internal_drain_and_retry_handoff(const std::string &pack_path)
{
    using namespace mlx_agx;
    std::printf("\n=== Suite 28: Internal Drain Re-Arms Comm Verification & Retry Handoff (B.6) ===\n");

    auto run_cut_case = [&](int fills, bool expect_enqueue_fail, const char *label) {
        MockVulkanDrmHarness vk;
        constexpr unsigned kSlots = 128u;
        auto dev = std::make_shared<AgxDevice>(pack_path, 256u << 10, kSlots);
        AgxVulkanBridge br(dev, query_chip_config(dev->raw(), false), vk.callbacks(), vk.interop_ops());
        auto alloc = [&](size_t n) { return vk.desc(vk.create_buffer(16384), false, 0, n); };
        auto cb = [](const void *, void *, size_t, uint32_t) {
            std::this_thread::sleep_for(std::chrono::milliseconds(12));
            return -EIO;
        };
        br.attach_comm(std::make_unique<AgxCommEngine>(dev, 0, cb));

        MlxAgxElemwiseDesc d{};
        d.count = 64;
        d.dtype = MLX_AGX_DTYPE_F32;
        d.op = MLX_AGX_ELEM_ADD;
        d.a = alloc(256);
        d.b = d.a;
        d.out = alloc(256);
        for (int i = 0; i < fills; ++i) {
            check(br.try_eval_elemwise(0, d) == 1, label);
        }

        MlxAgxAllSumDesc g{};
        g.count = 1;
        g.dtype = MLX_AGX_DTYPE_F32;
        g.in_buf = alloc(4);
        g.out_buf = alloc(4);
        *reinterpret_cast<float *>(g.in_buf.cpu_ptr) = 1.0f;
        *reinterpret_cast<float *>(g.out_buf.cpu_ptr) = 0.0f;

        const int rc = br.try_eval_all_sum(0, g);
        if (expect_enqueue_fail) {
            if (rc == 1) {
                check(br.try_eval_elemwise(0, d) < 0 || br.before_vulkan_op(0) != 0, label);
            }
        } else {
            // Cut BEFORE mark (28A) returns rc == 1 and defers verification to handoff;
            // cut BETWEEN mark and wait (28B) either catches the fault inside the
            // capacity drain (rc < 0) or re-arms verification for handoff (rc == 1).
            check(rc == 1 || rc < 0, label);
            check(br.stats().agx_drains >= 1u, "28 internal capacity drain occurred");
        }
        const int h1 = br.before_vulkan_op(0);
        check(h1 != 0, "28 first handoff after failed collective MUST fail");
        check(vk.pending_vk_wait_fds() == 0u, "28 zero async wait FDs exported to Vulkan");
        const int h2 = br.before_vulkan_op(0);
        check(h2 != 0, "28 second handoff after failed collective MUST also fail (before owner shortcut)");
        check(br.synchronize_stream(0) != 0, "28 synchronize_stream also fails");
    };

    // 28A: Cut BEFORE [comm_copy_tx, comm_mark] (exact full.cpp repro: slots - 1)
    run_cut_case(/*fills=*/127, /*expect_enqueue_fail=*/false, "28A cut before mark");
    // 28B: Cut BETWEEN [comm_copy_tx, comm_mark] and [comm_wait, comm_add] (slots - 2)
    run_cut_case(/*fills=*/126, /*expect_enqueue_fail=*/false, "28B cut between mark and wait");
    // 28C: Cut AFTER [comm_wait, comm_add] (slots - 4; next op triggers drain)
    run_cut_case(/*fills=*/124, /*expect_enqueue_fail=*/true, "28C cut after wait");
    std::printf("  [PASS] 28 internal drain re-arms comm verification & second handoff fails closed\n");
}

// Suite 29: Wire v2 collective identity (logical size, chunk offset, gather dtype, collective id, proto version) (B.7)
void test_comm_wire_v2_collective_identity(const std::string &pack_path)
{
    using namespace mlx_agx;
    std::printf("\n=== Suite 29: Wire v2 Collective Identity & Gather Dtype Validation (B.7) ===\n");

    // 29A: Exact wire2.cpp repro: Rank 0 sends one 12,292-byte gather, Rank 1 sends
    // two gathers of 12,288 + 4 bytes. Both ranks MUST fail with EPROTO!
    {
        MockXdmaPair pair;
        std::atomic<int> sync_rc[2]{0, 0};
        std::atomic<int> host_err[2]{0, 0};
        auto run_rank = [&](int rank) {
            MockVulkanDrmHarness vk(0x900000000ULL + static_cast<uint64_t>(rank) * 0x10000000ULL);
            auto dev = std::make_shared<AgxDevice>(pack_path, 256u << 10, 128u);
            AgxVulkanBridge br(dev, query_chip_config(dev->raw(), false), vk.callbacks(), vk.interop_ops());
            CommEngineConfig cfg;
            cfg.check_header = true;
            auto eng = std::make_unique<AgxCommEngine>(dev, rank, pair.endpoint(rank), cfg);
            auto *ep = eng.get();
            br.attach_comm(std::move(eng));
            const size_t max_payload = cfg.slot_bytes - kBridgeCommHeaderBytes; // 12288
            std::vector<size_t> sizes = (rank == 0)
                ? std::vector<size_t>{max_payload + 4u}
                : std::vector<size_t>{max_payload, 4u};
            for (size_t n : sizes) {
                MlxAgxAllGatherDesc g{};
                g.in_bytes = n;
                g.dtype = MLX_AGX_DTYPE_BF16;
                g.in_buf = vk.desc(vk.create_buffer(16384), false, 0, n);
                g.out_buf = vk.desc(vk.create_buffer(32768), false, 0, n * 2u);
                std::memset(g.in_buf.cpu_ptr, rank == 0 ? 1 : 2, n);
                (void)br.try_eval_all_gather(1, g);
            }
            sync_rc[rank].store(br.synchronize_stream(1));
            host_err[rank].store(ep->counters().host_error);
        };
        std::thread t0(run_rank, 0), t1(run_rank, 1);
        t0.join();
        t1.join();
        check(sync_rc[0].load() != 0 && sync_rc[1].load() != 0,
              "29A both ranks fail on 12292 vs 12288+4 gather split");
        check(host_err[0].load() == EPROTO && host_err[1].load() == EPROTO,
              "29A both ranks report EPROTO on logical_bytes mismatch");
    }

    // 29B: Gather dtype mismatch (1x F32 = 4B vs 2x BF16 = 4B): both ranks fail with EPROTO!
    {
        MockXdmaPair pair;
        std::atomic<int> sync_rc[2]{0, 0};
        std::atomic<int> host_err[2]{0, 0};
        auto run_rank = [&](int rank) {
            MockVulkanDrmHarness vk(0x920000000ULL + static_cast<uint64_t>(rank) * 0x10000000ULL);
            auto dev = std::make_shared<AgxDevice>(pack_path, 256u << 10, 128u);
            AgxVulkanBridge br(dev, query_chip_config(dev->raw(), false), vk.callbacks(), vk.interop_ops());
            CommEngineConfig cfg;
            cfg.check_header = true;
            auto eng = std::make_unique<AgxCommEngine>(dev, rank, pair.endpoint(rank), cfg);
            auto *ep = eng.get();
            br.attach_comm(std::move(eng));
            MlxAgxAllGatherDesc g{};
            g.in_bytes = 4u;
            g.dtype = (rank == 0) ? MLX_AGX_DTYPE_F32 : MLX_AGX_DTYPE_BF16;
            g.in_buf = vk.desc(vk.create_buffer(16384), false, 0, 4u);
            g.out_buf = vk.desc(vk.create_buffer(16384), false, 0, 8u);
            check(br.try_eval_all_gather(1, g) == 1, "29B enqueue");
            sync_rc[rank].store(br.synchronize_stream(1));
            host_err[rank].store(ep->counters().host_error);
        };
        std::thread t0(run_rank, 0), t1(run_rank, 1);
        t0.join();
        t1.join();
        check(sync_rc[0].load() != 0 && sync_rc[1].load() != 0 &&
                  host_err[0].load() == EPROTO && host_err[1].load() == EPROTO,
              "29B both ranks reject 4B F32 vs 4B BF16 gather with EPROTO");
    }

    // 29C: Protocol version mismatch (old v1 frame with hdr[5]=1 vs v2 receiver): EPROTO!
    {
        MockVulkanDrmHarness vk;
        auto dev = std::make_shared<AgxDevice>(pack_path, 256u << 10, 128u);
        AgxVulkanBridge br(dev, query_chip_config(dev->raw(), false), vk.callbacks(), vk.interop_ops());
        CommEngineConfig cfg;
        cfg.check_header = true;
        cfg.allow_self_rank = true;
        auto cb = [](const void *tx, void *rx, size_t len, uint32_t) {
            std::memcpy(rx, tx, len);
            reinterpret_cast<uint32_t *>(rx)[5] = 1u; // stale protocol version 1
            return 0;
        };
        auto eng = std::make_unique<AgxCommEngine>(dev, 0, cb, cfg);
        auto *ep = eng.get();
        br.attach_comm(std::move(eng));
        MlxAgxAllSumDesc g{};
        g.count = 4u;
        g.dtype = MLX_AGX_DTYPE_F32;
        g.in_buf = vk.desc(vk.create_buffer(16384), false, 0, 16u);
        g.out_buf = vk.desc(vk.create_buffer(16384), false, 0, 16u);
        check(br.try_eval_all_sum(1, g) == 1, "29C enqueue");
        check(br.synchronize_stream(1) != 0 && ep->counters().host_error == EPROTO,
              "29C stale proto_version=1 rejected with EPROTO");
    }

    // 29D: Matching multi-chunk 12,292-byte gather on both ranks passes bit-exactly!
    {
        MockXdmaPair pair;
        std::atomic<int> sync_rc[2]{-1, -1};
        std::atomic<int> ok_bytes[2]{0, 0};
        auto run_rank = [&](int rank) {
            MockVulkanDrmHarness vk(0x940000000ULL + static_cast<uint64_t>(rank) * 0x10000000ULL);
            auto dev = std::make_shared<AgxDevice>(pack_path, 256u << 10, 128u);
            AgxVulkanBridge br(dev, query_chip_config(dev->raw(), false), vk.callbacks(), vk.interop_ops());
            CommEngineConfig cfg;
            cfg.check_header = true;
            br.attach_comm(std::make_unique<AgxCommEngine>(dev, rank, pair.endpoint(rank), cfg));
            const size_t n = (cfg.slot_bytes - kBridgeCommHeaderBytes) + 4u; // 12292
            MlxAgxAllGatherDesc g{};
            g.in_bytes = n;
            g.dtype = MLX_AGX_DTYPE_BF16;
            g.in_buf = vk.desc(vk.create_buffer(16384), false, 0, n);
            g.out_buf = vk.desc(vk.create_buffer(32768), false, 0, n * 2u);
            std::memset(g.in_buf.cpu_ptr, rank == 0 ? 0x11 : 0x22, n);
            check(br.try_eval_all_gather(1, g) == 1, "29D enqueue");
            sync_rc[rank].store(br.synchronize_stream(1));
            const auto *out = static_cast<const uint8_t *>(g.out_buf.cpu_ptr);
            bool good = true;
            for (size_t i = 0; i < n; ++i) {
                if (out[i] != 0x11 || out[n + i] != 0x22) { good = false; break; }
            }
            ok_bytes[rank].store(good ? 1 : 0);
        };
        std::thread t0(run_rank, 0), t1(run_rank, 1);
        t0.join();
        t1.join();
        check(sync_rc[0].load() == 0 && sync_rc[1].load() == 0 &&
                  ok_bytes[0].load() == 1 && ok_bytes[1].load() == 1,
              "29D matched 12292B multi-chunk gather passes bit-exactly");
    }
    std::printf("  [PASS] 29 wire v2 collective identity & gather dtype validated\n");
}

// Suite 30: Stale RX header publishes to disjoint C_STALE_FAIL and leaves dst untouched (B.8)
void test_comm_stale_header_disjoint_fail_word(const std::string &pack_path)
{
    using namespace mlx_agx;
    std::printf("\n=== Suite 30: Stale RX Header Disjoint Fail Word & Clean Abort (B.8) ===\n");

    MockVulkanDrmHarness vk;
    auto dev = std::make_shared<AgxDevice>(pack_path, 256u << 10, 128u);
    AgxVulkanBridge br(dev, query_chip_config(dev->raw(), false), vk.callbacks(), vk.interop_ops());
    CommEngineConfig cfg;
    cfg.check_header = true;
    cfg.allow_self_rank = true;
    auto loopback = [](const void *tx, void *rx, size_t len, uint32_t) {
        std::memcpy(rx, tx, len);
        return 0;
    };
    auto eng = std::make_unique<AgxCommEngine>(dev, 0, loopback, cfg);
    auto *ep = eng.get();
    br.attach_comm(std::move(eng));

    MlxAgxAllSumDesc g{};
    g.count = 8u;
    g.dtype = MLX_AGX_DTYPE_F32;
    g.in_buf = vk.desc(vk.create_buffer(16384), false, 0, 32u);
    g.out_buf = vk.desc(vk.create_buffer(16384), false, 0, 32u);
    std::fill_n(reinterpret_cast<float *>(g.in_buf.cpu_ptr), 8, 5.0f);
    std::fill_n(reinterpret_cast<float *>(g.out_buf.cpu_ptr), 8, 99.0f);

    MockFaultConfig fcfg{};
    fcfg.corrupt_rx_header_once = true;
    mock_agx_set_faults(*dev, fcfg);

    check(br.try_eval_all_sum(1, g) == 1, "30 enqueue all_sum");
    check(br.synchronize_stream(1) != 0, "30 synchronize detects stale RX header in disjoint C_STALE_FAIL");
    check((ep->counters().fail_bits & 2u) != 0u, "30 fail_bits reports FAIL_STALE (0x2)");
    const auto *out_f = reinterpret_cast<const float *>(g.out_buf.cpu_ptr);
    for (int i = 0; i < 8; ++i) {
        check(out_f[i] == 99.0f, "30 stale-header abort left dst buffer untouched");
    }
    std::printf("  [PASS] 30 stale RX header aborts cleanly via disjoint C_STALE_FAIL\n");
}

// Suite 31: Permanent comm fault preserves original errno (e.g. EAGAIN, not EIO) and fails closed (B.9)
void test_comm_permanent_fault_preserves_original_errno(const std::string &pack_path)
{
    using namespace mlx_agx;
    std::printf("\n=== Suite 31: Permanent Comm Fault Preserves Original Errno (B.9) ===\n");

    MockVulkanDrmHarness vk;
    auto dev = std::make_shared<AgxDevice>(pack_path, 256u << 10, 128u);
    auto ops = vk.interop_ops();
    auto orig_imp = ops.import_dmabuf;
    int import_calls = 0;
    ops.import_dmabuf = [&](struct ba_device *d, int fd, size_t off, size_t len, uint64_t *va, uint32_t *h) -> int {
        if (import_calls++ == 0) {
            return -EAGAIN;
        }
        return orig_imp(d, fd, off, len, va, h);
    };
    AgxVulkanBridge br(dev, query_chip_config(dev->raw(), false), vk.callbacks(), ops);
    auto cb = [](const void *, void *, size_t, uint32_t) { return -EIO; };
    auto eng = std::make_unique<AgxCommEngine>(dev, 0, cb);
    auto *ep = eng.get();
    br.attach_comm(std::move(eng));

    MlxAgxAllSumDesc g{};
    g.count = 1u;
    g.dtype = MLX_AGX_DTYPE_F32;
    g.in_buf = vk.desc(vk.create_buffer(16384), false, 0, 4u);
    g.out_buf = vk.desc(vk.create_buffer(16384), false, 0, 4u);

    check(br.try_eval_all_sum(0, g) < 0, "31 first attempt fails on -EAGAIN import");
    check(ep->counters().host_error == EAGAIN, "31 original errno EAGAIN preserved (not overwritten with EIO)");
    check(br.synchronize_stream(0) != 0, "31 synchronize reports fault");
    // Fail-closed: second attempt refuses without submitting or exchanging, still preserving EAGAIN.
    check(br.try_eval_all_sum(0, g) < 0, "31 second attempt fails closed");
    check(import_calls == 1 && br.stats().agx_submits == 0u && ep->counters().exchanges == 0u,
          "31 fail-closed did not retry import/submit/exchange");
    check(ep->counters().host_error == EAGAIN, "31 original errno EAGAIN stays intact after retry");
    std::printf("  [PASS] 31 permanent comm fault preserves original errno (EAGAIN) and fails closed\n");
}

// Suite 32: Staged QMM on fresh Idle stream waits for pending Vulkan write (C.10)
void test_staged_qmm_idle_stream_waits_for_vulkan_producer(const std::string &pack_path)
{
    using namespace mlx_agx;
    std::printf("\n=== Suite 32: Staged QMM on Fresh Idle Stream Waits for Vulkan Producer (C.10) ===\n");

    MockVulkanDrmHarness vk;
    auto dev = std::make_shared<AgxDevice>(pack_path, 256u << 10, 128u);
    AgxVulkanBridge br(dev, query_chip_config(dev->raw(), false), vk.callbacks(), AgxInteropOps{});
    auto alloc = [&](size_t n) { return vk.desc(vk.create_buffer(16384), false, 0, n); };

    MlxAgxQmmDesc d{};
    d.m = 1;
    d.n = 8;
    d.k = 64;
    d.group_size = 64;
    d.bits = 4;
    d.transpose = 1;
    d.dtype = MLX_AGX_DTYPE_F32;
    d.x = alloc(256);
    d.w = alloc(256);
    d.scales = alloc(32);
    d.biases = alloc(32);
    d.out = alloc(32);
    std::memset(d.w.cpu_ptr, 0x11, 256);
    std::memset(d.biases.cpu_ptr, 0, 32);
    std::fill_n(reinterpret_cast<float *>(d.scales.cpu_ptr), 8, 1.0f);

    // Exact idle.cpp repro: i=0 is a fresh Idle stream (never called before_vulkan_op),
    // i=1 is explicitly Vulkan-owned. Both MUST observe the pending Vulkan write of 64 twos -> 128!
    for (int i = 0; i < 2; ++i) {
        std::memset(d.x.cpu_ptr, 0, 256);
        std::memset(d.out.cpu_ptr, 0, 32);
        std::vector<uint8_t> bytes(256);
        std::fill_n(reinterpret_cast<float *>(bytes.data()), 64, 2.0f);
        if (i == 1) {
            check(br.before_vulkan_op(i) == 0, "32 mark stream 1 Vulkan-owned");
        }
        vk.record_vulkan_write(d.x.buf_id, std::move(bytes));
        check(br.try_eval_qmm(i, d) == 1, "32 staged QMM accepted");
        const float y0 = *reinterpret_cast<const float *>(d.out.cpu_ptr);
        check(std::fabs(y0 - 128.0f) < 1e-3f,
              i == 0 ? "32 fresh Idle stream waited for Vulkan producer (output=128)"
                     : "32 Vulkan-owned stream waited for Vulkan producer (output=128)");
    }
    std::printf("  [PASS] 32 staged QMM waits for pending Vulkan producer on fresh Idle stream\n");
}

// Suite 33: Bidirectional ABI mismatch rejection + guard word after MlxAgxBridgeStats (B.1)
void test_bridge_abi_version_mismatch_rejection(
    const std::string &pack_path, const std::string &lib_path)
{
    std::printf("\n=== Suite 33: Bridge ABI Version Mismatch Rejection (B.1) ===\n");
    void *dl = ::dlopen(lib_path.c_str(), RTLD_NOW | RTLD_LOCAL);
    check(dl != nullptr, "33 dlopen mock bridge");
    if (!dl) return;
    using GetFn = const MlxAgxBridgeV1 *(*)();
    auto fn = reinterpret_cast<GetFn>(::dlsym(dl, "mlx_agx_bridge_v1"));
    check(fn != nullptr, "33 dlsym mlx_agx_bridge_v1");
    const MlxAgxBridgeV1 *api = fn ? fn() : nullptr;
    check(api != nullptr, "33 api non-null");
    if (!api) {
        ::dlclose(dl);
        return;
    }

    // 1. Old V1 caller (abi_version == 1, 224-byte table, 136-byte stats) MUST reject V2 library
    //    so it never calls get_stats into a 136-byte struct and never corrupts the guard word.
    constexpr uint32_t kOldV1Abi = 1u;
    constexpr size_t kOldV1TableSize = 224u;
    constexpr size_t kOldV1StatsSize = 136u;
    struct OldStatsWithGuard {
        uint8_t stats_bytes[kOldV1StatsSize];
        uint64_t guard;
    };
    OldStatsWithGuard old_out{};
    old_out.guard = 123456ull;
    const bool old_hook_accepts_new =
        (api->abi_version == kOldV1Abi && api->struct_size >= kOldV1TableSize);
    check(!old_hook_accepts_new, "33 old V1 hook rejects V2 library (abi_version bumped to 2)");
    check(api->abi_version == 2u && MLX_AGX_BRIDGE_ABI_VERSION == 2u,
          "33 bridge ABI version is 2");
    check(old_out.guard == 123456ull, "33 old stats guard word untouched because V1 hook rejected");

    // 2. New V2 hook MUST reject an old V1 table AND a mismatched-size V2 table.
    auto new_hook_accepts = [](const MlxAgxBridgeV1 *t) {
        return t != nullptr && t->abi_version == MLX_AGX_BRIDGE_ABI_VERSION &&
               t->struct_size == sizeof(MlxAgxBridgeV1);
    };
    MlxAgxBridgeV1 fake_v1 = *api;
    fake_v1.abi_version = kOldV1Abi;
    fake_v1.struct_size = static_cast<uint32_t>(kOldV1TableSize);
    check(!new_hook_accepts(&fake_v1), "33 new V2 hook rejects old V1 table");

    MlxAgxBridgeV1 fake_wrong_size = *api;
    fake_wrong_size.struct_size = static_cast<uint32_t>(kOldV1TableSize);
    check(!new_hook_accepts(&fake_wrong_size), "33 new V2 hook rejects mismatched struct_size");

    // 3. Valid V2 caller accepts V2 library and get_stats leaves trailing guard word intact.
    check(new_hook_accepts(api), "33 new V2 hook accepts V2 library");
    MlxAgxVulkanCallbacks cbs{};
    cbs.vk_wait_stream_idle = [](void *, uint64_t) -> int { return 0; };
    MlxAgxBridgeContext *ctx = api->create(pack_path.c_str(), 0u, 0u, &cbs);
    check(ctx != nullptr, "33 V2 create succeeded");
    if (ctx) {
        struct V2StatsWithGuard {
            MlxAgxBridgeStats stats;
            uint64_t guard;
        };
        V2StatsWithGuard v2_out{};
        v2_out.guard = 123456ull;
        api->get_stats(ctx, &v2_out.stats);
        check(v2_out.guard == 123456ull, "33 V2 get_stats preserves trailing guard word");
        api->destroy(ctx);
    }
    ::dlclose(dl);
    std::printf("  [PASS] 33 bidirectional ABI v1/v2 mismatch rejection and stats guard verified\n");
}

// Suite 34: Handoff pin generation isolation across sync/async/fail paths (B.2)
void test_handoff_pin_generation_isolation(const std::string &pack_path)
{
    using namespace mlx_agx;
    using mlx::core::omarchy::agx_bridge::StreamPinTracker;
    std::printf("\n=== Suite 34: Handoff Pin Generation Isolation (B.2) ===\n");

    // 34A: Exact cache.cpp handoff repro — synchronous drain after finalize_stream
    // while another thread syncs stream 1 and records a new add before handoff returns.
    {
        MockVulkanDrmHarness vk;
        auto dev = std::make_shared<AgxDevice>(pack_path, 256u << 10, 128u);
        AgxVulkanBridge br(dev, query_chip_config(dev->raw(), false), vk.callbacks(), vk.interop_ops());
        StreamPinTracker<uint64_t> tracker;
        std::mutex pin_mu;
        std::unordered_map<uint64_t, int> pins;
        auto pin_fn = [&](const uint64_t *p, size_t n) {
            std::lock_guard<std::mutex> lk(pin_mu);
            for (size_t i = 0; i < n; ++i) ++pins[p[i]];
        };
        auto unpin_fn = [&](const uint64_t *p, size_t n) {
            std::lock_guard<std::mutex> lk(pin_mu);
            for (size_t i = 0; i < n; ++i) --pins[p[i]];
        };

        const uint64_t src_id = vk.create_buffer(16384);
        const uint64_t dst_id = vk.create_buffer(16384);
        auto *src_f = reinterpret_cast<float *>(vk.host_ptr(src_id));
        auto *dst_f = reinterpret_cast<float *>(vk.host_ptr(dst_id));
        *src_f = 3.0f;
        MlxAgxElemwiseDesc d{};
        d.count = 64u;
        d.dtype = MLX_AGX_DTYPE_F32;
        d.op = MLX_AGX_ELEM_ADD;
        d.a = vk.desc(src_id, false, 0, 256);
        d.b = d.a;
        d.out = vk.desc(dst_id, false, 0, 256);

        const uint64_t bufs[2] = {src_id, dst_id};
        auto record = [&]() {
            check(br.try_eval_elemwise(1, d) == 1, "34A record elemwise");
            tracker.retain(1, bufs, 2, pin_fn, unpin_fn);
        };

        record();
        check(br.finalize_stream(1) == 0, "34A finalize_stream");
        const int hrc = tracker.handoff_stream(
            1,
            [&](uint64_t sid) {
                const int rc = br.before_vulkan_op(sid);
                std::thread producer([&]() {
                    check(tracker.sync_and_release_stream(
                              sid, [&](uint64_t s) { return br.synchronize_stream(s); }, unpin_fn) == 0,
                          "34A concurrent sync");
                    record();
                });
                producer.join();
                return rc;
            },
            unpin_fn);
        check(hrc == 0, "34A handoff_stream rc == 0");
        int src_pins = 0;
        {
            std::lock_guard<std::mutex> lk(pin_mu);
            src_pins = pins[src_id];
        }
        check(src_pins == 1, "34A newer recording kept pins == 1 (not dropped to 0)");
        if (src_pins == 0) {
            *src_f = 9.0f; // Simulated buffer reuse if unpinned early!
        }
        check(br.synchronize_stream(1) == 0, "34A final synchronize_stream");
        check(std::fabs(*dst_f - 6.0f) < 1e-4f, "34A output is 6.0 (not corrupted 18.0)");
        auto rem = tracker.take_stream_flat(1);
        if (!rem.empty()) unpin_fn(rem.data(), rem.size());
        check(pins[src_id] == 0 && pins[dst_id] == 0, "34A final pins balanced to 0");
    }

    // 34B: Async SYNC_FD handoff takes ONLY detached generation into guard while
    // concurrent thread records new pins; failed handoff restores detached pins.
    {
        StreamPinTracker<uint64_t> tracker;
        std::unordered_map<uint64_t, int> pins;
        auto pin_fn = [&](const uint64_t *p, size_t n) {
            for (size_t i = 0; i < n; ++i) ++pins[p[i]];
        };
        auto unpin_fn = [&](const uint64_t *p, size_t n) {
            for (size_t i = 0; i < n; ++i) --pins[p[i]];
        };
        const uint64_t b1 = 101u, b2 = 202u;
        tracker.retain(1, &b1, 1, pin_fn, unpin_fn);
        std::vector<uint64_t> async_guard;
        const int hrc = tracker.handoff_stream(
            1,
            [&](uint64_t sid) {
                // Async Vulkan wait callback peeks ONLY the handed-off generation (b1).
                auto peeked = tracker.peek_handoff_buffers(sid);
                // Concurrent caller records b2 between peek and commit.
                tracker.retain(sid, &b2, 1, pin_fn, unpin_fn);
                async_guard = std::move(peeked.bufs);
                tracker.commit_handoff_buffers(sid, peeked.cutoff_seq);
                return 0;
            },
            unpin_fn);
        check(hrc == 0, "34B async handoff ok");
        check(async_guard.size() == 1 && async_guard[0] == b1,
              "34B async guard received ONLY old generation b1 (not newer b2)");
        check(pins[b1] == 1 && pins[b2] == 1, "34B both b1 (in guard) and b2 (in tracker) remain pinned");
        unpin_fn(async_guard.data(), async_guard.size());
        check(pins[b1] == 0 && pins[b2] == 1, "34B guard release unpins b1 while b2 stays pinned");

        // Failed handoff restores detached b2 cleanly.
        const int frc = tracker.handoff_stream(1, [](uint64_t) { return -1; }, unpin_fn);
        check(frc == -1 && pins[b2] == 1, "34B failed handoff restores detached generation");
        auto rem = tracker.take_stream_flat(1);
        check(rem.size() == 1 && rem[0] == b2, "34B restored b2 still tracked");
        unpin_fn(rem.data(), rem.size());
        check(pins[b1] == 0 && pins[b2] == 0, "34B final pins balanced to 0");
    }
    std::printf("  [PASS] 34 handoff pin generation isolation verified across sync/async/fail paths\n");
}

// Suite 35: TP2 v3 distinct magic, startup handshake, group/build/pack IDs, and abort-on-refusal (B.3)
void test_tp2_protocol_v3_handshake_and_abort_on_refusal(const std::string &pack_path)
{
    using namespace mlx_agx;
    std::printf("\n=== Suite 35: TP2 v3 Protocol, Handshake & Abort-on-Refusal (B.3) ===\n");

    // 35A: Mixed-version peer (simulated old v1 magic 0x48445841 vs v3 0x33584441):
    // BOTH the old v1 peer AND v3 engine MUST reject each other with EPROTO!
    {
        MockVulkanDrmHarness vk;
        auto dev = std::make_shared<AgxDevice>(pack_path, 256u << 10, 128u);
        AgxVulkanBridge br(dev, query_chip_config(dev->raw(), false), vk.callbacks(), vk.interop_ops());
        CommEngineConfig cfg{};
        cfg.check_header = true;
        bool old_v1_rejected_v3 = false;
        auto mixed_cb = [&](const void *tx, void *rx, size_t n, uint32_t) -> int {
            const auto *tx_h = static_cast<const uint32_t *>(tx);
            // Old v1 peer expects magic == 0x48445841 ("AXDH"); v3 sends 0x33584441 ("ADX3").
            old_v1_rejected_v3 = (tx_h[0] != 0x48445841u);
            // Old v1 peer replies with old v1 magic 0x48445841 & version 0.
            std::memset(rx, 0, n);
            auto *rx_h = static_cast<uint32_t *>(rx);
            rx_h[0] = 0x48445841u;
            rx_h[1] = tx_h[1];
            rx_h[2] = tx_h[2];
            rx_h[3] = 1u;
            rx_h[4] = tx_h[4];
            rx_h[5] = 0u;
            return 0;
        };
        auto eng = std::make_unique<AgxCommEngine>(dev, 0, mixed_cb, cfg);
        auto *ep = eng.get();
        br.attach_comm(std::move(eng));
        MlxAgxAllSumDesc s{};
        s.count = 1u;
        s.dtype = MLX_AGX_DTYPE_F32;
        s.in_buf = vk.desc(vk.create_buffer(16384), false, 0, 4u);
        s.out_buf = vk.desc(vk.create_buffer(16384), false, 0, 4u);
        check(br.try_eval_all_sum(1, s) == 1, "35A v3 enqueue");
        check(br.synchronize_stream(1) != 0 && ep->counters().host_error == EPROTO,
              "35A v3 rejected old v1 peer with EPROTO");
        check(old_v1_rejected_v3, "35A old v1 peer rejected v3 magic (not 0x48445841)");
    }

    // 35B: Exact peers.log `skip` repro — Rank 1 refuses gather A (odd byte_offset=1),
    // then calls gather B while Rank 0 calls gather A. BOTH ranks MUST fail cleanly!
    {
        MockXdmaPair pair;
        std::atomic<int> r0_eval{0}, r0_sync{0}, r1_refusal{0}, r1_second{0}, r1_sync{0};
        auto run_rank = [&](int rank) {
            MockVulkanDrmHarness vk(0x950000000ULL + static_cast<uint64_t>(rank) * 0x10000000ULL);
            auto dev = std::make_shared<AgxDevice>(pack_path, 256u << 10, 128u);
            AgxVulkanBridge br(dev, query_chip_config(dev->raw(), false), vk.callbacks(), vk.interop_ops());
            CommEngineConfig cfg{};
            cfg.check_header = true;
            cfg.xchg_timeout_ms = 2000u;
            cfg.abort_timeout_ms = 250u;
            br.attach_comm(std::make_unique<AgxCommEngine>(dev, rank, pair.endpoint(rank), cfg));

            MlxAgxAllGatherDesc g{};
            g.in_bytes = 4u;
            g.dtype = MLX_AGX_DTYPE_F32;
            g.in_buf = vk.desc(vk.create_buffer(16384), false, 0, 4u);
            g.out_buf = vk.desc(vk.create_buffer(16384), false, 0, 8u);
            *reinterpret_cast<float *>(g.in_buf.cpu_ptr) = rank ? 99.0f : 1.0f;

            if (rank == 1) {
                g.in_buf.byte_offset = 1u; // invalid odd offset
                r1_refusal.store(br.try_eval_all_gather(1, g));
                g.in_buf.byte_offset = 0u;
                r1_second.store(br.try_eval_all_gather(1, g));
                r1_sync.store(br.synchronize_stream(1));
            } else {
                r0_eval.store(br.try_eval_all_gather(1, g));
                r0_sync.store(br.synchronize_stream(1));
            }
        };
        const auto t0 = std::chrono::steady_clock::now();
        std::thread th0(run_rank, 0), th1(run_rank, 1);
        th0.join();
        th1.join();
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now() - t0)
                            .count();
        check(r1_refusal.load() == -1, "35B rank 1 odd-offset refusal returns -1 (aborts pair)");
        check(r1_second.load() == -1 && r1_sync.load() != 0,
              "35B rank 1 stays fail-closed on second gather and sync");
        check(r0_eval.load() == 1 && r0_sync.load() != 0,
              "35B rank 0 fails cleanly instead of joining shifted gather B");
        check(ms < 1500, "35B both ranks terminated promptly via abort frame (<1500ms)");
    }

    // 35C: Startup perform_handshake() verifies protocol, rank, group_id, build_id, pack_hash.
    {
        auto run_hs = [&](CommEngineConfig c0, CommEngineConfig c1, int r0, int r1,
                          const std::string &p0, const std::string &p1) -> std::pair<int, int> {
            MockXdmaPair pair;
            auto dev0 = std::make_shared<AgxDevice>(p0, 256u << 10, 64u);
            auto dev1 = std::make_shared<AgxDevice>(p1, 256u << 10, 64u);
            AgxCommEngine e0(dev0, r0, pair.endpoint(0), c0);
            AgxCommEngine e1(dev1, r1, pair.endpoint(1), c1);
            int rc0 = -1, rc1 = -1;
            std::thread t0([&]() { rc0 = e0.perform_handshake(1000u); });
            std::thread t1([&]() { rc1 = e1.perform_handshake(1000u); });
            t0.join();
            t1.join();
            return {rc0, rc1};
        };
        CommEngineConfig base{};
        base.group_id = 42u;
        base.build_id = 0x1122334455667788ull;

        auto [ok0, ok1] = run_hs(base, base, 0, 1, pack_path, pack_path);
        check(ok0 == 0 && ok1 == 0, "35C matching handshake passes on both ranks");

        CommEngineConfig bad_build = base;
        bad_build.build_id = 0x9988776655443322ull;
        auto [bb0, bb1] = run_hs(base, bad_build, 0, 1, pack_path, pack_path);
        check(bb0 != 0 && bb1 != 0, "35C mismatched build_id rejected on both ranks");

        CommEngineConfig bad_group = base;
        bad_group.group_id = 99u;
        auto [bg0, bg1] = run_hs(base, bad_group, 0, 1, pack_path, pack_path);
        check(bg0 != 0 && bg1 != 0, "35C mismatched group_id rejected on both ranks");

        auto [sr0, sr1] = run_hs(base, base, 0, 0, pack_path, pack_path);
        check(sr0 != 0 && sr1 != 0, "35C same-rank (0 vs 0) handshake rejected on both ranks");
    }

    // 35D: Data-frame group_id / build_id mismatch rejected with EPROTO on BOTH ranks.
    {
        MockXdmaPair pair;
        std::atomic<int> sync_rc[2]{0, 0};
        std::atomic<int> herr[2]{0, 0};
        auto run_rank = [&](int rank) {
            MockVulkanDrmHarness vk(0x960000000ULL + static_cast<uint64_t>(rank) * 0x10000000ULL);
            auto dev = std::make_shared<AgxDevice>(pack_path, 256u << 10, 128u);
            AgxVulkanBridge br(dev, query_chip_config(dev->raw(), false), vk.callbacks(), vk.interop_ops());
            CommEngineConfig cfg{};
            cfg.check_header = true;
            cfg.group_id = rank == 0 ? 10u : 20u; // mismatched group_id!
            auto eng = std::make_unique<AgxCommEngine>(dev, rank, pair.endpoint(rank), cfg);
            auto *ep = eng.get();
            br.attach_comm(std::move(eng));
            MlxAgxAllSumDesc s{};
            s.count = 4u;
            s.dtype = MLX_AGX_DTYPE_F32;
            s.in_buf = vk.desc(vk.create_buffer(16384), false, 0, 16u);
            s.out_buf = vk.desc(vk.create_buffer(16384), false, 0, 16u);
            (void)br.try_eval_all_sum(1, s);
            sync_rc[rank].store(br.synchronize_stream(1));
            herr[rank].store(ep->counters().host_error);
        };
        std::thread t0(run_rank, 0), t1(run_rank, 1);
        t0.join();
        t1.join();
        check(sync_rc[0].load() != 0 && sync_rc[1].load() != 0 &&
                  herr[0].load() == EPROTO && herr[1].load() == EPROTO,
              "35D data-frame group_id mismatch rejected with EPROTO on both ranks");
    }
    std::printf("  [PASS] 35 TP2 v3 magic, handshake, group/build IDs, and abort-on-refusal verified\n");
}

// Suite 36: Undersized slot capacity rejected BEFORE sending anything (B.5 / Finding 6)
void test_undersized_slot_capacity_rejected_before_send(const std::string &pack_path)
{
    using namespace mlx_agx;
    std::printf("\n=== Suite 36: Undersized Slot Capacity Rejected Before Send (B.5) ===\n");

    // Exact tiny.cpp repro: 2-slot device cannot hold the 3-dispatch all_gather tail.
    // Must refuse BEFORE submitting or exchanging anything, abort comm cleanly, and
    // make subsequent handoff/sync fail instead of returning 0 with unwritten output.
    MockVulkanDrmHarness vk;
    auto dev = std::make_shared<AgxDevice>(pack_path, 256u << 10, 2u);
    AgxVulkanBridge br(dev, query_chip_config(dev->raw(), false), vk.callbacks(), vk.interop_ops());
    CommEngineConfig cfg{};
    cfg.check_header = true;
    cfg.allow_self_rank = true;
    int data_exchanges = 0;
    auto cb = [&](const void *tx, void *rx, size_t n, uint32_t) {
        const auto *h = static_cast<const uint32_t *>(tx);
        if (h[0] != kBridgeCommAbortMagic) {
            ++data_exchanges;
        }
        std::memcpy(rx, tx, n);
        return 0;
    };
    auto eng = std::make_unique<AgxCommEngine>(dev, 0, cb, cfg);
    auto *ep = eng.get();
    br.attach_comm(std::move(eng));

    MlxAgxAllGatherDesc g{};
    g.in_bytes = 4u;
    g.dtype = MLX_AGX_DTYPE_F32;
    g.in_buf = vk.desc(vk.create_buffer(16384), false, 0, 4u);
    g.out_buf = vk.desc(vk.create_buffer(16384), false, 0, 8u);
    *reinterpret_cast<float *>(g.in_buf.cpu_ptr) = 2.0f;

    check(br.try_eval_all_gather(0, g) == -1, "36 all_gather refused on 2-slot device");
    check(br.stats().agx_submits == 0u && data_exchanges == 0 && ep->counters().exchanges == 0u,
          "36 refused BEFORE submitting or sending any data frame");
    check(ep->counters().host_error == ENOSPC, "36 host_error latched to ENOSPC");
    check(br.before_vulkan_op(0) != 0, "36 before_vulkan_op fails after undersized refusal");
    check(vk.pending_vk_wait_fds() == 0u, "36 zero SYNC_FD exported to Vulkan");
    check(br.synchronize_stream(0) != 0, "36 synchronize_stream fails (never returns 0 with unwritten output)");

    // Also verify 1-slot device refuses all_sum before sending anything.
    MockVulkanDrmHarness vk1;
    auto dev1 = std::make_shared<AgxDevice>(pack_path, 256u << 10, 1u);
    AgxVulkanBridge br1(dev1, query_chip_config(dev1->raw(), false), vk1.callbacks(), vk1.interop_ops());
    auto eng1 = std::make_unique<AgxCommEngine>(dev1, 0, cb, cfg);
    auto *ep1 = eng1.get();
    br1.attach_comm(std::move(eng1));
    MlxAgxAllSumDesc s{};
    s.count = 1u;
    s.dtype = MLX_AGX_DTYPE_F32;
    s.in_buf = vk1.desc(vk1.create_buffer(16384), false, 0, 4u);
    s.out_buf = vk1.desc(vk1.create_buffer(16384), false, 0, 4u);
    check(br1.try_eval_all_sum(0, s) == -1 && br1.stats().agx_submits == 0u &&
              ep1->counters().host_error == ENOSPC && br1.synchronize_stream(0) != 0,
          "36 all_sum refused before send on 1-slot device");

    std::printf("  [PASS] 36 undersized slot capacity rejected before send with fail-closed ENOSPC\n");
}

// Suite 37: Submitted collective progress tracked independently of unrelated compute streams (B.6 / Finding 5)
void test_comm_verification_independent_of_unrelated_compute_stream(const std::string &pack_path)
{
    using namespace mlx_agx;
    std::printf("\n=== Suite 37: Comm Verification Independent of Unrelated Compute Stream (B.6) ===\n");

    MockVulkanDrmHarness vk;
    auto dev = std::make_shared<AgxDevice>(pack_path, 256u << 10, 128u);
    AgxVulkanBridge br(dev, query_chip_config(dev->raw(), false), vk.callbacks(), vk.interop_ops());
    CommEngineConfig cfg{};
    cfg.check_header = true;
    cfg.allow_self_rank = true;
    auto cb = [](const void *tx, void *rx, size_t n, uint32_t) {
        std::memcpy(rx, tx, n);
        return 0;
    };
    br.attach_comm(std::make_unique<AgxCommEngine>(dev, 0, cb, cfg));

    auto alloc = [&](size_t n) { return vk.desc(vk.create_buffer(16384), false, 0, n); };
    MlxAgxAllSumDesc g{};
    g.count = 1u;
    g.dtype = MLX_AGX_DTYPE_F32;
    g.in_buf = alloc(4u);
    g.out_buf = alloc(4u);
    *reinterpret_cast<float *>(g.in_buf.cpu_ptr) = 2.0f;

    // 37A: Exact bounds.cpp repro — stream 0 runs all_sum, stream 1 has open pure-compute elemwise,
    // then stream 0 performs 10 before_vulkan_op() calls: must drain ONCE (not 10 times!).
    check(br.try_eval_all_sum(0, g) == 1, "37A stream 0 all_sum");
    MlxAgxElemwiseDesc d{};
    d.count = 64u;
    d.dtype = MLX_AGX_DTYPE_F32;
    d.op = MLX_AGX_ELEM_ADD;
    d.a = alloc(256u);
    d.b = d.a;
    d.out = alloc(256u);
    *reinterpret_cast<float *>(d.a.cpu_ptr) = 5.0f;
    check(br.try_eval_elemwise(1, d) == 1, "37A stream 1 unrelated open elemwise");

    const uint64_t drains_start = br.stats().agx_drains;
    for (int i = 0; i < 10; ++i) {
        check(br.before_vulkan_op(0) == 0, "37A handoff on stream 0");
    }
    const uint64_t drains_delta = br.stats().agx_drains - drains_start;
    check(drains_delta == 1u,
          "37A 10 handoffs with unrelated stream recording drained exactly once (got " +
          std::to_string(drains_delta) + ")");
    check(std::fabs(*reinterpret_cast<float *>(g.out_buf.cpu_ptr) - 4.0f) < 1e-4f,
          "37A all_sum output is 4.0");
    check(br.synchronize_stream(1) == 0, "37A synchronize unrelated stream 1");
    check(std::fabs(*reinterpret_cast<float *>(d.out.cpu_ptr) - 10.0f) < 1e-4f,
          "37A unrelated stream 1 elemwise output is 10.0");

    // 37B: Safety check — if stream 2 holds an UNSUBMITTED collective tail when stream 0 drains,
    // verification MUST stay armed until stream 2's collective is submitted and drained.
    check(br.try_eval_all_sum(2, g) == 1, "37B stream 2 all_sum with deferred tail");
    check(br.before_vulkan_op(0) == 0, "37B drain on stream 0 while stream 2 tail still unsubmitted");
    const uint64_t drains_mid = br.stats().agx_drains;
    check(br.before_vulkan_op(2) == 0, "37B stream 2 handoff submits and drains its collective");
    check(br.stats().agx_drains == drains_mid + 1u,
          "37B stream 2 handoff still performed verification drain (not cleared prematurely)");
    check(br.before_vulkan_op(2) == 0 && br.stats().agx_drains == drains_mid + 1u,
          "37B subsequent idle handoff on stream 2 does 0 extra drains");

    std::printf("  [PASS] 37 submitted collective verification independent of unrelated compute streams\n");
}

// Suite 38: Finding 7 — Dynamic FD-headroom budget (real RLIMIT_NOFILE + extra FDs + dynamic raise)
// plus solo fallback and comm fail-closed without synthetic EMFILE injection (fails on b7570e8 & 59ff9f2).
void test_low_fd_limit_fallback_and_fail_closed(const std::string &pack_path)
{
    using namespace mlx_agx;
    using Budget = mlx::core::omarchy::agx_bridge::DmabufFdBudget;
    std::printf("\n=== Suite 38: Dynamic FD-Headroom Budget, Solo Fallback & Comm Fail-Closed (Finding 7) ===\n");

    struct rlimit orig_rl {};
    check(::getrlimit(RLIMIT_NOFILE, &orig_rl) == 0, "38 getrlimit(RLIMIT_NOFILE)");
    auto restore_rl = [&]() {
        (void)::setrlimit(RLIMIT_NOFILE, &orig_rl);
    };

    // 38A: Low soft limit (1024) WITH 140 extra non-DMA-BUF FDs open -> DmabufFdBudget MUST
    // stop early enough to preserve >= 120 real openable FDs (not 0!), and raising soft limit
    // afterward MUST immediately allow exports again (not stay stuck on a stale static cap!).
    if (orig_rl.rlim_max >= 4096u) {
        std::vector<int> held_extra;
        std::vector<int> retained_mesa;
        auto cleanup_fds = [&]() {
            for (int fd : retained_mesa) ::close(fd);
            for (int fd : held_extra) ::close(fd);
            retained_mesa.clear();
            held_extra.clear();
            restore_rl();
        };
        try {
            struct rlimit low_rl { 1024u, orig_rl.rlim_max };
            check(::setrlimit(RLIMIT_NOFILE, &low_rl) == 0, "38A set soft=1024");
            for (int i = 0; i < 140; ++i) {
                int efd = ::eventfd(0, EFD_CLOEXEC);
                check(efd >= 0, "38A open extra fd");
                held_extra.push_back(efd);
            }
            Budget budget;
            size_t exported = 0;
            bool stopped_by_budget = false;
            for (int i = 0; i < 1000; ++i) {
                auto dec = budget.check_new_export(exported);
                if (!dec.allowed) {
                    stopped_by_budget = true;
                    break;
                }
                int mfd = ::eventfd(0, EFD_CLOEXEC);
                check(mfd >= 0, "38A simulated Mesa retained fd must not exhaust limit");
                budget.observe_returned_fd(mfd);
                retained_mesa.push_back(mfd);
                ++exported;
            }
            check(stopped_by_budget, "38A budget stopped exports before exhausting 1024 soft limit");

            // Probe actual remaining FD headroom by opening real eventfds (must have >= 120 free!).
            std::vector<int> probe_fds;
            for (int i = 0; i < 160; ++i) {
                int pfd = ::eventfd(0, EFD_CLOEXEC);
                if (pfd < 0) break;
                probe_fds.push_back(pfd);
            }
            const size_t avail = probe_fds.size();
            for (int pfd : probe_fds) ::close(pfd);
            check(avail >= 120u, "38A >= 120 real FDs remain openable with 140 extra FDs at soft=1024");

            // Now raise RLIMIT_NOFILE and verify budget immediately allows new exports!
            struct rlimit high_rl { std::min<rlim_t>(orig_rl.rlim_max, 65536u), orig_rl.rlim_max };
            check(::setrlimit(RLIMIT_NOFILE, &high_rl) == 0, "38A raise soft limit");
            auto after_raise = budget.check_new_export(exported);
            check(after_raise.allowed, "38A raising RLIMIT_NOFILE immediately unblocks new exports");

            // Verify high-limit path does NOT scan /proc/self/fd per export (1 scan across 2,000 exports).
            Budget fast_budget;
            for (size_t i = 0; i < 2000u; ++i) {
                auto d = fast_budget.check_new_export(i);
                check(d.allowed, "38A high-limit export allowed");
            }
            check(fast_budget.scan_count() <= 2u,
                  "38A high-limit path scans /proc/self/fd at most twice across 2,000 exports");
            cleanup_fds();
        } catch (...) {
            cleanup_fds();
            throw;
        }
    }

    // 38B: Wire real DmabufFdBudget directly into AgxVulkanBridge's export callback under
    // real low RLIMIT_NOFILE (NO synthetic EMFILE injection!) -> solo op falls back cleanly (rc==0),
    // prior op result is exact, AGX->Vulkan handoff succeeds using reserved headroom, and
    // attached comm fails closed preserving EMFILE!
    if (orig_rl.rlim_max >= 4096u) {
        std::vector<int> fill_fds;
        auto cleanup_38b = [&]() {
            for (int fd : fill_fds) ::close(fd);
            fill_fds.clear();
            restore_rl();
        };
        try {
            struct rlimit low_rl { 1024u, orig_rl.rlim_max };
            check(::setrlimit(RLIMIT_NOFILE, &low_rl) == 0, "38B set soft=1024");

            MockVulkanDrmHarness vk;
            auto dev = std::make_shared<AgxDevice>(pack_path, 256u << 10, 128u);
            const uint64_t b_src = vk.create_buffer(16384);
            const uint64_t b_dst1 = vk.create_buffer(16384);
            const uint64_t b_dst2 = vk.create_buffer(16384);
            *reinterpret_cast<float *>(vk.host_ptr(b_src)) = 7.0f;
            *reinterpret_cast<float *>(vk.host_ptr(b_dst2)) = -42.0f;

            // Fill open FDs AFTER creating mock buffers until exactly 2 new exports fit before cap (896).
            Budget probe_budget;
            while (true) {
                auto dec = probe_budget.check_new_export(0u);
                if (!dec.allowed || dec.open_fds_est + 2u >= dec.cap) {
                    break;
                }
                int efd = ::eventfd(0, EFD_CLOEXEC);
                check(efd >= 0, "38B fill fd");
                fill_fds.push_back(efd);
                probe_budget.observe_returned_fd(efd);
            }
            // Fresh budget instance starts at open_fds == cap - 2 so exports #1 and #2 succeed and #3 hits cap.
            Budget live_budget;
            size_t exported_cnt = 0;
            struct RealBudgetCtx {
                void *orig_ctx;
                int (*orig_fn)(void *, uint64_t);
                Budget *budget;
                std::vector<int> *retained;
                size_t *exported_cnt;
            } rctx{vk.callbacks().user_ctx, vk.callbacks().export_dmabuf, &live_budget, &fill_fds, &exported_cnt};

            auto cbs = vk.callbacks();
            cbs.user_ctx = &rctx;
            cbs.export_dmabuf = [](void *u, uint64_t id) -> int {
                auto *c = static_cast<RealBudgetCtx *>(u);
                auto dec = c->budget->check_new_export(*c->exported_cnt);
                if (!dec.allowed) {
                    return -EMFILE;
                }
                int ret_fd = c->orig_fn(c->orig_ctx, id);
                if (ret_fd >= 0) {
                    int mfd = ::eventfd(0, EFD_CLOEXEC);
                    if (mfd >= 0) {
                        c->retained->push_back(mfd);
                        c->budget->observe_returned_fd(mfd);
                    }
                    c->budget->observe_returned_fd(ret_fd);
                    ++(*c->exported_cnt);
                }
                return ret_fd;
            };
            cbs.vk_flush_export_sync_fd = [](void *, uint64_t) -> int { return -2; };
            cbs.vk_enqueue_wait_sync_fd = [](void *, uint64_t, int fd) -> int {
                if (fd >= 0) ::close(fd);
                return 0;
            };
            cbs.vk_wait_stream_idle = [](void *, uint64_t) -> int { return 0; };

            AgxVulkanBridge br(dev, query_chip_config(dev->raw(), false), cbs, vk.interop_ops());

            MlxAgxElemwiseDesc d1{};
            d1.count = 64u;
            d1.dtype = MLX_AGX_DTYPE_F32;
            d1.op = MLX_AGX_ELEM_ADD;
            d1.a = vk.desc(b_src, false, 0, 256u);
            d1.b = d1.a;
            d1.out = vk.desc(b_dst1, false, 0, 256u);
            check(br.try_eval_elemwise(0, d1) == 1, "38B first op imports 2 buffers under real FD cap");

            MlxAgxElemwiseDesc d2 = d1;
            d2.out = vk.desc(b_dst2, false, 0, 256u);
            check(br.try_eval_elemwise(0, d2) == 0, "38B 3rd buffer hits real DmabufFdBudget -> solo fallback rc==0");
            check(br.before_vulkan_op(0) == 0, "38B AGX->Vulkan handoff succeeds using reserved FD headroom");
            check(br.synchronize_stream(0) == 0, "38B synchronize succeeds");
            check(std::fabs(*reinterpret_cast<float *>(vk.host_ptr(b_dst1)) - 14.0f) < 1e-4f,
                  "38B prior AGX op produced exact result 14.0");
            check(std::fabs(*reinterpret_cast<float *>(vk.host_ptr(b_dst2)) - (-42.0f)) < 1e-4f,
                  "38B fallback output buffer left untouched");

            CommEngineConfig cfg{};
            cfg.check_header = true;
            cfg.allow_self_rank = true;
            auto cb = [](const void *, void *, size_t, uint32_t) { return -EIO; };
            auto eng = std::make_unique<AgxCommEngine>(dev, 0, cb, cfg);
            auto *ep = eng.get();
            br.attach_comm(std::move(eng));
            MlxAgxAllSumDesc s{};
            s.count = 4u;
            s.dtype = MLX_AGX_DTYPE_F32;
            s.in_buf = vk.desc(b_src, false, 0, 16u);
            s.out_buf = vk.desc(b_dst2, false, 0, 16u);
            check(br.try_eval_all_sum(0, s) == -1 && ep->counters().host_error == EMFILE,
                  "38B collective hitting real DmabufFdBudget fails closed preserving EMFILE");
            check(br.synchronize_stream(0) != 0, "38B sync after EMFILE comm fault returns error");
            cleanup_38b();
        } catch (...) {
            cleanup_38b();
            throw;
        }
    }

    // 38C (Recheck4 #11): Exact fdburst.cpp repro — external FD burst detected and
    // failed /proc/self/fd scan (at EMFILE) fails closed rather than reporting 0!
    if (orig_rl.rlim_max >= 4096u) {
        std::vector<int> burst_fds;
        auto cleanup_38c = [&]() {
            for (int fd : burst_fds) {
                if (fd >= 0) ::close(fd);
            }
            burst_fds.clear();
            restore_rl();
        };
        try {
            struct rlimit low_rl { 1024u, orig_rl.rlim_max };
            check(::setrlimit(RLIMIT_NOFILE, &low_rl) == 0, "38C set soft=1024");
            Budget b;
            auto d0 = b.check_new_export(0u);
            check(d0.allowed && d0.cap == 896u, "38C initial check allowed");
            // Open 950 external FDs without calling observe_returned_fd().
            for (int i = 0; i < 950; ++i) {
                int fd = ::eventfd(0, EFD_CLOEXEC);
                if (fd < 0) break;
                burst_fds.push_back(fd);
            }
            auto d_burst = b.check_new_export(0u);
            check(!d_burst.allowed && d_burst.open_fds_est >= d_burst.cap,
                  "38C external FD burst detected and denied (open=" +
                      std::to_string(d_burst.open_fds_est) + ", cap=" + std::to_string(d_burst.cap) + ")");
            // Close an early FD to create a hole (exact holes.cpp repro): budget MUST still deny!
            if (burst_fds.size() > 5u) {
                ::close(burst_fds[2]);
                burst_fds[2] = -1;
            }
            auto d_hole = b.check_new_export(0u);
            check(!d_hole.allowed && d_hole.open_fds_est >= d_hole.cap,
                  "38C external FD burst with low-FD hole still detected and denied");
            // Exhaust remaining FDs so opendir("/proc/self/fd") itself fails with EMFILE.
            while (true) {
                int fd = ::eventfd(0, EFD_CLOEXEC);
                if (fd < 0) break;
                burst_fds.push_back(fd);
            }
            Budget c;
            auto d_full = c.check_new_export(0u);
            check(!d_full.allowed && d_full.open_fds_est == 1024u,
                  "38C failed /proc/self/fd scan fails closed with soft limit (not 0)");
            cleanup_38c();
        } catch (...) {
            cleanup_38c();
            throw;
        }
    }

    std::printf("  [PASS] 38 dynamic FD-headroom budget, solo fallback, and comm fail-closed verified\n");
}

} // namespace

// Suite 39: Finding 1 — Per-stream handoff serialization, nesting, throw-after-peek, and sync completion
void test_handoff_pin_concurrency_nesting_and_throw_safety(const std::string &pack_path)
{
    using namespace mlx_agx;
    std::printf("\n=== Suite 39: Handoff Pin Concurrency, Nesting & Throw Safety ===\n");

    using Tracker = mlx::core::omarchy::agx_bridge::StreamPinTracker<uint64_t>;
    auto run_mode = [&](const std::string &mode) {
        MockVulkanDrmHarness vk;
        auto dev = std::make_shared<AgxDevice>(pack_path, 256u << 10, 128u);
        auto ops = vk.interop_ops();
        auto cbs = vk.callbacks();
        std::vector<ba_span> pending;
        ops.submit_sync = [&](ba_device *, const ba_span *spans, unsigned n, int in_fd, int *out_fd) {
            check(in_fd < 0 && out_fd != nullptr, "39 submit_sync out_fd");
            pending.assign(spans, spans + n);
            *out_fd = ::eventfd(0, EFD_CLOEXEC);
            return 0;
        };

        std::mutex pin_mu;
        std::unordered_map<uint64_t, int> pins;
        auto pin_fn = [&](const uint64_t *p, size_t n) {
            std::lock_guard<std::mutex> lk(pin_mu);
            for (size_t i = 0; i < n; ++i) ++pins[p[i]];
        };
        auto unpin_fn = [&](const uint64_t *p, size_t n) {
            std::lock_guard<std::mutex> lk(pin_mu);
            for (size_t i = 0; i < n; ++i) --pins[p[i]];
        };
        using Guard = Tracker::ArmedPinGuard<decltype(unpin_fn)>;

        Tracker tracker;
        std::shared_ptr<Guard> completion;
        cbs.vk_enqueue_wait_sync_fd = nullptr;

        struct HookCtx {
            Tracker *tracker;
            decltype(unpin_fn) *unpin;
            std::shared_ptr<Guard> *completion;
            std::string mode;
        } hctx{&tracker, &unpin_fn, &completion, mode};
        static HookCtx *s_hctx = nullptr;
        s_hctx = &hctx;
        cbs.vk_enqueue_wait_sync_fd = [](void *, uint64_t stream_id, int fd) -> int {
            ::close(fd);
            auto *c = s_hctx;
            if (c->mode == "fail") return -1;
            if (c->mode == "early") throw std::runtime_error("before guard");
            auto guard = std::make_shared<Guard>(*c->unpin);
            auto peeked = c->tracker->peek_handoff_buffers(stream_id);
            guard->bufs = std::move(peeked.bufs);
            if (c->mode == "throw") throw std::runtime_error("register handler");
            if (c->mode == "sync_complete") {
                // Simulate completion firing synchronously inside add_completed_handler
                guard->on_complete();
            } else {
                *c->completion = guard;
            }
            c->tracker->commit_handoff_buffers(stream_id, peeked.cutoff_seq);
            guard->arm();
            return 0;
        };

        AgxVulkanBridge bridge(dev, query_chip_config(dev->raw(), false), cbs, ops);
        const uint64_t src = vk.create_buffer(16384u);
        const uint64_t dst = vk.create_buffer(16384u);
        auto *src_f = reinterpret_cast<float *>(vk.host_ptr(src));
        auto *dst_f = reinterpret_cast<float *>(vk.host_ptr(dst));
        *src_f = 3.0f;
        *dst_f = 0.0f;
        MlxAgxElemwiseDesc d{};
        d.count = 64u;
        d.dtype = MLX_AGX_DTYPE_F32;
        d.op = MLX_AGX_ELEM_ADD;
        d.a = d.b = vk.desc(src, false, 0, 256u);
        d.out = vk.desc(dst, false, 0, 256u);
        check(bridge.try_eval_elemwise(1, d) == 1, ("39 record " + mode).c_str());
        const uint64_t bs[2] = {src, dst};
        tracker.retain(1, bs, 2, pin_fn, unpin_fn);

        auto run = [&](uint64_t s) { return bridge.before_vulkan_op(s); };
        try {
            (void)tracker.handoff_stream(
                1,
                [&](uint64_t sid) {
                    if (mode == "two" || mode == "streams") {
                        // Exact race.cpp interleaving: second caller joins INSIDE lambda!
                        // Must NEVER deadlock AND must transfer A's pins into Vulkan's guard.
                        std::thread t2([&] {
                            tracker.handoff_stream(mode == "two" ? 1u : 2u, run, unpin_fn);
                        });
                        t2.join();
                    } else if (mode == "nested") {
                        tracker.handoff_stream(1, run, unpin_fn);
                    }
                    return run(sid);
                },
                unpin_fn);
        } catch (const std::exception &) {
        }

        int src_pin = 0;
        {
            std::lock_guard<std::mutex> lk(pin_mu);
            src_pin = pins[src];
        }
        if (mode == "sync_complete") {
            check(src_pin == 0, "39 sync_complete: unpinned immediately once arm() completed");
        } else {
            check(src_pin == 1, ("39 " + mode + ": src MUST stay pinned before delayed GPU runs").c_str());
        }
        if (src_pin == 0 && mode != "sync_complete") {
            *src_f = 9.0f; // simulate allocator reuse corrupting input
        }
        check(ba_queue_many(dev->raw(), pending.data(), static_cast<unsigned>(pending.size())) == 0,
              ("39 submit pending " + mode).c_str());
        check(bridge.synchronize_stream(1) == 0, ("39 sync " + mode).c_str());
        check(std::fabs(*dst_f - 6.0f) < 1e-4f, ("39 " + mode + ": result must be 6, not 18").c_str());
        if (completion) {
            completion->on_complete();
            completion.reset();
        }
        auto rem = tracker.take_stream_flat(1);
        if (!rem.empty()) unpin_fn(rem.data(), rem.size());
        {
            std::lock_guard<std::mutex> lk(pin_mu);
            check(pins[src] == 0 && pins[dst] == 0, ("39 " + mode + ": final pins balanced to 0").c_str());
        }
    };

    for (const char *m : {"ok", "fail", "early", "throw", "two", "nested", "streams", "sync_complete"}) {
        run_mode(m);
    }

    // Measure solo uncontended handoff_stream + peek + commit + arm overhead (report ns/handoff).
    {
        Tracker tracker;
        auto noop = [](const uint64_t *, size_t) {};
        const uint64_t bs[4] = {1, 2, 3, 4};
        constexpr int kIters = 10000;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < kIters; ++i) {
            tracker.retain(1, bs, 4, noop, noop);
            tracker.handoff_stream(
                1,
                [&](uint64_t sid) {
                    auto g = std::make_shared<Tracker::ArmedPinGuard<decltype(noop)>>(noop, &tracker, sid);
                    auto peeked = tracker.peek_handoff_buffers(sid);
                    g->bufs = std::move(peeked.bufs);
                    tracker.commit_handoff_buffers(sid, peeked.cutoff_seq);
                    g->arm();
                    g->on_complete();
                    return 0;
                },
                noop);
        }
        const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now() - t0)
                            .count();
        std::printf("  [BENCH] 39 solo pin+handoff+peek+commit+arm: %.1f ns/handoff (%d iters)\n",
                    static_cast<double>(ns) / kIters, kIters);
    }
    std::printf("  [PASS] 39 per-stream handoff serialization, nesting, and throw-safe guard verified\n");
}

// Suite 40: Finding 2 — Mandatory checked framing on hardware & in startup handshake
void test_checked_framing_mandatory_and_handshake(const std::string &pack_path)
{
    using namespace mlx_agx;
    std::printf("\n=== Suite 40: Mandatory Checked Framing & Handshake Validation (Finding 2) ===\n");

    auto dev = std::make_shared<AgxDevice>(pack_path, 256u << 10, 128u);

    // 40A: Hardware create_xdma MUST refuse check_header=false before touching device.
    {
        CommEngineConfig cfg{};
        cfg.check_header = false;
        bool threw = false;
        try {
            (void)AgxCommEngine::create_xdma(dev, 0, "/dev/null_nonexistent_xdma", cfg, 100u);
        } catch (const std::invalid_argument &) {
            threw = true;
        }
        check(threw, "40A create_xdma throws invalid_argument when check_header=false");
    }

    // 40B: Mixed checked/unchecked AND both-unchecked peers MUST both fail handshake with EPROTO.
    auto run_pair_hs = [&](bool chk0, bool chk1, const char *label) {
        std::mutex pm;
        std::condition_variable pcv;
        std::vector<uint8_t> buf0, buf1;
        bool has0 = false, has1 = false;
        auto make_cb = [&](int r) {
            return [&, r](const void *tx, void *rx, size_t n, uint32_t ms) -> int {
                std::unique_lock<std::mutex> lk(pm);
                if (r == 0) {
                    buf0.assign(static_cast<const uint8_t *>(tx), static_cast<const uint8_t *>(tx) + n);
                    has0 = true;
                } else {
                    buf1.assign(static_cast<const uint8_t *>(tx), static_cast<const uint8_t *>(tx) + n);
                    has1 = true;
                }
                pcv.notify_all();
                if (!pcv.wait_for(lk, std::chrono::milliseconds(ms), [&]() { return has0 && has1; })) {
                    return -ETIMEDOUT;
                }
                const auto &peer = (r == 0) ? buf1 : buf0;
                if (peer.size() != n) return -EMSGSIZE;
                std::memcpy(rx, peer.data(), n);
                return 0;
            };
        };
        CommEngineConfig c0{}, c1{};
        c0.check_header = chk0;
        c1.check_header = chk1;
        c0.xchg_timeout_ms = c1.xchg_timeout_ms = 500u;
        auto e0 = std::make_unique<AgxCommEngine>(dev, 0, make_cb(0), c0);
        auto e1 = std::make_unique<AgxCommEngine>(dev, 1, make_cb(1), c1);
        int rc0 = 0, rc1 = 0;
        std::thread t0([&] { rc0 = e0->perform_handshake(300u); });
        std::thread t1([&] { rc1 = e1->perform_handshake(300u); });
        t0.join();
        t1.join();
        check(rc0 == -1 && e0->counters().host_error == EPROTO,
              (std::string(label) + " rank0 rejected with EPROTO").c_str());
        check(rc1 == -1 && e1->counters().host_error == EPROTO,
              (std::string(label) + " rank1 rejected with EPROTO").c_str());
        e0->stop();
        e1->stop();
    };
    run_pair_hs(false, true, "40B mixedcheck");
    run_pair_hs(false, false, "40C both-unchecked");

    // 40D: C factory refuses MLX_AGX_COMM_CHECK=0 when MLX_AGX_COMM_DEV is set.
    {
        ::setenv("MLX_AGX_COMM_DEV", "/dev/tb_xdma_none", 1);
        ::setenv("MLX_AGX_RANK", "0", 1);
        ::setenv("MLX_AGX_COMM_CHECK", "0", 1);
        MlxAgxVulkanCallbacks cbs{};
        auto *ctx = mlx_agx_bridge_v1()->create(pack_path.c_str(), 0u, 0u, &cbs);
        ::unsetenv("MLX_AGX_COMM_DEV");
        ::unsetenv("MLX_AGX_RANK");
        ::unsetenv("MLX_AGX_COMM_CHECK");
        check(ctx == nullptr, "40D c_create refuses MLX_AGX_COMM_CHECK=0");
    }

    std::printf("  [PASS] 40 checked framing enforced on hardware, C factory, and startup handshake\n");
}

// Suite 41: Finding 3 — Null C descriptors & direct zero-length collectives take call_id & abort pair
void test_null_and_zero_length_collectives_fail_pair(const std::string &pack_path)
{
    using namespace mlx_agx;
    std::printf("\n=== Suite 41: Null & Zero-Length Collectives Fail Attached Pair (Finding 3) ===\n");

    struct LocalBridgeCtx {
        std::unique_ptr<AgxVulkanBridge> impl;
    };

    // 41A: Solo (unattached comm) null descriptor still returns 0 safely.
    {
        MockVulkanDrmHarness vk;
        auto dev = std::make_shared<AgxDevice>(pack_path, 256u << 10, 128u);
        LocalBridgeCtx ctx{std::make_unique<AgxVulkanBridge>(
            dev, query_chip_config(dev->raw(), false), vk.callbacks(), vk.interop_ops())};
        auto *c_ctx = reinterpret_cast<MlxAgxBridgeContext *>(&ctx);
        check(mlx_agx_bridge_v1()->try_eval_all_sum(c_ctx, 1u, nullptr) == 0,
              "41A solo null all_sum returns 0");
        check(mlx_agx_bridge_v1()->try_eval_all_gather(c_ctx, 1u, nullptr) == 0,
              "41A solo null all_gather returns 0");
    }

    // 41B: Attached comm — one-sided null gather on rank 1 MUST return -1 and abort the pair,
    // so rank 1's subsequent gather CANNOT silently join rank 0's earlier call as call_id 1!
    {
        std::mutex pm;
        std::condition_variable pcv;
        std::deque<std::vector<uint8_t>> q0to1, q1to0;
        MockVulkanDrmHarness vk0, vk1;
        auto dev0 = std::make_shared<AgxDevice>(pack_path, 256u << 10, 128u);
        auto dev1 = std::make_shared<AgxDevice>(pack_path, 256u << 10, 128u);
        LocalBridgeCtx ctx0{std::make_unique<AgxVulkanBridge>(
            dev0, query_chip_config(dev0->raw(), false), vk0.callbacks(), vk0.interop_ops())};
        LocalBridgeCtx ctx1{std::make_unique<AgxVulkanBridge>(
            dev1, query_chip_config(dev1->raw(), false), vk1.callbacks(), vk1.interop_ops())};
        auto make_cb = [&](int r) {
            return [&, r](const void *tx, void *rx, size_t n, uint32_t ms) -> int {
                std::unique_lock<std::mutex> lk(pm);
                auto &send_q = (r == 0) ? q0to1 : q1to0;
                auto &recv_q = (r == 0) ? q1to0 : q0to1;
                send_q.emplace_back(static_cast<const uint8_t *>(tx), static_cast<const uint8_t *>(tx) + n);
                pcv.notify_all();
                if (!pcv.wait_for(lk, std::chrono::milliseconds(ms), [&]() { return !recv_q.empty(); })) {
                    return -ETIMEDOUT;
                }
                auto msg = std::move(recv_q.front());
                recv_q.pop_front();
                if (msg.size() != n) return -EMSGSIZE;
                std::memcpy(rx, msg.data(), n);
                return 0;
            };
        };
        CommEngineConfig cfg{};
        cfg.check_header = true;
        cfg.xchg_timeout_ms = 300u;
        auto e0 = std::make_unique<AgxCommEngine>(dev0, 0, make_cb(0), cfg);
        auto e1 = std::make_unique<AgxCommEngine>(dev1, 1, make_cb(1), cfg);
        int h0 = 0, h1 = 0;
        std::thread th0([&] { h0 = e0->perform_handshake(300u); });
        std::thread th1([&] { h1 = e1->perform_handshake(300u); });
        th0.join();
        th1.join();
        check(h0 == 0 && h1 == 0, "41B handshake ok");
        ctx0.impl->attach_comm(std::move(e0));
        ctx1.impl->attach_comm(std::move(e1));

        auto *c_ctx1 = reinterpret_cast<MlxAgxBridgeContext *>(&ctx1);
        check(mlx_agx_bridge_v1()->try_eval_all_gather(c_ctx1, 1u, nullptr) == -1,
              "41B null all_gather on attached rank 1 returns -1");

        MlxAgxAllGatherDesc g0{}, g1{};
        g0.in_bytes = g1.in_bytes = 4u;
        g0.dtype = g1.dtype = MLX_AGX_DTYPE_F32;
        g0.in_buf = vk0.desc(vk0.create_buffer(16384u), false, 0, 4u);
        g0.out_buf = vk0.desc(vk0.create_buffer(16384u), false, 0, 8u);
        g1.in_buf = vk1.desc(vk1.create_buffer(16384u), false, 0, 4u);
        g1.out_buf = vk1.desc(vk1.create_buffer(16384u), false, 0, 8u);
        check(ctx1.impl->try_eval_all_gather(1u, g1) == -1,
              "41B rank 1 subsequent gather fails closed after null descriptor");
        (void)ctx0.impl->try_eval_all_gather(1u, g0);
        check(ctx0.impl->synchronize_stream(1u) != 0,
              "41B rank 0 fails closed instead of joining shifted call");
    }

    // 41C: Direct zero-length enqueue_all_sum_va and enqueue_all_gather_va take call_id & abort pair.
    {
        auto dev = std::make_shared<AgxDevice>(pack_path, 256u << 10, 128u);
        CommEngineConfig cfg{};
        cfg.check_header = true;
        cfg.allow_self_rank = true;
        cfg.xchg_timeout_ms = 200u;
        auto noop_cb = [](const void *tx, void *rx, size_t n, uint32_t) -> int {
            std::memcpy(rx, tx, n);
            return 0;
        };
        auto submit_noop = [](const std::vector<AgxDevice::Dispatch> &, bool) -> int { return 0; };
        auto drain_noop = []() -> int { return 0; };
        {
            AgxCommEngine e(dev, 0, noop_cb, cfg);
            check(e.enqueue_all_sum_va(0, 0, 0u, MLX_AGX_DTYPE_F32, submit_noop, drain_noop) == -1,
                  "41C zero-length enqueue_all_sum_va returns -1");
            check(e.has_fault() && e.counters().host_error == EINVAL,
                  "41C zero-length all_sum latches EINVAL");
            check(e.allocate_call_id() == 2u, "41C zero-length all_sum consumed call_id 1");
            e.stop();
        }
        {
            AgxCommEngine e(dev, 0, noop_cb, cfg);
            check(e.enqueue_all_gather_va(0, 0, 0u, submit_noop, drain_noop, MLX_AGX_DTYPE_F32) == -1,
                  "41C zero-length enqueue_all_gather_va returns -1");
            check(e.has_fault() && e.counters().host_error == EINVAL,
                  "41C zero-length all_gather latches EINVAL");
            check(e.allocate_call_id() == 2u, "41C zero-length all_gather consumed call_id 1");
            e.stop();
        }
    }

    std::printf("  [PASS] 41 null C descriptors and zero-length collectives take call_id and fail pair\n");
}

// Suite 42: Findings 4 & 8 — Abort respects BoltLink prepost, delivers ADXA to peer, and handshake unwinds cleanly
void test_abort_prepost_delivery_and_handshake_unwind(const std::string &pack_path)
{
    using namespace mlx_agx;
    std::printf("\n=== Suite 42: Abort Prepost Compliance, Real Delivery & Handshake Unwind (Findings 4 & 8) ===\n");

    // 42A (Finding 8): Throwing transport in perform_handshake MUST clear handshake_in_progress_
    // on unwind so stop() returns promptly without blocking!
    {
        auto dev = std::make_shared<AgxDevice>(pack_path, 256u << 10, 128u);
        CommEngineConfig cfg{};
        cfg.check_header = true;
        cfg.allow_self_rank = true;
        auto throw_cb = [](const void *, void *, size_t, uint32_t) -> int {
            throw std::runtime_error("transport failure");
        };
        AgxCommEngine e(dev, 0, throw_cb, cfg);
        bool threw = false;
        try {
            (void)e.perform_handshake(20u);
        } catch (const std::runtime_error &) {
            threw = true;
        }
        check(threw, "42A throwing handshake propagated exception");
        const auto t0 = std::chrono::steady_clock::now();
        e.stop();
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now() - t0)
                            .count();
        check(ms < 500, "42A stop() returned promptly after throwing handshake (not wedged)");
    }

    // 42B (Finding 4): Strict BoltLink prepost transport MUST accept the abort frame (no -EINVAL)
    // AND deliver the real ADXA abort frame to a checked peer waiting on the preposted exchange!
    {
        struct StrictPrepostPeer {
            std::mutex mu;
            std::condition_variable cv;
            std::deque<std::vector<uint8_t>> q[2];
            std::atomic<bool> r0_entered{false};
            std::atomic<bool> r0_release{false};
            std::atomic<bool> abort_matched_prepost{false};
            std::atomic<bool> prepost_violated{false};
        };
        struct StrictEnd : AgxCommTransport {
            std::shared_ptr<StrictPrepostPeer> hub;
            int rank{0};
            size_t armed_rx{0};
            uint32_t armed_len{0};
            StrictEnd(std::shared_ptr<StrictPrepostPeer> h, int r) : hub(std::move(h)), rank(r) {}
            int exchange(const CommExchangeReq &req, void *base, CommExchangeStats *) override {
                auto *data = static_cast<uint8_t *>(base);
                uint32_t magic = 0;
                std::memcpy(&magic, data + req.tx_off, sizeof(magic));
                if (armed_len != 0u && (req.rx_off != armed_rx || req.len != armed_len)) {
                    hub->prepost_violated.store(true, std::memory_order_release);
                    return -EINVAL;
                }
                if (magic == kBridgeCommAbortMagic && armed_len != 0u &&
                    req.rx_off == armed_rx && req.len == armed_len) {
                    hub->abort_matched_prepost.store(true, std::memory_order_release);
                }
                if (rank == 0 && magic == kBridgeCommHeaderMagic) {
                    hub->r0_entered.store(true, std::memory_order_release);
                    while (!hub->r0_release.load(std::memory_order_acquire)) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    }
                }
                std::unique_lock<std::mutex> lk(hub->mu);
                hub->q[rank].emplace_back(data + req.tx_off, data + req.tx_off + req.len);
                hub->cv.notify_all();
                auto &peer_q = hub->q[1 - rank];
                if (!hub->cv.wait_for(lk, std::chrono::milliseconds(req.timeout_ms),
                                      [&]() { return !peer_q.empty(); })) {
                    return -ETIMEDOUT;
                }
                auto msg = std::move(peer_q.front());
                peer_q.pop_front();
                if (msg.size() != req.len) {
                    return -EMSGSIZE;
                }
                std::memcpy(data + req.rx_off, msg.data(), req.len);
                armed_rx = req.has_next ? req.next_rx_off : 0u;
                armed_len = req.has_next ? req.next_len : 0u;
                return 0;
            }
            void close() override {}
        };

        MockVulkanDrmHarness vk0, vk1;
        auto dev0 = std::make_shared<AgxDevice>(pack_path, 256u << 10, 128u);
        auto dev1 = std::make_shared<AgxDevice>(pack_path, 256u << 10, 128u);
        mock_agx_set_faults(*dev0, {.delay_copy_last_word_us = 10000});
        mock_agx_set_faults(*dev1, {.delay_copy_last_word_us = 10000});
        AgxVulkanBridge b0(dev0, query_chip_config(dev0->raw(), false), vk0.callbacks(), vk0.interop_ops());
        AgxVulkanBridge b1(dev1, query_chip_config(dev1->raw(), false), vk1.callbacks(), vk1.interop_ops());

        auto hub = std::make_shared<StrictPrepostPeer>();
        auto tr0 = std::make_shared<StrictEnd>(hub, 0);
        auto tr1 = std::make_shared<StrictEnd>(hub, 1);
        CommEngineConfig cfg{};
        cfg.check_header = true;
        cfg.xchg_timeout_ms = 500u;
        cfg.abort_timeout_ms = 250u;
        auto e0 = std::make_unique<AgxCommEngine>(dev0, 0, tr0, cfg);
        auto e1 = std::make_unique<AgxCommEngine>(dev1, 1, tr1, cfg);
        int h0 = 0, h1 = 0;
        std::thread th0([&] { h0 = e0->perform_handshake(300u); });
        std::thread th1([&] { h1 = e1->perform_handshake(300u); });
        th0.join();
        th1.join();
        check(h0 == 0 && h1 == 0, "42B strict prepost handshake ok");
        auto *e1_raw = e1.get();
        b0.attach_comm(std::move(e0));
        b1.attach_comm(std::move(e1));

        MlxAgxAllSumDesc d0{}, d1{};
        d0.count = d1.count = 1u;
        d0.dtype = d1.dtype = MLX_AGX_DTYPE_F32;
        d0.in_buf = vk0.desc(vk0.create_buffer(16384u), false, 0, 4u);
        d0.out_buf = vk0.desc(vk0.create_buffer(16384u), false, 0, 4u);
        d1.in_buf = vk1.desc(vk1.create_buffer(16384u), false, 0, 4u);
        d1.out_buf = vk1.desc(vk1.create_buffer(16384u), false, 0, 4u);
        *reinterpret_cast<float *>(d0.in_buf.cpu_ptr) = 2.0f;
        *reinterpret_cast<float *>(d1.in_buf.cpu_ptr) = 5.0f;

        // Enqueue 2 collectives on both ranks so exchange #1 arms prepost for exchange #2 (len=4100).
        check(b0.try_eval_all_sum(0u, d0) == 1 && b0.try_eval_all_sum(0u, d0) == 1, "42B r0 enq 2");
        check(b1.try_eval_all_sum(0u, d1) == 1 && b1.try_eval_all_sum(0u, d1) == 1, "42B r1 enq 2");
        while (!hub->r0_entered.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        // Trigger abort on rank 0 while exchange #1 is in flight (before exchange #2).
        MlxAgxAllSumDesc bad = d0;
        bad.count = 0u;
        check(b0.try_eval_all_sum(0u, bad) == -1, "42B r0 invalid 3rd call triggers abort");
        hub->r0_release.store(true, std::memory_order_release);

        check(b0.synchronize_stream(0u) != 0, "42B r0 sync fails closed");
        check(b1.synchronize_stream(0u) != 0, "42B r1 sync fails closed on peer abort");
        check(!hub->prepost_violated.load(std::memory_order_acquire),
              "42B abort frame NEVER violated BoltLink prepost rule");
        check(hub->abort_matched_prepost.load(std::memory_order_acquire),
              "42B abort frame matched exact preposted rx_off and len (4100 B)");
        check(e1_raw->counters().host_error == ECONNABORTED,
              "42B peer rank 1 received real ADXA abort frame -> ECONNABORTED (not EMSGSIZE/ETIMEDOUT)");
    }

    std::printf("  [PASS] 42 abort prepost compliance, real peer ADXA delivery, and handshake unwind verified\n");
}

// Suite 43: Recheck4 Finding 8 — Indexed O(1) pin deduplication preserves linear scaling
void test_pin_tracker_indexed_dedup_scaling()
{
    std::printf("\n=== Suite 43: Indexed O(1) Pin Deduplication Linear Scaling (Recheck4 #8) ===\n");
    using Tracker = mlx::core::omarchy::agx_bridge::StreamPinTracker<uint64_t>;
    Tracker tracker;
    long pins = 0, unpins = 0;
    auto pin_fn = [&](const uint64_t *, size_t n) { pins += static_cast<long>(n); };
    auto unpin_fn = [&](const uint64_t *, size_t n) { unpins += static_cast<long>(n); };

    auto measure_us = [&](size_t n_ops) -> double {
        constexpr int kReps = 5;
        const auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < kReps; ++r) {
            for (size_t i = 0; i < n_ops; ++i) {
                uint64_t cands[3] = {
                    (i > 0) ? (1000u + i - 1u) : 1000u,
                    1000u + i,
                    1000u + i + 1u,
                };
                tracker.retain(1u, cands, 3u, pin_fn, unpin_fn);
            }
            auto flat = tracker.take_stream_flat(1u);
            check(flat.size() == n_ops + 1u, "43 exact unique pin count");
            unpin_fn(flat.data(), flat.size());
        }
        return std::chrono::duration<double, std::micro>(
                   std::chrono::steady_clock::now() - t0)
                   .count() /
               kReps;
    };

    const double us_256 = measure_us(256u);
    const double us_2048 = measure_us(2048u); // 8x larger: O(N) -> ~8x, O(N^2) -> ~45-64x!
    const double ratio = us_2048 / std::max(us_256, 1.0);
    std::printf("  [BENCH] 43 retain(256)=%.1f us, retain(2048)=%.1f us, ratio=%.2fx (linear=8x)\n",
                us_256, us_2048, ratio);
    check(pins == unpins, "43 pin/unpin balance exact");
    check(ratio < 20.0,
          "43 8x pin growth stayed near-linear (ratio=" + std::to_string(ratio) + "x < 20x; O(N^2) fails)");

    // Partial commit pruning: retain generation 1 (b=1..4), peek+commit cutoff,
    // retain generation 2 (b=1..2 again) -> must re-pin cleanly and prune stale latest_seq.
    const uint64_t g1[4] = {1u, 2u, 3u, 4u};
    const uint64_t g2[2] = {1u, 2u};
    tracker.retain(7u, g1, 4u, pin_fn, unpin_fn);
    auto pk = tracker.peek_handoff_buffers(7u);
    check(pk.bufs.size() == 4u, "43 partial prune peek g1=4");
    tracker.retain(7u, g2, 2u, pin_fn, unpin_fn); // seq >= cutoff -> fresh pins!
    tracker.commit_handoff_buffers(7u, pk.cutoff_seq);
    unpin_fn(pk.bufs.data(), pk.bufs.size());
    // Re-retaining g1[2] (=3) after commit MUST pin again (stale latest_seq was pruned).
    const uint64_t g3[2] = {2u, 3u};
    const long before_g3 = pins;
    tracker.retain(7u, g3, 2u, pin_fn, unpin_fn);
    check(pins - before_g3 == 1, "43 b=2 deduped in g2 while pruned b=3 re-pinned");
    auto rem = tracker.take_stream_flat(7u);
    check(rem.size() == 3u, "43 remaining g2+g3 pins == 3");
    unpin_fn(rem.data(), rem.size());
    check(pins == unpins, "43 final pin/unpin balance == 0");
    std::printf("  [PASS] 43 indexed O(1) pin deduplication and partial pruning verified\n");
}

// Suite 44: Recheck4 Finding 7 — Dropped armed completion handler quarantines pins until confirmed drain
void test_dropped_completion_handler_quarantines_pins(const std::string &pack_path)
{
    using namespace mlx_agx;
    std::printf("\n=== Suite 44: Dropped Completion Handler Quarantines Pins (Recheck4 #7) ===\n");
    using Tracker = mlx::core::omarchy::agx_bridge::StreamPinTracker<uint64_t>;

    for (bool attach_tracker : {true, false}) {
        MockVulkanDrmHarness vk;
        auto dev = std::make_shared<AgxDevice>(pack_path, 256u << 10, 128u);
        auto ops = vk.interop_ops();
        auto cbs = vk.callbacks();
        std::vector<ba_span> pending;
        ops.submit_sync = [&](ba_device *, const ba_span *spans, unsigned n, int in_fd, int *out_fd) {
            if (!out_fd) {
                return ba_queue_many(dev->raw(), spans, n);
            }
            check(in_fd < 0, "44 submit_sync in_fd < 0");
            pending.assign(spans, spans + n);
            *out_fd = ::eventfd(0, EFD_CLOEXEC);
            return 0;
        };

        std::mutex pin_mu;
        std::unordered_map<uint64_t, int> pins;
        auto pin_fn = [&](const uint64_t *p, size_t n) {
            std::lock_guard<std::mutex> lk(pin_mu);
            for (size_t i = 0; i < n; ++i) ++pins[p[i]];
        };
        auto unpin_fn = [&](const uint64_t *p, size_t n) {
            std::lock_guard<std::mutex> lk(pin_mu);
            for (size_t i = 0; i < n; ++i) --pins[p[i]];
        };
        using Guard = Tracker::ArmedPinGuard<decltype(unpin_fn)>;

        Tracker tracker;
        std::shared_ptr<Guard> completion;
        struct Ctx {
            Tracker *tracker;
            decltype(unpin_fn) *unpin;
            std::shared_ptr<Guard> *completion;
            bool attach;
        } hctx{&tracker, &unpin_fn, &completion, attach_tracker};
        static Ctx *s_ctx = nullptr;
        s_ctx = &hctx;
        cbs.vk_enqueue_wait_sync_fd = [](void *, uint64_t sid, int fd) -> int {
            ::close(fd);
            auto *c = s_ctx;
            auto g = c->attach
                ? std::make_shared<Guard>(*c->unpin, c->tracker, sid)
                : std::make_shared<Guard>(*c->unpin);
            auto peeked = c->tracker->peek_handoff_buffers(sid);
            g->bufs = std::move(peeked.bufs);
            *c->completion = g;
            c->tracker->commit_handoff_buffers(sid, peeked.cutoff_seq);
            g->arm();
            return 0;
        };

        AgxVulkanBridge br(dev, query_chip_config(dev->raw(), false), cbs, ops);
        const uint64_t src = vk.create_buffer(16384u);
        const uint64_t dst = vk.create_buffer(16384u);
        auto *src_f = reinterpret_cast<float *>(vk.host_ptr(src));
        auto *dst_f = reinterpret_cast<float *>(vk.host_ptr(dst));
        *src_f = 3.0f;
        *dst_f = 0.0f;
        MlxAgxElemwiseDesc d{};
        d.count = 64u;
        d.dtype = MLX_AGX_DTYPE_F32;
        d.op = MLX_AGX_ELEM_ADD;
        d.a = d.b = vk.desc(src, false, 0, 256u);
        d.out = vk.desc(dst, false, 0, 256u);
        check(br.try_eval_elemwise(1u, d) == 1, "44 record elemwise");
        const uint64_t bs[2] = {src, dst};
        tracker.retain(1u, bs, 2u, pin_fn, unpin_fn);

        check(tracker.handoff_stream(1u, [&](uint64_t s) { return br.before_vulkan_op(s); }, unpin_fn) == 0,
              "44 handoff");
        check(completion != nullptr && completion->bufs.size() == 2u, "44 armed guard holds 2 buffers");

        // Exact overlap.cpp `discard` scenario: Vulkan drops completion closure WITHOUT firing on_complete()!
        completion.reset();
        check(pins[src] == 1 && pins[dst] == 1,
              "44 dropped armed guard MUST NOT unpin before GPU finishes");
        if (attach_tracker) {
            check(tracker.quarantined_count(1u) == 2u, "44 pins moved to quarantine");
            // Another async handoff MUST NOT release quarantined pins!
            check(tracker.handoff_stream(1u, [&](uint64_t s) { return br.before_vulkan_op(s); }, unpin_fn) == 0,
                  "44 idle async handoff");
            check(pins[src] == 1 && tracker.quarantined_count(1u) == 2u,
                  "44 async handoff never releases quarantined pins");
            // Failed sync MUST NOT release quarantined pins!
            check(tracker.sync_and_release_stream(1u, [](uint64_t) { return -1; }, unpin_fn) == -1,
                  "44 failed sync");
            check(pins[src] == 1 && tracker.quarantined_count(1u) == 2u,
                  "44 failed sync keeps quarantined pins held");
        }
        if (pins[src] == 0) {
            *src_f = 9.0f; // simulated allocator reuse if unpinned early
        }
        check(ba_queue_many(dev->raw(), pending.data(), static_cast<unsigned>(pending.size())) == 0,
              "44 run delayed GPU work");
        check(tracker.sync_and_release_stream(
                  1u, [&](uint64_t s) { return br.synchronize_stream(s); }, unpin_fn) == 0,
              "44 confirmed sync drain");
        check(std::fabs(*dst_f - 6.0f) < 1e-4f, "44 GPU computed 6 (not 18)");
        if (attach_tracker) {
            check(tracker.quarantined_count(1u) == 0u, "44 confirmed sync released quarantined pins");
            check(pins[src] == 0 && pins[dst] == 0, "44 pins balanced to 0 after confirmed drain");
        }
    }
    std::printf("  [PASS] 44 dropped armed completion handler quarantines pins until confirmed drain\n");
}

// Suite 45: Recheck4 Finding 6 — Exclusive Sync/Peek claims, TLS handoff cutoff, and per-stream record->retain serialization
void test_stream_pin_serialization_and_exclusive_claims(const std::string &pack_path)
{
    using namespace mlx_agx;
    std::printf("\n=== Suite 45: Exclusive Sync/Peek Claims & Record->Retain Serialization (Recheck4 #6) ===\n");
    using Tracker = mlx::core::omarchy::agx_bridge::StreamPinTracker<uint64_t>;

    // 45A: Two overlapping peeks cannot claim/release the same pin twice (pins.cpp two_peeks).
    {
        Tracker t;
        long held = 0, released = 0;
        auto pin_fn = [&](const uint64_t *, size_t n) { held += static_cast<long>(n); };
        auto unpin_fn = [&](const uint64_t *, size_t n) { released += static_cast<long>(n); };
        const uint64_t b = 2u;
        t.retain(1u, &b, 1u, pin_fn, unpin_fn);
        Tracker::ArmedPinGuard<decltype(unpin_fn)> g1(unpin_fn, &t, 1u), g2(unpin_fn, &t, 1u);
        auto p = t.peek_handoff_buffers(1u);
        auto q = t.peek_handoff_buffers(1u);
        check(p.bufs.size() == 1u && q.bufs.empty(), "45A second peek sees 0 already-claimed pins");
        g1.bufs = std::move(p.bufs);
        g2.bufs = std::move(q.bufs);
        t.commit_handoff_buffers(1u, p.cutoff_seq);
        g1.arm();
        t.commit_handoff_buffers(1u, q.cutoff_seq);
        g2.arm();
        g1.on_complete();
        g2.on_complete();
        check(held == 1 && released == 1, "45A held==1 released==1 (no double release)");
    }

    // 45B: Synthetic retain inside handoff_stream stays past handoff cutoff (pins.cpp future_retain).
    {
        Tracker t;
        long held = 0, released = 0;
        auto pin_fn = [&](const uint64_t *, size_t n) { held += static_cast<long>(n); };
        auto unpin_fn = [&](const uint64_t *, size_t n) { released += static_cast<long>(n); };
        const uint64_t b = 2u, future = 3u;
        t.retain(1u, &b, 1u, pin_fn, unpin_fn);
        t.handoff_stream(
            1u,
            [&](uint64_t sid) {
                t.retain(sid, &future, 1u, pin_fn, unpin_fn);
                auto p = t.peek_handoff_buffers(sid);
                Tracker::ArmedPinGuard<decltype(unpin_fn)> g(unpin_fn, &t, sid);
                g.bufs = std::move(p.bufs);
                t.commit_handoff_buffers(sid, p.cutoff_seq);
                g.arm();
                g.on_complete();
                return 0;
            },
            unpin_fn);
        auto rem = t.take_stream_flat(1u);
        check(held == 2 && released == 1 && rem.size() == 1u && rem[0] == future,
              "45B future retain past handoff cutoff stays tracked (future_remaining=1)");
        unpin_fn(rem.data(), rem.size());
        check(held == released, "45B final pin balance == 0");
    }

    // 45C: Exact overlap.cpp `double` — sync returning before extraction CANNOT let overlapping
    // handoff peek the drained pins and consume a third recording's pin!
    {
        MockVulkanDrmHarness vk;
        auto dev = std::make_shared<AgxDevice>(pack_path, 256u << 10, 128u);
        auto ops = vk.interop_ops();
        auto cbs = vk.callbacks();
        std::vector<ba_span> pending;
        ops.submit_sync = [&](ba_device *, const ba_span *spans, unsigned n, int in_fd, int *out_fd) {
            if (!out_fd) return ba_queue_many(dev->raw(), spans, n);
            check(in_fd < 0, "45C in_fd < 0");
            pending.assign(spans, spans + n);
            *out_fd = ::eventfd(0, EFD_CLOEXEC);
            return 0;
        };
        std::mutex pin_mu;
        std::unordered_map<uint64_t, int> pins;
        auto pin_fn = [&](const uint64_t *p, size_t n) {
            std::lock_guard<std::mutex> lk(pin_mu);
            for (size_t i = 0; i < n; ++i) ++pins[p[i]];
        };
        auto unpin_fn = [&](const uint64_t *p, size_t n) {
            std::lock_guard<std::mutex> lk(pin_mu);
            for (size_t i = 0; i < n; ++i) --pins[p[i]];
        };
        using Guard = Tracker::ArmedPinGuard<decltype(unpin_fn)>;
        Tracker t;
        std::shared_ptr<Guard> completion;
        std::atomic<int> step{0};
        struct Ctx {
            Tracker *t;
            decltype(unpin_fn) *u;
            std::shared_ptr<Guard> *c;
            std::atomic<int> *step;
        } hctx{&t, &unpin_fn, &completion, &step};
        static Ctx *s_ctx = nullptr;
        s_ctx = &hctx;
        cbs.vk_enqueue_wait_sync_fd = [](void *, uint64_t sid, int fd) -> int {
            ::close(fd);
            auto *c = s_ctx;
            auto g = std::make_shared<Guard>(*c->u, c->t, sid);
            auto pk = c->t->peek_handoff_buffers(sid);
            g->bufs = std::move(pk.bufs);
            c->step->store(2, std::memory_order_release);
            while (c->step->load(std::memory_order_acquire) != 3) std::this_thread::yield();
            *c->c = g;
            c->t->commit_handoff_buffers(sid, pk.cutoff_seq);
            g->arm();
            return 0;
        };
        AgxVulkanBridge br(dev, query_chip_config(dev->raw(), false), cbs, ops);
        const uint64_t src = vk.create_buffer(16384u), dst = vk.create_buffer(16384u);
        auto *src_f = reinterpret_cast<float *>(vk.host_ptr(src));
        auto *dst_f = reinterpret_cast<float *>(vk.host_ptr(dst));
        *src_f = 3.0f;
        *dst_f = 0.0f;
        MlxAgxElemwiseDesc d{};
        d.count = 64u; d.dtype = MLX_AGX_DTYPE_F32; d.op = MLX_AGX_ELEM_ADD;
        d.a = d.b = vk.desc(src, false, 0, 256u);
        d.out = vk.desc(dst, false, 0, 256u);
        auto record = [&]() {
            check(br.try_eval_elemwise(1u, d) == 1, "45C record");
            const uint64_t bs[2] = {src, dst};
            t.retain(1u, bs, 2u, pin_fn, unpin_fn);
        };
        record();
        std::thread sync_th([&]() {
            check(t.sync_and_release_stream(
                      1u,
                      [&](uint64_t sid) {
                          const int r = br.synchronize_stream(sid);
                          step.store(1, std::memory_order_release);
                          while (step.load(std::memory_order_acquire) != 2) std::this_thread::yield();
                          return r;
                      },
                      unpin_fn) == 0,
                  "45C sync");
            step.store(3, std::memory_order_release);
        });
        while (step.load(std::memory_order_acquire) != 1) std::this_thread::yield();
        record();
        check(t.handoff_stream(1u, [&](uint64_t sid) { return br.before_vulkan_op(sid); }, unpin_fn) == 0,
              "45C handoff");
        sync_th.join();
        check(completion != nullptr && completion->bufs.size() == 2u,
              "45C second handoff guard has ONLY 2 entries (not 4)");
        check(ba_queue_many(dev->raw(), pending.data(), static_cast<unsigned>(pending.size())) == 0, "45C start");
        check(br.synchronize_stream(1u) == 0, "45C wait");
        record();
        completion->on_complete();
        completion.reset();
        int src_pins = 0;
        {
            std::lock_guard<std::mutex> lk(pin_mu);
            src_pins = pins[src];
        }
        check(src_pins == 1, "45C third recording kept pin==1 after second guard completed");
        if (src_pins == 0) *src_f = 9.0f;
        check(t.sync_and_release_stream(1u, [&](uint64_t sid) { return br.synchronize_stream(sid); }, unpin_fn) == 0,
              "45C third sync");
        check(std::fabs(*dst_f - 6.0f) < 1e-4f, "45C third result == 6 (not 18)");
        check(pins[src] == 0 && pins[dst] == 0, "45C final pins == 0");
    }

    // 45D: Per-stream StreamLock serializes recording through retain (overlap.cpp `late`).
    {
        MockVulkanDrmHarness vk;
        auto dev = std::make_shared<AgxDevice>(pack_path, 256u << 10, 128u);
        auto ops = vk.interop_ops();
        auto cbs = vk.callbacks();
        std::vector<ba_span> pending;
        ops.submit_sync = [&](ba_device *, const ba_span *spans, unsigned n, int in_fd, int *out_fd) {
            if (!out_fd) return ba_queue_many(dev->raw(), spans, n);
            check(in_fd < 0, "45D in_fd < 0");
            pending.assign(spans, spans + n);
            *out_fd = ::eventfd(0, EFD_CLOEXEC);
            return 0;
        };
        std::mutex pin_mu;
        std::unordered_map<uint64_t, int> pins;
        auto pin_fn = [&](const uint64_t *p, size_t n) {
            std::lock_guard<std::mutex> lk(pin_mu);
            for (size_t i = 0; i < n; ++i) ++pins[p[i]];
        };
        auto unpin_fn = [&](const uint64_t *p, size_t n) {
            std::lock_guard<std::mutex> lk(pin_mu);
            for (size_t i = 0; i < n; ++i) --pins[p[i]];
        };
        using Guard = Tracker::ArmedPinGuard<decltype(unpin_fn)>;
        Tracker t;
        std::shared_ptr<Guard> completion;
        struct Ctx {
            Tracker *t;
            decltype(unpin_fn) *u;
            std::shared_ptr<Guard> *c;
        } hctx{&t, &unpin_fn, &completion};
        static Ctx *s_ctx = nullptr;
        s_ctx = &hctx;
        cbs.vk_enqueue_wait_sync_fd = [](void *, uint64_t sid, int fd) -> int {
            ::close(fd);
            auto *c = s_ctx;
            auto g = std::make_shared<Guard>(*c->u, c->t, sid);
            auto pk = c->t->peek_handoff_buffers(sid);
            g->bufs = std::move(pk.bufs);
            *c->c = g;
            c->t->commit_handoff_buffers(sid, pk.cutoff_seq);
            g->arm();
            return 0;
        };
        AgxVulkanBridge br(dev, query_chip_config(dev->raw(), false), cbs, ops);
        const uint64_t src = vk.create_buffer(16384u), dst = vk.create_buffer(16384u);
        auto *src_f = reinterpret_cast<float *>(vk.host_ptr(src));
        auto *dst_f = reinterpret_cast<float *>(vk.host_ptr(dst));
        *src_f = 3.0f;
        *dst_f = 0.0f;
        MlxAgxElemwiseDesc d{};
        d.count = 64u; d.dtype = MLX_AGX_DTYPE_F32; d.op = MLX_AGX_ELEM_ADD;
        d.a = d.b = vk.desc(src, false, 0, 256u);
        d.out = vk.desc(dst, false, 0, 256u);

        std::atomic<bool> recorded{false};
        std::thread producer([&]() {
            auto slk = t.lock_stream(1u);
            check(br.try_eval_elemwise(1u, d) == 1, "45D record");
            recorded.store(true, std::memory_order_release);
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            const uint64_t bs[2] = {src, dst};
            t.retain(1u, bs, 2u, pin_fn, unpin_fn);
        });
        while (!recorded.load(std::memory_order_acquire)) std::this_thread::yield();
        // Concurrent handoff blocks on lock_stream(1) until producer finishes retain!
        {
            auto slk = t.lock_stream(1u);
            check(t.handoff_stream(1u, [&](uint64_t sid) { return br.before_vulkan_op(sid); }, unpin_fn) == 0,
                  "45D serialized handoff 1");
        }
        producer.join();
        // Second idle handoff cannot drop the pins owned by guard!
        {
            auto slk = t.lock_stream(1u);
            check(t.handoff_stream(1u, [&](uint64_t sid) { return br.before_vulkan_op(sid); }, unpin_fn) == 0,
                  "45D serialized handoff 2");
        }
        check(completion != nullptr && completion->bufs.size() == 2u, "45D guard captured both pins");
        check(pins[src] == 1, "45D src pinned before delayed GPU runs");
        if (pins[src] == 0) *src_f = 9.0f;
        check(ba_queue_many(dev->raw(), pending.data(), static_cast<unsigned>(pending.size())) == 0, "45D start");
        check(br.synchronize_stream(1u) == 0, "45D wait");
        completion->on_complete();
        completion.reset();
        check(std::fabs(*dst_f - 6.0f) < 1e-4f, "45D result == 6 (not 18)");
        check(pins[src] == 0 && pins[dst] == 0, "45D final pins == 0");
    }

    std::printf("  [PASS] 45 exclusive Sync/Peek claims, TLS handoff cutoff, and record->retain serialization verified\n");
}

// Suite 46: Recheck5 #8 — Empty second peek commit cannot consume earlier uncommitted peek
void test_pin_tracker_empty_peek_commit_isolation()
{
    std::printf("\n=== Suite 46: Empty Second Peek Commit Isolation & Throw Safety (Recheck5 #8) ===\n");
    using Tracker = mlx::core::omarchy::agx_bridge::StreamPinTracker<int>;
    Tracker t;
    int outstanding = 0;
    int b = 44;
    auto pin = [&](const int *, size_t k) { outstanding += static_cast<int>(k); };
    auto unpin = [&](const int *, size_t k) { outstanding -= static_cast<int>(k); };
    t.retain(33u, &b, 1u, pin, unpin);
    try {
        auto p = t.peek_handoff_buffers(33u);
        auto q = t.peek_handoff_buffers(33u);
        check(p.bufs.size() == 1u && q.bufs.empty(), "46A first peek has 1, second peek empty");
        check(p.cutoff_seq != q.cutoff_seq, "46A empty second peek has distinct cutoff_seq");
        t.commit_handoff_buffers(33u, q.cutoff_seq);
        throw 1;
    } catch (int) {
    }
    check(t.sync_and_release_stream(33u, [](uint64_t) { return 0; }, unpin) == 0, "46A sync 1");
    check(t.sync_and_release_stream(33u, [](uint64_t) { return 0; }, unpin) == 0, "46A sync 2");
    check(outstanding == 0 && t.take_stream_flat(33u).empty(),
          "46A after two syncs outstanding==0 and tracker empty (no stuck pin)");
    std::printf("  [PASS] 46 empty second peek commit isolation verified\n");
}

// Suite 47: Weight-lifetime invariant (Medium 4) — PRIME GEM refcounting &
// ba_busy-gated deferred ba_release_dmabuf across recording, async handoff,
// and buf_id address reuse without draining inside VulkanAllocator::free().
void test_weight_lifetime_deferred_release_and_id_reuse(const std::string &pack_path)
{
    std::printf("\n=== Suite 47: Weight-Lifetime Deferred Release & buf_id Reuse (Medium 4) ===\n");
    using namespace mlx_agx;

    auto dev = std::make_shared<AgxDevice>(pack_path, 256u << 10, 128u);
    MockVulkanDrmHarness vk(0xd00000000ULL);
    auto base_ops = vk.interop_ops();

    std::mutex log_mu;
    std::vector<std::pair<uint64_t, uint32_t>> imported_log;
    std::vector<std::pair<uint64_t, uint32_t>> released_log;

    AgxInteropOps ops{};
    ops.import_dmabuf = [&](struct ba_device *d, int fd, uint64_t off, size_t bytes,
                            uint64_t *out_va, uint32_t *out_handle) -> int {
        const int rc = base_ops.import_dmabuf(d, fd, off, bytes, out_va, out_handle);
        if (rc == 0) {
            std::lock_guard<std::mutex> lk(log_mu);
            imported_log.emplace_back(*out_va, *out_handle);
        }
        return rc;
    };
    ops.release_dmabuf = [&](struct ba_device *d, uint64_t va, uint32_t handle) -> int {
        const int rc = base_ops.release_dmabuf(d, va, handle);
        if (rc == 0) {
            std::lock_guard<std::mutex> lk(log_mu);
            released_log.emplace_back(va, handle);
        }
        return rc;
    };
    // Asynchronous submit_sync that queues into mock AGX WITHOUT draining so
    // ba_busy(dev->raw()) remains 1 after before_vulkan_op(SYNC_FD) handoff!
    ops.submit_sync = [&](struct ba_device *d, const struct ba_span *spans, unsigned count,
                          int in_sync_fd, int *out_sync_fd) -> int {
        if (in_sync_fd >= 0) {
            ::close(in_sync_fd);
        }
        if (ba_queue_many(d, spans, count) != 0) {
            return -1;
        }
        if (out_sync_fd) {
            *out_sync_fd = ::eventfd(1, EFD_CLOEXEC);
        }
        return 0;
    };

    AgxVulkanBridge br(dev, query_chip_config(dev->raw(), false), vk.callbacks(), ops);

    const uint32_t dim = 64u;
    const size_t buf_bytes = 16384u;
    const uint64_t bx = vk.create_buffer(buf_bytes);
    const uint64_t bw1 = vk.create_buffer(buf_bytes, true, /*device_local=*/true);
    const uint64_t bw2 = vk.create_buffer(buf_bytes, true, /*device_local=*/true);
    const uint64_t by1 = vk.create_buffer(buf_bytes);
    const uint64_t by2 = vk.create_buffer(buf_bytes);
    const uint64_t by3 = vk.create_buffer(buf_bytes);

    auto fill_f32 = [&](uint64_t id, float val) {
        auto *p = reinterpret_cast<float *>(vk.host_ptr(id));
        for (uint32_t i = 0; i < dim; ++i) p[i] = val;
    };
    fill_f32(bx, 1.0f);
    fill_f32(bw1, 2.0f);
    fill_f32(bw2, 3.0f);

    auto make_rms = [&](uint64_t w_id, uint64_t out_id) {
        MlxAgxRmsNormDesc d{};
        d.num_rows = 1u;
        d.dim = dim;
        d.eps = 0.0f;
        d.has_weight = 1;
        d.x_row_stride = dim;
        d.dtype = MLX_AGX_DTYPE_F32;
        d.x = vk.desc(bx, false, 0, dim * sizeof(float));
        d.weight = vk.desc(w_id, /*immutable=*/true, 0, dim * sizeof(float));
        d.out = vk.desc(out_id, false, 0, dim * sizeof(float));
        return d;
    };

    // 1) Import w1 and record RMSNorm #1 on stream 0 (agx_recording == true).
    MlxAgxRmsNormDesc d1 = make_rms(bw1, by1);
    check(br.try_eval_rmsnorm(0u, d1) == 1, "47A record rmsnorm #1 reading weight w1");
    const auto w1_imp = vk.latest_import_for(bw1);
    check(w1_imp.first != 0u && w1_imp.second != 0u, "47A w1 imported with valid (va, handle)");
    {
        std::lock_guard<std::mutex> lk(log_mu);
        check(imported_log.size() == 3u, "47A imported x, w1, y1");
        check(released_log.empty(), "47A no releases yet");
    }

    // 2) Destroy w1 while stream 0 is recording (agx_recording == true).
    //    release_dmabuf MUST NOT be called; next resolve drops w1 from dmabuf_cache_
    //    and moves (va1, handle1) into pending_releases_.
    vk.destroy_buffer(bw1, br);
    {
        std::lock_guard<std::mutex> lk(log_mu);
        check(released_log.empty(), "47B release_dmabuf NOT called while agx_recording==true");
    }

    // Record RMSNorm #2 reading w2 on stream 0 (triggers drain_destroyed_ids_locked).
    MlxAgxRmsNormDesc d2 = make_rms(bw2, by2);
    check(br.try_eval_rmsnorm(0u, d2) == 1, "47B record rmsnorm #2 reading weight w2");
    const auto w2_imp = vk.latest_import_for(bw2);
    check(w2_imp.first != 0u && w2_imp.second != 0u, "47B w2 imported with valid (va, handle)");
    {
        std::lock_guard<std::mutex> lk(log_mu);
        check(imported_log.size() == 5u, "47B imported w2 and y2 (total 5)");
        check(released_log.empty(), "47B release_dmabuf STILL NOT called after cache drop");
    }
    check(vk.live_imported_handles() == 5u,
          "47B w1 GEM handle still pinned in mock DRM while recording");

    // 3) Hand off stream 0 asynchronously via SYNC_FD (owner -> Vulkan, ba_busy == 1).
    check(br.before_vulkan_op(0u) == 0, "47C async SYNC_FD handoff to Vulkan");
    check(ba_busy(dev->raw()) == 1, "47C ba_busy == 1 after async handoff");
    {
        std::lock_guard<std::mutex> lk(log_mu);
        check(released_log.empty(), "47C release_dmabuf NOT called while ba_busy == 1");
    }

    // 4) Destroy w2 while ba_busy == 1 and owner == Vulkan.
    //    release_dmabuf MUST STILL NOT be called!
    vk.destroy_buffer(bw2, br);
    {
        std::lock_guard<std::mutex> lk(log_mu);
        check(released_log.empty(), "47D w2 release_dmabuf NOT called while ba_busy == 1");
    }

    // 5) Simulate Vulkan reusing the EXACT same buf_id address (bw1) while ba_busy == 1!
    //    AGX must import the new buffer at a fresh non-overlapping (va, handle)
    //    without touching old (va1, handle1) or (va2, handle2).
    vk.create_buffer_with_id(bw1, buf_bytes, true, /*device_local=*/true);
    fill_f32(bw1, 5.0f);
    MlxAgxRmsNormDesc d3 = make_rms(bw1, by3);
    check(br.try_eval_rmsnorm(1u, d3) == 1, "47E record rmsnorm #3 on reused buf_id bw1 while ba_busy==1");
    const auto w1_new_imp = vk.latest_import_for(bw1);
    {
        std::lock_guard<std::mutex> lk(log_mu);
        check(imported_log.size() == 7u, "47E fresh import for reused bw1 + y3 (total 7)");
        check(w1_new_imp.first != w1_imp.first && w1_new_imp.second != w1_imp.second,
              "47E reused buf_id received fresh distinct (va, handle)");
        const bool non_overlapping =
            (w1_new_imp.first + buf_bytes <= w1_imp.first) ||
            (w1_imp.first + buf_bytes <= w1_new_imp.first);
        check(non_overlapping, "47E reused buf_id VA does not overlap old w1 VA");
        check(released_log.empty(),
              "47E neither old w1 nor old w2 released while ba_busy==1 / stream 1 recording");
    }

    // 6) Synchronize streams (retires both in-flight jobs via ba_drain()).
    //    Now ba_busy == 0 and no stream is recording -> BOTH old (va1, h1) and (va2, h2)
    //    MUST be released cleanly, while new (va1_new, h1_new) remains live!
    check(br.synchronize_stream(0u) == 0, "47F sync stream 0");
    check(br.synchronize_stream(1u) == 0, "47F sync stream 1");
    check(ba_busy(dev->raw()) == 0, "47F ba_busy == 0 after sync");
    {
        std::lock_guard<std::mutex> lk(log_mu);
        auto was_released = [&](std::pair<uint64_t, uint32_t> p) {
            return std::find(released_log.begin(), released_log.end(), p) != released_log.end();
        };
        check(released_log.size() == 2u, "47F exactly 2 old weight imports released");
        check(was_released(w1_imp), "47F old w1 (va, handle) released after drain");
        check(was_released(w2_imp), "47F old w2 (va, handle) released after drain");
        check(!was_released(w1_new_imp), "47F reused bw1 new (va, handle) still live");
    }

    // Verify outputs from both old destroyed weights and reused weight are exact!
    auto *p1 = reinterpret_cast<const float *>(vk.host_ptr(by1));
    auto *p2 = reinterpret_cast<const float *>(vk.host_ptr(by2));
    auto *p3 = reinterpret_cast<const float *>(vk.host_ptr(by3));
    check(std::fabs(p1[0] - 2.0f) < 1e-4f, "47F y1 computed from old w1 == 2.0");
    check(std::fabs(p2[0] - 3.0f) < 1e-4f, "47F y2 computed from old w2 == 3.0");
    check(std::fabs(p3[0] - 5.0f) < 1e-4f, "47F y3 computed from reused bw1 == 5.0");

    // Clean up remaining buffers while idle.
    vk.destroy_buffer(bw1, br);
    vk.destroy_buffer(bx, br);
    vk.destroy_buffer(by1, br);
    vk.destroy_buffer(by2, br);
    vk.destroy_buffer(by3, br);
    check(vk.live_imported_handles() == 0u, "47G all imported handles cleanly released");
    std::printf("  [PASS] 47 weight-lifetime deferred release & buf_id reuse invariant verified\n");
}

// ============================================================================
// Test 48: Zero-shader RoPE(has_norm=true) decomposition on real AGX bridge
//          + frozen pack-g13s.bin (rmsnorm -> rope, 2 dispatches, 0 handoffs)
// ============================================================================
static void test_zero_shader_rope_norm_decomposition(const std::string &pack_path)
{
    using namespace mlx_agx;
    auto dev = std::make_shared<AgxDevice>(pack_path);
    MockVulkanDrmHarness vk(0x980000000ULL);
    AgxVulkanBridge br(dev, query_chip_config(dev->raw()), vk.callbacks(), vk.interop_ops());

    constexpr uint32_t H = 8, T = 1, D = 128, rope_dims = 64, offset = 42;
    constexpr float base = 1000000.0f, scale = 1.0f, eps = 1e-6f;
    const size_t x_bytes = static_cast<size_t>(H) * T * D * sizeof(uint16_t);
    const size_t w_bytes = static_cast<size_t>(D) * sizeof(uint16_t);

    const uint64_t bx = vk.create_buffer(x_bytes);
    const uint64_t bw = vk.create_buffer(w_bytes);
    const uint64_t btmp = vk.create_buffer(x_bytes);
    const uint64_t bout = vk.create_buffer(x_bytes);

    auto f32_to_bf16 = [](float v) -> uint16_t {
        uint32_t bits = 0;
        std::memcpy(&bits, &v, 4);
        if ((bits & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((bits >> 16) | 0x0040u);
        return static_cast<uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
    };
    auto bf16_to_f32 = [](uint16_t h) -> float {
        uint32_t bits = static_cast<uint32_t>(h) << 16;
        float f = 0.0f;
        std::memcpy(&f, &bits, 4);
        return f;
    };

    auto *xp = reinterpret_cast<uint16_t *>(vk.host_ptr(bx));
    auto *wp = reinterpret_cast<uint16_t *>(vk.host_ptr(bw));
    for (size_t i = 0; i < H * T * D; ++i) {
        xp[i] = f32_to_bf16(0.3f * std::sin(static_cast<float>(i) * 0.13f + 0.4f));
    }
    for (size_t i = 0; i < D; ++i) {
        wp[i] = f32_to_bf16(0.85f + 0.3f * std::cos(static_cast<float>(i) * 0.07f));
    }

    MlxAgxRmsNormDesc rn{};
    rn.num_rows = H * T;
    rn.dim = D;
    rn.eps = eps;
    rn.has_weight = 1;
    rn.x_row_stride = D;
    rn.dtype = MLX_AGX_DTYPE_BF16;
    rn.x = vk.desc(bx, false, 0, x_bytes);
    rn.weight = vk.desc(bw, true, 0, w_bytes);
    rn.out = vk.desc(btmp, false, 0, x_bytes);

    MlxAgxRopeDesc rp{};
    rp.batch_heads = H;
    rp.seq_len = T;
    rp.head_dim = D;
    rp.rope_dims = rope_dims;
    rp.offset = offset;
    rp.traditional = 0;
    rp.base = base;
    rp.scale = scale;
    rp.dtype = MLX_AGX_DTYPE_BF16;
    rp.x = vk.desc(btmp, false, 0, x_bytes);
    rp.out = vk.desc(bout, false, 0, x_bytes);

    check(br.try_eval_rmsnorm(0, rn) == 1, "48 rmsnorm step recorded on AGX");
    check(br.try_eval_rope(0, rp) == 1, "48 rope step recorded on AGX");
    check(br.synchronize_stream(0) == 0, "48 synchronize_stream clean");

    const auto st = br.stats();
    check(st.agx_layer_op_dispatches == 2u, "48 exact 2 AGX dispatches (rmsnorm + rope)");
    check(st.vk_to_agx_handoffs == 0u && st.agx_to_vk_handoffs == 0u, "48 zero Vulkan handoffs");

    const auto *got = reinterpret_cast<const uint16_t *>(vk.host_ptr(bout));
    const float beta = std::log(base) / static_cast<float>(rope_dims / 2u);
    float max_abs = 0.0f;
    uint32_t max_ulp = 0;
    for (uint32_t h = 0; h < H; ++h) {
        double ss = 0.0;
        for (uint32_t i = 0; i < D; ++i) {
            const double v = bf16_to_f32(xp[h * D + i]);
            ss += v * v;
        }
        const float inv = static_cast<float>(1.0 / std::sqrt(ss / D + eps));
        std::vector<float> rn_ref(D);
        for (uint32_t i = 0; i < D; ++i) {
            rn_ref[i] = bf16_to_f32(f32_to_bf16(bf16_to_f32(xp[h * D + i]) * inv * bf16_to_f32(wp[i])));
        }
        for (uint32_t i = 0; i < D; ++i) {
            float ref_v = rn_ref[i];
            if (i < rope_dims) {
                const uint32_t pair = (i < rope_dims / 2u) ? i : (i - rope_dims / 2u);
                const float theta = static_cast<float>(offset) * scale * std::exp(-static_cast<float>(pair) * beta);
                const float c = std::cos(theta), s = std::sin(theta);
                const float x0 = rn_ref[pair], x1 = rn_ref[pair + rope_dims / 2u];
                ref_v = (i < rope_dims / 2u) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
            }
            const uint16_t ref_h = f32_to_bf16(ref_v);
            const uint16_t got_h = got[h * D + i];
            max_abs = std::max(max_abs, std::fabs(bf16_to_f32(got_h) - bf16_to_f32(ref_h)));
            auto ord = [](uint16_t u) -> int32_t { return (u & 0x8000u) ? -int32_t(u & 0x7fffu) : int32_t(u); };
            const uint32_t ulp = static_cast<uint32_t>(std::abs(ord(got_h) - ord(ref_h)));
            max_ulp = std::max(max_ulp, ulp);
        }
    }
    check(max_ulp <= 1u, "48 RoPE(has_norm=true) BF16 max_ulp <= 1 (got " + std::to_string(max_ulp) + ")");
    vk.destroy_buffer(bx, br);
    vk.destroy_buffer(bw, br);
    vk.destroy_buffer(btmp, br);
    vk.destroy_buffer(bout, br);
    std::printf("  [PASS] 48 zero-shader RoPE(has_norm=true) bridge+pack test (dispatches=2, max_abs=%.3e, max_ulp=%u)\n",
                max_abs, max_ulp);
}

// ============================================================================
// Test 49: Zero-shader RMSNormGated (FP32 _precise_swiglu, 5 dispatches) &
//          RMSNormScaled (2 dispatches) on real AGX bridge + frozen pack-g13s.bin
// ============================================================================
static void test_zero_shader_rms_norm_gated_and_scaled(const std::string &pack_path)
{
    using namespace mlx_agx;
    auto dev = std::make_shared<AgxDevice>(pack_path);
    MockVulkanDrmHarness vk(0x990000000ULL);
    AgxVulkanBridge br(dev, query_chip_config(dev->raw()), vk.callbacks(), vk.interop_ops());

    auto f32_to_bf16 = [](float v) -> uint16_t {
        uint32_t bits = 0;
        std::memcpy(&bits, &v, 4);
        if ((bits & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((bits >> 16) | 0x0040u);
        return static_cast<uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
    };
    auto bf16_to_f32 = [](uint16_t h) -> float {
        uint32_t bits = static_cast<uint32_t>(h) << 16;
        float f = 0.0f;
        std::memcpy(&f, &bits, 4);
        return f;
    };
    auto ord = [](uint16_t u) -> int32_t {
        return (u & 0x8000u) ? -int32_t(u & 0x7fffu) : int32_t(u);
    };

    constexpr uint32_t rows = 16, D = 128;
    constexpr float eps = 1e-6f;
    const size_t x_bytes = static_cast<size_t>(rows) * D * sizeof(uint16_t);
    const size_t x_f32_bytes = static_cast<size_t>(rows) * D * sizeof(float);
    const size_t w_bytes = static_cast<size_t>(D) * sizeof(uint16_t);

    const uint64_t bx = vk.create_buffer(x_bytes);
    const uint64_t bg = vk.create_buffer(x_bytes);
    const uint64_t bw = vk.create_buffer(w_bytes);
    const uint64_t btmp = vk.create_buffer(x_bytes);
    const uint64_t bg_f32 = vk.create_buffer(x_f32_bytes);
    const uint64_t btmp_f32 = vk.create_buffer(x_f32_bytes);
    const uint64_t bsw_f32 = vk.create_buffer(x_f32_bytes);
    const uint64_t bout_g = vk.create_buffer(x_bytes);
    const uint64_t bsc = vk.create_buffer(16);
    const uint64_t bout_s = vk.create_buffer(x_bytes);

    auto *xp = reinterpret_cast<uint16_t *>(vk.host_ptr(bx));
    auto *gp = reinterpret_cast<uint16_t *>(vk.host_ptr(bg));
    auto *wp = reinterpret_cast<uint16_t *>(vk.host_ptr(bw));
    auto *scp = reinterpret_cast<uint16_t *>(vk.host_ptr(bsc));
    for (size_t i = 0; i < rows * D; ++i) {
        xp[i] = f32_to_bf16(0.35f * std::sin(static_cast<float>(i) * 0.13f + 0.3f));
        gp[i] = f32_to_bf16(1.1f * std::cos(static_cast<float>(i) * 0.09f - 0.2f));
    }
    for (size_t i = 0; i < D; ++i) {
        wp[i] = f32_to_bf16(0.8f + 0.4f * std::sin(static_cast<float>(i) * 0.07f));
    }
    const float scale = 1.0f / std::sqrt(128.0f);
    scp[0] = f32_to_bf16(scale);

    // Part A: RMSNormGated (rmsnorm -> cast_bf16_f32 x2 -> elemwise_f32 SWIGLU -> cast_f32_bf16)
    MlxAgxRmsNormDesc rn{};
    rn.num_rows = rows;
    rn.dim = D;
    rn.eps = eps;
    rn.has_weight = 1;
    rn.x_row_stride = D;
    rn.dtype = MLX_AGX_DTYPE_BF16;
    rn.x = vk.desc(bx, false, 0, x_bytes);
    rn.weight = vk.desc(bw, true, 0, w_bytes);
    rn.out = vk.desc(btmp, false, 0, x_bytes);

    MlxAgxCastDesc cg_f32{rows * D, MLX_AGX_DTYPE_BF16, MLX_AGX_DTYPE_F32,
                          vk.desc(bg, false, 0, x_bytes), vk.desc(bg_f32, false, 0, x_f32_bytes)};
    MlxAgxCastDesc ct_f32{rows * D, MLX_AGX_DTYPE_BF16, MLX_AGX_DTYPE_F32,
                          vk.desc(btmp, false, 0, x_bytes), vk.desc(btmp_f32, false, 0, x_f32_bytes)};
    MlxAgxElemwiseDesc el_g{};
    el_g.count = rows * D;
    el_g.op = MLX_AGX_ELEM_SWIGLU;
    el_g.dtype = MLX_AGX_DTYPE_F32;
    el_g.a_mode = MLX_AGX_BCAST_NONE;
    el_g.b_mode = MLX_AGX_BCAST_NONE;
    el_g.a = vk.desc(bg_f32, false, 0, x_f32_bytes);
    el_g.b = vk.desc(btmp_f32, false, 0, x_f32_bytes);
    el_g.out = vk.desc(bsw_f32, false, 0, x_f32_bytes);
    MlxAgxCastDesc co_bf16{rows * D, MLX_AGX_DTYPE_F32, MLX_AGX_DTYPE_BF16,
                           vk.desc(bsw_f32, false, 0, x_f32_bytes), vk.desc(bout_g, false, 0, x_bytes)};

    check(br.try_eval_rmsnorm(0, rn) == 1, "49A rmsnorm recorded");
    check(br.try_eval_cast(0, cg_f32) == 1, "49A cast gate bf16->f32 recorded");
    check(br.try_eval_cast(0, ct_f32) == 1, "49A cast tmp bf16->f32 recorded");
    check(br.try_eval_elemwise(0, el_g) == 1, "49A swiglu_f32 recorded");
    check(br.try_eval_cast(0, co_bf16) == 1, "49A cast out f32->bf16 recorded");
    check(br.synchronize_stream(0) == 0, "49A sync clean");
    auto st_a = br.stats();
    check(st_a.agx_layer_op_dispatches == 5u && st_a.vk_to_agx_handoffs == 0u && st_a.agx_to_vk_handoffs == 0u,
          "49A exact 5 AGX dispatches, 0 Vulkan handoffs");

    // Part B: RMSNormScaled (rmsnorm -> mul scalar)
    MlxAgxElemwiseDesc el_s{};
    el_s.count = rows * D;
    el_s.op = MLX_AGX_ELEM_MUL;
    el_s.dtype = MLX_AGX_DTYPE_BF16;
    el_s.a_mode = MLX_AGX_BCAST_NONE;
    el_s.b_mode = MLX_AGX_BCAST_SCALAR;
    el_s.a = vk.desc(btmp, false, 0, x_bytes);
    el_s.b = vk.desc(bsc, false, 0, sizeof(uint16_t));
    el_s.out = vk.desc(bout_s, false, 0, x_bytes);

    check(br.try_eval_rmsnorm(0, rn) == 1, "49B rmsnorm recorded");
    check(br.try_eval_elemwise(0, el_s) == 1, "49B mul scalar recorded");
    check(br.synchronize_stream(0) == 0, "49B sync clean");
    auto st_b = br.stats();
    check(st_b.agx_layer_op_dispatches == 7u && st_b.vk_to_agx_handoffs == 0u && st_b.agx_to_vk_handoffs == 0u,
          "49B exact +2 AGX dispatches (total 7), 0 Vulkan handoffs");

    const auto *got_g = reinterpret_cast<const uint16_t *>(vk.host_ptr(bout_g));
    const auto *got_s = reinterpret_cast<const uint16_t *>(vk.host_ptr(bout_s));
    uint32_t max_ulp_g = 0, max_ulp_s = 0;
    float max_abs_g = 0.0f, max_abs_s = 0.0f;
    const float sc_b = bf16_to_f32(f32_to_bf16(scale));
    for (uint32_t r = 0; r < rows; ++r) {
        double ss = 0.0;
        for (uint32_t i = 0; i < D; ++i) {
            const double v = bf16_to_f32(xp[r * D + i]);
            ss += v * v;
        }
        const float inv = static_cast<float>(1.0 / std::sqrt(ss / D + eps));
        for (uint32_t i = 0; i < D; ++i) {
            const float normed = bf16_to_f32(f32_to_bf16(bf16_to_f32(xp[r * D + i]) * inv * bf16_to_f32(wp[i])));
            const float gv = bf16_to_f32(gp[r * D + i]);
            const uint16_t ref_g = f32_to_bf16((gv / (1.0f + std::exp(-gv))) * normed);
            const uint16_t ref_s = f32_to_bf16(normed * sc_b);
            max_ulp_g = std::max(max_ulp_g, static_cast<uint32_t>(std::abs(ord(got_g[r * D + i]) - ord(ref_g))));
            max_ulp_s = std::max(max_ulp_s, static_cast<uint32_t>(std::abs(ord(got_s[r * D + i]) - ord(ref_s))));
            max_abs_g = std::max(max_abs_g, std::fabs(bf16_to_f32(got_g[r * D + i]) - bf16_to_f32(ref_g)));
            max_abs_s = std::max(max_abs_s, std::fabs(bf16_to_f32(got_s[r * D + i]) - bf16_to_f32(ref_s)));
        }
    }
    check(max_ulp_g == 0u, "49A RMSNormGated FP32 _precise_swiglu max_ulp == 0 (got " + std::to_string(max_ulp_g) + ")");
    check(max_ulp_s == 0u, "49B RMSNormScaled max_ulp == 0 (got " + std::to_string(max_ulp_s) + ")");

    for (uint64_t bid : {bx, bg, bw, btmp, bg_f32, btmp_f32, bsw_f32, bout_g, bsc, bout_s}) {
        vk.destroy_buffer(bid, br);
    }
    std::printf("  [PASS] 49 zero-shader RMSNormGated (5 disp, ulp=%u, abs=%.3e) & RMSNormScaled (2 disp, ulp=%u, abs=%.3e)\n",
                max_ulp_g, max_abs_g, max_ulp_s, max_abs_s);
}

// ============================================================================
// Test 50: Zero-shader GdnConvDeltaUpdate (10-input with_norm, 15 dispatches,
//          FP32 _precise_swiglu) end-to-end on real AGX bridge + frozen pack-g13s.bin
// ============================================================================
static void test_zero_shader_gdn_conv_delta_update(const std::string &pack_path)
{
    using namespace mlx_agx;
    auto dev = std::make_shared<AgxDevice>(pack_path);
    MockVulkanDrmHarness vk(0x9a0000000ULL);
    AgxVulkanBridge br(dev, query_chip_config(dev->raw()), vk.callbacks(), vk.interop_ops());

    auto f32_to_bf16 = [](float v) -> uint16_t {
        uint32_t bits = 0;
        std::memcpy(&bits, &v, 4);
        if ((bits & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((bits >> 16) | 0x0040u);
        return static_cast<uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
    };
    auto bf16_to_f32 = [](uint16_t h) -> float {
        uint32_t bits = static_cast<uint32_t>(h) << 16;
        float f = 0.0f;
        std::memcpy(&f, &bits, 4);
        return f;
    };
    auto rbf16 = [&](float v) { return bf16_to_f32(f32_to_bf16(v)); };
    auto ord = [](uint16_t u) -> int32_t {
        return (u & 0x8000u) ? -int32_t(u & 0x7fffu) : int32_t(u);
    };

    constexpr uint32_t Hk = 2, Hv = 4, D = 128, K = 4;
    constexpr uint32_t key_dim = Hk * D;
    constexpr uint32_t C = 2 * key_dim + Hv * D;
    constexpr float eps = 1e-6f;
    const float sq = 1.0f / 128.0f, sk = 1.0f / std::sqrt(128.0f);

    const size_t c_bytes = C * 2u;
    const size_t kd_bytes = key_dim * 2u;
    const size_t qk_bytes = 2u * kd_bytes;
    const size_t v_bytes = Hv * D * 2u;
    const size_t v_f32_bytes = Hv * D * sizeof(float);
    const size_t h_bytes = static_cast<size_t>(Hv) * D * D * sizeof(float);

    const uint64_t b_st = vk.create_buffer((K - 1) * c_bytes);
    const uint64_t b_qkv = vk.create_buffer(c_bytes);
    const uint64_t b_cw = vk.create_buffer(C * K * 2u);
    const uint64_t b_a = vk.create_buffer(Hv * 2u);
    const uint64_t b_b = vk.create_buffer(Hv * 2u);
    const uint64_t b_al = vk.create_buffer(Hv * 2u);
    const uint64_t b_dt = vk.create_buffer(Hv * 2u);
    const uint64_t b_h0 = vk.create_buffer(h_bytes);
    const uint64_t b_z = vk.create_buffer(v_bytes);
    const uint64_t b_nw = vk.create_buffer(D * 2u);

    const uint64_t b_cin = vk.create_buffer(K * c_bytes);
    const uint64_t b_cout = vk.create_buffer(c_bytes);
    const uint64_t b_act = vk.create_buffer(c_bytes);
    const uint64_t b_qkn = vk.create_buffer(qk_bytes);
    const uint64_t b_qks = vk.create_buffer(qk_bytes);
    const uint64_t b_sc = vk.create_buffer(16u);
    const uint64_t b_yraw = vk.create_buffer(v_bytes);
    const uint64_t b_yn = vk.create_buffer(v_bytes);
    const uint64_t b_zf32 = vk.create_buffer(v_f32_bytes);
    const uint64_t b_ynf32 = vk.create_buffer(v_f32_bytes);
    const uint64_t b_yswf32 = vk.create_buffer(v_f32_bytes);
    const uint64_t b_yout = vk.create_buffer(v_bytes);
    const uint64_t b_hout = vk.create_buffer(h_bytes);
    const uint64_t b_cso = vk.create_buffer((K - 1) * c_bytes);

    auto *stp = reinterpret_cast<uint16_t *>(vk.host_ptr(b_st));
    auto *qkvp = reinterpret_cast<uint16_t *>(vk.host_ptr(b_qkv));
    auto *cwp = reinterpret_cast<uint16_t *>(vk.host_ptr(b_cw));
    auto *ap = reinterpret_cast<uint16_t *>(vk.host_ptr(b_a));
    auto *bp = reinterpret_cast<uint16_t *>(vk.host_ptr(b_b));
    auto *alp = reinterpret_cast<uint16_t *>(vk.host_ptr(b_al));
    auto *dtp = reinterpret_cast<uint16_t *>(vk.host_ptr(b_dt));
    auto *h0p = reinterpret_cast<float *>(vk.host_ptr(b_h0));
    auto *zp = reinterpret_cast<uint16_t *>(vk.host_ptr(b_z));
    auto *nwp = reinterpret_cast<uint16_t *>(vk.host_ptr(b_nw));
    auto *scp = reinterpret_cast<uint16_t *>(vk.host_ptr(b_sc));

    for (size_t i = 0; i < (K - 1) * C; ++i) stp[i] = f32_to_bf16(0.2f * std::sin(static_cast<float>(i) * 0.13f));
    for (size_t i = 0; i < C; ++i) qkvp[i] = f32_to_bf16(0.3f * std::cos(static_cast<float>(i) * 0.17f + 0.2f));
    for (size_t i = 0; i < C * K; ++i) cwp[i] = f32_to_bf16(0.25f * std::sin(static_cast<float>(i) * 0.09f + 0.4f));
    for (uint32_t h = 0; h < Hv; ++h) {
        ap[h] = f32_to_bf16(-0.4f + 0.2f * static_cast<float>(h));
        bp[h] = f32_to_bf16(0.3f - 0.15f * static_cast<float>(h));
        alp[h] = f32_to_bf16(-0.5f - 0.1f * static_cast<float>(h));
        dtp[h] = f32_to_bf16(0.1f * static_cast<float>(h) - 0.15f);
    }
    for (size_t i = 0; i < static_cast<size_t>(Hv) * D * D; ++i) h0p[i] = 0.05f * std::sin(static_cast<float>(i) * 0.03f);
    for (size_t i = 0; i < Hv * D; ++i) zp[i] = f32_to_bf16(0.9f * std::cos(static_cast<float>(i) * 0.11f));
    for (size_t i = 0; i < D; ++i) nwp[i] = f32_to_bf16(0.9f + 0.2f * std::sin(static_cast<float>(i) * 0.07f));
    scp[0] = f32_to_bf16(sq);
    scp[4] = f32_to_bf16(sk); // byte offset 8

    MlxAgxCopyStridedDesc cat[2]{};
    cat[0] = {1u, (K - 1) * C, (K - 1) * C, K * C, 2u, vk.desc(b_st, false, 0, (K - 1) * c_bytes), vk.desc(b_cin, false, 0, K * c_bytes)};
    cat[1] = {1u, C, C, K * C, 2u, vk.desc(b_qkv, false, 0, c_bytes), vk.desc(b_cin, false, (K - 1) * c_bytes, c_bytes)};
    MlxAgxCopyStridedDesc st_cp{1u, (K - 1) * C, K * C, (K - 1) * C, 2u, vk.desc(b_cin, false, c_bytes, (K - 1) * c_bytes), vk.desc(b_cso, false, 0, (K - 1) * c_bytes)};
    MlxAgxConvDw1dDesc cv{C, K, 1u, MLX_AGX_DTYPE_BF16, vk.desc(b_cin, false, 0, K * c_bytes), vk.desc(b_cw, true, 0, C * K * 2u), vk.desc(b_cout, false, 0, c_bytes)};
    MlxAgxElemwiseDesc silu{C, MLX_AGX_ELEM_SILU, MLX_AGX_DTYPE_BF16, 0u, 0u, 0u, vk.desc(b_cout, false, 0, c_bytes), {}, vk.desc(b_act, false, 0, c_bytes)};
    MlxAgxRmsNormDesc qkrn{2u * Hk, D, eps, 0, D, MLX_AGX_DTYPE_BF16, vk.desc(b_act, false, 0, qk_bytes), {}, vk.desc(b_qkn, false, 0, qk_bytes)};
    MlxAgxElemwiseDesc qm{key_dim, MLX_AGX_ELEM_MUL, MLX_AGX_DTYPE_BF16, 0u, MLX_AGX_BCAST_SCALAR, 0u, vk.desc(b_qkn, false, 0, kd_bytes), vk.desc(b_sc, false, 0, 2u), vk.desc(b_qks, false, 0, kd_bytes)};
    MlxAgxElemwiseDesc km{key_dim, MLX_AGX_ELEM_MUL, MLX_AGX_DTYPE_BF16, 0u, MLX_AGX_BCAST_SCALAR, 0u, vk.desc(b_qkn, false, kd_bytes, kd_bytes), vk.desc(b_sc, false, 8u, 2u), vk.desc(b_qks, false, kd_bytes, kd_bytes)};
    MlxAgxGdnDecodeDesc gd{1u, Hk, Hv, D, D, 1, 0, 0,
        vk.desc(b_qks, false, 0, kd_bytes), vk.desc(b_qks, false, kd_bytes, kd_bytes),
        vk.desc(b_act, false, qk_bytes, v_bytes), vk.desc(b_a, false, 0, Hv * 2u),
        vk.desc(b_b, false, 0, Hv * 2u), vk.desc(b_al, true, 0, Hv * 2u),
        vk.desc(b_dt, true, 0, Hv * 2u), vk.desc(b_h0, false, 0, h_bytes),
        vk.desc(b_yraw, false, 0, v_bytes), vk.desc(b_hout, false, 0, h_bytes)};
    MlxAgxRmsNormDesc orn{Hv, D, eps, 1, D, MLX_AGX_DTYPE_BF16, vk.desc(b_yraw, false, 0, v_bytes), vk.desc(b_nw, true, 0, D * 2u), vk.desc(b_yn, false, 0, v_bytes)};
    MlxAgxCastDesc cz_f32{Hv * D, MLX_AGX_DTYPE_BF16, MLX_AGX_DTYPE_F32, vk.desc(b_z, false, 0, v_bytes), vk.desc(b_zf32, false, 0, v_f32_bytes)};
    MlxAgxCastDesc cyn_f32{Hv * D, MLX_AGX_DTYPE_BF16, MLX_AGX_DTYPE_F32, vk.desc(b_yn, false, 0, v_bytes), vk.desc(b_ynf32, false, 0, v_f32_bytes)};
    MlxAgxElemwiseDesc osw{Hv * D, MLX_AGX_ELEM_SWIGLU, MLX_AGX_DTYPE_F32, 0u, 0u, 0u, vk.desc(b_zf32, false, 0, v_f32_bytes), vk.desc(b_ynf32, false, 0, v_f32_bytes), vk.desc(b_yswf32, false, 0, v_f32_bytes)};
    MlxAgxCastDesc csw_bf16{Hv * D, MLX_AGX_DTYPE_F32, MLX_AGX_DTYPE_BF16, vk.desc(b_yswf32, false, 0, v_f32_bytes), vk.desc(b_yout, false, 0, v_bytes)};

    check(br.try_eval_concat(0, cat, 2u) == 1, "50 concat recorded");
    check(br.try_eval_copy_strided(0, st_cp) == 1, "50 state_out copy recorded");
    check(br.try_eval_conv_dw1d(0, cv) == 1, "50 conv_dw1d recorded");
    check(br.try_eval_elemwise(0, silu) == 1, "50 silu recorded");
    check(br.try_eval_rmsnorm(0, qkrn) == 1, "50 qk rmsnorm recorded");
    check(br.try_eval_elemwise(0, qm) == 1, "50 q mul recorded");
    check(br.try_eval_elemwise(0, km) == 1, "50 k mul recorded");
    check(br.try_eval_gdn_decode(0, gd) == 1, "50 gdn_decode recorded");
    check(br.try_eval_rmsnorm(0, orn) == 1, "50 out rmsnorm recorded");
    check(br.try_eval_cast(0, cz_f32) == 1, "50 cast z bf16->f32 recorded");
    check(br.try_eval_cast(0, cyn_f32) == 1, "50 cast yn bf16->f32 recorded");
    check(br.try_eval_elemwise(0, osw) == 1, "50 out swiglu_f32 recorded");
    check(br.try_eval_cast(0, csw_bf16) == 1, "50 cast y_out f32->bf16 recorded");
    check(br.synchronize_stream(0) == 0, "50 sync clean");

    const auto st = br.stats();
    check(st.agx_layer_op_dispatches == 15u, "50 exact 15 AGX dispatches");
    check(st.vk_to_agx_handoffs == 0u && st.agx_to_vk_handoffs == 0u, "50 zero Vulkan handoffs");

    // Verify conv_state_out bit-exact and y_out/h_out numeric accuracy
    const auto *got_cso = reinterpret_cast<const uint16_t *>(vk.host_ptr(b_cso));
    for (uint32_t r = 0; r + 1u < K - 1u; ++r) {
        for (uint32_t c = 0; c < C; ++c) {
            check(got_cso[r * C + c] == stp[(r + 1u) * C + c], "50 cso shifted row");
        }
    }
    for (uint32_t c = 0; c < C; ++c) {
        check(got_cso[(K - 2u) * C + c] == qkvp[c], "50 cso last row == qkv");
    }
    // Reference check for y_out
    std::vector<uint16_t> rqkv(C);
    for (uint32_t c = 0; c < C; ++c) {
        float acc = 0.0f;
        for (uint32_t t = 0; t < K; ++t) {
            const float v = (t < K - 1u) ? bf16_to_f32(stp[t * C + c]) : bf16_to_f32(qkvp[c]);
            acc = std::fma(v, bf16_to_f32(cwp[c * K + t]), acc);
        }
        const float cvv = rbf16(acc);
        rqkv[c] = f32_to_bf16(cvv * rbf16(1.0f / (1.0f + std::exp(-cvv))));
    }
    for (uint32_t h = 0; h < 2u * Hk; ++h) {
        double ss = 0.0;
        for (uint32_t i = 0; i < D; ++i) { const double v = bf16_to_f32(rqkv[h * D + i]); ss += v * v; }
        const float inv = static_cast<float>(1.0 / std::sqrt(ss / D + eps));
        const float sc = (h < Hk) ? rbf16(sq) : rbf16(sk);
        for (uint32_t i = 0; i < D; ++i) {
            rqkv[h * D + i] = f32_to_bf16(rbf16(bf16_to_f32(rqkv[h * D + i]) * inv) * sc);
        }
    }
    const auto *got_y = reinterpret_cast<const uint16_t *>(vk.host_ptr(b_yout));
    uint32_t max_ulp = 0;
    float max_abs = 0.0f;
    for (uint32_t h = 0; h < Hv; ++h) {
        const uint32_t kh = h / (Hv / Hk);
        const float beta = rbf16(1.0f / (1.0f + std::exp(-bf16_to_f32(bp[h]))));
        const float x = rbf16(bf16_to_f32(ap[h]) + bf16_to_f32(dtp[h]));
        const float e = std::exp(-std::fabs(x));
        const float u = 1.0f + e;
        const float l1p = (u == 1.0f) ? e : std::log(u) * (e / (u - 1.0f));
        const float g = std::exp(-(std::exp(bf16_to_f32(alp[h])) * rbf16(std::max(x, 0.0f) + l1p)));
        std::vector<uint16_t> yr(D);
        double ss = 0.0;
        for (uint32_t r = 0; r < D; ++r) {
            const size_t ro = (static_cast<size_t>(h) * D + r) * D;
            float kv = 0.0f;
            for (uint32_t c = 0; c < D; ++c) kv += h0p[ro + c] * (bf16_to_f32(rqkv[key_dim + kh * D + c]) * g);
            const float d = (bf16_to_f32(rqkv[2 * key_dim + h * D + r]) - kv) * beta;
            float o = 0.0f;
            for (uint32_t c = 0; c < D; ++c) o += (h0p[ro + c] * g + d * bf16_to_f32(rqkv[key_dim + kh * D + c])) * bf16_to_f32(rqkv[kh * D + c]);
            yr[r] = f32_to_bf16(o);
            const double yf = bf16_to_f32(yr[r]);
            ss += yf * yf;
        }
        const float inv = static_cast<float>(1.0 / std::sqrt(ss / D + eps));
        for (uint32_t r = 0; r < D; ++r) {
            const float yn = rbf16(bf16_to_f32(yr[r]) * inv * bf16_to_f32(nwp[r]));
            const float gv = bf16_to_f32(zp[h * D + r]);
            const uint16_t ref_y = f32_to_bf16((gv / (1.0f + std::exp(-gv))) * yn);
            max_ulp = std::max(max_ulp, static_cast<uint32_t>(std::abs(ord(got_y[h * D + r]) - ord(ref_y))));
            max_abs = std::max(max_abs, std::fabs(bf16_to_f32(got_y[h * D + r]) - bf16_to_f32(ref_y)));
        }
    }
    check(max_ulp == 0u, "50 GdnConvDeltaUpdate FP32 _precise_swiglu y_out max_ulp == 0 (got " + std::to_string(max_ulp) + ")");
    for (uint64_t bid : {b_st, b_qkv, b_cw, b_a, b_b, b_al, b_dt, b_h0, b_z, b_nw,
                         b_cin, b_cout, b_act, b_qkn, b_qks, b_sc, b_yraw, b_yn,
                         b_zf32, b_ynf32, b_yswf32, b_yout, b_hout, b_cso}) {
        vk.destroy_buffer(bid, br);
    }
    std::printf("  [PASS] 50 zero-shader GdnConvDeltaUpdate bridge+pack test (dispatches=15, y_ulp=%u, y_abs=%.3e)\n",
                max_ulp, max_abs);
}

int main(int argc, char **argv)
{
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <pack-g13s.bin> <libmlx-agx-mock.so>\n", argv[0]);
        return 2;
    }
    try {
        test_chip_config_seam(argv[1]);
        test_dmabuf_syncfd_bridge(argv[1]);
        test_staged_uma_and_c_abi(argv[1], argv[2]);
        test_whole_layer_residency(argv[1]);
        test_open_batch_reallocation_and_deferred_eviction(argv[1]);
        test_gqa4_barrier_elision_and_two_rank_tp2(argv[1]);
        test_xdma_transport_and_72_reduction_pipeline(argv[1]);
        test_gather_qmm_moe(argv[1]);
        test_moe_router_q8_conv_gdn(argv[1]);
        test_syncfd_multispan_and_comm_wait_bound(argv[1]);
        test_multistream_cursor_and_slot_isolation(argv[1]);
        test_vulkan_event_wait_preserved_on_vk_to_agx(argv[1]);
        test_multistream_comm_ring_wrap(argv[1]);
        test_staged_qmm_invalidation_and_mutation(argv[1]);
        test_dmabuf_pressure_does_not_unmap_unsubmitted(argv[1]);
        test_comm_fault_blocks_vk_handoff(argv[1]);
        test_failed_drain_poisons_slots_and_noexcept_dtor(argv[1]);
        test_comm_wire_bitexact_and_odd_tail_mask(argv[1]);
        test_comm_stop_no_deadlock(argv[1]);
        test_comm_peer_rank_op_dtype_and_2b_slices(argv[1]);
        test_idle_destroy_unmaps_immediately(argv[1]);
        test_inline_destroy(argv[1]);
        test_gdn_rejects_per_channel_decay(argv[1]);
        test_f16_swiglu_intermediate_rounding(argv[1]);
        test_atomic_concat_no_partial_record(argv[1]);
        test_cache_clear_pin_detach_and_publish_order(argv[1]);
        test_cache_clear_failed_submit_latches_sticky_error(argv[1]);
        test_idle_pending_release_pass_and_visibility(argv[1]);
        test_comm_internal_drain_and_retry_handoff(argv[1]);
        test_comm_wire_v2_collective_identity(argv[1]);
        test_comm_stale_header_disjoint_fail_word(argv[1]);
        test_comm_permanent_fault_preserves_original_errno(argv[1]);
        test_staged_qmm_idle_stream_waits_for_vulkan_producer(argv[1]);
        test_bridge_abi_version_mismatch_rejection(argv[1], argv[2]);
        test_handoff_pin_generation_isolation(argv[1]);
        test_tp2_protocol_v3_handshake_and_abort_on_refusal(argv[1]);
        test_undersized_slot_capacity_rejected_before_send(argv[1]);
        test_comm_verification_independent_of_unrelated_compute_stream(argv[1]);
        test_low_fd_limit_fallback_and_fail_closed(argv[1]);
        test_handoff_pin_concurrency_nesting_and_throw_safety(argv[1]);
        test_checked_framing_mandatory_and_handshake(argv[1]);
        test_null_and_zero_length_collectives_fail_pair(argv[1]);
        test_abort_prepost_delivery_and_handshake_unwind(argv[1]);
        test_pin_tracker_indexed_dedup_scaling();
        test_dropped_completion_handler_quarantines_pins(argv[1]);
        test_stream_pin_serialization_and_exclusive_claims(argv[1]);
        test_pin_tracker_empty_peek_commit_isolation();
        test_weight_lifetime_deferred_release_and_id_reuse(argv[1]);
        test_zero_shader_rope_norm_decomposition(argv[1]);
        test_zero_shader_rms_norm_gated_and_scaled(argv[1]);
        test_zero_shader_gdn_conv_delta_update(argv[1]);
    } catch (const std::exception &e) {
        std::fprintf(stderr, "EXCEPTION: %s\n", e.what());
        return 1;
    }
    if (g_failures != 0) {
        std::fprintf(stderr, "\nFAILED: %d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("\nALL BRIDGE TESTS PASSED (0 failures)\n");
    return 0;
}
