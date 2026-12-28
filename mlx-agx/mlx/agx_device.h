// SPDX-License-Identifier: MIT
#pragma once

#include "pack_loader.h"
#include <agx-runtime/runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace mlx_agx {

struct AgxBuffer {
    void *cpu{nullptr};
    uint64_t gpu_va{0};
    size_t bytes{0};
    uint32_t handle{0};
};

// Consumer of agx-runtime through its public C API (<agx-runtime/runtime.h>).
// Owns a ba_device, a page-aligned GPU VA bump/free-list allocator, uploaded
// kernels, and an ordered slot ring for synchronous or queued submissions.
class AgxDevice {
public:
#ifdef BA_AGX3
    static constexpr unsigned kDefaultSlotCapacity = 8192u;
#else
    static constexpr unsigned kDefaultSlotCapacity = 65536u;
#endif
    AgxDevice(
        const std::string &pack_path,
        unsigned code_bytes = 256u << 10,
        unsigned capacity = kDefaultSlotCapacity);
    ~AgxDevice();

    AgxDevice(const AgxDevice &) = delete;
    AgxDevice &operator=(const AgxDevice &) = delete;

    struct ba_device *raw() const { return dev_; }
    int drm_fd() const { return ba_drm_fd(dev_); }
    unsigned capacity() const { return capacity_; }
    const std::array<uint32_t, 8> &pack_hash() const { return pack_hash_; }

    const LoadedKernel &kernel(const std::string &name) const;
    bool has_kernel(const std::string &name) const;
    const std::unordered_map<std::string, LoadedKernel> &kernels() const { return kernels_; }

    // Page-aligned GPU/CPU UMA allocation via ba_alloc() / ba_free().
    AgxBuffer alloc(size_t bytes);
    void free(AgxBuffer &buf);
    // Noexcept teardown helper: always clears `buf` (ba_free unmaps CPU pages
    // even if GPU unbind fails while a fence is live) and returns true on 0 (§8).
    bool try_free(AgxBuffer &buf) noexcept;

    // Dedicated exportable staging region at BA_STAGING_VA via ba_alloc_shared().
    AgxBuffer alloc_shared(size_t bytes);
    void free_shared(AgxBuffer &buf);
    bool try_free_shared(AgxBuffer &buf) noexcept;

    // Synchronous single-dispatch convenience helper (ba_begin + ba_record + ba_run).
    void dispatch_sync(const std::string &kernel_name, const struct ba_args &args);

    // Queued multi-dispatch stream helper for asynchronous GPU-direct collectives.
    // Records `count` dispatches into the next free slot range and submits via ba_queue().
    // Callers synchronize with drain() when reading host outputs.
    struct Dispatch {
        std::string kernel_name;
        struct ba_args args{};
        bool keep_barrier{true};
    };
    void enqueue_batch(const std::vector<Dispatch> &dispatches, bool control_stream = false);
    void drain();

private:
    static size_t align_page(size_t bytes);

    struct ba_device *dev_{nullptr};
    unsigned capacity_{0};
    unsigned next_slot_{0};
    uint64_t next_va_{BA_BUFFERS_VA};
    std::array<uint32_t, 8> pack_hash_{};
    std::unordered_map<std::string, LoadedKernel> kernels_;
    mutable std::mutex mutex_;
};

} // namespace mlx_agx
