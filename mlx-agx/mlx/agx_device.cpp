// SPDX-License-Identifier: MIT
#include "agx_device.h"
#ifdef MLX_AGX_MOCK_DRIVER
#include "mock_agx_driver.h"
#endif

#include <stdexcept>

namespace mlx_agx {

size_t AgxDevice::align_page(size_t bytes)
{
    const size_t n = bytes ? bytes : PAGE_BYTES;
    return (n + PAGE_BYTES - 1u) & ~(size_t)(PAGE_BYTES - 1u);
}

AgxDevice::AgxDevice(const std::string &pack_path, unsigned code_bytes, unsigned capacity)
    : capacity_(capacity)
{
    dev_ = ba_open(code_bytes, capacity);
    if (!dev_) {
        throw std::runtime_error("mlx-agx: ba_open failed");
    }
    try {
        kernels_ = load_kernel_pack(dev_, pack_path, &pack_hash_);
#ifdef MLX_AGX_MOCK_DRIVER
        mock_agx_register_device(*this);
#endif
    } catch (...) {
        ba_close(dev_);
        dev_ = nullptr;
        throw;
    }
}

AgxDevice::~AgxDevice()
{
    if (dev_) {
        ba_drain(dev_);
        ba_close(dev_);
        dev_ = nullptr;
    }
}

bool AgxDevice::has_kernel(const std::string &name) const
{
    return kernels_.find(name) != kernels_.end();
}

const LoadedKernel &AgxDevice::kernel(const std::string &name) const
{
    auto it = kernels_.find(name);
    if (it == kernels_.end()) {
        throw std::runtime_error("mlx-agx: missing kernel in pack: " + name);
    }
    return it->second;
}

AgxBuffer AgxDevice::alloc(size_t bytes)
{
    std::lock_guard<std::mutex> lk(mutex_);
    const size_t aligned = align_page(bytes);
    const uint64_t va = next_va_;
    uint32_t handle = 0;
    void *ptr = ba_alloc(dev_, va, aligned, &handle);
    if (!ptr) {
        throw std::runtime_error("mlx-agx: ba_alloc failed");
    }
    // Leave one guard page between allocations so out-of-bounds GPU accesses fail loudly.
    next_va_ = va + aligned + PAGE_BYTES;
    return AgxBuffer{ptr, va, aligned, handle};
}

bool AgxDevice::try_free(AgxBuffer &buf) noexcept
{
    if (!buf.cpu) {
        return true;
    }
    std::lock_guard<std::mutex> lk(mutex_);
    const AgxBuffer saved = buf;
    // Clear unconditionally: runtime.c ba_free always calls munmap() before
    // returning even when GPU unbind refuses on a live fence (§8).
    buf = AgxBuffer{};
    return ba_free(dev_, saved.cpu, saved.gpu_va, saved.bytes, saved.handle) == 0;
}

void AgxDevice::free(AgxBuffer &buf)
{
    if (!try_free(buf)) {
        throw std::runtime_error("mlx-agx: ba_free failed");
    }
}

AgxBuffer AgxDevice::alloc_shared(size_t bytes)
{
    std::lock_guard<std::mutex> lk(mutex_);
    const size_t aligned = align_page(bytes);
    uint32_t handle = 0;
    void *ptr = ba_alloc_shared(dev_, aligned, &handle);
    if (!ptr) {
        throw std::runtime_error("mlx-agx: ba_alloc_shared failed");
    }
    return AgxBuffer{ptr, BA_STAGING_VA, aligned, handle};
}

void AgxDevice::free_shared(AgxBuffer &buf)
{
    free(buf);
}

bool AgxDevice::try_free_shared(AgxBuffer &buf) noexcept
{
    return try_free(buf);
}

void AgxDevice::dispatch_sync(const std::string &kernel_name, const struct ba_args &args)
{
    std::lock_guard<std::mutex> lk(mutex_);
    const LoadedKernel &k = kernel(kernel_name);
    if (ba_busy(dev_)) {
        if (ba_drain(dev_) != 0) {
            throw std::runtime_error("mlx-agx: ba_drain before sync dispatch failed");
        }
    }
    next_slot_ = 0;
    if (ba_begin(dev_, 0) != 0) {
        throw std::runtime_error("mlx-agx: ba_begin failed");
    }
    if (ba_record(dev_, &k.kernel, &args) != 0) {
        throw std::runtime_error("mlx-agx: ba_record failed for " + kernel_name);
    }
    if (ba_run(dev_) != 0) {
        throw std::runtime_error("mlx-agx: ba_run failed for " + kernel_name);
    }
}

void AgxDevice::enqueue_batch(const std::vector<Dispatch> &dispatches, bool control_stream)
{
    if (dispatches.empty()) {
        return;
    }
    std::lock_guard<std::mutex> lk(mutex_);
    const unsigned n = static_cast<unsigned>(dispatches.size());
    if (n > capacity_) {
        throw std::runtime_error("mlx-agx: dispatch batch exceeds runtime slot capacity");
    }
    if (next_slot_ + n > capacity_) {
        if (ba_drain(dev_) != 0) {
            throw std::runtime_error("mlx-agx: ba_drain on slot wrap failed");
        }
        next_slot_ = 0;
    }
    const unsigned first = next_slot_;
    const int rc = control_stream ? ba_begin_control(dev_, first) : ba_begin(dev_, first);
    if (rc != 0) {
        throw std::runtime_error("mlx-agx: ba_begin failed");
    }
    for (const auto &d : dispatches) {
        const LoadedKernel &k = kernel(d.kernel_name);
        if (ba_record_ex(dev_, &k.kernel, &d.args, d.keep_barrier ? 1 : 0) != 0) {
            throw std::runtime_error("mlx-agx: ba_record_ex failed for " + d.kernel_name);
        }
    }
    const struct ba_span span{first, n, ba_stream_words(dev_)};
    if (ba_queue_many(dev_, &span, 1) != 0) {
        throw std::runtime_error("mlx-agx: ba_queue_many failed");
    }
    next_slot_ = first + n;
}

void AgxDevice::drain()
{
    std::lock_guard<std::mutex> lk(mutex_);
    if (ba_drain(dev_) != 0) {
        throw std::runtime_error("mlx-agx: ba_drain failed");
    }
    next_slot_ = 0;
}

} // namespace mlx_agx
