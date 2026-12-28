// SPDX-License-Identifier: MIT
#include "agx_bridge.h"

#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace mlx_agx {

namespace {

// Vulkan can run allocator cleanup inline under the bridge lock. Even
// try_lock on our own std::mutex is undefined. Conservatively defer the
// idle-release optimization throughout nested callbacks on this thread.
thread_local unsigned vulkan_callback_depth = 0;

template <typename Fn, typename... Args>
int call_vulkan_locked(Fn fn, Args... args)
{
    struct Scope {
        Scope() { ++vulkan_callback_depth; }
        ~Scope() { --vulkan_callback_depth; }
    } scope;
    return fn(args...);
}

using SteadyClock = std::chrono::steady_clock;

inline uint64_t now_ns()
{
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            SteadyClock::now().time_since_epoch())
            .count());
}

void close_fd_if_valid(int &fd)
{
    if (fd >= 0) {
        ::close(fd);
        fd = -1;
    }
}

bool env_prefer_qmm_r8()
{
    const char *v = std::getenv("MLX_AGX_QMM_R8");
    return v != nullptr && std::strcmp(v, "1") == 0;
}

bool env_enable_dmabuf_interop()
{
    const char *v = std::getenv("MLX_AGX_DMABUF");
    return v != nullptr && std::strcmp(v, "1") == 0;
}

bool env_enable_barrier_elision()
{
    const char *v = std::getenv("MLX_AGX_ELIDE_BARRIERS");
    return v != nullptr && std::strcmp(v, "1") == 0;
}

bool env_enable_timing()
{
    const char *v = std::getenv("MLX_AGX_TIMING");
    return v != nullptr && std::strcmp(v, "1") == 0;
}

bool env_disable_sdpa_gqa4()
{
    const char *v = std::getenv("MLX_AGX_NO_SDPA_GQA4");
    return v != nullptr && std::strcmp(v, "1") == 0;
}

} // namespace

size_t AgxVulkanBridge::align_page(size_t bytes)
{
    const size_t n = bytes ? bytes : PAGE_BYTES;
    return (n + PAGE_BYTES - 1u) & ~(size_t)(PAGE_BYTES - 1u);
}

const char *AgxVulkanBridge::q4_kernel_for(int dtype)
{
    const bool r8 = env_prefer_qmm_r8();
    switch (dtype) {
    case MLX_AGX_DTYPE_F32:
        return "affine4_qmv_f32";
    case MLX_AGX_DTYPE_BF16:
        return r8 ? "affine4_qmv_bf16_r8" : "affine4_qmv_bf16";
    case MLX_AGX_DTYPE_F16:
        return r8 ? "affine4_qmv_f16_r8" : "affine4_qmv_f16";
    default:
        return nullptr;
    }
}

const char *AgxVulkanBridge::q8_kernel_for(int dtype)
{
    switch (dtype) {
    case MLX_AGX_DTYPE_F32:  return "affine8_qmv_f32";
    case MLX_AGX_DTYPE_BF16: return "affine8_qmv_bf16";
    case MLX_AGX_DTYPE_F16:  return "affine8_qmv_f16";
    default: return nullptr;
    }
}

const char *AgxVulkanBridge::gather_q4_kernel_for(int dtype)
{
    switch (dtype) {
    case MLX_AGX_DTYPE_F32:  return "affine4_gather_qmv_f32";
    case MLX_AGX_DTYPE_BF16: return "affine4_gather_qmv_bf16";
    case MLX_AGX_DTYPE_F16:  return "affine4_gather_qmv_f16";
    default: return nullptr;
    }
}

const char *AgxVulkanBridge::rmsnorm_kernel_for(int dtype)
{
    switch (dtype) {
    case MLX_AGX_DTYPE_F32:  return "rms_norm_f32";
    case MLX_AGX_DTYPE_BF16: return "rms_norm_bf16";
    case MLX_AGX_DTYPE_F16:  return "rms_norm_f16";
    default: return nullptr;
    }
}

const char *AgxVulkanBridge::elemwise_kernel_for(int dtype)
{
    switch (dtype) {
    case MLX_AGX_DTYPE_F32:  return "elemwise_f32";
    case MLX_AGX_DTYPE_BF16: return "elemwise_bf16";
    case MLX_AGX_DTYPE_F16:  return "elemwise_f16";
    default: return nullptr;
    }
}

const char *AgxVulkanBridge::rope_kernel_for(int dtype)
{
    switch (dtype) {
    case MLX_AGX_DTYPE_F32:  return "rope_f32";
    case MLX_AGX_DTYPE_BF16: return "rope_bf16";
    case MLX_AGX_DTYPE_F16:  return "rope_f16";
    default: return nullptr;
    }
}

const char *AgxVulkanBridge::sdpa_kernel_for(int dtype, uint32_t head_dim, bool split_p1, bool split_merge)
{
    if (head_dim == 128u) {
        if (split_p1) {
            if (dtype == MLX_AGX_DTYPE_F32)  return "sdpa_d128_p1_f32";
            if (dtype == MLX_AGX_DTYPE_BF16) return "sdpa_d128_p1_bf16";
            if (dtype == MLX_AGX_DTYPE_F16)  return "sdpa_d128_p1_f16";
            return nullptr;
        }
        if (split_merge) {
            if (dtype == MLX_AGX_DTYPE_F32)  return "sdpa_d128_merge_f32";
            if (dtype == MLX_AGX_DTYPE_BF16) return "sdpa_d128_merge_bf16";
            if (dtype == MLX_AGX_DTYPE_F16)  return "sdpa_d128_merge_f16";
            return nullptr;
        }
        if (dtype == MLX_AGX_DTYPE_F32)  return "sdpa_d128_f32";
        if (dtype == MLX_AGX_DTYPE_BF16) return "sdpa_d128_bf16";
        if (dtype == MLX_AGX_DTYPE_F16)  return "sdpa_d128_f16";
        return nullptr;
    }
    if (head_dim == 256u) {
        if (split_p1) {
            if (dtype == MLX_AGX_DTYPE_BF16) return "sdpa_d256_p1_bf16";
            if (dtype == MLX_AGX_DTYPE_F16)  return "sdpa_d256_p1_f16";
            return nullptr;
        }
        if (split_merge) {
            if (dtype == MLX_AGX_DTYPE_BF16) return "sdpa_d256_merge_bf16";
            if (dtype == MLX_AGX_DTYPE_F16)  return "sdpa_d256_merge_f16";
            return nullptr;
        }
        if (dtype == MLX_AGX_DTYPE_BF16) return "sdpa_d256_bf16";
        if (dtype == MLX_AGX_DTYPE_F16)  return "sdpa_d256_f16";
        return nullptr;
    }
    if (!split_p1 && !split_merge && dtype == MLX_AGX_DTYPE_BF16) {
        if (head_dim == 64u)  return "sdpa_d64_bf16";
    }
    return nullptr;
}

const char *AgxVulkanBridge::sdpa_gqa4_kernel_for(int dtype)
{
    if (dtype == MLX_AGX_DTYPE_BF16) return "sdpa_d128_p1_gqa4_bf16";
    if (dtype == MLX_AGX_DTYPE_F16)  return "sdpa_d128_p1_gqa4_f16";
    return nullptr;
}

bool AgxVulkanBridge::add_va_interval(std::vector<VaInterval> &out, uint64_t va, size_t bytes)
{
    if (va == 0u || bytes == 0u || va > UINT64_MAX - bytes - 256ull) {
        return false;
    }
    // Round outward to 256-byte lines, matching ggml-agx/ggml/barrier-elide.h.
    const uint64_t lo = va & ~255ull;
    const uint64_t hi = (va + bytes + 255ull) & ~255ull;
    if (hi <= lo) {
        return false;
    }
    out.push_back(VaInterval{lo, hi});
    return true;
}

bool AgxVulkanBridge::intervals_overlap(
    const std::vector<VaInterval> &a, const std::vector<VaInterval> &b)
{
    for (const auto &x : a) {
        for (const auto &y : b) {
            if (x.lo < y.hi && y.lo < x.hi) {
                return true;
            }
        }
    }
    return false;
}

AgxVulkanBridge::AgxVulkanBridge(
    std::shared_ptr<AgxDevice> dev,
    ChipConfig chip_cfg,
    MlxAgxVulkanCallbacks vk_cbs,
    AgxInteropOps interop)
    : dev_(std::move(dev)),
      chip_cfg_(chip_cfg),
      vk_cbs_(vk_cbs),
      interop_(std::move(interop))
{
    if (!dev_) {
        throw std::invalid_argument("mlx-agx bridge: null AgxDevice");
    }
    slot_capacity_ = dev_->capacity();
    const bool has_dmabuf_ops =
        static_cast<bool>(interop_.import_dmabuf) &&
        static_cast<bool>(interop_.release_dmabuf) &&
        static_cast<bool>(interop_.submit_sync) &&
        vk_cbs_.export_dmabuf != nullptr;
    mode_ = has_dmabuf_ops ? MLX_AGX_MODE_DMABUF_SYNCFD : MLX_AGX_MODE_STAGED_UMA;
    elide_barriers_ = env_enable_barrier_elision() &&
        (ba_feature_policy(dev_->raw(), BA_ELIDE_BARRIERS) != BA_OFF);
    const char *dc = std::getenv("MLX_AGX_DEFER_COMM");
    defer_comm_ = !(dc != nullptr && std::strcmp(dc, "0") == 0);
    timing_enabled_ = env_enable_timing();
}

AgxVulkanBridge::~AgxVulkanBridge()
{
    std::lock_guard<std::mutex> lk(mutex_);
    const char *st_env = std::getenv("MLX_AGX_STATS");
    const bool print_detail =
        timing_enabled_ || (st_env != nullptr && std::strcmp(st_env, "1") == 0);
    if (comm_) {
        if (print_detail) {
            const auto cc = comm_->counters();
            const double chain_us =
                cc.bell_chain_count ? (static_cast<double>(cc.bell_chain_ns) / 1e3 / static_cast<double>(cc.bell_chain_count)) : 0.0;
            std::fprintf(
                stderr,
                "[mlx-agx] comm rank=%d exchanges=%llu chunks=%llu rx_direct=%llu "
                "rx_copied=%llu late_writes=%llu max_spins=%u gpu_fail=0x%x host_err=%d "
                "mark_ms=%.2f land_ms=%.2f xchg_ms=%.2f chain_us=%.1f(n=%llu) defer=%d\n",
                comm_->rank(),
                static_cast<unsigned long long>(cc.exchanges),
                static_cast<unsigned long long>(cc.gpu_chunks),
                static_cast<unsigned long long>(cc.rx_direct),
                static_cast<unsigned long long>(cc.rx_copied),
                static_cast<unsigned long long>(cc.late_writes),
                cc.max_spins,
                cc.fail_bits,
                cc.host_error,
                static_cast<double>(cc.mark_wait_ns) / 1e6,
                static_cast<double>(cc.land_wait_ns) / 1e6,
                static_cast<double>(cc.xchg_ns) / 1e6,
                chain_us,
                static_cast<unsigned long long>(cc.bell_chain_count),
                defer_comm_ ? 1 : 0);
        }
        comm_->stop();
        comm_.reset();
    }
    if (print_detail) {
        std::fprintf(
            stderr,
            "[mlx-agx] detail slot_cap=%u idle_slot_resets=%llu barriers_elided=%llu "
            "(elide=%d) sdpa_gqa4=%llu sdpa_split=%llu "
            "q8=%llu gather_qmm=%llu cast=%llu copy_strided=%llu reduce_sum=%llu "
            "softmax=%llu argpart=%llu gather_ax=%llu conv_dw1d=%llu gdn=%llu "
            "record_ms=%.2f submit_ms=%.2f drain_ms=%.2f vk_handoff_ms=%.2f "
            "dma_imp_ms=%.2f dma_rel_ms=%.2f\n",
            slot_capacity_,
            static_cast<unsigned long long>(stats_.idle_slot_resets),
            static_cast<unsigned long long>(stats_.barriers_elided),
            elide_barriers_ ? 1 : 0,
            static_cast<unsigned long long>(sdpa_gqa4_dispatches_),
            static_cast<unsigned long long>(sdpa_split_dispatches_),
            static_cast<unsigned long long>(q8_dispatches_),
            static_cast<unsigned long long>(gather_qmm_dispatches_),
            static_cast<unsigned long long>(cast_dispatches_),
            static_cast<unsigned long long>(copy_strided_dispatches_),
            static_cast<unsigned long long>(reduce_sum_dispatches_),
            static_cast<unsigned long long>(softmax_dispatches_),
            static_cast<unsigned long long>(argpart_dispatches_),
            static_cast<unsigned long long>(gather_ax_dispatches_),
            static_cast<unsigned long long>(conv_dw1d_dispatches_),
            static_cast<unsigned long long>(gdn_dispatches_),
            static_cast<double>(record_ns_) / 1e6,
            static_cast<double>(submit_ns_) / 1e6,
            static_cast<double>(drain_ns_) / 1e6,
            static_cast<double>(vk_handoff_ns_) / 1e6,
            static_cast<double>(dmabuf_import_ns_) / 1e6,
            static_cast<double>(dmabuf_release_ns_) / 1e6);
    }
    for (auto &[sid, st] : streams_) {
        (void)sid;
        close_fd_if_valid(st.pending_in_sync_fd);
        st.agx_recording = false;
        st.has_pending = false;
        st.open_count = 0u;
        st.pending_spans.clear();
        st.pending_comm_waits = 0u;
    }
    bool drained_ok = false;
    if (dev_ && dev_->raw()) {
        drained_ok = (ba_drain(dev_->raw()) == 0) && !ba_busy(dev_->raw());
    }
    if (drained_ok) {
        drain_destroyed_ids_locked();
        if (interop_.release_dmabuf && dev_ && dev_->raw()) {
            retry_pending_releases_locked();
            for (auto &[id, entry] : dmabuf_cache_) {
                (void)id;
                if (interop_.release_dmabuf(dev_->raw(), entry.gpu_va, entry.handle) != 0) {
                    pending_releases_.emplace_back(entry.gpu_va, entry.handle);
                }
            }
            retry_pending_releases_locked();
        }
    }
    dmabuf_cache_.clear();
    for (auto &[id, entry] : staged_weight_cache_) {
        (void)id;
        (void)dev_->try_free(entry.buf);
    }
    staged_weight_cache_.clear();
    (void)dev_->try_free(gdn_gates_scratch_);
    (void)dev_->try_free(sdpa_scratch_ml_);
    (void)dev_->try_free(sdpa_scratch_out_);
}

void AgxVulkanBridge::attach_comm(std::unique_ptr<AgxCommEngine> comm)
{
    std::lock_guard<std::mutex> lk(mutex_);
    if (comm_) {
        comm_->stop();
    }
    comm_ = std::move(comm);
}

bool AgxVulkanBridge::any_stream_recording_locked() const
{
    for (const auto &[sid, st] : streams_) {
        (void)sid;
        if (st.agx_recording || !st.pending_spans.empty()) {
            return true;
        }
    }
    return false;
}

int AgxVulkanBridge::close_all_recording_spans_locked(uint64_t except_stream_id)
{
    for (auto &[sid, other] : streams_) {
        if (sid == except_stream_id || !other.agx_recording) {
            continue;
        }
        if (close_recording_span_locked(other) != 0) {
            return -1;
        }
    }
    return 0;
}

int AgxVulkanBridge::flush_other_streams_locked(const StreamState *keep)
{
    for (auto &[sid, other] : streams_) {
        (void)sid;
        if (&other == keep) {
            continue;
        }
        if (other.agx_recording || !other.pending_spans.empty()) {
            if (flush_agx_batch_locked(other, /*export_sync_fd=*/false, nullptr) != 0) {
                return -1;
            }
        }
    }
    return 0;
}

void AgxVulkanBridge::maybe_reset_idle_slots_locked()
{
    if (!device_faulted_ && next_slot_ > 0u && !any_stream_recording_locked() && !ba_busy(dev_->raw())) {
        next_slot_ = 0u;
        for (auto &[sid, st] : streams_) {
            (void)sid;
            st.agx_in_flight = false;
        }
        ++stats_.idle_slot_resets;
        drain_destroyed_ids_locked();
        retry_pending_releases_locked();
    }
}

int AgxVulkanBridge::drain_gpu_locked()
{
    const int max_attempts = comm_ ? 10 : 1; // up to 20s for peer cold-start / prefill skew
    for (int attempt = 0; attempt < max_attempts; ++attempt) {
        const uint64_t t0 = now_ns();
        if (ba_drain(dev_->raw()) == 0) {
            return 0;
        }
        const uint64_t elapsed_ms = (now_ns() - t0) / 1000000ull;
        if (!comm_ || elapsed_ms < 1000ull) {
            return -1; // Immediate fault or single-Mac mode: do not retry.
        }
        const auto cc = comm_->counters();
        if (cc.fail_bits != 0u || cc.host_error != 0) {
            return -1;
        }
    }
    return -1;
}

int AgxVulkanBridge::flush_and_drain_all_locked()
{
    if (device_faulted_) {
        return -1;
    }
    int rc = 0;
    for (auto &[sid, st] : streams_) {
        (void)sid;
        if (st.agx_recording || !st.pending_spans.empty()) {
            if (flush_agx_batch_locked(st, /*export_sync_fd=*/false, nullptr) != 0) {
                rc = -1;
            }
        }
    }
    if (ba_busy(dev_->raw()) || next_slot_ > 0u) {
        const uint64_t t0 = timing_enabled_ ? now_ns() : 0u;
        const int drc = drain_gpu_locked();
        if (timing_enabled_) {
            drain_ns_ += now_ns() - t0;
        }
        if (drc != 0 || ba_busy(dev_->raw())) {
            device_faulted_ = true;
            rc = -1;
            return rc;
        }
        ++stats_.agx_drains;
        for (auto &[sid, st] : streams_) {
            (void)sid;
            st.agx_in_flight = false;
        }
        if (!any_stream_recording_locked()) {
            next_slot_ = 0u;
        }
    }
    const uint64_t submitted_at_drain = comm_submitted_seq_;
    drain_destroyed_ids_locked();
    retry_pending_releases_locked();
    if (comm_) {
        if (comm_->check_after_drain() != 0) {
            rc = -1;
        } else if (rc == 0 && submitted_at_drain > comm_verified_seq_) {
            comm_verified_seq_ = submitted_at_drain;
        }
    }
    return rc;
}

void AgxVulkanBridge::drain_destroyed_ids_locked()
{
    if (!has_destroyed_ids_.load(std::memory_order_acquire)) {
        return;
    }
    std::vector<uint64_t> ids;
    {
        std::lock_guard<std::mutex> dlk(destroy_mu_);
        has_destroyed_ids_.store(false, std::memory_order_release);
        if (destroyed_ids_.empty()) {
            return;
        }
        ids.swap(destroyed_ids_);
    }
    const bool any_active = ba_busy(dev_->raw()) || any_stream_recording_locked();
    if (!any_active) {
        retry_pending_releases_locked();
    }
    for (uint64_t buf_id : ids) {
        auto it_dma = dmabuf_cache_.find(buf_id);
        if (it_dma != dmabuf_cache_.end()) {
            const uint64_t va = it_dma->second.gpu_va;
            const uint32_t handle = it_dma->second.handle;
            dmabuf_cache_.erase(it_dma);
            if (interop_.release_dmabuf) {
                const uint64_t t_rel = timing_enabled_ ? now_ns() : 0u;
                const int rrc = !any_active ? interop_.release_dmabuf(dev_->raw(), va, handle) : -1;
                if (timing_enabled_ && !any_active) {
                    dmabuf_release_ns_ += now_ns() - t_rel;
                }
                if (rrc == 0) {
                    ++stats_.dmabuf_evictions;
                } else {
                    pending_releases_.emplace_back(va, handle);
                }
            }
        }
        auto it_stage = staged_weight_cache_.find(buf_id);
        if (it_stage != staged_weight_cache_.end()) {
            bool can_free = !device_faulted_;
            if (can_free && ba_busy(dev_->raw())) {
                if (ba_drain(dev_->raw()) == 0 && !ba_busy(dev_->raw())) {
                    ++stats_.agx_drains;
                    for (auto &[sid, st] : streams_) {
                        (void)sid;
                        st.agx_in_flight = false;
                    }
                    if (!any_stream_recording_locked()) {
                        next_slot_ = 0u;
                    }
                } else {
                    device_faulted_ = true;
                    can_free = false;
                }
            }
            if (can_free) {
                (void)dev_->try_free(it_stage->second.buf);
                staged_weight_cache_.erase(it_stage);
                ++stats_.dmabuf_evictions;
            }
        }
    }
}

void AgxVulkanBridge::retry_pending_releases_locked()
{
    if (device_faulted_ || pending_releases_.empty() || !interop_.release_dmabuf || !dev_ || !dev_->raw()) {
        return;
    }
    if (ba_busy(dev_->raw()) || any_stream_recording_locked()) {
        return;
    }
    std::vector<std::pair<uint64_t, uint32_t>> still_pending;
    const uint64_t t_rel = timing_enabled_ ? now_ns() : 0u;
    for (const auto &[va, handle] : pending_releases_) {
        if (interop_.release_dmabuf(dev_->raw(), va, handle) == 0) {
            ++stats_.dmabuf_evictions;
        } else {
            still_pending.emplace_back(va, handle);
        }
    }
    if (timing_enabled_) {
        dmabuf_release_ns_ += now_ns() - t_rel;
    }
    pending_releases_ = std::move(still_pending);
    stats_.pending_dmabuf_releases = static_cast<uint64_t>(pending_releases_.size());
}

void AgxVulkanBridge::flush_idle_releases_locked(bool warn_if_remaining)
{
    drain_destroyed_ids_locked();
    if (!device_faulted_ && !ba_busy(dev_->raw()) && !any_stream_recording_locked()) {
        for (int attempt = 0; attempt < 2 && !pending_releases_.empty(); ++attempt) {
            retry_pending_releases_locked();
        }
    }
    stats_.pending_dmabuf_releases = static_cast<uint64_t>(pending_releases_.size());
    if (warn_if_remaining && !pending_releases_.empty()) {
        std::fprintf(
            stderr,
            "[mlx-agx] WARN: %zu DMA-BUF handle(s) remain pinned after idle release pass\n",
            pending_releases_.size());
    }
}

bool AgxVulkanBridge::resolve_dmabuf_va_locked(
    const MlxAgxBufferDesc &desc, uint64_t *out_va, int *out_err)
{
    auto fail = [&](int err) {
        if (out_err) {
            *out_err = err > 0 ? err : EIO;
        }
        return false;
    };
    if (device_faulted_) {
        return fail(EIO);
    }
    drain_destroyed_ids_locked();
    if (desc.buf_id == 0 || desc.alloc_bytes == 0 || !out_va) {
        return fail(EINVAL);
    }
    if (desc.byte_offset + desc.view_bytes > desc.alloc_bytes) {
        return fail(EINVAL);
    }
    auto it = dmabuf_cache_.find(desc.buf_id);
    if (it != dmabuf_cache_.end()) {
        if (it->second.aligned_bytes >= align_page(desc.alloc_bytes)) {
            it->second.last_use_seq = ++use_seq_;
            ++stats_.dmabuf_cache_hits;
            *out_va = it->second.gpu_va + desc.byte_offset;
            return true;
        }
        // Size grew on a reused ID (should not happen if on_buffer_destroy fired):
        // flush any open recording stream AND drain before unmapping the old VA.
        if (flush_and_drain_all_locked() != 0) {
            return fail(EIO);
        }
        if (interop_.release_dmabuf) {
            if (interop_.release_dmabuf(dev_->raw(), it->second.gpu_va, it->second.handle) == 0) {
                ++stats_.dmabuf_evictions;
            } else {
                pending_releases_.emplace_back(it->second.gpu_va, it->second.handle);
            }
        }
        dmabuf_cache_.erase(it);
    }

    if (pending_releases_.size() >= 512u) {
        retry_pending_releases_locked();
        if (pending_releases_.size() >= 512u) {
            if (flush_and_drain_all_locked() != 0) {
                return fail(EIO);
            }
        }
    }
    if (!vk_cbs_.export_dmabuf) {
        return fail(ENOTSUP);
    }
    const uint64_t t_imp = timing_enabled_ ? now_ns() : 0u;
    errno = 0;
    const int fd = call_vulkan_locked(vk_cbs_.export_dmabuf, vk_cbs_.user_ctx, desc.buf_id);
    if (fd < 0) {
        const int exp_err = (fd < -1) ? -fd : (errno != 0 ? errno : EIO);
        if (exp_err == EMFILE || exp_err == ENFILE) {
            static std::atomic<bool> warned_fd{false};
            if (!warned_fd.exchange(true, std::memory_order_relaxed)) {
                std::fprintf(
                    stderr,
                    "[mlx-agx] DMA-BUF export hit FD limit (errno=%d %s); "
                    "solo ops fall back to Vulkan, collectives fail closed\n",
                    exp_err,
                    std::strerror(exp_err));
            }
        }
        if (timing_enabled_) dmabuf_import_ns_ += now_ns() - t_imp;
        return fail(exp_err);
    }
    const size_t aligned = align_page(desc.alloc_bytes);
    uint64_t va = 0;
    uint32_t handle = 0;
    // ba_import_dmabuf borrows fd and picks a free VA below USC; close fd immediately after.
    errno = 0;
    const int rc = interop_.import_dmabuf(dev_->raw(), fd, 0u, aligned, &va, &handle);
    const int imp_errno = errno;
    ::close(fd);
    if (timing_enabled_) {
        dmabuf_import_ns_ += now_ns() - t_imp;
    }
    if (rc != 0 || va == 0) {
        const int cause = (rc < -1) ? -rc : (imp_errno != 0 ? imp_errno : EIO);
        return fail(cause);
    }

    dmabuf_cache_.emplace(desc.buf_id, CachedDmaBuf{va, aligned, handle, ++use_seq_});
    ++stats_.dmabuf_imports;
    *out_va = va + desc.byte_offset;
    return true;
}

void AgxVulkanBridge::on_buffer_destroy(uint64_t buf_id)
{
    // Invoked while VulkanAllocator::mutex_ may be held. Record into the leaf
    // destroy_mu_ queue first, then opportunistically try_lock mutex_ (never
    // blocking, so lock inversion with export_dmabuf -> VulkanAllocator::mutex_
    // is impossible) to immediately unmap GEM handles when the bridge is idle (§12).
    if (buf_id == 0) {
        return;
    }
    {
        std::lock_guard<std::mutex> dlk(destroy_mu_);
        destroyed_ids_.push_back(buf_id);
        has_destroyed_ids_.store(true, std::memory_order_release);
    }
    if (vulkan_callback_depth != 0) {
        return; // Next resolve or drain processes the queued invalidation.
    }
    std::unique_lock<std::mutex> lk(mutex_, std::try_to_lock);
    if (lk.owns_lock() && !device_faulted_ && !any_stream_recording_locked() &&
        !ba_busy(dev_->raw())) {
        drain_destroyed_ids_locked();
    }
}

int AgxVulkanBridge::close_recording_span_locked(StreamState &st)
{
    if (!st.agx_recording) {
        return 0;
    }
    // Emit any deferred lookahead launch with full trailing barrier (every
    // stream's final launch keeps full barrier, matching ggml-agx policy).
    if (st.has_pending) {
        const uint64_t t_rec = timing_enabled_ ? now_ns() : 0u;
        const int rrc = ba_record_ex(
            dev_->raw(), &st.pending.kernel->kernel, &st.pending.args, /*keep_barrier=*/1);
        if (timing_enabled_) {
            record_ns_ += now_ns() - t_rec;
        }
        st.has_pending = false;
        st.dirty_writes.clear();
        st.active_reads.clear();
        if (rrc != 0) {
            st.agx_recording = false;
            st.open_count = 0u;
            return -1;
        }
        ++st.open_count;
        ++next_slot_;
    }
    if (st.open_count > 0u) {
        st.pending_spans.push_back(ba_span{
            st.open_first_slot,
            st.open_count,
            ba_stream_words(dev_->raw()),
        });
    }
    st.agx_recording = false;
    st.open_count = 0u;
    return 0;
}

int AgxVulkanBridge::flush_agx_batch_locked(StreamState &st, bool export_sync_fd, int *out_sync_fd)
{
    if (out_sync_fd) {
        *out_sync_fd = -1;
    }
    if (close_recording_span_locked(st) != 0) {
        close_fd_if_valid(st.pending_in_sync_fd);
        st.pending_spans.clear();
        st.pending_comm_waits = 0u;
        st.pending_comm_seq = 0u;
        return -1;
    }
    if (st.pending_spans.empty()) {
        return 0;
    }

    const unsigned limit = std::max(1u, ba_batch_limit(dev_->raw()));
    std::vector<struct ba_span> spans;
    spans.swap(st.pending_spans);
    st.pending_comm_waits = 0u;
    const uint64_t batch_comm_seq = st.pending_comm_seq;
    st.pending_comm_seq = 0u;

    int rc = 0;
    for (size_t off = 0; off < spans.size();) {
        const bool use_sync =
            (mode_ == MLX_AGX_MODE_DMABUF_SYNCFD && static_cast<bool>(interop_.submit_sync));
        // On kernels without per-command syncs (M1 Pro aurora), ba_queue_many_sync
        // refuses count > 1 whenever in_fd >= 0. Cap any submission carrying in_fd
        // to 1 span; subsequent spans in this loop submit with in_fd = -1 and stay
        // strictly ordered by cdm_barrier 0 on the queue. Export out_fd ONLY on
        // the final chunk (never on span 0 when more spans remain).
        const bool carries_in_fd = use_sync && (st.pending_in_sync_fd >= 0);
        const unsigned chunk_n = carries_in_fd
            ? 1u
            : static_cast<unsigned>(std::min<size_t>(limit, spans.size() - off));
        const bool is_last = (off + chunk_n == spans.size());
        const bool want_export = export_sync_fd && is_last;

        const uint64_t t_sub = timing_enabled_ ? now_ns() : 0u;
        if (use_sync) {
            const int in_fd = st.pending_in_sync_fd;
            st.pending_in_sync_fd = -1;
            if (in_fd >= 0) {
                ++stats_.sync_fd_imports;
            }
            int exported = -1;
            rc = interop_.submit_sync(
                dev_->raw(), &spans[off], chunk_n, in_fd, want_export ? &exported : nullptr);
            if (timing_enabled_) {
                submit_ns_ += now_ns() - t_sub;
            }
            if (rc == 0) {
                ++stats_.agx_submits;
                if (want_export && exported >= 0) {
                    ++stats_.sync_fd_exports;
                    if (out_sync_fd) {
                        *out_sync_fd = exported;
                    } else {
                        ::close(exported);
                    }
                }
            } else {
                st.submit_faulted = true;
                const int saved_err = errno;
                std::fprintf(
                    stderr,
                    "[mlx-agx] submit_sync failed: rc=%d errno=%d (%s) spans=%u first=%u count=%u words=%u in_fd=%d export=%d exported=%d\n",
                    rc,
                    saved_err,
                    std::strerror(saved_err),
                    chunk_n,
                    spans[off].first,
                    spans[off].count,
                    spans[off].words,
                    in_fd,
                    want_export ? 1 : 0,
                    exported);
                if (exported >= 0) {
                    ::close(exported);
                }
                close_fd_if_valid(st.pending_in_sync_fd);
                // ba_queue_many_sync can fail after submission (e.g. export error
                // or chunk 2 failure after chunk 1 succeeded): drain and never replay.
                if (comm_) {
                    comm_->abort_fault(saved_err > 0 ? saved_err : EIO);
                }
                if (ba_drain(dev_->raw()) == 0 && !ba_busy(dev_->raw())) {
                    ++stats_.agx_drains;
                    for (auto &[sid, other] : streams_) {
                        (void)sid;
                        other.agx_in_flight = false;
                    }
                    if (!any_stream_recording_locked()) {
                        next_slot_ = 0u;
                    }
                } else {
                    // Drain failed with a live fence: poison the bridge so slots
                    // and buffers still referenced by hardware are never reused (§8).
                    device_faulted_ = true;
                    st.agx_in_flight = true;
                }
                return rc;
            }
        } else {
            close_fd_if_valid(st.pending_in_sync_fd);
            rc = ba_queue_many(dev_->raw(), &spans[off], chunk_n);
            if (timing_enabled_) {
                submit_ns_ += now_ns() - t_sub;
            }
            if (rc == 0) {
                ++stats_.agx_submits;
            } else {
                const int saved_err = errno;
                st.submit_faulted = true;
                if (comm_) {
                    comm_->abort_fault(saved_err > 0 ? saved_err : EIO);
                }
                if (ba_drain(dev_->raw()) == 0 && !ba_busy(dev_->raw())) {
                    ++stats_.agx_drains;
                    for (auto &[sid, other] : streams_) {
                        (void)sid;
                        other.agx_in_flight = false;
                    }
                    if (!any_stream_recording_locked()) {
                        next_slot_ = 0u;
                    }
                } else {
                    device_faulted_ = true;
                    st.agx_in_flight = true;
                }
                return rc;
            }
        }
        off += chunk_n;
    }

    st.agx_in_flight = true;
    if (batch_comm_seq > comm_submitted_seq_) {
        comm_submitted_seq_ = batch_comm_seq;
    }
    return 0;
}

int AgxVulkanBridge::transition_vk_to_agx_locked(uint64_t stream_id, StreamState &st)
{
    if (st.submit_faulted) {
        return -1;
    }
    if (st.owner == StreamOwner::Agx) {
        return 0;
    }
    // Check Vulkan even when st.owner == StreamOwner::Idle: a fresh stream may
    // hold a pre-init Vulkan op or Event::wait queued before the bridge opened.
    const bool was_vk = (st.owner == StreamOwner::Vulkan);
    const uint64_t t_vk = timing_enabled_ ? now_ns() : 0u;
    if (mode_ == MLX_AGX_MODE_DMABUF_SYNCFD && vk_cbs_.vk_flush_export_sync_fd) {
        const int fd = call_vulkan_locked(vk_cbs_.vk_flush_export_sync_fd, vk_cbs_.user_ctx, stream_id);
        if (was_vk || fd != -2) {
            ++stats_.vk_to_agx_handoffs;
        }
        if (fd >= 0) {
            close_fd_if_valid(st.pending_in_sync_fd);
            st.pending_in_sync_fd = fd;
        } else if (fd == -2) {
            // Vulkan stream was synchronized and idle; no sync wait needed.
        } else if (vk_cbs_.vk_wait_stream_idle) {
            if (call_vulkan_locked(vk_cbs_.vk_wait_stream_idle, vk_cbs_.user_ctx, stream_id) != 0) {
                if (timing_enabled_) vk_handoff_ns_ += now_ns() - t_vk;
                return -1;
            }
        } else {
            if (timing_enabled_) vk_handoff_ns_ += now_ns() - t_vk;
            return -1;
        }
        if (timing_enabled_) {
            vk_handoff_ns_ += now_ns() - t_vk;
        }
    } else {
        // StagedUma mode: wait on first use (Idle) as well as Vulkan-owned
        // streams so pending Vulkan writes are host-visible before memcpy (C.10).
        if (vk_cbs_.vk_wait_stream_idle) {
            if (was_vk) {
                ++stats_.vk_to_agx_handoffs;
            }
            if (call_vulkan_locked(vk_cbs_.vk_wait_stream_idle, vk_cbs_.user_ctx, stream_id) != 0) {
                if (timing_enabled_) vk_handoff_ns_ += now_ns() - t_vk;
                return -1;
            }
        } else if (was_vk) {
            ++stats_.vk_to_agx_handoffs;
        }
        if (timing_enabled_) {
            vk_handoff_ns_ += now_ns() - t_vk;
        }
    }
    st.owner = StreamOwner::Agx;
    return 0;
}

int AgxVulkanBridge::transition_agx_to_vk_locked(uint64_t stream_id, StreamState &st)
{
    if (st.submit_faulted || (comm_ && comm_->has_fault())) {
        return -1;
    }
    const bool comm_needs_verify = comm_needs_verify_locked();
    if (st.owner != StreamOwner::Agx && !comm_needs_verify) {
        st.owner = StreamOwner::Vulkan;
        return 0;
    }

    const bool has_unsubmitted = st.agx_recording || !st.pending_spans.empty();
    const bool had_work = has_unsubmitted || st.agx_in_flight;
    if (had_work || comm_needs_verify) {
        ++stats_.agx_to_vk_handoffs;
        // Never hand off asynchronously via binary SYNC_FD while collective
        // work is unverified or faulted: a failed collective exits comm_wait
        // cleanly and signals the DRM fence while leaving output unwritten (§7).
        if (!comm_needs_verify &&
            mode_ == MLX_AGX_MODE_DMABUF_SYNCFD && vk_cbs_.vk_enqueue_wait_sync_fd &&
            has_unsubmitted) {
            int out_fd = -1;
            if (flush_agx_batch_locked(st, /*export_sync_fd=*/true, &out_fd) != 0) {
                return -1;
            }
            if (out_fd >= 0) {
                const uint64_t t_vk = timing_enabled_ ? now_ns() : 0u;
                const int wrc = call_vulkan_locked(vk_cbs_.vk_enqueue_wait_sync_fd, vk_cbs_.user_ctx, stream_id, out_fd);
                if (timing_enabled_) {
                    vk_handoff_ns_ += now_ns() - t_vk;
                }
                if (wrc != 0) {
                    // cb_vk_enqueue_wait_sync_fd takes ownership of out_fd and
                    // closes it on every error path; do not double-close here.
                    return -1;
                }
                st.owner = StreamOwner::Vulkan;
                return 0;
            }
        }
        // Fallback path (unverified/faulted collective, already submitted
        // without SYNC_FD, or StagedUma mode): drain AGX and verify comm
        // before letting Vulkan consumers or Event::signal proceed.
        if (st.agx_recording || !st.pending_spans.empty()) {
            if (flush_agx_batch_locked(st, /*export_sync_fd=*/false, nullptr) != 0) {
                return -1;
            }
        }
        const uint64_t t_dr = timing_enabled_ ? now_ns() : 0u;
        if (drain_gpu_locked() != 0 || ba_busy(dev_->raw())) {
            if (timing_enabled_) drain_ns_ += now_ns() - t_dr;
            device_faulted_ = true;
            return -1;
        }
        if (timing_enabled_) {
            drain_ns_ += now_ns() - t_dr;
        }
        ++stats_.agx_drains;
        for (auto &[sid, other] : streams_) {
            (void)sid;
            other.agx_in_flight = false;
        }
        if (!any_stream_recording_locked() && !ba_busy(dev_->raw())) {
            next_slot_ = 0u;
        }
        const uint64_t submitted_at_drain = comm_submitted_seq_;
        drain_destroyed_ids_locked();
        retry_pending_releases_locked();
        if (comm_) {
            if (comm_->check_after_drain() != 0) {
                close_fd_if_valid(st.pending_in_sync_fd);
                st.owner = StreamOwner::Vulkan;
                return -1;
            }
            if (submitted_at_drain > comm_verified_seq_) {
                comm_verified_seq_ = submitted_at_drain;
            }
        }
    }
    close_fd_if_valid(st.pending_in_sync_fd);
    st.owner = StreamOwner::Vulkan;
    return 0;
}

int AgxVulkanBridge::before_vulkan_op(uint64_t stream_id)
{
    std::lock_guard<std::mutex> lk(mutex_);
    if (device_faulted_) {
        return -1;
    }
    auto &st = streams_[stream_id];
    const int rc = transition_agx_to_vk_locked(stream_id, st);
    ++stats_.vk_fallbacks;
    return rc;
}

int AgxVulkanBridge::eval_qmm_staged_uma_locked(
    uint64_t stream_id, StreamState &st, const MlxAgxQmmDesc &desc)
{
    if (desc.x.is_device_local || desc.w.is_device_local || desc.scales.is_device_local ||
        desc.biases.is_device_local || desc.out.is_device_local) {
        return 0; // Cannot stage non-host-visible VRAM; fall back to Vulkan cleanly.
    }
    if (!desc.x.cpu_ptr || !desc.w.cpu_ptr || !desc.scales.cpu_ptr ||
        !desc.biases.cpu_ptr || !desc.out.cpu_ptr) {
        return 0;
    }

    const char *kname = (desc.bits == 8u) ? q8_kernel_for(desc.dtype) : q4_kernel_for(desc.dtype);
    if (!kname || !dev_->has_kernel(kname)) {
        return 0;
    }

    // Service pending destruction notifications before consulting staged_weight_cache_ (§5).
    drain_destroyed_ids_locked();

    if (transition_vk_to_agx_locked(stream_id, st) != 0) {
        return -1;
    }

    auto get_or_upload_weight = [&](const MlxAgxBufferDesc &b, AgxBuffer *tmp_out) -> uint64_t {
        if (b.is_immutable && b.buf_id != 0) {
            auto it = staged_weight_cache_.find(b.buf_id);
            if (it != staged_weight_cache_.end() && it->second.alloc_bytes == b.alloc_bytes) {
                const uint8_t *src_view =
                    static_cast<const uint8_t *>(b.cpu_ptr) + b.byte_offset;
                uint8_t *dst_view =
                    static_cast<uint8_t *>(it->second.buf.cpu) + b.byte_offset;
                if (std::memcmp(dst_view, src_view, b.view_bytes) == 0) {
                    ++stats_.staged_weight_hits;
                    return it->second.buf.gpu_va + b.byte_offset;
                }
                // Buffer handle was recycled or mutated in-place without an
                // intervening destroy callback: refresh the active view bytes (§5).
                std::memcpy(dst_view, src_view, b.view_bytes);
                ++stats_.staged_weight_uploads;
                return it->second.buf.gpu_va + b.byte_offset;
            }
            if (it != staged_weight_cache_.end()) {
                dev_->free(it->second.buf);
                staged_weight_cache_.erase(it);
            }
            AgxBuffer cached = dev_->alloc(b.alloc_bytes);
            std::memcpy(cached.cpu, b.cpu_ptr, b.alloc_bytes);
            const uint64_t va = cached.gpu_va + b.byte_offset;
            staged_weight_cache_.emplace(b.buf_id, CachedStagedBuf{cached, b.alloc_bytes});
            ++stats_.staged_weight_uploads;
            return va;
        }
        *tmp_out = dev_->alloc(b.view_bytes);
        std::memcpy(
            tmp_out->cpu,
            static_cast<const uint8_t *>(b.cpu_ptr) + b.byte_offset,
            b.view_bytes);
        return tmp_out->gpu_va;
    };

    AgxBuffer tmp_w{}, tmp_s{}, tmp_b{}, tmp_x{}, tmp_y{};
    auto cleanup = [&]() {
        (void)dev_->try_free(tmp_y);
        (void)dev_->try_free(tmp_x);
        (void)dev_->try_free(tmp_b);
        (void)dev_->try_free(tmp_s);
        (void)dev_->try_free(tmp_w);
    };

    try {
        const uint64_t w_va = get_or_upload_weight(desc.w, &tmp_w);
        const uint64_t s_va = get_or_upload_weight(desc.scales, &tmp_s);
        const uint64_t b_va = get_or_upload_weight(desc.biases, &tmp_b);

        tmp_x = dev_->alloc(desc.x.view_bytes);
        std::memcpy(
            tmp_x.cpu,
            static_cast<const uint8_t *>(desc.x.cpu_ptr) + desc.x.byte_offset,
            desc.x.view_bytes);
        tmp_y = dev_->alloc(desc.out.view_bytes);

        struct ba_args args{};
        args.buffers[0] = w_va;
        args.buffers[1] = tmp_x.gpu_va;
        args.buffers[2] = tmp_y.gpu_va;
        args.buffers[3] = s_va;
        args.buffers[4] = b_va;
        args.push[0] = desc.k;
        args.push[1] = desc.n;
        args.push[2] = desc.m;
        args.push[3] = 0u;
        args.groups[0] = (desc.n + 7u) / 8u;
        args.groups[1] = desc.m;
        args.groups[2] = 1u;

        dev_->dispatch_sync(kname, args);
        ++stats_.agx_submits;
        ++stats_.agx_drains;
        std::memcpy(
            static_cast<uint8_t *>(desc.out.cpu_ptr) + desc.out.byte_offset,
            tmp_y.cpu,
            desc.out.view_bytes);
        ++stats_.agx_qmm_dispatches;
        st.agx_in_flight = false;
        st.agx_recording = false;
        st.owner = StreamOwner::Idle;
    } catch (...) {
        cleanup();
        return -1;
    }
    cleanup();
    return 1;
}

int AgxVulkanBridge::try_eval_qmm(uint64_t stream_id, const MlxAgxQmmDesc &desc)
{
    std::lock_guard<std::mutex> lk(mutex_);
    if (device_faulted_) return -1;
    auto &st = streams_[stream_id];

    // Check shape/format eligibility BEFORE touching stream ownership so
    // unsupported ops incur zero Vulkan<->AGX handoff overhead!
    if ((desc.bits != 4u && desc.bits != 8u) || desc.group_size != 64u || !desc.transpose) {
        return 0;
    }
    const char *kname = (desc.bits == 8u) ? q8_kernel_for(desc.dtype) : q4_kernel_for(desc.dtype);
    if (!kname || !dev_->has_kernel(kname)) {
        return 0;
    }
    if (desc.m == 0u || desc.n == 0u || desc.k == 0u || (desc.k % 64u) != 0u) {
        return 0;
    }
    if (desc.m > chip_cfg_.tuning.qmm_decode_max_m) {
        return 0;
    }

    if (mode_ == MLX_AGX_MODE_STAGED_UMA) {
        return eval_qmm_staged_uma_locked(stream_id, st, desc);
    }

    // Zero-copy DMA-BUF + async SYNC_FD resident region path.
    uint64_t w_va = 0, x_va = 0, y_va = 0, s_va = 0, b_va = 0;
    if (!resolve_dmabuf_va_locked(desc.w, &w_va) ||
        !resolve_dmabuf_va_locked(desc.x, &x_va) ||
        !resolve_dmabuf_va_locked(desc.out, &y_va) ||
        !resolve_dmabuf_va_locked(desc.scales, &s_va) ||
        !resolve_dmabuf_va_locked(desc.biases, &b_va)) {
        return 0; // Export/import unavailable for one of the buffers; fall back to Vulkan.
    }
    if ((x_va & 15u) != 0u || (w_va & 7u) != 0u) {
        return 0; // uvec4/vec4 x[] and uvec2 w[] require 16B / 8B VA alignment.
    }

    struct ba_args args{};
    args.buffers[0] = w_va;
    args.buffers[1] = x_va;
    args.buffers[2] = y_va;
    args.buffers[3] = s_va;
    args.buffers[4] = b_va;
    args.push[0] = desc.k;
    args.push[1] = desc.n;
    args.push[2] = desc.m;
    args.push[3] = 0u;
    args.groups[0] = (desc.n + 7u) / 8u;
    args.groups[1] = desc.m;
    args.groups[2] = 1u;

    OpFootprint fp{};
    if (elide_barriers_) {
        fp.opaque = !(
            add_va_interval(fp.reads, w_va, desc.w.view_bytes) &&
            add_va_interval(fp.reads, x_va, desc.x.view_bytes) &&
            add_va_interval(fp.reads, s_va, desc.scales.view_bytes) &&
            add_va_interval(fp.reads, b_va, desc.biases.view_bytes) &&
            add_va_interval(fp.writes, y_va, desc.out.view_bytes));
    }

    if (record_on_stream_locked(stream_id, st, kname, args, std::move(fp)) != 0) {
        return -1;
    }
    ++stats_.agx_qmm_dispatches;
    if (desc.bits == 8u) ++q8_dispatches_;
    return 1;
}

int AgxVulkanBridge::try_eval_gather_qmm(uint64_t stream_id, const MlxAgxGatherQmmDesc &desc)
{
    std::lock_guard<std::mutex> lk(mutex_);
    if (device_faulted_) return -1;
    if (!desc.transpose || desc.bits != 4u || desc.group_size != 64u ||
        desc.m == 0u || desc.m > 4u || desc.n == 0u || desc.k == 0u ||
        (desc.k % 64u) != 0u || desc.num_experts == 0u || desc.num_batches == 0u ||
        desc.num_batches > 65535u) {
        return 0;
    }
    const uint64_t total_w_u2 =
        static_cast<uint64_t>(desc.num_experts) * desc.n * (desc.k >> 4);
    if (total_w_u2 >= 0xffffffffull) {
        return 0;
    }
    const char *kname = gather_q4_kernel_for(desc.dtype);
    uint32_t rows_per_wg = 8u;
    if (desc.k <= 256u && (desc.dtype == MLX_AGX_DTYPE_BF16 || desc.dtype == MLX_AGX_DTYPE_F16)) {
        const char *k256 = (desc.dtype == MLX_AGX_DTYPE_BF16)
                               ? "affine4_gather_qmv_bf16_k256"
                               : "affine4_gather_qmv_f16_k256";
        if (dev_->has_kernel(k256)) {
            kname = k256;
            rows_per_wg = 16u;
        }
    }
    if (!kname || !dev_->has_kernel(kname)) {
        return 0;
    }
    if (mode_ != MLX_AGX_MODE_DMABUF_SYNCFD) {
        return 0;
    }

    auto &st = streams_[stream_id];
    uint64_t x_va = 0, w_va = 0, s_va = 0, b_va = 0, lhs_va = 0, rhs_va = 0, y_va = 0;
    if (!resolve_dmabuf_va_locked(desc.x, &x_va) ||
        !resolve_dmabuf_va_locked(desc.w, &w_va) ||
        !resolve_dmabuf_va_locked(desc.scales, &s_va) ||
        !resolve_dmabuf_va_locked(desc.biases, &b_va) ||
        !resolve_dmabuf_va_locked(desc.lhs_idx, &lhs_va) ||
        !resolve_dmabuf_va_locked(desc.rhs_idx, &rhs_va) ||
        !resolve_dmabuf_va_locked(desc.out, &y_va)) {
        return 0;
    }
    if ((x_va & 15u) != 0u || (w_va & 7u) != 0u) {
        return 0; // uvec4/vec4 x[] and uvec2 w[] require 16B / 8B VA alignment.
    }

    struct ba_args args{};
    args.buffers[0] = w_va;
    args.buffers[1] = x_va;
    args.buffers[2] = y_va;
    args.buffers[3] = s_va;
    args.buffers[4] = b_va;
    args.buffers[5] = lhs_va;
    args.buffers[6] = rhs_va;
    args.push[0] = desc.k;
    args.push[1] = desc.n;
    args.push[2] = desc.m;
    args.push[3] = desc.lhs_is_broadcast ? 1u : 0u;
    args.groups[0] = (desc.n + rows_per_wg - 1u) / rows_per_wg;
    args.groups[1] = desc.m;
    args.groups[2] = desc.num_batches;

    OpFootprint fp{};
    if (elide_barriers_) {
        fp.opaque = !(
            add_va_interval(fp.reads, w_va, desc.w.view_bytes) &&
            add_va_interval(fp.reads, x_va, desc.x.view_bytes) &&
            add_va_interval(fp.reads, s_va, desc.scales.view_bytes) &&
            add_va_interval(fp.reads, b_va, desc.biases.view_bytes) &&
            add_va_interval(fp.reads, lhs_va, desc.lhs_idx.view_bytes) &&
            add_va_interval(fp.reads, rhs_va, desc.rhs_idx.view_bytes) &&
            add_va_interval(fp.writes, y_va, desc.out.view_bytes));
    }
    if (record_on_stream_locked(stream_id, st, kname, args, std::move(fp)) != 0) {
        return -1;
    }
    ++stats_.agx_qmm_dispatches;
    ++gather_qmm_dispatches_;
    return 1;
}

int AgxVulkanBridge::record_on_stream_locked(
    uint64_t stream_id,
    StreamState &st,
    const char *kname,
    const struct ba_args &args,
    OpFootprint fp)
{
    if (device_faulted_) {
        return -1;
    }
    if (transition_vk_to_agx_locked(stream_id, st) != 0) {
        return -1;
    }
    // agx-runtime has a single device-wide recording cursor; close any other
    // stream's open span (including its deferred lookahead step) before
    // checking slots or calling ba_begin on this stream.
    if (!st.agx_recording) {
        if (close_all_recording_spans_locked(stream_id) != 0) {
            return -1;
        }
    }
    // Zero-cost slot reset when the GPU queue is already idle and no stream is open.
    maybe_reset_idle_slots_locked();

    const unsigned slots_needed = 1u + (st.has_pending ? 1u : 0u);
    if (next_slot_ + slots_needed > slot_capacity_) {
        if (flush_and_drain_all_locked() != 0) {
            return -1;
        }
    }
    if (!st.agx_recording) {
        st.open_first_slot = next_slot_;
        st.open_count = 0u;
        if (ba_begin(dev_->raw(), st.open_first_slot) != 0) {
            return -1;
        }
        st.agx_recording = true;
    }
    const LoadedKernel &k = dev_->kernel(kname);

    if (!elide_barriers_) {
        const uint64_t t_rec = timing_enabled_ ? now_ns() : 0u;
        const int rrc = ba_record_ex(dev_->raw(), &k.kernel, &args, /*keep_barrier=*/1);
        if (timing_enabled_) {
            record_ns_ += now_ns() - t_rec;
        }
        if (rrc != 0) {
            return -1;
        }
        ++st.open_count;
        ++next_slot_;
    } else if (!st.has_pending) {
        st.pending = PendingStep{&k, args, std::move(fp)};
        st.has_pending = true;
        st.dirty_writes = st.pending.fp.opaque ? std::vector<VaInterval>{} : st.pending.fp.writes;
        st.active_reads = st.pending.fp.opaque ? std::vector<VaInterval>{} : st.pending.fp.reads;
    } else {
        constexpr size_t kMaxActive = 64u;
        const bool hazard =
            st.pending.fp.opaque || fp.opaque ||
            st.dirty_writes.size() + fp.writes.size() > kMaxActive ||
            st.active_reads.size() + fp.reads.size() > kMaxActive ||
            intervals_overlap(fp.reads, st.dirty_writes) ||   // RAW
            intervals_overlap(fp.writes, st.active_reads) ||  // WAR
            intervals_overlap(fp.writes, st.dirty_writes);    // WAW
        const int keep_barrier = hazard ? 1 : 0;
        const uint64_t t_rec = timing_enabled_ ? now_ns() : 0u;
        const int rrc = ba_record_ex(
            dev_->raw(), &st.pending.kernel->kernel, &st.pending.args, keep_barrier);
        if (timing_enabled_) {
            record_ns_ += now_ns() - t_rec;
        }
        if (rrc != 0) {
            return -1;
        }
        ++st.open_count;
        ++next_slot_;
        if (keep_barrier == 0) {
            ++stats_.barriers_elided;
            st.dirty_writes.insert(st.dirty_writes.end(), fp.writes.begin(), fp.writes.end());
            st.active_reads.insert(st.active_reads.end(), fp.reads.begin(), fp.reads.end());
        } else {
            st.dirty_writes = fp.opaque ? std::vector<VaInterval>{} : fp.writes;
            st.active_reads = fp.opaque ? std::vector<VaInterval>{} : fp.reads;
        }
        st.pending = PendingStep{&k, args, std::move(fp)};
    }

    const unsigned total_open = st.open_count + (st.has_pending ? 1u : 0u);
    if (chip_cfg_.tuning.work_budget > 0u && total_open >= chip_cfg_.tuning.work_budget) {
        if (flush_agx_batch_locked(st, /*export_sync_fd=*/false, nullptr) != 0) {
            return -1;
        }
    }
    return 0;
}

int AgxVulkanBridge::submit_control_batch_locked(
    StreamState &st, const std::vector<AgxDevice::Dispatch> &dispatches, bool cut_now)
{
    if (device_faulted_) {
        return -1;
    }
    if (dispatches.empty()) {
        return 0;
    }
    const unsigned n = static_cast<unsigned>(dispatches.size());
    if (n > slot_capacity_) {
        return -1;
    }
    uint32_t new_comm_waits = 0u;
    for (const auto &d : dispatches) {
        if (d.kernel_name == "comm_wait") {
            ++new_comm_waits;
        }
    }
    // Never place more than one cross-Mac GPU wait inside a single submission.
    if (new_comm_waits > 1u) {
        return -1;
    }
    // Flush any other stream's deferred spans first so earlier collectives'
    // [comm_wait, comm_add|copy_peer] enter the single AGX hardware FIFO
    // strictly before this stream's next [comm_copy, comm_mark] (§4).
    if (flush_other_streams_locked(&st) != 0) {
        return -1;
    }
    // Close every open compute span (including any other stream's cursor)
    // before calling ba_begin_control on the shared runtime cursor.
    if (close_all_recording_spans_locked() != 0) {
        return -1;
    }
    if (new_comm_waits > 0u && st.pending_comm_waits > 0u) {
        if (flush_agx_batch_locked(st, /*export_sync_fd=*/false, nullptr) != 0) {
            return -1;
        }
    }
    maybe_reset_idle_slots_locked();
    if (next_slot_ + n > slot_capacity_) {
        if (flush_and_drain_all_locked() != 0) {
            return -1;
        }
    }
    const unsigned limit = std::max(1u, ba_batch_limit(dev_->raw()));
    if (st.pending_spans.size() >= limit) {
        if (flush_agx_batch_locked(st, /*export_sync_fd=*/false, nullptr) != 0) {
            return -1;
        }
    }
    const unsigned first = next_slot_;
    if (ba_begin_control(dev_->raw(), first) != 0) {
        return -1;
    }
    for (const auto &d : dispatches) {
        const LoadedKernel &k = dev_->kernel(d.kernel_name);
        if (ba_record_ex(dev_->raw(), &k.kernel, &d.args, /*keep_barrier=*/1) != 0) {
            return -1;
        }
    }
    st.pending_spans.push_back(ba_span{first, n, ba_stream_words(dev_->raw())});
    st.pending_comm_waits += new_comm_waits;
    next_slot_ = first + n;
    // Arm verification AFTER any capacity flush/drain above so newly recorded
    // collective control work is never cleared by a prior drain (B.6).
    if (comm_) {
        ++comm_enqueued_seq_;
        st.pending_comm_seq = comm_enqueued_seq_;
    }

    if (cut_now || !defer_comm_ || st.pending_spans.size() >= limit) {
        return flush_agx_batch_locked(st, /*export_sync_fd=*/false, nullptr);
    }
    return 0;
}

int AgxVulkanBridge::try_eval_rmsnorm(uint64_t stream_id, const MlxAgxRmsNormDesc &desc)
{
    std::lock_guard<std::mutex> lk(mutex_);
    if (device_faulted_) return -1;
    auto &st = streams_[stream_id];
    if (st.owner == StreamOwner::Vulkan) {
        return 0; // Helper layer op: stay on Vulkan during prefill/fallback spans.
    }
    const char *kname = rmsnorm_kernel_for(desc.dtype);
    if (!kname || !dev_->has_kernel(kname) || desc.num_rows == 0u || desc.dim == 0u) {
        return 0;
    }
    uint32_t eps_bits = 0;
    std::memcpy(&eps_bits, &desc.eps, 4);

    if (mode_ == MLX_AGX_MODE_DMABUF_SYNCFD) {
        uint64_t x_va = 0, w_va = 0, y_va = 0;
        if (!resolve_dmabuf_va_locked(desc.x, &x_va) ||
            !resolve_dmabuf_va_locked(desc.out, &y_va)) {
            return 0;
        }
        if (desc.has_weight) {
            if (!resolve_dmabuf_va_locked(desc.weight, &w_va)) return 0;
        } else {
            w_va = x_va; // valid dummy binding (never dereferenced when has_weight==0)
        }
        const uint32_t x_stride = (desc.x_row_stride != 0u) ? desc.x_row_stride : desc.dim;
        struct ba_args args{};
        args.buffers[0] = x_va;
        args.buffers[1] = w_va;
        args.buffers[2] = y_va;
        args.push[0] = desc.num_rows;
        args.push[1] = desc.dim;
        args.push[2] = eps_bits;
        args.push[3] = static_cast<uint32_t>(desc.has_weight);
        args.push[4] = x_stride;
        args.groups[0] = desc.num_rows;
        args.groups[1] = 1u;
        args.groups[2] = 1u;
        OpFootprint fp{};
        if (elide_barriers_) {
            bool ok = add_va_interval(fp.reads, x_va, desc.x.view_bytes) &&
                      add_va_interval(fp.writes, y_va, desc.out.view_bytes);
            if (ok && desc.has_weight) {
                ok = add_va_interval(fp.reads, w_va, desc.weight.view_bytes);
            }
            fp.opaque = !ok;
        }
        const bool align8 = ((x_va & 7u) == 0u) && ((y_va & 7u) == 0u) &&
                            (desc.has_weight == 0 || (w_va & 7u) == 0u) &&
                            ((x_stride & 3u) == 0u) && (desc.has_weight != 2);
        const char *used_k = kname;
        if (align8 && (desc.dtype == MLX_AGX_DTYPE_BF16 || desc.dtype == MLX_AGX_DTYPE_F16)) {
            if (desc.dim == 128u) {
                const char *kd = (desc.dtype == MLX_AGX_DTYPE_BF16)
                                     ? "rms_norm_d128_bf16" : "rms_norm_d128_f16";
                if (dev_->has_kernel(kd)) used_k = kd;
            } else if ((desc.dim & 3u) == 0u) {
                const char *kv = (desc.dtype == MLX_AGX_DTYPE_BF16)
                                     ? "rms_norm_vec4_bf16" : "rms_norm_vec4_f16";
                if (dev_->has_kernel(kv)) used_k = kv;
            }
        }
        if (record_on_stream_locked(stream_id, st, used_k, args, std::move(fp)) != 0) return -1;
        ++stats_.agx_layer_op_dispatches;
        return 1;
    }

    // StagedUma path
    if (desc.x.is_device_local || !desc.x.cpu_ptr || desc.out.is_device_local || !desc.out.cpu_ptr) {
        return 0;
    }
    if (desc.has_weight && (desc.weight.is_device_local || !desc.weight.cpu_ptr)) {
        return 0;
    }
    if (transition_vk_to_agx_locked(stream_id, st) != 0) return -1;
    AgxBuffer bx = dev_->alloc(desc.x.view_bytes);
    AgxBuffer by = dev_->alloc(desc.out.view_bytes);
    AgxBuffer bw{};
    auto cleanup = [&]() { (void)dev_->try_free(bw); (void)dev_->try_free(by); (void)dev_->try_free(bx); };
    try {
        std::memcpy(bx.cpu, static_cast<const uint8_t *>(desc.x.cpu_ptr) + desc.x.byte_offset, desc.x.view_bytes);
        uint64_t w_va = bx.gpu_va;
        if (desc.has_weight) {
            bw = dev_->alloc(desc.weight.view_bytes);
            std::memcpy(bw.cpu, static_cast<const uint8_t *>(desc.weight.cpu_ptr) + desc.weight.byte_offset, desc.weight.view_bytes);
            w_va = bw.gpu_va;
        }
        struct ba_args args{};
        args.buffers[0] = bx.gpu_va; args.buffers[1] = w_va; args.buffers[2] = by.gpu_va;
        args.push[0] = desc.num_rows; args.push[1] = desc.dim; args.push[2] = eps_bits;
        args.push[3] = static_cast<uint32_t>(desc.has_weight);
        args.push[4] = (desc.x_row_stride != 0u) ? desc.x_row_stride : desc.dim;
        args.groups[0] = desc.num_rows; args.groups[1] = 1u; args.groups[2] = 1u;
        dev_->dispatch_sync(kname, args);
        ++stats_.agx_submits; ++stats_.agx_drains; ++stats_.agx_layer_op_dispatches;
        std::memcpy(static_cast<uint8_t *>(desc.out.cpu_ptr) + desc.out.byte_offset, by.cpu, desc.out.view_bytes);
        st.agx_in_flight = false; st.agx_recording = false; st.owner = StreamOwner::Idle;
    } catch (...) { cleanup(); return -1; }
    cleanup();
    return 1;
}

int AgxVulkanBridge::try_eval_elemwise(uint64_t stream_id, const MlxAgxElemwiseDesc &desc)
{
    std::lock_guard<std::mutex> lk(mutex_);
    if (device_faulted_) return -1;
    auto &st = streams_[stream_id];
    if (st.owner == StreamOwner::Vulkan) {
        return 0; // Helper layer op: stay on Vulkan during prefill/fallback spans.
    }
    const char *kname = elemwise_kernel_for(desc.dtype);
    if (!kname || !dev_->has_kernel(kname) || desc.count == 0u ||
        desc.op < MLX_AGX_ELEM_ADD || desc.op > MLX_AGX_ELEM_DIV) {
        return 0;
    }
    const bool binary = (desc.op <= MLX_AGX_ELEM_SWIGLU || desc.op == MLX_AGX_ELEM_DIV);
    if (desc.a_mode > MLX_AGX_BCAST_TILE || desc.b_mode > MLX_AGX_BCAST_TILE) {
        return 0;
    }
    if ((desc.a_mode >= MLX_AGX_BCAST_REPEAT || desc.b_mode >= MLX_AGX_BCAST_REPEAT) &&
        desc.inner_dim == 0u) {
        return 0;
    }

    if (mode_ == MLX_AGX_MODE_DMABUF_SYNCFD) {
        uint64_t a_va = 0, b_va = 0, y_va = 0;
        if (!resolve_dmabuf_va_locked(desc.a, &a_va) ||
            !resolve_dmabuf_va_locked(desc.out, &y_va)) {
            return 0;
        }
        if (binary) {
            if (!resolve_dmabuf_va_locked(desc.b, &b_va)) return 0;
        } else {
            b_va = a_va;
        }
        struct ba_args args{};
        args.buffers[0] = a_va;
        args.buffers[1] = b_va;
        args.buffers[2] = y_va;
        args.push[0] = desc.count;
        args.push[1] = static_cast<uint32_t>(desc.op);
        args.push[2] = desc.a_mode;
        args.push[3] = desc.b_mode;
        args.push[4] = desc.inner_dim;
        args.groups[0] = (desc.count + 63u) / 64u;
        args.groups[1] = 1u;
        args.groups[2] = 1u;
        OpFootprint fp{};
        if (elide_barriers_) {
            bool ok = add_va_interval(fp.reads, a_va, desc.a.view_bytes) &&
                      add_va_interval(fp.writes, y_va, desc.out.view_bytes);
            if (ok && binary) {
                ok = add_va_interval(fp.reads, b_va, desc.b.view_bytes);
            }
            fp.opaque = !ok;
        }
        const bool no_bcast = (desc.a_mode == MLX_AGX_BCAST_NONE && desc.b_mode == MLX_AGX_BCAST_NONE);
        const bool align8 = no_bcast && ((a_va & 7u) == 0u) && ((y_va & 7u) == 0u) &&
                            (!binary || (b_va & 7u) == 0u);
        const char *used_k = kname;
        if (align8 && ((desc.count & 3u) == 0u) &&
            (desc.dtype == MLX_AGX_DTYPE_BF16 || desc.dtype == MLX_AGX_DTYPE_F16)) {
            const char *kv = (desc.dtype == MLX_AGX_DTYPE_BF16)
                                 ? "elemwise_vec4_bf16" : "elemwise_vec4_f16";
            if (dev_->has_kernel(kv)) {
                used_k = kv;
                args.groups[0] = ((desc.count >> 2) + 63u) / 64u;
            }
        }
        if (record_on_stream_locked(stream_id, st, used_k, args, std::move(fp)) != 0) return -1;
        ++stats_.agx_layer_op_dispatches;
        return 1;
    }

    if (desc.a.is_device_local || !desc.a.cpu_ptr || desc.out.is_device_local || !desc.out.cpu_ptr) return 0;
    if (binary && (desc.b.is_device_local || !desc.b.cpu_ptr)) return 0;
    if (transition_vk_to_agx_locked(stream_id, st) != 0) return -1;
    AgxBuffer ba = dev_->alloc(desc.a.view_bytes);
    AgxBuffer by = dev_->alloc(desc.out.view_bytes);
    AgxBuffer bb{};
    auto cleanup = [&]() { (void)dev_->try_free(bb); (void)dev_->try_free(by); (void)dev_->try_free(ba); };
    try {
        std::memcpy(ba.cpu, static_cast<const uint8_t *>(desc.a.cpu_ptr) + desc.a.byte_offset, desc.a.view_bytes);
        uint64_t b_va = ba.gpu_va;
        if (binary) {
            bb = dev_->alloc(desc.b.view_bytes);
            std::memcpy(bb.cpu, static_cast<const uint8_t *>(desc.b.cpu_ptr) + desc.b.byte_offset, desc.b.view_bytes);
            b_va = bb.gpu_va;
        }
        struct ba_args args{};
        args.buffers[0] = ba.gpu_va; args.buffers[1] = b_va; args.buffers[2] = by.gpu_va;
        args.push[0] = desc.count; args.push[1] = static_cast<uint32_t>(desc.op);
        args.push[2] = desc.a_mode; args.push[3] = desc.b_mode; args.push[4] = desc.inner_dim;
        args.groups[0] = (desc.count + 63u) / 64u; args.groups[1] = 1u; args.groups[2] = 1u;
        dev_->dispatch_sync(kname, args);
        ++stats_.agx_submits; ++stats_.agx_drains; ++stats_.agx_layer_op_dispatches;
        std::memcpy(static_cast<uint8_t *>(desc.out.cpu_ptr) + desc.out.byte_offset, by.cpu, desc.out.view_bytes);
        st.agx_in_flight = false; st.agx_recording = false; st.owner = StreamOwner::Idle;
    } catch (...) { cleanup(); return -1; }
    cleanup();
    return 1;
}

int AgxVulkanBridge::try_eval_rope(uint64_t stream_id, const MlxAgxRopeDesc &desc)
{
    std::lock_guard<std::mutex> lk(mutex_);
    if (device_faulted_) return -1;
    auto &st = streams_[stream_id];
    const char *kname = rope_kernel_for(desc.dtype);
    if (!kname || !dev_->has_kernel(kname) || desc.batch_heads == 0u || desc.seq_len == 0u ||
        desc.head_dim == 0u || (desc.head_dim & 1u) != 0u || desc.rope_dims == 0u ||
        (desc.rope_dims & 1u) != 0u || desc.rope_dims > desc.head_dim || desc.base <= 0.0f) {
        return 0;
    }
    const float inv_log2_base = -2.0f / static_cast<float>(desc.rope_dims) * std::log2(desc.base);
    uint32_t inv_bits = 0, scale_bits = 0;
    std::memcpy(&inv_bits, &inv_log2_base, 4);
    std::memcpy(&scale_bits, &desc.scale, 4);

    if (mode_ == MLX_AGX_MODE_DMABUF_SYNCFD) {
        uint64_t x_va = 0, y_va = 0;
        if (!resolve_dmabuf_va_locked(desc.x, &x_va) ||
            !resolve_dmabuf_va_locked(desc.out, &y_va)) {
            return 0;
        }
        struct ba_args args{};
        args.buffers[0] = x_va;
        args.buffers[1] = y_va;
        args.push[0] = desc.batch_heads;
        args.push[1] = desc.seq_len;
        args.push[2] = desc.head_dim;
        args.push[3] = desc.rope_dims;
        args.push[4] = desc.offset;
        args.push[5] = desc.traditional ? 1u : 0u;
        args.push[6] = inv_bits;
        args.push[7] = scale_bits;
        args.groups[0] = (desc.head_dim / 2u + 63u) / 64u;
        args.groups[1] = desc.seq_len;
        args.groups[2] = desc.batch_heads;
        OpFootprint fp{};
        if (elide_barriers_) {
            fp.opaque = !(
                add_va_interval(fp.reads, x_va, desc.x.view_bytes) &&
                add_va_interval(fp.writes, y_va, desc.out.view_bytes));
        }
        if (record_on_stream_locked(stream_id, st, kname, args, std::move(fp)) != 0) return -1;
        ++stats_.agx_layer_op_dispatches;
        return 1;
    }

    if (desc.x.is_device_local || !desc.x.cpu_ptr || desc.out.is_device_local || !desc.out.cpu_ptr) return 0;
    if (transition_vk_to_agx_locked(stream_id, st) != 0) return -1;
    AgxBuffer bx = dev_->alloc(desc.x.view_bytes);
    AgxBuffer by = dev_->alloc(desc.out.view_bytes);
    auto cleanup = [&]() { (void)dev_->try_free(by); (void)dev_->try_free(bx); };
    try {
        std::memcpy(bx.cpu, static_cast<const uint8_t *>(desc.x.cpu_ptr) + desc.x.byte_offset, desc.x.view_bytes);
        struct ba_args args{};
        args.buffers[0] = bx.gpu_va; args.buffers[1] = by.gpu_va;
        args.push[0] = desc.batch_heads; args.push[1] = desc.seq_len;
        args.push[2] = desc.head_dim; args.push[3] = desc.rope_dims;
        args.push[4] = desc.offset; args.push[5] = desc.traditional ? 1u : 0u;
        args.push[6] = inv_bits; args.push[7] = scale_bits;
        args.groups[0] = (desc.head_dim / 2u + 63u) / 64u; args.groups[1] = desc.seq_len; args.groups[2] = desc.batch_heads;
        dev_->dispatch_sync(kname, args);
        ++stats_.agx_submits; ++stats_.agx_drains; ++stats_.agx_layer_op_dispatches;
        std::memcpy(static_cast<uint8_t *>(desc.out.cpu_ptr) + desc.out.byte_offset, by.cpu, desc.out.view_bytes);
        st.agx_in_flight = false; st.agx_recording = false; st.owner = StreamOwner::Idle;
    } catch (...) { cleanup(); return -1; }
    cleanup();
    return 1;
}

int AgxVulkanBridge::try_eval_sdpa_decode(uint64_t stream_id, const MlxAgxSdpaDesc &desc)
{
    std::lock_guard<std::mutex> lk(mutex_);
    if (device_faulted_) return -1;
    auto &st = streams_[stream_id];
    if (desc.batch == 0u || desc.n_q_heads == 0u || desc.n_kv_heads == 0u ||
        (desc.n_q_heads % desc.n_kv_heads) != 0u || desc.kv_len == 0u || desc.kv_stride < desc.kv_len) {
        return 0;
    }
    const uint32_t gqa_ratio = desc.n_q_heads / desc.n_kv_heads;
    const bool use_split = ((desc.head_dim == 128u || desc.head_dim == 256u) && desc.kv_len >= 192u &&
                            sdpa_kernel_for(desc.dtype, desc.head_dim, true, false) != nullptr &&
                            sdpa_kernel_for(desc.dtype, desc.head_dim, false, true) != nullptr);
    const char *k_single = sdpa_kernel_for(desc.dtype, desc.head_dim, false, false);
    const char *k_p1 = use_split ? sdpa_kernel_for(desc.dtype, desc.head_dim, true, false) : nullptr;
    const char *k_p1_gqa4 = (use_split && desc.head_dim == 128u) ? sdpa_gqa4_kernel_for(desc.dtype) : nullptr;
    const char *k_merge = use_split ? sdpa_kernel_for(desc.dtype, desc.head_dim, false, true) : nullptr;
    if (use_split) {
        if (!dev_->has_kernel(k_p1) || !dev_->has_kernel(k_merge)) return 0;
    } else {
        if (!k_single || !dev_->has_kernel(k_single)) return 0;
    }
    const bool can_gqa4 = use_split && desc.head_dim == 128u && ((gqa_ratio % 4u) == 0u) &&
                          k_p1_gqa4 != nullptr && dev_->has_kernel(k_p1_gqa4) &&
                          !env_disable_sdpa_gqa4();

    uint32_t scale_bits = 0;
    std::memcpy(&scale_bits, &desc.scale, 4);
    const uint32_t total_q = desc.batch * desc.n_q_heads;
    const uint32_t max_splits = can_gqa4 ? 64u : 16u;
    const uint32_t n_splits = use_split ? std::min<uint32_t>(max_splits, (desc.kv_len + 63u) / 64u) : 1u;

    auto ensure_split_scratch = [&]() -> bool {
        if (!use_split) return true;
        // Pre-allocate for the maximum split count (64) so growing kv_len from
        // 192 -> 128k never triggers mid-decode scratch reallocation. If total_q
        // ever exceeds the existing allocation, flush and drain every open batch
        // BEFORE freeing the old scratch VA.
        constexpr uint32_t kMaxSplits = 64u;
        const size_t need_out = static_cast<size_t>(total_q) * kMaxSplits * desc.head_dim * sizeof(float);
        const size_t need_ml = static_cast<size_t>(total_q) * kMaxSplits * 2u * sizeof(float);
        if (sdpa_scratch_out_.bytes < need_out || sdpa_scratch_ml_.bytes < need_ml) {
            // Only flush+drain if we are freeing an existing scratch buffer that
            // an open/in-flight batch may still reference; initial allocation adds
            // a brand-new VA without disturbing any recorded commands.
            const bool need_free =
                (sdpa_scratch_out_.bytes > 0 && sdpa_scratch_out_.bytes < need_out) ||
                (sdpa_scratch_ml_.bytes > 0 && sdpa_scratch_ml_.bytes < need_ml);
            if (need_free && flush_and_drain_all_locked() != 0) {
                return false;
            }
            if (sdpa_scratch_out_.bytes < need_out) {
                if (sdpa_scratch_out_.bytes > 0) dev_->free(sdpa_scratch_out_);
                sdpa_scratch_out_ = dev_->alloc(need_out);
            }
            if (sdpa_scratch_ml_.bytes < need_ml) {
                if (sdpa_scratch_ml_.bytes > 0) dev_->free(sdpa_scratch_ml_);
                sdpa_scratch_ml_ = dev_->alloc(need_ml);
            }
        }
        return sdpa_scratch_out_.gpu_va != 0 && sdpa_scratch_ml_.gpu_va != 0;
    };

    if (mode_ == MLX_AGX_MODE_DMABUF_SYNCFD) {
        uint64_t q_va = 0, k_va = 0, v_va = 0, o_va = 0;
        if (!resolve_dmabuf_va_locked(desc.q, &q_va) ||
            !resolve_dmabuf_va_locked(desc.k, &k_va) ||
            !resolve_dmabuf_va_locked(desc.v, &v_va) ||
            !resolve_dmabuf_va_locked(desc.out, &o_va)) {
            return 0;
        }
        if (!ensure_split_scratch()) return -1;
        if (use_split) {
            const bool use_gqa4 = can_gqa4 &&
                                  ((q_va & 7u) == 0u) && ((k_va & 7u) == 0u) && ((v_va & 7u) == 0u);
            const uint32_t eff_splits =
                use_gqa4 ? n_splits : std::min<uint32_t>(16u, (desc.kv_len + 63u) / 64u);
            struct ba_args a1{};
            a1.buffers[0] = q_va; a1.buffers[1] = k_va; a1.buffers[2] = v_va;
            a1.buffers[3] = sdpa_scratch_out_.gpu_va; a1.buffers[4] = sdpa_scratch_ml_.gpu_va;
            a1.push[0] = desc.batch; a1.push[1] = desc.n_q_heads; a1.push[2] = desc.n_kv_heads;
            a1.push[3] = desc.kv_len; a1.push[4] = desc.kv_stride; a1.push[5] = scale_bits;
            a1.push[6] = eff_splits; a1.push[7] = 0u;
            a1.groups[0] = use_gqa4 ? (total_q / 4u) : total_q;
            a1.groups[1] = use_gqa4 ? ((eff_splits + 3u) / 4u) : eff_splits;
            a1.groups[2] = 1u;
            OpFootprint fp1{};
            if (elide_barriers_) {
                fp1.opaque = !(
                    add_va_interval(fp1.reads, q_va, desc.q.view_bytes) &&
                    add_va_interval(fp1.reads, k_va, desc.k.view_bytes) &&
                    add_va_interval(fp1.reads, v_va, desc.v.view_bytes) &&
                    add_va_interval(fp1.writes, sdpa_scratch_out_.gpu_va, sdpa_scratch_out_.bytes) &&
                    add_va_interval(fp1.writes, sdpa_scratch_ml_.gpu_va, sdpa_scratch_ml_.bytes));
            }
            if (record_on_stream_locked(stream_id, st, use_gqa4 ? k_p1_gqa4 : k_p1, a1, std::move(fp1)) != 0) return -1;

            struct ba_args a2{};
            a2.buffers[0] = sdpa_scratch_out_.gpu_va; a2.buffers[1] = sdpa_scratch_ml_.gpu_va; a2.buffers[2] = o_va;
            a2.push[0] = total_q; a2.push[1] = eff_splits;
            a2.groups[0] = total_q; a2.groups[1] = 1u; a2.groups[2] = 1u;
            OpFootprint fp2{};
            if (elide_barriers_) {
                fp2.opaque = !(
                    add_va_interval(fp2.reads, sdpa_scratch_out_.gpu_va, sdpa_scratch_out_.bytes) &&
                    add_va_interval(fp2.reads, sdpa_scratch_ml_.gpu_va, sdpa_scratch_ml_.bytes) &&
                    add_va_interval(fp2.writes, o_va, desc.out.view_bytes));
            }
            if (record_on_stream_locked(stream_id, st, k_merge, a2, std::move(fp2)) != 0) return -1;
            stats_.agx_layer_op_dispatches += 2;
            if (use_gqa4) {
                ++sdpa_gqa4_dispatches_;
            } else {
                ++sdpa_split_dispatches_;
            }
        } else {
            struct ba_args a{};
            a.buffers[0] = q_va; a.buffers[1] = k_va; a.buffers[2] = v_va; a.buffers[3] = o_va;
            a.push[0] = desc.batch; a.push[1] = desc.n_q_heads; a.push[2] = desc.n_kv_heads;
            a.push[3] = desc.kv_len; a.push[4] = desc.kv_stride; a.push[5] = scale_bits;
            a.push[6] = 1u; a.push[7] = 0u;
            a.groups[0] = total_q; a.groups[1] = 1u; a.groups[2] = 1u;
            if (record_on_stream_locked(stream_id, st, k_single, a) != 0) return -1;
            ++stats_.agx_layer_op_dispatches;
        }
        return 1;
    }

    // StagedUma path
    if (desc.q.is_device_local || !desc.q.cpu_ptr || desc.k.is_device_local || !desc.k.cpu_ptr ||
        desc.v.is_device_local || !desc.v.cpu_ptr || desc.out.is_device_local || !desc.out.cpu_ptr) {
        return 0;
    }
    if (transition_vk_to_agx_locked(stream_id, st) != 0) return -1;
    if (!ensure_split_scratch()) return -1;
    AgxBuffer bq = dev_->alloc(desc.q.view_bytes);
    AgxBuffer bk = dev_->alloc(desc.k.view_bytes);
    AgxBuffer bv = dev_->alloc(desc.v.view_bytes);
    AgxBuffer bo = dev_->alloc(desc.out.view_bytes);
    auto cleanup = [&]() { (void)dev_->try_free(bo); (void)dev_->try_free(bv); (void)dev_->try_free(bk); (void)dev_->try_free(bq); };
    try {
        std::memcpy(bq.cpu, static_cast<const uint8_t *>(desc.q.cpu_ptr) + desc.q.byte_offset, desc.q.view_bytes);
        std::memcpy(bk.cpu, static_cast<const uint8_t *>(desc.k.cpu_ptr) + desc.k.byte_offset, desc.k.view_bytes);
        std::memcpy(bv.cpu, static_cast<const uint8_t *>(desc.v.cpu_ptr) + desc.v.byte_offset, desc.v.view_bytes);
        if (use_split) {
            struct ba_args a1{};
            a1.buffers[0] = bq.gpu_va; a1.buffers[1] = bk.gpu_va; a1.buffers[2] = bv.gpu_va;
            a1.buffers[3] = sdpa_scratch_out_.gpu_va; a1.buffers[4] = sdpa_scratch_ml_.gpu_va;
            a1.push[0] = desc.batch; a1.push[1] = desc.n_q_heads; a1.push[2] = desc.n_kv_heads;
            a1.push[3] = desc.kv_len; a1.push[4] = desc.kv_stride; a1.push[5] = scale_bits;
            a1.push[6] = n_splits; a1.push[7] = 0u;
            a1.groups[0] = can_gqa4 ? (total_q / 4u) : total_q;
            a1.groups[1] = n_splits;
            a1.groups[2] = 1u;

            struct ba_args a2{};
            a2.buffers[0] = sdpa_scratch_out_.gpu_va; a2.buffers[1] = sdpa_scratch_ml_.gpu_va; a2.buffers[2] = bo.gpu_va;
            a2.push[0] = total_q; a2.push[1] = n_splits;
            a2.groups[0] = total_q; a2.groups[1] = 1u; a2.groups[2] = 1u;

            dev_->enqueue_batch({{can_gqa4 ? k_p1_gqa4 : k_p1, a1, true}, {k_merge, a2, true}}, false);
            dev_->drain();
            ++stats_.agx_submits; ++stats_.agx_drains; stats_.agx_layer_op_dispatches += 2;
            if (can_gqa4) ++sdpa_gqa4_dispatches_;
            else ++sdpa_split_dispatches_;
        } else {
            struct ba_args a{};
            a.buffers[0] = bq.gpu_va; a.buffers[1] = bk.gpu_va; a.buffers[2] = bv.gpu_va; a.buffers[3] = bo.gpu_va;
            a.push[0] = desc.batch; a.push[1] = desc.n_q_heads; a.push[2] = desc.n_kv_heads;
            a.push[3] = desc.kv_len; a.push[4] = desc.kv_stride; a.push[5] = scale_bits;
            a.push[6] = 1u; a.push[7] = 0u;
            a.groups[0] = total_q; a.groups[1] = 1u; a.groups[2] = 1u;
            dev_->dispatch_sync(k_single, a);
            ++stats_.agx_submits; ++stats_.agx_drains; ++stats_.agx_layer_op_dispatches;
        }
        std::memcpy(static_cast<uint8_t *>(desc.out.cpu_ptr) + desc.out.byte_offset, bo.cpu, desc.out.view_bytes);
        st.agx_in_flight = false; st.agx_recording = false; st.owner = StreamOwner::Idle;
    } catch (...) { cleanup(); return -1; }
    cleanup();
    return 1;
}

int AgxVulkanBridge::try_eval_kv_append(uint64_t stream_id, const MlxAgxKvAppendDesc &desc)
{
    std::lock_guard<std::mutex> lk(mutex_);
    if (device_faulted_) return -1;
    auto &st = streams_[stream_id];
    if (st.owner == StreamOwner::Vulkan) {
        return 0; // Helper layer op: stay on Vulkan during prefill / KVCache growth.
    }
    const char *kname = (desc.elem_bytes == 2u) ? "kv_append_u16"
                      : (desc.elem_bytes == 4u) ? "kv_append_u32" : nullptr;
    const uint32_t total = desc.batch_heads * desc.t_upd * desc.head_dim;
    if (!kname || !dev_->has_kernel(kname) || total == 0u || desc.head_dim == 0u ||
        desc.dst_head_stride < desc.dst_pos_offset + desc.t_upd * desc.head_dim) {
        return 0;
    }

    if (mode_ == MLX_AGX_MODE_DMABUF_SYNCFD) {
        uint64_t src_va = 0, dst_va = 0;
        if (!resolve_dmabuf_va_locked(desc.src, &src_va) ||
            !resolve_dmabuf_va_locked(desc.dst, &dst_va)) {
            return 0;
        }
        struct ba_args args{};
        args.buffers[0] = src_va;
        args.buffers[1] = dst_va;
        args.push[0] = desc.batch_heads;
        args.push[1] = desc.t_upd;
        args.push[2] = desc.head_dim;
        args.push[3] = desc.dst_head_stride;
        args.push[4] = desc.dst_pos_offset;
        args.groups[0] = (total + 63u) / 64u;
        args.groups[1] = 1u;
        args.groups[2] = 1u;
        OpFootprint fp{};
        if (elide_barriers_) {
            fp.opaque = !(
                add_va_interval(fp.reads, src_va, desc.src.view_bytes) &&
                add_va_interval(fp.writes, dst_va, desc.dst.view_bytes));
        }
        if (record_on_stream_locked(stream_id, st, kname, args, std::move(fp)) != 0) {
            return -1;
        }
        ++stats_.agx_layer_op_dispatches;
        return 1;
    }

    // StagedUma path: copy directly on host after synchronizing Vulkan stream.
    if (desc.src.is_device_local || !desc.src.cpu_ptr ||
        desc.dst.is_device_local || !desc.dst.cpu_ptr) {
        return 0;
    }
    if (transition_vk_to_agx_locked(stream_id, st) != 0) {
        return -1;
    }
    const auto *sp = static_cast<const uint8_t *>(desc.src.cpu_ptr) + desc.src.byte_offset;
    auto *dp = static_cast<uint8_t *>(desc.dst.cpu_ptr) + desc.dst.byte_offset;
    const size_t row_bytes = static_cast<size_t>(desc.t_upd) * desc.head_dim * desc.elem_bytes;
    for (uint32_t bh = 0; bh < desc.batch_heads; ++bh) {
        const size_t dst_off =
            (static_cast<size_t>(bh) * desc.dst_head_stride + desc.dst_pos_offset) * desc.elem_bytes;
        std::memcpy(dp + dst_off, sp + bh * row_bytes, row_bytes);
    }
    ++stats_.agx_layer_op_dispatches;
    st.agx_in_flight = false;
    st.agx_recording = false;
    st.owner = StreamOwner::Idle;
    return 1;
}

int AgxVulkanBridge::try_eval_cast(uint64_t stream_id, const MlxAgxCastDesc &desc)
{
    std::lock_guard<std::mutex> lk(mutex_);
    if (device_faulted_) return -1;
    if (mode_ != MLX_AGX_MODE_DMABUF_SYNCFD || desc.count == 0u ||
        desc.src_dtype == desc.dst_dtype) {
        return 0;
    }
    const char *kname = nullptr;
    if (desc.src_dtype == MLX_AGX_DTYPE_F32 && desc.dst_dtype == MLX_AGX_DTYPE_BF16) kname = "cast_f32_bf16";
    else if (desc.src_dtype == MLX_AGX_DTYPE_BF16 && desc.dst_dtype == MLX_AGX_DTYPE_F32) kname = "cast_bf16_f32";
    else if (desc.src_dtype == MLX_AGX_DTYPE_F32 && desc.dst_dtype == MLX_AGX_DTYPE_F16) kname = "cast_f32_f16";
    else if (desc.src_dtype == MLX_AGX_DTYPE_F16 && desc.dst_dtype == MLX_AGX_DTYPE_F32) kname = "cast_f16_f32";
    else if (desc.src_dtype == MLX_AGX_DTYPE_BF16 && desc.dst_dtype == MLX_AGX_DTYPE_F16) kname = "cast_bf16_f16";
    else if (desc.src_dtype == MLX_AGX_DTYPE_F16 && desc.dst_dtype == MLX_AGX_DTYPE_BF16) kname = "cast_f16_bf16";
    if (!kname || !dev_->has_kernel(kname)) return 0;

    auto &st = streams_[stream_id];
    if (st.owner == StreamOwner::Vulkan) {
        return 0; // Helper op: never hijack a Vulkan prefill span (e.g. 1D dt_bias cast).
    }
    uint64_t s_va = 0, d_va = 0;
    if (!resolve_dmabuf_va_locked(desc.src, &s_va) || !resolve_dmabuf_va_locked(desc.dst, &d_va)) {
        return 0;
    }
    struct ba_args args{};
    args.buffers[0] = s_va;
    args.buffers[1] = d_va;
    args.push[0] = desc.count;
    args.groups[0] = (desc.count + 63u) / 64u;
    args.groups[1] = 1u;
    args.groups[2] = 1u;
    OpFootprint fp{};
    if (elide_barriers_) {
        fp.opaque = !(add_va_interval(fp.reads, s_va, desc.src.view_bytes) &&
                      add_va_interval(fp.writes, d_va, desc.dst.view_bytes));
    }
    if (record_on_stream_locked(stream_id, st, kname, args, std::move(fp)) != 0) return -1;
    ++stats_.agx_layer_op_dispatches;
    ++cast_dispatches_;
    return 1;
}

int AgxVulkanBridge::try_eval_copy_strided(uint64_t stream_id, const MlxAgxCopyStridedDesc &desc)
{
    std::lock_guard<std::mutex> lk(mutex_);
    if (device_faulted_) return -1;
    if (mode_ != MLX_AGX_MODE_DMABUF_SYNCFD || desc.rows == 0u || desc.cols == 0u ||
        (desc.elem_bytes != 2u && desc.elem_bytes != 4u)) {
        return 0;
    }
    const char *kname = (desc.elem_bytes == 2u) ? "copy_strided_u16" : "copy_strided_u32";
    if (!dev_->has_kernel(kname)) return 0;

    auto &st = streams_[stream_id];
    if (st.owner == StreamOwner::Vulkan) {
        return 0;
    }
    uint64_t s_va = 0, d_va = 0;
    if (!resolve_dmabuf_va_locked(desc.src, &s_va) || !resolve_dmabuf_va_locked(desc.dst, &d_va)) {
        return 0;
    }
    const uint32_t total = desc.rows * desc.cols;
    struct ba_args args{};
    args.buffers[0] = s_va;
    args.buffers[1] = d_va;
    args.push[0] = desc.rows;
    args.push[1] = desc.cols;
    args.push[2] = desc.src_stride;
    args.push[3] = desc.dst_stride;
    args.groups[0] = (total + 63u) / 64u;
    args.groups[1] = 1u;
    args.groups[2] = 1u;
    OpFootprint fp{};
    if (elide_barriers_) {
        fp.opaque = !(add_va_interval(fp.reads, s_va, desc.src.view_bytes) &&
                      add_va_interval(fp.writes, d_va, desc.dst.view_bytes));
    }
    if (record_on_stream_locked(stream_id, st, kname, args, std::move(fp)) != 0) return -1;
    ++stats_.agx_layer_op_dispatches;
    ++copy_strided_dispatches_;
    return 1;
}

int AgxVulkanBridge::try_eval_concat(
    uint64_t stream_id, const MlxAgxCopyStridedDesc *slices, uint32_t num_slices)
{
    std::lock_guard<std::mutex> lk(mutex_);
    if (device_faulted_) return -1;
    if (mode_ != MLX_AGX_MODE_DMABUF_SYNCFD || !slices || num_slices == 0u || num_slices > 8u) {
        return 0;
    }
    auto &st = streams_[stream_id];
    if (st.owner == StreamOwner::Vulkan) {
        return 0;
    }
    struct ResolvedSlice {
        const char *kname;
        uint64_t s_va;
        uint64_t d_va;
        MlxAgxCopyStridedDesc desc;
    };
    std::vector<ResolvedSlice> resolved;
    resolved.reserve(num_slices);
    // Resolve ALL input/output DMA-BUF VAs BEFORE recording ANY slice so a
    // fallback on slice i>0 never leaves partial AGX writes (§15).
    for (uint32_t i = 0; i < num_slices; ++i) {
        const auto &desc = slices[i];
        if (desc.rows == 0u || desc.cols == 0u ||
            (desc.elem_bytes != 2u && desc.elem_bytes != 4u)) {
            return 0;
        }
        const char *kname = (desc.elem_bytes == 2u) ? "copy_strided_u16" : "copy_strided_u32";
        if (!dev_->has_kernel(kname)) return 0;
        uint64_t s_va = 0, d_va = 0;
        if (!resolve_dmabuf_va_locked(desc.src, &s_va) ||
            !resolve_dmabuf_va_locked(desc.dst, &d_va)) {
            return 0;
        }
        resolved.push_back(ResolvedSlice{kname, s_va, d_va, desc});
    }
    for (const auto &rs : resolved) {
        const uint32_t total = rs.desc.rows * rs.desc.cols;
        struct ba_args args{};
        args.buffers[0] = rs.s_va;
        args.buffers[1] = rs.d_va;
        args.push[0] = rs.desc.rows;
        args.push[1] = rs.desc.cols;
        args.push[2] = rs.desc.src_stride;
        args.push[3] = rs.desc.dst_stride;
        args.groups[0] = (total + 63u) / 64u;
        args.groups[1] = 1u;
        args.groups[2] = 1u;
        OpFootprint fp{};
        if (elide_barriers_) {
            fp.opaque = !(add_va_interval(fp.reads, rs.s_va, rs.desc.src.view_bytes) &&
                          add_va_interval(fp.writes, rs.d_va, rs.desc.dst.view_bytes));
        }
        if (record_on_stream_locked(stream_id, st, rs.kname, args, std::move(fp)) != 0) {
            return -1;
        }
        ++stats_.agx_layer_op_dispatches;
        ++copy_strided_dispatches_;
    }
    return 1;
}

int AgxVulkanBridge::try_eval_reduce_sum(uint64_t stream_id, const MlxAgxReduceSumDesc &desc)
{
    std::lock_guard<std::mutex> lk(mutex_);
    if (device_faulted_) return -1;
    if (mode_ != MLX_AGX_MODE_DMABUF_SYNCFD || desc.outer == 0u ||
        desc.reduce_len == 0u || desc.inner == 0u) {
        return 0;
    }
    const bool is_row = (desc.inner == 1u);
    const char *kname = nullptr;
    if (desc.dtype == MLX_AGX_DTYPE_F32)  kname = is_row ? "reduce_sum_row_f32"  : "reduce_sum_axis_f32";
    else if (desc.dtype == MLX_AGX_DTYPE_BF16) kname = is_row ? "reduce_sum_row_bf16" : "reduce_sum_axis_bf16";
    else if (desc.dtype == MLX_AGX_DTYPE_F16)  kname = is_row ? "reduce_sum_row_f16"  : "reduce_sum_axis_f16";
    if (!kname || !dev_->has_kernel(kname)) return 0;

    auto &st = streams_[stream_id];
    if (st.owner == StreamOwner::Vulkan) {
        return 0;
    }
    uint64_t x_va = 0, y_va = 0;
    if (!resolve_dmabuf_va_locked(desc.x, &x_va) || !resolve_dmabuf_va_locked(desc.out, &y_va)) {
        return 0;
    }
    struct ba_args args{};
    args.buffers[0] = x_va;
    args.buffers[1] = y_va;
    args.push[0] = desc.outer;
    args.push[1] = desc.reduce_len;
    args.push[2] = desc.inner;
    args.groups[0] = is_row ? desc.outer : ((desc.outer * desc.inner + 63u) / 64u);
    args.groups[1] = 1u;
    args.groups[2] = 1u;
    OpFootprint fp{};
    if (elide_barriers_) {
        fp.opaque = !(add_va_interval(fp.reads, x_va, desc.x.view_bytes) &&
                      add_va_interval(fp.writes, y_va, desc.out.view_bytes));
    }
    if (record_on_stream_locked(stream_id, st, kname, args, std::move(fp)) != 0) return -1;
    ++stats_.agx_layer_op_dispatches;
    ++reduce_sum_dispatches_;
    return 1;
}

int AgxVulkanBridge::try_eval_softmax(uint64_t stream_id, const MlxAgxSoftmaxDesc &desc)
{
    std::lock_guard<std::mutex> lk(mutex_);
    if (device_faulted_) return -1;
    if (mode_ != MLX_AGX_MODE_DMABUF_SYNCFD || desc.outer == 0u || desc.dim == 0u) {
        return 0;
    }
    const char *kname = nullptr;
    if (desc.dtype == MLX_AGX_DTYPE_F32)  kname = "softmax_f32";
    else if (desc.dtype == MLX_AGX_DTYPE_BF16) kname = "softmax_bf16";
    else if (desc.dtype == MLX_AGX_DTYPE_F16)  kname = "softmax_f16";
    if (!kname || !dev_->has_kernel(kname)) return 0;

    auto &st = streams_[stream_id];
    if (st.owner == StreamOwner::Vulkan) {
        return 0;
    }
    uint64_t x_va = 0, y_va = 0;
    if (!resolve_dmabuf_va_locked(desc.x, &x_va) || !resolve_dmabuf_va_locked(desc.out, &y_va)) {
        return 0;
    }
    struct ba_args args{};
    args.buffers[0] = x_va;
    args.buffers[1] = y_va;
    args.push[0] = desc.outer;
    args.push[1] = desc.dim;
    args.groups[0] = desc.outer;
    args.groups[1] = 1u;
    args.groups[2] = 1u;
    OpFootprint fp{};
    if (elide_barriers_) {
        fp.opaque = !(add_va_interval(fp.reads, x_va, desc.x.view_bytes) &&
                      add_va_interval(fp.writes, y_va, desc.out.view_bytes));
    }
    if (record_on_stream_locked(stream_id, st, kname, args, std::move(fp)) != 0) return -1;
    ++stats_.agx_layer_op_dispatches;
    ++softmax_dispatches_;
    return 1;
}

int AgxVulkanBridge::try_eval_argpartition(uint64_t stream_id, const MlxAgxArgPartitionDesc &desc)
{
    std::lock_guard<std::mutex> lk(mutex_);
    if (device_faulted_) return -1;
    if (mode_ != MLX_AGX_MODE_DMABUF_SYNCFD || desc.outer == 0u ||
        desc.dim == 0u || desc.dim > 512u) {
        return 0;
    }
    const char *kname = nullptr;
    if (desc.dtype == MLX_AGX_DTYPE_F32)  kname = "argpartition_f32";
    else if (desc.dtype == MLX_AGX_DTYPE_BF16) kname = "argpartition_bf16";
    else if (desc.dtype == MLX_AGX_DTYPE_F16)  kname = "argpartition_f16";
    if (!kname || !dev_->has_kernel(kname)) return 0;

    uint32_t pow2 = 2u;
    while (pow2 < desc.dim) pow2 <<= 1u;

    auto &st = streams_[stream_id];
    if (st.owner == StreamOwner::Vulkan) {
        return 0;
    }
    uint64_t x_va = 0, out_va = 0;
    if (!resolve_dmabuf_va_locked(desc.x, &x_va) || !resolve_dmabuf_va_locked(desc.out_idx, &out_va)) {
        return 0;
    }
    struct ba_args args{};
    args.buffers[0] = x_va;
    args.buffers[1] = out_va;
    args.push[0] = desc.outer;
    args.push[1] = desc.dim;
    args.push[2] = pow2;
    args.groups[0] = desc.outer;
    args.groups[1] = 1u;
    args.groups[2] = 1u;
    OpFootprint fp{};
    if (elide_barriers_) {
        fp.opaque = !(add_va_interval(fp.reads, x_va, desc.x.view_bytes) &&
                      add_va_interval(fp.writes, out_va, desc.out_idx.view_bytes));
    }
    if (record_on_stream_locked(stream_id, st, kname, args, std::move(fp)) != 0) return -1;
    ++stats_.agx_layer_op_dispatches;
    ++argpart_dispatches_;
    return 1;
}

int AgxVulkanBridge::try_eval_gather_axis(uint64_t stream_id, const MlxAgxGatherAxisDesc &desc)
{
    std::lock_guard<std::mutex> lk(mutex_);
    if (device_faulted_) return -1;
    if (mode_ != MLX_AGX_MODE_DMABUF_SYNCFD || desc.outer == 0u ||
        desc.in_cols == 0u || desc.out_cols == 0u) {
        return 0;
    }
    const char *kname = nullptr;
    if (desc.dtype == MLX_AGX_DTYPE_F32)  kname = "gather_axis_f32";
    else if (desc.dtype == MLX_AGX_DTYPE_BF16) kname = "gather_axis_bf16";
    else if (desc.dtype == MLX_AGX_DTYPE_F16)  kname = "gather_axis_f16";
    if (!kname || !dev_->has_kernel(kname)) return 0;

    auto &st = streams_[stream_id];
    if (st.owner == StreamOwner::Vulkan) {
        return 0;
    }
    uint64_t x_va = 0, idx_va = 0, y_va = 0;
    if (!resolve_dmabuf_va_locked(desc.x, &x_va) ||
        !resolve_dmabuf_va_locked(desc.idx, &idx_va) ||
        !resolve_dmabuf_va_locked(desc.out, &y_va)) {
        return 0;
    }
    struct ba_args args{};
    args.buffers[0] = x_va;
    args.buffers[1] = idx_va;
    args.buffers[2] = y_va;
    args.push[0] = desc.outer;
    args.push[1] = desc.in_cols;
    args.push[2] = desc.out_cols;
    args.push[3] = desc.idx_signed ? 1u : 0u;
    args.groups[0] = (desc.outer * desc.out_cols + 63u) / 64u;
    args.groups[1] = 1u;
    args.groups[2] = 1u;
    OpFootprint fp{};
    if (elide_barriers_) {
        fp.opaque = !(add_va_interval(fp.reads, x_va, desc.x.view_bytes) &&
                      add_va_interval(fp.reads, idx_va, desc.idx.view_bytes) &&
                      add_va_interval(fp.writes, y_va, desc.out.view_bytes));
    }
    if (record_on_stream_locked(stream_id, st, kname, args, std::move(fp)) != 0) return -1;
    ++stats_.agx_layer_op_dispatches;
    ++gather_ax_dispatches_;
    return 1;
}

int AgxVulkanBridge::try_eval_conv_dw1d(uint64_t stream_id, const MlxAgxConvDw1dDesc &desc)
{
    std::lock_guard<std::mutex> lk(mutex_);
    if (device_faulted_) return -1;
    if (mode_ != MLX_AGX_MODE_DMABUF_SYNCFD || desc.channels == 0u ||
        desc.k_size == 0u || desc.t_out == 0u) {
        return 0;
    }
    const char *kname = nullptr;
    if (desc.dtype == MLX_AGX_DTYPE_F32)  kname = "conv_dw1d_f32";
    else if (desc.dtype == MLX_AGX_DTYPE_BF16) kname = "conv_dw1d_bf16";
    else if (desc.dtype == MLX_AGX_DTYPE_F16)  kname = "conv_dw1d_f16";
    if (!kname || !dev_->has_kernel(kname)) return 0;

    auto &st = streams_[stream_id];
    if (st.owner == StreamOwner::Vulkan) {
        return 0;
    }
    uint64_t x_va = 0, w_va = 0, y_va = 0;
    if (!resolve_dmabuf_va_locked(desc.x, &x_va) ||
        !resolve_dmabuf_va_locked(desc.w, &w_va) ||
        !resolve_dmabuf_va_locked(desc.out, &y_va)) {
        return 0;
    }
    struct ba_args args{};
    args.buffers[0] = x_va;
    args.buffers[1] = w_va;
    args.buffers[2] = y_va;
    args.push[0] = desc.channels;
    args.push[1] = desc.k_size;
    args.push[2] = desc.t_out;
    args.groups[0] = (desc.t_out * desc.channels + 63u) / 64u;
    args.groups[1] = 1u;
    args.groups[2] = 1u;
    OpFootprint fp{};
    if (elide_barriers_) {
        fp.opaque = !(add_va_interval(fp.reads, x_va, desc.x.view_bytes) &&
                      add_va_interval(fp.reads, w_va, desc.w.view_bytes) &&
                      add_va_interval(fp.writes, y_va, desc.out.view_bytes));
    }
    if (record_on_stream_locked(stream_id, st, kname, args, std::move(fp)) != 0) return -1;
    ++stats_.agx_layer_op_dispatches;
    ++conv_dw1d_dispatches_;
    return 1;
}

int AgxVulkanBridge::try_eval_gdn_decode(uint64_t stream_id, const MlxAgxGdnDecodeDesc &desc)
{
    std::lock_guard<std::mutex> lk(mutex_);
    if (device_faulted_) return -1;
    if (mode_ != MLX_AGX_MODE_DMABUF_SYNCFD || desc.batch == 0u ||
        desc.hk == 0u || desc.hv == 0u || (desc.hv % desc.hk) != 0u ||
        desc.dk != 128u || desc.dv != 128u) {
        return 0;
    }
    const char *k_gates = (desc.raw_gates && desc.alog_is_f32)
                              ? "gdn_raw_gates_f32" : "gdn_raw_gates_bf16";
    const char *k_dec = desc.state_is_bf16 ? "gdn_decode_d128_sbf16" : "gdn_decode_d128_bf16";
    if (!dev_->has_kernel(k_gates) || !dev_->has_kernel(k_dec)) {
        return 0;
    }

    const uint32_t total_heads = desc.batch * desc.hv;
    const uint32_t total_k_heads = desc.batch * desc.hk;
    const size_t state_elem_bytes = desc.state_is_bf16 ? 2u : 4u;
    const size_t expected_q_bytes = static_cast<size_t>(total_k_heads) * desc.dk * 2u;
    const size_t expected_v_bytes = static_cast<size_t>(total_heads) * desc.dv * 2u;
    const size_t expected_gate_bytes = static_cast<size_t>(total_heads) * 2u;
    const size_t expected_state_bytes =
        static_cast<size_t>(total_heads) * desc.dv * desc.dk * state_elem_bytes;
    // Reject per-channel decay (e.g. [B, 1, Hv, Dk]) or mismatched tensor spans (§13).
    if (desc.q.view_bytes != expected_q_bytes ||
        desc.k.view_bytes != expected_q_bytes ||
        desc.v.view_bytes != expected_v_bytes ||
        desc.a_or_g.view_bytes != expected_gate_bytes ||
        desc.b_or_beta.view_bytes != expected_gate_bytes ||
        desc.s_in.view_bytes != expected_state_bytes ||
        desc.y_out.view_bytes != expected_v_bytes ||
        desc.s_out.view_bytes != expected_state_bytes) {
        return 0;
    }
    if (desc.raw_gates) {
        const size_t expected_alog_bytes = static_cast<size_t>(desc.hv) * (desc.alog_is_f32 ? 4u : 2u);
        const size_t expected_dt_bytes = static_cast<size_t>(desc.hv) * 2u;
        if (desc.a_log.view_bytes != expected_alog_bytes ||
            desc.dt_bias.view_bytes != expected_dt_bytes) {
            return 0;
        }
    }
    const size_t need_gb = static_cast<size_t>(total_heads) * 2u * sizeof(float);
    if (need_gb > 16384u) {
        return 0;
    }
    if (!gdn_gates_scratch_.cpu) {
        // Allocate max 16 KiB once (no mid-batch growth or reallocation).
        gdn_gates_scratch_ = dev_->alloc(16384u);
    }

    auto &st = streams_[stream_id];
    uint64_t q_va = 0, k_va = 0, v_va = 0, a_va = 0, b_va = 0;
    uint64_t alog_va = 0, dt_va = 0, sin_va = 0, y_va = 0, sout_va = 0;
    if (!resolve_dmabuf_va_locked(desc.q, &q_va) ||
        !resolve_dmabuf_va_locked(desc.k, &k_va) ||
        !resolve_dmabuf_va_locked(desc.v, &v_va) ||
        !resolve_dmabuf_va_locked(desc.a_or_g, &a_va) ||
        !resolve_dmabuf_va_locked(desc.b_or_beta, &b_va) ||
        !resolve_dmabuf_va_locked(desc.s_in, &sin_va) ||
        !resolve_dmabuf_va_locked(desc.y_out, &y_va) ||
        !resolve_dmabuf_va_locked(desc.s_out, &sout_va)) {
        return 0;
    }
    const uint64_t align_mask = desc.state_is_bf16 ? 7u : 15u;
    if ((sin_va & align_mask) != 0u || (sout_va & align_mask) != 0u) {
        return 0; // uvec2 / vec4 state alignment required
    }
    if (desc.raw_gates) {
        if (!resolve_dmabuf_va_locked(desc.a_log, &alog_va) ||
            !resolve_dmabuf_va_locked(desc.dt_bias, &dt_va)) {
            return 0;
        }
    } else {
        alog_va = a_va;
        dt_va = b_va;
    }

    // Step 1: compute per-head (g, beta) into gdn_gates_scratch_
    struct ba_args g_args{};
    g_args.buffers[0] = a_va;
    g_args.buffers[1] = b_va;
    g_args.buffers[2] = alog_va;
    g_args.buffers[3] = dt_va;
    g_args.buffers[4] = gdn_gates_scratch_.gpu_va;
    g_args.push[0] = total_heads;
    g_args.push[1] = desc.hv;
    g_args.push[2] = desc.raw_gates ? 1u : 0u;
    g_args.groups[0] = (total_heads + 63u) / 64u;
    g_args.groups[1] = 1u;
    g_args.groups[2] = 1u;
    OpFootprint fp_g{};
    if (elide_barriers_) {
        bool ok = add_va_interval(fp_g.reads, a_va, desc.a_or_g.view_bytes) &&
                  add_va_interval(fp_g.reads, b_va, desc.b_or_beta.view_bytes) &&
                  add_va_interval(fp_g.writes, gdn_gates_scratch_.gpu_va, need_gb);
        if (ok && desc.raw_gates) {
            ok = add_va_interval(fp_g.reads, alog_va, desc.a_log.view_bytes) &&
                 add_va_interval(fp_g.reads, dt_va, desc.dt_bias.view_bytes);
        }
        fp_g.opaque = !ok;
    }
    if (record_on_stream_locked(stream_id, st, k_gates, g_args, std::move(fp_g)) != 0) return -1;

    // Step 2: 4-subgroup coalesced Dk=Dv=128 state recurrence + output
    struct ba_args d_args{};
    d_args.buffers[0] = q_va;
    d_args.buffers[1] = k_va;
    d_args.buffers[2] = v_va;
    d_args.buffers[3] = gdn_gates_scratch_.gpu_va;
    d_args.buffers[4] = sin_va;
    d_args.buffers[5] = y_va;
    d_args.buffers[6] = sout_va;
    d_args.push[0] = total_heads;
    d_args.push[1] = desc.hv;
    d_args.push[2] = desc.hk;
    d_args.push[3] = 16u; // rows_per_wg (256 WGs on Hv=32, 128 WGs on TP2 Hv=16)
    d_args.groups[0] = total_heads;
    d_args.groups[1] = 8u; // 128 / 16
    d_args.groups[2] = 1u;
    OpFootprint fp_d{};
    if (elide_barriers_) {
        fp_d.opaque = !(
            add_va_interval(fp_d.reads, q_va, desc.q.view_bytes) &&
            add_va_interval(fp_d.reads, k_va, desc.k.view_bytes) &&
            add_va_interval(fp_d.reads, v_va, desc.v.view_bytes) &&
            add_va_interval(fp_d.reads, gdn_gates_scratch_.gpu_va, need_gb) &&
            add_va_interval(fp_d.reads, sin_va, desc.s_in.view_bytes) &&
            add_va_interval(fp_d.writes, y_va, desc.y_out.view_bytes) &&
            add_va_interval(fp_d.writes, sout_va, desc.s_out.view_bytes));
    }
    if (record_on_stream_locked(stream_id, st, k_dec, d_args, std::move(fp_d)) != 0) return -1;
    stats_.agx_layer_op_dispatches += 2u;
    ++gdn_dispatches_;
    return 1;
}

int AgxVulkanBridge::try_eval_all_sum(uint64_t stream_id, const MlxAgxAllSumDesc &desc)
{
    std::lock_guard<std::mutex> lk(mutex_);
    if (device_faulted_) return -1;
    if (!comm_) {
        return 0;
    }
    // Advance logical call_id BEFORE validation so a local refusal can never
    // silently allow a subsequent collective to join the peer's earlier call (B.3).
    const uint64_t call_id = comm_->allocate_call_id();
    if (comm_->has_fault()) {
        return -1;
    }
    if (slot_capacity_ < kBridgeCommMinSlotsAllSum) {
        comm_->abort_pair(ENOSPC, call_id);
        return -1;
    }
    if (desc.count == 0u ||
        (desc.dtype != MLX_AGX_DTYPE_F32 &&
         desc.dtype != MLX_AGX_DTYPE_BF16 &&
         desc.dtype != MLX_AGX_DTYPE_F16)) {
        comm_->abort_pair(EINVAL, call_id);
        return -1;
    }
    const size_t esize = (desc.dtype == MLX_AGX_DTYPE_F32) ? 4u : 2u;
    if ((desc.in_buf.byte_offset % esize) != 0u || (desc.out_buf.byte_offset % esize) != 0u) {
        comm_->abort_pair(EINVAL, call_id);
        return -1;
    }
    auto &st = streams_[stream_id];

    if (mode_ == MLX_AGX_MODE_DMABUF_SYNCFD) {
        uint64_t in_va = 0, out_va = 0;
        int map_err = EIO;
        if (!resolve_dmabuf_va_locked(desc.in_buf, &in_va, &map_err) ||
            !resolve_dmabuf_va_locked(desc.out_buf, &out_va, &map_err)) {
            comm_->abort_pair(map_err, call_id);
            return -1;
        }
        if (transition_vk_to_agx_locked(stream_id, st) != 0) {
            comm_->abort_pair(EIO, call_id);
            return -1;
        }
        // Coalesce any open compute CDM span with [comm_copy_words, comm_mark]
        // into ONE ba_queue_many() ioctl (cutting right after comm_mark so host
        // observes out_seq immediately), and leave [comm_wait, comm_add] queued
        // to coalesce with the next compute span.
        auto submit_cb = [&](const std::vector<AgxDevice::Dispatch> &dispatches, bool cut_now) -> int {
            return submit_control_batch_locked(st, dispatches, cut_now);
        };
        auto drain_cb = [&]() -> int {
            return flush_and_drain_all_locked();
        };
        if (comm_->enqueue_all_sum_va(
                in_va, out_va, static_cast<size_t>(desc.count), desc.dtype, submit_cb, drain_cb, call_id) != 0) {
            comm_->abort_pair(EIO, call_id);
            return -1;
        }
        ++stats_.agx_allsum_dispatches;
        // Stream remains owned by AGX: the next op (residual Add / RMSNorm / QMM)
        // continues directly on the same AGX hardware queue with 0 Vulkan handoffs!
        return 1;
    }

    // StagedUma fallback: copy into temporary AGX buffers, run GPU-direct comm, copy out.
    if (desc.in_buf.is_device_local || !desc.in_buf.cpu_ptr ||
        desc.out_buf.is_device_local || !desc.out_buf.cpu_ptr) {
        comm_->abort_pair(EINVAL, call_id);
        return -1;
    }
    if (transition_vk_to_agx_locked(stream_id, st) != 0) {
        comm_->abort_pair(EIO, call_id);
        return -1;
    }
    AgxBuffer bin = dev_->alloc(desc.in_buf.view_bytes);
    AgxBuffer bout = dev_->alloc(desc.out_buf.view_bytes);
    auto cleanup = [&]() { (void)dev_->try_free(bout); (void)dev_->try_free(bin); };
    try {
        std::memcpy(
            bin.cpu,
            static_cast<const uint8_t *>(desc.in_buf.cpu_ptr) + desc.in_buf.byte_offset,
            desc.in_buf.view_bytes);
        auto submit_cb = [&](const std::vector<AgxDevice::Dispatch> &dispatches, bool cut_now) -> int {
            return submit_control_batch_locked(st, dispatches, cut_now);
        };
        auto drain_cb = [&]() -> int {
            return flush_and_drain_all_locked();
        };
        if (comm_->enqueue_all_sum_va(
                bin.gpu_va, bout.gpu_va, static_cast<size_t>(desc.count), desc.dtype, submit_cb, drain_cb, call_id) != 0) {
            comm_->abort_pair(EIO, call_id);
            cleanup();
            return -1;
        }
        if (flush_and_drain_all_locked() != 0 || comm_->check_after_drain() != 0) {
            comm_->abort_pair(EIO, call_id);
            cleanup();
            return -1;
        }
        std::memcpy(
            static_cast<uint8_t *>(desc.out_buf.cpu_ptr) + desc.out_buf.byte_offset,
            bout.cpu,
            desc.out_buf.view_bytes);
        ++stats_.agx_allsum_dispatches;
        st.owner = StreamOwner::Idle;
    } catch (...) {
        comm_->abort_pair(EIO, call_id);
        cleanup();
        return -1;
    }
    cleanup();
    return 1;
}

int AgxVulkanBridge::comm_rank() const
{
    std::lock_guard<std::mutex> lk(mutex_);
    return comm_ ? comm_->rank() : -1;
}

int AgxVulkanBridge::try_eval_all_gather(uint64_t stream_id, const MlxAgxAllGatherDesc &desc)
{
    std::lock_guard<std::mutex> lk(mutex_);
    if (device_faulted_) return -1;
    if (!comm_) {
        return 0;
    }
    // Advance logical call_id BEFORE validation and abort the pair on any local refusal (B.3).
    const uint64_t call_id = comm_->allocate_call_id();
    if (comm_->has_fault()) {
        return -1;
    }
    if (slot_capacity_ < kBridgeCommMinSlotsAllGather) {
        comm_->abort_pair(ENOSPC, call_id);
        return -1;
    }
    if (desc.in_bytes == 0u || (desc.in_bytes % 2u) != 0u ||
        (desc.in_buf.byte_offset % 2u) != 0u || (desc.out_buf.byte_offset % 2u) != 0u ||
        mode_ != MLX_AGX_MODE_DMABUF_SYNCFD) {
        comm_->abort_pair(EINVAL, call_id);
        return -1;
    }
    auto &st = streams_[stream_id];
    uint64_t in_va = 0, out_va = 0;
    int map_err = EIO;
    if (!resolve_dmabuf_va_locked(desc.in_buf, &in_va, &map_err) ||
        !resolve_dmabuf_va_locked(desc.out_buf, &out_va, &map_err)) {
        comm_->abort_pair(map_err, call_id);
        return -1;
    }
    if (transition_vk_to_agx_locked(stream_id, st) != 0) {
        comm_->abort_pair(EIO, call_id);
        return -1;
    }
    auto submit_cb = [&](const std::vector<AgxDevice::Dispatch> &dispatches, bool cut_now) -> int {
        return submit_control_batch_locked(st, dispatches, cut_now);
    };
    auto drain_cb = [&]() -> int {
        return flush_and_drain_all_locked();
    };
    if (comm_->enqueue_all_gather_va(
            in_va, out_va, static_cast<size_t>(desc.in_bytes), submit_cb, drain_cb, desc.dtype, call_id) != 0) {
        comm_->abort_pair(EIO, call_id);
        return -1;
    }
    ++stats_.agx_allsum_dispatches;
    return 1;
}

int AgxVulkanBridge::finalize_stream(uint64_t stream_id)
{
    std::lock_guard<std::mutex> lk(mutex_);
    if (device_faulted_ || (comm_ && comm_->has_fault())) {
        return -1;
    }
    auto it = streams_.find(stream_id);
    if (it == streams_.end()) {
        return 0;
    }
    auto &st = it->second;
    if (st.submit_faulted) {
        return -1;
    }
    if (st.agx_recording || !st.pending_spans.empty()) {
        return flush_agx_batch_locked(st, /*export_sync_fd=*/false, nullptr);
    }
    return 0;
}

int AgxVulkanBridge::synchronize_stream(uint64_t stream_id)
{
    std::lock_guard<std::mutex> lk(mutex_);
    if (device_faulted_) {
        return -1;
    }
    auto it = streams_.find(stream_id);
    if (it == streams_.end()) {
        flush_idle_releases_locked(/*warn_if_remaining=*/true);
        if (comm_ && comm_->has_fault()) {
            return -1;
        }
        return 0;
    }
    auto &st = it->second;
    if (st.submit_faulted) {
        return -1;
    }
    if (st.agx_recording || !st.pending_spans.empty()) {
        if (flush_agx_batch_locked(st, /*export_sync_fd=*/false, nullptr) != 0) {
            return -1;
        }
    }
    const bool comm_needs_verify = comm_needs_verify_locked();
    if (st.agx_in_flight || ba_busy(dev_->raw()) || comm_needs_verify) {
        const uint64_t t_dr = timing_enabled_ ? now_ns() : 0u;
        if (drain_gpu_locked() != 0 || ba_busy(dev_->raw())) {
            if (timing_enabled_) drain_ns_ += now_ns() - t_dr;
            device_faulted_ = true;
            return -1;
        }
        if (timing_enabled_) {
            drain_ns_ += now_ns() - t_dr;
        }
        ++stats_.agx_drains;
        for (auto &[sid, other] : streams_) {
            (void)sid;
            other.agx_in_flight = false;
        }
        if (!any_stream_recording_locked() && !ba_busy(dev_->raw())) {
            next_slot_ = 0u;
        }
        const uint64_t submitted_at_drain = comm_submitted_seq_;
        drain_destroyed_ids_locked();
        retry_pending_releases_locked();
        if (comm_) {
            if (comm_->check_after_drain() != 0) {
                return -1;
            }
            if (submitted_at_drain > comm_verified_seq_) {
                comm_verified_seq_ = submitted_at_drain;
            }
        }
    } else {
        flush_idle_releases_locked(/*warn_if_remaining=*/true);
        maybe_reset_idle_slots_locked();
    }
    close_fd_if_valid(st.pending_in_sync_fd);
    st.owner = StreamOwner::Idle;
    return 0;
}

int AgxVulkanBridge::drain_pending_releases()
{
    std::lock_guard<std::mutex> lk(mutex_);
    if (device_faulted_) {
        return -1;
    }
    flush_idle_releases_locked(/*warn_if_remaining=*/true);
    return static_cast<int>(pending_releases_.size());
}

MlxAgxBridgeStats AgxVulkanBridge::stats() const
{
    std::lock_guard<std::mutex> lk(mutex_);
    MlxAgxBridgeStats out = stats_;
    out.pending_dmabuf_releases = static_cast<uint64_t>(pending_releases_.size());
    return out;
}

} // namespace mlx_agx

// ============================================================================
// Plain-C ABI wrapper for dlopen("libmlx-agx.so") from omarchy-mlx overlay
// ============================================================================

struct MlxAgxBridgeContext {
    std::unique_ptr<mlx_agx::AgxVulkanBridge> impl;
};

namespace {

MlxAgxBridgeContext *c_create(
    const char *pack_path,
    uint32_t /*chip_id*/,
    uint32_t /*active_cores*/,
    const struct MlxAgxVulkanCallbacks *vk_cbs)
{
    if (!pack_path || !vk_cbs) {
        return nullptr;
    }
    try {
        auto dev = std::make_shared<mlx_agx::AgxDevice>(pack_path);
        const auto cfg = mlx_agx::query_chip_config(
            dev->raw(), mlx_agx::env_allow_opt_in_tuning());
        mlx_agx::AgxInteropOps interop{};
        if (mlx_agx::env_enable_dmabuf_interop() && vk_cbs->export_dmabuf != nullptr) {
            interop.import_dmabuf = [](struct ba_device *d, int fd, uint64_t off, size_t bytes,
                                       uint64_t *va, uint32_t *handle) -> int {
                return ba_import_dmabuf(d, fd, off, bytes, va, handle);
            };
            interop.release_dmabuf = [](struct ba_device *d, uint64_t va, uint32_t handle) -> int {
                return ba_release_dmabuf(d, va, handle);
            };
            interop.submit_sync = [](struct ba_device *d, const struct ba_span *spans,
                                     unsigned n, int in_fd, int *out_fd) -> int {
                return ba_queue_many_sync(d, spans, n, in_fd, out_fd);
            };
        }
        auto ctx = std::make_unique<MlxAgxBridgeContext>();
        ctx->impl = std::make_unique<mlx_agx::AgxVulkanBridge>(
            dev, cfg, *vk_cbs, std::move(interop));

        // Optional real Thunderbolt DMA-BUF BoltLink collective attach when
        // both MLX_AGX_COMM_DEV (e.g. /dev/tb_xdma0) and MLX_AGX_RANK (0|1) are set.
        const char *comm_dev = std::getenv("MLX_AGX_COMM_DEV");
        const char *rank_env = std::getenv("MLX_AGX_RANK");
        if (comm_dev && comm_dev[0] != '\0' && rank_env && rank_env[0] != '\0') {
            char *endp = nullptr;
            const long r = std::strtol(rank_env, &endp, 10);
            if (!endp || *endp != '\0' || (r != 0 && r != 1)) {
                std::fprintf(stderr, "[mlx-agx] invalid MLX_AGX_RANK=%s (expected 0 or 1)\n", rank_env);
                return nullptr;
            }
            auto env_u32 = [](const char *name, uint32_t def) -> uint32_t {
                const char *v = std::getenv(name);
                if (!v || !v[0]) return def;
                char *ep = nullptr;
                unsigned long x = std::strtoul(v, &ep, 10);
                return (ep && *ep == '\0') ? static_cast<uint32_t>(x) : def;
            };
            mlx_agx::CommEngineConfig ccfg{};
            // Hardware defaults matched to ggml-agx's measured M1 Pro settings.
            ccfg.slot_bytes = env_u32("MLX_AGX_COMM_SLOT_BYTES", 262144u);
            ccfg.ring_slots = env_u32("MLX_AGX_COMM_RING", 8u);
            ccfg.bell_sets = env_u32("MLX_AGX_COMM_BELLS", 64u);
            if (env_u32("MLX_AGX_COMM_CHECK", 1u) == 0u) {
                std::fprintf(
                    stderr,
                    "[mlx-agx] MLX_AGX_COMM_CHECK=0 is not allowed on hardware; "
                    "checked framing is mandatory\n");
                return nullptr;
            }
            ccfg.check_header = true;
            ccfg.wait_lines = env_u32("MLX_AGX_COMM_WAIT_LINES", mlx_agx::kBridgeCommBellLines);
            ccfg.wait_pause[0] = 64u;
            ccfg.wait_pause[1] = 3u;
            ccfg.wait_pause[2] = 1u << 23;
            ccfg.wait_pause[3] = env_u32("MLX_AGX_COMM_DEAD_ITERS", 1u << 25);
            ccfg.beat_us = env_u32("MLX_AGX_COMM_BEAT_US", 10000u);
            ccfg.xchg_timeout_ms = env_u32("MLX_AGX_COMM_XCHG_MS", 15000u);
            ccfg.mark_timeout_ms = env_u32("MLX_AGX_COMM_MARK_MS", 30000u);
            ccfg.land_timeout_ms = env_u32("MLX_AGX_COMM_LAND_MS", 5000u);
            if (const char *ge = std::getenv("MLX_AGX_GROUP_ID"); ge && ge[0]) {
                char *ep = nullptr;
                const unsigned long long gid = std::strtoull(ge, &ep, 10);
                if (!ep || *ep != '\0' || gid == 0ull) {
                    std::fprintf(stderr, "[mlx-agx] invalid MLX_AGX_GROUP_ID=%s (must be non-zero u64)\n", ge);
                    return nullptr;
                }
                ccfg.group_id = static_cast<uint64_t>(gid);
            }
            const uint32_t sync_ms = env_u32("MLX_AGX_COMM_SYNC_MS", 15000u);
            auto comm = mlx_agx::AgxCommEngine::create_xdma(
                dev, static_cast<int>(r), comm_dev, ccfg, sync_ms);
            ctx->impl->attach_comm(std::move(comm));
        }
        return ctx.release();
    } catch (const std::exception &ex) {
        std::fprintf(stderr, "[mlx-agx] bridge init failed: %s\n", ex.what());
        return nullptr;
    } catch (...) {
        return nullptr;
    }
}

void c_destroy(MlxAgxBridgeContext *ctx)
{
    delete ctx;
}

int c_transfer_mode(const MlxAgxBridgeContext *ctx)
{
    return (ctx && ctx->impl) ? static_cast<int>(ctx->impl->transfer_mode()) : 0;
}

void c_on_buffer_destroy(MlxAgxBridgeContext *ctx, uint64_t buf_id)
{
    if (ctx && ctx->impl) {
        ctx->impl->on_buffer_destroy(buf_id);
    }
}

int c_before_vulkan_op(MlxAgxBridgeContext *ctx, uint64_t stream_id)
{
    return (ctx && ctx->impl) ? ctx->impl->before_vulkan_op(stream_id) : 0;
}

int c_try_eval_qmm(
    MlxAgxBridgeContext *ctx,
    uint64_t stream_id,
    const struct MlxAgxQmmDesc *desc)
{
    if (!ctx || !ctx->impl || !desc) {
        return 0;
    }
    return ctx->impl->try_eval_qmm(stream_id, *desc);
}

int c_finalize_stream(MlxAgxBridgeContext *ctx, uint64_t stream_id)
{
    return (ctx && ctx->impl) ? ctx->impl->finalize_stream(stream_id) : 0;
}

int c_synchronize_stream(MlxAgxBridgeContext *ctx, uint64_t stream_id)
{
    return (ctx && ctx->impl) ? ctx->impl->synchronize_stream(stream_id) : 0;
}

void c_get_stats(const MlxAgxBridgeContext *ctx, struct MlxAgxBridgeStats *out)
{
    if (ctx && ctx->impl && out) {
        *out = ctx->impl->stats();
    }
}

int c_try_eval_rmsnorm(
    MlxAgxBridgeContext *ctx,
    uint64_t stream_id,
    const struct MlxAgxRmsNormDesc *desc)
{
    return (ctx && ctx->impl && desc) ? ctx->impl->try_eval_rmsnorm(stream_id, *desc) : 0;
}

int c_try_eval_elemwise(
    MlxAgxBridgeContext *ctx,
    uint64_t stream_id,
    const struct MlxAgxElemwiseDesc *desc)
{
    return (ctx && ctx->impl && desc) ? ctx->impl->try_eval_elemwise(stream_id, *desc) : 0;
}

int c_try_eval_rope(
    MlxAgxBridgeContext *ctx,
    uint64_t stream_id,
    const struct MlxAgxRopeDesc *desc)
{
    return (ctx && ctx->impl && desc) ? ctx->impl->try_eval_rope(stream_id, *desc) : 0;
}

int c_try_eval_sdpa_decode(
    MlxAgxBridgeContext *ctx,
    uint64_t stream_id,
    const struct MlxAgxSdpaDesc *desc)
{
    return (ctx && ctx->impl && desc) ? ctx->impl->try_eval_sdpa_decode(stream_id, *desc) : 0;
}

int c_try_eval_kv_append(
    MlxAgxBridgeContext *ctx,
    uint64_t stream_id,
    const struct MlxAgxKvAppendDesc *desc)
{
    return (ctx && ctx->impl && desc) ? ctx->impl->try_eval_kv_append(stream_id, *desc) : 0;
}

int c_try_eval_all_sum(
    MlxAgxBridgeContext *ctx,
    uint64_t stream_id,
    const struct MlxAgxAllSumDesc *desc)
{
    if (!ctx || !ctx->impl) {
        return 0;
    }
    if (!desc) {
        MlxAgxAllSumDesc empty{};
        return ctx->impl->try_eval_all_sum(stream_id, empty);
    }
    return ctx->impl->try_eval_all_sum(stream_id, *desc);
}

int c_try_eval_gather_qmm(
    MlxAgxBridgeContext *ctx,
    uint64_t stream_id,
    const struct MlxAgxGatherQmmDesc *desc)
{
    return (ctx && ctx->impl && desc) ? ctx->impl->try_eval_gather_qmm(stream_id, *desc) : 0;
}

int c_try_eval_all_gather(
    MlxAgxBridgeContext *ctx,
    uint64_t stream_id,
    const struct MlxAgxAllGatherDesc *desc)
{
    if (!ctx || !ctx->impl) {
        return 0;
    }
    if (!desc) {
        MlxAgxAllGatherDesc empty{};
        return ctx->impl->try_eval_all_gather(stream_id, empty);
    }
    return ctx->impl->try_eval_all_gather(stream_id, *desc);
}

int c_try_eval_cast(
    MlxAgxBridgeContext *ctx, uint64_t stream_id, const struct MlxAgxCastDesc *desc)
{
    return (ctx && ctx->impl && desc) ? ctx->impl->try_eval_cast(stream_id, *desc) : 0;
}

int c_try_eval_copy_strided(
    MlxAgxBridgeContext *ctx, uint64_t stream_id, const struct MlxAgxCopyStridedDesc *desc)
{
    return (ctx && ctx->impl && desc) ? ctx->impl->try_eval_copy_strided(stream_id, *desc) : 0;
}

int c_try_eval_reduce_sum(
    MlxAgxBridgeContext *ctx, uint64_t stream_id, const struct MlxAgxReduceSumDesc *desc)
{
    return (ctx && ctx->impl && desc) ? ctx->impl->try_eval_reduce_sum(stream_id, *desc) : 0;
}

int c_try_eval_softmax(
    MlxAgxBridgeContext *ctx, uint64_t stream_id, const struct MlxAgxSoftmaxDesc *desc)
{
    return (ctx && ctx->impl && desc) ? ctx->impl->try_eval_softmax(stream_id, *desc) : 0;
}

int c_try_eval_argpartition(
    MlxAgxBridgeContext *ctx, uint64_t stream_id, const struct MlxAgxArgPartitionDesc *desc)
{
    return (ctx && ctx->impl && desc) ? ctx->impl->try_eval_argpartition(stream_id, *desc) : 0;
}

int c_try_eval_gather_axis(
    MlxAgxBridgeContext *ctx, uint64_t stream_id, const struct MlxAgxGatherAxisDesc *desc)
{
    return (ctx && ctx->impl && desc) ? ctx->impl->try_eval_gather_axis(stream_id, *desc) : 0;
}

int c_try_eval_conv_dw1d(
    MlxAgxBridgeContext *ctx, uint64_t stream_id, const struct MlxAgxConvDw1dDesc *desc)
{
    return (ctx && ctx->impl && desc) ? ctx->impl->try_eval_conv_dw1d(stream_id, *desc) : 0;
}

int c_try_eval_gdn_decode(
    MlxAgxBridgeContext *ctx, uint64_t stream_id, const struct MlxAgxGdnDecodeDesc *desc)
{
    return (ctx && ctx->impl && desc) ? ctx->impl->try_eval_gdn_decode(stream_id, *desc) : 0;
}

int c_comm_rank(const MlxAgxBridgeContext *ctx)
{
    return (ctx && ctx->impl) ? ctx->impl->comm_rank() : -1;
}

int c_try_eval_concat(
    MlxAgxBridgeContext *ctx,
    uint64_t stream_id,
    const struct MlxAgxCopyStridedDesc *slices,
    uint32_t num_slices)
{
    return (ctx && ctx->impl) ? ctx->impl->try_eval_concat(stream_id, slices, num_slices) : 0;
}

int c_drain_pending_releases(MlxAgxBridgeContext *ctx)
{
    return (ctx && ctx->impl) ? ctx->impl->drain_pending_releases() : -1;
}

const struct MlxAgxBridgeV1 kBridgeV1 = {
    MLX_AGX_BRIDGE_ABI_VERSION,
    sizeof(struct MlxAgxBridgeV1),
    c_create,
    c_destroy,
    c_transfer_mode,
    c_on_buffer_destroy,
    c_before_vulkan_op,
    c_try_eval_qmm,
    c_finalize_stream,
    c_synchronize_stream,
    c_get_stats,
    c_try_eval_rmsnorm,
    c_try_eval_elemwise,
    c_try_eval_rope,
    c_try_eval_sdpa_decode,
    c_try_eval_kv_append,
    c_try_eval_all_sum,
    c_try_eval_gather_qmm,
    c_try_eval_all_gather,
    c_try_eval_cast,
    c_try_eval_copy_strided,
    c_try_eval_reduce_sum,
    c_try_eval_softmax,
    c_try_eval_argpartition,
    c_try_eval_gather_axis,
    c_try_eval_conv_dw1d,
    c_try_eval_gdn_decode,
    c_comm_rank,
    c_try_eval_concat,
    c_drain_pending_releases,
};

} // namespace

extern "C" __attribute__((visibility("default")))
const struct MlxAgxBridgeV1 *mlx_agx_bridge_v1(void)
{
    return &kBridgeV1;
}
