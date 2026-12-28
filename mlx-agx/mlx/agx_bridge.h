// SPDX-License-Identifier: MIT
#pragma once

#include "agx_chip_config.h"
#include "agx_comm_engine.h"
#include "agx_device.h"
#include "mlx_agx_bridge_abi.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace mlx_agx {

// Low-level DRM/syncobj interop operations between Vulkan and agx-runtime.
// Left injectable so offline tests can exercise the full DMA-BUF + SYNC_FD
// state machine against a mock Vulkan+DRM stack without an Apple GPU, while
// hardware builds plug in agx-runtime's ba_import_dmabuf / ba_queue_many_sync
// (or fall back to StagedUma on unmodified agx-runtime).
struct AgxInteropOps {
    // Import a DMA-BUF fd into agx-runtime's GPU VM (`offset` and `bytes` are
    // 16 KiB-aligned). Borrows `dmabuf_fd` (caller closes it immediately after).
    // Runtime selects `*out_va` below USC and returns GEM handle in `*out_handle`.
    std::function<int(
        struct ba_device *dev,
        int dmabuf_fd,
        uint64_t offset,
        size_t bytes,
        uint64_t *out_va,
        uint32_t *out_handle)>
        import_dmabuf;

    // Unbind `va` and release `handle` for a previously imported DMA-BUF.
    // Must be called after drain; if non-zero, caller retains `(va, handle)` and retries.
    std::function<int(struct ba_device *dev, uint64_t va, uint32_t handle)> release_dmabuf;

    // Submit the currently recorded agx-runtime batch with an optional input
    // SYNC_FD (`in_sync_fd >= 0`, always consumed even on failure) and optionally
    // export an output SYNC_FD (`*out_sync_fd`, caller owns fd or -1 on error).
    std::function<int(
        struct ba_device *dev,
        const struct ba_span *spans,
        unsigned count,
        int in_sync_fd,
        int *out_sync_fd)>
        submit_sync;
};

// Region-level execution bridge between omarchy-mlx Vulkan and agx-runtime.
//
// Core invariant:
// - Consecutive AGX-supported ops stay inside one open agx-runtime CDM stream
//   with zero Vulkan submits and zero SYNC_FD handoffs.
// - Transitions between Vulkan and AGX happen ONLY at coarse region boundaries:
//     Vulkan -> AGX: flush Vulkan, export SYNC_FD, hold as next AGX in_sync_fd.
//     AGX -> Vulkan: submit open AGX batch, export SYNC_FD, enqueue Vulkan wait.
// - Unsupported ops fall back to Vulkan cleanly without mutating output state.
class AgxVulkanBridge {
    friend struct BridgeTestAccess;
public:
    AgxVulkanBridge(
        std::shared_ptr<AgxDevice> dev,
        ChipConfig chip_cfg,
        MlxAgxVulkanCallbacks vk_cbs,
        AgxInteropOps interop = {});
    ~AgxVulkanBridge();

    AgxVulkanBridge(const AgxVulkanBridge &) = delete;
    AgxVulkanBridge &operator=(const AgxVulkanBridge &) = delete;

    MlxAgxTransferMode transfer_mode() const { return mode_; }
    const ChipConfig &chip_config() const { return chip_cfg_; }

    // Called from VulkanAllocator::destroy_buffer() when a VkBuffer is freed.
    void on_buffer_destroy(uint64_t buf_id);

    // Called before an unsupported primitive executes on Vulkan.
    int before_vulkan_op(uint64_t stream_id);

    // Attempt to execute an affine Q4 matmul on AGX.
    // Returns 1 if handled, 0 if unsupported (caller falls back to Vulkan), -1 on error.
    int try_eval_qmm(uint64_t stream_id, const MlxAgxQmmDesc &desc);
    // MoE affine Q4 GatherQMM (SwitchGLU experts).
    int try_eval_gather_qmm(uint64_t stream_id, const MlxAgxGatherQmmDesc &desc);

    // Whole-layer decode ops (same return convention: 1 handled, 0 fallback, -1 error).
    int try_eval_rmsnorm(uint64_t stream_id, const MlxAgxRmsNormDesc &desc);
    int try_eval_elemwise(uint64_t stream_id, const MlxAgxElemwiseDesc &desc);
    int try_eval_rope(uint64_t stream_id, const MlxAgxRopeDesc &desc);
    int try_eval_sdpa_decode(uint64_t stream_id, const MlxAgxSdpaDesc &desc);
    int try_eval_kv_append(uint64_t stream_id, const MlxAgxKvAppendDesc &desc);
    int try_eval_cast(uint64_t stream_id, const MlxAgxCastDesc &desc);
    int try_eval_copy_strided(uint64_t stream_id, const MlxAgxCopyStridedDesc &desc);
    int try_eval_concat(uint64_t stream_id, const MlxAgxCopyStridedDesc *slices, uint32_t num_slices);
    int try_eval_reduce_sum(uint64_t stream_id, const MlxAgxReduceSumDesc &desc);
    int try_eval_softmax(uint64_t stream_id, const MlxAgxSoftmaxDesc &desc);
    int try_eval_argpartition(uint64_t stream_id, const MlxAgxArgPartitionDesc &desc);
    int try_eval_gather_axis(uint64_t stream_id, const MlxAgxGatherAxisDesc &desc);
    int try_eval_conv_dw1d(uint64_t stream_id, const MlxAgxConvDw1dDesc &desc);
    int try_eval_gdn_decode(uint64_t stream_id, const MlxAgxGdnDecodeDesc &desc);

    // Attach an initialized GPU-direct BoltLink comm engine (used by two-Mac TP2
    // and offline mock two-rank bridge tests).
    void attach_comm(std::unique_ptr<AgxCommEngine> comm);
    int comm_rank() const;

    // Execute a two-rank all_sum or all_gather directly inside the open AGX
    // hardware queue with zero Vulkan handoffs around the collective.
    int try_eval_all_sum(uint64_t stream_id, const MlxAgxAllSumDesc &desc);
    int try_eval_all_gather(uint64_t stream_id, const MlxAgxAllGatherDesc &desc);

    bool barrier_elision_active() const { return elide_barriers_; }

    // Flush open AGX work on stream (gpu::finalize).
    int finalize_stream(uint64_t stream_id);

    // Drain all pending AGX work on stream (gpu::synchronize).
    int synchronize_stream(uint64_t stream_id);

    // Explicit idle release pass independent of stream presence (A.4).
    // Returns remaining pinned DMA-BUF handle count (>= 0), or -1 on fault.
    int drain_pending_releases();

    MlxAgxBridgeStats stats() const;

private:
    enum class StreamOwner : uint8_t {
        Idle = 0,
        Vulkan,
        Agx,
    };

    struct VaInterval {
        uint64_t lo{0};
        uint64_t hi{0};
    };

    struct OpFootprint {
        bool opaque{true};
        std::vector<VaInterval> reads;
        std::vector<VaInterval> writes;
    };

    struct PendingStep {
        const LoadedKernel *kernel{nullptr};
        struct ba_args args{};
        OpFootprint fp{};
    };

    struct StreamState {
        StreamOwner owner{StreamOwner::Idle};
        bool agx_recording{false};
        bool agx_in_flight{false};
        unsigned open_first_slot{0};
        unsigned open_count{0};
        int pending_in_sync_fd{-1}; // Exported by Vulkan, consumed by next AGX submit
        bool has_pending{false};
        PendingStep pending{};
        std::vector<VaInterval> active_reads;
        std::vector<VaInterval> dirty_writes;
        std::vector<struct ba_span> pending_spans;
        // Count of peer-waiting `comm_wait` dispatches currently queued across
        // `pending_spans`. Enforced <= 1 per GPU submission so a single 2s
        // hardware fence never holds multiple cross-Mac waits.
        uint32_t pending_comm_waits{0};
        // Highest comm_enqueued_seq_ recorded in this stream's unsubmitted pending_spans.
        uint64_t pending_comm_seq{0};
        // Latched true if a submission on this stream failed (even if recovery
        // drain succeeded cleanly). Prevents silently swallowing dropped work
        // on a subsequent synchronize_stream / before_vulkan_op / try_eval (A.3).
        bool submit_faulted{false};
    };

    struct CachedDmaBuf {
        uint64_t gpu_va{0};
        size_t aligned_bytes{0};
        uint32_t handle{0};
        uint64_t last_use_seq{0};
    };

    struct CachedStagedBuf {
        AgxBuffer buf{};
        size_t alloc_bytes{0};
    };

    static size_t align_page(size_t bytes);
    static const char *q4_kernel_for(int dtype);
    static const char *q8_kernel_for(int dtype);
    static const char *gather_q4_kernel_for(int dtype);
    static const char *rmsnorm_kernel_for(int dtype);
    static const char *elemwise_kernel_for(int dtype);
    static const char *rope_kernel_for(int dtype);
    static const char *sdpa_kernel_for(int dtype, uint32_t head_dim, bool split_p1, bool split_merge);
    static const char *sdpa_gqa4_kernel_for(int dtype);
    static bool add_va_interval(std::vector<VaInterval> &out, uint64_t va, size_t bytes);
    static bool intervals_overlap(const std::vector<VaInterval> &a, const std::vector<VaInterval> &b);

    bool any_stream_recording_locked() const;
    bool comm_needs_verify_locked() const
    {
        return comm_ && (comm_enqueued_seq_ > comm_verified_seq_ || comm_->has_fault());
    }
    // Close any open recording span on streams other than `except_stream_id`
    // (or all streams when `except_stream_id == UINT64_MAX`) so at most one
    // stream ever owns agx-runtime's single recording cursor at a time.
    int close_all_recording_spans_locked(uint64_t except_stream_id = UINT64_MAX);
    // Flush any other stream with unsubmitted spans so cross-stream collectives
    // enter the single hardware FIFO in strict sequence order (§4).
    int flush_other_streams_locked(const StreamState *keep);
    // Zero-cost slot reset when the GPU queue is already idle and no stream is recording.
    void maybe_reset_idle_slots_locked();

    // Record one dispatch into the active AGX CDM stream on `st` (DMABUF_SYNCFD mode).
    int record_on_stream_locked(
        uint64_t stream_id,
        StreamState &st,
        const char *kname,
        const struct ba_args &args)
    {
        return record_on_stream_locked(stream_id, st, kname, args, OpFootprint{});
    }
    int record_on_stream_locked(
        uint64_t stream_id,
        StreamState &st,
        const char *kname,
        const struct ba_args &args,
        OpFootprint fp);

    // Close any open compute recording span into st.pending_spans without submitting.
    int close_recording_span_locked(StreamState &st);

    // Record a control stream (e.g. comm copy/mark or wait/add) onto the shared
    // AGX slot ring; when `cut_now` is true, submits all st.pending_spans in one
    // ba_queue_many() ioctl so the host sees comm_mark immediately.
    int submit_control_batch_locked(
        StreamState &st,
        const std::vector<AgxDevice::Dispatch> &dispatches,
        bool cut_now);

    // Flush all open recording streams, drain GPU work, reset slot cursor, and
    // retry any deferred DMA-BUF releases.
    int drain_gpu_locked();
    int flush_and_drain_all_locked();

    // Retry any deferred ba_release_dmabuf pairs once GPU work is drained.
    void drain_destroyed_ids_locked();
    void retry_pending_releases_locked();
    void flush_idle_releases_locked(bool warn_if_remaining);

    // Resolve a VulkanBuffer to an AGX GPU VA (lazy DMA-BUF import with cache).
    // Returns true on success and populates `*out_va` (with `desc.byte_offset`).
    // On failure, if `out_err` is non-null, writes a positive errno cause.
    bool resolve_dmabuf_va_locked(
        const MlxAgxBufferDesc &desc, uint64_t *out_va, int *out_err = nullptr);

    // Flush any open AGX CDM batch on `st`, exporting an optional `out_sync_fd`.
    int flush_agx_batch_locked(StreamState &st, bool export_sync_fd, int *out_sync_fd);

    // Transition stream from Vulkan -> AGX if needed.
    int transition_vk_to_agx_locked(uint64_t stream_id, StreamState &st);

    // Transition stream from AGX -> Vulkan if needed.
    int transition_agx_to_vk_locked(uint64_t stream_id, StreamState &st);

    // Execute QMM via StagedUma fallback when DMA-BUF interop is not wired.
    int eval_qmm_staged_uma_locked(uint64_t stream_id, StreamState &st, const MlxAgxQmmDesc &desc);

    std::shared_ptr<AgxDevice> dev_;
    ChipConfig chip_cfg_;
    MlxAgxVulkanCallbacks vk_cbs_{};
    AgxInteropOps interop_{};
    MlxAgxTransferMode mode_{MLX_AGX_MODE_STAGED_UMA};

    mutable std::mutex mutex_;
    // Leaf mutex for on_buffer_destroy() (invoked while VulkanAllocator::mutex_
    // is held). Never acquires mutex_ or invokes callbacks: strict lock order is
    // AgxVulkanBridge::mutex_ -> VulkanAllocator::mutex_ -> destroy_mu_.
    std::mutex destroy_mu_;
    std::atomic<bool> has_destroyed_ids_{false};
    std::vector<uint64_t> destroyed_ids_;
    std::unordered_map<uint64_t, StreamState> streams_;
    std::unordered_map<uint64_t, CachedDmaBuf> dmabuf_cache_;
    std::unordered_map<uint64_t, CachedStagedBuf> staged_weight_cache_;
    AgxBuffer sdpa_scratch_out_{};
    AgxBuffer sdpa_scratch_ml_{};
    AgxBuffer gdn_gates_scratch_{};

    // Pairs whose ba_release_dmabuf returned non-zero; retained and retried after drain.
    std::vector<std::pair<uint64_t, uint32_t>> pending_releases_;

    std::unique_ptr<AgxCommEngine> comm_;
    // Monotonic per-control-batch collective sequence vs last verified drain.
    // Re-armed on every control chunk AFTER any capacity flush/drain so an
    // internal drain can never clear verification for a newly recorded chunk (B.6).
    uint64_t comm_enqueued_seq_{0};
    uint64_t comm_submitted_seq_{0};
    uint64_t comm_verified_seq_{0};
    // Latched true if GPU drain ever fails or leaves a live fence behind:
    // refuses further slot reuse, DMA-BUF unmaps, or submissions (§8).
    bool device_faulted_{false};
    bool elide_barriers_{false};
    bool defer_comm_{true};
    bool timing_enabled_{false};
    uint64_t record_ns_{0};
    uint64_t submit_ns_{0};
    uint64_t drain_ns_{0};
    uint64_t vk_handoff_ns_{0};
    uint64_t dmabuf_import_ns_{0};
    uint64_t dmabuf_release_ns_{0};
    uint64_t sdpa_gqa4_dispatches_{0};
    uint64_t sdpa_split_dispatches_{0};
    uint64_t q8_dispatches_{0};
    uint64_t gather_qmm_dispatches_{0};
    uint64_t cast_dispatches_{0};
    uint64_t copy_strided_dispatches_{0};
    uint64_t reduce_sum_dispatches_{0};
    uint64_t softmax_dispatches_{0};
    uint64_t argpart_dispatches_{0};
    uint64_t gather_ax_dispatches_{0};
    uint64_t conv_dw1d_dispatches_{0};
    uint64_t gdn_dispatches_{0};

    unsigned next_slot_{0};
    unsigned slot_capacity_{4096};
    uint64_t use_seq_{0};
    MlxAgxBridgeStats stats_{};
};

} // namespace mlx_agx
