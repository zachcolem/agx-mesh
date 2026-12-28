// SPDX-License-Identifier: MIT
//
// Versioned plain-C ABI between the private omarchy-mlx overlay hook and
// libmlx-agx.so. omarchy-mlx opens libmlx-agx.so lazily via dlopen() ONLY
// when MLX_AGX=1, so stock omarchy-mlx carries zero link dependency on
// agx-mesh and zero overhead when disabled.
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ABI v2 adds MlxAgxBridgeStats::pending_dmabuf_releases, MlxAgxAllGatherDesc::dtype,
// and MlxAgxBridgeV1::drain_pending_releases; v1 and v2 hooks/libraries reject each other.
#define MLX_AGX_BRIDGE_ABI_VERSION 2u

enum MlxAgxDtype {
    MLX_AGX_DTYPE_UNKNOWN = 0,
    MLX_AGX_DTYPE_F32 = 1,
    MLX_AGX_DTYPE_BF16 = 2,
    MLX_AGX_DTYPE_F16 = 3,
    MLX_AGX_DTYPE_U32 = 4,
};

enum MlxAgxTransferMode {
    // Zero-copy DMA-BUF import + async SYNC_FD handoff (preferred hardware path
    // once agx-runtime exposes ba_import_dmabuf / ba_queue_many_sync).
    MLX_AGX_MODE_DMABUF_SYNCFD = 1,
    // Coherent UMA staged bridge using unmodified agx-runtime C API
    // (weight buffers cached once in AGX GPU VM; activations/outputs staged
    // across coherent UMA pointers; Vulkan drained at region boundary).
    MLX_AGX_MODE_STAGED_UMA = 2,
};

// Descriptor for a single tensor backed by an omarchy-mlx VulkanBuffer.
struct MlxAgxBufferDesc {
    uint64_t buf_id;      // Unique handle (e.g. (uint64_t)(uintptr_t)VkBuffer)
    void *cpu_ptr;        // Mapped coherent UMA pointer (nullable in pure DMA-BUF mode)
    size_t alloc_bytes;   // Full VkDeviceMemory allocation size
    size_t byte_offset;   // Sub-buffer view offset in bytes
    size_t view_bytes;    // Active tensor span in bytes
    int is_immutable;     // Hint: weights / scales / biases eligible for GPU-VM caching
    int is_device_local;  // Non-host-visible VRAM (requires DMA-BUF; cannot use UMA stage)
};

struct MlxAgxQmmDesc {
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t bits;
    uint32_t group_size;
    int transpose;
    int dtype; // enum MlxAgxDtype
    struct MlxAgxBufferDesc x;
    struct MlxAgxBufferDesc w;
    struct MlxAgxBufferDesc scales;
    struct MlxAgxBufferDesc biases;
    struct MlxAgxBufferDesc out;
};

struct MlxAgxGatherQmmDesc {
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t num_experts;    // Leading dimension E of w/scales/biases
    uint32_t num_batches;    // Number of gathered (lhs_idx, rhs_idx) pairs (e.g. top_k=8)
    uint32_t bits;
    uint32_t group_size;
    int transpose;
    int lhs_is_broadcast;    // 1 if lhs_idx is a single broadcast scalar (strides all 0)
    int dtype;               // enum MlxAgxDtype
    struct MlxAgxBufferDesc x;
    struct MlxAgxBufferDesc w;
    struct MlxAgxBufferDesc scales;
    struct MlxAgxBufferDesc biases;
    struct MlxAgxBufferDesc lhs_idx;
    struct MlxAgxBufferDesc rhs_idx;
    struct MlxAgxBufferDesc out;
};

struct MlxAgxAllSumDesc {
    uint64_t count;
    int dtype; // enum MlxAgxDtype
    struct MlxAgxBufferDesc in_buf;
    struct MlxAgxBufferDesc out_buf;
};

struct MlxAgxAllGatherDesc {
    uint64_t in_bytes; // Must be multiple of 2; out_buf holds 2 * in_bytes
    struct MlxAgxBufferDesc in_buf;
    struct MlxAgxBufferDesc out_buf;
    int dtype; // enum MlxAgxDtype (or non-colliding dtype tag for wire validation)
};

struct MlxAgxRmsNormDesc {
    uint32_t num_rows;
    uint32_t dim;
    float eps;
    int has_weight;        // 0=none, 1=vector[dim], 2=scalar[1]
    uint32_t x_row_stride; // 0 -> contiguous (= dim)
    int dtype;             // enum MlxAgxDtype
    struct MlxAgxBufferDesc x;
    struct MlxAgxBufferDesc weight; // ignored if has_weight == 0
    struct MlxAgxBufferDesc out;
};

enum MlxAgxElemwiseOp {
    MLX_AGX_ELEM_ADD = 0,
    MLX_AGX_ELEM_MUL = 1,
    MLX_AGX_ELEM_SWIGLU = 2,
    MLX_AGX_ELEM_SILU = 3,
    MLX_AGX_ELEM_SIGMOID = 4,
    MLX_AGX_ELEM_DIV = 5,
};

enum MlxAgxBcastMode {
    MLX_AGX_BCAST_NONE = 0,       // idx
    MLX_AGX_BCAST_SCALAR = 1,     // 0
    MLX_AGX_BCAST_REPEAT = 2,     // idx / inner_dim
    MLX_AGX_BCAST_TILE = 3,       // idx % inner_dim
};

struct MlxAgxElemwiseDesc {
    uint32_t count;
    int op;    // enum MlxAgxElemwiseOp
    int dtype; // enum MlxAgxDtype
    uint32_t a_mode;    // enum MlxAgxBcastMode
    uint32_t b_mode;    // enum MlxAgxBcastMode
    uint32_t inner_dim; // used when a_mode or b_mode >= 2
    struct MlxAgxBufferDesc a;
    struct MlxAgxBufferDesc b; // ignored for unary ops (SILU, SIGMOID)
    struct MlxAgxBufferDesc out;
};

struct MlxAgxRopeDesc {
    uint32_t batch_heads;
    uint32_t seq_len;
    uint32_t head_dim;
    uint32_t rope_dims;
    uint32_t offset;
    int traditional;
    float base;
    float scale;
    int dtype; // enum MlxAgxDtype
    struct MlxAgxBufferDesc x;
    struct MlxAgxBufferDesc out;
};

struct MlxAgxSdpaDesc {
    uint32_t batch;
    uint32_t n_q_heads;
    uint32_t n_kv_heads;
    uint32_t kv_len;
    uint32_t kv_stride;
    uint32_t head_dim;
    float scale;
    int dtype; // enum MlxAgxDtype
    struct MlxAgxBufferDesc q;
    struct MlxAgxBufferDesc k;
    struct MlxAgxBufferDesc v;
    struct MlxAgxBufferDesc out;
};

struct MlxAgxKvAppendDesc {
    uint32_t batch_heads;
    uint32_t t_upd;
    uint32_t head_dim;
    uint32_t dst_head_stride; // elements per (batch, head) slice in dst cache
    uint32_t dst_pos_offset;  // start_pos * head_dim in elements
    uint32_t elem_bytes;      // 2 (bf16/f16) or 4 (f32)
    struct MlxAgxBufferDesc src;
    struct MlxAgxBufferDesc dst;
};

struct MlxAgxCastDesc {
    uint32_t count;
    int src_dtype; // enum MlxAgxDtype
    int dst_dtype; // enum MlxAgxDtype
    struct MlxAgxBufferDesc src;
    struct MlxAgxBufferDesc dst;
};

struct MlxAgxCopyStridedDesc {
    uint32_t rows;
    uint32_t cols;
    uint32_t src_stride; // elements
    uint32_t dst_stride; // elements
    uint32_t elem_bytes; // 2 or 4
    struct MlxAgxBufferDesc src;
    struct MlxAgxBufferDesc dst;
};

struct MlxAgxReduceSumDesc {
    uint32_t outer;
    uint32_t reduce_len;
    uint32_t inner; // 1 for last-axis row reduction; >1 for middle-axis reduction
    int dtype;      // enum MlxAgxDtype
    struct MlxAgxBufferDesc x;
    struct MlxAgxBufferDesc out;
};

struct MlxAgxSoftmaxDesc {
    uint32_t outer;
    uint32_t dim;
    int dtype; // enum MlxAgxDtype
    struct MlxAgxBufferDesc x;
    struct MlxAgxBufferDesc out;
};

struct MlxAgxArgPartitionDesc {
    uint32_t outer;
    uint32_t dim; // <= 512
    int dtype;    // enum MlxAgxDtype
    struct MlxAgxBufferDesc x;
    struct MlxAgxBufferDesc out_idx; // uint32[outer, dim]
};

struct MlxAgxGatherAxisDesc {
    uint32_t outer;
    uint32_t in_cols;
    uint32_t out_cols;
    int idx_signed; // 1 for int32, 0 for uint32
    int dtype;      // enum MlxAgxDtype
    struct MlxAgxBufferDesc x;
    struct MlxAgxBufferDesc idx;
    struct MlxAgxBufferDesc out;
};

struct MlxAgxConvDw1dDesc {
    uint32_t channels;
    uint32_t k_size;
    uint32_t t_out;
    int dtype; // enum MlxAgxDtype
    struct MlxAgxBufferDesc x;
    struct MlxAgxBufferDesc w;
    struct MlxAgxBufferDesc out;
};

struct MlxAgxGdnDecodeDesc {
    uint32_t batch;
    uint32_t hk;
    uint32_t hv;
    uint32_t dk;       // 128
    uint32_t dv;       // 128
    int raw_gates;     // 1 = (a_in, b_in, A_log, dt_bias), 0 = precomputed (g, beta)
    int alog_is_f32;   // 1 if A_log is float32, 0 if bfloat16
    int state_is_bf16; // 1 if s_in/s_out are bfloat16, 0 if float32
    struct MlxAgxBufferDesc q;
    struct MlxAgxBufferDesc k;
    struct MlxAgxBufferDesc v;
    struct MlxAgxBufferDesc a_or_g;
    struct MlxAgxBufferDesc b_or_beta;
    struct MlxAgxBufferDesc a_log;   // used when raw_gates == 1
    struct MlxAgxBufferDesc dt_bias; // used when raw_gates == 1
    struct MlxAgxBufferDesc s_in;    // float32[B, Hv, Dv, Dk]
    struct MlxAgxBufferDesc y_out;   // bfloat16[B, 1, Hv, Dv]
    struct MlxAgxBufferDesc s_out;   // float32[B, Hv, Dv, Dk]
};

// Callbacks provided by the omarchy-mlx Vulkan host side so libmlx-agx.so never
// links libvulkan directly.
struct MlxAgxVulkanCallbacks {
    void *user_ctx;
    // Export a DMA-BUF fd for the VulkanBuffer identified by `buf_id`.
    // Returns a new owned fd >= 0 on success, or -1 if unavailable.
    int (*export_dmabuf)(void *user_ctx, uint64_t buf_id);
    // Flush any open Vulkan command buffer on `stream_id` and export a binary
    // SYNC_FD representing its completion.
    // Returns fd >= 0 if GPU work is pending; -2 if stream had no pending work;
    // -1 on error (caller falls back to wait_idle).
    int (*vk_flush_export_sync_fd)(void *user_ctx, uint64_t stream_id);
    // Import an AGX completion SYNC_FD (`sync_fd`, ownership transferred) into
    // Vulkan and enqueue a GPU-side semaphore wait on `stream_id`.
    // Returns 0 on success, non-zero on error.
    int (*vk_enqueue_wait_sync_fd)(void *user_ctx, uint64_t stream_id, int sync_fd);
    // Synchronous fallback: flush and wait for Vulkan stream `stream_id` to go idle.
    int (*vk_wait_stream_idle)(void *user_ctx, uint64_t stream_id);
};

struct MlxAgxBridgeStats {
    uint64_t agx_qmm_dispatches;
    uint64_t agx_layer_op_dispatches;
    uint64_t agx_allsum_dispatches;
    uint64_t vk_fallbacks;
    uint64_t vk_to_agx_handoffs;
    uint64_t agx_to_vk_handoffs;
    uint64_t agx_submits;
    uint64_t agx_drains;
    uint64_t dmabuf_imports;
    uint64_t dmabuf_cache_hits;
    uint64_t dmabuf_evictions;
    uint64_t sync_fd_exports;
    uint64_t sync_fd_imports;
    uint64_t staged_weight_uploads;
    uint64_t staged_weight_hits;
    uint64_t barriers_elided;
    uint64_t idle_slot_resets;
    uint64_t pending_dmabuf_releases;
};

typedef struct MlxAgxBridgeContext MlxAgxBridgeContext;

struct MlxAgxBridgeV1 {
    uint32_t abi_version;
    uint32_t struct_size;

    // Create / destroy a bridge instance bound to a kernel pack and Vulkan callbacks.
    MlxAgxBridgeContext *(*create)(
        const char *pack_path,
        uint32_t chip_id,
        uint32_t active_cores,
        const struct MlxAgxVulkanCallbacks *vk_cbs);
    void (*destroy)(MlxAgxBridgeContext *ctx);

    // Query active transfer mode (MLX_AGX_MODE_DMABUF_SYNCFD or MLX_AGX_MODE_STAGED_UMA).
    int (*transfer_mode)(const MlxAgxBridgeContext *ctx);

    // Notify bridge that a VulkanBuffer is about to be destroyed so any imported
    // DMA-BUF or cached GPU-VM weight copy is cleanly unbound and freed.
    void (*on_buffer_destroy)(MlxAgxBridgeContext *ctx, uint64_t buf_id);

    // Called immediately before an unsupported primitive executes on Vulkan.
    // Transitions stream ownership from AGX -> Vulkan (flushing open AGX CDM
    // stream and handing an async SYNC_FD to Vulkan, or draining in UMA mode).
    // Returns 0 on success, non-zero on error.
    int (*before_vulkan_op)(MlxAgxBridgeContext *ctx, uint64_t stream_id);

    // Attempt to execute an affine quantized matmul on AGX.
    // Returns:
    //   1  -> handled by AGX (caller skips Vulkan lowering)
    //   0  -> unsupported shape/dtype/layout; fallback to Vulkan cleanly
    //  -1  -> runtime error (caller should surface error or abort)
    int (*try_eval_qmm)(
        MlxAgxBridgeContext *ctx,
        uint64_t stream_id,
        const struct MlxAgxQmmDesc *desc);

    // Flush open AGX work on `stream_id` (e.g. gpu::finalize).
    // If Vulkan may consume outputs next, exports SYNC_FD to Vulkan.
    int (*finalize_stream)(MlxAgxBridgeContext *ctx, uint64_t stream_id);

    // Drain all pending AGX work on `stream_id` until host-visible (gpu::synchronize).
    int (*synchronize_stream)(MlxAgxBridgeContext *ctx, uint64_t stream_id);

    // Copy current bridge telemetry counters.
    void (*get_stats)(const MlxAgxBridgeContext *ctx, struct MlxAgxBridgeStats *out);

    // Whole-layer decode residency ops (return 1 handled, 0 fallback, -1 error).
    int (*try_eval_rmsnorm)(
        MlxAgxBridgeContext *ctx,
        uint64_t stream_id,
        const struct MlxAgxRmsNormDesc *desc);
    int (*try_eval_elemwise)(
        MlxAgxBridgeContext *ctx,
        uint64_t stream_id,
        const struct MlxAgxElemwiseDesc *desc);
    int (*try_eval_rope)(
        MlxAgxBridgeContext *ctx,
        uint64_t stream_id,
        const struct MlxAgxRopeDesc *desc);
    int (*try_eval_sdpa_decode)(
        MlxAgxBridgeContext *ctx,
        uint64_t stream_id,
        const struct MlxAgxSdpaDesc *desc);
    int (*try_eval_kv_append)(
        MlxAgxBridgeContext *ctx,
        uint64_t stream_id,
        const struct MlxAgxKvAppendDesc *desc);
    // Two-Mac BoltLink GPU-direct all_sum inside the open AGX stream
    // (0 mid-layer Vulkan handoffs when previous/next ops stay on AGX).
    int (*try_eval_all_sum)(
        MlxAgxBridgeContext *ctx,
        uint64_t stream_id,
        const struct MlxAgxAllSumDesc *desc);
    // MoE affine 4-bit GatherQMM (SwitchGLU experts in Qwen3.6/Qwen3-MoE).
    int (*try_eval_gather_qmm)(
        MlxAgxBridgeContext *ctx,
        uint64_t stream_id,
        const struct MlxAgxGatherQmmDesc *desc);
    // Two-Mac BoltLink GPU-direct all_gather inside the open AGX stream
    // (supports stock mlx-lm sharded lm_head gather_last_axis on Qwen3.5/3.6).
    int (*try_eval_all_gather)(
        MlxAgxBridgeContext *ctx,
        uint64_t stream_id,
        const struct MlxAgxAllGatherDesc *desc);
    // Generic MoE / hybrid residency ops (AsType, CopyStrided/Concat, ReduceSum,
    // Softmax, ArgPartition, GatherAxis, Depthwise Conv1d, GatedDeltaUpdate).
    int (*try_eval_cast)(
        MlxAgxBridgeContext *ctx,
        uint64_t stream_id,
        const struct MlxAgxCastDesc *desc);
    int (*try_eval_copy_strided)(
        MlxAgxBridgeContext *ctx,
        uint64_t stream_id,
        const struct MlxAgxCopyStridedDesc *desc);
    int (*try_eval_reduce_sum)(
        MlxAgxBridgeContext *ctx,
        uint64_t stream_id,
        const struct MlxAgxReduceSumDesc *desc);
    int (*try_eval_softmax)(
        MlxAgxBridgeContext *ctx,
        uint64_t stream_id,
        const struct MlxAgxSoftmaxDesc *desc);
    int (*try_eval_argpartition)(
        MlxAgxBridgeContext *ctx,
        uint64_t stream_id,
        const struct MlxAgxArgPartitionDesc *desc);
    int (*try_eval_gather_axis)(
        MlxAgxBridgeContext *ctx,
        uint64_t stream_id,
        const struct MlxAgxGatherAxisDesc *desc);
    int (*try_eval_conv_dw1d)(
        MlxAgxBridgeContext *ctx,
        uint64_t stream_id,
        const struct MlxAgxConvDw1dDesc *desc);
    int (*try_eval_gdn_decode)(
        MlxAgxBridgeContext *ctx,
        uint64_t stream_id,
        const struct MlxAgxGdnDecodeDesc *desc);
    // Query attached BoltLink rank (0 or 1), or -1 if no comm engine is active (§11).
    int (*comm_rank)(const MlxAgxBridgeContext *ctx);
    // Atomic multi-slice concatenation: validates and imports ALL slice buffers
    // before recording ANY dispatch so fallback leaves zero partial writes (§15).
    int (*try_eval_concat)(
        MlxAgxBridgeContext *ctx,
        uint64_t stream_id,
        const struct MlxAgxCopyStridedDesc *slices,
        uint32_t num_slices);
    // Explicit idle release pass independent of stream presence (A.4).
    // Returns number of DMA-BUF handles still pinned (>= 0), or -1 on fault.
    int (*drain_pending_releases)(MlxAgxBridgeContext *ctx);
};

// Symbol looked up via dlsym(handle, "mlx_agx_bridge_v1").
const struct MlxAgxBridgeV1 *mlx_agx_bridge_v1(void);

#ifdef __cplusplus
}
#endif
