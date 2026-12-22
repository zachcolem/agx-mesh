/* SPDX-License-Identifier: MIT */
#pragma once
#include "layout.h"

/* Direct grids for the dense Qwen3-32B checkpoint. Each dispatch has its
 * own uniform storage, including repeated uses of the same shader. */
#define D_MODEL 5120u
#define D_HIDDEN 25600u
#define D_HEAD_DIM 128u
#define D_QUERY 8192u
#define D_KV 1024u
#define D_VOCAB 151936u
#define D_LAYERS 64u
#define D_CONTEXT 32768u
/* G16S decodes four of the eight queries for each KV head per subgroup.
 * G13S keeps one query per subgroup. Regenerate the full and TP grids together. */
#define D_GQA_LOG 2u
#define D_SPLIT_LOG 6u
#define D_SPLITS (1u << D_SPLIT_LOG)
#define D_PART (D_HEAD_DIM + 4) /* vector + max, denominator, alignment */
#define D_RMS_GROUPS (D_MODEL / 32u)
/* Prompt processing runs one bounded submission per layer. Each GEMM
 * subgroup writes 32 tokens by 32 output columns. */
#define D_BATCH 512u
#define D_MM(X, name, k, n) \
    X(PACK_##name, (n) * (k) / 16) X(MM_##name, D_BATCH * (n) / 32)
#define P_SLOTS(X) \
    X(P_EMBED, D_BATCH * D_MODEL) X(P_IN, D_BATCH * D_MODEL / 2) \
    D_MM(X, Q, D_MODEL, D_QUERY) D_MM(X, K, D_MODEL, D_KV) D_MM(X, V, D_MODEL, D_KV) \
    X(P_ROPE, D_BATCH * (D_QUERY + D_KV) / 4) X(P_STORE, D_BATCH * D_KV / 2) \
    X(P_CACHE, D_BATCH * D_KV / 2) X(P_ATTEND, D_BATCH / 8 * (D_QUERY / D_HEAD_DIM) * 32) \
    D_MM(X, O, D_QUERY, D_MODEL) X(P_RES1, D_BATCH * D_MODEL) \
    X(P_POST, D_BATCH * D_MODEL / 2) \
    D_MM(X, GATE, D_MODEL, D_HIDDEN) D_MM(X, UP, D_MODEL, D_HIDDEN) \
    X(P_SWIGLU, D_BATCH * D_HIDDEN / 2) D_MM(X, DOWN, D_HIDDEN, D_MODEL) \
    X(P_RES2, D_BATCH * D_MODEL)
#define D_SLOTS(X) \
    X(EMBED, D_MODEL) \
    X(IN_NORM, D_MODEL / 2) \
    X(QKV, (D_QUERY + 2 * D_KV) / 2 * 32) \
    X(QK_ROPE, (D_QUERY + D_KV) / 4) \
    X(ATTEND, D_QUERY / 4 * D_SPLITS) X(MERGE, D_QUERY / 4) X(O, D_MODEL / 2 * 32) X(RES1, D_MODEL) \
    X(POST_NORM, D_MODEL / 2) \
    X(MLP_UP, D_HIDDEN / 2 * 32) \
    X(DOWN, D_MODEL / 2 * 32) X(RES2, D_MODEL) \
    X(FINAL_NORM, D_MODEL / 2) X(HEAD, D_VOCAB / 2 * 32) \
    X(MAX_PART, D_VOCAB) X(MAX_ID, 32) \
    X(WAIT, 32) X(MARK, 32) P_SLOTS(X)
#define D_ID(name, count) D_##name,
enum decode_op { D_SLOTS(D_ID) D_COUNT };
#undef D_ID

/* Shared per-step state read by all decode shaders so 64 layers run in one submit. */
struct decode_state {
    uint32_t layer;
    uint32_t position;
    uint32_t token;
    uint32_t flags;       /* bit 0: TP mode (O/DOWN emit FP32, not BF16) */
    uint32_t q_rows;      /* D_QUERY (single-GPU) or D_QUERY/2 (TP2) */
    uint32_t kv_rows;     /* D_KV (single-GPU) or D_KV/2 (TP2) */
    uint32_t kv_stride;   /* position * D_KV * sizeof(uint16_t) */
    uint32_t residual;    /* written by D_RES2 lane 0 to layer + 1 */
    float freq[D_HEAD_DIM / 2];
    float rms_part[D_RMS_GROUPS];
    /* GPU-direct tensor parallel (flags bit 1). O and DOWN write reduction
     * sync_next into the transmit buffer. WAIT polls that reduction's
     * doorbell, then publishes it as sync for the residual that follows. */
    uint32_t sync;
    uint32_t sync_next;
    uint32_t epoch;       /* doorbell value for reduction s is epoch + s */
    uint32_t wait_fail;   /* reduction + 1 whose doorbell never arrived */
    uint64_t link_tx, link_rx, bells;
    uint32_t spin, scratch;
    /* Prompt processing. */
    uint32_t batch, ids[D_BATCH];
    uint64_t last_hidden;
};
#define D_SYNCS (2u * D_LAYERS)
#define D_SLICE_BYTES (D_MODEL * 4u)
/* Every doorbell poll reads a line the GPU has not touched in this
 * submission: its cache does not observe CPU stores to a line it holds. */
#define D_BELL_LINES 128u
#define D_BELL_STRIDE 128u
static_assert(offsetof(struct decode_state, link_tx) == 944 && offsetof(struct decode_state, batch) == 976,
              "decode_state direct fields");

/* Per-layer weight, norm and KV cache pointers indexed by state.layer. */
struct layer_desc {
    uint64_t q_w, q_p;
    uint64_t k_w, k_p;
    uint64_t v_w, v_p;
    uint64_t o_w, o_p;
    uint64_t gate_w, gate_p;
    uint64_t up_w, up_p;
    uint64_t down_w, down_p;
    uint64_t in_norm, post_norm, q_norm, k_norm;
    uint64_t k_cache, v_cache;
    uint32_t words_qkv;
    uint32_t words_o;
    uint32_t words_mlp;
    uint32_t words_down;
    uint64_t pad[2];
};
static_assert(sizeof(struct layer_desc) == 192, "layer_desc stride");
static_assert(offsetof(struct decode_state, freq) == 32 &&
              offsetof(struct decode_state, rms_part) == 288, "decode_state layout");

/* A single temporary FP16 tile buffer services every projection in sequence.
 * Unpack each layer from the same Q4 bindings used at decode time. */
struct prompt_buffers {
    float h[D_BATCH][D_MODEL], rms[D_BATCH][D_RMS_GROUPS];
    float q[D_BATCH][D_QUERY], k[D_BATCH][D_KV], v[D_BATCH][D_KV];
    float rotated[D_BATCH][D_QUERY], proj[D_BATCH][D_MODEL];
    float gate[D_BATCH][D_HIDDEN], up[D_BATCH][D_HIDDEN];
    uint32_t act[D_BATCH][D_HIDDEN / 2];
    uint32_t mat[D_HIDDEN][D_MODEL / 2];
    uint32_t keys[D_CONTEXT][D_KV / 2], vals[D_CONTEXT][D_KV / 2];
};

struct decode_slot {
    struct q4_arguments args;
    alignas(64) uint8_t usc[64];
    alignas(128) uint8_t code[12288];
    alignas(128) uint8_t ioto[512];
};

/* Starts immediately after the existing text page. */
#define D_STREAM_BYTES (48u * 1024u)
struct decode_image {
    struct decode_slot slot[D_COUNT];
    alignas(256) uint8_t stream[2][D_STREAM_BYTES];
};
static_assert(sizeof(struct decode_slot) % 128 == 0, "alignment of each shader");
static_assert(offsetof(struct decode_slot, code) == offsetof(struct program, code) &&
              offsetof(struct decode_slot, usc) == offsetof(struct program, usc), "loader offsets");
