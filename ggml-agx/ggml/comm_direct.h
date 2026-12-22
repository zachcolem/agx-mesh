// SPDX-License-Identifier: MIT
// GPU-direct tensor-parallel reduction for ggml-agx: the strong versions of the
// hooks in comm_direct_hooks.h, plus what the kernels (comm.comp) and the
// offline mock (test_comm_direct_mock.cpp) share with comm_direct.cpp.
#pragma once
#include "comm_direct_hooks.h"
#include <cstddef>
#include <cstdint>

// ---- Shared with comm.comp. Change both together. ----
constexpr uint32_t BD_PAGE = 16384;        // Apple silicon page; staging and slots align to it
constexpr uint32_t BD_FRAME = 4096;        // Thunderbolt frame
constexpr uint32_t BD_BELL_LINES = 128;    // doorbell lines per set, one per poll
constexpr uint32_t BD_BELL_STRIDE = 128;   // bytes between lines: each poll reads a new cache line
constexpr uint32_t BD_BELL_SET_BYTES = BD_BELL_LINES * BD_BELL_STRIDE;
constexpr uint32_t BD_EMPTY = 0x7fc0deadu; // content of a transmit slot the GPU has not written yet

// Control page, in 32-bit words.
constexpr uint32_t BD_C_OUT_SEQ = 0;       // comm_mark: sequence number whose transmit slot is written
constexpr uint32_t BD_C_FAIL = 32;         // sticky BD_FAIL_* bits
constexpr uint32_t BD_C_FAIL_SEQ = 33;     // sequence number that set them last
constexpr uint32_t BD_C_SPINS = 64;        // doorbell lines the last comm_wait polled
constexpr uint32_t BD_C_SCRATCH = 96;
constexpr uint32_t BD_C_HOT = 128;         // host constant 1, read in the idle loop
constexpr uint32_t BD_C_ZERO = 129;        // host constant 0, added to the doorbell index
constexpr uint32_t BD_FAIL_WAIT = 1;       // comm_wait polled every line without a ring
constexpr uint32_t BD_FAIL_STALE = 2;      // comm_add (check mode) read an old receive header
constexpr uint32_t BD_FAIL_ABORT = 4;      // comm_wait was released by a host that had already failed
constexpr uint32_t BD_FAIL_DEAD = 8;       // comm_wait saw no host heartbeat for wait_pause[3] idle iterations
constexpr uint32_t BD_BELL_BEAT = 1;       // word of every doorbell line that carries the host heartbeat

// Push block, in 32-bit words.
constexpr uint32_t BD_P_COUNT = 0;
constexpr uint32_t BD_P_FLAGS = 1;
constexpr uint32_t BD_P_SEQ = 2;
constexpr uint32_t BD_P_LINES = 3;
constexpr uint32_t BD_P_PAUSE = 4;         // four words
constexpr uint32_t BD_FLAG_ZERO = 1;       // this rank contributes zeros (tensor without COMPUTE)
constexpr uint32_t BD_FLAG_CHECK = 2;

// Check mode: first frame of every exchange, in 32-bit words.
constexpr uint32_t BD_H_MAGIC = 0;
constexpr uint32_t BD_H_SEQ = 1;
constexpr uint32_t BD_H_LEN = 2;
constexpr uint32_t BD_HEADER_MAGIC = 0x48445841u; // "AXDH"

// Every field is a setting. ba_direct_default_params() reads the environment:
//   GGML_AGX_COMM_SLOT_BYTES  slot_bytes       GGML_AGX_COMM_RING        ring_slots
//   GGML_AGX_COMM_BELLS       bell_sets        GGML_AGX_COMM_CHECK       check
//   GGML_AGX_COMM_COHERENT    coherent_data    GGML_AGX_COMM_WAIT_LINES  wait_lines
//   GGML_AGX_COMM_WAIT_PAUSE  "n,shift,max"    GGML_AGX_COMM_XCHG_MS     xchg_timeout_ms
//   GGML_AGX_COMM_MARK_MS     mark_timeout_ms  GGML_AGX_COMM_LAND_MS     land_timeout_ms
//   GGML_AGX_COMM_DEAD_ITERS  wait_pause[3]    GGML_AGX_COMM_BEAT_US     beat_us
struct ba_direct_params {
    uint32_t slot_bytes;      // bytes per exchange, multiple of 16384, at most 256 KiB
    uint32_t ring_slots;      // transmit and receive slots each, 2..64
    uint32_t bell_sets;       // doorbell sets, 1..1024 (local, need not match the peer)
    uint32_t check;           // 1: leading {magic, seq, len} frame on every exchange
    uint32_t coherent_data;   // 1: comm_copy_c / comm_add_c
    uint32_t one_submit;      // 1: all four kernels of a reduction in one GPU submission (GGML_AGX_COMM_ONE_SUBMIT)
    uint32_t defer;           // 1: deferred submission, one cut between mark and wait (GGML_AGX_COMM_DEFER)
    uint32_t wait_lines;      // 1..BD_BELL_LINES
    uint32_t wait_pause[4];   // first idle count, growth shift (0-31), largest count, idle count without a heartbeat that ends a wait (0: never)
    uint32_t xchg_timeout_ms; // one EXCHANGE_REG
    uint32_t mark_timeout_ms; // host waiting for comm_mark of a queued reduction
    uint32_t land_timeout_ms; // host waiting for a marked slot to be complete
    uint32_t seq_base;        // first sequence number (tests)
    uint32_t large_wire;      // FP32 tensors larger than a slot cross in 0: FP32, 1: f16, 2: bf16 (GGML_AGX_COMM_LARGE_WIRE); must match the peer
    uint32_t beat_us;         // host heartbeat period in microseconds; used when wait_pause[3] != 0 (GGML_AGX_COMM_BEAT_US)
};
ba_direct_params ba_direct_default_params();

// ba_comm_direct_prepare with explicit settings (params == nullptr: defaults).
void *ba_comm_direct_prepare_params(ggml_backend_t backend, int rank, int xdma_fd,
                                    const ba_direct_params *params);

struct ba_direct_counters {
    uint64_t exchanges;     // completed EXCHANGE_REG calls after the hello
    uint64_t gpu;           // of those, GPU-path reductions
    uint64_t host_chunks;   // of those, host-staged chunks
    uint64_t rx_direct;     // frames the controller wrote in place
    uint64_t rx_copied;     // frames copied from the pool
    uint64_t named;         // exchanges whose receive target the previous one named
    uint64_t late;          // marked slots that were not complete at first look
    uint32_t max_spins;     // most doorbell lines a comm_wait polled
    int error;              // 0, or the errno of the first failure
    uint64_t error_seq;
};
bool ba_comm_direct_counters(void *direct_ctx, ba_direct_counters *out);

// Tests route the tb_xdma and DRM ioctls of this file through here (0 or
// -errno). The product leaves it null and calls ioctl(2).
extern int (*ba_comm_direct_ioctl)(int fd, unsigned long request, void *arg);
