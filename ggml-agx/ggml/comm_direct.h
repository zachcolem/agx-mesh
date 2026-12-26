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

// Default agx.c fence wait (AGX_FENCE_WAIT_DEFAULT_MS, matching Aurora's
// compute watchdog) and conservative upper bound per comm_wait idle iteration
// (~26.7 ns measured on M1 Pro; 35 ns covers clock/thermal variance). Both the
// total single-wait budget (<= 78% of fence_wait_ms) and the longest single
// uninterruptible gap between bell/heartbeat polls (<= min(250 ms, fence_wait_ms / 8))
// are enforced after wait-kernel selection in ba_comm_direct_start().
constexpr uint32_t BD_FENCE_WAIT_DEFAULT_MS = 2000;
constexpr uint32_t BD_WAIT_ITER_NS_MAX = 35;
constexpr uint32_t BD_WAIT_BUDGET_PCT = 78;
constexpr uint32_t BD_WAIT_POLL_GAP_MAX_MS = 250;
constexpr uint32_t BD_WAIT_POLL_GAP_DIV = 8;

// Control page, in 32-bit words.
constexpr uint32_t BD_C_OUT_SEQ = 0;       // comm_mark, comm_copy_mark: sequence number whose transmit slot is written
constexpr uint32_t BD_C_FAIL = 32;         // sticky BD_FAIL_* bits
constexpr uint32_t BD_C_FAIL_SEQ = 33;     // sequence number that set them last
constexpr uint32_t BD_C_SPINS = 64;        // doorbell lines the last comm_wait polled
constexpr uint32_t BD_C_POLLED = 65;       // comm_wait_c: waits that saw the ring by loading one line repeatedly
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
constexpr uint32_t BD_P_FINE = 8;          // comm_wait_f: two words, first lines without growth and their idle count
constexpr uint32_t BD_FLAG_ZERO = 1;       // this rank contributes zeros (tensor without COMPUTE)
constexpr uint32_t BD_FLAG_CHECK = 2;

// Check mode: first frame of every exchange, in 32-bit words.
constexpr uint32_t BD_H_MAGIC = 0;
constexpr uint32_t BD_H_SEQ = 1;
constexpr uint32_t BD_H_LEN = 2;
constexpr uint32_t BD_HEADER_MAGIC = 0x48445841u; // "AXDH"

// ba_direct_counters.fast: the mechanisms of the fast chained mode in effect on this rank.
constexpr uint32_t BD_FAST_SCAN = 1;
constexpr uint32_t BD_FAST_MARKLESS = 2;
constexpr uint32_t BD_FAST_WAIT = 4;
constexpr uint32_t BD_FAST_PIN = 8;

// Every field is a setting. ba_direct_default_params() reads the environment:
//   GGML_AGX_COMM_SLOT_BYTES  slot_bytes       GGML_AGX_COMM_RING        ring_slots
//   GGML_AGX_COMM_BELLS       bell_sets        GGML_AGX_COMM_CHECK       check
//   GGML_AGX_COMM_COHERENT    coherent_data    GGML_AGX_COMM_WAIT_LINES  wait_lines
//   GGML_AGX_COMM_WAIT_PAUSE  "n,shift,max"    GGML_AGX_COMM_XCHG_MS     xchg_timeout_ms
//   GGML_AGX_COMM_MARK_MS     mark_timeout_ms  GGML_AGX_COMM_LAND_MS     land_timeout_ms
//   GGML_AGX_COMM_DEAD_ITERS  wait_pause[3]    GGML_AGX_COMM_BEAT_US     beat_us
//   GGML_AGX_COMM_FUSE_MARK   fuse_mark        GGML_AGX_COMM_ONE_SUBMIT  one_submit
//   GGML_AGX_COMM_COHERENT_WAIT  coherent_wait
// The fast chained mode. GGML_AGX_COMM_FAST_CHAIN=1 selects chained submission and all four mechanisms; each
// has a switch of its own, which also works without it (0 or 1; with chained submission only):
//   GGML_AGX_COMM_FAST_SCAN      fast_scan      GGML_AGX_COMM_FAST_MARKLESS  fast_markless
//   GGML_AGX_COMM_FAST_WAIT      fast_wait, "lines,idle" or 1 for 24 lines at the first idle count
//   GGML_AGX_COMM_FAST_PIN       fast_pin
// All of them are local to a rank: the wire is the same, and the peer need not use them.
struct ba_direct_params {
    uint32_t slot_bytes;      // bytes per exchange, multiple of 16384, at most 256 KiB
    uint32_t ring_slots;      // transmit and receive slots each, 2..64
    uint32_t bell_sets;       // doorbell sets, 1..1024 (local, need not match the peer)
    uint32_t check;           // 1: leading {magic, seq, len} frame on every exchange
    uint32_t coherent_data;   // 1: comm_copy_c / comm_add_c
    uint32_t one_submit;      // 1: chained submission, no job boundary between mark and wait (GGML_AGX_COMM_ONE_SUBMIT)
    uint32_t coherent_wait;   // 1: comm_wait_c, which polls one doorbell line (GGML_AGX_COMM_COHERENT_WAIT)
    uint32_t defer;           // 1: deferred submission, one cut between mark and wait (GGML_AGX_COMM_DEFER)
    uint32_t wait_lines;      // 1..BD_BELL_LINES
    uint32_t wait_pause[4];   // first idle count, growth shift (0-31), largest count, idle count without a heartbeat that ends a wait (0: never)
    uint32_t xchg_timeout_ms; // one EXCHANGE_REG
    uint32_t mark_timeout_ms; // host waiting for comm_mark of a queued reduction
    uint32_t land_timeout_ms; // host waiting for a marked slot to be complete
    uint32_t seq_base;        // first sequence number (tests)
    uint32_t large_wire;      // FP32 tensors larger than a slot cross in 0: FP32, 1: f16, 2: bf16 (GGML_AGX_COMM_LARGE_WIRE); must match the peer
    uint32_t beat_us;         // host heartbeat period in microseconds; used when wait_pause[3] != 0 (GGML_AGX_COMM_BEAT_US)
    uint32_t fuse_mark;       // 1: the last copy of a reduction also stores the mark (comm_copy_mark), one launch less per
                              // reduction. Local: needs the kernel in this rank's pack, need not match the peer
    uint32_t fast_scan;       // 1: the host follows a transmit slot sixteen words a step and never looks at a word twice
                              // (comm_fast.h); 0: one sixteen-word look at the whole slot, then word by word from its start
    uint32_t fast_markless;   // 1: no mark at all, neither comm_mark nor comm_copy_mark: the transmit slot itself tells
                              // the host that the copy has run. It takes the place of fuse_mark where both are set
    uint32_t fast_wait[2];    // comm_wait_f: the first [0] doorbell lines pause [1] idle iterations each and do not grow; [0] == 0: off
    uint32_t fast_pin;        // 1: the comm thread keeps to the largest cores this process may use
};
ba_direct_params ba_direct_default_params();
// Idle iterations of one comm_wait that polls all its lines with these settings: the longest a rank's GPU
// waits for the peer before it gives up, in the unit of wait_pause (about 27 ns each on an M1 Pro).
// fine: with the short first lines of fast_wait, which take their share of the lines. 0: invalid settings.
uint64_t ba_direct_wait_budget(const ba_direct_params *p, bool fine);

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
    uint64_t late;          // slots that were not complete at first look: after their mark, or markless after their first word
    uint64_t polled;        // waits comm_wait_c ended by polling one line
    uint64_t jobs;          // GPU submissions of the device since start
    uint64_t flushes;       // chained: of those, made by the comm thread for a mark the peer needs
    bool chained;           // one_submit is in effect on this rank
    uint32_t fast;          // BD_FAST_* in effect on this rank (chained only)
    uint32_t max_spins;     // most doorbell lines a comm_wait polled
    int error;              // 0, or the errno of the first failure
    uint64_t error_seq;
};
bool ba_comm_direct_counters(void *direct_ctx, ba_direct_counters *out);

// Tests route the tb_xdma and DRM ioctls of this file through here (0 or
// -errno). The product leaves it null and calls ioctl(2).
extern int (*ba_comm_direct_ioctl)(int fd, unsigned long request, void *arg);
