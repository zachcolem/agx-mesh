// SPDX-License-Identifier: MIT
// Optional GPU-direct backend communicator hooks (implemented by comm_direct.cpp when linked).
// Weak defaults in comm.cpp keep host-staged builds self-contained.
#pragma once

#include "comm.h"
#include "ggml-backend.h"
#include <cstdint>

struct ba_ring_plan;

extern "C" {

// Register the same staging ring on another cable before group negotiation.
// The hellos use disjoint frames. Install the plan after discovering peers.
bool ba_comm_direct_attach(void *ctx, int fd);
int ba_comm_direct_exchange24_link(void *ctx, unsigned index, const void *tx, void *rx, uint32_t timeout_ms);
void ba_comm_direct_set_ring(void *ctx, const ba_ring_plan *plan);

// Allocate and register the GPU-direct staging buffer on xdma_fd before bootstrap #1.
// Returns an opaque direct context on success and sets *out_slot_bytes and *out_ring_slots;
// returns nullptr to stay on the host-staged communicator.
void *ba_comm_direct_prepare(ggml_backend_t backend, int rank, int xdma_fd,
                             uint32_t *out_slot_bytes, uint32_t *out_ring_slots);

// Exchange exactly 24 bytes (LinkHello) via EXCHANGE_REG out of the direct staging
// control slot after tb_xdma_sync(). Returns 0 on success or -errno.
int ba_comm_direct_exchange24(void *direct_ctx, const void *tx24, void *rx24,
                              uint32_t timeout_ms);

// Called after verify_link_hello() succeeds and BEFORE bootstrap #2 so both ranks
// fold direct-start success into the bootstrap #2 agreement. Return false to abort cleanly.
bool ba_comm_direct_start(void *direct_ctx, bool stats);

// Execute an all-reduce in direct mode (including any EXCHANGE_REG fallback for
// non-F32, non-contiguous, or oversized tensors).
bool ba_comm_direct_allreduce(void *direct_ctx, struct ggml_tensor **tensors);

// What runs on this rank once ba_comm_direct_start() has returned, for tools that compare settings
// (bench_one_submit, through the registry name "ggml_agx_comm_direct_mode"). Bit 0: the GPU-direct reduction;
// bit 1: chained submission; from bit 8: the mechanisms of the fast chained mode in effect (BD_FAST_* << 8).
uint32_t ba_comm_direct_mode(void *direct_ctx);

// Phase 1 of teardown (called BEFORE AgxComm closes xdma_fd): stop any worker thread,
// drain GPU / unregister completion check, dump direct stats if enabled, and attempt
// UNREG on xdma_fd (which may return EBUSY after a broken EXCHANGE_REG until close).
// Must be idempotent and safe to call even if ba_comm_direct_start() was never called.
void ba_comm_direct_quiesce(void *direct_ctx);

// Phase 2 of teardown (called AFTER AgxComm closes xdma_fd on teardown/abort, or right
// after ba_comm_direct_quiesce() on host-staged fallback where EXCHANGE_REG never ran):
// release exported dma-buf fds, call ba_staging_free(), and destroy direct_ctx.
// Must NOT touch xdma_fd.
void ba_comm_direct_free(void *direct_ctx);

} // extern "C"
