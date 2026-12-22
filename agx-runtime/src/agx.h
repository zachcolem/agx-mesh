/* SPDX-License-Identifier: MIT */
#pragma once
#include "agx-runtime/layout.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Each context owns one private GPU VM. Single caller, one job in flight.
 * On any error discard the context. In particular never read or reuse
 * tensors following a failed wait. */
struct agx;
/* MATVEC_ADD runs y = weights * x, then y += peer in one submission. */
enum kernel { ADD, ADD_CHAIN, MATVEC, MATVEC_ADD };
int agx_probe(const char *node);
/* Native DRM path only, no command submission. */
int agx_map_check(const char *node);
struct agx *agx_open(const char *node);
struct tensors *agx_tensors(struct agx *ctx);
int agx_run(struct agx *ctx, enum kernel op);

/* GPU-direct transport. agx_link_bo makes one extra buffer of whole 16 KiB
 * pages, visible to the GPU at *va and to the CPU at the returned pointer,
 * and exports it as a dma-buf (caller closes the fd). agx_args returns the
 * buffer addresses the ADD or MATVEC program reads on its next submission. */
void *agx_link_bo(struct agx *ctx, size_t bytes, uint64_t *va, int *dmabuf);
struct arguments *agx_args(struct agx *ctx, enum kernel op);

/* Immutable MLX affine 4-bit projections. weights is
 * uint32[rows][cols/8], low nibble first. scales and biases are raw BF16
 * bits [rows][cols/64]. Input and output vectors are FP32. Weights are
 * copied once on open. Use agx_close for both context types. */
int agx_q4_supported(unsigned rows, unsigned cols);
/* One VM, queue and scratch buffer for any number of projections.
 * Each returned matrix is owned by ctx until agx_close. */
struct agx_q4_matrix;
struct agx *agx_q4_create(const char *node);
struct agx_q4_matrix *agx_q4_upload(struct agx *ctx, unsigned rows, unsigned cols,
                                    const uint32_t *weights, const uint16_t *scales,
                                    const uint16_t *biases);
int agx_q4_apply(const struct agx_q4_matrix *m, const float *x, float *y);

/* Single-matrix convenience API. */
struct agx *agx_q4_open(const char *node, unsigned rows, unsigned cols,
                        const uint32_t *weights, const uint16_t *scales, const uint16_t *biases);
int agx_q4_run(struct agx *ctx, const float *x, float *y);
void agx_close(struct agx *ctx);

/* Stop guard (see agx.c). A context with a queue installs it on first use:
 * on SIGINT/SIGTERM/SIGHUP/SIGQUIT/SIGABRT/SIGSEGV/SIGBUS left at their
 * default action, and at exit(), the process waits a bounded time for GPU
 * work in flight before it dies, and agx_close waits before closing the DRM
 * file. agx_wait_idle: 0 when every submitted job of ctx has finished, 1 on
 * timeout; reads only, safe from any thread. agx_stop_hook: register (add=1)
 * or remove a function the guard calls first on a stop, from the signal
 * handler, to release GPU kernels that wait for the host; it may only store
 * to memory and make system calls. */
int agx_wait_idle(struct agx *ctx, unsigned timeout_ms);
int agx_stop_hook(void (*fn)(void *), void *arg, int add);
#ifdef __cplusplus
}
#endif
