/* SPDX-License-Identifier: MIT */
#pragma once
#include "agx.h"
#include <stdatomic.h>

struct blob {
    const uint8_t *data;
    size_t size;
};

struct shader {
    struct blob code, loader, dispatch;
};

struct backend {
    uint32_t magic;
    int g15_hal200_launch;
    uint64_t usc_base, text_va, data_va;
    struct blob helper, end;
    struct shader add, matvec, q4;
    const struct q4_grid *grids;
};

struct agx_q4_matrix {
    struct agx *owner;
    struct agx_q4_matrix *next;
    struct q4_arguments args;
    const struct q4_grid *grid;
};

/* The decoder uses slots 0 and 1. Native ggml can queue independent
 * immutable streams ahead of the CPU, with one fence per outstanding submit. */
#define AGX_FENCE_SLOTS 32u
/* Default per-command fence wait, matching Aurora's compute watchdog poll
 * interval. Keep in sync with BD_FENCE_WAIT_DEFAULT_MS in comm_direct.h so
 * GPU comm_wait budgets always finish strictly before retire_slot() times out. */
#define AGX_FENCE_WAIT_DEFAULT_MS 2000u
struct agx {
    int fd;
    uint32_t vm, queue, fence[AGX_FENCE_SLOTS], cmd_flags; /* private DRM fd owns syncobjs */
    int has_vm_status, vm_error;
    int chip_unvalidated;
    const char *name, *target;
    unsigned enabled_cores;
    uint32_t chip_id, gpu_generation, gpu_variant, num_clusters, num_cores_per_cluster;
    unsigned live[AGX_FENCE_SLOTS];
    /* The queue runs its submissions in the order it got them, whatever
     * their slots. order[slot] is the place of a live slot's submission. */
    uint64_t order[AGX_FENCE_SLOTS], submitted;
    unsigned fence_wait_ms;
    void *data;
    size_t data_bytes;
    unsigned max_commands; /* per submission, from the kernel */
    void *link;
    size_t link_bytes;
    struct agx_q4_matrix *matrices;
    uint64_t q4_next, q4_end;
    atomic_int q4_busy;
    struct image *text;
    uint8_t *helper;
    const struct backend *backend;
    size_t lengths[MATVEC_ADD + 1];
};

void *agx_map_bo(struct agx *ctx, uint64_t va, size_t bytes, uint32_t access);
void *agx_map_owned(struct agx *ctx, uint64_t va, size_t bytes, uint32_t access,
                    uint32_t *handle);
void *agx_map_exportable(struct agx *ctx, uint64_t va, size_t bytes, uint32_t *handle);
int agx_release_bo(struct agx *ctx, uint64_t va, size_t bytes, uint32_t handle);
int agx_submit(struct agx *ctx, size_t offset, size_t length);
/* Decoder streams alternate between two slots. Retire before overwriting
 * a stream, and drain both on token boundaries and failure.
 *
 * Both wait oldest submission first, so that each wait only covers the
 * command at the head of the queue: agx_retire retires every older live slot
 * before the one it is asked for. agx_retire_oldest waits until fewer than
 * max_live submissions are in flight. */
int agx_retire(struct agx *ctx, unsigned slot);
int agx_retire_oldest(struct agx *ctx, unsigned max_live);
/* Whether agx_retire would return without waiting. Never blocks. */
int agx_ready(struct agx *ctx, unsigned slot);
int agx_drain(struct agx *ctx);
int agx_enqueue(struct agx *ctx, unsigned slot, size_t offset, size_t length);
#define AGX_MAX_COMMANDS 32u
int agx_enqueue_many(struct agx *ctx, unsigned slot, const size_t *offsets,
                     const size_t *lengths, unsigned count);
