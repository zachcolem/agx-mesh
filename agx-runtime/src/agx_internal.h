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
struct agx {
    int fd;
    uint32_t vm, queue, fence[AGX_FENCE_SLOTS], cmd_flags; /* private DRM fd owns syncobjs */
    uint64_t vm_start;
    int has_vm_status, vm_error;
    int chip_unvalidated;
    const char *name, *target;
    unsigned enabled_cores;
    uint32_t chip_id, gpu_generation, gpu_variant, num_clusters, num_cores_per_cluster;
    unsigned live[AGX_FENCE_SLOTS];
    struct external_sync {
        uint32_t input; // Lazily allocated binary syncobj, reused with the slot.
        int in_fd, out_fd;
    } external[AGX_FENCE_SLOTS];
    unsigned drain_start;
    int per_command_syncs;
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
 * a stream, and drain both on token boundaries and failure. */
int agx_retire(struct agx *ctx, unsigned slot);
int agx_drain(struct agx *ctx);
int agx_enqueue(struct agx *ctx, unsigned slot, size_t offset, size_t length);
#define AGX_MAX_COMMANDS 32u
int agx_enqueue_many(struct agx *ctx, unsigned slot, const size_t *offsets,
                     const size_t *lengths, unsigned count, int in_fd, int *out_fd);
