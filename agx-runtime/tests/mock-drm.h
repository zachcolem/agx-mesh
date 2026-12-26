/* SPDX-License-Identifier: MIT */
/* A fake Aurora render node for offline tests. The real agx.c and runtime.c
 * run against it. Link the test with
 *     -Wl,--wrap=ioctl -Wl,--wrap=open -Wl,--wrap=clock_gettime
 * and include this file once.
 *
 * The node is a memfd, so GEM mappings are ordinary shared memory. Like the
 * GPU, the fake runs the compute commands of the queue one at a time in the
 * order they were submitted. It does so on a virtual clock: a submit returns
 * at once, and only a fence wait (or mock_host) lets time pass. A command the
 * host has not waited for must stay as it was submitted: every later submit
 * and wait compares its stream, launch records and arguments with a copy.
 */
#pragma once
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "agx-runtime/runtime.h"
#include <asahi_drm.h>
#include <errno.h>
#include <fcntl.h>
#include <linux/sync_file.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#define MOCK_NODE "/dev/dri/renderD128"
#ifndef MOCK_MMAP
#define MOCK_MMAP mmap
#endif
#define MOCK_GEMS 4096u
#define MOCK_SYNCS 64u
#define MOCK_FLIGHT 256u
#define MOCK_STEPS 8192u
#define MOCK_NEVER (INT64_MAX / 4)
#define MOCK_MS INT64_C(1000000)

#ifdef BA_AGX3
#define MOCK_TEXT_VA AGX3_TEXT_VA
#define MOCK_DATA_VA AGX3_DATA_VA
#define MOCK_SLOT_WORD 2
#define MOCK_SLOT_UNIT (BA_USC_BYTES / 64)
#define MOCK_SLOT_BASE ((uint32_t)(BA_GRID_VA >> 6))
#define MOCK_ARG_OFFSET 16
#define MOCK_ARG_SHIFT 20
#define MOCK_ID_OFFSET 64
#else
#define MOCK_ID_OFFSET 40
#define MOCK_TEXT_VA TEXT_VA
#define MOCK_DATA_VA DATA_VA
#define MOCK_SLOT_WORD 1
#define MOCK_SLOT_UNIT BA_USC_BYTES
#define MOCK_SLOT_BASE ((uint32_t)(BA_GRID_VA - USC_BASE))
#endif
/* The last launch word of every kernel is its barrier, and it is the only
 * word a recorder may leave out. Streams end with one fixed word. */
#define MOCK_IS_BARRIER(word) ((uint32_t)(word) >> 24 == 0x60u)
#define MOCK_END_WORD 0x40000000u

/* One dispatch as the GPU would read it, with the slot it was recorded in
 * taken out: equal for the same launch recorded anywhere. */
struct mock_step {
    uint32_t words[BA_DISPATCH_WORDS]; /* barrier word 0 when left out */
    uint32_t kernel;                   /* FNV-1a of the launch record, slot removed */
    struct ba_args args;
};

struct mock_command {
    uint64_t base, end;
    int64_t start, done;
    unsigned submission, slots, first_slot, sync, retired;
    uint64_t digest;
};

struct mock_drm {
    /* Knobs. */
    int64_t command_ns;   /* GPU time of every command submitted from now on */
    int64_t dispatch_ns;  /* plus this much for each of its dispatches */
    int64_t submit_ns;    /* host time to prepare and make one submit */
    int unchecked;        /* do not decode commands or compare them later */
    int own_kernels;      /* every kernel comes from mock_kernel: AGX3 launches can be told apart from their slot */
    unsigned hang_at;     /* this command (counted from 1) never ends */
    unsigned fail_at;     /* this command ends with a GPU error */
    unsigned slow_at;     /* this command takes slow_ns */
    int64_t slow_ns;
    int vm_status;        /* advertise DRM_ASAHI_FEATURE_VM_STATUS */
    void (*on_command)(const struct mock_command *cmd, const struct mock_step *steps, unsigned count);
    /* State. */
    int fd, opens;
    struct drm_asahi_params_global params;
    uint64_t file_bytes;
    struct {
        uint64_t offset, size, va;
        const uint8_t *map; /* the fake GPU's own view, made at the first read */
    } gem[MOCK_GEMS];
    unsigned gems, syncs, queues;
    int64_t now, gpu_free_at;
    int64_t fence[MOCK_SYNCS];
    int fence_error[MOCK_SYNCS], exported[MOCK_SYNCS], waited[MOCK_SYNCS], vm_error;
    struct mock_command flight[MOCK_FLIGHT];
    unsigned nflight;
    /* Counters. */
    unsigned submits, commands, waits, timeouts, exports, depth_max, corrupt;
    int64_t idle_ns; /* GPU time lost with nothing queued, between the first and the last command */
};
static struct mock_drm mock;
#ifdef BA_G15S
/* The node advertises the kernel feature that selects the HAL200 compute launch. An M3 Pro has one firmware
 * or the other, so this is a property of the machine and mock_reset leaves it alone. */
static int mock_g15_hal200;
#endif
/* The id mock_kernel gave the kernel of each dispatch decoded last. */
static uint32_t mock_ids[MOCK_STEPS];

int __real_ioctl(int fd, unsigned long req, ...);
int __real_open(const char *path, int flags, ...);
int __real_clock_gettime(clockid_t clock, struct timespec *ts);

/* Back to a machine that was never opened: knobs, clock and counters too. */
static inline void mock_reset(void)
{
    for (unsigned g = 1; g <= mock.gems; ++g)
        if (mock.gem[g].map)
            munmap((void *)(uintptr_t)mock.gem[g].map, mock.gem[g].size);
    memset(&mock, 0, sizeof(mock));
}

/* Host time passes: recording, planning, anything between two ioctls. */
static inline void mock_host(int64_t ns)
{
    mock.now += ns;
}

/* Starts a measurement of idle_ns and depth_max. The time since earlier work
 * ended is not a gap in the work that follows. */
static inline void mock_measure(void)
{
    mock.idle_ns = 0;
    mock.depth_max = 0;
    if (mock.gpu_free_at <= mock.now)
        mock.gpu_free_at = 0;
}

static inline void mock_die(const char *what)
{
    fprintf(stderr, "mock-drm: %s\n", what);
    abort();
}

static inline int mock_gem_of(uint64_t va, uint64_t bytes)
{
    for (unsigned i = 1; i <= mock.gems; ++i)
        if (mock.gem[i].va && va >= mock.gem[i].va && bytes <= mock.gem[i].size &&
            va - mock.gem[i].va <= mock.gem[i].size - bytes)
            return (int)i;
    return 0;
}

/* Memory of the fake VM, as the GPU would read it now. */
static inline void mock_read(uint64_t va, void *out, size_t bytes)
{
    const int g = mock_gem_of(va, bytes);
    if (!g)
        mock_die("the GPU would read unmapped memory");
    if (!mock.gem[g].map) {
        void *map = MOCK_MMAP(NULL, mock.gem[g].size, PROT_READ, MAP_SHARED, mock.fd, (off_t)mock.gem[g].offset);
        if (map == MAP_FAILED)
            mock_die("cannot map the fake VM");
        mock.gem[g].map = (const uint8_t *)map;
    }
    memcpy(out, mock.gem[g].map + (va - mock.gem[g].va), bytes);
}

static inline void mock_write(uint64_t va, const void *in, size_t bytes)
{
    const int g = mock_gem_of(va, bytes);
    if (!g || pwrite(mock.fd, in, bytes, (off_t)(mock.gem[g].offset + (va - mock.gem[g].va))) != (ssize_t)bytes)
        mock_die("the GPU would write unmapped memory");
}

static inline uint64_t mock_fnv(uint64_t h, const void *data, size_t bytes)
{
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0; i < bytes; ++i)
        h = (h ^ p[i]) * UINT64_C(0x100000001b3);
    return h;
}

/* Decodes the dispatches of one command stream of the dispatch buffers.
 * Returns their number, and the slot of the first one. Without steps it only
 * walks the stream. */
static inline unsigned mock_decode(uint64_t base, uint64_t end, struct mock_step *steps, unsigned max,
                                   unsigned *first_slot)
{
    static uint32_t words[MOCK_STEPS * BA_DISPATCH_WORDS + 2];
    const size_t n = (size_t)(end - base) / 4;
    if (end <= base || (end - base) % 4 || n > sizeof(words) / sizeof(*words))
        mock_die("malformed command stream bounds");
    mock_read(base, words, n * 4);
    unsigned count = 0;
    size_t at = 0;
    for (;;) {
        if (n - at == BA_END_WORDS && words[at] == MOCK_END_WORD)
            break;
        if (n - at < BA_DISPATCH_WORDS - 1 + BA_END_WORDS || count == max)
            mock_die("command stream does not end where the submit says");
        if (!steps) {
            at += BA_DISPATCH_WORDS - 1;
            at += MOCK_IS_BARRIER(words[at]);
            ++count;
            continue;
        }
        struct mock_step *s = &steps[count];
        memset(s, 0, sizeof(*s));
        memcpy(s->words, words + at, (BA_DISPATCH_WORDS - 1) * 4);
        at += BA_DISPATCH_WORDS - 1;
        if (MOCK_IS_BARRIER(words[at]))
            s->words[BA_DISPATCH_WORDS - 1] = words[at++];
        const uint32_t rel = s->words[MOCK_SLOT_WORD] - MOCK_SLOT_BASE;
        if (rel % MOCK_SLOT_UNIT)
            mock_die("launch does not point at a dispatch slot");
        const unsigned slot = rel / MOCK_SLOT_UNIT;
        s->words[MOCK_SLOT_WORD] = MOCK_SLOT_BASE;
        if (!count && first_slot)
            *first_slot = slot;
        uint8_t usc[BA_USC_BYTES];
        mock_read(BA_GRID_VA + (uint64_t)slot * BA_USC_BYTES, usc, sizeof(usc));
        memcpy(&mock_ids[count], usc + MOCK_ID_OFFSET, 4);
#ifndef BA_AGX3
        /* The two uniform records carry the slot's argument block. */
        for (unsigned j = 0; j < 2; ++j) {
            uint64_t desc;
            memcpy(&desc, usc + 8 * j, 8);
            desc -= (uint64_t)slot * 256 << 24;
            memcpy(usc + 8 * j, &desc, 8);
        }
        s->kernel = (uint32_t)mock_fnv(UINT64_C(0xcbf29ce484222325), usc, sizeof(usc));
#else
        /* The slot is spread over bits of one word, and the kernel says
         * which. Only mock_kernel's layout is known here: any other launch
         * record is kept as it is and hashed with its slot. */
        if (mock.own_kernels) {
            uint64_t word;
            memcpy(&word, usc + MOCK_ARG_OFFSET, 8);
            word &= ~(((UINT64_C(1) << BA_SLOT_BITS) - 1) << MOCK_ARG_SHIFT);
            memcpy(usc + MOCK_ARG_OFFSET, &word, 8);
        }
        s->kernel = (uint32_t)mock_fnv(UINT64_C(0xcbf29ce484222325) ^ (mock.own_kernels ? 0 : slot), usc, sizeof(usc));
#endif
        mock_read(BA_ARGS_VA + (uint64_t)slot * 256, &s->args, sizeof(s->args));
        ++count;
    }
    return count;
}

static struct mock_step mock_steps[MOCK_STEPS];

static inline uint64_t mock_digest(uint64_t base, uint64_t end, unsigned *slots, unsigned *first_slot)
{
    if (base < BA_STREAM_VA) {
        /* One of agx.c's own programs in the text page. */
        uint8_t raw[4096];
        if (end - base > sizeof(raw))
            mock_die("oversized built-in stream");
        mock_read(base, raw, (size_t)(end - base));
        *slots = 0;
        return mock_fnv(UINT64_C(0xcbf29ce484222325), raw, (size_t)(end - base));
    }
    *slots = mock_decode(base, end, mock.unchecked ? NULL : mock_steps, MOCK_STEPS, first_slot);
    return mock.unchecked ? 0 : mock_fnv(UINT64_C(0xcbf29ce484222325), mock_steps, *slots * sizeof(*mock_steps));
}

/* Every command the host has not waited for still reads what was submitted. */
static inline void mock_verify(void)
{
    for (unsigned i = 0; i < mock.nflight && !mock.unchecked; ++i) {
        struct mock_command *c = &mock.flight[i];
        unsigned slots, first = 0;
        if (!c->retired && mock_digest(c->base, c->end, &slots, &first) != c->digest) {
            ++mock.corrupt;
            fprintf(stderr, "mock-drm: submission %u was overwritten before its fence was waited for\n",
                    c->submission);
            abort();
        }
    }
}

static inline unsigned mock_depth(void)
{
    unsigned depth = 0;
    for (unsigned i = 0; i < mock.nflight; ++i)
        depth += mock.flight[i].done > mock.now;
    return depth;
}

/* The two programs of agx.c's self-check, which an untested chip must pass. */
static inline void mock_builtin(uint64_t base)
{
    static struct tensors t;
    const uint64_t off = base - MOCK_TEXT_VA;
    if (off != offsetof(struct image, linear_bias) && off != offsetof(struct image, chain))
        return;
    mock_read(MOCK_DATA_VA, &t, sizeof(t));
    if (off == offsetof(struct image, linear_bias)) {
        memset(t.y, 0, sizeof(t.y));
        for (unsigned k = 0; k < COLS; ++k)
            for (unsigned i = 0; i < ROWS; ++i)
                t.y[i] += t.x[k] * t.weights[k][i];
        for (unsigned i = 0; i < ROWS; ++i)
            t.y[i] += t.peer[i];
    } else {
        for (unsigned s = 0; s < BATCH; ++s)
            for (unsigned i = 0; i < ROWS; ++i)
                t.y[i] += t.peer[i];
    }
    mock_write(MOCK_DATA_VA, &t, sizeof(t));
}

static inline int mock_submit(struct drm_asahi_submit *sub)
{
    if (sub->out_sync_count != 1 || sub->in_sync_count || !sub->cmdbuf_size)
        mock_die("unexpected submit shape");
    const struct drm_asahi_sync *sync = (const struct drm_asahi_sync *)(uintptr_t)sub->syncs;
    if (sync->sync_type != DRM_ASAHI_SYNC_SYNCOBJ || !sync->handle || sync->handle > mock.syncs)
        mock_die("submit names no syncobj of this file");
    if (mock.fence[sync->handle] && !mock.waited[sync->handle])
        mock_die("a fence was replaced before its submission was waited for");
    mock_verify();
    mock.now += mock.submit_ns;
    /* Forget what the host has retired. */
    unsigned kept = 0;
    for (unsigned i = 0; i < mock.nflight; ++i)
        if (!mock.flight[i].retired)
            mock.flight[kept++] = mock.flight[i];
    mock.nflight = kept;
    ++mock.submits;
    const uint8_t *p = (const uint8_t *)(uintptr_t)sub->cmdbuf, *last = p + sub->cmdbuf_size;
    int64_t done = mock.now;
    int error = 0;
    while (p < last) {
        struct drm_asahi_cmd_header header;
        struct drm_asahi_cmd_compute compute;
        memcpy(&header, p, sizeof(header));
        if (header.cmd_type != DRM_ASAHI_CMD_COMPUTE || header.size > sizeof(compute) ||
            (size_t)(last - p) < sizeof(header) + header.size)
            mock_die("malformed compute command");
        memset(&compute, 0, sizeof(compute));
        memcpy(&compute, p + sizeof(header), header.size);
        p += sizeof(header) + header.size;
        if (mock.nflight == MOCK_FLIGHT)
            mock_die("more commands in flight than the fake queue holds");
        struct mock_command *c = &mock.flight[mock.nflight++];
        memset(c, 0, sizeof(*c));
        c->base = compute.cdm_ctrl_stream_base;
        c->end = compute.cdm_ctrl_stream_end;
        c->submission = mock.submits;
        c->sync = sync->handle;
        c->digest = mock_digest(c->base, c->end, &c->slots, &c->first_slot);
        ++mock.commands;
        if (mock.gpu_free_at > mock.now) {
            c->start = mock.gpu_free_at;
        } else {
            /* The GPU ran dry before this command arrived. */
            c->start = mock.now;
            if (mock.gpu_free_at)
                mock.idle_ns += mock.now - mock.gpu_free_at;
        }
        c->done = mock.commands == mock.hang_at || mock.gpu_free_at == MOCK_NEVER ? MOCK_NEVER
                  : mock.commands == mock.slow_at                                 ? c->start + mock.slow_ns
                                                                                  : c->start + mock.command_ns +
                                                                                        mock.dispatch_ns * c->slots;
        mock.gpu_free_at = c->done;
        done = c->done;
        if (mock.commands == mock.fail_at)
            error = -EIO;
        if (c->base < BA_STREAM_VA)
            mock_builtin(c->base);
        else if (mock.on_command && !mock.unchecked)
            mock.on_command(c, mock_steps, c->slots);
    }
    mock.fence[sync->handle] = done;
    mock.waited[sync->handle] = 0;
    mock.fence_error[sync->handle] = error;
    if (error && !mock.vm_error)
        mock.vm_error = error;
    const unsigned depth = mock_depth();
    if (depth > mock.depth_max)
        mock.depth_max = depth;
    return 0;
}

static inline int mock_wait(struct drm_syncobj_wait *wait)
{
    if (wait->count_handles != 1)
        mock_die("unexpected syncobj wait shape");
    const uint32_t handle = *(const uint32_t *)(uintptr_t)wait->handles;
    if (!handle || handle > mock.syncs)
        mock_die("wait names no syncobj of this file");
    ++mock.waits;
    const int64_t done = mock.fence[handle];
    if (!done) {
        errno = EINVAL; /* no fence yet */
        return -1;
    }
    if (done > mock.now) {
        if (!wait->timeout_nsec) { /* a look, not a wait: no time passes */
            errno = ETIME;
            return -1;
        }
        if (done > wait->timeout_nsec) {
            if (wait->timeout_nsec > mock.now)
                mock.now = wait->timeout_nsec;
            ++mock.timeouts;
            errno = ETIME;
            return -1;
        }
        mock.now = done;
    }
    mock_verify();
    mock.waited[handle] = 1;
    for (unsigned i = 0; i < mock.nflight; ++i)
        if (mock.flight[i].sync == handle)
            mock.flight[i].retired = 1;
    return 0;
}

static inline int mock_ioctl(unsigned long req, void *arg)
{
    switch (req) {
    case DRM_IOCTL_VERSION: {
        struct drm_version *v = (struct drm_version *)arg;
        v->version_major = 1;
        v->version_minor = 0;
        if (v->name && v->name_len >= 6)
            strcpy(v->name, "aurora");
        return 0;
    }
    case DRM_IOCTL_ASAHI_GET_PARAMS: {
        struct drm_asahi_get_params *get = (struct drm_asahi_get_params *)arg;
        if (get->param_group == 0) {
            const size_t n = get->size < sizeof(mock.params) ? (size_t)get->size : sizeof(mock.params);
            memcpy((void *)(uintptr_t)get->pointer, &mock.params, n);
            return 0;
        }
        if (get->param_group == DRM_ASAHI_PARAM_GROUP_VM_STATUS && mock.vm_status) {
            struct drm_asahi_vm_status *status = (struct drm_asahi_vm_status *)(uintptr_t)get->pointer;
            status->error = mock.vm_error;
            return 0;
        }
        errno = EINVAL;
        return -1;
    }
    case DRM_IOCTL_ASAHI_VM_CREATE:
        ((struct drm_asahi_vm_create *)arg)->vm_id = 7;
        return 0;
    case DRM_IOCTL_ASAHI_GEM_CREATE: {
        struct drm_asahi_gem_create *bo = (struct drm_asahi_gem_create *)arg;
        if (mock.gems + 1 >= MOCK_GEMS || !bo->size || bo->size % PAGE_BYTES)
            mock_die("unexpected GEM_CREATE");
        const unsigned h = ++mock.gems;
        mock.gem[h].offset = mock.file_bytes;
        mock.gem[h].size = bo->size;
        mock.gem[h].va = 0;
        mock.file_bytes += bo->size;
        if (ftruncate(mock.fd, (off_t)mock.file_bytes))
            mock_die("cannot grow the fake node");
        bo->handle = h;
        return 0;
    }
    case DRM_IOCTL_ASAHI_VM_BIND: {
        const struct drm_asahi_vm_bind *bind = (const struct drm_asahi_vm_bind *)arg;
        for (unsigned i = 0; i < bind->num_binds; ++i) {
            struct drm_asahi_gem_bind_op op;
            memcpy(&op, (const uint8_t *)(uintptr_t)bind->userptr + (size_t)i * bind->stride, sizeof(op));
            if (op.flags & DRM_ASAHI_BIND_UNBIND) {
                for (unsigned g = 1; g <= mock.gems; ++g)
                    if (mock.gem[g].va == op.addr)
                        mock.gem[g].va = 0;
            } else {
                if (!op.handle || op.handle > mock.gems || op.range != mock.gem[op.handle].size ||
                    mock_gem_of(op.addr, 1))
                    mock_die("unexpected VM_BIND");
                mock.gem[op.handle].va = op.addr;
            }
        }
        return 0;
    }
    case DRM_IOCTL_ASAHI_GEM_MMAP_OFFSET: {
        struct drm_asahi_gem_mmap_offset *map = (struct drm_asahi_gem_mmap_offset *)arg;
        if (!map->handle || map->handle > mock.gems)
            mock_die("unexpected GEM_MMAP_OFFSET");
        map->offset = mock.gem[map->handle].offset;
        return 0;
    }
    case DRM_IOCTL_GEM_CLOSE: {
        const struct drm_gem_close *bo = (const struct drm_gem_close *)arg;
        if (bo->handle && bo->handle <= mock.gems) {
            if (mock.gem[bo->handle].map)
                munmap((void *)(uintptr_t)mock.gem[bo->handle].map, mock.gem[bo->handle].size);
            mock.gem[bo->handle].map = NULL;
            fallocate(mock.fd, FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE, (off_t)mock.gem[bo->handle].offset,
                      (off_t)mock.gem[bo->handle].size);
            mock.gem[bo->handle].va = 0;
        }
        return 0;
    }
    case DRM_IOCTL_ASAHI_QUEUE_CREATE:
        ((struct drm_asahi_queue_create *)arg)->queue_id = ++mock.queues;
        return 0;
    case DRM_IOCTL_SYNCOBJ_CREATE:
        if (mock.syncs + 1 >= MOCK_SYNCS)
            mock_die("too many syncobjs");
        ((struct drm_syncobj_create *)arg)->handle = ++mock.syncs;
        return 0;
    case DRM_IOCTL_ASAHI_SUBMIT:
        return mock_submit((struct drm_asahi_submit *)arg);
    case DRM_IOCTL_SYNCOBJ_WAIT:
        return mock_wait((struct drm_syncobj_wait *)arg);
    case DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD: {
        struct drm_syncobj_handle *s = (struct drm_syncobj_handle *)arg;
        if (!s->handle || s->handle > mock.syncs || !mock.fence[s->handle])
            mock_die("export of a syncobj without a fence");
        s->fd = dup(mock.fd);
        if (s->fd < 0)
            mock_die("cannot make a sync file");
        ++mock.exports;
        /* Remember which fence this sync file holds. A descriptor number
         * comes back once the previous sync file is closed. */
        for (unsigned h = 1; h <= mock.syncs; ++h)
            if (mock.exported[h] == s->fd)
                mock.exported[h] = -1;
        mock.exported[s->handle] = s->fd;
        return 0;
    }
    default:
        errno = ENOSYS;
        return -1;
    }
}

static inline void mock_chip(void)
{
    memset(&mock.params, 0, sizeof(mock.params));
#ifdef BA_AGX3
#ifdef BA_G15S
    mock.params.chip_id = 0x6030; /* M3 Pro: never run, so opt-in and self-checked */
    mock.params.gpu_generation = 15;
    /* Both firmware families report the legacy HAL. Only the feature selects the launch. */
    mock.params.gpu_hal_generation = DRM_ASAHI_GPU_HAL_LEGACY;
    if (mock_g15_hal200)
        mock.params.features |= DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH;
#else
    mock.params.chip_id = 0x6040; /* M4 Pro */
    mock.params.gpu_generation = 16;
    mock.params.gpu_hal_generation = DRM_ASAHI_GPU_HAL_200;
#endif
    mock.params.usc_generation = 3;
    mock.params.num_cores_per_cluster = 10;
    mock.params.vm_end = (UINT64_C(1) << 42) - UINT64_C(0x8000);
#else
#ifdef BA_G14X
    mock.params.chip_id = 0x6020; /* M2 Pro: never run, so opt-in and self-checked */
    mock.params.gpu_generation = 14;
    mock.params.num_cores_per_cluster = 10;
#else
    mock.params.chip_id = 0x6000; /* M1 Pro */
    mock.params.gpu_generation = 13;
    mock.params.num_cores_per_cluster = 8;
#endif
    mock.params.usc_generation = 2;
    mock.params.gpu_hal_generation = DRM_ASAHI_GPU_HAL_LEGACY;
    mock.params.vm_end = UINT64_C(0x7fffff8000);
#endif
    mock.params.gpu_variant = 'S';
    mock.params.num_dies = 1;
    mock.params.num_clusters_total = 2;
    mock.params.max_commands_per_submission = 4;
    mock.params.vm_start = 0x4000;
    mock.params.memory_limit = UINT64_C(24) << 30;
    mock.params.client_memory_limit = UINT64_C(20) << 30;
    if (mock.vm_status)
        mock.params.features |= DRM_ASAHI_FEATURE_VM_STATUS;
}

/* A kernel the recorder accepts, laid out like the ones of the real packs.
 * id tells kernels apart in a decoded stream. code_cursor is the code already
 * uploaded to the device: kernels are uploaded in the order they are made. */
static inline unsigned mock_kernel(struct ba_kernel *k, unsigned id, unsigned code_cursor)
{
    memset(k, 0, sizeof(*k));
    k->magic = BA_MAGIC;
    k->code_size = 8;
    k->mask = 1;
    k->launch_words = BA_DISPATCH_WORDS;
    k->end_words[0] = MOCK_END_WORD;
#ifdef BA_AGX3
#ifdef BA_G15S
    /* The legacy launch. The HAL200 one differs in its first four words, which ba_upload holds to this. */
    const uint32_t launch[BA_DISPATCH_WORDS] = {
        0xe0001, (uint32_t)(BA_GRID_VA >> 32) << 16, MOCK_SLOT_BASE, 0x40, 32, 2, 2, 32, 1, 1, 0x600215fe};
    const uint32_t hal200[BA_GLOBAL_WORD] = {launch[0], (uint32_t)(BA_GRID_VA >> 38) << 22, launch[2],
                                             0x40000000u | (uint32_t)(BA_GRID_VA >> 40)};
    memcpy(k->hal200_prefix, hal200, sizeof(hal200));
    k->launch_1d = launch[0] & ~0xe0000u;
#else
    const uint32_t launch[BA_DISPATCH_WORDS] = {0x80000, 0x1000000, MOCK_SLOT_BASE, 0x40000001, 32, 2,
                                                2,       32,        1,              1,          0x60001560};
    k->launch_1d = 0x80001;
#endif
    k->code_patch = code_cursor;
    k->arg_offset = MOCK_ARG_OFFSET;
    for (unsigned i = 0; i < BA_SLOT_BITS; ++i)
        k->arg_bits[i] = UINT64_C(1) << (MOCK_ARG_SHIFT + i);
    memcpy(k->usc + MOCK_ID_OFFSET, &id, 4);
#else
#ifdef BA_G14X
    const uint32_t launch[BA_DISPATCH_WORDS] = {4, MOCK_SLOT_BASE, 0, 0x40000000, 32, 1, 1, 32, 1, 1, 0x600fffff};
#else
    const uint32_t launch[BA_DISPATCH_WORDS] = {4, MOCK_SLOT_BASE, 32, 1, 1, 32, 1, 1, 0x600fffff};
#endif
    const uint32_t entry = (uint32_t)(BA_PROGRAM_VA - USC_BASE);
    k->code_patch = 22;
    memcpy(k->usc + k->code_patch, &entry, 4);
    memcpy(k->usc + MOCK_ID_OFFSET, &id, 4);
#endif
    memcpy(k->launch, launch, sizeof(launch));
    return code_cursor + ((k->code_size + 127) & ~127u);
}

int __wrap_open(const char *path, int flags, ...)
{
    if (!strcmp(path, MOCK_NODE)) {
        /* A new DRM file: new VM, objects and queue. Time and counters go on. */
        mock.fd = memfd_create("agx-mock-node", MFD_CLOEXEC);
        if (mock.fd < 0)
            mock_die("memfd_create failed");
        ++mock.opens;
        mock.file_bytes = 0;
        for (unsigned g = 1; g <= mock.gems; ++g)
            if (mock.gem[g].map)
                munmap((void *)(uintptr_t)mock.gem[g].map, mock.gem[g].size);
        mock.gems = mock.syncs = mock.nflight = 0;
        mock.gpu_free_at = 0;
        mock.vm_error = 0;
        memset(mock.gem, 0, sizeof(mock.gem));
        memset(mock.fence, 0, sizeof(mock.fence));
        memset(mock.fence_error, 0, sizeof(mock.fence_error));
        memset(mock.waited, 0, sizeof(mock.waited));
        memset(mock.exported, -1, sizeof(mock.exported));
        if (!mock.now)
            mock.now = 1000 * MOCK_MS;
        mock_chip();
        return mock.fd;
    }
    mode_t mode = 0;
    if (flags & (O_CREAT | O_TMPFILE)) {
        va_list ap;
        va_start(ap, flags);
        mode = (mode_t)va_arg(ap, int);
        va_end(ap);
    }
    return __real_open(path, flags, mode);
}

int __wrap_ioctl(int fd, unsigned long req, ...)
{
    va_list ap;
    va_start(ap, req);
    void *arg = va_arg(ap, void *);
    va_end(ap);
    if (req == SYNC_IOC_FILE_INFO) {
        /* The sync file of the last export of some syncobj. */
        for (unsigned h = 1; h <= mock.syncs; ++h)
            if (mock.exported[h] == fd) {
                struct sync_file_info *info = (struct sync_file_info *)arg;
                info->status = mock.fence[h] > mock.now ? 0 : mock.fence_error[h] ? mock.fence_error[h] : 1;
                return 0;
            }
        mock_die("SYNC_IOC_FILE_INFO on a descriptor that is no sync file");
    }
    if (mock.opens && fd == mock.fd)
        return mock_ioctl(req, arg);
    return __real_ioctl(fd, req, arg);
}

int __wrap_clock_gettime(clockid_t clock, struct timespec *ts)
{
    if (clock != CLOCK_MONOTONIC || !mock.opens)
        return __real_clock_gettime(clock, ts);
    ts->tv_sec = mock.now / 1000000000;
    ts->tv_nsec = mock.now % 1000000000;
    return 0;
}
