// SPDX-License-Identifier: MIT
#include "agx-runtime/runtime.h"
#include "agx_internal.h"
#include <asahi_drm.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <sys/ioctl.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>

struct mapping {
    struct mapping *next;
    uint64_t va;
    size_t bytes;
    uint32_t handle;
    int unbound;
};

struct ba_device {
    struct mapping *imports;
    uint32_t staging_handle;
    struct agx *ctx;
    enum ba_policy policy[BA_FEATURE_COUNT];
    unsigned capacity, code_size, code_cursor, count, words, first, next_fence;
    int narrow, control;
    size_t arena_size, stream_size, join_offset;
    uint8_t *arena, *usc, *args;
    uint32_t *stream;
    void *scratch;
    struct ba_extra *extra;
};

static size_t pages(size_t n)
{
    return (n + PAGE_BYTES - 1) & ~(size_t)(PAGE_BYTES - 1);
}

int ba_drm_fd(const struct ba_device *dev)
{
    return dev->ctx->fd;
}

int ba_unvalidated(const struct ba_device *dev)
{
    return dev->ctx->chip_unvalidated;
}

struct ba_chip_info ba_get_chip(const struct ba_device *dev)
{
    const struct agx *c = dev->ctx;
    return (struct ba_chip_info){c->name, c->target, c->chip_id, c->gpu_generation, c->gpu_variant,
                                c->num_clusters, c->num_cores_per_cluster, c->enabled_cores};
}

const struct ba_tuning *ba_get_tuning(const struct ba_device *dev, enum ba_setting setting,
                                      int allow_seed)
{
    enum { SEED, TESTED };
    static const struct {
        unsigned id;
        enum ba_setting setting;
        struct ba_tuning tuning;
    } entries[] = {
#define TARGET(...)
#define CHIP(...)
#define EVIDENCE(...)
#define CAP(...)
#define TUNE(id, key, value, state, source) {id, BA_##key, {value, state, source}},
#include "../chips.def"
#undef TUNE
#undef CAP
#undef EVIDENCE
#undef CHIP
#undef TARGET
    };
    for (size_t i = 0; i < sizeof(entries) / sizeof(*entries); ++i)
        if (dev && entries[i].id == dev->ctx->chip_id && entries[i].setting == setting &&
            (allow_seed || entries[i].tuning.tested))
            return &entries[i].tuning;
    return NULL;
}

static void load_policies(struct ba_device *dev)
{
    // calloc leaves every feature off. Trust only the chip ID returned by
    // the driver, even if a launcher requested a different set of options.
#define TARGET(...)
#define CHIP(...)
#define EVIDENCE(...)
#define TUNE(...)
#define CAP(id, feature, mode, ...) \
    if (dev->ctx->chip_id == (id)) dev->policy[BA_##feature] = BA_##mode;
#include "../chips.def"
#undef TUNE
#undef CAP
#undef EVIDENCE
#undef CHIP
#undef TARGET
    if (ba_unvalidated(dev)) {
        // Existing self-checks allow explicit kernel choices only.
        for (unsigned f = 0; f < BA_FEATURE_COUNT; ++f)
            if (f != BA_KERNEL_TUNING || dev->policy[f] != BA_EXPERIMENTAL)
                dev->policy[f] = BA_OFF;
    }
}

enum ba_policy ba_feature_policy(const struct ba_device *dev, enum ba_feature feature)
{
    return dev && (unsigned)feature < BA_FEATURE_COUNT ? dev->policy[feature] : BA_OFF;
}

void ba_close(struct ba_device *dev)
{
    if (!dev)
        return;
    if (dev->ctx)
        agx_drain(dev->ctx);
    if (dev->extra)
        munmap(dev->extra, pages(dev->capacity * sizeof(*dev->extra)));
    if (dev->scratch)
        munmap(dev->scratch, BA_SCRATCH_BYTES);
    if (dev->arena)
        munmap(dev->arena, dev->arena_size);
    if (dev->usc)
        munmap(dev->usc, pages(dev->capacity * BA_USC_BYTES));
    if (dev->args)
        munmap(dev->args, pages(dev->capacity * 256));
    if (dev->stream)
        munmap(dev->stream, dev->stream_size);
    // The private DRM file also owns any bindings left after a failed wait.
    while (dev->imports) {
        struct mapping *m = dev->imports;
        dev->imports = m->next;
        free(m);
    }
    agx_close(dev->ctx);
    free(dev);
}

// One private command buffer per in-flight fence. A larger batch keeps
// its separate commands. No launch descriptors or argument slots move.
#define BA_JOIN_BYTES 8192u

struct ba_device *ba_open(unsigned code_bytes, unsigned capacity)
{
    if (!code_bytes || code_bytes > 0x10000000 || !capacity || capacity > 65536)
        return NULL;
#ifdef BA_AGX3
    if (capacity > (1u << BA_SLOT_BITS))
        return NULL;
#endif
    struct ba_device *dev = calloc(1, sizeof(*dev));
    if (!dev)
        return NULL;
    dev->ctx = agx_open("/dev/dri/renderD128");
    if (!dev->ctx)
        goto fail;
    if (dev->ctx->backend->magic != BA_MAGIC) {
#ifdef BA_G15S
        const char *built = "g15s (M3 Pro)";
#elif defined(BA_G16)
        const char *built = "g16s (M4 family)";
#elif defined(BA_G14X)
        const char *built = "g14x (M2 Pro and M2 Max)";
#else
        const char *built = "g13s (M1 family and base M2)";
#endif
        fprintf(stderr, "AGX: this plugin was built for %s, which does not match this Mac's GPU. "
                        "Rebuild it for the matching target (g13s, g14x, g15s, or g16s).\n", built);
        goto fail;
    }
    load_policies(dev);
    dev->capacity = capacity;
    dev->arena_size = dev->code_size = pages(code_bytes);
    dev->arena = agx_map_bo(dev->ctx, BA_PROGRAM_VA, dev->arena_size, DRM_ASAHI_BIND_READ);
    dev->usc = agx_map_bo(dev->ctx, BA_GRID_VA, pages(capacity * BA_USC_BYTES), DRM_ASAHI_BIND_READ);
    dev->args = agx_map_bo(dev->ctx, BA_ARGS_VA, pages(capacity * 256), DRM_ASAHI_BIND_READ);
    dev->stream_size = pages(capacity * BA_LAUNCH_WORDS * 4 + 8);
#ifdef BA_G13
    // Only the tested alternative is selectable. Old launchers that
    // explicitly require full barriers keep them even on new plugins.
    // Unvalidated chips always keep full barriers and unjoined streams.
    const char *mask = getenv("GGML_AGX_BARRIER");
    if (mask && !strcmp(mask, "0x174") && !getenv("GGML_AGX_FULL_BARRIER")) {
        if (dev->policy[BA_BARRIER] == BA_OFF) {
            fprintf(stderr, "AGX keeping full barriers on this GPU (ignoring GGML_AGX_BARRIER=0x174)\n");
        } else {
            dev->narrow = 1;
            fprintf(stderr, "AGX G13S graph barrier 0x174 (experimental)\n");
        }
    }
    const char *join = getenv("GGML_AGX_JOIN_CDM");
    if (join && !strcmp(join, "1")) {
        if (dev->policy[BA_JOIN_CDM] == BA_OFF) {
            fprintf(stderr, "AGX keeping separate CDM streams on this GPU (ignoring GGML_AGX_JOIN_CDM=1)\n");
        } else {
            dev->join_offset = dev->stream_size;
            dev->stream_size += pages(AGX_FENCE_SLOTS * BA_JOIN_BYTES);
        }
    }
#endif
    dev->stream = agx_map_bo(dev->ctx, BA_STREAM_VA, dev->stream_size, DRM_ASAHI_BIND_READ);
    if (dev->arena && dev->usc && dev->args && dev->stream)
        return dev;
fail:
    ba_close(dev);
    return NULL;
}

void *ba_alloc(struct ba_device *dev, uint64_t va, size_t bytes, uint32_t *handle)
{
    if (va < BA_BUFFERS_VA || va % PAGE_BYTES || !bytes || bytes > SIZE_MAX - PAGE_BYTES)
        return NULL;
    return agx_map_owned(dev->ctx, va, pages(bytes), DRM_ASAHI_BIND_READ | DRM_ASAHI_BIND_WRITE, handle);
}

void *ba_alloc_shared(struct ba_device *dev, size_t bytes, uint32_t *handle)
{
    if (!bytes || bytes % PAGE_BYTES || bytes > BA_BUFFERS_VA - BA_STAGING_VA || !handle)
        return NULL;
    void *ptr = agx_map_exportable(dev->ctx, BA_STAGING_VA, bytes, handle);
    if (ptr)
        dev->staging_handle = *handle;
    return ptr;
}

static int bind_one(struct agx *ctx, struct drm_asahi_gem_bind_op op)
{
    struct drm_asahi_vm_bind bind = {
        .vm_id = ctx->vm, .num_binds = 1, .stride = sizeof(op), .userptr = (uintptr_t)&op,
    };
    return ioctl(ctx->fd, DRM_IOCTL_ASAHI_VM_BIND, &bind);
}

// PRIME returns the existing GEM handle without taking a second reference.
static int drop_handle(struct ba_device *dev, struct mapping *m)
{
    for (struct mapping *p = dev->imports; p; p = p->next)
        if (p != m && p->handle == m->handle)
            return 0;
    struct drm_gem_close gem = { .handle = m->handle };
    return ioctl(dev->ctx->fd, DRM_IOCTL_GEM_CLOSE, &gem);
}

int ba_import_dmabuf(struct ba_device *dev, int fd, uint64_t offset, size_t bytes,
                     uint64_t *va, uint32_t *handle)
{
    struct stat st;
    if (!dev || !va || !handle || fd < 0 || !bytes || bytes % PAGE_BYTES ||
        offset % PAGE_BYTES || fstat(fd, &st) || st.st_size <= 0 ||
        offset > (uint64_t)st.st_size || bytes > (uint64_t)st.st_size - offset)
        return -1;

    // First fit below USC. open_buffers verified vm_start <= BA_BASE and
    // placed the kernel window above data. All ba_alloc VAs are higher.
    uint64_t addr = pages(dev->ctx->vm_start ? dev->ctx->vm_start : PAGE_BYTES);
    struct mapping **link = &dev->imports;
    while (*link && bytes > (*link)->va - addr) {
        addr = (*link)->va + (*link)->bytes;
        link = &(*link)->next;
    }
    if (addr > BA_BASE || bytes > BA_BASE - addr)
        return -1;
    struct mapping *m = calloc(1, sizeof(*m));
    if (!m)
        return -1;
    struct drm_prime_handle prime = { .fd = fd };
    // An export of our own staging BO still belongs to ba_free.
    if (ioctl(dev->ctx->fd, DRM_IOCTL_PRIME_FD_TO_HANDLE, &prime) ||
        !prime.handle || prime.handle == dev->staging_handle) {
        free(m);
        return -1;
    }
    *m = (struct mapping){ *link, addr, bytes, prime.handle, 0 };
    if (bind_one(dev->ctx, (struct drm_asahi_gem_bind_op){
            .addr = addr, .offset = offset, .range = bytes, .handle = prime.handle,
            .flags = DRM_ASAHI_BIND_READ | DRM_ASAHI_BIND_WRITE })) {
        drop_handle(dev, m);
        free(m);
        return -1;
    }
    *link = m;
    *va = addr;
    *handle = prime.handle;
    return 0;
}

int ba_release_dmabuf(struct ba_device *dev, uint64_t va, uint32_t handle)
{
    if (!dev || ba_busy(dev))
        return -1;
    struct mapping **link = &dev->imports;
    while (*link && (*link)->va != va)
        link = &(*link)->next;
    struct mapping *m = *link;
    if (!m || m->handle != handle)
        return -1;
    if (!m->unbound && bind_one(dev->ctx, (struct drm_asahi_gem_bind_op){
            .addr = va, .range = m->bytes, .flags = DRM_ASAHI_BIND_UNBIND }))
        return -1;
    m->unbound = 1; // Retry only GEM_CLOSE if it failed.
    if (drop_handle(dev, m))
        return -1;
    *link = m->next;
    free(m);
    return 0;
}

int ba_busy(const struct ba_device *dev)
{
    for (unsigned i = 0; i < AGX_FENCE_SLOTS; ++i)
        if (dev->ctx->live[i])
            return 1;
    return 0;
}

int ba_free(struct ba_device *dev, void *ptr, uint64_t va, size_t bytes, uint32_t handle)
{
    // CPU mappings are independent of the GPU VA. On a persistent wait
    // failure drop only the host mapping. The private DRM file keeps the
    // GEM handle and GPU binding until VM teardown. Never reuse that VA.
    if (ba_busy(dev))
        ba_drain(dev);
    munmap(ptr, pages(bytes));
    if (ba_busy(dev))
        return -1;
    int rc = agx_release_bo(dev->ctx, va, pages(bytes), handle);
    if (!rc && handle == dev->staging_handle)
        dev->staging_handle = 0;
    return rc;
}

int ba_upload(struct ba_device *dev, struct ba_kernel *k, const void *code)
{
    if (!code || k->magic != BA_MAGIC || !k->code_size ||
        ((k->mask & BA_EXTRA_MASK) && !(k->mask & BA_EXTENDED)) ||
        k->code_size > BA_CODE_LIMIT || k->launch_words != BA_DISPATCH_WORDS ||
        k->code_size > dev->code_size - dev->code_cursor)
        return -1;
    if ((k->mask & BA_EXTRA_MASK) && !dev->extra) {
        dev->extra = agx_map_bo(dev->ctx, BA_EXTRA_VA, pages(dev->capacity * sizeof(*dev->extra)),
                                DRM_ASAHI_BIND_READ);
        if (!dev->extra)
            return -1;
    }
#ifdef BA_AGX3
    if (k->code_patch != dev->code_cursor || k->arg_offset > BA_USC_BYTES - 8 ||
        k->launch[2] != (uint32_t)(BA_GRID_VA >> 6))
        return -1;
#ifdef BA_G15S
    // Both templates must address the same IOTO slot. The legacy launch
    // cannot encode a spill reservation, so the HAL200 one must have none.
    if (k->launch[1] != (uint32_t)(BA_GRID_VA >> 32) << 16 || k->launch[3] != 0x40 ||
        k->hal200_prefix[0] != k->launch[0] ||
        k->hal200_prefix[1] != (uint32_t)(BA_GRID_VA >> 38) << 22 ||
        k->hal200_prefix[2] != k->launch[2] ||
        k->hal200_prefix[3] != (0x40000000u | (uint32_t)(BA_GRID_VA >> 40)) ||
        k->launch[BA_DISPATCH_WORDS - 1] != 0x600215feu || k->end_words[0] != 0x40000000u)
        return -1;
    // Only the HAL200 subkernel bits change for a one-dimensional grid.
    if (k->launch[BA_LOCAL_WORD + 1] == 1 && k->launch[BA_LOCAL_WORD + 2] == 1 &&
        k->launch_1d != (k->launch[0] & ~0xe0000u))
        return -1;
#endif
#else
    if (k->code_patch > BA_USC_BYTES - 4 || k->launch[1] != BA_GRID_VA - USC_BASE)
        return -1;
#ifdef BA_G14X
    if (k->launch[2] != 0u || k->launch[3] != 0x40000000u)
        return -1;
#endif
    uint32_t entry;
    memcpy(&entry, k->usc + k->code_patch, 4);
    if (entry - (BA_PROGRAM_VA - USC_BASE) >= k->code_size)
        return -1;
    entry += dev->code_cursor;
    memcpy(k->usc + k->code_patch, &entry, 4);
#endif
    memcpy(dev->arena + dev->code_cursor, code, k->code_size);
    dev->code_cursor += (k->code_size + 127) & ~127u;
    return 0;
}

int ba_begin(struct ba_device *dev, unsigned first)
{
    if (first >= dev->capacity)
        return -1;
    dev->first = dev->count = first;
    dev->control = 0;
    dev->words = first * BA_LAUNCH_WORDS;
    return 0;
}
// Transport packets always retain full barriers, including joined spans.
int ba_begin_control(struct ba_device *dev, unsigned first)
{
    if (ba_begin(dev, first))
        return -1;
    dev->control = 1;
    return 0;
}

void ba_reset(struct ba_device *dev)
{
    ba_begin(dev, 0);
}

// Even a full fence ring must fit the legacy G13 work queue.
_Static_assert(BA_BATCH_MAX <= AGX_MAX_COMMANDS && BA_BATCH_MAX * AGX_FENCE_SLOTS < 127, "CDM slots");

unsigned ba_batch_limit(const struct ba_device *dev)
{
    return dev->ctx->max_commands < BA_BATCH_MAX ? dev->ctx->max_commands : BA_BATCH_MAX;
}

int ba_queue_many(struct ba_device *dev, const struct ba_span *streams, unsigned n)
{
    return ba_queue_many_sync(dev, streams, n, -1, NULL);
}

int ba_queue_many_sync(struct ba_device *dev, const struct ba_span *streams, unsigned n,
                       int in_fd, int *out_fd)
{
    if (out_fd)
        *out_fd = -1;
    if (!dev || in_fd < -1 || !streams || !n || n > ba_batch_limit(dev))
        goto fail;
    size_t offsets[BA_BATCH_MAX], lengths[BA_BATCH_MAX];
    for (unsigned i = 0; i < n; ++i) {
        const unsigned first = streams[i].first, count = streams[i].count;
        const unsigned max_words = count * BA_DISPATCH_WORDS;
        const unsigned words = streams[i].words ? streams[i].words : max_words;
        if (!count || first >= dev->capacity || count > dev->capacity - first || words > max_words) {
            fprintf(stderr, "Invalid span: first %u, count %u, words %u of %u, capacity %u\n",
                    first, count, words, max_words, dev->capacity);
            goto fail;
        }
        offsets[i] = BA_STREAM_VA - BA_TEXT_VA + first * BA_LAUNCH_WORDS * 4u;
        lengths[i] = (words + BA_END_WORDS) * 4u;
    }
    unsigned slot = dev->next_fence;
    // Never overwrite an unretired fence, even for an identical replay.
    if (agx_retire(dev->ctx, slot))
        goto fail;
#ifdef BA_G13
    if (dev->join_offset && n > 1) {
        // Join only the spans of this cut. In particular, outgoing mark
        // and incoming wait must remain in different GPU jobs. Preserve
        // the full barrier on each span and only the last termination.
        const size_t end = BA_END_WORDS * sizeof(uint32_t);
        size_t total = end;
        for (unsigned i = 0; i < n; ++i)
            total += lengths[i] - end;
        if (total <= BA_JOIN_BYTES) {
            const size_t offset = dev->join_offset + slot * BA_JOIN_BYTES;
            uint8_t *dst = (uint8_t *)dev->stream + offset;
            for (unsigned i = 0; i < n; ++i) {
                const uint32_t *src = dev->stream + streams[i].first * BA_LAUNCH_WORDS;
                const size_t bytes = lengths[i] - (i + 1 < n ? end : 0);
                memcpy(dst, src, bytes);
                dst += bytes;
            }
            offsets[0] = BA_STREAM_VA - BA_TEXT_VA + offset;
            lengths[0] = total;
            n = 1;
        }
    }
#endif
    int rc = n == 1 && in_fd < 0 && !out_fd
           ? agx_enqueue(dev->ctx, slot, offsets[0], lengths[0])
           : agx_enqueue_many(dev->ctx, slot, offsets, lengths, n, in_fd, out_fd);
    // Export failure still occupies the slot and transfers the input fd.
    if (rc && !dev->ctx->live[slot])
        goto fail;
    dev->next_fence = (slot + 1) % AGX_FENCE_SLOTS;
    if (in_fd >= 0 || dev->ctx->drain_start)
        dev->ctx->drain_start = slot + 1;
    return rc;
fail:
    if (in_fd >= 0)
        close(in_fd);
    return -1;
}

int ba_queue(struct ba_device *dev, unsigned first, unsigned count)
{
    const struct ba_span stream = {first, count, 0};
    return ba_queue_many(dev, &stream, 1);
}

unsigned ba_stream_words(const struct ba_device *dev)
{
    return dev->words - dev->first * BA_LAUNCH_WORDS;
}

int ba_drain(struct ba_device *dev)
{
    return agx_drain(dev->ctx);
}

int ba_record_extra(struct ba_device *dev, const struct ba_kernel *k, const struct ba_args *a,
                    const struct ba_extra *extra, int keep_barrier)
{
    if (dev->count >= dev->capacity || k->launch_words != BA_DISPATCH_WORDS)
        return -1;
    if (!keep_barrier && dev->policy[BA_ELIDE_BARRIERS] == BA_OFF)
        return -1;
    // Validate before overwriting the previous termination record.
    for (unsigned i = 0; i < 3; i++) {
        unsigned width = k->launch[i + BA_LOCAL_WORD];
        if (!width || !a->groups[i] || a->groups[i] > UINT32_MAX / width)
            return -1;
    }
    for (unsigned i = 0; i < BA_MAX_BINDINGS; ++i)
        if ((k->mask & (1u << i)) && !a->buffers[i])
            return -1;
    if (k->mask & BA_EXTRA_MASK) {
        if (!(k->mask & BA_EXTENDED) || !extra || !dev->extra)
            return -1;
        for (unsigned i = 0; i < BA_EXTRA_BINDINGS; ++i)
            if ((k->mask & (1u << (i + BA_MAX_BINDINGS))) && !extra->buffers[i])
                return -1;
    }
    const unsigned nwords = (keep_barrier || dev->control) ? k->launch_words : k->launch_words - 1;
    unsigned slot = dev->count;
    uint32_t *d = dev->stream + dev->words;
    uint8_t *usc = dev->usc + slot * BA_USC_BYTES;
    memcpy(usc, k->usc, BA_USC_BYTES);
#ifdef BA_AGX3
    // All 1 KiB IOTO slots stay in the same 4 GiB window. Both layouts
    // encode the low VA in 64 B units and keep the same grid and barrier.
    memcpy(d, k->launch, nwords * 4);
#ifdef BA_G15S
    const int hal200 = dev->ctx->backend->g15_hal200_launch;
    if (hal200)
        memcpy(d, k->hal200_prefix, sizeof(k->hal200_prefix));
#else
    const int hal200 = 1;
#endif
    d[2] += slot * (BA_USC_BYTES / 64);
    for (unsigned i = 0; i < 3; ++i)
        d[i + BA_GLOBAL_WORD] = a->groups[i] * d[i + BA_LOCAL_WORD];
    if (hal200 && d[5] == 1 && d[6] == 1)
        d[0] = k->launch_1d;
    uint64_t word;
    memcpy(&word, usc + k->arg_offset, 8);
    for (unsigned i = 0; i < BA_SLOT_BITS; ++i)
        if ((slot >> i) & 1)
            word |= k->arg_bits[i];
    memcpy(usc + k->arg_offset, &word, 8);
#else
    // Only patch the preceding in-graph barrier after validating its
    // consumer. Keep the last dispatch full for the host or next packet.
    // 0x170 lost RMS writes. Bit 2 was necessary in the two-launch test.
    if (slot != dev->first && dev->narrow && !dev->control && d[-1] == 0x600fffffu)
        d[-1] = 0x60000174u;
    memcpy(d, k->launch, nwords * 4);
    d[1] += slot * BA_USC_BYTES;
    for (unsigned i = 0; i < 3; i++)
        d[i + BA_GLOBAL_WORD] = a->groups[i] * d[i + BA_LOCAL_WORD];
    // The first two USC records are Uniform. Buffer bits 2..39 occupy
    // bits 26..63. Keep the tag, start and size from Mesa's packer.
    for (unsigned j = 0; j < 2; ++j) {
        uint64_t desc;
        memcpy(&desc, usc + 8 * j, 8);
        desc += (uint64_t)slot * 256 << 24;
        memcpy(usc + 8 * j, &desc, 8);
    }
#endif
    uint8_t *dst = dev->args + slot * 256;
    if (k->mask & BA_EXTENDED) {
        struct ba_extended_slot ext = {
            .args = *a,
            .push_va = BA_ARGS_VA + slot * 256 + offsetof(struct ba_args, push),
        };
        if (k->mask & BA_EXTRA_MASK) {
            dev->extra[slot] = *extra;
            ext.extra_va = BA_EXTRA_VA + slot * sizeof(*extra);
        }
        memcpy(dst, &ext, sizeof(ext));
    } else {
        memcpy(dst, a, sizeof(*a));
    }
    memcpy(d + nwords, k->end_words, BA_END_WORDS * 4);
    ++dev->count;
    dev->words += nwords;
    return 0;
}

int ba_record_ex(struct ba_device *dev, const struct ba_kernel *k, const struct ba_args *a, int keep_barrier)
{
    return ba_record_extra(dev, k, a, NULL, keep_barrier);
}

int ba_record(struct ba_device *dev, const struct ba_kernel *k, const struct ba_args *a)
{
    return ba_record_ex(dev, k, a, 1);
}

// The private buffer is shared only by adjacent split / merge dispatches.
// CDM barriers order its use, including reuse between layers.
int ba_prepare_scratch(struct ba_device *dev)
{
    if (!dev->scratch)
        dev->scratch = agx_map_bo(dev->ctx, BA_SCRATCH_VA, BA_SCRATCH_BYTES,
                                  DRM_ASAHI_BIND_READ | DRM_ASAHI_BIND_WRITE);
    return dev->scratch ? 0 : -1;
}

int ba_run(struct ba_device *dev)
{
    if (!dev->count || dev->first)
        return -1;
    return agx_submit(dev->ctx, BA_STREAM_VA - BA_TEXT_VA, (dev->words + BA_END_WORDS) * 4);
}
