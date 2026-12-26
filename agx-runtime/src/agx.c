/* SPDX-License-Identifier: MIT */
#define _GNU_SOURCE
#include "agx.h"
#include "agx-runtime/runtime.h"
#include "native.h"
#include "native_g14x.h"
#include "native_g15s.h"
#include "native_m4.h"
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <linux/sync_file.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <time.h>
#include <unistd.h>
#include <asahi_drm.h>

#define DATA_BYTES ((sizeof(struct tensors) + PAGE_BYTES - 1) & ~(size_t)(PAGE_BYTES - 1))
#define KERNEL_WINDOW (UINT64_C(32) << 30) /* virtual only, as in Mesa */

#include "agx_internal.h"

#define EVIDENCE(...)
#define CAP(...)
#define TUNE(...)
#define CHIP(...)
#define TARGET(name, magic, header) enum { name##_magic = magic };
#include "../chips.def"
#undef TARGET
#undef CHIP

#define BLOB(array) { array, sizeof(array) }
static const struct backend g13s = {
    .magic = g13s_magic,
    .usc_base = USC_BASE, .text_va = TEXT_VA, .data_va = DATA_VA,
    .end = BLOB(cdm_end),
    .add = { BLOB(add_code), BLOB(add_usc), BLOB(add_dispatch) },
    .matvec = { BLOB(matvec_code), BLOB(matvec_usc), BLOB(matvec_dispatch) },
    .q4 = { .code = BLOB(q4_code), .loader = BLOB(q4_usc) },
    .grids = q4_grids,
};
static const struct backend g14x = {
    .magic = g14x_magic,
    .usc_base = USC_BASE, .text_va = TEXT_VA, .data_va = DATA_VA,
    .end = BLOB(cdm_end),
    .add = { BLOB(add_code), BLOB(add_usc), BLOB(g14x_add_dispatch) },
    .matvec = { BLOB(matvec_code), BLOB(matvec_usc), BLOB(g14x_matvec_dispatch) },
    .q4 = { .code = BLOB(q4_code), .loader = BLOB(q4_usc) },
    .grids = g14x_q4_grids,
};
/* The two T6030 launch layouts share all code, loaders and addresses. */
#define G15S_BACKEND(prefix, hal200) { \
    .magic = g15s_magic, .g15_hal200_launch = hal200, \
    .usc_base = AGX3_USC_BASE, .text_va = AGX3_TEXT_VA, .data_va = AGX3_DATA_VA, \
    .helper = BLOB(g15s_usc_base), .end = BLOB(g15s_cdm_end), \
    .add = { BLOB(g15s_add_code), BLOB(g15s_add_ioto), BLOB(prefix##_add_dispatch) }, \
    .matvec = { BLOB(g15s_matvec_code), BLOB(g15s_matvec_ioto), BLOB(prefix##_matvec_dispatch) }, \
    .q4 = { .code = BLOB(g15s_q4_code), .loader = BLOB(g15s_q4_ioto) }, \
    .grids = prefix##_q4_grids, \
}
static const struct backend g15s = G15S_BACKEND(g15s, 0);
static const struct backend g15s_hal200 = G15S_BACKEND(g15s_hal200, 1);
#undef G15S_BACKEND
static const struct backend g16s = {
    .magic = g16s_magic,
    .usc_base = M4_USC_BASE, .text_va = M4_TEXT_VA, .data_va = M4_DATA_VA,
    .helper = BLOB(m4_usc_base), .end = BLOB(m4_cdm_end),
    .add = { BLOB(m4_add_code), BLOB(m4_add_ioto), BLOB(m4_add_dispatch) },
    .matvec = { BLOB(m4_matvec_code), BLOB(m4_matvec_ioto), BLOB(m4_matvec_dispatch) },
    .q4 = { .code = BLOB(m4_q4_code), .loader = BLOB(m4_q4_ioto) },
    .grids = m4_q4_grids,
};
#undef BLOB

static int allow_unvalidated(void)
{
    const char *v = getenv("AGX_ALLOW_UNVALIDATED");
    return v && !strcmp(v, "1");
}

/* M2 Pro and Max need g14x because their CDM launch carries two extra words
 * (Mesa's CDM_UNK_G14X). Dual-die Ultra chips and newer generations stay in
 * unsupported_chip_stubs[] below until their listed work is verified on
 * hardware. */
enum { TESTED, OPT_IN };
static const struct chip {
    uint32_t chip_id, generation, variant, clusters;
    const struct backend *backend;
    int access;
    const char *name, *target;
} chips[] = {
#define TARGET(...)
#define CHIP(id, generation, variant, clusters, target, access, name, evidence) \
    {id, generation, variant, clusters, &target, access, name, #target},
#include "../chips.def"
#undef CHIP
#undef TARGET
#undef CAP
#undef TUNE
#undef EVIDENCE
};

/* Contributor stubs for unsupported Apple Silicon GPUs.
 *
 * Each entry explains what is missing before that chip can safely move into
 * chips.def or get its own target pack. Keep these refused until the
 * listed work is verified on physical hardware.
 *
 * Matching rules: 0 is a wildcard for chip_id / variant; min_generation
 * matches gpu_generation >= min_generation when generation == 0. */
struct unsupported_chip_stub {
    uint32_t chip_id;
    uint32_t generation;
    uint32_t min_generation;
    uint32_t variant;
    const char *name;
    const char *todo;
};

static const struct unsupported_chip_stub unsupported_chip_stubs[] = {
    /* M1 Ultra (T6002 / G13D, 2 dies, 8 clusters):
     * Same 9-word AGX2 launch and ISA as g13s, so no new pack format is needed,
     * but cross-die CDM barrier coherency (Mesa libagx_dgc.h unk_24/unk_26)
     * and dual-die memory visibility have not been verified on hardware.
     * To contribute: verify cross-die barriers and startup self-checks on an
     * M1 Ultra, then add it to chips.def with target g13s. */
    {
        .chip_id = 0x6002, .generation = 13, .variant = 'D',
        .name = "M1 Ultra (G13D, dual-die)",
        .todo = "needs cross-die CDM barrier coherency (unk_24/unk_26) verified on hardware before enabling g13s",
    },

    /* M2 Ultra (T6022 / G14D, 2 dies, 8 clusters):
     * Same 11-word AGX2 launch (CDM_UNK_G14X) and ISA as g14x, so it can reuse
     * the g14x pack once cross-die CDM barrier coherency (unk_24/unk_26) and
     * dual-die memory visibility are verified on hardware.
     * To contribute: verify dual-die barriers and startup self-checks on an
     * M2 Ultra, then add it to chips.def with target g14x. */
    {
        .chip_id = 0x6022, .generation = 14, .variant = 'D',
        .name = "M2 Ultra (G14D, dual-die)",
        .todo = "needs cross-die CDM barrier coherency (unk_24/unk_26) verified on hardware before enabling g14x",
    },

    /* G15S has its own untested target. The other variants cannot inherit it. */
    {
        .generation = 15, .variant = 'G',
        .name = "M3 (G15G)",
        .todo = "needs verified G15G instruction scheduling and VM layout",
    },
    {
        .generation = 15, .variant = 'C',
        .name = "M3 Max (G15C)",
        .todo = "needs a four-cluster helper page and a qualified driver and pack",
    },
    {
        .generation = 15, .variant = 'D',
        .name = "M3 Ultra (G15D, dual-die)",
        .todo = "needs cross-die scheduling and memory visibility checks",
    },
    {
        .generation = 15,
        .name = "M3 family (G15)",
        .todo = "only T6030 with two clusters has an opt-in G15S target",
    },

    /* Mesa can compile M5/M6 shaders. We have no HAL300 launcher. */
    {
        .min_generation = 17,
        .name = "M5+ family (gen >= 17)",
        .todo = "needs a matching loader, command stream and validated target pack (docs/CHIPS.md)",
    },
};

static const struct unsupported_chip_stub *
find_unsupported_stub(const struct drm_asahi_params_global *p)
{
    for (size_t i = 0; i < sizeof(unsupported_chip_stubs) / sizeof(*unsupported_chip_stubs); ++i) {
        const struct unsupported_chip_stub *s = &unsupported_chip_stubs[i];
        if (s->chip_id && p->chip_id != s->chip_id)
            continue;
        if (s->generation && p->gpu_generation != s->generation)
            continue;
        if (s->min_generation && p->gpu_generation < s->min_generation)
            continue;
        if (s->variant && p->gpu_variant != s->variant)
            continue;
        return s;
    }
    return NULL;
}

static const struct chip *find_chip(const struct drm_asahi_params_global *p)
{
    for (size_t i = 0; i < sizeof(chips) / sizeof(*chips); ++i) {
        const struct chip *c = &chips[i];
        if (p->chip_id == c->chip_id && p->gpu_generation == c->generation &&
            p->gpu_variant == c->variant &&
            (!c->clusters || p->num_clusters_total == c->clusters))
            return c;
    }
    return NULL;
}

/* A known SoC can still have a driver interface we cannot encode. */
static int compatible_abi(const struct backend *b, const struct drm_asahi_params_global *p)
{
    const int g15 = b->magic == g15s_magic;
    const unsigned usc = g15 || b == &g16s ? 3 : 2;
    const unsigned hal = b == &g16s ? DRM_ASAHI_GPU_HAL_200 : DRM_ASAHI_GPU_HAL_LEGACY;
    if (p->usc_generation != usc || p->gpu_hal_generation != hal) {
        fprintf(stderr, "Refusing incompatible Aurora ABI for chip=0x%x: expected usc=%u hal=%u, got usc=%u hal=%u\n",
                p->chip_id, usc, hal, p->usc_generation, p->gpu_hal_generation);
        return 0;
    }
    if (g15 && p->num_dies != 1) {
        fprintf(stderr, "Refusing G15S: expected one die, got %u\n", p->num_dies);
        return 0;
    }
    if (usc == 3 && p->num_cores_per_cluster != AGX3_CORES_PER_CLUSTER) {
        fprintf(stderr, "Refusing chip=0x%x: expected %u cores per cluster, got %u\n",
                p->chip_id, AGX3_CORES_PER_CLUSTER, p->num_cores_per_cluster);
        return 0;
    }
    return 1;
}

struct command {
    struct drm_asahi_cmd_header header;
    struct drm_asahi_cmd_compute compute;
};

/* Mesa describes a 128-byte legacy payload. Aurora's kernel header appends
 * fields for newer GPUs. Always submit only the common prefix, including
 * zeroed timestamp copies, independently of which header we built with. */
#define COMPUTE_BYTES (offsetof(struct drm_asahi_cmd_compute, ts_end_copies) + \
                       sizeof(((struct drm_asahi_cmd_compute *)0)->ts_end_copies))
#define COMMAND_BYTES (offsetof(struct command, compute) + COMPUTE_BYTES)
_Static_assert(COMPUTE_BYTES == 128 && COMMAND_BYTES == 136 &&
               offsetof(struct drm_asahi_cmd_compute, cdm_ctrl_stream_base) == 8 &&
               offsetof(struct drm_asahi_cmd_compute, cdm_ctrl_stream_end) == 16,
               "unexpected Aurora compute ABI");
_Static_assert(offsetof(struct image, add) == 0 && offsetof(struct program, args) == 0,
               "generated shader arguments moved");

_Static_assert(sizeof(m4_usc_base) <= 0x340u && 0x350u <= PAGE_BYTES, "USC base page overflow");
_Static_assert(sizeof(g15s_usc_base) <= 0x340u, "G15S USC base page overflow");

static void init_helper(struct agx *ctx)
{
    if (!ctx->helper)
        return;
    const struct backend *b = ctx->backend;
    memset(ctx->helper, 0, PAGE_BYTES);
    memcpy(ctx->helper, b->helper.data, b->helper.size);
    /* Mesa's agx3_build_usc_base_page fills helper return terminals past the
     * two 10-slot tables on native AGX3 parts with more than two clusters
     * (such as M4 Max, 4x10). Keep the zero terminator dword at +0x340. */
    if (b == &g16s && ctx->num_clusters > 2) {
        static const uint8_t terminal[16] = {
            0xf7, 0x03, 0xaa, 0x00, 0x8f, 0x02, 0x54, 0x01,
            0x06, 0x00, 0x06, 0x00, 0x06, 0x00, 0x06, 0x00,
        };
        for (size_t off = 0x2c0; off + sizeof(terminal) <= 0x340; off += sizeof(terminal))
            memcpy(ctx->helper + off, terminal, sizeof(terminal));
        for (size_t off = 0x350; off + sizeof(terminal) <= PAGE_BYTES; off += sizeof(terminal))
            memcpy(ctx->helper + off, terminal, sizeof(terminal));
    }
}

static int install_shader(struct program *dst, uint8_t *ioto, const struct shader *s)
{
    size_t capacity = ioto ? sizeof(((struct image *)0)->ioto[0]) : sizeof(dst->usc);
    if (s->code.size > sizeof(dst->code) || s->loader.size > capacity)
        return -1;
    memcpy(dst->code, s->code.data, s->code.size);
    memcpy(ioto ? ioto : dst->usc, s->loader.data, s->loader.size);
    return 0;
}

/* Each dispatch includes its own memory barrier. A following add reads
 * the previous result directly from y, with no intermediate CPU wait. */
static size_t encode_stream(uint8_t *dst, size_t capacity, const struct backend *b,
                            struct blob first, size_t adds)
{
    if (!first.size || !b->add.dispatch.size || first.size > capacity ||
        b->end.size > capacity - first.size ||
        adds > (capacity - first.size - b->end.size) / b->add.dispatch.size)
        return 0;
    memcpy(dst, first.data, first.size);
    size_t pos = first.size;
    for (size_t i = 0; i < adds; ++i) {
        memcpy(dst + pos, b->add.dispatch.data, b->add.dispatch.size);
        pos += b->add.dispatch.size;
    }
    memcpy(dst + pos, b->end.data, b->end.size);
    return pos + b->end.size;
}

static int encode(struct agx *ctx)
{
    const struct backend *b = ctx->backend;
    struct image *im = ctx->text;
    memset(im, 0, PAGE_BYTES);
    init_helper(ctx);
    uint64_t y = b->data_va + offsetof(struct tensors, y);
    im->add.args = (struct arguments){ y, b->data_va + offsetof(struct tensors, peer), y };
    im->matvec.args = (struct arguments){
        b->data_va + offsetof(struct tensors, weights), b->data_va + offsetof(struct tensors, x), y,
    };
    if (install_shader(&im->add, ctx->helper ? im->ioto[0] : NULL, &b->add) ||
        install_shader(&im->matvec, ctx->helper ? im->ioto[1] : NULL, &b->matvec))
        return -1;
    ctx->lengths[ADD] = encode_stream(im->single, sizeof(im->single), b, b->add.dispatch, 0);
    ctx->lengths[ADD_CHAIN] = encode_stream(im->chain, sizeof(im->chain), b, b->add.dispatch, BATCH - 1);
    ctx->lengths[MATVEC] = encode_stream(im->linear, sizeof(im->linear), b, b->matvec.dispatch, 0);
    ctx->lengths[MATVEC_ADD] = encode_stream(im->linear_bias, sizeof(im->linear_bias),
                                              b, b->matvec.dispatch, 1);
    for (size_t i = 0; i < sizeof(ctx->lengths) / sizeof(*ctx->lengths); ++i)
        if (!ctx->lengths[i])
            return -1;
    return 0;
}

static void limit(const char *name, uint64_t value)
{
    if (value == UINT64_MAX)
        printf("%s=unreported\n", name);
    else if (!value)
        printf("%s=no driver limit\n", name);
    else
        printf("%s=%llu bytes (%.2f GiB)\n", name, (unsigned long long)value, value / 1073741824.0);
}

static unsigned enabled_cores(const struct drm_asahi_params_global *p)
{
    unsigned cores = 0;
    for (unsigned i = 0; i < p->num_clusters_total && i < DRM_ASAHI_MAX_CLUSTERS; ++i)
        cores += __builtin_popcountll(p->core_masks[i]);
    return cores;
}

/* Check the DRM driver before sending any driver-specific ioctl. */
struct renderer {
    char path[64], name[32];
    struct drm_version version;
};

static int open_driver(const char *node, struct renderer *r, int verbose)
{
    int fd = open(node, O_RDWR | O_CLOEXEC);
    if (fd < 0) {
        if (verbose)
            perror(node);
        return -1;
    }
    memset(r->name, 0, sizeof(r->name));
    r->version = (struct drm_version){ .name = r->name, .name_len = sizeof(r->name) - 1 };
    if (ioctl(fd, DRM_IOCTL_VERSION, &r->version)) {
        if (verbose)
            perror("DRM_IOCTL_VERSION");
    } else if (!strcmp(r->name, "aurora") || !strcmp(r->name, "asahi")) {
        return fd;
    } else if (verbose) {
        fprintf(stderr, "%s: unsupported DRM driver '%s'\n", node, r->name);
    }
    close(fd);
    return -1;
}

#define DRI "/dev/dri/"
#define FIRST_NODE DRI "renderD128"

static int render_name(const char *name)
{
    if (strncmp(name, "renderD", 7) || !name[7])
        return 0;
    const char *digits = name + 7;
    return strspn(digits, "0123456789") == strlen(digits);
}

static int select_driver(const char *node, struct renderer *r)
{
    char *selected = r->path;
    // Explicit low-level callers supply their own path. The public override
    // names exactly one render node and never falls back to another device.
    if (node)
        return open_driver(node, r, 1);
    const char *override = getenv("AGX_RENDER_NODE");
    if (override) {
        if (strncmp(override, DRI, sizeof(DRI) - 1) || !render_name(override + sizeof(DRI) - 1) ||
            strlen(override) >= sizeof(r->path)) {
            fprintf(stderr, "AGX_RENDER_NODE must name a /dev/dri/renderD* device\n");
            return -1;
        }
        strcpy(selected, override);
        return open_driver(selected, r, 1);
    }
    strcpy(selected, FIRST_NODE);
    int fd = open_driver(selected, r, 0);
    if (fd >= 0)
        return fd;
    struct dirent **entries = NULL;
    int count = scandir("/dev/dri", &entries, NULL, versionsort);
    for (int i = 0; i < count; ++i) {
        const char *name = entries[i]->d_name;
        if (fd < 0 && render_name(name) && strlen(name) + sizeof(DRI) <= sizeof(r->path) &&
            strcmp(name, "renderD128")) {
            strcpy(selected, DRI);
            strcat(selected, name);
            fd = open_driver(selected, r, 0);
        }
        free(entries[i]);
    }
    free(entries);
    if (fd < 0)
        fprintf(stderr, "AGX: no accessible aurora or asahi render node in /dev/dri. Check the driver and render group.\n");
    return fd;
}

static int identify(const char *node, struct drm_asahi_params_global *p, int q4, struct renderer *probe)
{
    struct renderer local;
    struct renderer *r = probe ? probe : &local;
    int fd = select_driver(node, r);
    if (fd < 0)
        return -1;
    const struct drm_version version = r->version;
    if (q4 && (version.version_major != 1 || version.version_minor != 0)) {
        fprintf(stderr, "Refusing Q4 submission: expected DRM 1.0, got %d.%d\n",
                version.version_major, version.version_minor);
        goto fail;
    }
    /* GET_PARAMS does not return how much of the optional tail was copied. */
    *p = (struct drm_asahi_params_global){
        .memory_limit = UINT64_MAX, .client_memory_limit = UINT64_MAX,
    };
    struct drm_asahi_get_params get = { .pointer = (uintptr_t)p, .size = sizeof(*p) };
    if (ioctl(fd, DRM_IOCTL_ASAHI_GET_PARAMS, &get)) {
        perror("ASAHI_GET_PARAMS");
        goto fail;
    }
    if (probe)
        return fd;
    printf("driver=%s chip=0x%x gpu=G%u%c cores=%u usc=%u hal=%u page=%ld\n",
           r->name, p->chip_id, p->gpu_generation, (char)p->gpu_variant, enabled_cores(p),
           p->usc_generation, p->gpu_hal_generation, sysconf(_SC_PAGESIZE));
    printf("drm_version=%d.%d.%d features=0x%016llx\n",
           version.version_major, version.version_minor, version.version_patchlevel,
           (unsigned long long)p->features);
    printf("clusters=%u cores_per_cluster=%u\n", p->num_clusters_total, p->num_cores_per_cluster);
    limit("device_limit", p->memory_limit);
    limit("drm_file_limit", p->client_memory_limit);
    printf("gem_userptr=%s\n", (p->features & DRM_ASAHI_FEATURE_USERPTR) ? "yes" : "no");
    printf("idle_vm_reclaim=%s\n",
           (p->features & DRM_ASAHI_FEATURE_IDLE_VM_RECLAIM) ? "yes" : "no");
    return fd;
fail:
    close(fd);
    return -1;
}

int agx_probe(const char *node)
{
    struct drm_asahi_params_global p;
    int fd = identify(node, &p, 0, NULL);
    if (fd < 0)
        return -1;
    char line[256];
    FILE *f = fopen("/proc/meminfo", "r");
    if (f) {
        while (fgets(line, sizeof(line), f))
            if (!strncmp(line, "MemTotal:", 9) || !strncmp(line, "MemAvailable:", 13) ||
                !strncmp(line, "SwapFree:", 9))
                fputs(line, stdout);
        fclose(f);
    }
    /* The renderer and the display are separate devices. Follow the
     * selected render node to Aurora's platform device. */
    struct stat st;
    if (!fstat(fd, &st) && S_ISCHR(st.st_mode)) {
        const char *attrs[] = { "gpu_mem_limit_pct", "gpu_memory" };
        for (unsigned i = 0; i < sizeof(attrs) / sizeof(*attrs); ++i) {
            char path[128];
            snprintf(path, sizeof(path), "/sys/dev/char/%u:%u/device/%s",
                     major(st.st_rdev), minor(st.st_rdev), attrs[i]);
            f = fopen(path, "r");
            if (f) {
                printf("%s\n", path);
                while (fgets(line, sizeof(line), f))
                    fputs(line, stdout);
                fclose(f);
            }
        }
    }
    return close(fd);
}

void *agx_map_bo(struct agx *ctx, uint64_t va, size_t bytes, uint32_t access)
{
    return agx_map_owned(ctx, va, bytes, access, NULL);
}

/* ggml allocates and frees buffers repeatedly over a VM's lifetime. */
int agx_release_bo(struct agx *ctx, uint64_t va, size_t bytes, uint32_t handle)
{
    struct drm_asahi_gem_bind_op op = {
        .addr = va, .range = bytes, .flags = DRM_ASAHI_BIND_UNBIND,
    };
    struct drm_asahi_vm_bind bind = {
        .vm_id = ctx->vm, .num_binds = 1, .stride = sizeof(op), .userptr = (uintptr_t)&op,
    };
    struct drm_gem_close close_bo = { .handle = handle };
    int rc = ioctl(ctx->fd, DRM_IOCTL_ASAHI_VM_BIND, &bind);
    return ioctl(ctx->fd, DRM_IOCTL_GEM_CLOSE, &close_bo) || rc ? -1 : 0;
}

static void *map_gem(struct agx *ctx, uint64_t va, size_t bytes, uint32_t access,
                     uint32_t *handle, int shared)
{
    struct drm_asahi_gem_create bo = {
        .size = bytes, .vm_id = shared ? 0 : ctx->vm,
        .flags = DRM_ASAHI_GEM_WRITEBACK | (shared ? 0 : DRM_ASAHI_GEM_VM_PRIVATE),
    };
    if (ioctl(ctx->fd, DRM_IOCTL_ASAHI_GEM_CREATE, &bo)) {
        perror("ASAHI_GEM_CREATE");
        return NULL;
    }
    struct drm_asahi_gem_bind_op op = {
        .addr = va, .range = bytes, .handle = bo.handle, .flags = access,
    };
    struct drm_asahi_vm_bind bind = {
        .vm_id = ctx->vm, .num_binds = 1, .stride = sizeof(op), .userptr = (uintptr_t)&op,
    };
    if (ioctl(ctx->fd, DRM_IOCTL_ASAHI_VM_BIND, &bind)) {
        perror("ASAHI_VM_BIND");
        struct drm_gem_close close_bo = { .handle = bo.handle };
        ioctl(ctx->fd, DRM_IOCTL_GEM_CLOSE, &close_bo);
        return NULL;
    }
    struct drm_asahi_gem_mmap_offset map = { .handle = bo.handle };
    if (ioctl(ctx->fd, DRM_IOCTL_ASAHI_GEM_MMAP_OFFSET, &map)) {
        perror("ASAHI_GEM_MMAP_OFFSET");
        agx_release_bo(ctx, va, bytes, bo.handle);
        return NULL;
    }
    void *ptr = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, ctx->fd, map.offset);
    if (ptr == MAP_FAILED) {
        perror("GEM mmap");
        agx_release_bo(ctx, va, bytes, bo.handle);
        return NULL;
    }
    if (handle)
        *handle = bo.handle;
    return ptr;
}

void *agx_map_owned(struct agx *ctx, uint64_t va, size_t bytes, uint32_t access,
                    uint32_t *handle)
{
    return map_gem(ctx, va, bytes, access, handle, 0);
}

void *agx_map_exportable(struct agx *ctx, uint64_t va, size_t bytes, uint32_t *handle)
{
    return map_gem(ctx, va, bytes, DRM_ASAHI_BIND_READ | DRM_ASAHI_BIND_WRITE, handle, 1);
}

/* A buffer that can leave this DRM file as a dma-buf, so another driver
 * (tb_xdma) can use the same pages as a DMA target. It is not VM private,
 * which is what makes it exportable. Bound read/write after the tensors. */
void *agx_link_bo(struct agx *ctx, size_t bytes, uint64_t *va, int *dmabuf)
{
    if (ctx->link || !bytes || bytes % PAGE_BYTES ||
        (ctx->q4_next && bytes > ctx->q4_end - ctx->q4_next))
        return NULL;
    struct drm_asahi_gem_create bo = { .size = bytes, .flags = DRM_ASAHI_GEM_WRITEBACK };
    if (ioctl(ctx->fd, DRM_IOCTL_ASAHI_GEM_CREATE, &bo)) {
        perror("ASAHI_GEM_CREATE shared");
        return NULL;
    }
    uint64_t addr = ctx->q4_next ? ctx->q4_next
                                 : ctx->backend->data_va + ctx->data_bytes + PAGE_BYTES;
    struct drm_asahi_gem_bind_op op = {
        .addr = addr, .range = bytes, .handle = bo.handle,
        .flags = DRM_ASAHI_BIND_READ | DRM_ASAHI_BIND_WRITE,
    };
    struct drm_asahi_vm_bind bind = {
        .vm_id = ctx->vm, .num_binds = 1, .stride = sizeof(op), .userptr = (uintptr_t)&op,
    };
    if (ioctl(ctx->fd, DRM_IOCTL_ASAHI_VM_BIND, &bind)) {
        perror("ASAHI_VM_BIND shared");
        return NULL;
    }
    struct drm_asahi_gem_mmap_offset map = { .handle = bo.handle };
    if (ioctl(ctx->fd, DRM_IOCTL_ASAHI_GEM_MMAP_OFFSET, &map)) {
        perror("ASAHI_GEM_MMAP_OFFSET shared");
        return NULL;
    }
    struct drm_prime_handle prime = { .handle = bo.handle, .flags = DRM_CLOEXEC | DRM_RDWR };
    if (ioctl(ctx->fd, DRM_IOCTL_PRIME_HANDLE_TO_FD, &prime)) {
        perror("PRIME_HANDLE_TO_FD");
        return NULL;
    }
    void *ptr = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, ctx->fd, map.offset);
    if (ptr == MAP_FAILED) {
        perror("shared GEM mmap");
        close(prime.fd);
        return NULL;
    }
    ctx->link = ptr;
    ctx->link_bytes = bytes;
    if (ctx->q4_next)
        ctx->q4_next += bytes;
    *va = addr;
    *dmabuf = prime.fd;
    return ptr;
}

struct arguments *agx_args(struct agx *ctx, enum kernel op)
{
    if (ctx->q4_next)
        return NULL;
    return op == ADD ? &ctx->text->add.args : op == MATVEC ? &ctx->text->matvec.args : NULL;
}

enum purpose { COMPUTE, MAP_TEST, COMPUTE_Q4 };

static const struct chip *check_chip(const struct drm_asahi_params_global *p,
                                     enum purpose purpose, size_t data_bytes)
{
    const struct chip *chip = find_chip(p);
    if (!chip) {
        const struct unsupported_chip_stub *stub = find_unsupported_stub(p);
        if (stub) {
            fprintf(stderr,
                    "Refusing %s: unsupported GPU %s chip=0x%x G%u%c (%ux%u, usc=%u, hal=%u): %s\n",
                    purpose == MAP_TEST ? "mapping" : "submission",
                    stub->name, p->chip_id, p->gpu_generation, (char)p->gpu_variant,
                    p->num_clusters_total, p->num_cores_per_cluster,
                    p->usc_generation, p->gpu_hal_generation, stub->todo);
        } else {
            fprintf(stderr,
                    "Refusing %s: unsupported GPU chip=0x%x G%u%c (%ux%u, usc=%u, hal=%u)\n",
                    purpose == MAP_TEST ? "mapping" : "submission",
                    p->chip_id, p->gpu_generation, (char)p->gpu_variant,
                    p->num_clusters_total, p->num_cores_per_cluster,
                    p->usc_generation, p->gpu_hal_generation);
        }
        return NULL;
    }
    const struct backend *b = chip->backend;
    if (!compatible_abi(b, p))
        return NULL;
    if (chip->access == OPT_IN && !allow_unvalidated()) {
        fprintf(stderr,
                "Refusing %s on unvalidated GPU chip=0x%x G%u%c (%ux%u, usc=%u, hal=%u). "
                "Set AGX_ALLOW_UNVALIDATED=1 to try it. Model kernels have never run on this chip, so compare output with a CPU run.\n",
                purpose == MAP_TEST ? "mapping" : "submission",
                p->chip_id, p->gpu_generation, (char)p->gpu_variant,
                p->num_clusters_total, p->num_cores_per_cluster,
                p->usc_generation, p->gpu_hal_generation);
        return NULL;
    }
    if (!p->max_commands_per_submission || p->vm_start > b->usc_base ||
        p->vm_kernel_min_size > KERNEL_WINDOW ||
        p->vm_end < b->data_va + data_bytes + KERNEL_WINDOW) {
        fprintf(stderr,
                "Refusing %s: incompatible Aurora VM for GPU chip=0x%x G%u%c (%ux%u, usc=%u, hal=%u)\n",
                purpose == MAP_TEST ? "mapping" : "submission",
                p->chip_id, p->gpu_generation, (char)p->gpu_variant,
                p->num_clusters_total, p->num_cores_per_cluster,
                p->usc_generation, p->gpu_hal_generation);
        return NULL;
    }
    return chip;
}

int ba_probe(char *path, size_t size)
{
    struct renderer r;
    struct drm_asahi_params_global p;
    int fd = identify(NULL, &p, 0, &r);
    if (fd < 0)
        return -1;
    close(fd);
    const struct chip *chip = check_chip(&p, COMPUTE, DATA_BYTES);
    if (!chip || !path || strlen(r.path) >= size)
        return -1;
    if (chip->backend->magic != BA_MAGIC) {
        fprintf(stderr, "AGX: %s needs a plugin built for %s.\n", chip->name, chip->target);
        return -1;
    }
    strcpy(path, r.path);
    return 0;
}

static struct agx *open_buffers(const char *node, enum purpose purpose,
                                size_t data_bytes)
{
    struct agx *ctx = calloc(1, sizeof(*ctx));
    if (!ctx) {
        perror("calloc");
        return NULL;
    }
    struct drm_asahi_params_global p;
    ctx->data_bytes = data_bytes;
    /* GGML_AGX_FENCE_WAIT_MS: how long a fence wait gives the command at the
     * head of the queue. The default (AGX_FENCE_WAIT_DEFAULT_MS = 2000 ms) is
     * the allowance the kernel's watchdog gives a compute command when the
     * queue asks for none; comm_direct.cpp keeps GPU wait budgets strictly
     * underneath this limit. */
    const char *wait_ms = getenv("GGML_AGX_FENCE_WAIT_MS");
    ctx->fence_wait_ms = wait_ms && atoi(wait_ms) > 0 ? (unsigned)atoi(wait_ms) : AGX_FENCE_WAIT_DEFAULT_MS;
    ctx->fd = identify(node, &p, purpose == COMPUTE_Q4, NULL);
    if (ctx->fd < 0)
        goto fail;
    const struct chip *chip = check_chip(&p, purpose, data_bytes);
    if (!chip)
        goto fail;
    const struct backend *b = chip->backend;
    /* Both T6030 firmware families report HAL_LEGACY. Only the kernel
     * feature selects the launch, for startup checks and ggml alike. */
    if (b == &g15s && (p.features & DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH))
        b = &g15s_hal200;
    ctx->backend = b;
    ctx->chip_unvalidated = chip->access == OPT_IN;
    if (b->magic == g15s_magic)
        fprintf(stderr, "AGX G15S untested, %s compute launch (kernel feature bit 47 %s)\n",
                b->g15_hal200_launch ? "HAL200" : "legacy",
                b->g15_hal200_launch ? "set" : "clear");
    ctx->name = chip->name;
    ctx->target = chip->target;
    ctx->enabled_cores = enabled_cores(&p);
    ctx->chip_id = p.chip_id;
    ctx->gpu_generation = p.gpu_generation;
    ctx->gpu_variant = p.gpu_variant;
    ctx->num_clusters = p.num_clusters_total;
    ctx->num_cores_per_cluster = p.num_cores_per_cluster;
    ctx->max_commands = p.max_commands_per_submission;
    struct drm_asahi_vm_create vm = {
        .kernel_start = p.vm_end - KERNEL_WINDOW, .kernel_end = p.vm_end,
    };
    if (ioctl(ctx->fd, DRM_IOCTL_ASAHI_VM_CREATE, &vm)) {
        perror("ASAHI_VM_CREATE");
        goto fail;
    }
    ctx->vm = vm.vm_id;
    ctx->has_vm_status = !!(p.features & DRM_ASAHI_FEATURE_VM_STATUS);
    /* These streams never access query pools. Both constants are enums. */
    if (p.features & DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS)
        ctx->cmd_flags = DRM_ASAHI_COMPUTE_NO_QUERY_ACCESS;
    if (purpose == COMPUTE_Q4) {
        ctx->q4_next = b->data_va + data_bytes;
        ctx->q4_end = vm.kernel_start;
        atomic_init(&ctx->q4_busy, 0);
    }
    ctx->text = agx_map_bo(ctx, b->text_va, PAGE_BYTES, DRM_ASAHI_BIND_READ);
    if (!ctx->text)
        goto fail;
    ctx->data = agx_map_bo(ctx, b->data_va, data_bytes, DRM_ASAHI_BIND_READ | DRM_ASAHI_BIND_WRITE);
    if (!ctx->data)
        goto fail;
    if (b->helper.size) {
        ctx->helper = agx_map_bo(ctx, b->usc_base, PAGE_BYTES, DRM_ASAHI_BIND_READ | DRM_ASAHI_BIND_WRITE);
        if (!ctx->helper)
            goto fail;
    }
    return ctx;
fail:
    agx_close(ctx);
    return NULL;
}

/* Exercise the same private VM and bindings as compute. No queue,
 * command encoding or GPU execution. Check for aliased CPU mappings too. */
int agx_map_check(const char *node)
{
    struct agx *ctx = open_buffers(node, MAP_TEST, DATA_BYTES);
    if (!ctx)
        return -1;
    volatile uint32_t *text = (volatile uint32_t *)ctx->text;
    volatile uint32_t *data = (volatile uint32_t *)ctx->data;
    volatile uint32_t *helper = (volatile uint32_t *)ctx->helper;
    size_t words = PAGE_BYTES / sizeof(*text);
    for (size_t i = 0; i < words; ++i)
        text[i] = ~(uint32_t)i;
    for (size_t i = 0; i < DATA_BYTES / sizeof(*data); ++i)
        data[i] = (uint32_t)i;
    if (helper)
        for (size_t i = 0; i < words; ++i)
            helper[i] = (uint32_t)i ^ 0xaaaaaaaa;
    for (size_t i = 0; i < DATA_BYTES / sizeof(*data); ++i) {
        if (data[i] != (uint32_t)i || (i < words && text[i] != ~(uint32_t)i) ||
            (helper && i < words && helper[i] != ((uint32_t)i ^ 0xaaaaaaaa))) {
            fprintf(stderr, "GEM mapping mismatch at word %zu\n", i);
            agx_close(ctx);
            return -1;
        }
    }
    printf("PASS private VM, %u GEM bindings, CPU readback of %zu bytes, no GPU submission\n",
           helper ? 3u : 2u, (helper ? 2 : 1) * PAGE_BYTES + DATA_BYTES);
    agx_close(ctx);
    return 0;
}

static int guard_add(struct agx *ctx);

static int create_queue(struct agx *ctx)
{
    struct drm_asahi_queue_create q = {
        .priority = DRM_ASAHI_PRIORITY_MEDIUM, .vm_id = ctx->vm,
        .usc_exec_base = ctx->backend->usc_base,
    };
    if (ioctl(ctx->fd, DRM_IOCTL_ASAHI_QUEUE_CREATE, &q)) {
        perror("ASAHI_QUEUE_CREATE");
        return -1;
    }
    ctx->queue = q.queue_id;
    struct drm_syncobj_create fence = {0};
    if (ioctl(ctx->fd, DRM_IOCTL_SYNCOBJ_CREATE, &fence)) {
        perror("DRM_SYNCOBJ_CREATE");
        return -1;
    }
    ctx->fence[0] = fence.handle;
    return guard_add(ctx);
}

static int self_check_float_ok(float got, double ref)
{
    uint32_t bits;
    memcpy(&bits, &got, sizeof(bits));
    if ((bits & 0x7f800000u) == 0x7f800000u)
        return 0;
    double diff = (double)got - ref;
    if (diff < 0.0)
        diff = -diff;
    return diff <= 1e-5;
}

/* Catches a chip that cannot run our packets at all: compares two small programs
 * with the CPU and checks their guard words. It does not run any model kernel, so
 * passing says nothing about matrix, expert, attention or verify results. */
static int self_check(struct agx *ctx)
{
    if (ctx->data_bytes < DATA_BYTES)
        return -1;
    struct tensors *t = ctx->data;
    const uint32_t nan_bits = 0x7fc00000u;
    const uint32_t guard_word = 0xa5a5a5a5u;
    double ref[ROWS];
    float peer_ref[ROWS];

    for (unsigned k = 0; k < COLS; ++k)
        t->x[k] = (float)((int)(k % 7u) - 3) * 0.25f;
    for (unsigned i = 0; i < ROWS; ++i) {
        double sum = 0.0;
        for (unsigned k = 0; k < COLS; ++k) {
            float w = (float)((int)((i * 5u + k * 3u) % 9u) - 4) * 0.125f;
            t->weights[k][i] = w;
            sum += (double)w * (double)t->x[k];
        }
        float p = (float)((int)((i * 7u + 1u) % 11u) - 5) * 0.0625f;
        t->peer[i] = peer_ref[i] = p;
        memcpy(&t->y[i], &nan_bits, sizeof(nan_bits));
        ref[i] = sum + (double)p;
    }
    for (unsigned i = 0; i < sizeof(t->guard) / sizeof(*t->guard); ++i)
        t->guard[i] = guard_word;

    if (agx_submit(ctx, offsetof(struct image, linear_bias), ctx->lengths[MATVEC_ADD])) {
        fprintf(stderr, "AGX self-check failed on unvalidated chip=0x%x G%u%c: MATVEC_ADD submission failed\n",
                ctx->chip_id, ctx->gpu_generation, (char)ctx->gpu_variant);
        return -1;
    }
    for (unsigned i = 0; i < ROWS; ++i) {
        if (!self_check_float_ok(t->y[i], ref[i])) {
            fprintf(stderr,
                    "AGX self-check failed on unvalidated chip=0x%x G%u%c: MATVEC_ADD row %u got %g expected %g\n",
                    ctx->chip_id, ctx->gpu_generation, (char)ctx->gpu_variant, i, (double)t->y[i], ref[i]);
            return -1;
        }
        if (memcmp(&t->peer[i], &peer_ref[i], sizeof(float))) {
            fprintf(stderr, "AGX self-check failed on unvalidated chip=0x%x G%u%c: MATVEC_ADD clobbered input at %u\n",
                    ctx->chip_id, ctx->gpu_generation, (char)ctx->gpu_variant, i);
            return -1;
        }
    }
    for (unsigned i = 0; i < sizeof(t->guard) / sizeof(*t->guard); ++i) {
        if (t->guard[i] != guard_word) {
            fprintf(stderr, "AGX self-check failed on unvalidated chip=0x%x G%u%c: MATVEC_ADD overwrote guard[%u]\n",
                    ctx->chip_id, ctx->gpu_generation, (char)ctx->gpu_variant, i);
            return -1;
        }
    }

    if (agx_submit(ctx, offsetof(struct image, chain), ctx->lengths[ADD_CHAIN])) {
        fprintf(stderr, "AGX self-check failed on unvalidated chip=0x%x G%u%c: ADD_CHAIN submission failed\n",
                ctx->chip_id, ctx->gpu_generation, (char)ctx->gpu_variant);
        return -1;
    }
    for (unsigned i = 0; i < ROWS; ++i) {
        double expected = ref[i] + (double)BATCH * (double)peer_ref[i];
        if (!self_check_float_ok(t->y[i], expected)) {
            fprintf(stderr,
                    "AGX self-check failed on unvalidated chip=0x%x G%u%c: ADD_CHAIN row %u got %g expected %g\n",
                    ctx->chip_id, ctx->gpu_generation, (char)ctx->gpu_variant, i, (double)t->y[i], expected);
            return -1;
        }
    }
    for (unsigned i = 0; i < sizeof(t->guard) / sizeof(*t->guard); ++i) {
        if (t->guard[i] != guard_word) {
            fprintf(stderr, "AGX self-check failed on unvalidated chip=0x%x G%u%c: ADD_CHAIN overwrote guard[%u]\n",
                    ctx->chip_id, ctx->gpu_generation, (char)ctx->gpu_variant, i);
            return -1;
        }
    }

    memset(t, 0, sizeof(*t));
    fprintf(stderr,
            "WARNING: running on unvalidated GPU chip=0x%x G%u%c (%ux%u) via AGX_ALLOW_UNVALIDATED=1 "
            "(GPU-vs-CPU self-check PASS, keeping full barriers)\n",
            ctx->chip_id, ctx->gpu_generation, (char)ctx->gpu_variant,
            ctx->num_clusters, ctx->num_cores_per_cluster);
    return 0;
}

struct agx *agx_open(const char *node)
{
    struct agx *ctx = open_buffers(node, COMPUTE, DATA_BYTES);
    if (!ctx)
        return NULL;
    if (encode(ctx)) {
        fprintf(stderr, "Invalid native shader or command size\n");
        goto fail;
    }
    if (create_queue(ctx))
        goto fail;
    if (ctx->chip_unvalidated && self_check(ctx))
        goto fail;
    return ctx;
fail:
    agx_close(ctx);
    return NULL;
}

struct tensors *agx_tensors(struct agx *ctx)
{
    return ctx->q4_next ? NULL : ctx->data;
}

int agx_run(struct agx *ctx, enum kernel op)
{
    static const size_t offsets[] = {
        [ADD] = offsetof(struct image, single),
        [ADD_CHAIN] = offsetof(struct image, chain),
        [MATVEC] = offsetof(struct image, linear),
        [MATVEC_ADD] = offsetof(struct image, linear_bias),
    };
    if (ctx->q4_next || (unsigned)op >= sizeof(offsets) / sizeof(*offsets))
        return -1;
    return agx_submit(ctx, offsets[op], ctx->lengths[op]);
}

/* Stop guard.
 *
 * The kernel waits 5 s for a queue's last job when the DRM file closes and
 * then tears the VM down regardless; a job that is still running then reads
 * unmapped memory (GPU fault, timeout, recovery). So this process must not
 * die, or close its DRM file, with work in flight. On a terminating signal,
 * abort() or exit(), the guard stops new submissions, releases GPU kernels
 * that wait for the host (comm_wait), and waits a bounded time for every
 * submitted job while the mappings are still alive. SIGKILL cannot be
 * covered from here.
 *
 * Everything the handler touches is a static table, a memory store or a
 * system call. GGML_AGX_NO_STOP_GUARD=1 is the stock arm: no handler, no
 * exit hook, no gate, and agx_close does not wait. GGML_AGX_STOP_WAIT_MS
 * (default 15000) bounds the wait.
 *
 * A fence slot of a context (ctx->live[slot]) is one word:
 *   0                 free
 *   tid << 2 | 2      thread tid is submitting: set BEFORE the stop flag is
 *                     read and before the submit ioctl, so a job the kernel
 *                     has accepted is never invisible to a scan
 *   1                 submitted, not yet retired by its owner
 *   3                 was being submitted by a thread that is now stopped
 *                     inside a signal handler: only the kernel knows whether
 *                     the job exists
 * The submitter stores its claim and then loads guard_stop; the guard stores
 * guard_stop and then loads the slots. One of the two sees the other. */
#define GUARD_SLOTS 64
#define GUARD_DONE (-1)
#define LIVE_SUBMITTED 1u
#define LIVE_FROZEN 3u
#define LIVE_CLAIM(tid) ((unsigned)(tid) << 2 | 2u)
static struct agx *_Atomic guard_ctx[GUARD_SLOTS];
static struct {
    atomic_int used;
    void (*_Atomic fn)(void *);
    void *_Atomic arg;
} guard_hook[GUARD_SLOTS];
/* guard_owner: 0, the tid of the thread waiting for the GPU, or GUARD_DONE.
 * guard_scanning: threads that may hold pointers out of the two tables. */
static atomic_int guard_stop, guard_owner, guard_installed, guard_off, guard_scanning;
static unsigned guard_wait_ms = 15000;
static const int guard_signals[] = {SIGINT, SIGTERM, SIGHUP, SIGQUIT, SIGABRT, SIGSEGV, SIGBUS};

static int64_t guard_now_ns(void)
{
    struct timespec now;
    if (clock_gettime(CLOCK_MONOTONIC, &now))
        return 0;
    return now.tv_sec * 1000000000LL + now.tv_nsec;
}

static void guard_nap(long ns)
{
    const struct timespec gap = {0, ns};
    nanosleep(&gap, NULL);
}

static void guard_park(void)
{
    for (;;)
        pause();
}

static unsigned live_load(const struct agx *ctx, unsigned slot)
{
    return __atomic_load_n(&ctx->live[slot], __ATOMIC_SEQ_CST);
}

static void live_store(struct agx *ctx, unsigned slot, unsigned value)
{
    __atomic_store_n(&ctx->live[slot], value, __ATOMIC_SEQ_CST);
}

/* Waits until the job of one slot has finished or deadline_ns passes. Safe
 * beside the owner thread and in a signal handler. Returns 0 when there is
 * nothing left to wait for, 1 at the deadline. An error the kernel gives no
 * meaning to here (ENOMEM from the syncobj wait, for one) is not "idle": the
 * job may be running, so the wait is repeated until the deadline. */
static int guard_wait_slot(struct agx *ctx, unsigned slot, int64_t deadline_ns, int me)
{
    for (;;) {
        const unsigned state = live_load(ctx, slot);
        if (!state)
            return 0;
        const int submitting = (state & 3u) == 2u;
        if (submitting && state != LIVE_CLAIM(me)) {
            /* Another thread is between its claim and the result of its
             * submit: it either backs off, publishes the job, or is frozen. */
            if (guard_now_ns() >= deadline_ns)
                return 1;
            guard_nap(200000);
            continue;
        }
        /* Frozen, or claimed by this very thread (the handler interrupted
         * its own submit): ask the kernel. A syncobj that never got a fence
         * (EINVAL) or still holds the previous, signalled one means the job
         * was not accepted. */
        const int unknown = submitting || state == LIVE_FROZEN;
        uint32_t handle = __atomic_load_n(&ctx->fence[slot], __ATOMIC_SEQ_CST);
        if (!handle)
            return unknown ? 0 : 1;
        struct drm_syncobj_wait wait = {
            .handles = (uintptr_t)&handle, .count_handles = 1, .timeout_nsec = deadline_ns,
        };
        if (!ioctl(ctx->fd, DRM_IOCTL_SYNCOBJ_WAIT, &wait))
            return 0;
        if (errno == EINTR)
            continue;
        if (errno == ETIME)
            return 1;
        if (errno == EINVAL && unknown)
            return 0;
        if (guard_now_ns() >= deadline_ns)
            return 1;
        guard_nap(1000000);
    }
}

static int guard_wait_ctx(struct agx *ctx, int64_t deadline_ns)
{
    const int me = (int)gettid();
    int late = 0;
    for (unsigned slot = 0; slot < AGX_FENCE_SLOTS; ++slot)
        late |= guard_wait_slot(ctx, slot, deadline_ns, me);
    return late;
}

int agx_wait_idle(struct agx *ctx, unsigned timeout_ms)
{
    if (!ctx || ctx->fd < 0)
        return 0;
    const int saved = errno;
    const int late = guard_wait_ctx(ctx, guard_now_ns() + (int64_t)timeout_ms * 1000000LL);
    errno = saved;
    return late;
}

/* Every registered context. The caller holds guard_scanning. */
static int guard_wait_all(int64_t deadline_ns)
{
    int late = 0;
    for (unsigned i = 0; i < GUARD_SLOTS; ++i) {
        struct agx *ctx = atomic_load(&guard_ctx[i]);
        if (ctx)
            late |= guard_wait_ctx(ctx, deadline_ns);
    }
    return late;
}

/* A thread that stops for good inside a signal handler: its submits in
 * progress will never report their result, so hand them to the scan. */
static void guard_freeze_own(int me)
{
    for (unsigned i = 0; i < GUARD_SLOTS; ++i) {
        struct agx *ctx = atomic_load(&guard_ctx[i]);
        for (unsigned slot = 0; ctx && slot < AGX_FENCE_SLOTS; ++slot) {
            unsigned mine = LIVE_CLAIM(me);
            __atomic_compare_exchange_n(&ctx->live[slot], &mine, LIVE_FROZEN, 0, __ATOMIC_SEQ_CST,
                                        __ATOMIC_SEQ_CST);
        }
    }
}

/* Never blocks and never ends the process: a full pipe drops the line, a
 * closed one is not written to. Used only after the gate is closed, the
 * waiters are released and the deadline is set.
 *
 * stderr itself may be a blocking pipe that another thread is filling, so a
 * poll before a write to it proves nothing. The line goes through a second,
 * non-blocking open of the same file (its own file description: the flag does
 * not leak into the program's stderr). Opening a pipe that has no reader
 * fails, so nothing is written to one. A socket cannot be opened this way
 * and takes a non-blocking send instead. */
static void guard_say(const char *text)
{
    static atomic_int log_fd = -2; /* -2 not tried, -1 none */
    int fd = atomic_load(&log_fd);
    if (fd == -2) {
        fd = open("/proc/self/fd/2", O_WRONLY | O_NONBLOCK | O_NOCTTY | O_APPEND | O_CLOEXEC);
        int none = -2;
        if (!atomic_compare_exchange_strong(&log_fd, &none, fd < 0 ? -1 : fd)) {
            if (fd >= 0)
                close(fd);
            fd = none;
        }
    }
    const size_t len = strlen(text);
    ssize_t rc;
    if (fd >= 0) {
        /* A reader that went away since the open raises SIGPIPE: take it
         * back when this write caused it, so that the process still dies of
         * the signal it was sent. */
        sigset_t pipe_set, old, pending;
        sigemptyset(&pipe_set);
        sigaddset(&pipe_set, SIGPIPE);
        pthread_sigmask(SIG_BLOCK, &pipe_set, &old);
        sigpending(&pending);
        const int was_pending = sigismember(&pending, SIGPIPE);
        rc = write(fd, text, len);
        if (rc < 0 && errno == EPIPE && !was_pending) {
            const struct timespec zero = {0, 0};
            sigtimedwait(&pipe_set, NULL, &zero);
        }
        pthread_sigmask(SIG_SETMASK, &old, NULL);
    } else {
        rc = send(STDERR_FILENO, text, len, MSG_DONTWAIT | MSG_NOSIGNAL);
    }
    (void)rc;
}

/* Jobs submitted and not yet retired by their owner, over all contexts. */
static unsigned guard_live(void)
{
    unsigned n = 0;
    for (unsigned i = 0; i < GUARD_SLOTS; ++i) {
        struct agx *ctx = atomic_load(&guard_ctx[i]);
        for (unsigned slot = 0; ctx && slot < AGX_FENCE_SLOTS; ++slot)
            n += live_load(ctx, slot) != 0;
    }
    return n;
}

/* "<prefix><a><mid><b><suffix>" without stdio: usable in a signal handler. */
static void guard_report(const char *prefix, unsigned a, const char *mid, unsigned b, const char *suffix)
{
    char line[160];
    size_t at = 0;
    const char *parts[] = {prefix, NULL, mid, NULL, suffix};
    const unsigned values[] = {0, a, 0, b, 0};
    for (unsigned i = 0; i < 5; ++i) {
        if (parts[i]) {
            const size_t len = strlen(parts[i]);
            if (at + len >= sizeof(line))
                break;
            memcpy(line + at, parts[i], len);
            at += len;
        } else {
            char digits[12];
            unsigned n = 0, v = values[i];
            do
                digits[n++] = (char)('0' + v % 10);
            while (v /= 10);
            while (n && at + 1 < sizeof(line))
                line[at++] = digits[--n];
        }
    }
    line[at] = 0;
    guard_say(line);
}

/* Releases GPU kernels that wait for the host. The caller holds
 * guard_scanning. */
static void guard_ring(void)
{
    for (unsigned i = 0; i < GUARD_SLOTS; ++i) {
        void (*fn)(void *) = atomic_load(&guard_hook[i].fn);
        if (fn)
            fn(atomic_load(&guard_hook[i].arg));
    }
}

/* Installed with every guarded signal and SIGPIPE blocked, so no second
 * guarded signal nests on the thread that runs it. */
static void guard_signal(int sig)
{
    const int saved = errno;
    const int me = (int)gettid();
    int owner = 0;
    if (!atomic_compare_exchange_strong(&guard_owner, &owner, me)) {
        if (owner != GUARD_DONE && owner != me) {
            /* Another thread is waiting for the GPU. A signal here must not
             * end the process early, and that happens in the ordinary case:
             * releasing the GPU waiters fails the graph in flight, and its
             * thread calls abort(). The process dies when the waiting thread
             * re-raises. */
            atomic_fetch_add(&guard_scanning, 1);
            guard_freeze_own(me);
            guard_park();
        }
        /* The wait is over (or this thread faulted inside it): die now. */
    } else {
        /* Order matters: gate, doorbells, deadline; only then anything that
         * could take time. */
        atomic_store(&guard_stop, 1);
        atomic_fetch_add(&guard_scanning, 1);
        guard_ring();
        const int64_t t0 = guard_now_ns();
        const int64_t deadline = t0 + (int64_t)guard_wait_ms * 1000000LL;
        guard_report("[agx] stop guard: signal ", (unsigned)sig, ", ", guard_live(),
                     " GPU submissions in flight; no new ones, waiting\n");
        const int late = guard_wait_all(deadline);
        const unsigned ms = (unsigned)((guard_now_ns() - t0) / 1000000);
        if (late)
            guard_report("[agx] stop guard: GPU work still running at the wait limit after ", ms, " ms (limit ",
                         guard_wait_ms, " ms); the kernel may report a GPU fault\n");
        else
            guard_report("[agx] stop guard: GPU idle after ", ms, " ms (limit ", guard_wait_ms, " ms)\n");
        atomic_store(&guard_owner, GUARD_DONE);
    }
    errno = saved;
    signal(sig, SIG_DFL);
    raise(sig);
    /* The signal is blocked while this handler runs; let it in now, which
     * ends the process here. Control comes back only where the default
     * action is not applied: for the init process of a PID namespace (a
     * container's PID 1), which would otherwise go on living with the gate
     * closed and park at its next submit. Die the way a shell reports it. */
    sigset_t self;
    sigemptyset(&self);
    sigaddset(&self, sig);
    pthread_sigmask(SIG_UNBLOCK, &self, NULL);
    _exit(128 + sig);
}

static void guard_exit(void)
{
    /* exit() with work in flight. Destructors may still submit and drain,
     * so nothing is stopped here. */
    /* This function is registered many times (guard_exit_first): the wait
     * limit is for the exit as a whole, so the deadline is set by the first
     * copy that runs and the later ones only look again.
     *
     * For the first half of the limit nothing is disturbed. If work is still
     * running then, it may be a kernel that waits for a host thread that has
     * already ended: release those waits once (as a stop does) and use the
     * second half. */
    static _Atomic int64_t exit_start;
    static atomic_int rung;
    int owner = atomic_load(&guard_owner);
    if (!owner) {
        int64_t none = 0, start = guard_now_ns();
        if (!atomic_compare_exchange_strong(&exit_start, &none, start))
            start = none;
        const int64_t limit = (int64_t)guard_wait_ms * 1000000LL;
        atomic_fetch_add(&guard_scanning, 1);
        if (guard_wait_all(start + limit / 2)) {
            if (!atomic_exchange(&rung, 1))
                guard_ring();
            guard_wait_all(start + limit);
        }
        atomic_fetch_sub(&guard_scanning, 1);
        owner = atomic_load(&guard_owner);
    }
    /* A signal is being handled on another thread: returning would end the
     * process under its wait. It dies when that thread re-raises. */
    if (owner && owner != GUARD_DONE && owner != (int)gettid())
        guard_park();
}

/* guard_installed: 0 not yet, 1 a thread is installing, 2 done. Nobody
 * returns before it is 2: a context created on a second thread must not get
 * to submit while the handlers are still being installed, nor read guard_off
 * before it is decided. */
static void guard_install(void)
{
    int state = 0;
    if (!atomic_compare_exchange_strong(&guard_installed, &state, 1)) {
        while (atomic_load(&guard_installed) != 2)
            guard_nap(100000);
        return;
    }
    const char *off = getenv("GGML_AGX_NO_STOP_GUARD");
    if (off && off[0] && strcmp(off, "0")) {
        atomic_store(&guard_off, 1);
        atomic_store(&guard_installed, 2);
        return;
    }
    const char *ms = getenv("GGML_AGX_STOP_WAIT_MS");
    if (ms && atoi(ms) > 0)
        guard_wait_ms = (unsigned)atoi(ms);
    struct sigaction act = {.sa_handler = guard_signal};
    sigemptyset(&act.sa_mask);
    for (unsigned i = 0; i < sizeof(guard_signals) / sizeof(guard_signals[0]); ++i)
        sigaddset(&act.sa_mask, guard_signals[i]);
    sigaddset(&act.sa_mask, SIGPIPE);
    for (unsigned i = 0; i < sizeof(guard_signals) / sizeof(guard_signals[0]); ++i) {
        /* Only where the program has no handler of its own: a program that
         * handles the signal shuts down through agx_close. */
        struct sigaction old;
        if (sigaction(guard_signals[i], NULL, &old) || (old.sa_flags & SA_SIGINFO) || old.sa_handler != SIG_DFL)
            continue;
        sigaction(guard_signals[i], &act, NULL);
    }
    atomic_store(&guard_installed, 2);
}

/* exit() runs its callbacks newest first, so one registered after ours would
 * run, and could end the process, before guard_exit parks a thread that
 * exits during a stop. guard_exit is therefore registered again with every
 * context and every hook: it runs ahead of anything registered before the
 * newest of them (running it more than once is harmless). A callback
 * registered after the last context was created is not covered, and neither
 * is _exit(). */
static void guard_exit_first(void)
{
    if (!atomic_load(&guard_off))
        atexit(guard_exit);
}

/* A pointer just taken out of a table may still be in use by a scan. Wait
 * for the scans to end; during a stop they never do, and nothing may be
 * freed under the handler: stay here until the process dies. */
static void guard_settle(void)
{
    while (atomic_load(&guard_scanning)) {
        if (atomic_load(&guard_stop))
            guard_park();
        guard_nap(100000);
    }
}

static int guard_add(struct agx *ctx)
{
    guard_install();
    if (atomic_load(&guard_off))
        return 0;
    guard_exit_first();
    for (unsigned i = 0; i < GUARD_SLOTS; ++i) {
        struct agx *none = NULL;
        if (atomic_compare_exchange_strong(&guard_ctx[i], &none, ctx))
            return 0;
    }
    fprintf(stderr, "[agx] stop guard: more than %d GPU contexts in one process; refusing an unguarded one\n",
            GUARD_SLOTS);
    return -1;
}

static void guard_remove(struct agx *ctx)
{
    int found = 0;
    for (unsigned i = 0; i < GUARD_SLOTS; ++i) {
        struct agx *mine = ctx;
        found |= atomic_compare_exchange_strong(&guard_ctx[i], &mine, NULL);
    }
    if (found)
        guard_settle();
}

/* 0 on success. -1: no free entry (add) or not registered (remove); the
 * caller must not go on with GPU kernels that wait for the host unguarded.
 * With the guard switched off there is nothing to call it: 0, a no-op. */
int agx_stop_hook(void (*fn)(void *), void *arg, int add)
{
    guard_install();
    if (atomic_load(&guard_off))
        return 0;
    for (unsigned i = 0; i < GUARD_SLOTS; ++i) {
        if (add) {
            int unused = 0;
            if (atomic_compare_exchange_strong(&guard_hook[i].used, &unused, 1)) {
                guard_exit_first();
                /* arg first: the handler reads fn, then arg. */
                atomic_store(&guard_hook[i].arg, arg);
                atomic_store(&guard_hook[i].fn, fn);
                return 0;
            }
        } else if (atomic_load(&guard_hook[i].used) && atomic_load(&guard_hook[i].fn) == fn &&
                   atomic_load(&guard_hook[i].arg) == arg) {
            atomic_store(&guard_hook[i].fn, NULL);
            /* The entry is reused only once no scan can hold the old pair. */
            guard_settle();
            atomic_store(&guard_hook[i].used, 0);
            return 0;
        }
    }
    return -1;
}

/* Claims a fence slot for a submit, or parks for good after a stop. The
 * claim is stored before the stop flag is read (see the table above). */
static int guard_claim(struct agx *ctx, unsigned slot)
{
    if (live_load(ctx, slot))
        return -1;
    live_store(ctx, slot, LIVE_CLAIM(gettid()));
    if (atomic_load(&guard_stop)) {
        live_store(ctx, slot, 0);
        guard_park();
    }
    return 0;
}

int agx_enqueue(struct agx *ctx, unsigned slot, size_t offset, size_t length)
{
    if (slot >= AGX_FENCE_SLOTS || ctx->vm_error || guard_claim(ctx, slot))
        return -1;
    if (!ctx->fence[slot]) {
        struct drm_syncobj_create fence = {0};
        if (ioctl(ctx->fd, DRM_IOCTL_SYNCOBJ_CREATE, &fence)) {
            const int err = errno;
            live_store(ctx, slot, 0);
            errno = err;
            perror("DRM_SYNCOBJ_CREATE");
            return -1;
        }
        __atomic_store_n(&ctx->fence[slot], fence.handle, __ATOMIC_SEQ_CST);
    }
    const uint64_t start = ctx->backend->text_va + offset;
    struct command cmd = {
        .header = {
            .cmd_type = DRM_ASAHI_CMD_COMPUTE, .size = COMPUTE_BYTES,
            /* Each compute stream may read the preceding submit's output.
             * Zero waits for prior CDM work on this queue (NONE does not). */
            .vdm_barrier = DRM_ASAHI_BARRIER_NONE, .cdm_barrier = 0,
        },
        .compute = {
            .cdm_ctrl_stream_base = start, .cdm_ctrl_stream_end = start + length,
            .flags = ctx->cmd_flags,
        },
    };
    /* Binary output syncobjs get a new fence on every successful submit. */
    struct drm_asahi_sync done = { .sync_type = DRM_ASAHI_SYNC_SYNCOBJ, .handle = ctx->fence[slot] };
    struct drm_asahi_submit sub = {
        .queue_id = ctx->queue, .cmdbuf = (uintptr_t)&cmd, .cmdbuf_size = COMMAND_BYTES,
        .syncs = (uintptr_t)&done, .out_sync_count = 1,
    };
    atomic_thread_fence(memory_order_release);
    if (ioctl(ctx->fd, DRM_IOCTL_ASAHI_SUBMIT, &sub)) {
        const int err = errno;
        live_store(ctx, slot, 0);
        errno = err;
        perror("ASAHI_SUBMIT");
        return -1;
    }
    ctx->order[slot] = ++ctx->submitted;
    live_store(ctx, slot, LIVE_SUBMITTED);
    return 0;
}

/* Several commands in one submission. They run back to back with no host
 * round trip, and memory written by one is flushed before the next starts. */
int agx_enqueue_many(struct agx *ctx, unsigned slot, const size_t *offsets,
                     const size_t *lengths, unsigned count)
{
    struct command cmds[AGX_MAX_COMMANDS];
    if (slot >= AGX_FENCE_SLOTS || !count || count > AGX_MAX_COMMANDS)
        return -1;
    if (count > ctx->max_commands) {
        fprintf(stderr, "Submission of %u commands, kernel takes %u\n", count, ctx->max_commands);
        return -1;
    }
    if (guard_claim(ctx, slot))
        return -1;
    if (!ctx->fence[slot]) {
        struct drm_syncobj_create fence = {0};
        if (ioctl(ctx->fd, DRM_IOCTL_SYNCOBJ_CREATE, &fence)) {
            const int err = errno;
            live_store(ctx, slot, 0);
            errno = err;
            perror("DRM_SYNCOBJ_CREATE");
            return -1;
        }
        __atomic_store_n(&ctx->fence[slot], fence.handle, __ATOMIC_SEQ_CST);
    }
    uint8_t packed[AGX_MAX_COMMANDS * COMMAND_BYTES];
    for (unsigned k = 0; k < count; ++k) {
        const uint64_t start = ctx->backend->text_va + offsets[k];
        cmds[k] = (struct command){
            .header = {
                .cmd_type = DRM_ASAHI_CMD_COMPUTE, .size = COMPUTE_BYTES,
                .vdm_barrier = DRM_ASAHI_BARRIER_NONE, .cdm_barrier = (uint16_t)k,
            },
            .compute = {
                .cdm_ctrl_stream_base = start, .cdm_ctrl_stream_end = start + lengths[k],
                .flags = ctx->cmd_flags,
            },
        };
        memcpy(packed + k * COMMAND_BYTES, &cmds[k], COMMAND_BYTES);
    }
    struct drm_asahi_sync done = { .sync_type = DRM_ASAHI_SYNC_SYNCOBJ, .handle = ctx->fence[slot] };
    struct drm_asahi_submit sub = {
        .queue_id = ctx->queue, .cmdbuf = (uintptr_t)packed, .cmdbuf_size = count * COMMAND_BYTES,
        .syncs = (uintptr_t)&done, .out_sync_count = 1,
    };
    atomic_thread_fence(memory_order_release);
    if (ioctl(ctx->fd, DRM_IOCTL_ASAHI_SUBMIT, &sub)) {
        const int err = errno;
        live_store(ctx, slot, 0);
        errno = err;
        perror("ASAHI_SUBMIT");
        return -1;
    }
    ctx->order[slot] = ++ctx->submitted;
    live_store(ctx, slot, LIVE_SUBMITTED);
    return 0;
}

/* A syncobj signals on both success and failure. Aurora publishes the first
 * execution error before the fence and retains it for the VM's lifetime.
 * Both readers return a negative GPU error or a positive query errno. */
static int vm_status(struct agx *ctx)
{
    struct drm_asahi_vm_status status = { .vm_id = ctx->vm };
    struct drm_asahi_get_params get = {
        .param_group = DRM_ASAHI_PARAM_GROUP_VM_STATUS,
        .pointer = (uintptr_t)&status, .size = sizeof(status),
    };
    while (ioctl(ctx->fd, DRM_IOCTL_ASAHI_GET_PARAMS, &get)) {
        if (errno != EINTR)
            return errno;
    }
    return status.error;
}

/* Older drivers (including the legacy G13 queue) set dma_fence.error
 * without exposing VM_STATUS. Export this submission's fence before the
 * slot can be reused. A zero-length info request returns aggregate status. */
static int fence_status(struct agx *ctx, unsigned slot)
{
    struct drm_syncobj_handle sync = {
        .handle = ctx->fence[slot], .fd = -1,
        .flags = DRM_SYNCOBJ_HANDLE_TO_FD_FLAGS_EXPORT_SYNC_FILE,
    };
    while (ioctl(ctx->fd, DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD, &sync)) {
        if (errno != EINTR)
            return errno;
    }
    if (sync.fd < 0) {
        /* Mesa's no-op shim stubs export. Keep testing stale GPU output. */
        if (getenv("ASAHI_SHIM_CHIP"))
            return 0;
        return EIO;
    }
    struct sync_file_info info = {0};
    int rc;
    do {
        rc = ioctl(sync.fd, SYNC_IOC_FILE_INFO, &info);
    } while (rc && errno == EINTR);
    int err = errno;
    close(sync.fd);
    if (rc || !info.status)
        return rc ? err : EIO;
    return info.status < 0 ? info.status : 0;
}

static int check_execution(struct agx *ctx, unsigned slot)
{
    if (ctx->vm_error)
        return -1;
    int status = ctx->has_vm_status ? vm_status(ctx) : fence_status(ctx, slot);
    if (status > 0) {
        ctx->vm_error = -status;
        errno = status;
        perror(ctx->has_vm_status ? "ASAHI_GET_PARAMS VM_STATUS" : "sync_file status");
        return -1;
    }
    if (status) {
        ctx->vm_error = status;
        fprintf(stderr, "GPU execution failed on VM %u: %s (%d)\n",
                ctx->vm, strerror(-status), status);
        return -1;
    }
    return 0;
}

/* Waits for the submission of one slot. The wait starts now and gives the
 * command fence_wait_ms, which is right for the head of the queue only: a
 * healthy command behind a queue of others has not even started when that
 * time is up. Callers retire in submission order (retire_next). */
static int retire_slot(struct agx *ctx, unsigned slot)
{
    struct timespec now;
    if (clock_gettime(CLOCK_MONOTONIC, &now)) {
        perror("clock_gettime");
        return -1;
    }
    struct drm_syncobj_wait wait = {
        .handles = (uintptr_t)&ctx->fence[slot], .count_handles = 1,
        .timeout_nsec = now.tv_sec * 1000000000LL + now.tv_nsec + (int64_t)ctx->fence_wait_ms * 1000000LL,
    };
    while (ioctl(ctx->fd, DRM_IOCTL_SYNCOBJ_WAIT, &wait)) {
        if (errno != EINTR) {
            int err = errno;
            if (!ctx->has_vm_status || !check_execution(ctx, slot))
                fprintf(stderr, "DRM_SYNCOBJ_WAIT: %s\n", strerror(err));
            return -1;
        }
    }
    atomic_thread_fence(memory_order_acquire);
    live_store(ctx, slot, 0);
    return check_execution(ctx, slot);
}

/* The live slot submitted first among those submitted after `after`, or
 * AGX_FENCE_SLOTS. */
static unsigned retire_next(const struct agx *ctx, uint64_t after)
{
    unsigned next = AGX_FENCE_SLOTS;
    for (unsigned slot = 0; slot < AGX_FENCE_SLOTS; ++slot)
        if (ctx->live[slot] && ctx->order[slot] > after &&
            (next == AGX_FENCE_SLOTS || ctx->order[slot] < ctx->order[next]))
            next = slot;
    return next;
}

int agx_retire(struct agx *ctx, unsigned slot)
{
    if (slot >= AGX_FENCE_SLOTS)
        return -1;
    while (ctx->live[slot]) {
        /* A slot frozen in its first submission has no place in the order. */
        const unsigned next = retire_next(ctx, 0);
        if (retire_slot(ctx, next < AGX_FENCE_SLOTS ? next : slot))
            return -1;
    }
    return 0;
}

int agx_retire_oldest(struct agx *ctx, unsigned max_live)
{
    for (;;) {
        unsigned live = 0;
        for (unsigned slot = 0; slot < AGX_FENCE_SLOTS; ++slot)
            live += ctx->live[slot] != 0;
        if (live < max_live || !live)
            return 0;
        const unsigned next = retire_next(ctx, 0);
        if (next == AGX_FENCE_SLOTS || retire_slot(ctx, next))
            return -1;
    }
}

/* Whether agx_retire would return without waiting: agx_retire waits for every
 * older submission as well, so all of them have to be done. The slot itself
 * comes first, it is the last to finish. Never blocks. */
int agx_ready(struct agx *ctx, unsigned slot)
{
    if (slot >= AGX_FENCE_SLOTS)
        return 0;
    if (!ctx->live[slot])
        return 1;
    for (unsigned i = 0; i < AGX_FENCE_SLOTS; ++i) {
        const unsigned s = (slot + i) % AGX_FENCE_SLOTS;
        if (!ctx->live[s] || ctx->order[s] > ctx->order[slot])
            continue;
        struct drm_syncobj_wait wait = {
            .handles = (uintptr_t)&ctx->fence[s], .count_handles = 1, .timeout_nsec = 0,
        };
        if (ioctl(ctx->fd, DRM_IOCTL_SYNCOBJ_WAIT, &wait))
            return 0;
    }
    return 1;
}

/* Every live slot gets one wait, also after a failed one: a slot whose wait
 * failed stays live and is waited for again by the next drain. */
int agx_drain(struct agx *ctx)
{
    int rc = 0;
    uint64_t after = 0;
    for (unsigned slot; (slot = retire_next(ctx, after)) < AGX_FENCE_SLOTS;) {
        after = ctx->order[slot];
        if (retire_slot(ctx, slot))
            rc = -1;
    }
    return rc;
}

int agx_submit(struct agx *ctx, size_t offset, size_t length)
{
    if (agx_enqueue(ctx, 0, offset, length))
        return -1;
    return agx_retire(ctx, 0);
}

void agx_close(struct agx *ctx)
{
    if (!ctx)
        return;
    /* Closing the DRM file with a job running lets the kernel unmap under it. */
    if (ctx->fd >= 0 && !atomic_load(&guard_off) &&
        guard_wait_ctx(ctx, guard_now_ns() + (int64_t)guard_wait_ms * 1000000LL))
        fprintf(stderr, "agx_close: GPU work still running after %u ms, closing anyway\n", guard_wait_ms);
    guard_remove(ctx);
    while (ctx->matrices) {
        struct agx_q4_matrix *m = ctx->matrices;
        ctx->matrices = m->next;
        free(m);
    }
    if (ctx->helper)
        munmap(ctx->helper, PAGE_BYTES);
    if (ctx->link)
        munmap(ctx->link, ctx->link_bytes);
    if (ctx->data)
        munmap(ctx->data, ctx->data_bytes);
    if (ctx->text)
        munmap(ctx->text, PAGE_BYTES);
    /* This private DRM file owns all objects, including on partial setup. */
    if (ctx->fd >= 0)
        close(ctx->fd);
    free(ctx);
}

#define Q4_GUARD 16u
#define Q4_MAX_COLS 25600u
#define Q4_MAX_ROWS 151936u

static size_t page_round(size_t bytes)
{
    return (bytes + PAGE_BYTES - 1) & ~(size_t)(PAGE_BYTES - 1);
}

static const struct q4_grid *find_grid(const struct backend *b, unsigned rows)
{
    for (const struct q4_grid *g = b->grids; g->rows; ++g)
        if (g->rows == rows)
            return g;
    return NULL;
}

int agx_q4_supported(unsigned rows, unsigned cols)
{
    /* Bound all sizes before multiplying. Every subgroup processes full
     * 256-element strides. Limit matrix size to the largest Qwen3 head. */
    return cols && !(cols % (8 * Q4_LANES)) && cols <= Q4_MAX_COLS &&
           (uint64_t)rows * cols <= Q4_MAX_ROWS * 5120u &&
           find_grid(&g13s, rows) && find_grid(&g15s, rows) &&
           find_grid(&g15s_hal200, rows) && find_grid(&g16s, rows);
}

/* A single caller owns the queue. The largest input and output share
 * one scratch binding across all layers. Each weight binding is read-only. */
struct agx *agx_q4_create(const char *node)
{
    if (!node)
        return NULL;
    size_t scratch = page_round((Q4_MAX_COLS + Q4_MAX_ROWS + 2 * Q4_GUARD) * sizeof(float));
    struct agx *ctx = open_buffers(node, COMPUTE_Q4, scratch);
    if (!ctx)
        return NULL;
    if (ctx->chip_unvalidated) {
        if (encode(ctx) || create_queue(ctx) || self_check(ctx)) {
            agx_close(ctx);
            return NULL;
        }
    }
    const struct backend *b = ctx->backend;
    struct image *im = ctx->text;
    memset(im, 0, PAGE_BYTES);
    init_helper(ctx);
    if (install_shader(&im->add, ctx->helper ? im->ioto[0] : NULL, &b->q4) ||
        (!ctx->chip_unvalidated && create_queue(ctx))) {
        agx_close(ctx);
        return NULL;
    }
    return ctx;
}

struct agx_q4_matrix *agx_q4_upload(struct agx *ctx, unsigned rows, unsigned cols,
                                    const uint32_t *weights, const uint16_t *scales,
                                    const uint16_t *biases)
{
    if (!ctx || !ctx->q4_next || !weights || !scales || !biases ||
        !agx_q4_supported(rows, cols) || atomic_exchange(&ctx->q4_busy, 1))
        return NULL;
    size_t elements = (size_t)rows * cols;
    size_t groups = elements / Q4_GROUP;
    size_t packed = elements / 2;
    size_t bytes = page_round(packed + groups * sizeof(uint32_t));
    const struct backend *b = ctx->backend;
    uint64_t va = ctx->q4_next;
    if (bytes > ctx->q4_end - va) {
        fprintf(stderr, "Insufficient Q4 GPU virtual address space\n");
        return NULL;
    }
    struct agx_q4_matrix *m = calloc(1, sizeof(*m));
    if (!m)
        return NULL;
    uint8_t *map = agx_map_bo(ctx, va, bytes, DRM_ASAHI_BIND_READ);
    if (!map) {
        free(m);
        return NULL;
    }
    memcpy(map, weights, packed);
    uint32_t *params = (uint32_t *)(map + packed);
    for (size_t g = 0; g < groups; ++g)
        params[g] = (uint32_t)scales[g] << 16 | biases[g];
    munmap(map, bytes);

    m->args = (struct q4_arguments){
        .weights = va, .params = va + packed, .words_per_row = cols / 8,
        .x = b->data_va, .y = b->data_va + (cols + Q4_GUARD) * sizeof(float),
    };
    m->grid = find_grid(b, rows);
    m->owner = ctx;
    m->next = ctx->matrices;
    ctx->matrices = m;
    ctx->q4_next += bytes;
    atomic_store(&ctx->q4_busy, 0);
    return m;
}

struct agx *agx_q4_open(const char *node, unsigned rows, unsigned cols,
                        const uint32_t *weights, const uint16_t *scales, const uint16_t *biases)
{
    if (!weights || !scales || !biases || !agx_q4_supported(rows, cols))
        return NULL;
    struct agx *ctx = agx_q4_create(node);
    if (!agx_q4_upload(ctx, rows, cols, weights, scales, biases)) {
        agx_close(ctx);
        return NULL;
    }
    return ctx;
}

int agx_q4_run(struct agx *ctx, const float *x, float *y)
{
    if (!ctx || !ctx->matrices || ctx->matrices->next)
        return -1;
    return agx_q4_apply(ctx->matrices, x, y);
}

int agx_q4_apply(const struct agx_q4_matrix *m, const float *x, float *y)
{
    /* Only replace the arguments and grid once the previous fence has
     * completed. A failed submission or wait permanently locks the queue. */
    if (!m || !x || !y || atomic_exchange(&m->owner->q4_busy, 1))
        return -1;
    struct agx *ctx = m->owner;
    struct image *im = ctx->text;
    im->add.q4 = m->args;
    struct blob dispatch = {m->grid->bytes, m->grid->length};
    size_t length = encode_stream(im->single, sizeof(im->single), ctx->backend, dispatch, 0);
    if (!length)
        return -1;
    size_t in = m->args.words_per_row * 8 * sizeof(float);
    size_t out = m->grid->rows * sizeof(float);
    uint32_t *before = (uint32_t *)ctx->data + m->args.words_per_row * 8;
    uint32_t *result = before + Q4_GUARD;
    uint32_t *after = result + m->grid->rows;
    memcpy(ctx->data, x, in);
    memset(before, 0xff, out + 2 * Q4_GUARD * sizeof(uint32_t));
    if (agx_submit(ctx, offsetof(struct image, single), length))
        return -1;
    for (unsigned i = 0; i < Q4_GUARD; ++i)
        if (before[i] != UINT32_MAX || after[i] != UINT32_MAX) {
            fprintf(stderr, "Q4 output guard overwritten\n");
            return -1;
        }
    for (unsigned i = 0; i < m->grid->rows; ++i)
        if ((result[i] & 0x7f800000u) == 0x7f800000u) {
            fprintf(stderr, "Q4 missing or non-finite result at row %u\n", i);
            return -1;
        }
    memcpy(y, result, out);
    atomic_store(&ctx->q4_busy, 0);
    return 0;
}
