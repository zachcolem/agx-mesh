// SPDX-License-Identifier: MIT
// Exercise chip selection, AGX_ALLOW_UNVALIDATED opt-in, M4 Max helper page
// layout, and the GPU-vs-CPU self-check against a mocked Aurora ioctl layer.
#define _GNU_SOURCE
#undef NDEBUG
#include "agx_internal.h"
#include "agx-runtime/runtime.h"
#include "native.h"
#include "native_g14x.h"
#include "native_g15s.h"
#include "native_m4.h"
#include <asahi_drm.h>
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <linux/sync_file.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#define HELPER_OFFSET (56u * PAGE_BYTES)

enum fault_mode {
    FAULT_NONE = 0,
    FAULT_NOOP,
    FAULT_WRONG_MATH,
    FAULT_SKIP_BIAS,
    FAULT_SHORT_CHAIN,
    FAULT_GUARD,
    FAULT_CLOBBER_PEER,
};

struct mock_state {
    struct drm_asahi_params_global params;
    enum fault_mode fault;
    int agx3;
    int g14x;
    int drm_minor;
    unsigned handle;
    unsigned submits;
    int pending;
    int saw_helper;
    uint8_t helper_copy[PAGE_BYTES];
};

static struct mock_state mock;

static void reset_mock(uint32_t chip_id, uint32_t gen, uint32_t var, uint32_t usc, uint32_t hal,
                       uint32_t clusters, uint32_t cores, enum fault_mode fault)
{
    memset(&mock, 0, sizeof(mock));
    mock.fault = fault;
    mock.agx3 = (gen == 15 || gen == 16);
    mock.g14x = (gen == 14 && (var == 'S' || var == 'C'));
    mock.params = (struct drm_asahi_params_global){
        .chip_id = chip_id,
        .gpu_generation = gen,
        .gpu_variant = var,
        .usc_generation = usc,
        .gpu_hal_generation = hal,
        .num_dies = 1,
        .num_clusters_total = clusters,
        .num_cores_per_cluster = cores,
        .max_commands_per_submission = 4,
        .vm_start = 0x4000,
        .vm_end = mock.agx3 ? ((1ULL << 42) - 0x8000ULL) : 0x7fffff8000ULL,
        .memory_limit = 24ULL << 30,
        .client_memory_limit = 20ULL << 30,
    };
}

static void reset_g15(int hal200, enum fault_mode fault)
{
    reset_mock(0x6030, 15, 'S', 3, DRM_ASAHI_GPU_HAL_LEGACY, 2, 10, fault);
    /* Keep the DRM version and HAL fixed. Adjacent bits must have no effect. */
    mock.params.features = (UINT64_C(1) << 46) | (UINT64_C(1) << 48);
    if (hal200)
        mock.params.features |= UINT64_C(1) << 47;
}

static void check_g15_dispatch(const uint8_t *data, unsigned index, unsigned threads)
{
    const uint64_t va = AGX3_TEXT_VA + offsetof(struct image, ioto) +
                        index * sizeof(((struct image *)0)->ioto[0]);
    uint32_t w[11];
    memcpy(w, data, sizeof(w));
    if (mock.params.features & (UINT64_C(1) << 47)) {
        assert(!(w[0] & 0xe0000u));
        assert(w[1] == (uint32_t)(va >> 38) << 22);
        assert(w[3] == (0x40000000u | (uint32_t)(va >> 40)));
    } else {
        assert(w[0] & 0xe0000u);
        assert(w[1] == (uint32_t)(va >> 32) << 16 && w[3] == 0x40);
    }
    assert(w[2] == (uint32_t)(va >> 6));
    assert(w[4] == threads && w[5] == 1 && w[6] == 1);
    assert(w[7] == 64 && w[8] == 1 && w[9] == 1 && w[10] == 0x600215feu);
}

static int execute_mock(int fd, struct drm_asahi_submit *sub)
{
    struct drm_asahi_cmd_header *h = (void *)(uintptr_t)sub->cmdbuf;
    struct drm_asahi_cmd_compute *cmd = (void *)(h + 1);
    assert(h->cmd_type == DRM_ASAHI_CMD_COMPUTE && h->size == 128);
    const uint64_t text = mock.agx3 ? AGX3_TEXT_VA : TEXT_VA;
    const size_t tail = mock.agx3 ? sizeof(m4_cdm_end) : sizeof(cdm_end);
    const size_t stride = mock.agx3 ? sizeof(m4_add_dispatch)
                        : mock.g14x ? sizeof(g14x_add_dispatch) : sizeof(add_dispatch);

    uint8_t *page = mmap(NULL, PAGE_BYTES, PROT_READ, MAP_SHARED, fd, 0);
    struct tensors *t = mmap(NULL, sizeof(*t), PROT_READ | PROT_WRITE, MAP_SHARED, fd, PAGE_BYTES);
    assert(page != MAP_FAILED && t != MAP_FAILED);

    if (mock.agx3) {
        uint8_t *helper = mmap(NULL, PAGE_BYTES, PROT_READ, MAP_SHARED, fd, HELPER_OFFSET);
        assert(helper != MAP_FAILED);
        memcpy(mock.helper_copy, helper, PAGE_BYTES);
        mock.saw_helper = 1;
        munmap(helper, PAGE_BYTES);
    }

    const uint8_t *p = page + (cmd->cdm_ctrl_stream_base - text);
    const uint8_t *end = page + (cmd->cdm_ctrl_stream_end - text) - tail;
    assert(!memcmp(end, mock.agx3 ? m4_cdm_end : cdm_end, tail));
    if (mock.params.gpu_generation == 15) {
        const struct image *im = (const void *)page;
        assert(!cmd->flags && h->cdm_barrier == 0 && h->vdm_barrier == DRM_ASAHI_BARRIER_NONE);
        assert(stride == 44 && (size_t)(end - p) == (p == im->linear_bias ? 2 : BATCH) * stride);
        assert(!memcmp(im->ioto[0], g15s_add_ioto, sizeof(g15s_add_ioto)));
        assert(!memcmp(im->ioto[1], g15s_matvec_ioto, sizeof(g15s_matvec_ioto)));
        assert(!memcmp(im->add.code, g15s_add_code, sizeof(g15s_add_code)));
        assert(!memcmp(im->matvec.code, g15s_matvec_code, sizeof(g15s_matvec_code)));
        for (const uint8_t *d = p; d < end; d += stride)
            check_g15_dispatch(d, d == im->linear_bias, ROWS);
    }
    if (mock.g14x) {
        assert((size_t)(end - p) % stride == 0);
        for (const uint8_t *d = p; d < end; d += stride) {
            uint32_t w[11];
            memcpy(w, d, sizeof(w));
            assert(w[2] == 0u && w[3] == 0x40000000u && w[10] == 0x600fffffu);
        }
    }

    if (mock.fault != FAULT_NOOP) {
        const struct image *im = (const void *)page;
        if (p == im->linear_bias) {
            memset(t->y, 0, sizeof(t->y));
            for (unsigned k = 0; k < COLS; ++k)
                for (unsigned i = 0; i < ROWS; ++i)
                    t->y[i] += t->x[k] * t->weights[k][i];
            p += stride;
            if (mock.fault != FAULT_SKIP_BIAS) {
                for (unsigned i = 0; i < ROWS; ++i)
                    t->y[i] += t->peer[i];
            }
            if (mock.fault == FAULT_WRONG_MATH)
                t->y[17] += 0.25f;
            if (mock.fault == FAULT_CLOBBER_PEER)
                t->peer[3] += 1.0f;
            if (mock.fault == FAULT_GUARD)
                t->guard[0] ^= 1u;
        } else if (p == im->chain) {
            unsigned steps = (unsigned)((end - p) / stride);
            assert(steps == BATCH);
            if (mock.fault == FAULT_SHORT_CHAIN)
                --steps;
            for (unsigned s = 0; s < steps; ++s)
                for (unsigned i = 0; i < ROWS; ++i)
                    t->y[i] += t->peer[i];
        } else {
            assert(0 && "unexpected command stream");
        }
    }

    munmap(page, PAGE_BYTES);
    munmap(t, sizeof(*t));
    return 0;
}

static int interop;
int interop_ioctl(int fd, unsigned long req, void *arg);
void test_interop(void);

int __wrap_open(const char *path, int flags, ...)
{
    (void)path;
    (void)flags;
    int fd = memfd_create("mock-drm", MFD_CLOEXEC);
    assert(fd >= 0 && !ftruncate(fd, 1 << 20));
    return fd;
}

int __wrap_ioctl(int fd, unsigned long req, ...)
{
    va_list args;
    va_start(args, req);
    void *arg = va_arg(args, void *);
    va_end(args);

    if (interop)
        return interop_ioctl(fd, req, arg);
    switch (req) {
    case DRM_IOCTL_VERSION:
        ((struct drm_version *)arg)->version_major = 1;
        ((struct drm_version *)arg)->version_minor = mock.drm_minor;
        strcpy(((struct drm_version *)arg)->name, "aurora");
        return 0;
    case DRM_IOCTL_ASAHI_GET_PARAMS: {
        struct drm_asahi_get_params *get = arg;
        if (get->param_group == DRM_ASAHI_PARAM_GROUP_VM_STATUS)
            return 0;
        assert(get->param_group == 0 && get->size == sizeof(mock.params));
        memcpy((void *)(uintptr_t)get->pointer, &mock.params, sizeof(mock.params));
        return 0;
    }
    case DRM_IOCTL_ASAHI_VM_CREATE:
        ((struct drm_asahi_vm_create *)arg)->vm_id = 7;
        return 0;
    case DRM_IOCTL_ASAHI_GEM_CREATE: {
        struct drm_asahi_gem_create *bo = arg;
        bo->handle = ++mock.handle;
        return 0;
    }
    case DRM_IOCTL_ASAHI_VM_BIND:
        return 0;
    case DRM_IOCTL_ASAHI_GEM_MMAP_OFFSET: {
        struct drm_asahi_gem_mmap_offset *m = arg;
        if (m->handle == 1)
            m->offset = 0;
        else if (m->handle == 2)
            m->offset = PAGE_BYTES;
        else
            m->offset = HELPER_OFFSET;
        return 0;
    }
    case DRM_IOCTL_ASAHI_QUEUE_CREATE:
        ((struct drm_asahi_queue_create *)arg)->queue_id = 9;
        return 0;
    case DRM_IOCTL_SYNCOBJ_CREATE:
        ((struct drm_syncobj_create *)arg)->handle = 42;
        return 0;
    case DRM_IOCTL_ASAHI_SUBMIT:
        ++mock.submits;
        mock.pending = 1;
        return execute_mock(fd, arg);
    case DRM_IOCTL_SYNCOBJ_WAIT:
        mock.pending = 0;
        return 0;
    case DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD: {
        struct drm_syncobj_handle *s = arg;
        s->fd = dup(fd);
        assert(s->fd >= 0);
        return 0;
    }
    case SYNC_IOC_FILE_INFO:
        ((struct sync_file_info *)arg)->status = 1;
        return 0;
    case DRM_IOCTL_GEM_CLOSE:
        return 0;
    default:
        errno = ENOSYS;
        return -1;
    }
}

static void verify_m4_helper_page(int expect_fill_returns)
{
    static const uint8_t terminal[16] = {
        0xf7, 0x03, 0xaa, 0x00, 0x8f, 0x02, 0x54, 0x01,
        0x06, 0x00, 0x06, 0x00, 0x06, 0x00, 0x06, 0x00,
    };
    assert(mock.saw_helper);
    /* Leading helper tables up to 0x2c0 always match m4_usc_base. */
    assert(!memcmp(mock.helper_copy, m4_usc_base, 0x2c0));
    /* Zero terminator dword at +0x340 must stay zero on every topology. */
    for (size_t off = 0x340; off < 0x350; ++off)
        assert(mock.helper_copy[off] == 0);
    if (expect_fill_returns) {
        for (size_t off = 0x2c0; off < 0x340; off += sizeof(terminal))
            assert(!memcmp(mock.helper_copy + off, terminal, sizeof(terminal)));
        for (size_t off = 0x350; off < PAGE_BYTES; off += sizeof(terminal))
            assert(!memcmp(mock.helper_copy + off, terminal, sizeof(terminal)));
    } else {
        for (size_t off = 0x340; off < PAGE_BYTES; ++off)
            assert(mock.helper_copy[off] == 0);
    }
}

struct ba_device *open_mock_device(uint64_t features)
{
    interop = 0;
#ifdef BA_G13
    reset_mock(0x6000, 13, 'S', 2, DRM_ASAHI_GPU_HAL_LEGACY, 2, 8, FAULT_NONE);
#elif defined(BA_G14X)
    reset_mock(0x6020, 14, 'S', 2, DRM_ASAHI_GPU_HAL_LEGACY, 2, 10, FAULT_NONE);
#elif defined(BA_G15S)
    reset_g15(0, FAULT_NONE);
#else
    reset_mock(0x6040, 16, 'S', 3, DRM_ASAHI_GPU_HAL_200, 2, 10, FAULT_NONE);
#endif
    mock.params.features |= features;
    struct ba_device *dev = ba_open(PAGE_BYTES, 8);
    assert(dev);
    interop = 1;
    return dev;
}

int main(void)
{
    const char *path = "mock-drm";
    assert(setenv("GGML_AGX_NO_STOP_GUARD", "1", 1) == 0);
    assert(unsetenv("AGX_ALLOW_UNVALIDATED") == 0);

    /* 1. Tested chips open without AGX_ALLOW_UNVALIDATED and skip self-check. */
    reset_mock(0x6000, 13, 'S', 2, DRM_ASAHI_GPU_HAL_LEGACY, 2, 8, FAULT_NONE);
    mock.params.core_masks[0] = 0x7f;
    mock.params.core_masks[1] = 0xff;
    struct agx *ctx = agx_open(path);
    assert(ctx && ctx->enabled_cores == 15 && !strcmp(ctx->target, "g13s") && !strcmp(ctx->name, "M1 Pro"));
    assert(ctx && !ctx->chip_unvalidated && mock.submits == 0);
    agx_close(ctx);

    /* Regular compute checks the interface, independent of the DRM minor. */
    reset_mock(0x6000, 13, 'S', 2, DRM_ASAHI_GPU_HAL_LEGACY, 2, 8, FAULT_NONE);
    mock.drm_minor = 1;
    ctx = agx_open(path);
    assert(ctx && !ctx->chip_unvalidated && mock.submits == 0);
    agx_close(ctx);

    reset_mock(0x6040, 16, 'S', 3, DRM_ASAHI_GPU_HAL_200, 2, 10, FAULT_NONE);
    ctx = agx_open(path);
    assert(ctx && !ctx->chip_unvalidated && mock.submits == 0);
    agx_close(ctx);

    /* 2. Compatible unvalidated chips are refused by default, accepted with opt-in + self-check. */
    struct {
        const char *label;
        uint32_t chip_id, gen, var, usc, hal, clusters, cores, magic;
    } unvalidated[] = {
        {"M1 G13G", 0x8103, 13, 'G', 2, DRM_ASAHI_GPU_HAL_LEGACY, 1, 8, 0x1300ab01u},
        {"M1 Max G13C", 0x6001, 13, 'C', 2, DRM_ASAHI_GPU_HAL_LEGACY, 4, 8, 0x1300ab01u},
        {"M2 G14G", 0x8112, 14, 'G', 2, DRM_ASAHI_GPU_HAL_LEGACY, 1, 10, 0x1300ab01u},
        {"M2 Pro G14S", 0x6020, 14, 'S', 2, DRM_ASAHI_GPU_HAL_LEGACY, 2, 10, 0x1400ab01u},
        {"M2 Max G14C", 0x6021, 14, 'C', 2, DRM_ASAHI_GPU_HAL_LEGACY, 4, 10, 0x1400ab01u},
        {"M4 G16G", 0x8132, 16, 'G', 3, DRM_ASAHI_GPU_HAL_200, 1, 10, 0x1600ab01u},
        {"M4 Max G16C", 0x6041, 16, 'C', 3, DRM_ASAHI_GPU_HAL_200, 4, 10, 0x1600ab01u},
    };
    for (size_t i = 0; i < sizeof(unvalidated) / sizeof(*unvalidated); ++i) {
        assert(unsetenv("AGX_ALLOW_UNVALIDATED") == 0);
        reset_mock(unvalidated[i].chip_id, unvalidated[i].gen, unvalidated[i].var,
                   unvalidated[i].usc, unvalidated[i].hal,
                   unvalidated[i].clusters, unvalidated[i].cores, FAULT_NONE);
        assert(agx_open(path) == NULL && mock.submits == 0);

        assert(setenv("AGX_ALLOW_UNVALIDATED", "0", 1) == 0);
        reset_mock(unvalidated[i].chip_id, unvalidated[i].gen, unvalidated[i].var,
                   unvalidated[i].usc, unvalidated[i].hal,
                   unvalidated[i].clusters, unvalidated[i].cores, FAULT_NONE);
        assert(agx_open(path) == NULL && mock.submits == 0);

        assert(setenv("AGX_ALLOW_UNVALIDATED", "1", 1) == 0);
        reset_mock(unvalidated[i].chip_id, unvalidated[i].gen, unvalidated[i].var,
                   unvalidated[i].usc, unvalidated[i].hal,
                   unvalidated[i].clusters, unvalidated[i].cores, FAULT_NONE);
        ctx = agx_open(path);
        assert(ctx && ctx->chip_unvalidated && ctx->backend->magic == unvalidated[i].magic &&
               mock.submits == 2);
        if (unvalidated[i].gen == 16)
            verify_m4_helper_page(unvalidated[i].clusters > 2);
        /* Self-check leaves clean zeroed tensors. */
        const struct tensors *t = agx_tensors(ctx);
        assert(t && t->y[0] == 0.0f && t->guard[0] == 0u);
        agx_close(ctx);
    }

    /* One T6030 pack, two launch layouts. Exercise built-ins and Q4 separately. */
    for (int hal200 = 0; hal200 <= 1; ++hal200) {
        reset_g15(hal200, FAULT_NONE);
        assert(!unsetenv("AGX_ALLOW_UNVALIDATED"));
        assert(!agx_open(path) && !mock.handle && !mock.submits);
        assert(!setenv("AGX_ALLOW_UNVALIDATED", "1", 1));
        for (int dies = 0; dies <= 2; dies += 2) {
            mock.params.num_dies = dies;
            assert(!agx_open(path) && !mock.handle && !mock.submits);
        }
        reset_g15(hal200, FAULT_NONE);
        mock.params.gpu_hal_generation = DRM_ASAHI_GPU_HAL_200;
        assert(!agx_open(path) && !mock.handle && !mock.submits);
        reset_g15(hal200, FAULT_NONE);
        mock.params.vm_end = AGX3_USC_BASE;
        assert(!agx_open(path) && !mock.handle && !mock.submits);
        reset_g15(hal200, FAULT_NONE);
        ctx = agx_open(path);
        assert(ctx && ctx->chip_unvalidated && ctx->backend->magic == 0x1500ab01u);
        assert(ctx->backend->g15_hal200_launch == hal200 && mock.submits == 2);
        assert(mock.saw_helper && !memcmp(mock.helper_copy, g15s_usc_base, sizeof(g15s_usc_base)));
        for (size_t i = sizeof(g15s_usc_base); i < PAGE_BYTES; ++i)
            assert(!mock.helper_copy[i]);
        agx_close(ctx);
        reset_g15(hal200, FAULT_NONE);
        ctx = agx_q4_create(path);
        assert(ctx && ctx->chip_unvalidated && mock.submits == 2);
        assert(!memcmp(ctx->text->ioto[0], g15s_q4_ioto, sizeof(g15s_q4_ioto)));
        assert(!memcmp(ctx->text->add.code, g15s_q4_code, sizeof(g15s_q4_code)));
        const struct q4_grid *grid = ctx->backend->grids;
        assert(grid->rows);
        for (; grid->rows; ++grid) {
            assert(grid->length == 44 && agx_q4_supported(grid->rows, 256));
            check_g15_dispatch(grid->bytes, 0, grid->rows / 4 * Q4_LANES);
        }
        agx_close(ctx);
    }

    /* 3. Self-check rejects no-op, wrong math, dropped barriers, and guard/input corruption. */
    assert(setenv("AGX_ALLOW_UNVALIDATED", "1", 1) == 0);
    enum fault_mode faults[] = {
        FAULT_NOOP, FAULT_WRONG_MATH, FAULT_SKIP_BIAS,
        FAULT_SHORT_CHAIN, FAULT_GUARD, FAULT_CLOBBER_PEER,
    };
    for (size_t i = 0; i < sizeof(faults) / sizeof(*faults); ++i) {
        reset_mock(0x6001, 13, 'C', 2, DRM_ASAHI_GPU_HAL_LEGACY, 4, 8, faults[i]);
        assert(agx_open(path) == NULL && mock.submits >= 1);

        reset_mock(0x6021, 14, 'C', 2, DRM_ASAHI_GPU_HAL_LEGACY, 4, 10, faults[i]);
        assert(agx_open(path) == NULL && mock.submits >= 1);

        for (int hal200 = 0; hal200 <= 1; ++hal200) {
            reset_g15(hal200, faults[i]);
            assert(agx_open(path) == NULL && mock.submits >= 1);
        }

        reset_mock(0x6041, 16, 'C', 3, DRM_ASAHI_GPU_HAL_200, 4, 10, faults[i]);
        assert(agx_open(path) == NULL && mock.submits >= 1);
    }

    /* 4. Incompatible GPUs stay hard-refused even with AGX_ALLOW_UNVALIDATED=1,
     * and stubbed families print their contributor guidance to stderr. */
    struct {
        uint32_t chip_id, gen, var, usc, hal, clusters, cores;
        const char *expect_hint;
    } refused[] = {
        {0x6050, 17, 'S', 3, DRM_ASAHI_GPU_HAL_300, 2, 10, "M5+ family"},
        {0x8152, 18, 'G', 3, DRM_ASAHI_GPU_HAL_300, 1, 10, "M5+ family"},
        {0x6000, 13, 'S', 3, DRM_ASAHI_GPU_HAL_LEGACY, 2, 8, "expected usc=2"},
        {0x6040, 16, 'S', 3, DRM_ASAHI_GPU_HAL_LEGACY, 2, 10, "incompatible Aurora ABI"},
        {0x6022, 14, 'D', 2, DRM_ASAHI_GPU_HAL_LEGACY, 8, 10, "M2 Ultra"},
        {0x6002, 13, 'D', 2, DRM_ASAHI_GPU_HAL_LEGACY, 8, 8, "M1 Ultra"},
        {0x6030, 15, 'S', 2, DRM_ASAHI_GPU_HAL_LEGACY, 2, 10, "expected usc=3"},
        {0x6030, 15, 'S', 3, DRM_ASAHI_GPU_HAL_LEGACY, 1, 10, "two clusters"},
        {0x6030, 15, 'S', 3, DRM_ASAHI_GPU_HAL_LEGACY, 2, 9, "cores per cluster"},
        {0x6030, 15, 'C', 3, DRM_ASAHI_GPU_HAL_LEGACY, 2, 10, "M3 Max"},
        {0x8122, 15, 'G', 3, DRM_ASAHI_GPU_HAL_LEGACY, 1, 10, "scheduling"},
        {0x8122, 15, 'G', 3, DRM_ASAHI_GPU_HAL_200, 1, 10, "scheduling"},
        {0x6031, 15, 'C', 3, DRM_ASAHI_GPU_HAL_LEGACY, 4, 10, "M3 Max"},
        {0x6034, 15, 'C', 3, DRM_ASAHI_GPU_HAL_LEGACY, 4, 10, "M3 Max"},
        {0x6032, 15, 'D', 3, DRM_ASAHI_GPU_HAL_LEGACY, 8, 10, "M3 Ultra"},
        {0x8142, 17, 'G', 3, 300, 1, 10, "M5+ family"},
        {0x6001, 14, 'G', 2, DRM_ASAHI_GPU_HAL_LEGACY, 1, 10, NULL}, /* chip ID and GPU disagree */
        {0x6020, 14, 'S', 3, DRM_ASAHI_GPU_HAL_LEGACY, 2, 10, NULL}, /* G14X: wrong USC gen */
        {0x6020, 14, 'S', 2, DRM_ASAHI_GPU_HAL_200, 2, 10, NULL},    /* G14X: wrong HAL */
        {0x6041, 16, 'C', 3, DRM_ASAHI_GPU_HAL_200, 4, 8, "cores per cluster"},
        {0x6001, 13, 'C', 3, DRM_ASAHI_GPU_HAL_LEGACY, 4, 8, NULL},  /* G13: wrong USC gen */
        {0x6001, 13, 'C', 2, DRM_ASAHI_GPU_HAL_200, 4, 8, NULL},     /* G13: wrong HAL */
        {0x6041, 16, 'C', 3, DRM_ASAHI_GPU_HAL_LEGACY, 4, 10, NULL}, /* G16: wrong HAL */
        {0x6001, 13, 'Z', 2, DRM_ASAHI_GPU_HAL_LEGACY, 4, 8, NULL},  /* unknown variant */
        {0x6001, 13, 'C', 2, DRM_ASAHI_GPU_HAL_LEGACY, 0, 8, NULL},  /* zero clusters */
    };
    for (size_t i = 0; i < sizeof(refused) / sizeof(*refused); ++i) {
        reset_mock(refused[i].chip_id, refused[i].gen, refused[i].var,
                   refused[i].usc, refused[i].hal,
                   refused[i].clusters, refused[i].cores, FAULT_NONE);
        if (refused[i].expect_hint) {
            FILE *cap = fdopen(memfd_create("diagnostic", 0), "w+");
            assert(cap);
            fflush(stderr);
            int saved = dup(STDERR_FILENO);
            assert(saved >= 0 && dup2(fileno(cap), STDERR_FILENO) >= 0);
            assert(agx_open(path) == NULL && mock.handle == 0 && mock.submits == 0);
            fflush(stderr);
            assert(dup2(saved, STDERR_FILENO) >= 0);
            close(saved);
            char msg[512] = {0};
            rewind(cap);
            size_t n = fread(msg, 1, sizeof(msg) - 1, cap);
            fclose(cap);
            assert(n > 0 && strstr(msg, refused[i].expect_hint) != NULL);
        } else {
            assert(agx_open(path) == NULL && mock.submits == 0);
        }
    }

    assert(!setenv("AGX_ALLOW_UNVALIDATED", "1", 1));
    test_interop();
    puts("PASS chip gating, AGX_ALLOW_UNVALIDATED opt-in, M4 Max helper page and GPU-vs-CPU self-check");
    return 0;
}
