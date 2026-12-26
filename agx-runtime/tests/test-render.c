// SPDX-License-Identifier: MIT
// Two DRM drivers. Never send private requests to the other driver.
#define _GNU_SOURCE
#include "agx_internal.h"
#define __wrap_open mock_open
#define __wrap_ioctl mock_request
#include "mock-drm.h"
#undef __wrap_open
#undef __wrap_ioctl
#include <assert.h>
#include <dirent.h>

static const char *apple = "/dev/dri/renderD130";
static int other, incompatible;

int __wrap_scandir(const char *dir, struct dirent ***out, int (*filter)(const struct dirent *),
                   int (*cmp)(const struct dirent **, const struct dirent **))
{
    assert(!strcmp(dir, "/dev/dri"));
    *out = calloc(2, sizeof(**out));
    for (int i = 0; i < 2; ++i) {
        struct dirent *d = (*out)[i] = calloc(1, sizeof(*d));
        strcpy(d->d_name, i ? "renderD130" : "renderD129");
        assert(!filter || filter(d));
    }
    assert(!cmp || cmp((const struct dirent **)*out, (const struct dirent **)*out + 1) < 0);
    return 2;
}

int __wrap_open(const char *path, int flags, ...)
{
    if (!strcmp(path, apple))
        return mock_open(MOCK_NODE, flags);
    if (!strcmp(path, MOCK_NODE)) {
        mock_reset();
        return other = memfd_create("other", MFD_CLOEXEC);
    }
    errno = EACCES;
    return -1;
}

int __wrap_ioctl(int fd, unsigned long req, ...)
{
    va_list ap;
    va_start(ap, req);
    void *arg = va_arg(ap, void *);
    va_end(ap);
    if (mock.opens && (fd == mock.fd || req == SYNC_IOC_FILE_INFO)) {
        if (req == DRM_IOCTL_VERSION) {
            memcpy(((struct drm_version *)arg)->name, "asahi", 5);
            return 0;
        }
        if (req == DRM_IOCTL_ASAHI_GET_PARAMS) {
            if (incompatible == 1)
                mock.params.chip_id = 0xffff;
            if (incompatible == 2)
                mock.params.usc_generation = 99;
            if (incompatible == 3)
                mock.params.vm_end = 0;
            if (incompatible == 4) {
                // A valid chip for a different plugin.
#ifdef BA_G13
                mock.params.chip_id = 0x6040;
                mock.params.gpu_generation = 16;
                mock.params.gpu_hal_generation = DRM_ASAHI_GPU_HAL_200;
                mock.params.usc_generation = 3;
                mock.params.num_cores_per_cluster = 10;
                mock.params.vm_end = (UINT64_C(1) << 42) - 0x8000;
#else
                mock.params.chip_id = 0x6000;
                mock.params.gpu_generation = 13;
                mock.params.gpu_hal_generation = DRM_ASAHI_GPU_HAL_LEGACY;
                mock.params.usc_generation = 2;
                mock.params.num_cores_per_cluster = 8;
#endif
            }
        }
        return mock_request(fd, req, arg);
    }
    assert(fd == other && req == DRM_IOCTL_VERSION);
    struct drm_version *v = arg;
    strcpy(v->name, "longer");
    v->name_len = 6;
    return 0;
}

int main(void)
{
    assert(!unsetenv("AGX_RENDER_NODE"));
    assert(!setenv("AGX_ALLOW_UNVALIDATED", "1", 1));
    char path[256];
    assert(!ba_probe(path, sizeof(path)) && !strcmp(path, apple));
    assert(!mock.gems && !mock.submits);
    for (incompatible = 1; incompatible <= 4; ++incompatible)
        assert(ba_probe(path, sizeof(path)) < 0 && !mock.gems && !mock.submits);
    incompatible = 0;
    struct ba_device *dev = ba_open(4096, 2);
    assert(dev && mock.opens == 1);
    ba_close(dev);
    assert(!setenv("AGX_RENDER_NODE", MOCK_NODE, 1));
    assert(!ba_open(4096, 2));
    assert(!setenv("AGX_RENDER_NODE", apple, 1));
    dev = ba_open(4096, 2);
    assert(dev);
    ba_close(dev);
    assert(!unsetenv("AGX_RENDER_NODE"));
    apple = "";
    mock_reset();
    assert(!ba_open(4096, 2));
    puts("PASS render node discovery and strict override");
}
