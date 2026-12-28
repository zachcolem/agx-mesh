// SPDX-License-Identifier: MIT
// Two independent DRM files, one shared page, no shader compiler or Vulkan.
#define _GNU_SOURCE
#include <fcntl.h>
#include <agx-runtime/runtime.h>
#include "native.h"
#include <asahi_drm.h>
#include <linux/sync_file.h>
#include <stdio.h>
#include <string.h>
#include <sys/ioctl.h>
#include <unistd.h>

// Relocate the runtime's own G13 single-uniform startup add to slot zero.
// The checked-in program reads three consecutive addresses and adds 1024 floats.
static int record_add(struct ba_device *dev, uint64_t page, unsigned dst)
{
    struct ba_kernel k = {
        .magic = BA_MAGIC, .mask = 7, .code_size = sizeof(add_code),
        .launch_words = BA_DISPATCH_WORDS, .code_patch = 14,
    };
    memcpy(k.usc, add_usc, sizeof(add_usc));
    memcpy(k.launch, add_dispatch, sizeof(add_dispatch));
    memcpy(k.end_words, cdm_end, sizeof(cdm_end));
    uint64_t uniform;
    uint32_t entry;
    memcpy(&uniform, k.usc, 8);
    memcpy(&entry, k.usc + k.code_patch, 4);
    if ((uniform >> 24 & ~3ULL) != TEXT_VA ||
        entry != TEXT_VA + offsetof(struct program, code) - USC_BASE)
        return -1;
    uniform += (BA_ARGS_VA - TEXT_VA) << 24;
    entry = BA_PROGRAM_VA - USC_BASE;
    memcpy(k.usc, &uniform, 8);
    memcpy(k.usc + k.code_patch, &entry, 4);
    k.launch[1] = BA_GRID_VA - USC_BASE;
    struct ba_args args = {
        .buffers = {page, page + ROWS * sizeof(float), page + dst * sizeof(float)},
        .groups = {ROWS / 64, 1, 1},
    };
    return ba_upload(dev, &k, add_code) || ba_begin(dev, 0) || ba_record(dev, &k, &args);
}

#define CHECK(expr) do { if (!(expr)) { fprintf(stderr, "Failed: %s\n", #expr); goto done; } } while (0)

int main(void)
{
    struct ba_device *producer = ba_open(PAGE_BYTES, 1), *consumer = NULL;
    int rc = 1, fence = -1;
    uint32_t h, imported;
    uint64_t va;
    float *p = NULL;
    CHECK(producer && ba_get_chip(producer).id == 0x6000);
    consumer = ba_open(PAGE_BYTES, 1);
    CHECK(consumer);
    p = ba_alloc_shared(producer, PAGE_BYTES, &h);
    CHECK(p);
    struct drm_prime_handle prime = { .handle = h, .flags = DRM_CLOEXEC | DRM_RDWR, .fd = -1 };
    CHECK(!ioctl(ba_drm_fd(producer), DRM_IOCTL_PRIME_HANDLE_TO_FD, &prime));
    int bind = ba_import_dmabuf(consumer, prime.fd, 0, PAGE_BYTES, &va, &imported);
    close(prime.fd);
    CHECK(!bind && !record_add(producer, BA_STAGING_VA, 0) && !record_add(consumer, va, 2 * ROWS));

    const struct ba_span span = {0, 1, 0};
    unsigned pending = 0;
    for (int trial = -1; trial < 64; ++trial) {
        for (unsigned i = 0; i < ROWS; ++i) {
            p[i] = trial;
            p[ROWS + i] = 1;
            p[2 * ROWS + i] = -100;
        }
        // Deterministic negative control: without an input dependency,
        // force the legal worst ordering by running the reader first.
        if (trial < 0)
            CHECK(!ba_queue_many_sync(consumer, &span, 1, -1, NULL) && !ba_drain(consumer));
        for (unsigned j = 0; j < BATCH - 1; ++j)
            CHECK(!ba_queue(producer, 0, 1));
        CHECK(!ba_queue_many_sync(producer, &span, 1, -1, &fence));
        if (trial >= 0) {
            struct sync_file_info info = {0};
            CHECK(!ioctl(fence, SYNC_IOC_FILE_INFO, &info) && info.status >= 0);
            pending += info.status == 0;
            int submit = ba_queue_many_sync(consumer, &span, 1, fence, NULL);
            fence = -1;
            CHECK(!submit && !ba_drain(consumer));
        } else {
            close(fence);
            fence = -1;
        }
        CHECK(!ba_drain(producer));
        for (unsigned i = 0; i < ROWS; ++i) {
            CHECK(p[i] == trial + (int)BATCH);
            CHECK(p[2 * ROWS + i] == (trial < 0 ? 0 : p[i] + 1));
        }
        if (trial < 0)
            puts("Control: unfenced reader saw stale data in every lane as expected");
    }
    CHECK(!ba_release_dmabuf(consumer, va, imported));
    printf("64/64 ordered reads, %u producer fences observed pending\n", pending);
    CHECK(pending > 0);
    rc = 0;
done:
    if (fence >= 0)
        close(fence);
    ba_close(consumer);
    if (p && ba_free(producer, p, BA_STAGING_VA, PAGE_BYTES, h))
        rc = 1;
    ba_close(producer);
    return rc;
}
