// SPDX-License-Identifier: MIT
#pragma once

#if (defined(BA_G13) + defined(BA_G14X) + defined(BA_G16)) != 1
#error "Define exactly one of BA_G13, BA_G14X, and BA_G16"
#endif

#include "layout.h"
#include "abi.h"
#ifdef __cplusplus
extern "C" {
#endif
struct ba_device;
struct ba_device *ba_open(unsigned code_bytes, unsigned capacity);
int ba_drm_fd(const struct ba_device *dev);
int ba_unvalidated(const struct ba_device *dev);
void ba_close(struct ba_device *dev);
void *ba_alloc(struct ba_device *dev, uint64_t va, size_t bytes, uint32_t *handle);
void *ba_alloc_shared(struct ba_device *dev, size_t bytes, uint32_t *handle);
int ba_free(struct ba_device *dev, void *ptr, uint64_t va, size_t bytes, uint32_t handle);
int ba_upload(struct ba_device *dev, struct ba_kernel *kernel, const void *code);
int ba_record(struct ba_device *dev, const struct ba_kernel *kernel, const struct ba_args *args);
int ba_record_ex(struct ba_device *dev, const struct ba_kernel *kernel, const struct ba_args *args,
                 int keep_barrier);
unsigned ba_stream_words(const struct ba_device *dev);
int ba_prepare_scratch(struct ba_device *dev);
int ba_run(struct ba_device *dev);
// Each saved stream occupies [first, first + count) dispatch slots. Callers
// drain the queue before reusing any occupied slot for a different stream.
int ba_begin(struct ba_device *dev, unsigned first);
int ba_begin_control(struct ba_device *dev, unsigned first);
struct ba_span {
    unsigned first, count, words;
};
// The largest intended packet is wait/add, a graph, then copy/mark.
#define BA_BATCH_MAX 3u
unsigned ba_batch_limit(const struct ba_device *dev);
int ba_queue_many(struct ba_device *dev, const struct ba_span *streams, unsigned n);
int ba_queue(struct ba_device *dev, unsigned first, unsigned count);
int ba_drain(struct ba_device *dev);
// A failed fence status and an unretired command are distinct conditions.
int ba_busy(const struct ba_device *dev);
void ba_reset(struct ba_device *dev);
#ifdef __cplusplus
}
#endif
