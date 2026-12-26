// SPDX-License-Identifier: MIT
#pragma once

#if (defined(BA_G13) + defined(BA_G14X) + defined(BA_G15S) + defined(BA_G16)) != 1
#error "Define exactly one of BA_G13, BA_G14X, BA_G15S, and BA_G16"
#endif

#include "layout.h"
#include "abi.h"
#ifdef __cplusplus
extern "C" {
#endif
// Query the render node without creating a GPU VM or submitting work.
int ba_probe(char *path, size_t size);
struct ba_device;
struct ba_device *ba_open(unsigned code_bytes, unsigned capacity);
int ba_drm_fd(const struct ba_device *dev);
int ba_unvalidated(const struct ba_device *dev);
struct ba_chip_info {
    const char *name, *target;
    uint32_t id, generation, variant, clusters, cores_per_cluster, enabled_cores;
};
struct ba_chip_info ba_get_chip(const struct ba_device *dev);

enum ba_setting {
    BA_WORK, BA_PREFILL_WORK, BA_MOE_WORK, BA_MOE_Q4_WORK, BA_QMM_ROWS, BA_QMM_STEP_K
};
struct ba_tuning {
    unsigned value;
    int tested;
    const char *source;
};
// NULL means no applicable value. A seed always requires explicit consent.
const struct ba_tuning *ba_get_tuning(const struct ba_device *dev, enum ba_setting setting,
                                      int allow_seed);

// Eligibility on the opened device. An explicit request is still required
// for an experimental feature. Protocol and graph checks always apply.
enum ba_feature {
    BA_GPU_DIRECT, BA_DEFER, BA_BARRIER, BA_ELIDE_BARRIERS, BA_JOIN_CDM,
    BA_CACHE, BA_FUSIONS, BA_KERNEL_TUNING,
    BA_VERIFY_FUSE, BA_VERIFY_FUSE2, BA_VERIFY_FUSE3, BA_WEIGHTED8,
    BA_PREFILL_HC, BA_PREFILL_SHARED, BA_FAST_SEL, BA_SHARED_GATE,
    BA_FAST_DENSE,
    BA_FEATURE_COUNT
};
enum ba_policy { BA_OFF, BA_EXPERIMENTAL, BA_AUTO, BA_PENDING };
enum ba_policy ba_feature_policy(const struct ba_device *dev, enum ba_feature feature);
void ba_close(struct ba_device *dev);
void *ba_alloc(struct ba_device *dev, uint64_t va, size_t bytes, uint32_t *handle);
void *ba_alloc_shared(struct ba_device *dev, size_t bytes, uint32_t *handle);
int ba_free(struct ba_device *dev, void *ptr, uint64_t va, size_t bytes, uint32_t handle);
int ba_upload(struct ba_device *dev, struct ba_kernel *kernel, const void *code);
int ba_record(struct ba_device *dev, const struct ba_kernel *kernel, const struct ba_args *args);
int ba_record_ex(struct ba_device *dev, const struct ba_kernel *kernel, const struct ba_args *args,
                 int keep_barrier);
// Only required when kernel->mask & BA_EXTRA_MASK. Missing bindings fail
// before any stream is changed. Like ba_args, extra is copied at record time.
int ba_record_extra(struct ba_device *dev, const struct ba_kernel *kernel, const struct ba_args *args,
                    const struct ba_extra *extra, int keep_barrier);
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
// Wide packets, off by default and only on GPUs whose policy allows joined
// streams (BA_JOIN_CDM). While enabled, ba_queue_many takes up to BA_SPANS_MAX
// spans and joins them into a single CDM command of at most the returned number
// of bytes, termination record included. Returns 0 when disabled or unavailable;
// ba_queue_many is then unchanged.
#define BA_SPANS_MAX 256u
size_t ba_wide(struct ba_device *dev, int enable);
// Whether ba_queue_many would find its fence slot free, without waiting for it.
int ba_queue_ready(struct ba_device *dev);
// Waits for every submission in flight, oldest first: each fence wait covers
// one command at the head of the queue, however many are queued behind it.
int ba_drain(struct ba_device *dev);
// For a long run of commands: waits, oldest first, until fewer than max_live
// submissions are in flight. The caller then queues the next one.
int ba_throttle(struct ba_device *dev, unsigned max_live);
// A failed fence status and an unretired command are distinct conditions.
int ba_busy(const struct ba_device *dev);
void ba_reset(struct ba_device *dev);
#ifdef __cplusplus
}
#endif
