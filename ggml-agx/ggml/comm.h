// SPDX-License-Identifier: MIT
#pragma once
#include "ggml-backend.h"
#include <agx-runtime/abi.h>
#include <cstddef>
#include <cstdint>

struct ggml_tensor;
// Borrowed views of the same WRITEBACK GEM buffer. The ggml tensor may be a
// non-contiguous view. Check the tensor format before using a linear DMA.
// The caller keeps the tensor and buffer alive until all transfers complete.
// Never close the DRM fd or the handle. VM_PRIVATE GEM need not be exportable.
struct ba_mapping {
    void *cpu_base;
    uint64_t gpu_base;
    size_t size;
    size_t offset;
    uint32_t handle;
    int drm_fd;
};
bool ba_tensor_mapping(const ggml_tensor *tensor, ba_mapping *out);

// Optional transport in comm.cpp. Return nullptr for unknown registry names.
void *ba_comm_get_proc_address(const char *name);

// One dedicated, exportable, 16-KiB-aligned WRITEBACK GEM per device.
// Unregister DMA and close exported dma-buf fds before releasing it.
bool ba_staging_alloc(ggml_backend_t backend, size_t bytes, ba_mapping *out);
bool ba_staging_free(ggml_backend_t backend, ba_mapping *inout);

// Opt-in only. All jobs share one ordered queue. Input arrays are copied.
// A completion check runs under the device lock after a drain. It must not
// re-enter the backend. Unregister with (nullptr, nullptr) before teardown.
bool ba_async_enable(ggml_backend_t backend);
bool ba_is_async(ggml_backend_t backend);
bool ba_async_disable(ggml_backend_t backend);
// Defer submits for this backend until a cut, a drain or slot pressure.
// Call ba_cut after copy+mark and before wait+add. It submits all open
// ordered CDMs on the device without waiting for their completion.
// Disabling deferral also cuts. Async alone never enables deferral.
bool ba_defer(ggml_backend_t backend, bool enable);
bool ba_cut(ggml_backend_t backend);
bool ba_enqueue(ggml_backend_t backend, const char *name, const ba_args *args);
// packet, if given: the number of the submission the kernels are part of. They
// have been given to the GPU once ba_submitted() is larger.
bool ba_enqueue_many(ggml_backend_t backend, const char *const *names, const ba_args *args, size_t count,
                     uint64_t *packet = nullptr);
// Chained packets, together with ba_defer: one GPU job collects everything up to
// a cut, however many reductions that is, within the per-job work limit. Only
// for a transport that needs no job boundary between comm_mark and comm_wait
// and that submits an open mark a peer may be waiting for (ba_try_cut).
// Returns whether chaining is on after enabling: false on a GPU without it.
bool ba_chain(ggml_backend_t backend, bool enable);
// ba_cut for a thread the device lock's holder may be waiting for. It never
// waits. 1: submitted, 0: nothing open, or the device is busy, try again,
// -1: the device failed.
int ba_try_cut(ggml_backend_t backend);
// Submissions so far. Takes no lock.
uint64_t ba_submitted(ggml_backend_t backend);
// Whether the loaded pack holds a kernel of this name.
bool ba_has_kernel(ggml_backend_t backend, const char *name);
bool ba_synchronize(ggml_backend_t backend);
bool ba_set_completion_check(ggml_backend_t backend, bool (*check)(void *), void *arg);
// Write the GGML_AGX_TIMELINE events collected so far (measurement only; no-op without the variable).
void ba_timeline_flush(void);
