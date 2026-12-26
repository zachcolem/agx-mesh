// SPDX-License-Identifier: MIT
// Lets test_comm_mock.cpp link with comm_direct.cpp present: that suite never
// selects direct mode, so the backend's asynchronous API is not reached.
#include "comm.h"
#include <cstdlib>

bool ba_staging_alloc(ggml_backend_t, size_t, ba_mapping *) { abort(); }
bool ba_staging_free(ggml_backend_t, ba_mapping *) { abort(); }
bool ba_async_enable(ggml_backend_t) { abort(); }
bool ba_is_async(ggml_backend_t) { abort(); }
bool ba_async_disable(ggml_backend_t) { abort(); }
bool ba_enqueue(ggml_backend_t, const char *, const ba_args *) { abort(); }
bool ba_enqueue_many(ggml_backend_t, const char *const *, const ba_args *, size_t, uint64_t *) { abort(); }
bool ba_chain(ggml_backend_t, bool) { abort(); }
int ba_try_cut(ggml_backend_t) { abort(); }
uint64_t ba_submitted(ggml_backend_t) { abort(); }
bool ba_has_kernel(ggml_backend_t, const char *) { abort(); }
bool ba_synchronize(ggml_backend_t) { abort(); }
bool ba_defer(ggml_backend_t, bool) { abort(); }
bool ba_cut(ggml_backend_t) { abort(); }
bool ba_set_completion_check(ggml_backend_t, bool (*)(void *), void *) { abort(); }
