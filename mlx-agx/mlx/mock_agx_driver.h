// SPDX-License-Identifier: MIT
#pragma once

#include "agx_device.h"

#include <cstdint>

namespace mlx_agx {

struct MockFaultConfig {
    uint32_t delay_copy_last_word_us{0}; // Delay writing final TX word to test host BD_EMPTY scan
    bool simulate_cached_doorbell{false}; // Cache first read of each 128-byte doorbell line (G13S model)
    bool corrupt_rx_header_once{false};   // Flip rx header seq once to test check-mode stale detection
    bool fail_drain_keep_live{false};     // Simulate timed-out live DRM fence (agx_retire returns -1, ba_busy stays 1)
};

// Registers uploaded kernel entry addresses from `dev` with the offline mock
// AGX CDM executor so real ba_record / ba_queue_many streams execute on CPU.
void mock_agx_register_device(const AgxDevice &dev);
void mock_agx_set_faults(const AgxDevice &dev, const MockFaultConfig &cfg);
uint64_t mock_agx_dispatch_count(const AgxDevice &dev);

// External DMA-BUF VA table used by offline Vulkan<->AGX interop tests.
void mock_agx_register_external_va(uint64_t va, void *cpu_ptr, size_t bytes);
void mock_agx_unregister_external_va(uint64_t va);

} // namespace mlx_agx
