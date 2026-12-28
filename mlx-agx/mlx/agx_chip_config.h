// SPDX-License-Identifier: MIT
#pragma once

#include <agx-runtime/runtime.h>

#include <cstdint>

namespace mlx_agx {

// Tuning view populated strictly from agx-runtime's shared chips.def via
// ba_get_tuning(dev, setting, allow_seed). Never maintains a second chip list.
struct ChipTuning {
    uint32_t work_budget{0};
    const char *work_source{"none"};
    bool work_tested{false};

    uint32_t prefill_work_budget{0};
    uint32_t moe_work_budget{0};
    uint32_t moe_q4_work_budget{0};

    uint32_t qmm_decode_max_m{16};
    uint32_t qmm_prefill_rows{32};
    const char *qmm_rows_source{"conservative default"};
    bool qmm_rows_tested{false};

    uint32_t qmm_prefill_stepk{16};
    const char *qmm_stepk_source{"conservative default"};
    bool qmm_stepk_tested{false};
};

struct ChipConfig {
    struct ba_chip_info chip{};
    ChipTuning tuning{};
};

// Returns true iff MLX_AGX_TUNE=1 is set in the environment (explicit opt-in
// for SEED tuning rows from chips.def).
bool env_allow_opt_in_tuning();

// Single lookup seam reading hardware facts and tuning exclusively from
// agx-runtime (ba_get_chip / ba_get_tuning backed by agx-runtime/chips.def).
ChipConfig query_chip_config(const struct ba_device *dev, bool allow_seed = false);

} // namespace mlx_agx
