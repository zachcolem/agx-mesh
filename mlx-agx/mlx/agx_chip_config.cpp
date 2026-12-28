// SPDX-License-Identifier: MIT
#include "agx_chip_config.h"

#include <cstdlib>
#include <cstring>

namespace mlx_agx {

bool env_allow_opt_in_tuning()
{
    const char *v = std::getenv("MLX_AGX_TUNE");
    return v != nullptr && std::strcmp(v, "1") == 0;
}

ChipConfig query_chip_config(const struct ba_device *dev, bool allow_seed)
{
    ChipConfig cfg{};
    if (!dev) {
        return cfg;
    }

    cfg.chip = ba_get_chip(dev);
    const int seed_flag = allow_seed ? 1 : 0;

    if (const struct ba_tuning *t = ba_get_tuning(dev, BA_WORK, seed_flag)) {
        cfg.tuning.work_budget = t->value;
        cfg.tuning.work_tested = (t->tested != 0);
        cfg.tuning.work_source = t->source ? t->source : "chips.def";
    }
    if (const struct ba_tuning *t = ba_get_tuning(dev, BA_PREFILL_WORK, seed_flag)) {
        cfg.tuning.prefill_work_budget = t->value;
    }
    if (const struct ba_tuning *t = ba_get_tuning(dev, BA_MOE_WORK, seed_flag)) {
        cfg.tuning.moe_work_budget = t->value;
    }
    if (const struct ba_tuning *t = ba_get_tuning(dev, BA_MOE_Q4_WORK, seed_flag)) {
        cfg.tuning.moe_q4_work_budget = t->value;
    }
    if (const struct ba_tuning *t = ba_get_tuning(dev, BA_QMM_ROWS, seed_flag)) {
        cfg.tuning.qmm_prefill_rows = t->value;
        cfg.tuning.qmm_rows_tested = (t->tested != 0);
        cfg.tuning.qmm_rows_source = t->source ? t->source : "chips.def";
    }
    if (const struct ba_tuning *t = ba_get_tuning(dev, BA_QMM_STEP_K, seed_flag)) {
        cfg.tuning.qmm_prefill_stepk = t->value;
        cfg.tuning.qmm_stepk_tested = (t->tested != 0);
        cfg.tuning.qmm_stepk_source = t->source ? t->source : "chips.def";
    }
    return cfg;
}

} // namespace mlx_agx
