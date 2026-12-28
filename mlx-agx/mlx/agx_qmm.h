// SPDX-License-Identifier: MIT
#pragma once

#include "agx_device.h"

#include <mlx/array.h>
#include <mlx/stream.h>
#include <mlx/utils.h>

#include <memory>

namespace mlx_agx {

// Executes a 4-bit affine quantized matmul (group_size = 64, transpose = true)
// through agx-runtime as an MLX Primitive.
//
// Inputs follow MLX's mx.quantized_matmul(x, w, scales, biases, transpose=True,
// group_size=64, bits=4) layout:
//   x:      float32 | bfloat16 | float16, shape [..., K] (K % 64 == 0)
//   w:      uint32, shape [N, K / 8] (8 packed little-endian nibbles per word)
//   scales: same dtype as x, shape [N, K / 64]
//   biases: same dtype as x, shape [N, K / 64]
// Output:
//   y:      same dtype as x, shape [..., N]
mlx::core::array quantized_matmul_q4(
    std::shared_ptr<AgxDevice> dev,
    const mlx::core::array &x,
    const mlx::core::array &w,
    const mlx::core::array &scales,
    const mlx::core::array &biases,
    mlx::core::StreamOrDevice s = {});

} // namespace mlx_agx
