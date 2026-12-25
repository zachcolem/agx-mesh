// SPDX-License-Identifier: MIT
// This scalar shader body is also compiled as C++ by the offline check.
// 128 rows, 128 values per row. Q4 weights are column-major, low nibble first.
float evaluate(uint op, uint i) {
    if (op == 0u)
        return x[i % 16384u] + x[(i + p.stride[i % 4u]) % 16384u];
    if (op == 1u)
        return HALF_ROUND(x[i]);
    if (op == 2u) {
        float total = 0.0f;
        for (uint k = 0u; k < 128u; ++k)
            total += x[i * 128u + k];
        return total;
    }
    uint start = (i / 128u) * 128u;
    if (op == 3u) {
        float peak = x[start];
        for (uint k = 1u; k < 128u; ++k)
            peak = max(peak, x[start + k]);
        float denom = 0.0f;
        for (uint k = 0u; k < 128u; ++k)
            denom += exp(x[start + k] - peak);
        return exp(x[i] - peak) / denom;
    }
    if (op == 4u) {
        float squares = 0.0f;
        for (uint k = 0u; k < 128u; ++k) {
            float a = x[start + k];
            squares += a * a;
        }
        return x[i] * inversesqrt(squares / 128.0f + 0.00001f);
    }
    uint row = i % 128u, col = i / 128u;
    float sum = 0.0f;
    for (uint block = 0u; block < 128u; block += p.step_k) {
        for (uint j = 0u; j < p.step_k; ++j) {
            uint k = block + j;
            uint word = q[col * 16u + k / 8u];
            uint nibble = (word >> ((k % 8u) * 4u)) & 15u;
            sum += x[row * 128u + k] * (float(nibble) * 0.125f - 1.0f);
        }
    }
    return sum;
}
