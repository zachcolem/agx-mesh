// SPDX-License-Identifier: MIT
#pragma once

#include <agx-runtime/runtime.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace mlx_agx {

namespace detail {

inline std::array<uint32_t, 8> sha256_bytes(const uint8_t *data, size_t len)
{
    static constexpr uint32_t kK[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
    };
    std::array<uint32_t, 8> h = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };
    auto rotr = [](uint32_t x, unsigned n) -> uint32_t { return (x >> n) | (x << (32u - n)); };
    auto process_block = [&](const uint8_t blk[64]) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(blk[i * 4]) << 24) |
                   (static_cast<uint32_t>(blk[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(blk[i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(blk[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], k = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = k + S1 + ch + kK[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            k = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += k;
    };
    size_t pos = 0;
    while (pos + 64u <= len) {
        process_block(data + pos);
        pos += 64u;
    }
    uint8_t tail[128]{};
    const size_t rem = len - pos;
    if (rem > 0u) {
        std::memcpy(tail, data + pos, rem);
    }
    tail[rem] = 0x80u;
    const size_t total_tail = (rem + 9u <= 64u) ? 64u : 128u;
    const uint64_t bit_len = static_cast<uint64_t>(len) * 8ull;
    for (int i = 0; i < 8; ++i) {
        tail[total_tail - 1 - i] = static_cast<uint8_t>((bit_len >> (i * 8)) & 0xffu);
    }
    process_block(tail);
    if (total_tail == 128u) {
        process_block(tail + 64);
    }
    return h;
}

} // namespace detail

struct LoadedKernel {
    std::string name;
    struct ba_kernel kernel{};
    uint32_t code_offset{0};
    uint32_t entry_addr{0};
};

// Loads an offline-compiled mlx-agx pack (.bin) and uploads every kernel into
// the given ba_device through ba_upload(). Optionally returns the SHA-256 of
// the pack file bytes in `*out_pack_hash`.
inline std::unordered_map<std::string, LoadedKernel> load_kernel_pack(
    struct ba_device *dev,
    const std::string &path,
    std::array<uint32_t, 8> *out_pack_hash = nullptr)
{
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        throw std::runtime_error("mlx-agx: cannot open kernel pack: " + path);
    }
    const std::streamsize file_size = in.tellg();
    if (file_size <= 0) {
        throw std::runtime_error("mlx-agx: empty kernel pack: " + path);
    }
    std::vector<uint8_t> bytes(static_cast<size_t>(file_size));
    in.seekg(0);
    if (!in.read(reinterpret_cast<char *>(bytes.data()), file_size)) {
        throw std::runtime_error("mlx-agx: failed reading kernel pack: " + path);
    }
    if (out_pack_hash) {
        *out_pack_hash = detail::sha256_bytes(bytes.data(), bytes.size());
    }

    std::unordered_map<std::string, LoadedKernel> table;
    size_t pos = 0;
    uint32_t cursor = 0;
    while (pos < bytes.size()) {
        if (pos + 32 + sizeof(struct ba_kernel) > bytes.size()) {
            throw std::runtime_error("mlx-agx: truncated kernel header in pack");
        }
        char raw_name[33]{};
        std::memcpy(raw_name, bytes.data() + pos, 32);
        pos += 32;

        LoadedKernel lk;
        lk.name = std::string(raw_name);
        std::memcpy(&lk.kernel, bytes.data() + pos, sizeof(struct ba_kernel));
        pos += sizeof(struct ba_kernel);

        if (lk.name.empty() || lk.kernel.magic != BA_MAGIC ||
            lk.kernel.code_size == 0 || pos + lk.kernel.code_size > bytes.size()) {
            throw std::runtime_error("mlx-agx: invalid kernel record '" + lk.name + "'");
        }
        const uint8_t *code = bytes.data() + pos;
        pos += lk.kernel.code_size;

        lk.code_offset = cursor;
        if (ba_upload(dev, &lk.kernel, code) != 0) {
            throw std::runtime_error("mlx-agx: ba_upload failed for '" + lk.name + "'");
        }
#if defined(BA_G13) || defined(BA_G14X)
        std::memcpy(&lk.entry_addr, lk.kernel.usc + lk.kernel.code_patch, sizeof(uint32_t));
#endif
        cursor += (lk.kernel.code_size + 127u) & ~127u;
        table.emplace(lk.name, std::move(lk));
    }
    return table;
}

} // namespace mlx_agx
