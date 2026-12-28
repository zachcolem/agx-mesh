// Copyright © 2026 Zachary Coleman and AGX Mesh Contributors.
// SPDX-License-Identifier: MIT
//
// Deterministic OOM fault-injection tests for StreamPinTracker (Recheck5 #8/#9):
//   - Peek/sync/handoff extraction OOM and empty-peek commit isolation
//   - Commit-by-claim_id via commit_handoff_buffers(PeekedHandoff&)
//   - Pre-reserved zero-alloc retain() under total heap OOM
//   - Unreserved retain() OOM keeps buffers pinned (no UAF)
//   - Pin OOM latches a fault and drains or quarantines on a second failure

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <new>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#define MLX_AGX_PIN_TRACKER_ONLY
#include "../overlay/agx_bridge_hook.h"

#include "agx_bridge.h"
#include "agx_chip_config.h"
#include "agx_device.h"
#include "mock_agx_driver.h"

namespace {

std::atomic<int> g_fail_alloc{-1};

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

} // namespace

__attribute__((noinline)) void* operator new(std::size_t n) {
  int cur = g_fail_alloc.load(std::memory_order_relaxed);
  if (cur == 0) {
    g_fail_alloc.store(-1, std::memory_order_relaxed);
    throw std::bad_alloc();
  }
  if (cur > 0) {
    g_fail_alloc.store(cur - 1, std::memory_order_relaxed);
  }
  if (void* p = std::malloc(n ? n : 1u)) {
    return p;
  }
  throw std::bad_alloc();
}

__attribute__((noinline)) void operator delete(void* p) noexcept { std::free(p); }
__attribute__((noinline)) void operator delete(void* p, std::size_t) noexcept { std::free(p); }

namespace {

using mlx::core::omarchy::agx_bridge::StreamPinTracker;

// Test 1: Recheck5 #8 (claims.cpp modes 0-3 + commit by claim_id).
void test_claims_oom_and_isolation() {
  for (int mode = 0; mode < 4; ++mode) {
    StreamPinTracker<uint64_t> t;
    std::atomic<int> pins{0};
    auto pin = [&](const uint64_t*, size_t n) {
      pins.fetch_add(static_cast<int>(n), std::memory_order_relaxed);
    };
    auto unpin = [&](const uint64_t*, size_t n) {
      pins.fetch_sub(static_cast<int>(n), std::memory_order_relaxed);
    };
    const uint64_t b = 100u + static_cast<uint64_t>(mode);
    t.retain(1u, &b, 1u, pin, unpin);
    check(pins.load() == 1, "initial pin count == 1");

    try {
      if (mode == 0) {
        // OOM inside peek_handoff_buffers
        g_fail_alloc.store(0);
        auto p = t.peek_handoff_buffers(1u);
        (void)p;
      } else if (mode == 1) {
        // OOM inside extract_sync_claimed
        t.sync_and_release_stream(
            1u,
            [&](uint64_t) {
              g_fail_alloc.store(0);
              return 0;
            },
            unpin);
      } else if (mode == 2) {
        // Overlapping empty second peek committed by cutoff_seq AND claim_id
        auto p = t.peek_handoff_buffers(1u);
        auto q = t.peek_handoff_buffers(1u);
        check(p.bufs.size() == 1u && q.bufs.empty(), "mode 2 peek sizes");
        t.commit_handoff_buffers(1u, q.cutoff_seq);
        t.commit_handoff_buffers(q);
        // Drop p uncommitted -> p's claim must be released, never consumed by q.
      } else {
        // OOM inside extract_unclaimed_before during handoff_stream
        t.handoff_stream(
            1u,
            [&](uint64_t) {
              g_fail_alloc.store(0);
              return 0;
            },
            unpin);
      }
    } catch (const std::bad_alloc&) {
      g_fail_alloc.store(-1);
    }
    g_fail_alloc.store(-1);

    // Two subsequent successful syncs must leave 0 outstanding pins and 0 entries.
    check(t.sync_and_release_stream(1u, [](uint64_t) { return 0; }, unpin) == 0,
          "first recovery sync");
    check(t.sync_and_release_stream(1u, [](uint64_t) { return 0; }, unpin) == 0,
          "second recovery sync");
    check(pins.load() == 0, "no stranded pins after OOM/empty-peek");
    check(t.take_all_flat().empty(), "tracker empty after recovery syncs");
  }

  // Direct commit_handoff_buffers(PeekedHandoff&) commits by claim_id only.
  {
    StreamPinTracker<uint64_t> t;
    std::atomic<int> pins{0};
    auto pin = [&](const uint64_t*, size_t n) { pins += static_cast<int>(n); };
    auto unpin = [&](const uint64_t*, size_t n) { pins -= static_cast<int>(n); };
    const uint64_t b1 = 11u;
    const uint64_t b2 = 22u;
    t.retain(1u, &b1, 1u, pin, unpin);
    auto p1 = t.peek_handoff_buffers(1u);
    t.retain(1u, &b2, 1u, pin, unpin);
    auto p2 = t.peek_handoff_buffers(1u);
    check(p1.bufs.size() == 1u && p1.bufs[0] == b1, "p1 owns b1");
    check(p2.bufs.size() == 1u && p2.bufs[0] == b2, "p2 owns b2");
    t.commit_handoff_buffers(p2);
    unpin(p2.bufs.data(), p2.bufs.size());
    // Drop p1 uncommitted -> b1 must remain tracked and release cleanly on sync.
    p1 = {};
    check(pins.load() == 1, "b1 remains pinned after p1 abandoned");
    check(t.sync_and_release_stream(1u, [](uint64_t) { return 0; }, unpin) == 0,
          "sync releases abandoned p1");
    check(pins.load() == 0, "all pins released after sync");
  }
}

struct MiniHarness {
  std::shared_ptr<mlx_agx::AgxDevice> dev;
  std::vector<std::vector<uint8_t>> backing;
  uint64_t exported{0};
  std::unique_ptr<mlx_agx::AgxVulkanBridge> bridge;

  explicit MiniHarness(const char* pack_path, bool dma = false) {
    dev = std::make_shared<mlx_agx::AgxDevice>(pack_path, 256u << 10, 128u);
    MlxAgxVulkanCallbacks cbs{};
    mlx_agx::AgxInteropOps ops{};
    if (dma) {
      // Only used for the two buffers with IDs 1 and 2 in test 2C.
      cbs.user_ctx = this;
      cbs.export_dmabuf = [](void* ctx, uint64_t id) {
        static_cast<MiniHarness*>(ctx)->exported = id;
        return ::dup(STDERR_FILENO);
      };
      ops.import_dmabuf = [&](ba_device*, int, uint64_t, size_t bytes,
                              uint64_t* va, uint32_t* handle) {
        *handle = exported;
        *va = 0x400000000ULL + exported * 16384;
        auto& block = backing.at(exported - 1);
        check(block.size() == bytes, "mock import size");
        mlx_agx::mock_agx_register_external_va(*va, block.data(), bytes);
        return 0;
      };
      ops.release_dmabuf = [](ba_device*, uint64_t va, uint32_t) {
        mlx_agx::mock_agx_unregister_external_va(va);
        return 0;
      };
    }
    ops.submit_sync = [&](ba_device* d, const ba_span* spans, unsigned n, int in_fd, int* out_fd) {
      if (in_fd >= 0) ::close(in_fd);
      if (out_fd) *out_fd = -1;
      return ba_queue_many(d, spans, n);
    };
    bridge = std::make_unique<mlx_agx::AgxVulkanBridge>(
        dev, mlx_agx::query_chip_config(dev->raw(), false), cbs, ops);
  }

  MlxAgxBufferDesc make_buf(uint64_t id, size_t bytes, float init_val) {
    backing.emplace_back(bytes, 0u);
    auto* ptr = reinterpret_cast<float*>(backing.back().data());
    for (size_t i = 0; i < bytes / sizeof(float); ++i) ptr[i] = init_val;
    MlxAgxBufferDesc d{};
    d.buf_id = id;
    d.cpu_ptr = backing.back().data();
    d.alloc_bytes = bytes;
    d.byte_offset = 0;
    d.view_bytes = bytes;
    d.is_immutable = 0;
    d.is_device_local = 0;
    return d;
  }
};

// Test 2: Recheck5 #9 (oom.cpp scenarios).
void test_post_record_retain_oom(const char* pack_path) {
  // 2A: Pre-reserved stream + zero-alloc pin_fn (matches real VulkanAllocator)
  //     succeeds with ZERO heap allocations even under immediate OOM!
  {
    MiniHarness h(pack_path);
    auto src = h.make_buf(1001u, 4096u, 3.0f);
    auto dst = h.make_buf(1002u, 4096u, 0.0f);
    MlxAgxElemwiseDesc d{};
    d.count = 64;
    d.dtype = MLX_AGX_DTYPE_F32;
    d.op = MLX_AGX_ELEM_ADD;
    d.a = src;
    d.b = src;
    d.out = dst;

    StreamPinTracker<uint64_t> tracker;
    int pin_counts[2] = {0, 0};
    auto pin_fn = [&](const uint64_t* bs, size_t n) {
      for (size_t i = 0; i < n; ++i) {
        if (bs[i] == 1001u) ++pin_counts[0];
        if (bs[i] == 1002u) ++pin_counts[1];
      }
    };
    auto unpin_fn = [&](const uint64_t* bs, size_t n) {
      for (size_t i = 0; i < n; ++i) {
        if (bs[i] == 1001u) --pin_counts[0];
        if (bs[i] == 1002u) --pin_counts[1];
      }
    };

    const uint64_t cands[2] = {1001u, 1002u};
    {
      auto slk = tracker.lock_stream(1u);
      tracker.reserve_for_retain(1u, 2u);
      check(h.bridge->try_eval_elemwise(1u, d) == 1, "2A record");
      // Fail the VERY NEXT heap allocation: retain() must STILL succeed and pin!
      g_fail_alloc.store(0);
      tracker.retain(1u, cands, 2u, pin_fn, unpin_fn);
      g_fail_alloc.store(-1);
    }
    check(pin_counts[0] == 1 && pin_counts[1] == 1, "2A buffers pinned under OOM");
    if (pin_counts[0] == 0) {
      *static_cast<float*>(src.cpu_ptr) = 9.0f;
    }
    check(tracker.sync_and_release_stream(
              1u,
              [&](uint64_t sid) { return h.bridge->synchronize_stream(sid); },
              unpin_fn) == 0,
          "2A sync");
    check(*static_cast<float*>(dst.cpu_ptr) == 6.0f, "2A result == 6");
    check(pin_counts[0] == 0 && pin_counts[1] == 0, "2A pins released after sync");
  }

  // 2B: Unreserved retain() OOM AFTER pin_fn: buffers stay pinned (never UAF!).
  {
    MiniHarness h(pack_path);
    auto src = h.make_buf(2001u, 4096u, 3.0f);
    auto dst = h.make_buf(2002u, 4096u, 0.0f);
    MlxAgxElemwiseDesc d{};
    d.count = 64;
    d.dtype = MLX_AGX_DTYPE_F32;
    d.op = MLX_AGX_ELEM_ADD;
    d.a = src;
    d.b = src;
    d.out = dst;

    StreamPinTracker<uint64_t> tracker;
    int pin_counts[2] = {0, 0};
    auto pin_fn = [&](const uint64_t* bs, size_t n) {
      for (size_t i = 0; i < n; ++i) {
        if (bs[i] == 2001u) ++pin_counts[0];
        if (bs[i] == 2002u) ++pin_counts[1];
      }
    };
    auto unpin_fn = [&](const uint64_t* bs, size_t n) {
      for (size_t i = 0; i < n; ++i) {
        if (bs[i] == 2001u) --pin_counts[0];
        if (bs[i] == 2002u) --pin_counts[1];
      }
    };

    const uint64_t cands[2] = {2001u, 2002u};
    bool threw = false;
    {
      auto slk = tracker.lock_stream(1u);
      check(h.bridge->try_eval_elemwise(1u, d) == 1, "2B record");
      // No reserve_for_retain: streams_[1] will throw bad_alloc AFTER pin_fn!
      g_fail_alloc.store(0);
      try {
        tracker.retain(1u, cands, 2u, pin_fn, unpin_fn);
      } catch (const std::bad_alloc&) {
        threw = true;
      }
      g_fail_alloc.store(-1);
    }
    check(threw, "2B unreserved streams_[1] threw bad_alloc");
    check(pin_counts[0] == 1 && pin_counts[1] == 1, "2B buffers stay pinned on publish OOM");
    if (pin_counts[0] == 0) {
      *static_cast<float*>(src.cpu_ptr) = 9.0f;
    }
    check(h.bridge->synchronize_stream(1u) == 0, "2B sync");
    check(*static_cast<float*>(dst.cpu_ptr) == 6.0f, "2B result == 6");
  }

  // 2C: DMA mode leaves a real unsubmitted add reading the caller's bytes.
  // Model allocator reuse by overwriting them when the last data owner dies.
  for (int mode = 0; mode < 3; ++mode) {
    MiniHarness h(pack_path, true);
    auto src = h.make_buf(1, 16384, 3.0f);
    auto dst = h.make_buf(2, 16384, 0.0f);
    MlxAgxElemwiseDesc d{};
    d.count = 64;
    d.dtype = MLX_AGX_DTYPE_F32;
    d.op = MLX_AGX_ELEM_ADD;
    d.a = d.b = src;
    d.out = dst;
    struct Owner {
      std::shared_ptr<void> data;
      const auto& data_shared_ptr() const { return data; }
    };
    using mlx::core::omarchy::agx_bridge::EmergencyQuarantine;
    EmergencyQuarantine emergency;
    std::atomic<bool> faulted{false};
    Owner a{{src.cpu_ptr, [](void* p) { *static_cast<float*>(p) = 9.0f; }}};
    Owner b{{dst.cpu_ptr, [](void*) {}}};
    const Owner* owners[] = {&a, nullptr, &b};
    std::weak_ptr<void> output = b.data;
    StreamPinTracker<uint64_t> tracker;
    auto slk = tracker.lock_stream(1);
    tracker.reserve_for_retain(1, 2);
    check(h.bridge->try_eval_elemwise(1, d) == 1, "2C record");
    check(*static_cast<float*>(dst.cpu_ptr) == 0, "2C work still pending");
    const uint64_t ids[] = {1, 2};
    std::unordered_map<uint64_t, int> pins;
    auto pin = [&](const uint64_t* bs, size_t n) {
      for (size_t i = 0; i < n; ++i) ++pins[bs[i]];
    };
    bool threw = false, sync_oom = false;
    std::exception_ptr pin_error;
    g_fail_alloc.store(0);
    try {
      try {
        tracker.retain(1, ids, 2, pin, [](auto*, size_t) {});
      } catch (...) {
        pin_error = std::current_exception();
        emergency.drain_or_quarantine(faulted, owners, [&] {
          check(faulted.load(), "2C fault latched before emergency sync");
          if (mode != 0) g_fail_alloc.store(0);
          if (mode == 1) return -1; // quarantine must need no heap
          // In mode 2 the next allocation is the span in the real flush.
          try {
            return h.bridge->synchronize_stream(1);
          } catch (const std::bad_alloc&) {
            sync_oom = true;
            g_fail_alloc.store(0);
            throw;
          }
        });
        throw;
      }
    } catch (const std::bad_alloc&) {
      threw = std::current_exception() == pin_error;
    }
    check(mode == 0 || g_fail_alloc.load() == 0, "2C no allocation for quarantine");
    g_fail_alloc.store(-1);
    a.data.reset();
    b.data.reset();
    check(h.bridge->synchronize_stream(1) == 0, "2C direct retry");
    const auto result = *static_cast<float*>(dst.cpu_ptr);
    std::printf("2C mode=%d sync_oom=%d result=%g\n", mode, sync_oom, result);
    check(result == 6.0f, "2C result == 6 (not 18)");
    check(output.expired() == (mode == 0), "2C quarantine output iff drain unconfirmed");
    check(threw && sync_oom == (mode == 2), "2C preserve original pin exception");
  }

  // 2D: Pre-record reserve_for_retain OOM aborts BEFORE recording any GPU work.
  {
    MiniHarness h(pack_path);
    auto src = h.make_buf(4001u, 4096u, 3.0f);
    auto dst = h.make_buf(4002u, 4096u, 0.0f);
    MlxAgxElemwiseDesc d{};
    d.count = 64;
    d.dtype = MLX_AGX_DTYPE_F32;
    d.op = MLX_AGX_ELEM_ADD;
    d.a = src;
    d.b = src;
    d.out = dst;

    StreamPinTracker<uint64_t> tracker;
    bool threw = false;
    bool recorded = false;
    {
      auto slk = tracker.lock_stream(1u);
      g_fail_alloc.store(0);
      try {
        tracker.reserve_for_retain(1u, 2u);
        recorded = (h.bridge->try_eval_elemwise(1u, d) == 1);
      } catch (const std::bad_alloc&) {
        threw = true;
      }
      g_fail_alloc.store(-1);
    }
    check(threw && !recorded, "2D OOM in reserve_for_retain aborts before recording");
    check(*static_cast<float*>(dst.cpu_ptr) == 0.0f, "2D dst untouched");
  }
}

} // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "Usage: %s <pack.bin>\n", argv[0]);
    return 2;
  }
  test_claims_oom_and_isolation();
  test_post_record_retain_oom(argv[1]);
  std::printf("test_pin_oom: PASS (claims OOM/isolation + retain OOM safety)\n");
  return 0;
}
