// SPDX-License-Identifier: MIT
// Exercise the real hook without a Vulkan device or MLX library. Only the
// functions reached below are linked (see check_overlay_compile.py).
#include "mlx/backend/omarchy/agx_bridge_hook.cpp"

#include <cassert>
#include <latch>
#include <stdexcept>
#include <thread>
#include <vector>

namespace mlx::core {
namespace allocator {
Allocator& allocator() { std::abort(); }
} // namespace allocator
array::ArrayDesc::ArrayDesc(
    Shape shape,
    Dtype dtype,
    std::shared_ptr<Primitive> primitive,
    std::vector<array> inputs)
    : shape(std::move(shape)),
      dtype(dtype),
      primitive(std::move(primitive)),
      inputs(std::move(inputs)) {
  size = 1;
  for (auto d : this->shape) size *= static_cast<size_t>(d);
}
array::ArrayDesc::~ArrayDesc() = default;
array::array(
    Shape shape,
    Dtype dtype,
    std::shared_ptr<Primitive> primitive,
    std::vector<array> inputs)
    : array_desc_(std::make_shared<ArrayDesc>(
          std::move(shape), dtype, std::move(primitive), std::move(inputs))) {}
array::array(allocator::Buffer b, Shape shape, Dtype dtype, Deleter d)
    : array_desc_(std::make_shared<ArrayDesc>(
          std::move(shape), dtype, nullptr, std::vector<array>{})) {
  if (b.ptr() != nullptr) {
    set_data(b, std::move(d));
  }
}
void array::release(std::shared_ptr<ArrayDesc>) {}
void array::copy_shared_buffer(const array&) { std::abort(); }
void array::set_data(allocator::Buffer b, Deleter d) {
  array_desc_->data = std::make_shared<Data>(b, std::move(d));
  array_desc_->data_size = array_desc_->size;
  array_desc_->offset = 0;
}
namespace distributed {
int Group::rank() const { std::abort(); }
int Group::size() const { std::abort(); }
} // namespace distributed
} // namespace mlx::core

// Unreachable RTTI placeholders referenced by try_eval_primitive's dynamic_cast
// chains; never dereferenced because check_clear_faulted throws (or !call
// returns false) before arr.has_primitive() is ever touched.
#define MLX_HOOK_TEST_TI_STUB(sym)                                            \
  __asm__(".section .rodata\n.globl " #sym "\n.balign 8\n" #sym               \
          ":\n.zero 24\n.previous\n")
MLX_HOOK_TEST_TI_STUB(_ZTIN3mlx4core3AddE);
MLX_HOOK_TEST_TI_STUB(_ZTIN3mlx4core12ArgPartitionE);
MLX_HOOK_TEST_TI_STUB(_ZTIN3mlx4core6AsTypeE);
MLX_HOOK_TEST_TI_STUB(_ZTIN3mlx4core11ConcatenateE);
MLX_HOOK_TEST_TI_STUB(_ZTIN3mlx4core10ContiguousE);
MLX_HOOK_TEST_TI_STUB(_ZTIN3mlx4core11ConvolutionE);
MLX_HOOK_TEST_TI_STUB(_ZTIN3mlx4core11distributed9AllGatherE);
MLX_HOOK_TEST_TI_STUB(_ZTIN3mlx4core11distributed9AllReduceE);
MLX_HOOK_TEST_TI_STUB(_ZTIN3mlx4core6DivideE);
MLX_HOOK_TEST_TI_STUB(_ZTIN3mlx4core4fast16GatedDeltaUpdateE);
MLX_HOOK_TEST_TI_STUB(_ZTIN3mlx4core4fast13GdnConvUpdateE);
MLX_HOOK_TEST_TI_STUB(_ZTIN3mlx4core4fast18GdnConvDeltaUpdateE);
MLX_HOOK_TEST_TI_STUB(_ZTIN3mlx4core4fast7RMSNormE);
MLX_HOOK_TEST_TI_STUB(_ZTIN3mlx4core4fast12RMSNormGatedE);
MLX_HOOK_TEST_TI_STUB(_ZTIN3mlx4core4fast13RMSNormScaledE);
MLX_HOOK_TEST_TI_STUB(_ZTIN3mlx4core4fast4RoPEE);
MLX_HOOK_TEST_TI_STUB(_ZTIN3mlx4core4fast25ScaledDotProductAttentionE);
MLX_HOOK_TEST_TI_STUB(_ZTIN3mlx4core10GatherAxisE);
MLX_HOOK_TEST_TI_STUB(_ZTIN3mlx4core9GatherQMME);
MLX_HOOK_TEST_TI_STUB(_ZTIN3mlx4core8MultiplyE);
MLX_HOOK_TEST_TI_STUB(_ZTIN3mlx4core9PrimitiveE);
MLX_HOOK_TEST_TI_STUB(_ZTIN3mlx4core15QuantizedMatmulE);
MLX_HOOK_TEST_TI_STUB(_ZTIN3mlx4core6ReduceE);
MLX_HOOK_TEST_TI_STUB(_ZTIN3mlx4core7ReshapeE);
MLX_HOOK_TEST_TI_STUB(_ZTIN3mlx4core7SigmoidE);
MLX_HOOK_TEST_TI_STUB(_ZTIN3mlx4core11SliceUpdateE);
MLX_HOOK_TEST_TI_STUB(_ZTIN3mlx4core7SoftmaxE);
#undef MLX_HOOK_TEST_TI_STUB

namespace mlx::core::omarchy {
vk::DeviceTable& vk::device_table() { std::abort(); }
VulkanAllocator& allocator() { std::abort(); }
BufferStampSnapshot VulkanAllocator::buffer_stamp_snapshot(const VulkanBuffer*) const { std::abort(); }
void VulkanAllocator::agx_unpin_buffers(std::span<const VkBuffer>) { std::abort(); }
void VulkanAllocator::agx_pin_buffers(std::span<const VkBuffer>) { std::abort(); }
void VulkanAllocator::agx_mark_written_buffers(std::span<const VkBuffer>) { std::abort(); }
void VulkanAllocator::agx_clear_write_pending_buffers(std::span<const VkBuffer>) { std::abort(); }
void VulkanAllocator::mark_dmabuf_exported(VkBuffer) { std::abort(); }
size_t VulkanAllocator::exported_dmabuf_count() const { std::abort(); }
CommandEncoder& get_command_encoder(Stream) { std::abort(); }
void CommandEncoder::synchronize(const char*) { std::abort(); }
uint64_t CompletionDispatcher::drained_value() { std::abort(); }
Device& device(uint32_t) { std::abort(); }
KvDirectWindow* find_rope_kv_redirect(const array&) { return nullptr; }
GdnInProjBaPlan* find_gdn_inproj_ba_fold(const array&) { return nullptr; }
std::optional<array> peek_unit_weight(const array&) { return std::nullopt; }
} // namespace mlx::core::omarchy

struct MlxAgxBridgeContext {
  std::latch entered;
  std::latch release{1};
  std::atomic<int> destroyed{0};
  std::atomic<int> sync_rc{0};
  std::atomic<int> sync_calls{0};
  explicit MlxAgxBridgeContext(ptrdiff_t n = 2) : entered(n) {}
};

template <typename Fn>
static void require_fault_throw(const char* name, Fn&& fn) {
  try {
    fn();
  } catch (const std::runtime_error&) {
    return;
  }
  std::fprintf(stderr, "FAIL: %s returned instead of throwing on latched fault\n", name);
  std::abort();
}

static void check_all_entry_points_throw(const mlx::core::Stream& s) {
  namespace hook = mlx::core::omarchy::agx_bridge;
  using namespace mlx::core;
  array dummy_arr(allocator::Buffer{nullptr}, Shape{}, float32);
  std::vector<array> empty;
  require_fault_throw("try_eval_primitive", [&] {
    (void)hook::try_eval_primitive(dummy_arr, s);
  });
  require_fault_throw("try_eval_compiled_swiglu", [&] {
    (void)hook::try_eval_compiled_swiglu(empty, empty, empty, empty, empty, s);
  });
  require_fault_throw("before_vulkan_op_force", [&] {
    hook::before_vulkan_op_force("op", s);
  });
  require_fault_throw("finalize_stream", [&] {
    hook::finalize_stream(s);
  });
  require_fault_throw("synchronize_stream", [&] {
    hook::synchronize_stream(s);
  });
}

int main() {
  namespace hook = mlx::core::omarchy::agx_bridge;
  using namespace mlx::core;
  setenv("MLX_AGX", "1", 1);
  setenv("MLX_AGX_LAYER_OPS", "1", 1);
  unsetenv("MLX_AGX_STATS");
  unsetenv("MLX_AGX_FALLBACK_PROFILE");
  MlxAgxBridgeContext ctx(2);
  MlxAgxBridgeV1 api{};
  api.destroy = [](auto* c) { ++c->destroyed; };
  api.finalize_stream = [](auto* c, uint64_t) {
    c->entered.count_down();
    c->release.wait();
    return 0;
  };
  api.on_buffer_destroy = [](auto* c, uint64_t) {
    c->entered.count_down();
    c->release.wait();
  };

  auto& rt = hook::runtime();
  const Stream s(1, Device::gpu);
  const auto buf = reinterpret_cast<VkBuffer>(1);
  hook::on_destroy_buffer(buf); // cold
  rt.api = &api;
  rt.ctx = &ctx;
  rt.calls.store(hook::BridgeRuntime::kOpen, std::memory_order_release);
  assert(hook::active());

  std::thread caller([&] { hook::finalize_stream(s); });
  std::thread callback([&] { hook::on_destroy_buffer(buf); });
  ctx.entered.wait();
  std::thread closer(hook::shutdown);
  while (hook::active()) std::this_thread::yield();
  // Admission has stopped. Both previous API calls must still be alive.
  assert(ctx.destroyed == 0);
  hook::finalize_stream(s); // must return without entering the paused API
  ctx.release.count_down();
  caller.join();
  callback.join();
  closer.join();
  assert(ctx.destroyed == 1);
  hook::on_destroy_buffer(buf);
  hook::finalize_stream(s);
  hook::shutdown();
  assert(ctx.destroyed == 1);

  // Sticky-fault ordering regression: once clear_faulted is latched, every
  // entry point (including try_eval_compiled_swiglu's early shape return) must
  // throw — while open, while admission is closed with a call in flight, and
  // after shutdown has finished.
  MlxAgxBridgeContext ctx2(1);
  rt.api = &api;
  rt.ctx = &ctx2;
  rt.calls.store(hook::BridgeRuntime::kOpen, std::memory_order_release);
  assert(hook::active());

  std::thread inflight([&] { hook::finalize_stream(s); });
  ctx2.entered.wait();
  rt.clear_faulted.store(true, std::memory_order_release);

  // 1) Open with fault latched (exercises early shape return in swiglu too).
  check_all_entry_points_throw(s);

  // 2) Admission closed while inflight call is still running (calls == 1).
  std::thread closer2(hook::shutdown);
  while (hook::active()) std::this_thread::yield();
  assert(ctx2.destroyed == 0);
  check_all_entry_points_throw(s);

  // 3) After shutdown has finished (calls == 0).
  ctx2.release.count_down();
  inflight.join();
  closer2.join();
  assert(ctx2.destroyed == 1);
  check_all_entry_points_throw(s);

  // Medium 5 regression: failed partial dispatch (mid-op partial record +
  // budget flush followed by slice failure rc < 0 OR thrown exception) must
  // latch clear_faulted and run emergency_drain_or_quarantine:
  //   - when drain fails (synchronize_stream returns -1), EmergencyQuarantine
  //     retains every operand's data_shared_ptr() (use_count() >= 2 and stays
  //     alive after unwinding);
  //   - when drain succeeds (synchronize_stream returns 0), clear_faulted is
  //     latched and operands are NOT permanently retained.
  {
    MlxAgxBridgeContext ctx3(1);
    MlxAgxBridgeV1 api3{};
    api3.destroy = [](auto* c) { ++c->destroyed; };
    api3.synchronize_stream = [](auto* c, uint64_t) {
      c->sync_calls.fetch_add(1, std::memory_order_acq_rel);
      return c->sync_rc.load(std::memory_order_acquire);
    };
    rt.api = &api3;
    rt.ctx = &ctx3;
    rt.calls.store(hook::BridgeRuntime::kOpen, std::memory_order_release);

    auto make_owned_arr = [](uintptr_t tag) {
      return array(
          allocator::Buffer{reinterpret_cast<void*>(tag)},
          Shape{4},
          float32,
          [](allocator::Buffer) {});
    };

    // (a) Partial record + budget flush -> rc < 0 + FAILED drain (-1):
    //     clear_faulted == true AND every operand quarantined (use_count >= 2).
    rt.clear_faulted.store(false, std::memory_order_release);
    ctx3.sync_rc.store(-1, std::memory_order_release);
    ctx3.sync_calls.store(0, std::memory_order_release);
    std::weak_ptr<void> w_in0, w_in1, w_out;
    {
      array in0 = make_owned_arr(0x1001);
      array in1 = make_owned_arr(0x1002);
      array out = make_owned_arr(0x1003);
      w_in0 = in0.data_shared_ptr();
      w_in1 = in1.data_shared_ptr();
      w_out = out.data_shared_ptr();
      assert(in0.data_shared_ptr().use_count() == 1);
      assert(in1.data_shared_ptr().use_count() == 1);
      assert(out.data_shared_ptr().use_count() == 1);
      bool threw = false;
      try {
        (void)hook::eval_and_retain(
            rt,
            /*sid=*/1u,
            {&in0, &in1, &out},
            {&out},
            "[mlx-agx] Concatenate AGX execution failed",
            [] { return -1; });
      } catch (const std::runtime_error&) {
        threw = true;
      }
      assert(threw);
      assert(rt.clear_faulted.load(std::memory_order_acquire) == true);
      assert(ctx3.sync_calls.load(std::memory_order_acquire) == 1);
      assert(in0.data_shared_ptr().use_count() >= 2);
      assert(in1.data_shared_ptr().use_count() >= 2);
      assert(out.data_shared_ptr().use_count() >= 2);
    }
    // After unwinding all caller arrays, EmergencyQuarantine keeps Data alive.
    assert(!w_in0.expired());
    assert(!w_in1.expired());
    assert(!w_out.expired());

    // (b) Partial record + budget flush -> THROWN exception + FAILED drain (-1):
    //     clear_faulted == true AND every operand quarantined (use_count >= 2).
    rt.clear_faulted.store(false, std::memory_order_release);
    ctx3.sync_rc.store(-1, std::memory_order_release);
    ctx3.sync_calls.store(0, std::memory_order_release);
    std::weak_ptr<void> wt_in0, wt_out;
    {
      array in0 = make_owned_arr(0x2001);
      array out = make_owned_arr(0x2002);
      wt_in0 = in0.data_shared_ptr();
      wt_out = out.data_shared_ptr();
      bool threw = false;
      try {
        (void)hook::eval_and_retain(
            rt,
            /*sid=*/2u,
            {&in0, &out},
            {&out},
            "[mlx-agx] SDPA decode AGX execution failed",
            []() -> int { throw std::runtime_error("mid-op budget flush threw"); });
      } catch (const std::runtime_error&) {
        threw = true;
      }
      assert(threw);
      assert(rt.clear_faulted.load(std::memory_order_acquire) == true);
      assert(ctx3.sync_calls.load(std::memory_order_acquire) == 1);
      assert(in0.data_shared_ptr().use_count() >= 2);
      assert(out.data_shared_ptr().use_count() >= 2);
    }
    assert(!wt_in0.expired());
    assert(!wt_out.expired());

    // (c) Partial failure (both rc < 0 and thrown exception) when drain SUCCEEDS
    //     (synchronize_stream == 0): clear_faulted == true AND operands NOT retained.
    for (int mode = 0; mode < 2; ++mode) {
      rt.clear_faulted.store(false, std::memory_order_release);
      ctx3.sync_rc.store(0, std::memory_order_release);
      ctx3.sync_calls.store(0, std::memory_order_release);
      std::weak_ptr<void> wok_in0, wok_out;
      {
        array in0 = make_owned_arr(0x3001);
        array out = make_owned_arr(0x3002);
        wok_in0 = in0.data_shared_ptr();
        wok_out = out.data_shared_ptr();
        bool threw = false;
        try {
          (void)hook::eval_and_retain(
              rt,
              /*sid=*/3u,
              {&in0, &out},
              {&out},
              "[mlx-agx] GatedDeltaUpdate AGX execution failed",
              [mode]() -> int {
                if (mode == 0) return -1;
                throw std::runtime_error("mid-op exception");
              });
        } catch (const std::runtime_error&) {
          threw = true;
        }
        assert(threw);
        assert(rt.clear_faulted.load(std::memory_order_acquire) == true);
        assert(ctx3.sync_calls.load(std::memory_order_acquire) == 1);
        assert(in0.data_shared_ptr().use_count() == 1);
        assert(out.data_shared_ptr().use_count() == 1);
      }
      assert(wok_in0.expired());
      assert(wok_out.expired());
    }

    rt.calls.store(0u, std::memory_order_release);
    rt.api = nullptr;
    rt.ctx = nullptr;
    std::printf("[PASS] test_hook: shutdown, sticky-fault, and failed-partial-dispatch emergency quarantine\n");
  }
}
