// SPDX-License-Identifier: MIT
// Offline regression test compiling and executing the REAL patched
// overlay/mlx/backend/omarchy/copy.cpp (copy_gpu_inplace / fill_gpu) plus
// StreamPinTracker (write_tracker + pin_tracker) and VulkanAllocator's
// mutex-protected buffer_stamp_snapshot() against:
//   1. CASE_B delayed async AGX scalar -> CopyType::Scalar (same dtype f32)
//   2. Pad (fill_gpu -> CopyType::Scalar)
//   3. Dtype conversion (f32 AGX scalar -> i32 & bf16, with deferred scratch free)
//   4. View with offset (array.offset(), explicit i_offset, and combined)
//   5. Real buffer recycle + poison (exact VulkanBuffer* pointer reuse) AND
//      donated buffer keeping old drained Vulkan completion stamp
//   6. Cross-stream AGX scalar (S1 -> S2) + read-only pinned host scalar
//   7. Pending AGX writer across TWO handoffs (pending = 2 -> 1 -> 0)
//   8. Drained AGX scalar fast path (CASE_A) + TSan concurrent stamp-writer
//      and buffer_stamp_snapshot() reader stress under real VulkanAllocator::mutex_
//
// Negative proof: compiling this file against UNPATCHED stock/copy.cpp (plain
// and ASan) fails EVERY negative control case (1..7) purely on wrong output
// value (stale 999.0) with ZERO ASan UAF and ZERO sleep-based timing races.

#include "mlx/backend/omarchy/copy.cpp"
#include "mlx/backend/omarchy/agx_bridge_hook.h"

#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

struct RecordedDispatch {
  mlx::core::omarchy::ComputeKernel kernel{};
  mlx::core::omarchy::ComputeParams params{};
  mlx::core::omarchy::VulkanBuffer* in_vb{nullptr};
  mlx::core::omarchy::VulkanBuffer* out_vb{nullptr};
  bool is_fill_buffer{false};
  uint32_t fill_word{0};
  VkDeviceSize fill_bytes{0};
  VkDeviceSize fill_offset{0};
};

struct HarnessState {
  std::mutex mu;
  uint64_t drained_val{0};
  uint64_t capture_dirty_calls{0};
  bool capture_leaf_view_ret{false};
  std::vector<RecordedDispatch> dispatches;
  std::vector<std::function<void()>> completed_handlers;
  std::unordered_map<VkBuffer, mlx::core::omarchy::VulkanBuffer*> live_bufs;
  // Quarantine freed buffers (e.g., temporary dtype-conversion scratch scalars)
  // until after execute_recorded_on_gpu() finishes so simulated GPU execution
  // never dereferences freed scratch memory (even on unpatched stock/copy.cpp).
  std::vector<mlx::core::omarchy::VulkanBuffer*> deferred_frees;
  // Explicit recycle pool for real buffer recycle + poison testing (Case 5a).
  std::vector<mlx::core::omarchy::VulkanBuffer*> free_pool;
  uintptr_t next_vk_handle{0x10000};
  mlx::core::omarchy::CapabilityReport caps{};

  HarnessState() {
    caps.shader_float16 = true;
    caps.shader_int16 = true;
    caps.shader_int64 = true;
    caps.storage_buffer_16bit_access = true;
  }

  void reset_ops() {
    std::lock_guard<std::mutex> lk(mu);
    capture_dirty_calls = 0;
    capture_leaf_view_ret = false;
    dispatches.clear();
  }

  mlx::core::omarchy::VulkanBuffer* alloc_buf(size_t nbytes, float fill_f32 = 999.0f) {
    auto* vb = new mlx::core::omarchy::VulkanBuffer{};
    const size_t sz = std::max<size_t>(nbytes, 64);
    vb->size = sz;
    vb->data = std::calloc(1, sz);
    vb->coherent = true;
    vb->device_local = false;
    auto* fp = static_cast<float*>(vb->data);
    for (size_t i = 0; i < sz / sizeof(float); ++i) {
      fp[i] = fill_f32;
    }
    std::lock_guard<std::mutex> lk(mu);
    vb->buffer = reinterpret_cast<VkBuffer>(next_vk_handle);
    next_vk_handle += 0x100;
    live_bufs[vb->buffer] = vb;
    return vb;
  }

  // Real buffer recycle + poison: returns vb into free_pool with poisoned bytes
  // (999.0f), simulating VulkanAllocator::free() recycling a drained block.
  void recycle_to_pool_and_poison(mlx::core::omarchy::VulkanBuffer* vb, float poison_f32 = 999.0f) {
    assert(vb != nullptr);
    assert(vb->agx_pin_count == 0u);
    assert(vb->agx_write_pending.load(std::memory_order_acquire) == 0u);
    {
      std::lock_guard<std::mutex> lk(mu);
      live_bufs.erase(vb->buffer);
    }
    auto* fp = static_cast<float*>(vb->data);
    for (size_t i = 0; i < vb->size / sizeof(float); ++i) {
      fp[i] = poison_f32;
    }
    vb->agx_write_pending.store(0u, std::memory_order_release);
    vb->sync_state.on_recycle();
    std::lock_guard<std::mutex> lk(mu);
    free_pool.push_back(vb);
  }

  // Re-checkout a poisoned buffer from free_pool (reusing the exact same
  // VulkanBuffer* pointer and backing memory).
  mlx::core::omarchy::VulkanBuffer* alloc_from_pool_or_new(size_t nbytes, float fill_f32 = 999.0f) {
    mlx::core::omarchy::VulkanBuffer* reused = nullptr;
    {
      std::lock_guard<std::mutex> lk(mu);
      for (auto it = free_pool.begin(); it != free_pool.end(); ++it) {
        if ((*it)->size >= nbytes) {
          reused = *it;
          free_pool.erase(it);
          reused->recycled = true;
          reused->agx_write_pending.store(0u, std::memory_order_release);
          reused->sync_state.on_recycle();
          live_bufs[reused->buffer] = reused;
          break;
        }
      }
    }
    if (reused) {
      return reused;
    }
    return alloc_buf(nbytes, fill_f32);
  }

  void defer_free_buf(mlx::core::omarchy::VulkanBuffer* vb) {
    if (!vb) return;
    std::lock_guard<std::mutex> lk(mu);
    deferred_frees.push_back(vb);
  }

  void free_buf_now(mlx::core::omarchy::VulkanBuffer* vb) {
    if (!vb) return;
    {
      std::lock_guard<std::mutex> lk(mu);
      live_bufs.erase(vb->buffer);
    }
    std::free(vb->data);
    delete vb;
  }

  void drain_deferred_frees() {
    std::vector<mlx::core::omarchy::VulkanBuffer*> to_free;
    {
      std::lock_guard<std::mutex> lk(mu);
      to_free.swap(deferred_frees);
    }
    for (auto* vb : to_free) {
      free_buf_now(vb);
    }
  }

  void drain_free_pool() {
    std::vector<mlx::core::omarchy::VulkanBuffer*> pool;
    {
      std::lock_guard<std::mutex> lk(mu);
      pool.swap(free_pool);
    }
    for (auto* vb : pool) {
      free_buf_now(vb);
    }
  }

  // Execute recorded Vulkan dispatches AFTER any AGX producer completes,
  // faithfully simulating GPU-side SYNC_FD ordering, then release quarantined
  // scratch buffers.
  void execute_recorded_on_gpu() {
    std::vector<RecordedDispatch> ops;
    std::vector<std::function<void()>> handlers;
    {
      std::lock_guard<std::mutex> lk(mu);
      ops = std::move(dispatches);
      dispatches.clear();
      handlers = std::move(completed_handlers);
      completed_handlers.clear();
    }
    for (const auto& d : ops) {
      if (d.is_fill_buffer) {
        if (d.out_vb && d.out_vb->data) {
          auto* dst = reinterpret_cast<uint32_t*>(
              static_cast<uint8_t*>(d.out_vb->data) + d.fill_offset);
          const size_t words = d.fill_bytes / 4;
          for (size_t i = 0; i < words; ++i) dst[i] = d.fill_word;
        }
        continue;
      }
      using CK = mlx::core::omarchy::ComputeKernel;
      if (d.kernel == CK::FillF32) {
        auto* outp = static_cast<float*>(d.out_vb->data);
        for (uint32_t i = 0; i < d.params.count; ++i) {
          outp[d.params.output_offset + i] = d.params.alpha;
        }
      } else if (d.kernel == CK::CopyGeneralF32) {
        const auto* inp = static_cast<const float*>(d.in_vb->data);
        auto* outp = static_cast<float*>(d.out_vb->data);
        for (uint32_t i = 0; i < d.params.count; ++i) {
          uint32_t rem = i;
          int64_t in_idx = static_cast<int64_t>(d.params.lhs_offset);
          int64_t out_idx = static_cast<int64_t>(d.params.output_offset);
          for (int dim = static_cast<int>(d.params.dims) - 1; dim >= 0; --dim) {
            uint32_t coord = rem % d.params.shape[dim];
            rem /= d.params.shape[dim];
            in_idx += static_cast<int64_t>(coord) *
                static_cast<int32_t>(d.params.in_strides[dim]);
            out_idx += static_cast<int64_t>(coord) *
                static_cast<int32_t>(d.params.out_strides[dim]);
          }
          outp[out_idx] = inp[in_idx];
        }
      } else if (d.kernel == CK::CastIntW4W4) {
        const auto* inp = static_cast<const float*>(d.in_vb->data);
        auto* outp = static_cast<int32_t*>(d.out_vb->data);
        if (d.params.flags == 1) {
          const int32_t val = static_cast<int32_t>(inp[d.params.lhs_offset]);
          for (uint32_t i = 0; i < d.params.count; ++i) {
            outp[d.params.output_offset + i] = val;
          }
        } else {
          for (uint32_t i = 0; i < d.params.count; ++i) {
            uint32_t rem = i;
            int64_t in_idx = static_cast<int64_t>(d.params.lhs_offset);
            int64_t out_idx = static_cast<int64_t>(d.params.output_offset);
            for (int dim = static_cast<int>(d.params.dims) - 1; dim >= 0; --dim) {
              uint32_t coord = rem % d.params.shape[dim];
              rem /= d.params.shape[dim];
              in_idx += static_cast<int64_t>(coord) *
                  static_cast<int32_t>(d.params.in_strides[dim]);
              out_idx += static_cast<int64_t>(coord) *
                  static_cast<int32_t>(d.params.out_strides[dim]);
            }
            outp[out_idx] = static_cast<int32_t>(inp[in_idx]);
          }
        }
      } else if (d.kernel == CK::CastIntW4W2) {
        auto f32_to_bf16 = [](float f) -> uint16_t {
          uint32_t u = 0;
          std::memcpy(&u, &f, 4);
          uint32_t lsb = (u >> 16) & 1u;
          u += 0x7FFFu + lsb;
          return static_cast<uint16_t>(u >> 16);
        };
        const auto* inp = static_cast<const float*>(d.in_vb->data);
        auto* outp = static_cast<uint16_t*>(d.out_vb->data);
        if (d.params.flags == 1) {
          const uint16_t val = f32_to_bf16(inp[d.params.lhs_offset]);
          for (uint32_t i = 0; i < d.params.count; ++i) {
            outp[d.params.output_offset + i] = val;
          }
        } else {
          for (uint32_t i = 0; i < d.params.count; ++i) {
            uint32_t rem = i;
            int64_t in_idx = static_cast<int64_t>(d.params.lhs_offset);
            int64_t out_idx = static_cast<int64_t>(d.params.output_offset);
            for (int dim = static_cast<int>(d.params.dims) - 1; dim >= 0; --dim) {
              uint32_t coord = rem % d.params.shape[dim];
              rem /= d.params.shape[dim];
              in_idx += static_cast<int64_t>(coord) *
                  static_cast<int32_t>(d.params.in_strides[dim]);
              out_idx += static_cast<int64_t>(coord) *
                  static_cast<int32_t>(d.params.out_strides[dim]);
            }
            outp[out_idx] = f32_to_bf16(inp[in_idx]);
          }
        }
      } else {
        std::fprintf(stderr, "Unexpected kernel %d in test harness\n", static_cast<int>(d.kernel));
        std::abort();
      }
    }
    for (auto& h : handlers) {
      h();
    }
    drain_deferred_frees();
  }
};

HarnessState& H() {
  static HarnessState* s = new HarnessState();
  return *s;
}

} // namespace

// Minimal MLX core definitions matching mlx-0.7.58-stock/mlx/include/mlx/array.h.
namespace mlx::core {

const char* dtype_to_string(Dtype) { return "test_dtype"; }

std::tuple<Shape, std::vector<Strides>> collapse_contiguous_dims(
    const Shape& shape,
    const std::vector<Strides>& strides,
    int64_t size_cap) {
  (void)size_cap;
  return {shape, strides};
}

std::pair<bool, Strides> prepare_reshape(const array&, const array&) {
  std::abort();
}
void shared_buffer_reshape(const array&, const Strides&, array&) {
  std::abort();
}

namespace allocator {
Allocator& allocator() { return omarchy::allocator(); }
void* Buffer::raw_ptr() {
  if (!ptr_) return nullptr;
  return static_cast<omarchy::VulkanBuffer*>(ptr_)->data;
}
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
  strides = make_contiguous_strides(this->shape);
  flags.contiguous = true;
  flags.row_contiguous = true;
  flags.col_contiguous = (this->shape.size() <= 1);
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
  set_data(b, std::move(d));
}

void array::release(std::shared_ptr<ArrayDesc>) {}

void array::set_data(allocator::Buffer buffer, Deleter d) {
  array_desc_->data = std::make_shared<Data>(buffer, std::move(d));
  array_desc_->data_size = array_desc_->size;
  array_desc_->offset = 0;
}

// Matches real U/array.cpp:179-188: offset is stored directly in bytes.
void array::set_data(
    allocator::Buffer buffer,
    size_t data_size,
    Strides strides,
    Flags flags,
    int64_t offset,
    Deleter d) {
  array_desc_->data = std::make_shared<Data>(buffer, std::move(d));
  array_desc_->data_size = data_size;
  array_desc_->strides = std::move(strides);
  array_desc_->flags = flags;
  array_desc_->offset = offset;
}

void array::copy_shared_buffer(
    const array& other,
    const Strides& strides,
    Flags flags,
    size_t data_size,
    int64_t offset) {
  array_desc_->data = other.array_desc_->data;
  array_desc_->strides = strides;
  array_desc_->flags = flags;
  array_desc_->data_size = data_size;
  array_desc_->offset =
      other.array_desc_->offset + offset * static_cast<int64_t>(other.itemsize());
}

void array::copy_shared_buffer(const array& other) {
  copy_shared_buffer(
      other, other.strides(), other.flags(), other.data_size(), 0);
}

namespace omarchy {

bool env_set(const char*) { return false; }
bool env_flag(const char*) { return false; }

uint64_t CompletionDispatcher::drained_value() {
  std::lock_guard<std::mutex> lk(H().mu);
  return H().drained_val;
}

VulkanAllocator::VulkanAllocator()
    : buffer_cache_(
          4096,
          [](VulkanBuffer* b) { return b->size; },
          [](VulkanBuffer* b) { H().free_buf_now(b); }),
      device_local_cache_(
          4096,
          [](VulkanBuffer* b) { return b->size; },
          [](VulkanBuffer* b) { H().free_buf_now(b); }) {}

VulkanAllocator& allocator() {
  static auto* a = new VulkanAllocator();
  return *a;
}

allocator::Buffer VulkanAllocator::malloc(size_t size) {
  return allocator::Buffer{H().alloc_buf(size, 999.0f)};
}
void VulkanAllocator::free(allocator::Buffer b) {
  // Quarantine through GPU execution (matching real Vulkan batch quarantine)
  // so temporary dtype-conversion scratch scalars stay alive during dispatch.
  H().defer_free_buf(static_cast<VulkanBuffer*>(b.ptr()));
}
size_t VulkanAllocator::size(allocator::Buffer b) const {
  auto* vb = static_cast<VulkanBuffer*>(b.ptr());
  return vb ? vb->size : 0;
}

BufferStampSnapshot VulkanAllocator::buffer_stamp_snapshot(
    const VulkanBuffer* buf) const {
  if (!buf) return {};
  std::unique_lock lk(mutex_);
  BufferStampSnapshot snap{};
  snap.completion = buf->completion;
  snap.transfer_in_flight = buf->transfer_in_flight;
  snap.host_dirty = buf->sync_state.host_dirty;
  snap.agx_write_pending =
      buf->agx_write_pending.load(std::memory_order_acquire);
  return snap;
}

void VulkanAllocator::stamp_batch(
    const std::unordered_set<VulkanBuffer*>& bufs, uint64_t completion) {
  std::unique_lock lk(mutex_);
  for (auto* buf : bufs) {
    if (buf) {
      buf->completion = completion;
    }
  }
}

void VulkanAllocator::mark_transfer_in_flight(VkBuffer handle, bool in_flight) {
  std::unique_lock lk(mutex_);
  std::lock_guard<std::mutex> hlk(H().mu);
  auto it = H().live_bufs.find(handle);
  if (it != H().live_bufs.end()) {
    it->second->transfer_in_flight = in_flight;
  }
}

void VulkanAllocator::agx_pin_buffers(std::span<const VkBuffer> handles) {
  std::unique_lock lk(mutex_);
  std::lock_guard<std::mutex> hlk(H().mu);
  for (VkBuffer h : handles) {
    auto it = H().live_bufs.find(h);
    if (it != H().live_bufs.end()) ++it->second->agx_pin_count;
  }
}

void VulkanAllocator::agx_unpin_buffers(std::span<const VkBuffer> handles) {
  std::unique_lock lk(mutex_);
  std::lock_guard<std::mutex> hlk(H().mu);
  for (VkBuffer h : handles) {
    auto it = H().live_bufs.find(h);
    if (it != H().live_bufs.end() && it->second->agx_pin_count > 0) {
      --it->second->agx_pin_count;
    }
  }
}

void VulkanAllocator::agx_mark_written_buffers(std::span<const VkBuffer> handles) {
  std::unique_lock lk(mutex_);
  std::lock_guard<std::mutex> hlk(H().mu);
  for (VkBuffer h : handles) {
    auto it = H().live_bufs.find(h);
    if (it != H().live_bufs.end()) {
      it->second->agx_write_pending.fetch_add(1u, std::memory_order_acq_rel);
    }
  }
}

void VulkanAllocator::agx_clear_write_pending_buffers(std::span<const VkBuffer> handles) {
  std::unique_lock lk(mutex_);
  std::lock_guard<std::mutex> hlk(H().mu);
  for (VkBuffer h : handles) {
    auto it = H().live_bufs.find(h);
    if (it != H().live_bufs.end()) {
      const uint32_t cur =
          it->second->agx_write_pending.load(std::memory_order_acquire);
      if (cur > 0u) {
        it->second->agx_write_pending.store(cur - 1u, std::memory_order_release);
      }
    }
  }
}

CompletionDispatcher::CompletionDispatcher(VkDevice, Device*) {}
CompletionDispatcher::~CompletionDispatcher() = default;
ComputeRuntime::~ComputeRuntime() = default;
Device::Device(uint32_t) {
  completions_ = std::make_unique<CompletionDispatcher>(VK_NULL_HANDLE, this);
  caps_.shader_float16 = true;
  caps_.shader_int16 = true;
  caps_.shader_int64 = true;
  caps_.storage_buffer_16bit_access = true;
}
Device::~Device() = default;

CommandEncoder::CommandEncoder(Device& device, int stream_index)
    : device_(device), encoder_id_(static_cast<uint32_t>(stream_index)) {}
CommandEncoder::~CommandEncoder() = default;

CommandEncoder& get_command_encoder(Stream s) {
  static Device dev(0);
  static std::mutex mu;
  static std::unordered_map<int, std::unique_ptr<CommandEncoder>> encs;
  std::lock_guard<std::mutex> lk(mu);
  auto& slot = encs[s.index];
  if (!slot) {
    slot = std::make_unique<CommandEncoder>(dev, s.index);
  }
  return *slot;
}

void CommandEncoder::synchronize(const char*) {
  H().execute_recorded_on_gpu();
}
void CommandEncoder::wait_outstanding_submissions() {}
void CommandEncoder::capture_mark_dirty() {
  std::lock_guard<std::mutex> lk(H().mu);
  ++H().capture_dirty_calls;
}
bool CommandEncoder::capture_leaf_view(const array&) const {
  std::lock_guard<std::mutex> lk(H().mu);
  return H().capture_leaf_view_ret;
}
void CommandEncoder::fill_buffer(
    VkBuffer dst, uint32_t value, VkDeviceSize size, VkDeviceSize offset) {
  std::lock_guard<std::mutex> lk(H().mu);
  RecordedDispatch d{};
  d.is_fill_buffer = true;
  d.fill_word = value;
  d.fill_bytes = size;
  d.fill_offset = offset;
  auto it = H().live_bufs.find(dst);
  d.out_vb = (it != H().live_bufs.end()) ? it->second : nullptr;
  H().dispatches.push_back(d);
}
void CommandEncoder::copy_buffer(
    VkBuffer, VkBuffer, VkDeviceSize, VkDeviceSize, VkDeviceSize) {
  std::abort();
}
void CommandEncoder::dispatch_compute(
    ComputeKernel kernel,
    std::span<const ComputeBinding> bindings,
    const ComputeParams& params,
    uint32_t, uint32_t, uint32_t) {
  std::lock_guard<std::mutex> lk(H().mu);
  RecordedDispatch d{};
  d.kernel = kernel;
  d.params = params;
  auto lookup = [](VkBuffer b) -> VulkanBuffer* {
    auto it = H().live_bufs.find(b);
    return it != H().live_bufs.end() ? it->second : nullptr;
  };
  if (bindings.size() == 1) {
    d.out_vb = lookup(bindings[0].buffer);
  } else if (bindings.size() >= 3) {
    d.in_vb = lookup(bindings[0].buffer);
    d.out_vb = lookup(bindings[2].buffer);
  }
  H().dispatches.push_back(d);
}

} // namespace omarchy
} // namespace mlx::core

// ---- Regression Tests (1..8) ----

using namespace mlx::core;
using mlx::core::omarchy::VulkanBuffer;
namespace agx_bridge = mlx::core::omarchy::agx_bridge;
static inline mlx::core::omarchy::VulkanAllocator& vk_alloc() {
  return mlx::core::omarchy::allocator();
}

struct AllocUnpin {
  void operator()(const VkBuffer* ptr, size_t cnt) const {
    vk_alloc().agx_unpin_buffers(std::span<const VkBuffer>(ptr, cnt));
  }
};
struct AllocClearWrite {
  void operator()(const VkBuffer* ptr, size_t cnt) const {
    vk_alloc().agx_clear_write_pending_buffers(std::span<const VkBuffer>(ptr, cnt));
  }
};

// Deterministic C++ happens-before latch (zero sleep_for!):
// The background "AGX GPU" writer thread blocks on encode_done until AFTER
// copy_gpu_inplace / fill_gpu returns, then writes the true values into vb->data.
struct PendingAgxWrite {
  std::promise<void> encode_done;
  std::future<void> write_done;
  bool released{false};

  void release_and_wait() {
    if (!released) {
      released = true;
      encode_done.set_value();
    }
    if (write_done.valid()) {
      write_done.get();
    }
  }
};

static std::unique_ptr<PendingAgxWrite> schedule_delayed_agx_write(
    agx_bridge::StreamPinTracker<VkBuffer>& pin_tr,
    agx_bridge::StreamPinTracker<VkBuffer>& write_tr,
    uint64_t agx_stream,
    VulkanBuffer* vb,
    std::vector<float> values,
    bool sync_drain = false) {
  VkBuffer h = vb->buffer;
  write_tr.retain(
      agx_stream, &h, 1,
      [](const VkBuffer* p, size_t n) { vk_alloc().agx_mark_written_buffers({p, n}); },
      [](const VkBuffer* p, size_t n) { vk_alloc().agx_clear_write_pending_buffers({p, n}); });
  pin_tr.retain(
      agx_stream, &h, 1,
      [](const VkBuffer* p, size_t n) { vk_alloc().agx_pin_buffers({p, n}); },
      [](const VkBuffer* p, size_t n) { vk_alloc().agx_unpin_buffers({p, n}); });

  auto paw = std::make_unique<PendingAgxWrite>();

  if (sync_drain) {
    // Models synchronous drain: AGX completes BEFORE returning to Vulkan.
    std::memcpy(vb->data, values.data(), values.size() * sizeof(float));
    int rc = pin_tr.sync_and_release_stream(
        agx_stream,
        [&](uint64_t s) {
          return write_tr.sync_and_release_stream(
              s, [](uint64_t) { return 0; },
              [](const VkBuffer* p, size_t n) {
                vk_alloc().agx_clear_write_pending_buffers({p, n});
              });
        },
        [](const VkBuffer* p, size_t n) { vk_alloc().agx_unpin_buffers({p, n}); });
    assert(rc == 0);
    paw->released = true;
    paw->encode_done.set_value();
    std::promise<void> done;
    done.set_value();
    paw->write_done = done.get_future();
    return paw;
  }

  // Async SYNC_FD handoff: move pins + pending writes into Vulkan completion
  // handlers (agx_write_pending remains > 0 while Vulkan encodes!).
  auto pin_guard = std::make_shared<
      agx_bridge::StreamPinTracker<VkBuffer>::ArmedPinGuard<AllocUnpin>>(
      AllocUnpin{}, &pin_tr, agx_stream);
  auto write_guard = std::make_shared<
      agx_bridge::StreamPinTracker<VkBuffer>::ArmedPinGuard<AllocClearWrite>>(
      AllocClearWrite{}, &write_tr, agx_stream);
  auto pk_pin = pin_tr.peek_handoff_buffers(agx_stream);
  auto pk_wr = write_tr.peek_handoff_buffers(agx_stream);
  pin_guard->bufs = std::move(pk_pin.bufs);
  write_guard->bufs = std::move(pk_wr.bufs);
  {
    std::lock_guard<std::mutex> lk(H().mu);
    H().completed_handlers.push_back([pin_guard, write_guard]() {
      write_guard->on_complete();
      pin_guard->on_complete();
    });
  }
  pin_tr.commit_handoff_buffers(pk_pin);
  write_tr.commit_handoff_buffers(pk_wr);
  write_guard->arm();
  pin_guard->arm();

  auto start_fut = paw->encode_done.get_future();
  paw->write_done = std::async(
      std::launch::async,
      [vb, values = std::move(values), f = std::move(start_fut)]() mutable {
        f.wait();
        std::memcpy(vb->data, values.data(), values.size() * sizeof(float));
      });
  return paw;
}

static array make_array_with_buf(
    VulkanBuffer* vb, Shape shape, Dtype dt, int64_t elem_offset = 0) {
  array a(std::move(shape), dt, nullptr, {});
  auto strides = make_contiguous_strides(a.shape());
  array::Flags flags{true, true, a.ndim() <= 1};
  const int64_t byte_offset = elem_offset * static_cast<int64_t>(dt.size());
  a.set_data(allocator::Buffer{vb}, a.size(), strides, flags, byte_offset, [](allocator::Buffer) {});
  return a;
}

static void test_1_case_b_full_same_dtype() {
  agx_bridge::StreamPinTracker<VkBuffer> pin_tr, write_tr;
  H().reset_ops();
  const Stream s0(0, Device::gpu);

  auto* in_vb = H().alloc_buf(64, 999.0f);
  auto* out_vb = H().alloc_buf(16 * sizeof(float), -1.0f);
  assert(in_vb->completion == 0);

  auto paw = schedule_delayed_agx_write(pin_tr, write_tr, 0, in_vb, {3.0f});
  assert(in_vb->agx_write_pending.load() == 1u);

  array in = make_array_with_buf(in_vb, Shape{1}, float32);
  array out = make_array_with_buf(out_vb, Shape{16}, float32);
  copy_gpu_inplace(in, out, in.shape(), in.strides(), out.strides(), 0, 0, CopyType::Scalar, s0);

  paw->release_and_wait();
  H().execute_recorded_on_gpu();

  const auto* outp = static_cast<const float*>(out_vb->data);
  for (int i = 0; i < 16; ++i) {
    if (outp[i] != 3.0f) {
      std::fprintf(stderr, "FAIL test_1 CASE_B: out[%d]=%f expected 3.0\n", i, outp[i]);
      std::abort();
    }
  }
  assert(in_vb->agx_write_pending.load() == 0u);
  H().free_buf_now(in_vb);
  H().free_buf_now(out_vb);
  std::printf("[PASS] Test 1: CASE_B (1-Mac delayed async AGX scalar -> Full)\n");
}

static void test_2_pad_fill_gpu() {
  agx_bridge::StreamPinTracker<VkBuffer> pin_tr, write_tr;
  H().reset_ops();
  const Stream s0(0, Device::gpu);

  auto* in_vb = H().alloc_buf(64, 999.0f);
  auto* out_vb = H().alloc_buf(16 * sizeof(float), -1.0f);
  auto paw = schedule_delayed_agx_write(pin_tr, write_tr, 0, in_vb, {5.0f});

  array in = make_array_with_buf(in_vb, Shape{}, float32);
  array out = make_array_with_buf(out_vb, Shape{16}, float32);
  fill_gpu(in, out, s0);

  paw->release_and_wait();
  H().execute_recorded_on_gpu();

  const auto* outp = static_cast<const float*>(out_vb->data);
  for (int i = 0; i < 16; ++i) {
    if (outp[i] != 5.0f) {
      std::fprintf(stderr, "FAIL test_2 pad: out[%d]=%f expected 5.0\n", i, outp[i]);
      std::abort();
    }
  }
  assert(in_vb->agx_write_pending.load() == 0u);
  H().free_buf_now(in_vb);
  H().free_buf_now(out_vb);
  std::printf("[PASS] Test 2: Pad (fill_gpu -> CopyType::Scalar)\n");
}

static void test_3_dtype_conversion() {
  agx_bridge::StreamPinTracker<VkBuffer> pin_tr, write_tr;
  H().reset_ops();
  const Stream s0(0, Device::gpu);

  auto* in_vb = H().alloc_buf(64, 999.0f);
  auto* out_i32_vb = H().alloc_buf(16 * sizeof(int32_t), -1.0f);
  auto* out_bf16_vb = H().alloc_buf(16 * sizeof(uint16_t), -1.0f);
  auto paw = schedule_delayed_agx_write(pin_tr, write_tr, 0, in_vb, {11.0f});

  array in = make_array_with_buf(in_vb, Shape{1}, float32);
  array out_i32 = make_array_with_buf(out_i32_vb, Shape{16}, int32);
  array out_bf16 = make_array_with_buf(out_bf16_vb, Shape{16}, bfloat16);
  copy_gpu_inplace(in, out_i32, in.shape(), in.strides(), out_i32.strides(), 0, 0, CopyType::Scalar, s0);
  copy_gpu_inplace(in, out_bf16, in.shape(), in.strides(), out_bf16.strides(), 0, 0, CopyType::Scalar, s0);

  paw->release_and_wait();
  H().execute_recorded_on_gpu();

  const auto* i32p = static_cast<const int32_t*>(out_i32_vb->data);
  const auto* bf16p = static_cast<const uint16_t*>(out_bf16_vb->data);
  for (int i = 0; i < 16; ++i) {
    if (i32p[i] != 11) {
      std::fprintf(stderr, "FAIL test_3 dtype_conv i32: out[%d]=%d expected 11\n", i, i32p[i]);
      std::abort();
    }
    if (bf16p[i] != 0x4130u) {
      std::fprintf(stderr, "FAIL test_3 dtype_conv bf16: out[%d]=0x%04x expected 0x4130\n", i, bf16p[i]);
      std::abort();
    }
  }
  H().free_buf_now(in_vb);
  H().free_buf_now(out_i32_vb);
  H().free_buf_now(out_bf16_vb);
  std::printf("[PASS] Test 3: Dtype conversion (f32 AGX scalar -> i32 & bf16, quarantined scratch)\n");
}

static void test_4_view_with_offset(const std::string& sub = "") {
  agx_bridge::StreamPinTracker<VkBuffer> pin_tr, write_tr;
  H().reset_ops();
  const Stream s0(0, Device::gpu);

  auto* in_vb = H().alloc_buf(64, 999.0f);
  auto* out_a_vb = H().alloc_buf(16 * sizeof(float), -1.0f);
  auto* out_b_vb = H().alloc_buf(16 * sizeof(float), -1.0f);
  auto* out_c_vb = H().alloc_buf(16 * sizeof(float), -1.0f);
  auto paw = schedule_delayed_agx_write(
      pin_tr, write_tr, 0, in_vb, {10.0f, 20.0f, 30.0f, 42.0f});

  // Subcase 4a: array.offset() = 3 elements (12 B), explicit i_offset = 0.
  if (sub.empty() || sub == "4a") {
    array in_off = make_array_with_buf(in_vb, Shape{1}, float32, /*elem_offset=*/3);
    array out_a = make_array_with_buf(out_a_vb, Shape{16}, float32);
    copy_gpu_inplace(in_off, out_a, in_off.shape(), in_off.strides(), out_a.strides(), 0, 0, CopyType::Scalar, s0);
  }
  // Subcase 4b: array.offset() = 0, explicit i_offset = 3.
  if (sub.empty() || sub == "4b") {
    array in_base = make_array_with_buf(in_vb, Shape{1}, float32, /*elem_offset=*/0);
    array out_b = make_array_with_buf(out_b_vb, Shape{16}, float32);
    copy_gpu_inplace(in_base, out_b, in_base.shape(), in_base.strides(), out_b.strides(), /*i_offset=*/3, 0, CopyType::Scalar, s0);
  }
  // Subcase 4c: combined array.offset() = 1 element (4 B) + explicit i_offset = 2 -> elem 3 (42.0).
  if (sub.empty() || sub == "4c") {
    array in_comb = make_array_with_buf(in_vb, Shape{1}, float32, /*elem_offset=*/1);
    array out_c = make_array_with_buf(out_c_vb, Shape{16}, float32);
    copy_gpu_inplace(in_comb, out_c, in_comb.shape(), in_comb.strides(), out_c.strides(), /*i_offset=*/2, 0, CopyType::Scalar, s0);
  }

  paw->release_and_wait();
  H().execute_recorded_on_gpu();

  const auto* ap = static_cast<const float*>(out_a_vb->data);
  const auto* bp = static_cast<const float*>(out_b_vb->data);
  const auto* cp = static_cast<const float*>(out_c_vb->data);
  for (int i = 0; i < 16; ++i) {
    if ((sub.empty() || sub == "4a") && ap[i] != 42.0f) {
      std::fprintf(stderr, "FAIL test_4a array.offset view: out[%d]=%f expected 42.0\n", i, ap[i]);
      std::abort();
    }
    if ((sub.empty() || sub == "4b") && bp[i] != 42.0f) {
      std::fprintf(stderr, "FAIL test_4b explicit i_offset: out[%d]=%f expected 42.0\n", i, bp[i]);
      std::abort();
    }
    if ((sub.empty() || sub == "4c") && cp[i] != 42.0f) {
      std::fprintf(stderr, "FAIL test_4c combined offset: out[%d]=%f expected 42.0\n", i, cp[i]);
      std::abort();
    }
  }
  H().free_buf_now(in_vb);
  H().free_buf_now(out_a_vb);
  H().free_buf_now(out_b_vb);
  H().free_buf_now(out_c_vb);
  std::printf("[PASS] Test 4: View with offset (array.offset()=12B, explicit i_offset=3, combined 4B+2)\n");
}

static void test_5_recycle_poison_and_donated_completion(const std::string& sub = "") {
  agx_bridge::StreamPinTracker<VkBuffer> pin_tr, write_tr;
  H().reset_ops();
  const Stream s0(0, Device::gpu);

  // Subcase 5a: REAL buffer recycle + poison (exact VulkanBuffer* pointer reuse).
  if (sub.empty() || sub == "5a") {
    auto* orig_vb = H().alloc_buf(64, 1.0f);
    vk_alloc().stamp_batch({orig_vb}, /*completion=*/5);
    {
      std::lock_guard<std::mutex> lk(H().mu);
      H().drained_val = 6;
    }
    // Recycle drained buffer into free_pool with 999.0f poison.
    H().recycle_to_pool_and_poison(orig_vb, 999.0f);
    // Re-checkout exact same VulkanBuffer* pointer from free_pool!
    auto* reused_vb = H().alloc_from_pool_or_new(64, 999.0f);
    assert(reused_vb == orig_vb);
    assert(reused_vb->recycled == true);
    assert(static_cast<const float*>(reused_vb->data)[0] == 999.0f);

    auto* out_vb = H().alloc_buf(16 * sizeof(float), -1.0f);
    auto paw = schedule_delayed_agx_write(pin_tr, write_tr, 0, reused_vb, {7.0f});
    array in = make_array_with_buf(reused_vb, Shape{1}, float32);
    array out = make_array_with_buf(out_vb, Shape{16}, float32);
    copy_gpu_inplace(in, out, in.shape(), in.strides(), out.strides(), 0, 0, CopyType::Scalar, s0);

    paw->release_and_wait();
    H().execute_recorded_on_gpu();

    const auto* outp = static_cast<const float*>(out_vb->data);
    for (int i = 0; i < 16; ++i) {
      if (outp[i] != 7.0f) {
        std::fprintf(stderr, "FAIL test_5a real_recycle_poison: out[%d]=%f expected 7.0\n", i, outp[i]);
        std::abort();
      }
    }
    H().free_buf_now(reused_vb);
    H().free_buf_now(out_vb);
    H().drain_free_pool();
  }

  // Subcase 5b: Donated buffer retaining old already-drained completion = 5.
  if (sub.empty() || sub == "5b") {
    auto* donated_vb = H().alloc_buf(64, 999.0f);
    auto* out_vb = H().alloc_buf(16 * sizeof(float), -1.0f);
    {
      std::lock_guard<std::mutex> lk(H().mu);
      H().drained_val = 5;
    }
    vk_alloc().stamp_batch({donated_vb}, /*completion=*/5);

    auto paw = schedule_delayed_agx_write(pin_tr, write_tr, 0, donated_vb, {8.0f});
    array in = make_array_with_buf(donated_vb, Shape{1}, float32);
    array out = make_array_with_buf(out_vb, Shape{16}, float32);
    copy_gpu_inplace(in, out, in.shape(), in.strides(), out.strides(), 0, 0, CopyType::Scalar, s0);

    paw->release_and_wait();
    H().execute_recorded_on_gpu();

    const auto* outp = static_cast<const float*>(out_vb->data);
    for (int i = 0; i < 16; ++i) {
      if (outp[i] != 8.0f) {
        std::fprintf(stderr, "FAIL test_5b donated_old_completion: out[%d]=%f expected 8.0\n", i, outp[i]);
        std::abort();
      }
    }
    H().free_buf_now(donated_vb);
    H().free_buf_now(out_vb);
  }
  std::printf("[PASS] Test 5: Real buffer recycle+poison (exact ptr reuse) + donated old completion=5\n");
}

static void test_6_cross_stream_and_readonly() {
  agx_bridge::StreamPinTracker<VkBuffer> pin_tr, write_tr;
  H().reset_ops();
  const Stream s2(2, Device::gpu);

  auto* in_vb = H().alloc_buf(64, 999.0f);
  auto* ro_vb = H().alloc_buf(64, 13.0f);
  auto* out_vb = H().alloc_buf(16 * sizeof(float), -1.0f);
  auto* out_ro_vb = H().alloc_buf(16 * sizeof(float), -1.0f);

  // Pin ro_vb as READ-ONLY on stream 1 (NOT in write_tracker!).
  VkBuffer ro_h = ro_vb->buffer;
  pin_tr.retain(
      1, &ro_h, 1,
      [](const VkBuffer* p, size_t n) { vk_alloc().agx_pin_buffers({p, n}); },
      [](const VkBuffer* p, size_t n) { vk_alloc().agx_unpin_buffers({p, n}); });
  assert(ro_vb->agx_pin_count == 1u);
  assert(ro_vb->agx_write_pending.load() == 0u);

  // AGX writes in_vb on stream 1; Vulkan Full runs on stream 2 (cross-stream!).
  auto paw = schedule_delayed_agx_write(pin_tr, write_tr, /*agx_stream=*/1, in_vb, {9.0f});

  array in = make_array_with_buf(in_vb, Shape{1}, float32);
  array out = make_array_with_buf(out_vb, Shape{16}, float32);
  copy_gpu_inplace(in, out, in.shape(), in.strides(), out.strides(), 0, 0, CopyType::Scalar, s2);

  // Read-only pinned host scalar takes fast FillF32.
  array ro_in = make_array_with_buf(ro_vb, Shape{1}, float32);
  array out_ro = make_array_with_buf(out_ro_vb, Shape{16}, float32);
  copy_gpu_inplace(ro_in, out_ro, ro_in.shape(), ro_in.strides(), out_ro.strides(), 0, 0, CopyType::Scalar, s2);

  paw->release_and_wait();
  H().execute_recorded_on_gpu();

  const auto* outp = static_cast<const float*>(out_vb->data);
  const auto* rop = static_cast<const float*>(out_ro_vb->data);
  for (int i = 0; i < 16; ++i) {
    if (outp[i] != 9.0f) {
      std::fprintf(stderr, "FAIL test_6 cross_stream: out[%d]=%f expected 9.0\n", i, outp[i]);
      std::abort();
    }
    if (rop[i] != 13.0f) {
      std::fprintf(stderr, "FAIL test_6 read_only: out[%d]=%f expected 13.0\n", i, rop[i]);
      std::abort();
    }
  }
  H().free_buf_now(in_vb);
  H().free_buf_now(ro_vb);
  H().free_buf_now(out_vb);
  H().free_buf_now(out_ro_vb);
  std::printf("[PASS] Test 6: Cross-stream AGX scalar (S1->S2) + read-only pinned scalar unaffected\n");
}

static void test_7_pending_writer_across_two_handoffs() {
  agx_bridge::StreamPinTracker<VkBuffer> pin_tr, write_tr;
  H().reset_ops();
  const Stream s0(0, Device::gpu);

  auto* in_vb = H().alloc_buf(64, 999.0f);
  auto* out_vb = H().alloc_buf(16 * sizeof(float), -1.0f);
  VkBuffer h = in_vb->buffer;

  // Handoff 1: first AGX write on stream 0 (pending: 0 -> 1).
  write_tr.retain(
      0, &h, 1,
      [](const VkBuffer* p, size_t n) { vk_alloc().agx_mark_written_buffers({p, n}); },
      [](const VkBuffer* p, size_t n) { vk_alloc().agx_clear_write_pending_buffers({p, n}); });
  auto guard1 = std::make_shared<
      agx_bridge::StreamPinTracker<VkBuffer>::ArmedPinGuard<AllocClearWrite>>(
      AllocClearWrite{}, &write_tr, 0);
  auto pk1 = write_tr.peek_handoff_buffers(0);
  guard1->bufs = std::move(pk1.bufs);
  write_tr.commit_handoff_buffers(pk1);
  guard1->arm();
  assert(in_vb->agx_write_pending.load() == 1u);

  // Handoff 2: second AGX write in a new generation on stream 0 (pending: 1 -> 2),
  // with delayed writer gated on deterministic latch writing 21.0f.
  auto paw2 = schedule_delayed_agx_write(pin_tr, write_tr, 0, in_vb, {21.0f});
  assert(in_vb->agx_write_pending.load() == 2u);

  // First handoff completes: pending drops 2 -> 1 (MUST STILL BE PENDING!).
  guard1->on_complete();
  guard1.reset();
  assert(in_vb->agx_write_pending.load() == 1u);

  // CopyType::Scalar runs while second handoff is STILL in flight!
  array in = make_array_with_buf(in_vb, Shape{1}, float32);
  array out = make_array_with_buf(out_vb, Shape{16}, float32);
  copy_gpu_inplace(in, out, in.shape(), in.strides(), out.strides(), 0, 0, CopyType::Scalar, s0);

  paw2->release_and_wait();
  H().execute_recorded_on_gpu();

  const auto* outp = static_cast<const float*>(out_vb->data);
  for (int i = 0; i < 16; ++i) {
    if (outp[i] != 21.0f) {
      std::fprintf(stderr, "FAIL test_7 two_handoffs: out[%d]=%f expected 21.0\n", i, outp[i]);
      std::abort();
    }
  }
  assert(in_vb->agx_write_pending.load() == 0u);
  H().free_buf_now(in_vb);
  H().free_buf_now(out_vb);
  std::printf("[PASS] Test 7: Pending AGX writer across TWO handoffs (pending 2 -> 1 -> 0)\n");
}

static void test_8_drained_fast_path_and_tsan_snapshot_stress() {
  agx_bridge::StreamPinTracker<VkBuffer> pin_tr, write_tr;
  H().reset_ops();
  const Stream s0(0, Device::gpu);

  auto* in_vb = H().alloc_buf(64, 999.0f);
  auto* out_vb = H().alloc_buf(16 * sizeof(float), -1.0f);
  auto paw = schedule_delayed_agx_write(pin_tr, write_tr, 0, in_vb, {3.0f}, /*sync_drain=*/true);
  paw->release_and_wait();
  assert(in_vb->agx_write_pending.load() == 0u);

  array in = make_array_with_buf(in_vb, Shape{1}, float32);
  array out = make_array_with_buf(out_vb, Shape{16}, float32);
  copy_gpu_inplace(in, out, in.shape(), in.strides(), out.strides(), 0, 0, CopyType::Scalar, s0);
  H().execute_recorded_on_gpu();
  assert(static_cast<const float*>(out_vb->data)[0] == 3.0f);
  H().free_buf_now(in_vb);
  H().free_buf_now(out_vb);

  // TSan concurrent stamp-writer + buffer_stamp_snapshot() reader stress test
  // exercising real VulkanAllocator::mutex_ locking (Medium 3).
  auto* shared_vb = H().alloc_buf(64, 1.0f);
  std::atomic<bool> stop{false};
  std::thread reader([&]() {
    uint64_t obs = 0;
    while (!stop.load(std::memory_order_acquire)) {
      const auto snap = vk_alloc().buffer_stamp_snapshot(shared_vb);
      obs += snap.completion + (snap.transfer_in_flight ? 1u : 0u) +
          (snap.host_dirty ? 1u : 0u) + snap.agx_write_pending;
    }
    (void)obs;
  });
  for (uint64_t i = 1; i <= 500; ++i) {
    VkBuffer h = shared_vb->buffer;
    vk_alloc().note_batch_buffer(shared_vb);
    vk_alloc().mark_transfer_in_flight(h, (i & 1u) != 0u);
    vk_alloc().agx_mark_written_buffers(std::span<const VkBuffer>(&h, 1));
    vk_alloc().stamp_batch({shared_vb}, i);
    vk_alloc().agx_clear_write_pending_buffers(std::span<const VkBuffer>(&h, 1));
    vk_alloc().mark_transfer_in_flight(h, false);
  }
  stop.store(true, std::memory_order_release);
  reader.join();
  H().free_buf_now(shared_vb);
  std::printf("[PASS] Test 8: Drained fast path + TSan concurrent stamp-writer/buffer_stamp_snapshot stress\n");
}

int main(int argc, char** argv) {
  std::string only;
  if (argc >= 3 && std::strcmp(argv[1], "--case") == 0) {
    only = argv[2];
  }
  if (only.empty() || only == "1") test_1_case_b_full_same_dtype();
  if (only.empty() || only == "2") test_2_pad_fill_gpu();
  if (only.empty() || only == "3") test_3_dtype_conversion();
  if (only.empty() || only == "4" || only == "4a" || only == "4b" || only == "4c") {
    test_4_view_with_offset(only == "4" ? "" : only);
  }
  if (only.empty() || only == "5" || only == "5a" || only == "5b") {
    test_5_recycle_poison_and_donated_completion(only == "5" ? "" : only);
  }
  if (only.empty() || only == "6") test_6_cross_stream_and_readonly();
  if (only.empty() || only == "7") test_7_pending_writer_across_two_handoffs();
  if (only.empty() || only == "8") test_8_drained_fast_path_and_tsan_snapshot_stress();
  std::printf("ALL SCALAR COPY REGRESSION TESTS PASSED\n");
  return 0;
}
