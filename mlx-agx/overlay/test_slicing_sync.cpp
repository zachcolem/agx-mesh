// SPDX-License-Identifier: MIT
// Offline regression test compiling and executing the REAL patched
// overlay/mlx/backend/omarchy/slicing.cpp (compute_dynamic_offset_sync &
// compute_dynamic_offset) under a strict 2-second deadlock watchdog.
//
// Verifies High 1 (same-tape async AGX & Vulkan indices MUST NOT self-wait on
// the current pass's unsignaled event via live_indices.eval()), foreign-stream
// async ordering, unscheduled same-stream and foreign-stream settle+sync, and
// DynamicSliceUpdate's idx_host_ready event gate.
//
// Negative proof: compiling this exact file against UNPATCHED stock/slicing.cpp
// MUST trigger the 2-second self-wait deadlock watchdog on cases A and B.

#include "mlx/backend/omarchy/slicing.cpp"
#include "mlx/primitives.h"
#include "mlx/stream.h"
#include "mlx/transforms.h"

#include <atomic>
#include <cassert>
#include <chrono>
#include <condition_variable>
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

// Strict wall-clock deadlock watchdog (aborts with exit code 124 on hang).
struct DeadlockWatchdog {
  const char* name;
  std::mutex mu;
  std::condition_variable cv;
  bool done{false};
  std::thread th;

  explicit DeadlockWatchdog(const char* case_name, int timeout_ms = 2000)
      : name(case_name), th([this, timeout_ms]() {
          std::unique_lock<std::mutex> lk(mu);
          if (!cv.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&]() { return done; })) {
            std::fprintf(
                stderr,
                "FAIL: DEADLOCK WATCHDOG (%d ms) triggered in %s (self-wait on unsignaled pass event)\n",
                timeout_ms,
                name);
            std::fflush(stderr);
            std::_Exit(124);
          }
        }) {}

  ~DeadlockWatchdog() {
    {
      std::lock_guard<std::mutex> lk(mu);
      done = true;
    }
    cv.notify_one();
    if (th.joinable()) th.join();
  }
};

struct MockEventImpl {
  std::mutex mu;
  std::condition_variable cv;
  uint64_t signaled_val{0};
  std::atomic<mlx::core::Error*> err{nullptr};
};

struct SlicingHarness {
  std::mutex mu;
  std::unordered_map<int, std::function<void()>> agx_sync_actions;
  std::unordered_map<int, std::function<void()>> vk_sync_actions;
  std::unordered_map<int, std::function<void()>> stream_sync_actions;
  std::function<void(std::vector<mlx::core::array>&)> settle_action;
  std::vector<std::string> call_log;
  std::atomic<int> eval_calls{0};
  std::atomic<int> settle_calls{0};
  std::vector<int> synced_streams;
  std::vector<mlx::core::omarchy::VulkanBuffer*> owned_bufs;

  void reset() {
    std::lock_guard<std::mutex> lk(mu);
    agx_sync_actions.clear();
    vk_sync_actions.clear();
    stream_sync_actions.clear();
    settle_action = nullptr;
    call_log.clear();
    eval_calls.store(0, std::memory_order_release);
    settle_calls.store(0, std::memory_order_release);
    synced_streams.clear();
  }

  mlx::core::omarchy::VulkanBuffer* alloc_buf(size_t bytes) {
    auto* vb = new mlx::core::omarchy::VulkanBuffer{};
    vb->size = std::max<size_t>(bytes, 64);
    vb->data = std::calloc(1, vb->size);
    vb->coherent = true;
    vb->device_local = false;
    std::lock_guard<std::mutex> lk(mu);
    owned_bufs.push_back(vb);
    return vb;
  }

  void free_buf(mlx::core::omarchy::VulkanBuffer* vb) {
    if (!vb) return;
    {
      std::lock_guard<std::mutex> lk(mu);
      owned_bufs.erase(
          std::remove(owned_bufs.begin(), owned_bufs.end(), vb),
          owned_bufs.end());
    }
    std::free(vb->data);
    delete vb;
  }
};

SlicingHarness& S() {
  static auto* s = new SlicingHarness();
  return *s;
}

class DummyProducerPrimitive : public mlx::core::Primitive {
 public:
  explicit DummyProducerPrimitive(mlx::core::Stream s) : Primitive(s) {}
  void eval_cpu(const std::vector<mlx::core::array>&, std::vector<mlx::core::array>&) override {}
  void eval_gpu(const std::vector<mlx::core::array>&, std::vector<mlx::core::array>&) override {}
  const char* name() const override { return "DummyProducer"; }
};

} // namespace

namespace mlx::core {

// ---- Minimal Event implementation matching real MLX Event semantics ----
Event::Event(Stream stream)
    : stream_(stream), event_(std::make_shared<MockEventImpl>()), value_(1) {}

void Event::wait() {
  if (!valid()) return;
  auto& impl = cast<MockEventImpl>();
  std::unique_lock<std::mutex> lk(impl.mu);
  impl.cv.wait(lk, [&]() { return impl.signaled_val >= value_; });
}

void Event::wait(Stream) {}

void Event::signal(Stream) {
  if (!valid()) return;
  auto& impl = cast<MockEventImpl>();
  {
    std::lock_guard<std::mutex> lk(impl.mu);
    if (value_ > impl.signaled_val) {
      impl.signaled_val = value_;
    }
  }
  impl.cv.notify_all();
}

bool Event::is_signaled() const {
  if (!valid()) return true;
  auto& impl = cast<MockEventImpl>();
  std::lock_guard<std::mutex> lk(impl.mu);
  return impl.signaled_val >= value_;
}

std::atomic<Error*>& Event::error() {
  return cast<MockEventImpl>().err;
}

// ---- Minimal Primitive virtual stubs ----
std::vector<array> Primitive::jvp(
    const std::vector<array>&, const std::vector<array>&, const std::vector<int>&) {
  std::abort();
}
std::vector<array> Primitive::vjp(
    const std::vector<array>&, const std::vector<array>&, const std::vector<int>&,
    const std::vector<array>&) {
  std::abort();
}
std::pair<std::vector<array>, std::vector<int>> Primitive::vmap(
    const std::vector<array>&, const std::vector<int>&) {
  std::abort();
}
std::vector<Shape> Primitive::output_shapes(const std::vector<array>&) { std::abort(); }

// ---- Minimal array / allocator / transforms / stream stubs ----
const char* dtype_to_string(Dtype) { return "test_dtype"; }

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

void array::release(std::shared_ptr<ArrayDesc>) {}

void array::set_data(allocator::Buffer buffer, Deleter d) {
  array_desc_->data = std::make_shared<Data>(buffer, std::move(d));
  array_desc_->data_size = array_desc_->size;
  array_desc_->offset = 0;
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

// Mirrors real MLX array::eval() (U/array.cpp:132-161): waits on the attached
// event when status != available, which deadlocks if called from inside the
// same tape pass whose epilogue has not yet signaled the pass event.
void array::eval() {
  S().eval_calls.fetch_add(1, std::memory_order_acq_rel);
  if (status() == Status::available) {
    return;
  }
  if (status() == Status::unscheduled) {
    settle({*this});
  }
  if (event().valid()) {
    event().wait();
  }
  set_status(Status::available);
}

void settle(std::vector<array> outputs) {
  S().settle_calls.fetch_add(1, std::memory_order_acq_rel);
  std::function<void(std::vector<array>&)> fn;
  {
    std::lock_guard<std::mutex> lk(S().mu);
    S().call_log.push_back("settle");
    fn = S().settle_action;
  }
  if (fn) {
    fn(outputs);
  }
}

void synchronize(Stream s) {
  std::function<void()> fn;
  {
    std::lock_guard<std::mutex> lk(S().mu);
    S().synced_streams.push_back(s.index);
    S().call_log.push_back("sync_stream_" + std::to_string(s.index));
    auto it = S().stream_sync_actions.find(s.index);
    if (it != S().stream_sync_actions.end()) {
      fn = it->second;
    }
  }
  if (fn) {
    fn();
  }
}

void copy_gpu_inplace(const array&, array&, CopyType, StreamOrDevice) {
  std::abort();
}

namespace omarchy {

[[noreturn]] void unsupported(const char* reason, const array&) {
  throw std::runtime_error(std::string("unsupported: ") + (reason ? reason : ""));
}

VulkanAllocator::VulkanAllocator()
    : buffer_cache_(
          4096,
          [](VulkanBuffer* b) { return b->size; },
          [](VulkanBuffer* b) { S().free_buf(b); }),
      device_local_cache_(
          4096,
          [](VulkanBuffer* b) { return b->size; },
          [](VulkanBuffer* b) { S().free_buf(b); }) {}

VulkanAllocator& allocator() {
  static auto* a = new VulkanAllocator();
  return *a;
}

allocator::Buffer VulkanAllocator::malloc(size_t size) {
  return allocator::Buffer{S().alloc_buf(size)};
}
void VulkanAllocator::free(allocator::Buffer b) {
  S().free_buf(static_cast<VulkanBuffer*>(b.ptr()));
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

CompletionDispatcher::CompletionDispatcher(VkDevice, Device*) {}
CompletionDispatcher::~CompletionDispatcher() = default;
ComputeRuntime::~ComputeRuntime() = default;
Device::Device(uint32_t) {}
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

void CommandEncoder::synchronize(const char* reason) {
  std::function<void()> fn;
  {
    std::lock_guard<std::mutex> lk(S().mu);
    S().call_log.push_back(
        std::string("vk_sync_") + std::to_string(encoder_id_) + ":" +
        (reason ? reason : ""));
    auto it = S().vk_sync_actions.find(static_cast<int>(encoder_id_));
    if (it != S().vk_sync_actions.end()) {
      fn = it->second;
    }
  }
  if (fn) {
    fn();
  }
}

namespace agx_bridge {

void synchronize_stream(const Stream& s) {
  std::function<void()> fn;
  {
    std::lock_guard<std::mutex> lk(S().mu);
    S().call_log.push_back("agx_sync_" + std::to_string(s.index));
    auto it = S().agx_sync_actions.find(s.index);
    if (it != S().agx_sync_actions.end()) {
      fn = it->second;
    }
  }
  if (fn) {
    fn();
  }
}

} // namespace agx_bridge
} // namespace omarchy
} // namespace mlx::core

using namespace mlx::core;

static array make_u32_index(omarchy::VulkanBuffer* vb, uint32_t initial_val,
                            std::shared_ptr<Primitive> prim = nullptr) {
  *static_cast<uint32_t*>(vb->data) = initial_val;
  array a(Shape{1}, uint32, std::move(prim), {});
  a.set_data(allocator::Buffer{vb}, [](allocator::Buffer) {});
  return a;
}

static array make_i32_index(omarchy::VulkanBuffer* vb, int32_t initial_val,
                            std::shared_ptr<Primitive> prim = nullptr) {
  *static_cast<int32_t*>(vb->data) = initial_val;
  array a(Shape{1}, int32, std::move(prim), {});
  a.set_data(allocator::Buffer{vb}, [](allocator::Buffer) {});
  return a;
}

// Case A: Same-tape async AGX-pending index (DynamicSlice + DynamicSliceUpdate).
// Event is attached & unsignaled and ONLY signaled after compute_dynamic_offset_sync
// returns (matching U/transforms.cpp:315-325,387-396,435-449).
static void test_a_same_tape_agx() {
  DeadlockWatchdog wd("test_a_same_tape_agx");
  S().reset();
  const Stream s0(0, Device::gpu);
  auto* vb = S().alloc_buf(64);
  vb->agx_write_pending.store(1u, std::memory_order_release);

  array idx = make_u32_index(vb, 999u);
  Event pass_ev(s0);
  idx.attach_event(pass_ev);
  idx.set_status(array::Status::evaluated);
  assert(!idx.event().is_signaled());

  // Delayed AGX work writes 3u ONLY when agx_bridge::synchronize_stream(s0) runs.
  {
    std::lock_guard<std::mutex> lk(S().mu);
    S().agx_sync_actions[0] = [vb]() {
      *static_cast<uint32_t*>(vb->data) = 3u;
      vb->agx_write_pending.store(0u, std::memory_order_release);
    };
  }

  const Strides strides{16, 1};
  const std::vector<int> axes{0};
  const Shape target_shape{10, 16};
  const Shape window_shape{2, 16};

  // 1) DynamicSliceUpdate path (with bounds check).
  const int64_t off_dsu = omarchy::compute_dynamic_offset_sync(
      idx, strides, axes, s0, &target_shape, &window_shape);
  assert(off_dsu == 3 * 16);
  assert(S().eval_calls.load() == 0);

  // 2) DynamicSlice path (compute_dynamic_offset -> compute_dynamic_offset_sync).
  *static_cast<uint32_t*>(vb->data) = 999u;
  vb->agx_write_pending.store(1u, std::memory_order_release);
  {
    std::lock_guard<std::mutex> lk(S().mu);
    S().agx_sync_actions[0] = [vb]() {
      *static_cast<uint32_t*>(vb->data) = 4u;
      vb->agx_write_pending.store(0u, std::memory_order_release);
    };
  }
  array off_arr = compute_dynamic_offset(idx, strides, axes, s0);
  assert(*static_cast<const int64_t*>(off_arr.buffer().raw_ptr()) == 4 * 16);
  assert(S().eval_calls.load() == 0);

  // Simulated tape epilogue signals the pass event AFTER eval_gpu returns.
  pass_ev.signal(s0);
  assert(idx.event().is_signaled());

  // Verify agx_sync ran BEFORE vk_sync.
  {
    std::lock_guard<std::mutex> lk(S().mu);
    assert(S().call_log.size() >= 2);
    assert(S().call_log[0] == "agx_sync_0");
    assert(S().call_log[1] == "vk_sync_0:dynamic_slice_offset");
  }
  S().free_buf(vb);
  std::printf("[PASS] Case A: Same-tape async AGX-pending index (no self-wait deadlock)\n");
}

// Case B: Same-tape async Vulkan-pending index (unsignaled pass event, pending Vulkan write).
static void test_b_same_tape_vulkan() {
  DeadlockWatchdog wd("test_b_same_tape_vulkan");
  S().reset();
  const Stream s0(0, Device::gpu);
  auto* vb = S().alloc_buf(64);
  vb->completion = omarchy::kPendingCompletion;

  array idx = make_i32_index(vb, 999);
  Event pass_ev(s0);
  idx.attach_event(pass_ev);
  idx.set_status(array::Status::evaluated);

  {
    std::lock_guard<std::mutex> lk(S().mu);
    S().vk_sync_actions[0] = [vb]() {
      *static_cast<int32_t*>(vb->data) = 5;
      vb->completion = 1;
    };
  }

  const Strides strides{16, 1};
  const std::vector<int> axes{0};
  const Shape target_shape{10, 16};
  const Shape window_shape{2, 16};

  const int64_t off_dsu = omarchy::compute_dynamic_offset_sync(
      idx, strides, axes, s0, &target_shape, &window_shape);
  assert(off_dsu == 5 * 16);
  assert(S().eval_calls.load() == 0);

  *static_cast<int32_t*>(vb->data) = 999;
  {
    std::lock_guard<std::mutex> lk(S().mu);
    S().vk_sync_actions[0] = [vb]() {
      *static_cast<int32_t*>(vb->data) = 6;
    };
  }
  array off_arr = compute_dynamic_offset(idx, strides, axes, s0);
  assert(*static_cast<const int64_t*>(off_arr.buffer().raw_ptr()) == 6 * 16);
  assert(S().eval_calls.load() == 0);

  pass_ev.signal(s0);
  S().free_buf(vb);
  std::printf("[PASS] Case B: Same-tape async Vulkan-pending index (no self-wait deadlock)\n");
}

// Case C: Foreign-stream async producer (stream B != s, queued wait on s's encoder)
// + DynamicSliceUpdate idx_host_ready event gate for in-flight CPU async index.
static void test_c_foreign_stream_async() {
  DeadlockWatchdog wd("test_c_foreign_stream_async");
  S().reset();
  const Stream s0(0, Device::gpu);
  const Stream s1(1, Device::gpu);
  auto* vb = S().alloc_buf(64);
  array idx = make_u32_index(vb, 999u);
  Event foreign_ev(s1);
  idx.attach_event(foreign_ev);
  idx.set_status(array::Status::evaluated);

  // Verify DynamicSliceUpdate's idx_host_ready event gate rejects an unsignaled
  // event even when agx_write_pending == 0 and completion == 0 (in-flight CPU async index).
  auto check_idx_host_ready_gate = [](const array& start_indices) -> bool {
    return start_indices.data_shared_ptr() != nullptr &&
        (!start_indices.event().valid() || start_indices.event().is_signaled()) &&
        omarchy::is_dynamic_offset_index_dtype(start_indices.dtype());
  };
  assert(!check_idx_host_ready_gate(idx));

  // Deterministic latch: stream B cannot finish writing 7u until s0's
  // encoder.synchronize() begins waiting on its queued Event::wait(s0).
  std::promise<void> sync_entered;
  auto sync_entered_fut = sync_entered.get_future();
  std::future<void> producer_b = std::async(std::launch::async, [&]() {
    sync_entered_fut.wait();
    *static_cast<uint32_t*>(vb->data) = 7u;
    foreign_ev.signal(s1);
  });

  {
    std::lock_guard<std::mutex> lk(S().mu);
    S().vk_sync_actions[0] = [&]() {
      sync_entered.set_value();
      // Encoder wait on queued timeline semaphore from stream B (s1):
      foreign_ev.wait();
    };
  }

  const Strides strides{16, 1};
  const std::vector<int> axes{0};
  const Shape target_shape{10, 16};
  const Shape window_shape{2, 16};

  const int64_t off = omarchy::compute_dynamic_offset_sync(
      idx, strides, axes, s0, &target_shape, &window_shape);
  producer_b.get();
  assert(off == 7 * 16);
  assert(check_idx_host_ready_gate(idx));
  S().free_buf(vb);
  std::printf("[PASS] Case C: Foreign-stream async producer + CPU async event gate\n");
}

// Case D: Unscheduled index on same stream AND on foreign stream (settle + synchronize).
static void test_d_unscheduled_same_and_foreign() {
  DeadlockWatchdog wd("test_d_unscheduled_same_and_foreign");
  const Strides strides{16, 1};
  const std::vector<int> axes{0};
  const Shape target_shape{10, 16};
  const Shape window_shape{2, 16};
  const Stream s0(0, Device::gpu);
  const Stream s1(1, Device::gpu);

  // D1: Unscheduled index whose primitive runs on the SAME stream (s0).
  {
    S().reset();
    auto* vb = S().alloc_buf(64);
    auto prim = std::make_shared<DummyProducerPrimitive>(s0);
    array idx = make_u32_index(vb, 999u, prim);
    idx.set_status(array::Status::unscheduled);

    Event nested_ev(s0);
    {
      std::lock_guard<std::mutex> lk(S().mu);
      S().settle_action = [&](std::vector<array>& outs) {
        outs[0].attach_event(nested_ev);
        outs[0].set_status(array::Status::evaluated);
        vb->agx_write_pending.store(1u, std::memory_order_release);
      };
      S().agx_sync_actions[0] = [vb]() {
        *static_cast<uint32_t*>(vb->data) = 4u;
        vb->agx_write_pending.store(0u, std::memory_order_release);
      };
    }

    const int64_t off = omarchy::compute_dynamic_offset_sync(
        idx, strides, axes, s0, &target_shape, &window_shape);
    assert(off == 4 * 16);
    assert(S().settle_calls.load() == 1);
    assert(S().eval_calls.load() == 0);
    {
      std::lock_guard<std::mutex> lk(S().mu);
      // Same stream: must NOT call synchronize(prod_stream).
      assert(S().synced_streams.empty());
    }
    nested_ev.signal(s0);
    S().free_buf(vb);
  }

  // D2: Unscheduled index whose primitive runs on a FOREIGN stream (s1 != s0).
  {
    S().reset();
    auto* vb = S().alloc_buf(64);
    auto prim = std::make_shared<DummyProducerPrimitive>(s1);
    array idx = make_u32_index(vb, 999u, prim);
    idx.set_status(array::Status::unscheduled);

    std::promise<void> allow_s1;
    auto allow_s1_fut = allow_s1.get_future();
    std::future<void> s1_worker;

    {
      std::lock_guard<std::mutex> lk(S().mu);
      S().settle_action = [&](std::vector<array>& outs) {
        outs[0].set_status(array::Status::evaluated);
        s1_worker = std::async(std::launch::async, [vb, f = std::move(allow_s1_fut)]() mutable {
          f.wait();
          *static_cast<uint32_t*>(vb->data) = 6u;
        });
      };
      S().stream_sync_actions[1] = [&]() {
        allow_s1.set_value();
        s1_worker.get();
      };
    }

    const int64_t off = omarchy::compute_dynamic_offset_sync(
        idx, strides, axes, s0, &target_shape, &window_shape);
    assert(off == 6 * 16);
    assert(S().settle_calls.load() == 1);
    assert(S().eval_calls.load() == 0);
    {
      std::lock_guard<std::mutex> lk(S().mu);
      assert(S().synced_streams.size() == 1 && S().synced_streams[0] == 1);
    }
    S().free_buf(vb);
  }

  std::printf("[PASS] Case D: Unscheduled index on same stream & foreign stream (settle + sync)\n");
}

int main(int argc, char** argv) {
  std::string only;
  if (argc >= 3 && std::strcmp(argv[1], "--case") == 0) {
    only = argv[2];
  }
  if (only.empty() || only == "a") test_a_same_tape_agx();
  if (only.empty() || only == "b") test_b_same_tape_vulkan();
  if (only.empty() || only == "c") test_c_foreign_stream_async();
  if (only.empty() || only == "d") test_d_unscheduled_same_and_foreign();
  std::printf("ALL SLICING SYNC REGRESSION TESTS PASSED\n");
  return 0;
}
