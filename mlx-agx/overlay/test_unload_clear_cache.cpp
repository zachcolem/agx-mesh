// SPDX-License-Identifier: MIT
// Offline regression test compiling and executing the REAL patched
// overlay/mlx/backend/omarchy/allocator.cpp under plain, ASan/UBSan, and TSan.
//
// Verifies the revised set_cache_limit(0) pending-GPU unload fix:
//   1. Running generation across 256-token clear_cache() (positive cache_limit_,
//      MLX_AGX=1): wait_calls == 0, wait_settled_calls == 0, discard_on_release
//      NEVER set, hot decode buffers NOT discarded, and in-flight quarantined
//      buffers recycle normally when their submission later drains.
//   2. MLX_AGX=0 parity: clear_cache() and set_cache_limit(0) do wait_calls == 0,
//      wait_settled_calls == 0, drain_for_cache_clear_calls == 0, and
//      discard_on_release is NEVER set (exact e201248 call sequence).
//   3. Original solo-6 / endurance_1mac unload order
//      (free -> clear_cache() -> set_cache_limit(0) -> set_cache_limit(prev))
//      with Vulkan wait REMOVED from clear_cache(): clear_cache() does 0 waits;
//      set_cache_limit(0) drains V_129, tags, settles -> cache == 0,
//      quarantine == 0, dmabuf == 0 immediately at t = 0 ms.
//   4. Active-at-start extra pass on generation_stream: buffers are STILL active
//      (NOT in quarantine_ yet, has_quarantined() == false!) when
//      set_cache_limit(0) begins, and are freed INTO quarantine_ (and cache) by
//      V_129's completion handler DURING comp.wait(submitted) -> set_cache_limit(0)
//      STILL drains V_129, tags them AFTER the wait, settles the tail, and
//      leaves cache == 0, quarantine == 0, dmabuf == 0.
//   5. device_lost exception safety during wait() / wait_settled(),
//      discard_on_release reset on normal reuse, and TSan concurrent stress.
//
// Negative proof: compiling this exact file against UNPATCHED e201248
// allocator.cpp MUST fail Case 3 and Case 4.

#include "mlx/backend/omarchy/allocator.cpp"

#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_set>
#include <vector>

namespace {

struct MockVkState {
  std::mutex mu;
  uintptr_t next_handle{0x10000};
  std::unordered_set<VkBuffer> live_buffers;
  std::unordered_set<VkDeviceMemory> live_memories;
  std::map<VkDeviceMemory, void*> mapped_ptrs;
  size_t destroyed_buffers{0};
  size_t bridge_destroyed_buffers{0};
  size_t drain_for_cache_clear_calls{0};
  std::atomic<bool> agx_requested{true};
  std::atomic<bool> runtime_is_alive{true};
  std::function<void()> drain_hook;

  void reset_counters() {
    std::lock_guard<std::mutex> lk(mu);
    destroyed_buffers = 0;
    bridge_destroyed_buffers = 0;
    drain_for_cache_clear_calls = 0;
    drain_hook = nullptr;
  }
};

MockVkState& MV() {
  static auto* s = new MockVkState();
  return *s;
}

struct MockDispatcherState {
  std::mutex mu;
  uint64_t reserved{0};
  uint64_t drained{0};
  std::map<uint64_t, std::vector<std::function<void()>>> handlers;
  size_t wait_calls{0};
  size_t wait_settled_calls{0};
  bool throw_on_wait{false};
  bool wait_settled_returns{true};

  void reset() {
    std::lock_guard<std::mutex> lk(mu);
    reserved = 0;
    drained = 0;
    handlers.clear();
    wait_calls = 0;
    wait_settled_calls = 0;
    throw_on_wait = false;
    wait_settled_returns = true;
  }

  void set_state(uint64_t res, uint64_t dr) {
    std::lock_guard<std::mutex> lk(mu);
    reserved = res;
    drained = dr;
  }

  void add_handler(uint64_t val, std::function<void()> fn) {
    std::lock_guard<std::mutex> lk(mu);
    handlers[val].push_back(std::move(fn));
  }
};

MockDispatcherState& MD() {
  static auto* s = new MockDispatcherState();
  return *s;
}

VKAPI_ATTR VkResult VKAPI_CALL mock_create_buffer(
    VkDevice,
    const VkBufferCreateInfo*,
    const VkAllocationCallbacks*,
    VkBuffer* pBuffer) {
  std::lock_guard<std::mutex> lk(MV().mu);
  *pBuffer = reinterpret_cast<VkBuffer>(MV().next_handle);
  MV().next_handle += 0x10;
  MV().live_buffers.insert(*pBuffer);
  return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL mock_get_buf_mem_reqs(
    VkDevice,
    VkBuffer,
    VkMemoryRequirements* reqs) {
  reqs->size = 65536;
  reqs->alignment = 4096;
  reqs->memoryTypeBits = 0x1u;
}

VKAPI_ATTR VkResult VKAPI_CALL mock_alloc_memory(
    VkDevice,
    const VkMemoryAllocateInfo* pAllocateInfo,
    const VkAllocationCallbacks*,
    VkDeviceMemory* pMemory) {
  std::lock_guard<std::mutex> lk(MV().mu);
  *pMemory = reinterpret_cast<VkDeviceMemory>(MV().next_handle);
  MV().next_handle += 0x10;
  MV().live_memories.insert(*pMemory);
  MV().mapped_ptrs[*pMemory] =
      std::calloc(1, std::max<size_t>(pAllocateInfo->allocationSize, 64));
  return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL mock_bind_buffer_memory(
    VkDevice,
    VkBuffer,
    VkDeviceMemory,
    VkDeviceSize) {
  return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL mock_map_memory(
    VkDevice,
    VkDeviceMemory memory,
    VkDeviceSize,
    VkDeviceSize,
    VkMemoryMapFlags,
    void** ppData) {
  std::lock_guard<std::mutex> lk(MV().mu);
  *ppData = MV().mapped_ptrs.at(memory);
  return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL mock_unmap_memory(VkDevice, VkDeviceMemory) {}

VKAPI_ATTR void VKAPI_CALL mock_destroy_buffer(
    VkDevice,
    VkBuffer buffer,
    const VkAllocationCallbacks*) {
  std::lock_guard<std::mutex> lk(MV().mu);
  assert(MV().live_buffers.erase(buffer) == 1);
  ++MV().destroyed_buffers;
}

VKAPI_ATTR void VKAPI_CALL mock_free_memory(
    VkDevice,
    VkDeviceMemory memory,
    const VkAllocationCallbacks*) {
  std::lock_guard<std::mutex> lk(MV().mu);
  assert(MV().live_memories.erase(memory) == 1);
  auto it = MV().mapped_ptrs.find(memory);
  if (it != MV().mapped_ptrs.end()) {
    std::free(it->second);
    MV().mapped_ptrs.erase(it);
  }
}

VKAPI_ATTR VkResult VKAPI_CALL mock_get_memory_fd_khr(
    VkDevice,
    const VkMemoryGetFdInfoKHR*,
    int* pFd) {
  *pFd = -1;
  return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL mock_flush_or_invalidate(
    VkDevice,
    uint32_t,
    const VkMappedMemoryRange*) {
  return VK_SUCCESS;
}

void init_mock_vk_table() {
  auto& dt = mlx::core::omarchy::vk::device_table();
  dt.CreateBuffer = &mock_create_buffer;
  dt.GetBufferMemoryRequirements = &mock_get_buf_mem_reqs;
  dt.AllocateMemory = &mock_alloc_memory;
  dt.BindBufferMemory = &mock_bind_buffer_memory;
  dt.MapMemory = &mock_map_memory;
  dt.UnmapMemory = &mock_unmap_memory;
  dt.DestroyBuffer = &mock_destroy_buffer;
  dt.FreeMemory = &mock_free_memory;
  dt.GetMemoryFdKHR = &mock_get_memory_fd_khr;
  dt.FlushMappedMemoryRanges = &mock_flush_or_invalidate;
  dt.InvalidateMappedMemoryRanges = &mock_flush_or_invalidate;
}

#define CHECK(cond, fmt, ...)                                                   \
  do {                                                                          \
    if (!(cond)) {                                                              \
      std::fprintf(stderr, "FAIL (%s:%d): " fmt "\n", __FILE__, __LINE__,       \
                   ##__VA_ARGS__);                                              \
      std::fflush(stderr);                                                      \
      std::_Exit(1);                                                            \
    }                                                                           \
  } while (0)

} // namespace

namespace mlx::core::omarchy {

namespace vk {
DeviceTable& device_table() {
  static DeviceTable dt{};
  return dt;
}
const char* result_string(VkResult) { return "VK_MOCK"; }
[[noreturn]] void check(VkResult r, const char* expr, const char* file, int line) {
  throw std::runtime_error(
      std::string("VKX_CHECK failed: ") + expr + " at " + file + ":" +
      std::to_string(line) + " rc=" + std::to_string(static_cast<int>(r)));
}
} // namespace vk

bool is_available() { return true; }
bool runtime_alive() { return MV().runtime_is_alive.load(std::memory_order_acquire); }
bool env_flag(const char*) { return false; }
bool env_set(const char*) { return false; }
const char* env_str(const char*) { return nullptr; }
uint64_t env_epoch() { return 0; }
bool tape_no_reuse() { return false; }
bool buffer_cache_disabled() { return false; }
uint64_t submit_hang_no_progress_ns() { return 100000000ull; }
void synchronize_pending_encoders() {}

const CapabilityReport& capability_report(uint32_t) {
  static const CapabilityReport r = [] {
    CapabilityReport c{};
    c.total_memory = size_t{28} << 30;
    c.device_local_memory = size_t{28} << 30;
    c.unified_memory = true;
    return c;
  }();
  return r;
}

CompletionDispatcher::CompletionDispatcher(VkDevice, Device*) {}
CompletionDispatcher::~CompletionDispatcher() = default;

uint64_t CompletionDispatcher::last_reserved() {
  std::lock_guard<std::mutex> lk(MD().mu);
  return MD().reserved;
}

uint64_t CompletionDispatcher::drained_value() {
  std::lock_guard<std::mutex> lk(MD().mu);
  return MD().drained;
}

// Mirrors real CompletionDispatcher::wait() -> drain_through() (device.cpp:2943-2974):
// runs handlers for pending completions <= value, then calls release_quarantine(value - 1),
// then advances drained_value_ to max(drained_value_, value).
void CompletionDispatcher::wait(uint64_t value) {
  std::vector<std::function<void()>> to_run;
  {
    std::lock_guard<std::mutex> lk(MD().mu);
    ++MD().wait_calls;
    if (MD().throw_on_wait) {
      throw std::runtime_error("VK_ERROR_DEVICE_LOST (mock)");
    }
    for (auto it = MD().handlers.begin();
         it != MD().handlers.end() && it->first <= value;) {
      for (auto& fn : it->second) {
        to_run.push_back(std::move(fn));
      }
      it = MD().handlers.erase(it);
    }
  }
  for (auto& fn : to_run) {
    fn();
  }
  if (value > 0) {
    omarchy::allocator().release_quarantine(value - 1);
  }
  {
    std::lock_guard<std::mutex> lk(MD().mu);
    if (value > MD().drained) {
      MD().drained = value;
    }
  }
}

bool CompletionDispatcher::wait_settled(
    uint64_t value,
    std::chrono::steady_clock::duration) {
  std::lock_guard<std::mutex> lk(MD().mu);
  ++MD().wait_settled_calls;
  if (MD().throw_on_wait) {
    throw std::runtime_error("VK_ERROR_DEVICE_LOST (mock)");
  }
  return MD().wait_settled_returns && MD().drained >= value;
}

ComputeRuntime::~ComputeRuntime() = default;

Device::Device(uint32_t) {
  device_ = reinterpret_cast<VkDevice>(0x1);
  physical_type_ = VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
  mem_props_.memoryHeapCount = 1;
  mem_props_.memoryHeaps[0].size = size_t{28} << 30;
  mem_props_.memoryHeaps[0].flags = VK_MEMORY_HEAP_DEVICE_LOCAL_BIT;
  mem_props_.memoryTypeCount = 1;
  mem_props_.memoryTypes[0].heapIndex = 0;
  mem_props_.memoryTypes[0].propertyFlags =
      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
      VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
  completions_ = std::make_unique<CompletionDispatcher>(device_, this);
}

Device::~Device() = default;

void Device::join_completed_handlers() {}

Device& device(uint32_t) {
  static auto* d = new Device(0);
  return *d;
}

namespace agx_bridge {

bool requested() {
  return MV().agx_requested.load(std::memory_order_acquire);
}

void on_destroy_buffer(VkBuffer buffer) {
  if (buffer == VK_NULL_HANDLE) return;
  std::lock_guard<std::mutex> lk(MV().mu);
  ++MV().bridge_destroyed_buffers;
}

void drain_for_cache_clear() {
  std::function<void()> hook;
  {
    std::lock_guard<std::mutex> lk(MV().mu);
    ++MV().drain_for_cache_clear_calls;
    hook = MV().drain_hook;
  }
  if (hook) {
    hook();
  }
}

} // namespace agx_bridge

} // namespace mlx::core::omarchy

namespace {

using namespace mlx::core::omarchy;
using mlx::core::allocator::Buffer;

constexpr size_t kBufSize = 65536;
constexpr size_t kCacheLimit6_85GB = size_t{6850} << 20;

// Helper: allocate N buffers, export each as DMA-BUF, stamp with |completion|.
std::vector<Buffer> alloc_and_stamp(
    size_t count,
    uint64_t completion,
    bool pin_agx,
    std::vector<VkBuffer>* out_handles = nullptr) {
  auto& alloc = allocator();
  std::vector<Buffer> bufs;
  bufs.reserve(count);
  std::unordered_set<VulkanBuffer*> vbs;
  std::vector<VkBuffer> handles;
  handles.reserve(count);
  for (size_t i = 0; i < count; ++i) {
    Buffer b = alloc.malloc(kBufSize);
    auto* vb = static_cast<VulkanBuffer*>(b.ptr());
    alloc.mark_dmabuf_exported(vb->buffer);
    vbs.insert(vb);
    handles.push_back(vb->buffer);
    bufs.push_back(b);
  }
  alloc.stamp_batch(vbs, completion);
  if (pin_agx) {
    alloc.agx_pin_buffers(handles);
  }
  if (out_handles) {
    *out_handles = std::move(handles);
  }
  return bufs;
}

// Helper to drain/clean allocator state between test cases.
void cleanup_all_state() {
  auto& alloc = allocator();
  MV().agx_requested.store(true, std::memory_order_release);
  {
    std::lock_guard<std::mutex> lk(MD().mu);
    MD().throw_on_wait = false;
  }
  const size_t prev = alloc.set_cache_limit(0);
  alloc.set_cache_limit(prev > 0 ? prev : kCacheLimit6_85GB);
  CHECK(alloc.get_cache_memory() == 0 && !alloc.has_quarantined() &&
            alloc.exported_dmabuf_count() == 0,
        "cleanup_all_state failed: cache=%zu q=%d dmabuf=%zu",
        alloc.get_cache_memory(), alloc.has_quarantined() ? 1 : 0,
        alloc.exported_dmabuf_count());
}

// Case 1: Running generation across 256-token clear_cache() (positive cache_limit_).
// Must match e201248 identically: ZERO Vulkan waits, ZERO wait_settled, ZERO
// discard_on_release tagging, hot buffers NOT discarded, quarantined buffers
// recycle normally into buffer_cache_ when V completes!
void test_case1_running_generation_clear_cache_positive_limit() {
  auto& alloc = allocator();
  MV().agx_requested.store(true, std::memory_order_release);
  MV().reset_counters();
  MD().reset();
  unsetenv("MLX_AGX_CLEAR_CACHE_FLOOR_MB");

  alloc.set_cache_limit(kCacheLimit6_85GB);
  const uint64_t v100 = 100;
  MD().set_state(/*reserved=*/v100, /*drained=*/v100 - 1);

  // Allocate hot cached buffers + in-flight quarantined decode buffers.
  auto hot_bufs = alloc_and_stamp(4, 0, /*pin_agx=*/false);
  std::vector<VkBuffer> inflight_handles;
  auto inflight_bufs = alloc_and_stamp(8, v100 - 1, /*pin_agx=*/true, &inflight_handles);
  auto tail_bufs = alloc_and_stamp(4, v100, /*pin_agx=*/false);

  MD().add_handler(v100, [inflight_handles]() {
    allocator().agx_unpin_buffers(inflight_handles);
  });

  // 4 hot small decode buffers enter buffer_cache_.
  for (auto& b : hot_bufs) alloc.free(b);
  CHECK(alloc.get_cache_memory() == 4 * kBufSize,
        "Case 1: expected 4 hot buffers in cache, got %zu", alloc.get_cache_memory());

  // 12 in-flight buffers enter quarantine_.
  for (auto& b : inflight_bufs) alloc.free(b);
  for (auto& b : tail_bufs) alloc.free(b);
  CHECK(alloc.has_quarantined(), "Case 1: 12 in-flight buffers should be quarantined");

  // Periodic mlx-lm n % 256 == 0 clear_cache() with positive cache_limit_:
  alloc.clear_cache();

  {
    std::lock_guard<std::mutex> lk(MD().mu);
    CHECK(MD().wait_calls == 0,
          "Case 1: clear_cache() with positive limit MUST do 0 Vulkan waits, got %zu",
          MD().wait_calls);
    CHECK(MD().wait_settled_calls == 0,
          "Case 1: clear_cache() with positive limit MUST do 0 wait_settled calls, got %zu",
          MD().wait_settled_calls);
  }
  CHECK(alloc.get_cache_memory() == 4 * kBufSize,
        "Case 1: hot decode buffers MUST NOT be discarded by clear_cache(), got %zu",
        alloc.get_cache_memory());
  CHECK(alloc.has_quarantined(),
        "Case 1: in-flight buffers must stay quarantined until V_100 naturally completes");
  {
    std::lock_guard<std::mutex> lk(MV().mu);
    CHECK(MV().destroyed_buffers == 0,
          "Case 1: 0 buffers should be destroyed by periodic clear_cache(), got %zu",
          MV().destroyed_buffers);
  }

  // Now V_100 completes naturally during generation: quarantined buffers MUST
  // recycle into buffer_cache_ (NOT discarded -> proves discard_on_release was
  // NEVER set by clear_cache()!).
  device().completions().wait(v100);
  alloc.release_quarantine(v100);
  CHECK(!alloc.has_quarantined(), "Case 1: quarantine drained after V_100");
  CHECK(alloc.get_cache_memory() == 16 * kBufSize,
        "Case 1: all 16 hot/in-flight buffers must recycle into cache (discard_on_release never set), got %zu",
        alloc.get_cache_memory());
  {
    std::lock_guard<std::mutex> lk(MV().mu);
    CHECK(MV().destroyed_buffers == 0,
          "Case 1: 0 buffers destroyed during normal generation, got %zu",
          MV().destroyed_buffers);
  }

  cleanup_all_state();
  std::printf("[PASS] Case 1: running generation 256-token clear_cache() (0 waits, 0 discards, hot cache intact)\n");
}

// Case 2: MLX_AGX=0 parity (exact e201248 call sequence).
// Both clear_cache() and set_cache_limit(0) MUST do wait_calls == 0,
// wait_settled_calls == 0, drain_for_cache_clear_calls == 0, and NEVER set
// discard_on_release.
void test_case2_mlx_agx_zero_parity() {
  auto& alloc = allocator();
  MV().agx_requested.store(false, std::memory_order_release);
  MV().reset_counters();
  MD().reset();

  alloc.set_cache_limit(kCacheLimit6_85GB);
  const uint64_t v200 = 200;
  MD().set_state(/*reserved=*/v200, /*drained=*/v200 - 1);

  auto cached_bufs = alloc_and_stamp(2, 0, /*pin_agx=*/false);
  auto q_bufs = alloc_and_stamp(6, v200 - 1, /*pin_agx=*/false);
  auto tail_bufs = alloc_and_stamp(2, v200, /*pin_agx=*/false);

  for (auto& b : cached_bufs) alloc.free(b);
  for (auto& b : q_bufs) alloc.free(b);
  for (auto& b : tail_bufs) alloc.free(b);
  CHECK(alloc.get_cache_memory() == 2 * kBufSize, "Case 2: 2 cached");
  CHECK(alloc.has_quarantined(), "Case 2: 8 quarantined");

  // Run clear_cache() -> set_cache_limit(0) -> set_cache_limit(prev) under MLX_AGX=0:
  alloc.clear_cache();
  const size_t prev = alloc.set_cache_limit(0);
  alloc.set_cache_limit(prev);

  {
    std::lock_guard<std::mutex> lk(MD().mu);
    CHECK(MD().wait_calls == 0,
          "Case 2: MLX_AGX=0 must do 0 Vulkan wait() calls, got %zu", MD().wait_calls);
    CHECK(MD().wait_settled_calls == 0,
          "Case 2: MLX_AGX=0 must do 0 wait_settled() calls, got %zu", MD().wait_settled_calls);
  }
  {
    std::lock_guard<std::mutex> lk(MV().mu);
    CHECK(MV().drain_for_cache_clear_calls == 0,
          "Case 2: MLX_AGX=0 must do 0 agx_bridge::drain_for_cache_clear() calls, got %zu",
          MV().drain_for_cache_clear_calls);
  }
  // Exact e201248 parity: without discard_on_release, the 2 cached buffers were
  // destroyed by clear_cache(), while the 8 quarantined buffers (which had not
  // yet drained) remain untagged and recycle normally once V_200 drains.
  CHECK(alloc.has_quarantined(),
        "Case 2: MLX_AGX=0 preserves e201248 non-waiting quarantine behavior");
  device().completions().wait(v200);
  alloc.release_quarantine(v200);
  CHECK(alloc.get_cache_memory() == 8 * kBufSize,
        "Case 2: MLX_AGX=0 never sets discard_on_release (all 8 recycle after restore), got %zu",
        alloc.get_cache_memory());

  cleanup_all_state();
  std::printf("[PASS] Case 2: MLX_AGX=0 exact e201248 parity (0 waits, 0 wait_settled, 0 discard_on_release)\n");
}

// Case 3: Original solo-6 / endurance_1mac unload order
// (free -> clear_cache() -> set_cache_limit(0) -> set_cache_limit(prev))
// with Vulkan wait REMOVED from clear_cache():
//   - clear_cache() does 0 waits
//   - set_cache_limit(0) drains V_129, tags, settles -> cache == 0,
//     quarantine == 0, dmabuf == 0 immediately at t = 0 ms.
void test_case3_solo6_unload_order() {
  auto& alloc = allocator();
  MV().agx_requested.store(true, std::memory_order_release);
  MV().reset_counters();
  MD().reset();
  unsetenv("MLX_AGX_CLEAR_CACHE_FLOOR_MB");

  alloc.set_cache_limit(kCacheLimit6_85GB);
  const uint64_t v129 = 129;
  MD().set_state(/*reserved=*/v129, /*drained=*/v129 - 1);

  std::vector<VkBuffer> model_handles;
  auto model_bufs = alloc_and_stamp(64, v129 - 1, /*pin_agx=*/true, &model_handles);
  auto tail_bufs = alloc_and_stamp(6, v129, /*pin_agx=*/false);

  // V_129 holds AgxPinnedGuard for all 64 model buffers.
  MD().add_handler(v129, [model_handles]() {
    allocator().agx_unpin_buffers(model_handles);
  });

  CHECK(alloc.exported_dmabuf_count() == 70,
        "Case 3: expected 70 exported buffers, got %zu", alloc.exported_dmabuf_count());

  // Original solo-6 / endurance_1mac unload sequence (NO explicit mx.synchronize()):
  for (auto& b : model_bufs) alloc.free(b);
  for (auto& b : tail_bufs) alloc.free(b);
  CHECK(alloc.has_quarantined(), "Case 3: all 70 freed in-flight buffers enter quarantine_");
  CHECK(alloc.get_active_memory() == 0, "Case 3: active memory 0 after free");

  // Step 1: mx.clear_cache() — MUST do 0 Vulkan waits!
  alloc.clear_cache();
  {
    std::lock_guard<std::mutex> lk(MD().mu);
    CHECK(MD().wait_calls == 0 && MD().wait_settled_calls == 0,
          "Case 3: clear_cache() must do 0 Vulkan waits (got wait=%zu, settled=%zu)",
          MD().wait_calls, MD().wait_settled_calls);
  }

  // Step 2: prev_lim = mx.set_cache_limit(0)
  const size_t prev_lim = alloc.set_cache_limit(0);
  CHECK(prev_lim == kCacheLimit6_85GB, "Case 3: prev_lim mismatch: %zu", prev_lim);
  // Step 3: mx.set_cache_limit(prev_lim)
  alloc.set_cache_limit(prev_lim);

  // Check IMMEDIATELY after set_cache_limit(prev) (t = 0 ms):
  if (alloc.has_quarantined() || alloc.get_cache_memory() != 0 ||
      alloc.exported_dmabuf_count() != 0) {
    const size_t imm_cache = alloc.get_cache_memory();
    const bool imm_q = alloc.has_quarantined();
    const size_t imm_dmabuf = alloc.exported_dmabuf_count();
    device().completions().wait(v129);
    const size_t post_wait_cache = alloc.get_cache_memory();
    alloc.release_quarantine(v129);
    const size_t post_settle_cache = alloc.get_cache_memory();
    std::fprintf(
        stderr,
        "FAIL (%s:%d): Case 3 solo-6 unload race reproduced: immediately after set_cache_limit(prev): "
        "cache=%zu B quarantined=%d dmabuf=%zu; after late V_129 wait: cache=%zu B; "
        "after V_129 settle: cache=%zu B dmabuf=%zu\n",
        __FILE__, __LINE__, imm_cache, imm_q ? 1 : 0, imm_dmabuf,
        post_wait_cache, post_settle_cache, alloc.exported_dmabuf_count());
    std::fflush(stderr);
    std::_Exit(1);
  }
  {
    std::lock_guard<std::mutex> lk(MV().mu);
    CHECK(MV().live_buffers.empty(),
          "Case 3: all 70 VkBuffers must be destroyed, %zu still live",
          MV().live_buffers.size());
    CHECK(MV().destroyed_buffers == 70,
          "Case 3: expected 70 destroyed VkBuffers, got %zu", MV().destroyed_buffers);
    CHECK(MV().bridge_destroyed_buffers == 70,
          "Case 3: expected 70 on_destroy_buffer calls, got %zu",
          MV().bridge_destroyed_buffers);
  }
  {
    std::lock_guard<std::mutex> lk(MD().mu);
    CHECK(MD().wait_calls == 1, "Case 3: set_cache_limit(0) waited once on V_129, got %zu", MD().wait_calls);
    CHECK(MD().wait_settled_calls == 1, "Case 3: set_cache_limit(0) settled V_129 tail once, got %zu", MD().wait_settled_calls);
  }

  // Trailing sync / settle tick must keep cache == 0.
  device().completions().wait(v129);
  alloc.release_quarantine(v129);
  CHECK(alloc.get_cache_memory() == 0, "Case 3: cache stays 0 after trailing sync");
  std::printf("[PASS] Case 3: solo-6 unload order (clear_cache 0 waits; set_cache_limit(0) -> 0 cache, 0 quarantine, 0 dmabuf)\n");
}

// Case 4: Active-at-start extra pass on generation_stream.
// Buffers are STILL ACTIVE (NOT in quarantine_ yet, has_quarantined() == false!)
// when set_cache_limit(0) begins, and are freed INTO quarantine_ by V_129's
// completion handler DURING comp.wait(submitted).
// set_cache_limit(0) MUST STILL drain V_129 unconditionally, re-tag them AFTER
// the wait, settle the 1-gen tail, and leave cache == 0, quarantine == 0,
// dmabuf == 0!
void test_case4_active_at_start_extra_pass() {
  auto& alloc = allocator();
  MV().agx_requested.store(true, std::memory_order_release);
  MV().reset_counters();
  MD().reset();
  unsetenv("MLX_AGX_CLEAR_CACHE_FLOOR_MB");

  alloc.set_cache_limit(kCacheLimit6_85GB);
  const uint64_t v129 = 129;
  MD().set_state(/*reserved=*/v129, /*drained=*/v129 - 1);

  // Allocate buffers that are STILL ACTIVE (held by an in-flight async pass
  // on generation_stream) when set_cache_limit(0) begins:
  //   - 24 buffers stamped with v129 - 1 (enter quarantine_ during V_129 handler,
  //     then released by wait()'s drain_through -> must be cleared in Step 4!)
  //   - 8 buffers stamped with v129 (enter quarantine_ during V_129 handler as
  //     1-gen tail -> must be re-tagged in Step 4 and settled in Step 6!)
  //   - 4 buffers stamped with 0 (freed directly into buffer_cache_ during V_129
  //     handler -> must be cleared in Step 4!)
  auto active_prev = std::make_shared<std::vector<Buffer>>(
      alloc_and_stamp(24, v129 - 1, /*pin_agx=*/false));
  auto active_tail = std::make_shared<std::vector<Buffer>>(
      alloc_and_stamp(8, v129, /*pin_agx=*/false));
  auto active_zero = std::make_shared<std::vector<Buffer>>(
      alloc_and_stamp(4, 0, /*pin_agx=*/false));

  // V_129's completion handler releases the active pass's buffers DURING comp.wait(v129).
  MD().add_handler(v129, [active_prev, active_tail, active_zero]() {
    auto& a = allocator();
    for (auto& b : *active_prev) a.free(b);
    for (auto& b : *active_tail) a.free(b);
    for (auto& b : *active_zero) a.free(b);
    active_prev->clear();
    active_tail->clear();
    active_zero->clear();
  });

  // Crucial precondition: quarantine_ is COMPLETELY EMPTY when set_cache_limit(0) begins!
  CHECK(!alloc.has_quarantined(),
        "Case 4 precondition: quarantine_ MUST be empty before set_cache_limit(0)");
  CHECK(alloc.get_active_memory() == 36 * kBufSize,
        "Case 4 precondition: all 36 buffers must still be active, got %zu",
        alloc.get_active_memory());
  CHECK(alloc.exported_dmabuf_count() == 36,
        "Case 4 precondition: 36 exported DMA-BUFs");

  // Run set_cache_limit(0) -> set_cache_limit(prev) while quarantine_ is empty:
  const size_t prev_lim = alloc.set_cache_limit(0);
  alloc.set_cache_limit(prev_lim);

  if (alloc.get_active_memory() != 0 || alloc.has_quarantined() ||
      alloc.get_cache_memory() != 0 || alloc.exported_dmabuf_count() != 0) {
    std::fprintf(
        stderr,
        "FAIL (%s:%d): Case 4 active-at-start extra pass missed: active=%zu B "
        "cache=%zu B quarantined=%d dmabuf=%zu\n",
        __FILE__, __LINE__, alloc.get_active_memory(), alloc.get_cache_memory(),
        alloc.has_quarantined() ? 1 : 0, alloc.exported_dmabuf_count());
    std::fflush(stderr);
    std::_Exit(1);
  }
  {
    std::lock_guard<std::mutex> lk(MV().mu);
    CHECK(MV().live_buffers.empty(),
          "Case 4: all 36 VkBuffers must be destroyed, %zu still live",
          MV().live_buffers.size());
    CHECK(MV().destroyed_buffers == 36,
          "Case 4: expected 36 destroyed VkBuffers, got %zu", MV().destroyed_buffers);
    CHECK(MV().bridge_destroyed_buffers == 36,
          "Case 4: expected 36 on_destroy_buffer calls, got %zu",
          MV().bridge_destroyed_buffers);
  }
  {
    std::lock_guard<std::mutex> lk(MD().mu);
    CHECK(MD().wait_calls == 1,
          "Case 4: set_cache_limit(0) must unconditionally wait on V_129 even with empty quarantine_, got %zu",
          MD().wait_calls);
    CHECK(MD().wait_settled_calls == 1,
          "Case 4: set_cache_limit(0) must settle the newly-quarantined V_129 tail, got %zu",
          MD().wait_settled_calls);
  }
  std::printf("[PASS] Case 4: active-at-start extra pass drained, re-tagged after wait, settled (0 active, 0 cache, 0 quarantine, 0 dmabuf)\n");
}

// Case 5: device_lost exception safety, discard_on_release reset on normal
// reuse, and TSan concurrent stress.
void test_case5_device_lost_reuse_reset_and_tsan() {
  auto& alloc = allocator();

  // 5a: device_lost thrown from wait() and wait_settled() must not abort
  // set_cache_limit(0); caches are still cleared and quarantined buffers stay
  // tagged so late release destroys them instead of refilling buffer_cache_.
  MV().agx_requested.store(true, std::memory_order_release);
  MV().reset_counters();
  MD().reset();
  alloc.set_cache_limit(kCacheLimit6_85GB);
  MD().set_state(/*reserved=*/500, /*drained=*/499);
  {
    std::lock_guard<std::mutex> lk(MD().mu);
    MD().throw_on_wait = true;
  }
  auto q_bufs = alloc_and_stamp(4, 500, /*pin_agx=*/false);
  auto c_bufs = alloc_and_stamp(2, 0, /*pin_agx=*/false);
  for (auto& b : c_bufs) alloc.free(b);
  for (auto& b : q_bufs) alloc.free(b);
  const size_t prev = alloc.set_cache_limit(0);
  alloc.set_cache_limit(prev);
  CHECK(alloc.get_cache_memory() == 0,
        "Case 5a: cache cleared despite wait()/wait_settled() throwing");
  // Once device recovers / settles, discard_on_release still destroys all 4 buffers.
  {
    std::lock_guard<std::mutex> lk(MD().mu);
    MD().throw_on_wait = false;
  }
  alloc.release_quarantine(500);
  CHECK(alloc.get_cache_memory() == 0 && !alloc.has_quarantined() &&
            alloc.exported_dmabuf_count() == 0,
        "Case 5a: tagged buffers destroyed on late release after device_lost");

  // 5b: Already-drained 1-gen tail settled on set_cache_limit(0) + normal reuse
  // intact (discard_on_release reset on allocation/checkout/insertion).
  MV().reset_counters();
  MD().reset();
  const uint64_t v550 = 550;
  MD().set_state(/*reserved=*/v550, /*drained=*/v550);
  auto tail_bufs = alloc_and_stamp(4, v550, /*pin_agx=*/false);
  for (auto& b : tail_bufs) alloc.free(b);
  CHECK(alloc.has_quarantined(), "Case 5b: tail quarantined");
  const size_t prev2 = alloc.set_cache_limit(0);
  alloc.set_cache_limit(prev2);
  CHECK(alloc.get_cache_memory() == 0 && !alloc.has_quarantined() &&
            alloc.exported_dmabuf_count() == 0,
        "Case 5b: already-drained tail settled to 0");
  {
    std::lock_guard<std::mutex> lk(MD().mu);
    CHECK(MD().wait_calls == 0, "Case 5b: 0 wait() calls when reserved == drained");
    CHECK(MD().wait_settled_calls == 1, "Case 5b: 1 wait_settled() call for tail");
  }
  // Normal allocate -> free -> cache reuse -> quarantine -> normal release -> reuse:
  Buffer b1 = alloc.malloc(kBufSize);
  void* ptr1 = b1.ptr();
  alloc.free(b1);
  CHECK(alloc.get_cache_memory() == kBufSize, "Case 5b: fresh free enters cache");
  Buffer b2 = alloc.malloc(kBufSize);
  CHECK(b2.ptr() == ptr1, "Case 5b: cache checkout reuses buffer");
  alloc.stamp_batch({static_cast<VulkanBuffer*>(b2.ptr())}, v550);
  alloc.free(b2);
  CHECK(alloc.has_quarantined(), "Case 5b: stamped buffer enters quarantine");
  alloc.release_quarantine(v550);
  CHECK(alloc.get_cache_memory() == kBufSize && !alloc.has_quarantined(),
        "Case 5b: normal release recycles buffer cleanly");
  cleanup_all_state();

  // 5c: Concurrent TSan stress between release_quarantine() and
  // clear_cache() / set_cache_limit(0) / set_cache_limit(prev).
  MV().agx_requested.store(true, std::memory_order_release);
  MV().reset_counters();
  MD().reset();
  std::atomic<bool> stop{false};
  std::thread releaser([&]() {
    while (!stop.load(std::memory_order_acquire)) {
      const uint64_t d = device().completions().drained_value();
      alloc.release_quarantine(d > 0 ? d - 1 : 0);
      std::this_thread::yield();
    }
  });
  for (uint64_t iter = 1; iter <= 40; ++iter) {
    const uint64_t gen = 700 + iter * 2;
    MD().set_state(/*reserved=*/gen, /*drained=*/gen - 1);
    std::vector<VkBuffer> hs;
    auto bs = alloc_and_stamp(4, gen - 1, /*pin_agx=*/true, &hs);
    auto ts = alloc_and_stamp(2, gen, /*pin_agx=*/false);
    auto active_extra = std::make_shared<std::vector<Buffer>>(
        alloc_and_stamp(2, gen, /*pin_agx=*/false));
    MD().add_handler(gen, [hs, active_extra]() {
      auto& a = allocator();
      a.agx_unpin_buffers(hs);
      for (auto& b : *active_extra) a.free(b);
      active_extra->clear();
    });
    for (auto& b : bs) alloc.free(b);
    for (auto& b : ts) alloc.free(b);
    alloc.clear_cache();
    const size_t p = alloc.set_cache_limit(0);
    alloc.set_cache_limit(p);
    CHECK(alloc.get_cache_memory() == 0, "Case 5c: iter %llu cache=%zu",
          (unsigned long long)iter, alloc.get_cache_memory());
    CHECK(!alloc.has_quarantined(), "Case 5c: iter %llu still quarantined",
          (unsigned long long)iter);
    CHECK(alloc.exported_dmabuf_count() == 0, "Case 5c: iter %llu dmabuf=%zu",
          (unsigned long long)iter, alloc.exported_dmabuf_count());
  }
  stop.store(true, std::memory_order_release);
  releaser.join();

  std::printf("[PASS] Case 5: device_lost safety + discard_on_release reuse reset + TSan concurrency stress\n");
}

} // namespace

int main(int argc, char** argv) {
  init_mock_vk_table();
  const int only = (argc >= 2) ? std::atoi(argv[1]) : 0;
  if (only == 0 || only == 1) test_case1_running_generation_clear_cache_positive_limit();
  if (only == 0 || only == 2) test_case2_mlx_agx_zero_parity();
  if (only == 0 || only == 3) test_case3_solo6_unload_order();
  if (only == 0 || only == 4) test_case4_active_at_start_extra_pass();
  if (only == 0 || only == 5) test_case5_device_lost_reuse_reset_and_tsan();
  std::printf("ALL PASS: test_unload_clear_cache (%s)\n",
              only == 0 ? "5 cases" : "filtered");
  return 0;
}
