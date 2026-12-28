// Copyright © 2026 Joshua Warren and mlx-omarchy contributors.
// Copyright © 2026 Zachary Coleman and AGX Mesh Contributors.
// SPDX-License-Identifier: MIT

#include "mlx/backend/omarchy/agx_bridge_hook.h"

#include "mlx/array.h"
#include "mlx/backend/omarchy/allocator.h"
#include "mlx/backend/omarchy/device.h"
#include "mlx/backend/omarchy/encoder.h"
#include "mlx/backend/omarchy/fused_chain.h"
#include "mlx/backend/omarchy/vulkan.h"
#include "mlx/distributed/primitives.h"
#include "mlx/fast_primitives.h"
#include "mlx/primitives.h"
#include "mlx/stream.h"

#include <dlfcn.h>
#include <sys/resource.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// Inline the plain-C ABI header from agx-mesh/mlx-agx/mlx/mlx_agx_bridge_abi.h
// (path added by CMakeLists.txt when MLX_AGX_BRIDGE_INCLUDE_DIR is set, or
// copied beside this file in the private overlay).
#include "mlx_agx_bridge_abi.h"

namespace mlx::core::omarchy::agx_bridge {

namespace {

struct ExternalSemHolder {
  VkDevice device{VK_NULL_HANDLE};
  VkSemaphore semaphore{VK_NULL_HANDLE};
  ~ExternalSemHolder() {
    if (device != VK_NULL_HANDLE && semaphore != VK_NULL_HANDLE &&
        vk::device_table().DestroySemaphore != nullptr) {
      vk::device_table().DestroySemaphore(device, semaphore, nullptr);
    }
  }
};

// Unpins AGX-touched activation VkBuffers as soon as the Vulkan submission
// waiting on AGX's completion SYNC_FD completes (via add_completed_handler,
// BEFORE release_quarantine — avoiding ExternalSemHolder's 1-generation-late
// semaphore delay that otherwise keeps 3-4 tokens of buffers live at once).
// Ownership is armed ONLY after add_completed_handler returns without throwing;
// any exception before or during registration performs zero unpins so pins stay
// held in StreamPinTracker until a subsequent drain completes.
struct AllocatorUnpin {
  void operator()(const VkBuffer* ptr, size_t cnt) const {
    allocator().agx_unpin_buffers(std::span<const VkBuffer>(ptr, cnt));
  }
};
struct AllocatorClearWritePending {
  void operator()(const VkBuffer* ptr, size_t cnt) const {
    allocator().agx_clear_write_pending_buffers(std::span<const VkBuffer>(ptr, cnt));
  }
};
using AgxPinnedGuard = StreamPinTracker<VkBuffer>::ArmedPinGuard<AllocatorUnpin>;
using AgxWriteGuard =
    StreamPinTracker<VkBuffer>::ArmedPinGuard<AllocatorClearWritePending>;

struct BridgeRuntime {
  std::mutex init_mu;
  // One-way publication. Low bits count calls using api/ctx, including
  // allocator callbacks. Clearing kOpen closes admission atomically with
  // observing the count, so shutdown cannot miss a racing acquisition.
  static constexpr unsigned kCold = 1u << 31;
  static constexpr unsigned kOpen = 1u << 30;
  std::atomic<unsigned> calls{kCold};
  void* dl_handle{nullptr};
  const MlxAgxBridgeV1* api{nullptr};
  MlxAgxBridgeContext* ctx{nullptr};
  StreamPinTracker<VkBuffer> pin_tracker;
  StreamPinTracker<VkBuffer> write_tracker;
  DmabufFdBudget fd_budget;
  EmergencyQuarantine emergency;
  std::atomic<bool> clear_faulted{false};
  std::mutex prof_mu;
  std::unordered_map<std::string, uint64_t> fallback_ops;
  std::unordered_map<std::string, uint64_t> handoff_ops;
  uint64_t zero_work_views_skipped{0};
};

BridgeRuntime& runtime() {
  // Immortal heap singleton avoids static-destruction-order crashes when
  // Device::~Device() invokes shutdown() during process exit.
  static auto* rt = new BridgeRuntime();
  return *rt;
}

void check_clear_faulted(const BridgeRuntime& rt) {
  if (rt.clear_faulted.load(std::memory_order_acquire)) {
    throw std::runtime_error(
        "[mlx-agx] previous retain or cache-clear drain failed; bridge context faulted");
  }
}

void emergency_drain_or_quarantine(
    BridgeRuntime& rt,
    uint64_t stream_id,
    std::span<const array* const> arrs,
    const char* stage) noexcept {
  rt.emergency.drain_or_quarantine(rt.clear_faulted, arrs, [&] {
    std::fprintf(
        stderr,
        "[mlx-agx] %s failed on stream %llu, fault latched, draining\n",
        stage ? stage : "op",
        static_cast<unsigned long long>(stream_id));
    return rt.api->synchronize_stream(rt.ctx, stream_id);
  });
}

void retain_stream_buffers(
    uint64_t stream_id,
    std::span<const array* const> arrs,
    std::span<const array* const> written_arrs) {
  constexpr size_t kMaxRetain = StreamPinTracker<VkBuffer>::kInlineRetainCap;
  VkBuffer written[kMaxRetain];
  size_t n_written = 0;
  for (const array* a : written_arrs) {
    if (!a || n_written >= kMaxRetain) continue;
    const auto* vb = static_cast<const VulkanBuffer*>(a->buffer().ptr());
    if (!vb || vb->buffer == VK_NULL_HANDLE) continue;
    written[n_written++] = vb->buffer;
  }
  VkBuffer candidates[kMaxRetain];
  size_t n = 0;
  for (const array* a : arrs) {
    if (!a || n >= kMaxRetain) continue;
    const auto* vb = static_cast<const VulkanBuffer*>(a->buffer().ptr());
    if (!vb || vb->buffer == VK_NULL_HANDLE || vb->inference_weight) continue;
    candidates[n++] = vb->buffer;
  }
  if (n == 0 && n_written == 0) return;
  auto& rt = runtime();
  try {
    if (n_written > 0) {
      rt.write_tracker.retain(
          stream_id,
          written,
          n_written,
          [](const VkBuffer* ptr, size_t cnt) {
            allocator().agx_mark_written_buffers(std::span<const VkBuffer>(ptr, cnt));
          },
          [](const VkBuffer* ptr, size_t cnt) {
            allocator().agx_clear_write_pending_buffers(
                std::span<const VkBuffer>(ptr, cnt));
          });
    }
    if (n > 0) {
      rt.pin_tracker.retain(
          stream_id,
          candidates,
          n,
          [](const VkBuffer* ptr, size_t cnt) {
            allocator().agx_pin_buffers(std::span<const VkBuffer>(ptr, cnt));
          },
          [](const VkBuffer* ptr, size_t cnt) {
            allocator().agx_unpin_buffers(std::span<const VkBuffer>(ptr, cnt));
          });
    }
  } catch (...) {
    // Still under the stream lock and all arrays are alive. A sticky
    // fault alone cannot prevent allocator reuse after stack unwinding.
    emergency_drain_or_quarantine(rt, stream_id, arrs, "retain");
    throw;
  }
}

template <typename EvalFn>
bool eval_and_retain(
    BridgeRuntime& rt,
    uint64_t sid,
    std::span<const array* const> arrs,
    std::span<const array* const> written_arrs,
    const char* err_msg,
    EvalFn&& eval_fn) {
  auto slk = rt.pin_tracker.lock_stream(sid);
  rt.pin_tracker.reserve_for_retain(sid, arrs.size());
  rt.write_tracker.reserve_for_retain(sid, written_arrs.size());
  int rc = 0;
  try {
    rc = eval_fn();
  } catch (...) {
    // Partial recording or a mid-op budget flush may have already referenced
    // operands before throwing. Drain or quarantine while holding StreamLock
    // and keeping all operand Data handles alive.
    emergency_drain_or_quarantine(rt, sid, arrs, "eval");
    throw;
  }
  if (rc < 0) {
    emergency_drain_or_quarantine(rt, sid, arrs, "eval");
    throw std::runtime_error(err_msg);
  }
  if (rc == 1) {
    retain_stream_buffers(sid, arrs, written_arrs);
    return true;
  }
  return false;
}

template <typename EvalFn>
bool eval_and_retain(
    BridgeRuntime& rt,
    uint64_t sid,
    std::initializer_list<const array*> arrs,
    std::initializer_list<const array*> written_arrs,
    const char* err_msg,
    EvalFn&& eval_fn) {
  return eval_and_retain(
      rt,
      sid,
      std::span<const array* const>(arrs),
      std::span<const array* const>(written_arrs),
      err_msg,
      std::forward<EvalFn>(eval_fn));
}

bool has_dmabuf_fd_headroom(
    BridgeRuntime& rt, std::span<const array* const> arrs) {
  if (rt.api->transfer_mode(rt.ctx) != MLX_AGX_MODE_DMABUF_SYNCFD) {
    return true;
  }
  constexpr size_t kMaxSeen = StreamPinTracker<VkBuffer>::kInlineRetainCap;
  const VulkanBuffer* seen_stack[kMaxSeen];
  std::vector<const VulkanBuffer*> seen_heap;
  size_t need_exports = 0u;
  for (const array* a : arrs) {
    if (!a) continue;
    const auto* vb = static_cast<const VulkanBuffer*>(a->buffer().ptr());
    if (!vb || vb->buffer == VK_NULL_HANDLE || vb->dmabuf_exported) continue;
    bool dup = false;
    const size_t stack_n = std::min(need_exports, kMaxSeen);
    for (size_t i = 0; i < stack_n; ++i) {
      if (seen_stack[i] == vb) {
        dup = true;
        break;
      }
    }
    if (!dup) {
      for (const VulkanBuffer* prev : seen_heap) {
        if (prev == vb) {
          dup = true;
          break;
        }
      }
    }
    if (dup) continue;
    if (need_exports < kMaxSeen) {
      seen_stack[need_exports] = vb;
    } else {
      seen_heap.push_back(vb);
    }
    ++need_exports;
  }
  if (need_exports == 0u) {
    return true;
  }
  return rt.fd_budget
      .check_new_exports(allocator().exported_dmabuf_count(), need_exports)
      .allowed;
}

bool has_dmabuf_fd_headroom(
    BridgeRuntime& rt, std::initializer_list<const array*> arrs) {
  return has_dmabuf_fd_headroom(rt, std::span<const array* const>(arrs));
}

inline bool agx_buffer_placement_ok(const VulkanBuffer* vb) {
  if (!vb || vb->buffer == VK_NULL_HANDLE) {
    return false;
  }
  // Refuse non-weight device_local activations (which use a separate host_shadow
  // buffer that AGX DMA-BUF does not upload/download) and any weight whose
  // host_shadow has un-uploaded host mutations.
  if (vb->device_local) {
    if (!vb->inference_weight ||
        allocator().buffer_stamp_snapshot(vb).host_dirty) {
      return false;
    }
  }
  return true;
}

inline uint16_t f32_to_bf16_rne(float v) {
  uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  if ((bits & 0x7fffffffu) > 0x7f800000u) {
    return static_cast<uint16_t>((bits >> 16) | 0x0040u);
  }
  const uint32_t lsb = (bits >> 16) & 1u;
  return static_cast<uint16_t>((bits + 0x7fffu + lsb) >> 16);
}

int to_agx_dtype(Dtype dt) {
  if (dt == float32) {
    return MLX_AGX_DTYPE_F32;
  }
  if (dt == bfloat16) {
    return MLX_AGX_DTYPE_BF16;
  }
  if (dt == float16) {
    return MLX_AGX_DTYPE_F16;
  }
  if (dt == uint32) {
    return MLX_AGX_DTYPE_U32;
  }
  return MLX_AGX_DTYPE_UNKNOWN;
}

bool fill_buffer_desc(const array& arr, bool immutable, MlxAgxBufferDesc* out) {
  if (!arr.flags().row_contiguous) {
    return false;
  }
  const auto* vb = static_cast<const VulkanBuffer*>(arr.buffer().ptr());
  if (!agx_buffer_placement_ok(vb)) {
    return false;
  }
  out->buf_id = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(vb->buffer));
  out->cpu_ptr = vb->data;
  out->alloc_bytes = vb->size;
  out->byte_offset = arr.offset();
  out->view_bytes = arr.nbytes();
  // Only mark buffers whose allocator provenance is inference_weight as
  // immutable so recycled buffer_cache_ allocations are never mislabeled (§5).
  out->is_immutable = (immutable && vb->inference_weight) ? 1 : 0;
  out->is_device_local = vb->device_local ? 1 : 0;
  return true;
}

// Vulkan callback 1: lazily export a DMA-BUF fd for a live VulkanBuffer.
// Reserves FD headroom below RLIMIT_NOFILE so low hard limits (e.g. 1024/4096)
// fall back cleanly to Vulkan instead of starving SYNC_FD handoffs.
int cb_export_dmabuf(void* /*user_ctx*/, uint64_t buf_id) {
  auto& dt = vk::device_table();
  if (!dt.GetMemoryFdKHR) {
    return -ENOTSUP;
  }
  auto vk_buf = reinterpret_cast<VkBuffer>(static_cast<uintptr_t>(buf_id));
  VulkanBuffer* vb = allocator().lookup_buffer_handle(vk_buf);
  if (!vb || vb->memory == VK_NULL_HANDLE) {
    return -ENOENT;
  }
  const bool is_new_export = !vb->dmabuf_exported;
  if (is_new_export) {
    const auto dec =
        runtime().fd_budget.check_new_export(allocator().exported_dmabuf_count());
    if (!dec.allowed) {
      static std::atomic<bool> warned_cap{false};
      if (!warned_cap.exchange(true, std::memory_order_relaxed)) {
        std::fprintf(
            stderr,
            "[mlx-agx] DMA-BUF export cap reached (open_fds~%zu >= cap=%zu for RLIMIT_NOFILE=%zu); "
            "reserving FD headroom for SYNC_FD and falling back to Vulkan\n",
            dec.open_fds_est,
            dec.cap,
            dec.soft_limit);
      }
      return -EMFILE;
    }
  }
  VkMemoryGetFdInfoKHR info{};
  info.sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR;
  info.memory = vb->memory;
  info.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
  int fd = -1;
  errno = 0;
  const VkResult vr = dt.GetMemoryFdKHR(device().handle(), &info, &fd);
  if (vr != VK_SUCCESS || fd < 0) {
    const int err = errno ? errno : EMFILE;
    static std::atomic<bool> warned_vk{false};
    if (!warned_vk.exchange(true, std::memory_order_relaxed)) {
      std::fprintf(
          stderr,
          "[mlx-agx] vkGetMemoryFdKHR failed (VkResult=%d errno=%d %s); "
          "check RLIMIT_NOFILE — falling back to Vulkan\n",
          static_cast<int>(vr),
          err,
          std::strerror(err));
    }
    return -err;
  }
  runtime().fd_budget.observe_returned_fd(fd);
  allocator().mark_dmabuf_exported(vk_buf);
  return fd;
}

// Vulkan callback 2: flush open Vulkan work on `stream_id` and export a binary
// SYNC_FD representing its completion.
int cb_vk_flush_export_sync_fd(void* /*user_ctx*/, uint64_t stream_id) {
  Stream s(static_cast<int>(stream_id), mlx::core::Device(mlx::core::Device::gpu));
  auto& enc = get_command_encoder(s);
  // Must check BOTH synchronized() and idle(): a stream with a queued
  // Event::wait or completed_handler has node_count_ == 0 (synchronized() == true)
  // while still holding pending semaphore waits that AGX must observe (§2).
  if (enc.synchronized() && enc.idle()) {
    return -2; // Truly idle: no in-flight work, no recorded nodes, no queued waits/signals.
  }
  auto& dt = vk::device_table();
  if (!dt.GetSemaphoreFdKHR) {
    enc.synchronize("agx_handoff_no_syncfd");
    return -2;
  }

  VkExportSemaphoreCreateInfo export_ci{};
  export_ci.sType = VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO;
  export_ci.handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
  VkSemaphoreCreateInfo sem_ci{};
  sem_ci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
  sem_ci.pNext = &export_ci;
  auto holder = std::make_shared<ExternalSemHolder>();
  holder->device = device().handle();
  if (dt.CreateSemaphore(
          device().handle(), &sem_ci, nullptr, &holder->semaphore) !=
      VK_SUCCESS) {
    return -1;
  }

  // Ensure any deferred producer signal feeding a queued wait_semaphore is
  // submitted before this stream commits its wait + binary signal export.
  omarchy::flush_deferred_signal_encoders();
  // Binary semaphore: timeline submit info ignores value 0 per Vulkan 1.2 spec.
  enc.add_semaphore_signal(holder->semaphore, 0, holder);
  enc.commit("agx_vk_to_agx_handoff");

  VkSemaphoreGetFdInfoKHR get_fd{};
  get_fd.sType = VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR;
  get_fd.semaphore = holder->semaphore;
  get_fd.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
  int fd = -1;
  if (dt.GetSemaphoreFdKHR(device().handle(), &get_fd, &fd) != VK_SUCCESS) {
    return -1;
  }
  return fd;
}

// Vulkan callback 3: import an AGX completion SYNC_FD into a binary semaphore
// and enqueue a GPU-side wait on `stream_id` (zero CPU stall).
int cb_vk_enqueue_wait_sync_fd(
    void* /*user_ctx*/, uint64_t stream_id, int sync_fd) {
  auto& dt = vk::device_table();
  if (sync_fd < 0 || !dt.ImportSemaphoreFdKHR) {
    if (sync_fd >= 0) {
      ::close(sync_fd);
    }
    return -1;
  }

  VkSemaphoreCreateInfo sem_ci{};
  sem_ci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
  auto holder = std::make_shared<ExternalSemHolder>();
  holder->device = device().handle();
  if (dt.CreateSemaphore(
          device().handle(), &sem_ci, nullptr, &holder->semaphore) !=
      VK_SUCCESS) {
    ::close(sync_fd);
    return -1;
  }

  VkImportSemaphoreFdInfoKHR imp{};
  imp.sType = VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR;
  imp.semaphore = holder->semaphore;
  imp.flags = VK_SEMAPHORE_IMPORT_TEMPORARY_BIT;
  imp.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
  imp.fd = sync_fd;
  if (dt.ImportSemaphoreFdKHR(device().handle(), &imp) != VK_SUCCESS) {
    ::close(sync_fd);
    return -1;
  }

  // Unpin AGX-pinned activation VkBuffers ONLY after add_completed_handler
  // registration succeeds (noexcept commit + arm). If any step throws before or
  // during handler registration, guard remains unarmed and StreamPinTracker
  // keeps all staged pins held until a subsequent drain completes.
  Stream s(static_cast<int>(stream_id), mlx::core::Device(mlx::core::Device::gpu));
  auto& enc = get_command_encoder(s);
  enc.add_semaphore_wait(holder->semaphore, 0, holder);

  auto guard = std::make_shared<AgxPinnedGuard>(
      AllocatorUnpin{}, &runtime().pin_tracker, stream_id);
  auto write_guard = std::make_shared<AgxWriteGuard>(
      AllocatorClearWritePending{}, &runtime().write_tracker, stream_id);
  auto peeked = runtime().pin_tracker.peek_handoff_buffers(stream_id);
  auto peeked_writes = runtime().write_tracker.peek_handoff_buffers(stream_id);
  guard->bufs = std::move(peeked.bufs);
  write_guard->bufs = std::move(peeked_writes.bufs);
  if (!guard->bufs.empty() || !write_guard->bufs.empty()) {
    enc.add_completed_handler([guard, write_guard]() {
      // Clear pending-write refcounts BEFORE releasing pin counts so a
      // concurrently freed buffer cannot recycle while write_pending > 0.
      write_guard->on_complete();
      guard->on_complete();
    });
  }
  runtime().pin_tracker.commit_handoff_buffers(peeked);
  runtime().write_tracker.commit_handoff_buffers(peeked_writes);
  write_guard->arm();
  guard->arm();
  return 0;
}

// Vulkan callback 4: synchronous drain fallback when SYNC_FD is unavailable.
int cb_vk_wait_stream_idle(void* /*user_ctx*/, uint64_t stream_id) {
  Stream s(static_cast<int>(stream_id), mlx::core::Device(mlx::core::Device::gpu));
  get_command_encoder(s).synchronize("agx_vk_wait_idle");
  return 0;
}

bool layer_ops_requested() {
  static const bool on = [] {
    const char* e = std::getenv("MLX_AGX_LAYER_OPS");
    return e != nullptr && std::strcmp(e, "1") == 0;
  }();
  return on;
}

bool fallback_profile_enabled() {
  static const bool on = [] {
    const char* e = std::getenv("MLX_AGX_FALLBACK_PROFILE");
    return e != nullptr && std::strcmp(e, "1") == 0;
  }();
  return on;
}

bool env_flag_set(const char* name) {
  const char* e = std::getenv(name);
  return e != nullptr && std::strcmp(e, "1") == 0;
}

bool is_prefill_shape(const array& a) {
  return (a.ndim() == 3 && a.shape(1) > 4) ||
      (a.ndim() >= 4 &&
       ((a.shape(1) >= 2 && a.shape(-2) > 4) ||
        (a.shape(1) > 4 && a.shape(-2) >= 2)));
}

bool create_bridge(BridgeRuntime& rt) {
  // Raise soft RLIMIT_NOFILE up to hard limit (capped at 65536) because
  // mlx_lm.utils lowers it to (2048, 4096) on import, while Vulkan external
  // DMA-BUF allocations retain an internal fd per VkDeviceMemory.
  struct rlimit rl {};
  if (::getrlimit(RLIMIT_NOFILE, &rl) == 0 && rl.rlim_cur < rl.rlim_max) {
    rl.rlim_cur = std::min<rlim_t>(rl.rlim_max, 65536u);
    (void)::setrlimit(RLIMIT_NOFILE, &rl);
  }

  const char* lib_path = std::getenv("MLX_AGX_LIB");
  if (!lib_path || lib_path[0] == '\0') {
    lib_path = "libmlx-agx.so";
  }
  const char* pack_path = std::getenv("MLX_AGX_PACK");
  if (!pack_path || pack_path[0] == '\0') {
    std::fprintf(
        stderr,
        "[mlx-agx] MLX_AGX=1 set but MLX_AGX_PACK is unset; falling back to Vulkan\n");
    return false;
  }

  rt.dl_handle = ::dlopen(lib_path, RTLD_NOW | RTLD_LOCAL);
  if (!rt.dl_handle) {
    std::fprintf(
        stderr,
        "[mlx-agx] dlopen(%s) failed: %s; falling back to Vulkan\n",
        lib_path,
        ::dlerror());
    return false;
  }

  using GetBridgeFn = const MlxAgxBridgeV1* (*)();
  auto fn = reinterpret_cast<GetBridgeFn>(
      ::dlsym(rt.dl_handle, "mlx_agx_bridge_v1"));
  if (!fn) {
    std::fprintf(
        stderr,
        "[mlx-agx] missing mlx_agx_bridge_v1 symbol; falling back to Vulkan\n");
    ::dlclose(rt.dl_handle);
    rt.dl_handle = nullptr;
    return false;
  }

  const MlxAgxBridgeV1* api = fn();
  if (!api || api->abi_version != MLX_AGX_BRIDGE_ABI_VERSION ||
      api->struct_size != sizeof(MlxAgxBridgeV1)) {
    std::fprintf(
        stderr,
        "[mlx-agx] bridge ABI mismatch (got abi=%u size=%u, expected abi=%u size=%zu); "
        "falling back to Vulkan\n",
        api ? api->abi_version : 0u,
        api ? api->struct_size : 0u,
        MLX_AGX_BRIDGE_ABI_VERSION,
        sizeof(MlxAgxBridgeV1));
    ::dlclose(rt.dl_handle);
    rt.dl_handle = nullptr;
    return false;
  }

  MlxAgxVulkanCallbacks cbs{};
  cbs.user_ctx = nullptr;
  cbs.export_dmabuf = cb_export_dmabuf;
  cbs.vk_flush_export_sync_fd = cb_vk_flush_export_sync_fd;
  cbs.vk_enqueue_wait_sync_fd = cb_vk_enqueue_wait_sync_fd;
  cbs.vk_wait_stream_idle = cb_vk_wait_stream_idle;

  // Chip identity and tuning are queried directly from agx-runtime (chips.def)
  // inside libmlx-agx.so via ba_get_chip() / ba_get_tuning().
  rt.ctx = api->create(pack_path, 0u, 0u, &cbs);
  if (!rt.ctx) {
    std::fprintf(
        stderr,
        "[mlx-agx] bridge create failed for pack %s; falling back to Vulkan\n",
        pack_path);
    ::dlclose(rt.dl_handle);
    rt.dl_handle = nullptr;
    return false;
  }
  rt.api = api;
  return true;
}

// Never wait for init_mu under the allocator lock. A destroy notification
// may even be nested inside a call draining Vulkan completions. Keep taking
// those notifications until the last user leaves (handle reuse).
class BridgeCall {
 public:
  enum class Kind { Existing, Destroy };

  explicit BridgeCall(BridgeRuntime& rt, Kind kind = Kind::Existing)
      : BridgeCall(rt, rt.calls.load(std::memory_order_relaxed), kind) {}

  static BridgeCall for_eval(BridgeRuntime& rt) {
    unsigned n = rt.calls.load(std::memory_order_relaxed);
    if (n == BridgeRuntime::kCold) {
      std::lock_guard lk(rt.init_mu);
      n = rt.calls.load(std::memory_order_relaxed);
      if (n == BridgeRuntime::kCold) {
        n = create_bridge(rt) ? BridgeRuntime::kOpen : 0;
        rt.calls.store(n, std::memory_order_release);
      }
    }
    return BridgeCall(rt, n, Kind::Existing);
  }

  ~BridgeCall() {
    if (rt_ && rt_->calls.fetch_sub(1, std::memory_order_release) == 1) {
      rt_->calls.notify_all();
    }
  }
  BridgeCall(const BridgeCall&) = delete;
  BridgeCall& operator=(const BridgeCall&) = delete;
  explicit operator bool() const { return rt_ != nullptr; }

 private:
  BridgeCall(BridgeRuntime& rt, unsigned n, Kind kind) {
    while ((n & BridgeRuntime::kOpen) ||
           (kind == Kind::Destroy && n != 0 && n != BridgeRuntime::kCold)) {
      if (rt.calls.compare_exchange_weak(n, n + 1, std::memory_order_acquire,
                                        std::memory_order_relaxed)) {
        rt_ = &rt;
        break;
      }
    }
  }

  BridgeRuntime* rt_{nullptr};
};

} // namespace

bool requested() {
  static const bool on = [] {
    const char* e = std::getenv("MLX_AGX");
    return e != nullptr && std::strcmp(e, "1") == 0;
  }();
  return on;
}

bool active() {
  if (!requested()) {
    return false;
  }
  return runtime().calls.load(std::memory_order_acquire) & BridgeRuntime::kOpen;
}

void on_destroy_buffer(VkBuffer buffer) {
  if (!requested() || buffer == VK_NULL_HANDLE) {
    return;
  }
  auto& rt = runtime();
  if (BridgeCall call{rt, BridgeCall::Kind::Destroy}) {
    rt.api->on_buffer_destroy(
        rt.ctx, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(buffer)));
  }
}

bool try_eval_primitive(array& arr, const Stream& stream) {
  if (!requested()) {
    return false;
  }
  auto& rt = runtime();
  check_clear_faulted(rt);
  auto call = BridgeCall::for_eval(rt);
  if (!call) return false;
  if (!arr.has_primitive()) {
    return false;
  }

  // Thin-slice dispatch: affine 4-bit group-64 transposed QuantizedMatmul.
  if (auto* qmm = dynamic_cast<QuantizedMatmul*>(&arr.primitive())) {
    if (!arr.siblings().empty()) {
      return false;
    }
    const auto& inputs = arr.inputs();
    if (inputs.size() != 4) {
      return false;
    }
    const array& x = inputs[0];
    const array& w = inputs[1];
    const array& scales = inputs[2];
    const array& biases = inputs[3];
    if (x.ndim() < 1 || w.ndim() != 2 || scales.ndim() != 2 ||
        biases.ndim() != 2 || w.dtype() != uint32) {
      return false;
    }
    const int dt = to_agx_dtype(arr.dtype());
    if (dt == MLX_AGX_DTYPE_UNKNOWN || x.dtype() != arr.dtype() ||
        scales.dtype() != arr.dtype() || biases.dtype() != arr.dtype()) {
      return false;
    }

    const int64_t k = x.shape(-1);
    const int64_t n = w.shape(0);
    // Verify primitive parameters match affine 4-bit or 8-bit g64 transpose via state().
    const auto [group_size, bits, mode, transpose] = qmm->state();
    if (mode != QuantizationMode::Affine || (bits != 4 && bits != 8) ||
        group_size != 64 || !transpose) {
      return false;
    }
    if (bits == 8 && env_flag_set("MLX_AGX_NO_Q8")) {
      return false;
    }
    if ((x.offset() & 15u) != 0u || (w.offset() & 7u) != 0u) {
      return false;
    }
    const int64_t elems_per_word = 32 / bits;
    if (k <= 0 || (k % 64) != 0 || n <= 0 || w.shape(1) != k / elems_per_word ||
        scales.shape(0) != n || scales.shape(1) != k / 64 ||
        biases.shape(0) != n || biases.shape(1) != k / 64) {
      return false;
    }
    const uint32_t m = static_cast<uint32_t>(x.size() / static_cast<size_t>(k));
    if (m == 0u || m > 4u) {
      return false;
    }

    // Validate input buffers BEFORE allocating output storage so unsupported
    // views fall back to Vulkan cleanly with zero wasted allocations.
    MlxAgxQmmDesc desc{};
    desc.m = m;
    desc.n = static_cast<uint32_t>(n);
    desc.k = static_cast<uint32_t>(k);
    desc.bits = static_cast<uint32_t>(bits);
    desc.group_size = 64u;
    desc.transpose = 1;
    desc.dtype = dt;
    if (!fill_buffer_desc(x, false, &desc.x) ||
        !fill_buffer_desc(w, true, &desc.w) ||
        !fill_buffer_desc(scales, true, &desc.scales) ||
        !fill_buffer_desc(biases, true, &desc.biases)) {
      return false;
    }
    if (rt.api->transfer_mode(rt.ctx) == MLX_AGX_MODE_STAGED_UMA) {
      if (desc.x.is_device_local || !desc.x.cpu_ptr ||
          desc.w.is_device_local || !desc.w.cpu_ptr ||
          desc.scales.is_device_local || !desc.scales.cpu_ptr ||
          desc.biases.is_device_local || !desc.biases.cpu_ptr) {
        return false;
      }
    }

    arr.set_data(allocator::malloc(arr.nbytes()));
    if (!fill_buffer_desc(arr, false, &desc.out)) {
      return false;
    }

    const uint64_t sid = static_cast<uint64_t>(stream.index);
    return eval_and_retain(
        rt,
        sid,
        {&x, &w, &scales, &biases, &arr},
        {&arr},
        "[mlx-agx] QuantizedMatmul AGX execution failed",
        [&] { return rt.api->try_eval_qmm(rt.ctx, sid, &desc); });
  }

  // MoE affine 4-bit GatherQMM (SwitchGLU experts in Qwen3.6/Qwen3-MoE).
  if (auto* gqmm = dynamic_cast<GatherQMM*>(&arr.primitive())) {
    if (!rt.api->try_eval_gather_qmm || !arr.siblings().empty() ||
        env_flag_set("MLX_AGX_NO_GATHER_QMM")) {
      return false;
    }
    const auto [group_size, bits, mode, transpose, left_sorted, right_sorted] =
        gqmm->state();
    (void)left_sorted;
    // Keep prefill MoE (sorted_indices=true / num_batches > 64) 100% on Vulkan
    // so prefill stays identical to stock and incurs zero Vulkan<->AGX handoffs.
    if (mode != QuantizationMode::Affine || !transpose || bits != 4 ||
        group_size != 64 || right_sorted) {
      return false;
    }
    const auto& inputs = arr.inputs();
    if (inputs.size() != 6) {
      return false;
    }
    const array& x = inputs[0];
    const array& w = inputs[1];
    const array& scales = inputs[2];
    const array& biases = inputs[3];
    const array& lhs = inputs[4];
    const array& rhs = inputs[5];
    if (x.ndim() < 2 || w.ndim() != 3 || scales.ndim() != 3 ||
        biases.ndim() != 3 || lhs.shape() != rhs.shape() ||
        lhs.dtype() != uint32 || rhs.dtype() != uint32 ||
        w.dtype() != uint32) {
      return false;
    }
    const int dt = to_agx_dtype(arr.dtype());
    if (dt != MLX_AGX_DTYPE_F32 && dt != MLX_AGX_DTYPE_BF16 &&
        dt != MLX_AGX_DTYPE_F16) {
      return false;
    }
    if (x.dtype() != arr.dtype() || scales.dtype() != arr.dtype() ||
        biases.dtype() != arr.dtype()) {
      return false;
    }
    const int64_t m = x.shape(-2);
    const int64_t k = x.shape(-1);
    const int64_t num_experts = w.shape(0);
    const int64_t n = w.shape(1);
    const size_t num_batches = rhs.size();
    if (m <= 0 || m > 4 || n <= 0 || k <= 0 || (k % 64) != 0 ||
        num_experts <= 0 || num_batches == 0 || num_batches > 64 ||
        (rhs.ndim() >= 2 && rhs.shape(-2) > 4) ||
        (x.offset() & 15u) != 0u || (w.offset() & 7u) != 0u ||
        w.shape(2) * 8 != k || scales.shape(0) != num_experts ||
        scales.shape(1) != n || scales.shape(2) * 64 != k ||
        biases.shape() != scales.shape() ||
        arr.size() != num_batches * static_cast<size_t>(m * n)) {
      return false;
    }
    // lhs_idx is either contiguous or a broadcast scalar (all strides == 0,
    // which SwitchGLU uses for gate_proj / up_proj when sharing one token vector).
    bool lhs_bcast = false;
    if (!lhs.flags().row_contiguous) {
      bool all_zero = true;
      for (auto st_v : lhs.strides()) {
        if (st_v != 0) {
          all_zero = false;
          break;
        }
      }
      if (!all_zero) {
        return false;
      }
      lhs_bcast = true;
    }

    MlxAgxGatherQmmDesc desc{};
    desc.m = static_cast<uint32_t>(m);
    desc.n = static_cast<uint32_t>(n);
    desc.k = static_cast<uint32_t>(k);
    desc.num_experts = static_cast<uint32_t>(num_experts);
    desc.num_batches = static_cast<uint32_t>(num_batches);
    desc.bits = 4u;
    desc.group_size = 64u;
    desc.transpose = 1;
    desc.lhs_is_broadcast = lhs_bcast ? 1 : 0;
    desc.dtype = dt;
    if (!fill_buffer_desc(x, false, &desc.x) ||
        !fill_buffer_desc(w, true, &desc.w) ||
        !fill_buffer_desc(scales, true, &desc.scales) ||
        !fill_buffer_desc(biases, true, &desc.biases) ||
        !fill_buffer_desc(rhs, false, &desc.rhs_idx)) {
      return false;
    }
    if (lhs_bcast) {
      const auto* lvb = static_cast<const VulkanBuffer*>(lhs.buffer().ptr());
      if (!agx_buffer_placement_ok(lvb)) return false;
      desc.lhs_idx.buf_id = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(lvb->buffer));
      desc.lhs_idx.cpu_ptr = lvb->data;
      desc.lhs_idx.alloc_bytes = lvb->size;
      desc.lhs_idx.byte_offset = lhs.offset();
      desc.lhs_idx.view_bytes = sizeof(uint32_t);
      desc.lhs_idx.is_immutable = 0;
      desc.lhs_idx.is_device_local = lvb->device_local ? 1 : 0;
    } else if (!fill_buffer_desc(lhs, false, &desc.lhs_idx)) {
      return false;
    }

    arr.set_data(allocator::malloc(arr.nbytes()));
    if (!fill_buffer_desc(arr, false, &desc.out)) {
      return false;
    }
    const uint64_t sid = static_cast<uint64_t>(stream.index);
    return eval_and_retain(
        rt,
        sid,
        {&x, &w, &scales, &biases, &lhs, &rhs, &arr},
        {&arr},
        "[mlx-agx] GatherQMM AGX execution failed",
        [&] { return rt.api->try_eval_gather_qmm(rt.ctx, sid, &desc); });
  }

  // Multi-output GatedDeltaUpdate (L=1 decode, 2 outputs: [out, final_state]).
  // Handled BEFORE the single-output siblings check below.
  if (auto* gdn = dynamic_cast<fast::GatedDeltaUpdate*>(&arr.primitive())) {
    if (!layer_ops_requested() || !rt.api->try_eval_gdn_decode ||
        rt.api->transfer_mode(rt.ctx) != MLX_AGX_MODE_DMABUF_SYNCFD ||
        env_flag_set("MLX_AGX_NO_GDN")) {
      return false;
    }
    auto outputs = arr.outputs();
    if (outputs.size() != 2) {
      return false;
    }
    const bool raw_gates = gdn->raw_gates();
    const auto& inputs = arr.inputs();
    if (inputs.size() != (raw_gates ? 8u : 6u)) {
      return false; // Masked or unexpected input arity falls back to Vulkan.
    }
    const array& q = inputs[0];
    const array& k = inputs[1];
    const array& v = inputs[2];
    const array& a_or_g = inputs[3];
    const array& b_or_beta = inputs[4];
    const array& h0 = raw_gates ? inputs[7] : inputs[5];
    if (q.ndim() != 4 || k.ndim() != 4 || v.ndim() != 4 || h0.ndim() != 4 ||
        q.shape(1) != 1 || k.shape(1) != 1 || v.shape(1) != 1 ||
        q.shape(0) != k.shape(0) || q.shape(0) != v.shape(0) ||
        q.shape(0) != h0.shape(0) || q.shape(2) != k.shape(2) ||
        v.shape(2) != h0.shape(1) || q.shape(2) <= 0 || v.shape(2) <= 0 ||
        (v.shape(2) % q.shape(2)) != 0 || q.shape(3) != 128 || k.shape(3) != 128 ||
        v.shape(3) != 128 || h0.shape(2) != 128 || h0.shape(3) != 128) {
      return false;
    }
    const bool state_bf16 = (h0.dtype() == bfloat16);
    if (q.dtype() != bfloat16 || k.dtype() != bfloat16 || v.dtype() != bfloat16 ||
        a_or_g.dtype() != bfloat16 || b_or_beta.dtype() != bfloat16 ||
        (!state_bf16 && h0.dtype() != float32) || outputs[0].dtype() != bfloat16 ||
        outputs[1].dtype() != h0.dtype()) {
      return false;
    }
    // AGX GDN decode supports scalar-per-head decay/beta only ([B, 1, Hv]).
    // Refuse per-channel T=1 decay explicitly rather than falling back to
    // omarchy's scalar-by-head gated_delta_decode shader (C.11).
    if (!raw_gates && a_or_g.ndim() == 4) {
      throw std::invalid_argument(
          "[mlx-agx] GatedDeltaUpdate T=1 per-channel decay (g.ndim()==4) is unsupported");
    }
    const int64_t expected_gate_elems =
        static_cast<int64_t>(q.shape(0)) * static_cast<int64_t>(v.shape(2));
    if (a_or_g.ndim() != 3 || b_or_beta.ndim() != 3 ||
        a_or_g.shape(0) != q.shape(0) || a_or_g.shape(1) != 1 ||
        a_or_g.shape(2) != v.shape(2) ||
        b_or_beta.shape(0) != q.shape(0) || b_or_beta.shape(1) != 1 ||
        b_or_beta.shape(2) != v.shape(2) ||
        static_cast<int64_t>(a_or_g.size()) != expected_gate_elems ||
        static_cast<int64_t>(b_or_beta.size()) != expected_gate_elems ||
        !q.flags().row_contiguous || !k.flags().row_contiguous ||
        !v.flags().row_contiguous || !a_or_g.flags().row_contiguous ||
        !b_or_beta.flags().row_contiguous || !h0.flags().row_contiguous) {
      return false;
    }
    MlxAgxGdnDecodeDesc desc{};
    desc.batch = static_cast<uint32_t>(q.shape(0));
    desc.hk = static_cast<uint32_t>(q.shape(2));
    desc.hv = static_cast<uint32_t>(v.shape(2));
    desc.dk = 128u;
    desc.dv = 128u;
    desc.raw_gates = raw_gates ? 1 : 0;
    desc.state_is_bf16 = state_bf16 ? 1 : 0;
    if (!fill_buffer_desc(q, false, &desc.q) ||
        !fill_buffer_desc(k, false, &desc.k) ||
        !fill_buffer_desc(v, false, &desc.v) ||
        !fill_buffer_desc(a_or_g, false, &desc.a_or_g) ||
        !fill_buffer_desc(b_or_beta, false, &desc.b_or_beta) ||
        !fill_buffer_desc(h0, false, &desc.s_in)) {
      return false;
    }
    if (raw_gates) {
      const array& a_log = inputs[5];
      const array& dt_bias = inputs[6];
      if (dt_bias.dtype() != bfloat16 ||
          (a_log.dtype() != bfloat16 && a_log.dtype() != float32)) {
        return false;
      }
      desc.alog_is_f32 = (a_log.dtype() == float32) ? 1 : 0;
      if (!fill_buffer_desc(a_log, true, &desc.a_log) ||
          !fill_buffer_desc(dt_bias, true, &desc.dt_bias)) {
        return false;
      }
    }
    outputs[0].set_data(allocator::malloc(outputs[0].nbytes()));
    outputs[1].set_data(allocator::malloc(outputs[1].nbytes()));
    if (!fill_buffer_desc(outputs[0], false, &desc.y_out) ||
        !fill_buffer_desc(outputs[1], false, &desc.s_out)) {
      return false;
    }
    const uint64_t sid = static_cast<uint64_t>(stream.index);
    auto run_gdn = [&] { return rt.api->try_eval_gdn_decode(rt.ctx, sid, &desc); };
    if (raw_gates) {
      return eval_and_retain(
          rt,
          sid,
          {&q, &k, &v, &a_or_g, &b_or_beta, &inputs[5], &inputs[6], &h0,
           &outputs[0], &outputs[1]},
          {&outputs[0], &outputs[1]},
          "[mlx-agx] GatedDeltaUpdate AGX execution failed",
          run_gdn);
    }
    return eval_and_retain(
        rt,
        sid,
        {&q, &k, &v, &a_or_g, &b_or_beta, &h0, &outputs[0], &outputs[1]},
        {&outputs[0], &outputs[1]},
        "[mlx-agx] GatedDeltaUpdate AGX execution failed",
        run_gdn);
  }

  // Multi-output fast::GdnConvUpdate (2 outputs: [out, state_out]).
  // Zero-shader decomposition inside the open AGX CDM stream:
  //   1. concat(in_state, in_x) -> conv_in [B, K, C] (2 copy_strided dispatches)
  //   2. copy_strided(conv_in[:, 1:K, :]) -> state_out [B, K-1, C] (1 dispatch)
  //   3. conv_dw1d(conv_in, in_w) -> conv_out [B, 1, C] (B dispatches)
  //   4. if activates(): elemwise(SILU, conv_out) -> act_out (1 dispatch)
  //   5. if qk_key_dim() > 0: per-batch rmsnorm(has_weight=0) on Q+K +
  //      elemwise(MUL, BCAST_SCALAR) for Q*scale_q & K*scale_k + copy_strided V.
  if (auto* gcu = dynamic_cast<fast::GdnConvUpdate*>(&arr.primitive())) {
    if (!layer_ops_requested() ||
        rt.api->transfer_mode(rt.ctx) != MLX_AGX_MODE_DMABUF_SYNCFD ||
        env_flag_set("MLX_AGX_NO_GDN") ||
        env_flag_set("MLX_AGX_NO_GDN_CONV")) {
      return false;
    }
    const bool do_act = gcu->activates();
    const int qk_key_dim = gcu->qk_key_dim();
    if (!rt.api->try_eval_concat || !rt.api->try_eval_copy_strided ||
        !rt.api->try_eval_conv_dw1d) {
      return false;
    }
    if ((do_act || qk_key_dim > 0) && !rt.api->try_eval_elemwise) {
      return false;
    }
    if (qk_key_dim > 0 && !rt.api->try_eval_rmsnorm) {
      return false;
    }
    auto outputs = arr.outputs();
    const auto& inputs = arr.inputs();
    if (outputs.size() != 2 || inputs.size() != 3) {
      return false;
    }
    const array& in_state = inputs[0];
    const array& in_x = inputs[1];
    const array& in_w = inputs[2];
    if (in_state.dtype() != bfloat16 || in_x.dtype() != bfloat16 ||
        in_w.dtype() != bfloat16 || outputs[0].dtype() != bfloat16 ||
        outputs[1].dtype() != bfloat16 ||
        in_state.ndim() != 3 || in_x.ndim() != 3 || in_w.ndim() != 3) {
      return false;
    }
    const int64_t B = in_x.shape(0);
    const int64_t T = in_x.shape(1);
    const int64_t C = in_x.shape(2);
    const int64_t K = in_w.shape(1);
    if (B < 1 || B > 4 || T != 1 || C <= 0 || K < 2 || K > 16 ||
        in_state.shape(0) != B || in_state.shape(1) != K - 1 ||
        in_state.shape(2) != C || in_w.shape(0) != C || in_w.shape(2) != 1 ||
        outputs[0].shape() != in_x.shape() ||
        outputs[1].shape() != in_state.shape() ||
        static_cast<size_t>(B) * static_cast<size_t>(K) * static_cast<size_t>(C) > 65536u ||
        !in_state.flags().row_contiguous || !in_x.flags().row_contiguous ||
        !in_w.flags().row_contiguous ||
        (in_state.offset() & 1) != 0 || (in_x.offset() & 1) != 0 ||
        (in_w.offset() & 1) != 0) {
      return false;
    }
    if (qk_key_dim < 0) {
      return false;
    }
    if (qk_key_dim > 0) {
      if ((qk_key_dim % 128) != 0 || (C % 128) != 0 ||
          2 * static_cast<int64_t>(qk_key_dim) > C ||
          ((B * C) % 256) != 0) {
        return false;
      }
    }
    MlxAgxBufferDesc st_desc{}, x_desc{}, w_desc{};
    if (!fill_buffer_desc(in_state, false, &st_desc) ||
        !fill_buffer_desc(in_x, false, &x_desc) ||
        !fill_buffer_desc(in_w, true, &w_desc)) {
      return false;
    }

    // Early DMA-BUF FD pre-check before allocating scratch/output storage so
    // tight FD caps decline without churning buffer allocations.
    const size_t min_scratch_count =
        3u + ((do_act || qk_key_dim > 0) ? 1u : 0u) +
        ((do_act && qk_key_dim > 0) ? 1u : 0u) + (qk_key_dim > 0 ? 2u : 0u);
    if (!rt.fd_budget
             .check_new_exports(allocator().exported_dmabuf_count(), min_scratch_count)
             .allowed) {
      return false;
    }

    // All preconditions passed: allocate scratch and output storage.
    constexpr size_t kElemBytes = sizeof(uint16_t);
    const size_t c_bytes = static_cast<size_t>(C) * kElemBytes;
    const size_t kc_bytes = static_cast<size_t>(K) * c_bytes;

    array conv_in(Shape{static_cast<int>(B), static_cast<int>(K), static_cast<int>(C)},
                  bfloat16, nullptr, {});
    conv_in.set_data(allocator::malloc(conv_in.nbytes()));
    array out_arr(outputs[0].shape(), bfloat16, nullptr, {});
    out_arr.set_data(allocator::malloc(outputs[0].nbytes()));
    array state_out_arr(outputs[1].shape(), bfloat16, nullptr, {});
    state_out_arr.set_data(allocator::malloc(outputs[1].nbytes()));

    MlxAgxBufferDesc conv_in_d{}, out_d{}, state_out_d{};
    if (!fill_buffer_desc(conv_in, false, &conv_in_d) ||
        !fill_buffer_desc(out_arr, false, &out_d) ||
        !fill_buffer_desc(state_out_arr, false, &state_out_d)) {
      return false;
    }

    std::optional<array> conv_out_tmp;
    std::optional<array> act_out_tmp;
    std::optional<array> qk_normed_tmp;
    std::optional<array> scales_tmp;
    MlxAgxBufferDesc conv_dst_d = out_d;
    MlxAgxBufferDesc act_dst_d = out_d;
    MlxAgxBufferDesc qk_normed_d{};
    MlxAgxBufferDesc scale_q_d{}, scale_k_d{};

    if (do_act || qk_key_dim > 0) {
      conv_out_tmp.emplace(outputs[0].shape(), bfloat16, nullptr, std::vector<array>{});
      conv_out_tmp->set_data(allocator::malloc(outputs[0].nbytes()));
      if (!fill_buffer_desc(*conv_out_tmp, false, &conv_dst_d)) return false;
    }
    if (do_act && qk_key_dim > 0) {
      act_out_tmp.emplace(outputs[0].shape(), bfloat16, nullptr, std::vector<array>{});
      act_out_tmp->set_data(allocator::malloc(outputs[0].nbytes()));
      if (!fill_buffer_desc(*act_out_tmp, false, &act_dst_d)) return false;
    }
    if (qk_key_dim > 0) {
      qk_normed_tmp.emplace(
          Shape{static_cast<int>(B), static_cast<int>(2 * static_cast<int64_t>(qk_key_dim))},
          bfloat16, nullptr, std::vector<array>{});
      qk_normed_tmp->set_data(allocator::malloc(qk_normed_tmp->nbytes()));
      if (!fill_buffer_desc(*qk_normed_tmp, false, &qk_normed_d)) return false;

      scales_tmp.emplace(Shape{8}, bfloat16, nullptr, std::vector<array>{});
      scales_tmp->set_data(allocator::malloc(16u));
      auto* svb = static_cast<VulkanBuffer*>(scales_tmp->buffer().ptr());
      if (!agx_buffer_placement_ok(svb) || !svb->data || !svb->coherent ||
          svb->device_local || svb->size < 16u) {
        return false;
      }
      const uint16_t sq = f32_to_bf16_rne(gcu->qk_scale_q());
      const uint16_t sk = f32_to_bf16_rne(gcu->qk_scale_k());
      std::memcpy(static_cast<uint8_t*>(svb->data) + 0u, &sq, sizeof(sq));
      std::memcpy(static_cast<uint8_t*>(svb->data) + 8u, &sk, sizeof(sk));
      if (!fill_buffer_desc(*scales_tmp, false, &scale_q_d)) return false;
      scale_q_d.byte_offset = 0u;
      scale_q_d.view_bytes = kElemBytes;
      scale_k_d = scale_q_d;
      scale_k_d.byte_offset = 8u;
      scale_k_d.view_bytes = kElemBytes;
    }

    // Step 1: concat(in_state, in_x) -> conv_in [B, K, C]
    MlxAgxCopyStridedDesc concat_slices[2]{};
    concat_slices[0].rows = static_cast<uint32_t>(B);
    concat_slices[0].cols = static_cast<uint32_t>((K - 1) * C);
    concat_slices[0].src_stride = static_cast<uint32_t>((K - 1) * C);
    concat_slices[0].dst_stride = static_cast<uint32_t>(K * C);
    concat_slices[0].elem_bytes = static_cast<uint32_t>(kElemBytes);
    concat_slices[0].src = st_desc;
    concat_slices[0].dst = conv_in_d;

    concat_slices[1].rows = static_cast<uint32_t>(B);
    concat_slices[1].cols = static_cast<uint32_t>(C);
    concat_slices[1].src_stride = static_cast<uint32_t>(C);
    concat_slices[1].dst_stride = static_cast<uint32_t>(K * C);
    concat_slices[1].elem_bytes = static_cast<uint32_t>(kElemBytes);
    concat_slices[1].src = x_desc;
    concat_slices[1].dst = conv_in_d;
    concat_slices[1].dst.byte_offset += static_cast<size_t>(K - 1) * c_bytes;
    concat_slices[1].dst.view_bytes -= static_cast<size_t>(K - 1) * c_bytes;

    // Step 2: copy_strided(conv_in[:, 1:K, :]) -> state_out_arr [B, K-1, C]
    MlxAgxCopyStridedDesc state_copy{};
    state_copy.rows = static_cast<uint32_t>(B);
    state_copy.cols = static_cast<uint32_t>((K - 1) * C);
    state_copy.src_stride = static_cast<uint32_t>(K * C);
    state_copy.dst_stride = static_cast<uint32_t>((K - 1) * C);
    state_copy.elem_bytes = static_cast<uint32_t>(kElemBytes);
    state_copy.src = conv_in_d;
    state_copy.src.byte_offset += c_bytes;
    state_copy.src.view_bytes -= c_bytes;
    state_copy.dst = state_out_d;

    // Step 3: per-batch depthwise conv1d
    MlxAgxConvDw1dDesc conv_descs[4]{};
    for (int64_t b = 0; b < B; ++b) {
      conv_descs[b].channels = static_cast<uint32_t>(C);
      conv_descs[b].k_size = static_cast<uint32_t>(K);
      conv_descs[b].t_out = 1u;
      conv_descs[b].dtype = MLX_AGX_DTYPE_BF16;
      conv_descs[b].x = conv_in_d;
      conv_descs[b].x.byte_offset += static_cast<size_t>(b) * kc_bytes;
      conv_descs[b].x.view_bytes = kc_bytes;
      conv_descs[b].w = w_desc;
      conv_descs[b].out = conv_dst_d;
      conv_descs[b].out.byte_offset += static_cast<size_t>(b) * c_bytes;
      conv_descs[b].out.view_bytes = c_bytes;
    }

    // Step 4: optional SiLU
    MlxAgxElemwiseDesc silu_desc{};
    if (do_act) {
      silu_desc.count = static_cast<uint32_t>(B * C);
      silu_desc.op = MLX_AGX_ELEM_SILU;
      silu_desc.dtype = MLX_AGX_DTYPE_BF16;
      silu_desc.a_mode = MLX_AGX_BCAST_NONE;
      silu_desc.b_mode = MLX_AGX_BCAST_NONE;
      silu_desc.a = conv_dst_d;
      silu_desc.out = act_dst_d;
    }

    // Step 5: optional Q/K head-wise RMSNorm(D=128) + scalar scale + V copy
    MlxAgxRmsNormDesc qk_rn[4]{};
    MlxAgxElemwiseDesc q_mul[4]{}, k_mul[4]{};
    MlxAgxCopyStridedDesc v_copy[4]{};
    const bool has_v = (qk_key_dim > 0) && (C > 2 * static_cast<int64_t>(qk_key_dim));
    if (qk_key_dim > 0) {
      const MlxAgxBufferDesc& qkv_src_d = do_act ? act_dst_d : conv_dst_d;
      const size_t kd_bytes = static_cast<size_t>(qk_key_dim) * kElemBytes;
      const size_t qk_bytes = 2u * kd_bytes;
      const size_t v_elems = static_cast<size_t>(C - 2 * static_cast<int64_t>(qk_key_dim));
      const size_t v_bytes = v_elems * kElemBytes;
      for (int64_t b = 0; b < B; ++b) {
        const size_t row_off = static_cast<size_t>(b) * c_bytes;
        const size_t qkn_off = static_cast<size_t>(b) * qk_bytes;
        qk_rn[b].num_rows = static_cast<uint32_t>((2 * static_cast<int64_t>(qk_key_dim)) / 128);
        qk_rn[b].dim = 128u;
        qk_rn[b].eps = gcu->qk_eps();
        qk_rn[b].has_weight = 0;
        qk_rn[b].x_row_stride = 128u;
        qk_rn[b].dtype = MLX_AGX_DTYPE_BF16;
        qk_rn[b].x = qkv_src_d;
        qk_rn[b].x.byte_offset += row_off;
        qk_rn[b].x.view_bytes = qk_bytes;
        qk_rn[b].out = qk_normed_d;
        qk_rn[b].out.byte_offset += qkn_off;
        qk_rn[b].out.view_bytes = qk_bytes;

        q_mul[b].count = static_cast<uint32_t>(qk_key_dim);
        q_mul[b].op = MLX_AGX_ELEM_MUL;
        q_mul[b].dtype = MLX_AGX_DTYPE_BF16;
        q_mul[b].a_mode = MLX_AGX_BCAST_NONE;
        q_mul[b].b_mode = MLX_AGX_BCAST_SCALAR;
        q_mul[b].a = qk_normed_d;
        q_mul[b].a.byte_offset += qkn_off;
        q_mul[b].a.view_bytes = kd_bytes;
        q_mul[b].b = scale_q_d;
        q_mul[b].out = out_d;
        q_mul[b].out.byte_offset += row_off;
        q_mul[b].out.view_bytes = kd_bytes;

        k_mul[b].count = static_cast<uint32_t>(qk_key_dim);
        k_mul[b].op = MLX_AGX_ELEM_MUL;
        k_mul[b].dtype = MLX_AGX_DTYPE_BF16;
        k_mul[b].a_mode = MLX_AGX_BCAST_NONE;
        k_mul[b].b_mode = MLX_AGX_BCAST_SCALAR;
        k_mul[b].a = qk_normed_d;
        k_mul[b].a.byte_offset += qkn_off + kd_bytes;
        k_mul[b].a.view_bytes = kd_bytes;
        k_mul[b].b = scale_k_d;
        k_mul[b].out = out_d;
        k_mul[b].out.byte_offset += row_off + kd_bytes;
        k_mul[b].out.view_bytes = kd_bytes;

        if (has_v) {
          v_copy[b].rows = 1u;
          v_copy[b].cols = static_cast<uint32_t>(v_elems);
          v_copy[b].src_stride = static_cast<uint32_t>(v_elems);
          v_copy[b].dst_stride = static_cast<uint32_t>(v_elems);
          v_copy[b].elem_bytes = static_cast<uint32_t>(kElemBytes);
          v_copy[b].src = qkv_src_d;
          v_copy[b].src.byte_offset += row_off + qk_bytes;
          v_copy[b].src.view_bytes = v_bytes;
          v_copy[b].dst = out_d;
          v_copy[b].dst.byte_offset += row_off + qk_bytes;
          v_copy[b].dst.view_bytes = v_bytes;
        }
      }
    }

    const array* all_arrs[12];
    size_t n_all = 0;
    const array* wr_arrs[8];
    size_t n_wr = 0;
    all_arrs[n_all++] = &in_state;
    all_arrs[n_all++] = &in_x;
    all_arrs[n_all++] = &in_w;
    all_arrs[n_all++] = &conv_in;
    wr_arrs[n_wr++] = &conv_in;
    if (conv_out_tmp) {
      all_arrs[n_all++] = &*conv_out_tmp;
      wr_arrs[n_wr++] = &*conv_out_tmp;
    }
    if (act_out_tmp) {
      all_arrs[n_all++] = &*act_out_tmp;
      wr_arrs[n_wr++] = &*act_out_tmp;
    }
    if (qk_normed_tmp) {
      all_arrs[n_all++] = &*qk_normed_tmp;
      wr_arrs[n_wr++] = &*qk_normed_tmp;
    }
    if (scales_tmp) {
      all_arrs[n_all++] = &*scales_tmp;
    }
    all_arrs[n_all++] = &out_arr;
    all_arrs[n_all++] = &state_out_arr;
    wr_arrs[n_wr++] = &out_arr;
    wr_arrs[n_wr++] = &state_out_arr;

    if (!has_dmabuf_fd_headroom(rt, std::span<const array* const>(all_arrs, n_all))) {
      return false;
    }
    const uint64_t sid = static_cast<uint64_t>(stream.index);
    if (eval_and_retain(
            rt,
            sid,
            std::span<const array* const>(all_arrs, n_all),
            std::span<const array* const>(wr_arrs, n_wr),
            "[mlx-agx] GdnConvUpdate AGX execution failed",
            [&] {
              const int r1 = rt.api->try_eval_concat(rt.ctx, sid, concat_slices, 2u);
              if (r1 <= 0) return r1;
              if (rt.api->try_eval_copy_strided(rt.ctx, sid, &state_copy) != 1) return -1;
              for (int64_t b = 0; b < B; ++b) {
                if (rt.api->try_eval_conv_dw1d(rt.ctx, sid, &conv_descs[b]) != 1) return -1;
              }
              if (do_act) {
                if (rt.api->try_eval_elemwise(rt.ctx, sid, &silu_desc) != 1) return -1;
              }
              if (qk_key_dim > 0) {
                for (int64_t b = 0; b < B; ++b) {
                  if (rt.api->try_eval_rmsnorm(rt.ctx, sid, &qk_rn[b]) != 1) return -1;
                  if (rt.api->try_eval_elemwise(rt.ctx, sid, &q_mul[b]) != 1) return -1;
                  if (rt.api->try_eval_elemwise(rt.ctx, sid, &k_mul[b]) != 1) return -1;
                  if (has_v && rt.api->try_eval_copy_strided(rt.ctx, sid, &v_copy[b]) != 1) {
                    return -1;
                  }
                }
              }
              return 1;
            })) {
      outputs[0].copy_shared_buffer(out_arr);
      outputs[1].copy_shared_buffer(state_out_arr);
      return true;
    }
    return false;
  }

  // Multi-output fast::GdnConvDeltaUpdate (3 outputs: [y_out, h_out, conv_state_out]).
  // Zero-shader decomposition inside the open AGX CDM stream:
  //   1. concat + state_out copy + conv_dw1d + SILU + Q/K rmsnorm + Q/K scale (8 disp)
  //   2. try_eval_gdn_decode(raw_gates=1) reading Q/K from qk_scaled & V directly
  //      from act_out[2*key_dim..] (2 disp)
  //   3. if inputs.size() == 10 (with_norm): rmsnorm + FP32 _precise_swiglu
  //      (cast_bf16_f32 x2 + elemwise_f32(SWIGLU) + cast_f32_bf16) (5 disp)
  if (auto* gcdu = dynamic_cast<fast::GdnConvDeltaUpdate*>(&arr.primitive())) {
    if (!layer_ops_requested() ||
        rt.api->transfer_mode(rt.ctx) != MLX_AGX_MODE_DMABUF_SYNCFD ||
        env_flag_set("MLX_AGX_NO_GDN") ||
        env_flag_set("MLX_AGX_NO_GDN_CONV_DELTA")) {
      return false;
    }
    if (!rt.api->try_eval_concat || !rt.api->try_eval_copy_strided ||
        !rt.api->try_eval_conv_dw1d || !rt.api->try_eval_elemwise ||
        !rt.api->try_eval_rmsnorm || !rt.api->try_eval_gdn_decode) {
      return false;
    }
    auto outputs = arr.outputs();
    const auto& inputs = arr.inputs();
    if (outputs.size() != 3 || (inputs.size() != 8 && inputs.size() != 10)) {
      return false;
    }
    // Decline cleanly if Vulkan's eager fold claimed a/b inproj matmuls.
    if (omarchy::find_gdn_inproj_ba_fold(outputs[0]) != nullptr) {
      return false;
    }
    const bool with_norm = (inputs.size() == 10);
    if (with_norm && !rt.api->try_eval_cast) {
      return false;
    }
    const array& conv_state = inputs[0];
    const array& qkv = inputs[1];
    const array& conv_w = inputs[2];
    const array& a_in = inputs[3];
    const array& b_in = inputs[4];
    const array& a_log = inputs[5];
    const array& dt_bias = inputs[6];
    const array& h0 = inputs[7];
    if (conv_state.ndim() != 3 || qkv.ndim() != 3 || conv_w.ndim() != 3 ||
        a_in.ndim() != 3 || b_in.ndim() != 3 || a_log.ndim() != 1 ||
        dt_bias.ndim() != 1 || h0.ndim() != 4) {
      return false;
    }
    const int key_dim = gcdu->key_dim();
    const int64_t two_key_dim = 2 * static_cast<int64_t>(key_dim);
    const int64_t C = qkv.shape(2);
    const int64_t K = conv_w.shape(1);
    if (qkv.shape(0) != 1 || qkv.shape(1) != 1 || K < 2 || K > 16 ||
        key_dim <= 0 || (key_dim % 128) != 0 ||
        C <= two_key_dim ||
        ((C - two_key_dim) % 128) != 0 ||
        static_cast<size_t>(K) * static_cast<size_t>(C) > 65536u) {
      return false;
    }
    const int64_t Hk = static_cast<int64_t>(key_dim) / 128;
    const int64_t Hv = (C - two_key_dim) / 128;
    if (Hk <= 0 || Hv <= 0 || (Hv % Hk) != 0 || Hv > 64) {
      return false;
    }
    if (conv_state.shape(0) != 1 || conv_state.shape(1) != K - 1 ||
        conv_state.shape(2) != C || conv_w.shape(0) != C || conv_w.shape(2) != 1 ||
        a_in.shape(0) != 1 || a_in.shape(1) != 1 || a_in.shape(2) != Hv ||
        b_in.shape(0) != 1 || b_in.shape(1) != 1 || b_in.shape(2) != Hv ||
        a_log.shape(0) != Hv || dt_bias.shape(0) != Hv ||
        h0.shape(0) != 1 || h0.shape(1) != Hv || h0.shape(2) != 128 || h0.shape(3) != 128) {
      return false;
    }
    const bool state_bf16 = (h0.dtype() == bfloat16);
    if (conv_state.dtype() != bfloat16 || qkv.dtype() != bfloat16 ||
        conv_w.dtype() != bfloat16 || a_in.dtype() != bfloat16 ||
        b_in.dtype() != bfloat16 || dt_bias.dtype() != bfloat16 ||
        (a_log.dtype() != bfloat16 && a_log.dtype() != float32) ||
        (!state_bf16 && h0.dtype() != float32) ||
        outputs[0].dtype() != bfloat16 || outputs[1].dtype() != h0.dtype() ||
        outputs[2].dtype() != bfloat16 ||
        outputs[0].ndim() != 4 || outputs[0].shape(0) != 1 ||
        outputs[0].shape(1) != 1 || outputs[0].shape(2) != Hv ||
        outputs[0].shape(3) != 128 ||
        outputs[1].shape() != h0.shape() ||
        outputs[2].shape() != conv_state.shape()) {
      return false;
    }
    const uint64_t state_align_mask = state_bf16 ? 7u : 15u;
    if ((conv_state.offset() & 1) != 0 || (qkv.offset() & 1) != 0 ||
        (conv_w.offset() & 1) != 0 || (a_in.offset() & 1) != 0 ||
        (b_in.offset() & 1) != 0 || (dt_bias.offset() & 1) != 0 ||
        (a_log.offset() % a_log.itemsize()) != 0 ||
        (h0.offset() & state_align_mask) != 0u) {
      return false;
    }

    MlxAgxBufferDesc st_desc{}, qkv_desc{}, w_desc{};
    MlxAgxBufferDesc a_desc{}, b_desc{}, alog_desc{}, dt_desc{}, h0_desc{};
    if (!fill_buffer_desc(conv_state, false, &st_desc) ||
        !fill_buffer_desc(qkv, false, &qkv_desc) ||
        !fill_buffer_desc(conv_w, true, &w_desc) ||
        !fill_buffer_desc(a_in, false, &a_desc) ||
        !fill_buffer_desc(b_in, false, &b_desc) ||
        !fill_buffer_desc(a_log, true, &alog_desc) ||
        !fill_buffer_desc(dt_bias, true, &dt_desc) ||
        !fill_buffer_desc(h0, false, &h0_desc)) {
      return false;
    }

    MlxAgxBufferDesc z_desc{}, nw_desc{};
    int nw_mode = 0;
    if (with_norm) {
      const array& z = inputs[8];
      const array& norm_w = inputs[9];
      if (z.dtype() != bfloat16 || norm_w.dtype() != bfloat16 ||
          z.shape() != outputs[0].shape() ||
          (z.offset() & 1) != 0 || (norm_w.offset() & 1) != 0 ||
          omarchy::peek_unit_weight(norm_w).has_value() ||
          !fill_buffer_desc(z, false, &z_desc)) {
        return false;
      }
      if (norm_w.ndim() == 1 && norm_w.shape(0) == 128) {
        nw_mode = 1;
        if (!fill_buffer_desc(norm_w, true, &nw_desc)) return false;
      } else if (norm_w.size() == 1) {
        nw_mode = 2;
        const auto* wvb = static_cast<const VulkanBuffer*>(norm_w.buffer().ptr());
        if (!agx_buffer_placement_ok(wvb) || norm_w.offset() + norm_w.itemsize() > wvb->size) {
          return false;
        }
        nw_desc.buf_id = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(wvb->buffer));
        nw_desc.cpu_ptr = wvb->data;
        nw_desc.alloc_bytes = wvb->size;
        nw_desc.byte_offset = norm_w.offset();
        nw_desc.view_bytes = norm_w.itemsize();
        nw_desc.is_immutable = wvb->inference_weight ? 1 : 0;
        nw_desc.is_device_local = wvb->device_local ? 1 : 0;
      } else {
        return false;
      }
    }

    // Early DMA-BUF FD pre-check before allocating scratch/output storage so
    // tight FD caps decline without churning ~2.2 MiB of allocations.
    const size_t min_scratch_count = with_norm ? 14u : 9u;
    if (!rt.fd_budget
             .check_new_exports(allocator().exported_dmabuf_count(), min_scratch_count)
             .allowed) {
      return false;
    }

    // All preconditions validated: allocate scratch and outputs.
    constexpr size_t kElemBytes = sizeof(uint16_t);
    const size_t c_bytes = static_cast<size_t>(C) * kElemBytes;
    const size_t kd_bytes = static_cast<size_t>(key_dim) * kElemBytes;
    const size_t qk_bytes = 2u * kd_bytes;
    const size_t v_bytes = static_cast<size_t>(C - two_key_dim) * kElemBytes;

    array conv_in(Shape{1, static_cast<int>(K), static_cast<int>(C)}, bfloat16, nullptr, {});
    conv_in.set_data(allocator::malloc(conv_in.nbytes()));
    array conv_out(Shape{1, 1, static_cast<int>(C)}, bfloat16, nullptr, {});
    conv_out.set_data(allocator::malloc(conv_out.nbytes()));
    array act_out(Shape{1, 1, static_cast<int>(C)}, bfloat16, nullptr, {});
    act_out.set_data(allocator::malloc(act_out.nbytes()));
    array qk_normed(Shape{static_cast<int>(two_key_dim)}, bfloat16, nullptr, {});
    qk_normed.set_data(allocator::malloc(qk_normed.nbytes()));
    array qk_scaled(Shape{static_cast<int>(two_key_dim)}, bfloat16, nullptr, {});
    qk_scaled.set_data(allocator::malloc(qk_scaled.nbytes()));
    array scales_arr(Shape{8}, bfloat16, nullptr, {});
    scales_arr.set_data(allocator::malloc(16u));
    auto* svb = static_cast<VulkanBuffer*>(scales_arr.buffer().ptr());
    if (!agx_buffer_placement_ok(svb) || !svb->data || !svb->coherent ||
        svb->device_local || svb->size < 16u) {
      return false;
    }
    const uint16_t sq = f32_to_bf16_rne(gcdu->qk_scale_q());
    const uint16_t sk = f32_to_bf16_rne(gcdu->qk_scale_k());
    std::memcpy(static_cast<uint8_t*>(svb->data) + 0u, &sq, sizeof(sq));
    std::memcpy(static_cast<uint8_t*>(svb->data) + 8u, &sk, sizeof(sk));

    array y_out_arr(outputs[0].shape(), bfloat16, nullptr, {});
    y_out_arr.set_data(allocator::malloc(outputs[0].nbytes()));
    array h_out_arr(outputs[1].shape(), h0.dtype(), nullptr, {});
    h_out_arr.set_data(allocator::malloc(outputs[1].nbytes()));
    array conv_state_out_arr(outputs[2].shape(), bfloat16, nullptr, {});
    conv_state_out_arr.set_data(allocator::malloc(outputs[2].nbytes()));

    MlxAgxBufferDesc conv_in_d{}, conv_out_d{}, act_out_d{}, qkn_d{}, qks_d{};
    MlxAgxBufferDesc scale_q_d{}, scale_k_d{}, y_out_d{}, h_out_d{}, cso_d{};
    if (!fill_buffer_desc(conv_in, false, &conv_in_d) ||
        !fill_buffer_desc(conv_out, false, &conv_out_d) ||
        !fill_buffer_desc(act_out, false, &act_out_d) ||
        !fill_buffer_desc(qk_normed, false, &qkn_d) ||
        !fill_buffer_desc(qk_scaled, false, &qks_d) ||
        !fill_buffer_desc(scales_arr, false, &scale_q_d) ||
        !fill_buffer_desc(y_out_arr, false, &y_out_d) ||
        !fill_buffer_desc(h_out_arr, false, &h_out_d) ||
        !fill_buffer_desc(conv_state_out_arr, false, &cso_d)) {
      return false;
    }
    scale_q_d.byte_offset = 0u;
    scale_q_d.view_bytes = kElemBytes;
    scale_k_d = scale_q_d;
    scale_k_d.byte_offset = 8u;
    scale_k_d.view_bytes = kElemBytes;

    std::optional<array> y_raw_tmp, y_normed_tmp;
    std::optional<array> z_f32_tmp, y_normed_f32_tmp, y_sw_f32_tmp;
    MlxAgxBufferDesc y_raw_d = y_out_d;
    MlxAgxBufferDesc y_normed_d{}, z_f32_d{}, y_normed_f32_d{}, y_sw_f32_d{};
    if (with_norm) {
      y_raw_tmp.emplace(outputs[0].shape(), bfloat16, nullptr, std::vector<array>{});
      y_raw_tmp->set_data(allocator::malloc(outputs[0].nbytes()));
      y_normed_tmp.emplace(outputs[0].shape(), bfloat16, nullptr, std::vector<array>{});
      y_normed_tmp->set_data(allocator::malloc(outputs[0].nbytes()));
      z_f32_tmp.emplace(outputs[0].shape(), float32, nullptr, std::vector<array>{});
      z_f32_tmp->set_data(allocator::malloc(z_f32_tmp->nbytes()));
      y_normed_f32_tmp.emplace(outputs[0].shape(), float32, nullptr, std::vector<array>{});
      y_normed_f32_tmp->set_data(allocator::malloc(y_normed_f32_tmp->nbytes()));
      y_sw_f32_tmp.emplace(outputs[0].shape(), float32, nullptr, std::vector<array>{});
      y_sw_f32_tmp->set_data(allocator::malloc(y_sw_f32_tmp->nbytes()));
      if (!fill_buffer_desc(*y_raw_tmp, false, &y_raw_d) ||
          !fill_buffer_desc(*y_normed_tmp, false, &y_normed_d) ||
          !fill_buffer_desc(*z_f32_tmp, false, &z_f32_d) ||
          !fill_buffer_desc(*y_normed_f32_tmp, false, &y_normed_f32_d) ||
          !fill_buffer_desc(*y_sw_f32_tmp, false, &y_sw_f32_d)) {
        return false;
      }
    }

    // Conv + state_out + SiLU + Q/K norm + scale descriptors
    MlxAgxCopyStridedDesc concat_slices[2]{};
    concat_slices[0].rows = 1u;
    concat_slices[0].cols = static_cast<uint32_t>((K - 1) * C);
    concat_slices[0].src_stride = static_cast<uint32_t>((K - 1) * C);
    concat_slices[0].dst_stride = static_cast<uint32_t>(K * C);
    concat_slices[0].elem_bytes = static_cast<uint32_t>(kElemBytes);
    concat_slices[0].src = st_desc;
    concat_slices[0].dst = conv_in_d;

    concat_slices[1].rows = 1u;
    concat_slices[1].cols = static_cast<uint32_t>(C);
    concat_slices[1].src_stride = static_cast<uint32_t>(C);
    concat_slices[1].dst_stride = static_cast<uint32_t>(K * C);
    concat_slices[1].elem_bytes = static_cast<uint32_t>(kElemBytes);
    concat_slices[1].src = qkv_desc;
    concat_slices[1].dst = conv_in_d;
    concat_slices[1].dst.byte_offset += static_cast<size_t>(K - 1) * c_bytes;
    concat_slices[1].dst.view_bytes -= static_cast<size_t>(K - 1) * c_bytes;

    MlxAgxCopyStridedDesc state_copy{};
    state_copy.rows = 1u;
    state_copy.cols = static_cast<uint32_t>((K - 1) * C);
    state_copy.src_stride = static_cast<uint32_t>(K * C);
    state_copy.dst_stride = static_cast<uint32_t>((K - 1) * C);
    state_copy.elem_bytes = static_cast<uint32_t>(kElemBytes);
    state_copy.src = conv_in_d;
    state_copy.src.byte_offset += c_bytes;
    state_copy.src.view_bytes -= c_bytes;
    state_copy.dst = cso_d;

    MlxAgxConvDw1dDesc conv_desc{};
    conv_desc.channels = static_cast<uint32_t>(C);
    conv_desc.k_size = static_cast<uint32_t>(K);
    conv_desc.t_out = 1u;
    conv_desc.dtype = MLX_AGX_DTYPE_BF16;
    conv_desc.x = conv_in_d;
    conv_desc.w = w_desc;
    conv_desc.out = conv_out_d;

    MlxAgxElemwiseDesc silu_desc{};
    silu_desc.count = static_cast<uint32_t>(C);
    silu_desc.op = MLX_AGX_ELEM_SILU;
    silu_desc.dtype = MLX_AGX_DTYPE_BF16;
    silu_desc.a_mode = MLX_AGX_BCAST_NONE;
    silu_desc.b_mode = MLX_AGX_BCAST_NONE;
    silu_desc.a = conv_out_d;
    silu_desc.out = act_out_d;

    MlxAgxRmsNormDesc qk_rn{};
    qk_rn.num_rows = static_cast<uint32_t>(2 * Hk);
    qk_rn.dim = 128u;
    qk_rn.eps = gcdu->qk_eps();
    qk_rn.has_weight = 0;
    qk_rn.x_row_stride = 128u;
    qk_rn.dtype = MLX_AGX_DTYPE_BF16;
    qk_rn.x = act_out_d;
    qk_rn.x.view_bytes = qk_bytes;
    qk_rn.out = qkn_d;

    MlxAgxElemwiseDesc q_mul{};
    q_mul.count = static_cast<uint32_t>(key_dim);
    q_mul.op = MLX_AGX_ELEM_MUL;
    q_mul.dtype = MLX_AGX_DTYPE_BF16;
    q_mul.a_mode = MLX_AGX_BCAST_NONE;
    q_mul.b_mode = MLX_AGX_BCAST_SCALAR;
    q_mul.a = qkn_d;
    q_mul.a.view_bytes = kd_bytes;
    q_mul.b = scale_q_d;
    q_mul.out = qks_d;
    q_mul.out.view_bytes = kd_bytes;

    MlxAgxElemwiseDesc k_mul{};
    k_mul.count = static_cast<uint32_t>(key_dim);
    k_mul.op = MLX_AGX_ELEM_MUL;
    k_mul.dtype = MLX_AGX_DTYPE_BF16;
    k_mul.a_mode = MLX_AGX_BCAST_NONE;
    k_mul.b_mode = MLX_AGX_BCAST_SCALAR;
    k_mul.a = qkn_d;
    k_mul.a.byte_offset += kd_bytes;
    k_mul.a.view_bytes = kd_bytes;
    k_mul.b = scale_k_d;
    k_mul.out = qks_d;
    k_mul.out.byte_offset += kd_bytes;
    k_mul.out.view_bytes = kd_bytes;

    // GDN decode descriptor: zero-copy sub-slices for Q/K (from qk_scaled) and V (from act_out)
    MlxAgxGdnDecodeDesc gdn_desc{};
    gdn_desc.batch = 1u;
    gdn_desc.hk = static_cast<uint32_t>(Hk);
    gdn_desc.hv = static_cast<uint32_t>(Hv);
    gdn_desc.dk = 128u;
    gdn_desc.dv = 128u;
    gdn_desc.raw_gates = 1;
    gdn_desc.alog_is_f32 = (a_log.dtype() == float32) ? 1 : 0;
    gdn_desc.state_is_bf16 = state_bf16 ? 1 : 0;
    gdn_desc.q = qks_d;
    gdn_desc.q.view_bytes = kd_bytes;
    gdn_desc.k = qks_d;
    gdn_desc.k.byte_offset += kd_bytes;
    gdn_desc.k.view_bytes = kd_bytes;
    gdn_desc.v = act_out_d;
    gdn_desc.v.byte_offset += qk_bytes;
    gdn_desc.v.view_bytes = v_bytes;
    gdn_desc.a_or_g = a_desc;
    gdn_desc.b_or_beta = b_desc;
    gdn_desc.a_log = alog_desc;
    gdn_desc.dt_bias = dt_desc;
    gdn_desc.s_in = h0_desc;
    gdn_desc.y_out = y_raw_d;
    gdn_desc.s_out = h_out_d;

    MlxAgxRmsNormDesc out_rn{};
    MlxAgxCastDesc cast_z_f32{}, cast_yn_f32{}, cast_sw_bf16{};
    MlxAgxElemwiseDesc out_sw{};
    if (with_norm) {
      const uint32_t y_count = static_cast<uint32_t>(Hv * 128);
      out_rn.num_rows = static_cast<uint32_t>(Hv);
      out_rn.dim = 128u;
      out_rn.eps = gcdu->norm_eps();
      out_rn.has_weight = nw_mode;
      out_rn.x_row_stride = 128u;
      out_rn.dtype = MLX_AGX_DTYPE_BF16;
      out_rn.x = y_raw_d;
      out_rn.weight = nw_desc;
      out_rn.out = y_normed_d;

      cast_z_f32.count = y_count;
      cast_z_f32.src_dtype = MLX_AGX_DTYPE_BF16;
      cast_z_f32.dst_dtype = MLX_AGX_DTYPE_F32;
      cast_z_f32.src = z_desc;
      cast_z_f32.dst = z_f32_d;

      cast_yn_f32.count = y_count;
      cast_yn_f32.src_dtype = MLX_AGX_DTYPE_BF16;
      cast_yn_f32.dst_dtype = MLX_AGX_DTYPE_F32;
      cast_yn_f32.src = y_normed_d;
      cast_yn_f32.dst = y_normed_f32_d;

      out_sw.count = y_count;
      out_sw.op = MLX_AGX_ELEM_SWIGLU;
      out_sw.dtype = MLX_AGX_DTYPE_F32;
      out_sw.a_mode = MLX_AGX_BCAST_NONE;
      out_sw.b_mode = MLX_AGX_BCAST_NONE;
      out_sw.a = z_f32_d;
      out_sw.b = y_normed_f32_d;
      out_sw.out = y_sw_f32_d;

      cast_sw_bf16.count = y_count;
      cast_sw_bf16.src_dtype = MLX_AGX_DTYPE_F32;
      cast_sw_bf16.dst_dtype = MLX_AGX_DTYPE_BF16;
      cast_sw_bf16.src = y_sw_f32_d;
      cast_sw_bf16.dst = y_out_d;
    }

    const array* all_arrs[28];
    size_t n_all = 0;
    const array* wr_arrs[16];
    size_t n_wr = 0;
    for (const auto& in : inputs) all_arrs[n_all++] = &in;
    all_arrs[n_all++] = &conv_in;
    all_arrs[n_all++] = &conv_out;
    all_arrs[n_all++] = &act_out;
    all_arrs[n_all++] = &qk_normed;
    all_arrs[n_all++] = &qk_scaled;
    all_arrs[n_all++] = &scales_arr;
    wr_arrs[n_wr++] = &conv_in;
    wr_arrs[n_wr++] = &conv_out;
    wr_arrs[n_wr++] = &act_out;
    wr_arrs[n_wr++] = &qk_normed;
    wr_arrs[n_wr++] = &qk_scaled;
    if (y_raw_tmp) {
      all_arrs[n_all++] = &*y_raw_tmp;
      wr_arrs[n_wr++] = &*y_raw_tmp;
    }
    if (y_normed_tmp) {
      all_arrs[n_all++] = &*y_normed_tmp;
      wr_arrs[n_wr++] = &*y_normed_tmp;
    }
    if (z_f32_tmp) {
      all_arrs[n_all++] = &*z_f32_tmp;
      wr_arrs[n_wr++] = &*z_f32_tmp;
    }
    if (y_normed_f32_tmp) {
      all_arrs[n_all++] = &*y_normed_f32_tmp;
      wr_arrs[n_wr++] = &*y_normed_f32_tmp;
    }
    if (y_sw_f32_tmp) {
      all_arrs[n_all++] = &*y_sw_f32_tmp;
      wr_arrs[n_wr++] = &*y_sw_f32_tmp;
    }
    all_arrs[n_all++] = &y_out_arr;
    all_arrs[n_all++] = &h_out_arr;
    all_arrs[n_all++] = &conv_state_out_arr;
    wr_arrs[n_wr++] = &y_out_arr;
    wr_arrs[n_wr++] = &h_out_arr;
    wr_arrs[n_wr++] = &conv_state_out_arr;

    if (!has_dmabuf_fd_headroom(rt, std::span<const array* const>(all_arrs, n_all))) {
      return false;
    }
    const uint64_t sid = static_cast<uint64_t>(stream.index);
    if (eval_and_retain(
            rt,
            sid,
            std::span<const array* const>(all_arrs, n_all),
            std::span<const array* const>(wr_arrs, n_wr),
            "[mlx-agx] GdnConvDeltaUpdate AGX execution failed",
            [&] {
              const int r1 = rt.api->try_eval_concat(rt.ctx, sid, concat_slices, 2u);
              if (r1 <= 0) return r1;
              if (rt.api->try_eval_copy_strided(rt.ctx, sid, &state_copy) != 1) return -1;
              if (rt.api->try_eval_conv_dw1d(rt.ctx, sid, &conv_desc) != 1) return -1;
              if (rt.api->try_eval_elemwise(rt.ctx, sid, &silu_desc) != 1) return -1;
              if (rt.api->try_eval_rmsnorm(rt.ctx, sid, &qk_rn) != 1) return -1;
              if (rt.api->try_eval_elemwise(rt.ctx, sid, &q_mul) != 1) return -1;
              if (rt.api->try_eval_elemwise(rt.ctx, sid, &k_mul) != 1) return -1;
              if (rt.api->try_eval_gdn_decode(rt.ctx, sid, &gdn_desc) != 1) return -1;
              if (with_norm) {
                if (rt.api->try_eval_rmsnorm(rt.ctx, sid, &out_rn) != 1) return -1;
                if (rt.api->try_eval_cast(rt.ctx, sid, &cast_z_f32) != 1) return -1;
                if (rt.api->try_eval_cast(rt.ctx, sid, &cast_yn_f32) != 1) return -1;
                if (rt.api->try_eval_elemwise(rt.ctx, sid, &out_sw) != 1) return -1;
                if (rt.api->try_eval_cast(rt.ctx, sid, &cast_sw_bf16) != 1) return -1;
              }
              return 1;
            })) {
      outputs[0].copy_shared_buffer(y_out_arr);
      outputs[1].copy_shared_buffer(h_out_arr);
      outputs[2].copy_shared_buffer(conv_state_out_arr);
      return true;
    }
    return false;
  }

  // Distributed AllReduce::Sum kept directly inside the open AGX CDM stream
  // (active whenever MLX_AGX=1 + BoltLink comm is initialized, independent of
  // MLX_AGX_LAYER_OPS).
  if (!arr.siblings().empty()) {
    return false;
  }
  const int staged_uma =
      (rt.api->transfer_mode(rt.ctx) == MLX_AGX_MODE_STAGED_UMA);
  auto uma_ok = [staged_uma](const MlxAgxBufferDesc& b) {
    return !staged_uma || (!b.is_device_local && b.cpu_ptr != nullptr);
  };
  if (auto* ar = dynamic_cast<distributed::AllReduce*>(&arr.primitive())) {
    if (!rt.api->try_eval_all_sum || arr.inputs().size() != 1 ||
        std::strcmp(ar->name(), "Sum AllReduce") != 0) {
      return false;
    }
    const auto& grp = ar->group();
    if (grp.size() != 2 || stream.device != mlx::core::Device::gpu) {
      return false;
    }
    auto abort_and_throw = [&](const char* msg) -> bool {
      const uint64_t sid = static_cast<uint64_t>(stream.index);
      auto slk = rt.pin_tracker.lock_stream(sid);
      MlxAgxAllSumDesc invalid{};
      (void)rt.api->try_eval_all_sum(rt.ctx, sid, &invalid);
      throw std::runtime_error(msg);
    };
    if (rt.api->comm_rank) {
      const int br_rank = rt.api->comm_rank(rt.ctx);
      if (br_rank < 0) {
        return false;
      }
      if (br_rank != grp.rank()) {
        return abort_and_throw(
            "[mlx-agx] AllReduce group rank mismatch with bridge MLX_AGX_RANK");
      }
    }
    const auto& in = arr.inputs()[0];
    const int dt = to_agx_dtype(arr.dtype());
    if (dt != MLX_AGX_DTYPE_F32 && dt != MLX_AGX_DTYPE_BF16 &&
        dt != MLX_AGX_DTYPE_F16) {
      return abort_and_throw("[mlx-agx] AllReduce unsupported dtype on attached BoltLink pair");
    }
    if (in.dtype() != arr.dtype() || in.size() == 0 || !in.flags().row_contiguous ||
        (in.offset() % in.itemsize()) != 0) {
      return abort_and_throw("[mlx-agx] AllReduce invalid layout/alignment on attached BoltLink pair");
    }
    MlxAgxAllSumDesc desc{};
    desc.count = static_cast<uint64_t>(arr.size());
    desc.dtype = dt;
    if (!fill_buffer_desc(in, false, &desc.in_buf) || !uma_ok(desc.in_buf)) {
      return abort_and_throw("[mlx-agx] AllReduce input buffer unusable on attached BoltLink pair");
    }
    arr.set_data(allocator::malloc(arr.nbytes()));
    if (!fill_buffer_desc(arr, false, &desc.out_buf)) {
      return abort_and_throw("[mlx-agx] AllReduce output buffer unusable on attached BoltLink pair");
    }
    const uint64_t sid = static_cast<uint64_t>(stream.index);
    return eval_and_retain(
        rt,
        sid,
        {&in, &arr},
        {&arr},
        "[mlx-agx] AllReduce all_sum AGX execution failed",
        [&] { return rt.api->try_eval_all_sum(rt.ctx, sid, &desc); });
  }

  // Distributed AllGather kept directly inside the open AGX CDM stream
  // (dtype-agnostic word copy; used by stock mlx-lm gather_last_axis on
  // sharded lm_head in Qwen3.5/3.6).
  if (auto* ag = dynamic_cast<distributed::AllGather*>(&arr.primitive())) {
    if (!rt.api->try_eval_all_gather || arr.inputs().size() != 1) {
      return false;
    }
    const auto& grp = ag->group();
    if (grp.size() != 2 || stream.device != mlx::core::Device::gpu) {
      return false;
    }
    auto abort_and_throw = [&](const char* msg) -> bool {
      const uint64_t sid = static_cast<uint64_t>(stream.index);
      auto slk = rt.pin_tracker.lock_stream(sid);
      MlxAgxAllGatherDesc invalid{};
      (void)rt.api->try_eval_all_gather(rt.ctx, sid, &invalid);
      throw std::runtime_error(msg);
    };
    if (rt.api->comm_rank) {
      const int br_rank = rt.api->comm_rank(rt.ctx);
      if (br_rank < 0) {
        return false;
      }
      if (br_rank != grp.rank()) {
        return abort_and_throw(
            "[mlx-agx] AllGather group rank mismatch with bridge MLX_AGX_RANK");
      }
    }
    const auto& in = arr.inputs()[0];
    if (in.dtype() != arr.dtype() || in.nbytes() == 0 ||
        (in.nbytes() % 2) != 0 || (in.offset() % 2) != 0 ||
        arr.nbytes() != 2 * in.nbytes() ||
        !in.flags().row_contiguous) {
      return abort_and_throw("[mlx-agx] AllGather invalid layout/alignment on attached BoltLink pair");
    }
    MlxAgxAllGatherDesc desc{};
    desc.in_bytes = in.nbytes();
    const int g_dt = to_agx_dtype(arr.dtype());
    desc.dtype = (g_dt != MLX_AGX_DTYPE_UNKNOWN)
        ? g_dt
        : (0x40 | static_cast<int>(arr.dtype().val()));
    if (!fill_buffer_desc(in, false, &desc.in_buf)) {
      return abort_and_throw("[mlx-agx] AllGather input buffer unusable on attached BoltLink pair");
    }
    arr.set_data(allocator::malloc(arr.nbytes()));
    if (!fill_buffer_desc(arr, false, &desc.out_buf)) {
      return abort_and_throw("[mlx-agx] AllGather output buffer unusable on attached BoltLink pair");
    }
    const uint64_t sid = static_cast<uint64_t>(stream.index);
    return eval_and_retain(
        rt,
        sid,
        {&in, &arr},
        {&arr},
        "[mlx-agx] AllGather AGX execution failed",
        [&] { return rt.api->try_eval_all_gather(rt.ctx, sid, &desc); });
  }

  // Opt-in whole-layer decode ops (MLX_AGX_LAYER_OPS=1) keep RMSNorm, Add,
  // Multiply, Sigmoid, RoPE, and SDPA decode inside the same AGX CDM stream.
  if (!layer_ops_requested()) {
    return false;
  }

  // ArgPartition outputs uint32 indices (checked before the float out_dt filter).
  if (auto* ap = dynamic_cast<ArgPartition*>(&arr.primitive())) {
    if (!rt.api->try_eval_argpartition || arr.inputs().size() != 1 ||
        arr.dtype() != uint32 || arr.size() == 0 || staged_uma ||
        is_prefill_shape(arr) || env_flag_set("MLX_AGX_NO_ROUTER")) {
      return false;
    }
    const array& in = arr.inputs()[0];
    const int in_dt = to_agx_dtype(in.dtype());
    if ((in_dt != MLX_AGX_DTYPE_F32 && in_dt != MLX_AGX_DTYPE_BF16 &&
         in_dt != MLX_AGX_DTYPE_F16) ||
        !in.flags().row_contiguous || in.ndim() < 1) {
      return false;
    }
    auto [kth, ax] = ap->state();
    (void)kth;
    if (ax < 0) ax += in.ndim();
    if (ax != in.ndim() - 1) return false;
    const size_t dim = static_cast<size_t>(in.shape(-1));
    const size_t outer = in.size() / dim;
    if (dim == 0 || dim > 512 || outer == 0 || outer > 64) return false;
    MlxAgxArgPartitionDesc desc{};
    desc.outer = static_cast<uint32_t>(outer);
    desc.dim = static_cast<uint32_t>(dim);
    desc.dtype = in_dt;
    if (!fill_buffer_desc(in, false, &desc.x)) return false;
    arr.set_data(allocator::malloc(arr.nbytes()));
    if (!fill_buffer_desc(arr, false, &desc.out_idx)) return false;
    const uint64_t sid = static_cast<uint64_t>(stream.index);
    return eval_and_retain(
        rt,
        sid,
        {&in, &arr},
        {&arr},
        "[mlx-agx] ArgPartition AGX execution failed",
        [&] { return rt.api->try_eval_argpartition(rt.ctx, sid, &desc); });
  }

  const int out_dt = to_agx_dtype(arr.dtype());
  if (out_dt != MLX_AGX_DTYPE_F32 && out_dt != MLX_AGX_DTYPE_BF16 &&
      out_dt != MLX_AGX_DTYPE_F16) {
    return false;
  }

  if (auto* rn = dynamic_cast<fast::RMSNorm*>(&arr.primitive())) {
    const auto& inputs = arr.inputs();
    if (inputs.empty() || inputs.size() > 2 || inputs[0].ndim() < 1 ||
        inputs[0].dtype() != arr.dtype()) {
      return false;
    }
    const array& x = inputs[0];
    const int64_t dim = x.shape(-1);
    if (dim <= 0 || x.size() == 0) return false;
    int weight_mode = 0;
    if (inputs.size() == 2) {
      if (inputs[1].dtype() != arr.dtype()) return false;
      if (inputs[1].ndim() == 1 && inputs[1].shape(0) == dim) {
        weight_mode = 1;
      } else if (inputs[1].size() == 1) {
        weight_mode = 2; // unit/scalar weight (e.g. normalize_qk rms_norm(q, None))
      } else {
        return false;
      }
    }
    const auto [unused_fn, eps] = rn->state();
    (void)unused_fn;
    const uint32_t num_rows =
        static_cast<uint32_t>(x.size() / static_cast<size_t>(dim));
    // Decode-only guard: prefill chunks (seq_len > 4) stay 100% on Vulkan
    // so prefill never ping-pongs between Vulkan QMM and AGX RMSNorm.
    if (num_rows == 0u || num_rows > 64u || is_prefill_shape(x)) return false;
    MlxAgxRmsNormDesc desc{};
    desc.num_rows = num_rows;
    desc.dim = static_cast<uint32_t>(dim);
    desc.eps = eps;
    desc.has_weight = weight_mode;
    desc.x_row_stride = static_cast<uint32_t>(dim);
    desc.dtype = out_dt;
    if (x.flags().row_contiguous) {
      if (!fill_buffer_desc(x, false, &desc.x) || !uma_ok(desc.x)) return false;
    } else {
      // Support 2D-strided views like split(q_proj, 2, -1) -> (1, 1, H, D) with stride[-2] > D.
      if (x.ndim() < 2 || x.strides(-1) != 1 || x.strides(-2) < dim) return false;
      for (int d = 0; d < x.ndim() - 2; ++d) {
        if (x.shape(d) != 1) return false;
      }
      const auto* xvb = static_cast<const VulkanBuffer*>(x.buffer().ptr());
      if (!agx_buffer_placement_ok(xvb)) return false;
      const int64_t row_stride = x.strides(-2);
      const size_t span_bytes =
          (static_cast<size_t>(num_rows - 1u) * static_cast<size_t>(row_stride) +
           static_cast<size_t>(dim)) * x.itemsize();
      if (x.offset() + span_bytes > xvb->size) return false;
      desc.x_row_stride = static_cast<uint32_t>(row_stride);
      desc.x.buf_id = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(xvb->buffer));
      desc.x.cpu_ptr = xvb->data;
      desc.x.alloc_bytes = xvb->size;
      desc.x.byte_offset = x.offset();
      desc.x.view_bytes = span_bytes;
      desc.x.is_immutable = 0;
      desc.x.is_device_local = xvb->device_local ? 1 : 0;
      if (!uma_ok(desc.x)) return false;
    }
    if (weight_mode == 1) {
      if (!fill_buffer_desc(inputs[1], true, &desc.weight) || !uma_ok(desc.weight)) {
        return false;
      }
    } else if (weight_mode == 2) {
      const auto* wvb = static_cast<const VulkanBuffer*>(inputs[1].buffer().ptr());
      if (!agx_buffer_placement_ok(wvb)) return false;
      desc.weight.buf_id = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(wvb->buffer));
      desc.weight.cpu_ptr = wvb->data;
      desc.weight.alloc_bytes = wvb->size;
      desc.weight.byte_offset = inputs[1].offset();
      desc.weight.view_bytes = inputs[1].itemsize();
      desc.weight.is_immutable = wvb->inference_weight ? 1 : 0;
      desc.weight.is_device_local = wvb->device_local ? 1 : 0;
      if (!uma_ok(desc.weight)) return false;
    }
    arr.set_data(allocator::malloc(arr.nbytes()));
    if (!fill_buffer_desc(arr, false, &desc.out)) return false;
    const uint64_t sid = static_cast<uint64_t>(stream.index);
    return eval_and_retain(
        rt,
        sid,
        {&x, weight_mode != 0 ? &inputs[1] : nullptr, &arr},
        {&arr},
        "[mlx-agx] RMSNorm AGX execution failed",
        [&] { return rt.api->try_eval_rmsnorm(rt.ctx, sid, &desc); });
  }

  // Fused fast::RMSNormGated (bfloat16): zero-shader decomposition inside the
  // open AGX CDM stream:
  //   DMABUF + try_eval_cast: exact FP32 _precise_swiglu (5 dispatches, 0 ULP vs Vulkan):
  //     1. try_eval_rmsnorm(x, w, eps) -> tmp (rounds to bf16, matching fast_norm_gated_sg128.comp:79)
  //     2. try_eval_cast(BF16 -> F32, gate -> gate_f32)
  //     3. try_eval_cast(BF16 -> F32, tmp -> tmp_f32)
  //     4. try_eval_elemwise(SWIGLU, F32, gate_f32, tmp_f32 -> sw_f32)
  //     5. try_eval_cast(F32 -> BF16, sw_f32 -> out_arr)
  //   STAGED_UMA (where try_eval_cast declines): 2-dispatch BF16 elemwise(SWIGLU).
  if (auto* rng = dynamic_cast<fast::RMSNormGated*>(&arr.primitive())) {
    if (!rt.api->try_eval_rmsnorm || !rt.api->try_eval_elemwise ||
        env_flag_set("MLX_AGX_NO_RMSNORM_GATED")) {
      return false;
    }
    const bool precise_f32 =
        (rt.api->transfer_mode(rt.ctx) == MLX_AGX_MODE_DMABUF_SYNCFD &&
         rt.api->try_eval_cast != nullptr);
    const auto& inputs = arr.inputs();
    if (arr.dtype() != bfloat16 || inputs.size() != 3 ||
        inputs[0].dtype() != bfloat16 || inputs[1].dtype() != bfloat16 ||
        inputs[2].dtype() != bfloat16) {
      return false;
    }
    const array& x = inputs[0];
    const array& gate = inputs[1];
    const array& w = inputs[2];
    if (x.ndim() < 1 || x.shape() != arr.shape() || gate.shape() != x.shape() ||
        x.size() == 0 || x.size() > 65536u || is_prefill_shape(x) ||
        !x.flags().row_contiguous || !gate.flags().row_contiguous ||
        (x.offset() & 1) != 0 || (gate.offset() & 1) != 0 || (w.offset() & 1) != 0 ||
        omarchy::peek_unit_weight(w).has_value()) {
      return false;
    }
    const int64_t dim = x.shape(-1);
    if (dim <= 0) return false;
    const uint32_t num_rows =
        static_cast<uint32_t>(x.size() / static_cast<size_t>(dim));
    if (num_rows == 0u || num_rows > 64u) return false;
    const auto [unused_fn, eps] = rng->state();
    (void)unused_fn;

    MlxAgxRmsNormDesc rn_desc{};
    rn_desc.num_rows = num_rows;
    rn_desc.dim = static_cast<uint32_t>(dim);
    rn_desc.eps = eps;
    rn_desc.x_row_stride = static_cast<uint32_t>(dim);
    rn_desc.dtype = MLX_AGX_DTYPE_BF16;
    if (!fill_buffer_desc(x, false, &rn_desc.x) || !uma_ok(rn_desc.x)) return false;
    if (w.ndim() == 1 && w.shape(0) == dim) {
      rn_desc.has_weight = 1;
      if (!fill_buffer_desc(w, true, &rn_desc.weight) || !uma_ok(rn_desc.weight)) {
        return false;
      }
    } else if (w.size() == 1) {
      rn_desc.has_weight = 2;
      const auto* wvb = static_cast<const VulkanBuffer*>(w.buffer().ptr());
      if (!agx_buffer_placement_ok(wvb) || w.offset() + w.itemsize() > wvb->size) {
        return false;
      }
      rn_desc.weight.buf_id = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(wvb->buffer));
      rn_desc.weight.cpu_ptr = wvb->data;
      rn_desc.weight.alloc_bytes = wvb->size;
      rn_desc.weight.byte_offset = w.offset();
      rn_desc.weight.view_bytes = w.itemsize();
      rn_desc.weight.is_immutable = wvb->inference_weight ? 1 : 0;
      rn_desc.weight.is_device_local = wvb->device_local ? 1 : 0;
      if (!uma_ok(rn_desc.weight)) return false;
    } else {
      return false;
    }

    MlxAgxBufferDesc gate_desc{};
    if (!fill_buffer_desc(gate, false, &gate_desc) || !uma_ok(gate_desc)) {
      return false;
    }

    array tmp(arr.shape(), bfloat16, nullptr, {});
    tmp.set_data(allocator::malloc(arr.nbytes()));
    array out_arr(arr.shape(), bfloat16, nullptr, {});
    out_arr.set_data(allocator::malloc(arr.nbytes()));
    MlxAgxBufferDesc tmp_d{}, out_d{};
    if (!fill_buffer_desc(tmp, false, &tmp_d) || !uma_ok(tmp_d) ||
        !fill_buffer_desc(out_arr, false, &out_d) || !uma_ok(out_d)) {
      return false;
    }
    rn_desc.out = tmp_d;

    std::optional<array> gate_f32, tmp_f32, sw_f32;
    MlxAgxCastDesc cast_gate_f32{}, cast_tmp_f32{}, cast_out_bf16{};
    MlxAgxElemwiseDesc el_desc{};
    el_desc.count = static_cast<uint32_t>(arr.size());
    el_desc.op = MLX_AGX_ELEM_SWIGLU;
    el_desc.a_mode = MLX_AGX_BCAST_NONE;
    el_desc.b_mode = MLX_AGX_BCAST_NONE;

    const array* all_arrs[8];
    size_t n_all = 0;
    const array* wr_arrs[5];
    size_t n_wr = 0;
    all_arrs[n_all++] = &x;
    all_arrs[n_all++] = &gate;
    all_arrs[n_all++] = &w;
    all_arrs[n_all++] = &tmp;
    wr_arrs[n_wr++] = &tmp;

    if (precise_f32) {
      gate_f32.emplace(arr.shape(), float32, nullptr, std::vector<array>{});
      gate_f32->set_data(allocator::malloc(gate_f32->nbytes()));
      tmp_f32.emplace(arr.shape(), float32, nullptr, std::vector<array>{});
      tmp_f32->set_data(allocator::malloc(tmp_f32->nbytes()));
      sw_f32.emplace(arr.shape(), float32, nullptr, std::vector<array>{});
      sw_f32->set_data(allocator::malloc(sw_f32->nbytes()));
      MlxAgxBufferDesc gate_f32_d{}, tmp_f32_d{}, sw_f32_d{};
      if (!fill_buffer_desc(*gate_f32, false, &gate_f32_d) ||
          !fill_buffer_desc(*tmp_f32, false, &tmp_f32_d) ||
          !fill_buffer_desc(*sw_f32, false, &sw_f32_d)) {
        return false;
      }
      cast_gate_f32.count = el_desc.count;
      cast_gate_f32.src_dtype = MLX_AGX_DTYPE_BF16;
      cast_gate_f32.dst_dtype = MLX_AGX_DTYPE_F32;
      cast_gate_f32.src = gate_desc;
      cast_gate_f32.dst = gate_f32_d;

      cast_tmp_f32.count = el_desc.count;
      cast_tmp_f32.src_dtype = MLX_AGX_DTYPE_BF16;
      cast_tmp_f32.dst_dtype = MLX_AGX_DTYPE_F32;
      cast_tmp_f32.src = tmp_d;
      cast_tmp_f32.dst = tmp_f32_d;

      el_desc.dtype = MLX_AGX_DTYPE_F32;
      el_desc.a = gate_f32_d;
      el_desc.b = tmp_f32_d;
      el_desc.out = sw_f32_d;

      cast_out_bf16.count = el_desc.count;
      cast_out_bf16.src_dtype = MLX_AGX_DTYPE_F32;
      cast_out_bf16.dst_dtype = MLX_AGX_DTYPE_BF16;
      cast_out_bf16.src = sw_f32_d;
      cast_out_bf16.dst = out_d;

      all_arrs[n_all++] = &*gate_f32;
      all_arrs[n_all++] = &*tmp_f32;
      all_arrs[n_all++] = &*sw_f32;
      wr_arrs[n_wr++] = &*gate_f32;
      wr_arrs[n_wr++] = &*tmp_f32;
      wr_arrs[n_wr++] = &*sw_f32;
    } else {
      el_desc.dtype = MLX_AGX_DTYPE_BF16;
      el_desc.a = gate_desc;
      el_desc.b = tmp_d;
      el_desc.out = out_d;
    }
    all_arrs[n_all++] = &out_arr;
    wr_arrs[n_wr++] = &out_arr;

    if (!has_dmabuf_fd_headroom(rt, std::span<const array* const>(all_arrs, n_all))) {
      return false;
    }
    const uint64_t sid = static_cast<uint64_t>(stream.index);
    if (eval_and_retain(
            rt,
            sid,
            std::span<const array* const>(all_arrs, n_all),
            std::span<const array* const>(wr_arrs, n_wr),
            "[mlx-agx] RMSNormGated AGX execution failed",
            [&] {
              const int r1 = rt.api->try_eval_rmsnorm(rt.ctx, sid, &rn_desc);
              if (r1 <= 0) return r1;
              if (precise_f32) {
                if (rt.api->try_eval_cast(rt.ctx, sid, &cast_gate_f32) != 1) return -1;
                if (rt.api->try_eval_cast(rt.ctx, sid, &cast_tmp_f32) != 1) return -1;
                if (rt.api->try_eval_elemwise(rt.ctx, sid, &el_desc) != 1) return -1;
                if (rt.api->try_eval_cast(rt.ctx, sid, &cast_out_bf16) != 1) return -1;
                return 1;
              }
              const int r2 = rt.api->try_eval_elemwise(rt.ctx, sid, &el_desc);
              return (r2 == 1) ? 1 : -1;
            })) {
      arr.copy_shared_buffer(out_arr);
      return true;
    }
    return false;
  }

  // Fused fast::RMSNormScaled (bfloat16): zero-shader decomposition inside the
  // open AGX CDM stream:
  //   1. try_eval_rmsnorm(x, w, eps) -> tmp (rounds to bf16, matching fast_norm_gated_sg128.comp:79)
  //   2. try_eval_elemwise(MUL, tmp, bf16_scalar(scale), BCAST_SCALAR) -> out
  if (auto* rns = dynamic_cast<fast::RMSNormScaled*>(&arr.primitive())) {
    if (!rt.api->try_eval_rmsnorm || !rt.api->try_eval_elemwise ||
        env_flag_set("MLX_AGX_NO_RMSNORM_SCALED")) {
      return false;
    }
    const auto& inputs = arr.inputs();
    if (arr.dtype() != bfloat16 || inputs.size() != 2 ||
        inputs[0].dtype() != bfloat16 || inputs[1].dtype() != bfloat16) {
      return false;
    }
    const array& x = inputs[0];
    const array& w = inputs[1];
    if (x.ndim() < 1 || x.shape() != arr.shape() ||
        x.size() == 0 || x.size() > 65536u || is_prefill_shape(x) ||
        !x.flags().row_contiguous || (x.offset() & 1) != 0 || (w.offset() & 1) != 0 ||
        omarchy::peek_unit_weight(w).has_value()) {
      return false;
    }
    const int64_t dim = x.shape(-1);
    if (dim <= 0) return false;
    const uint32_t num_rows =
        static_cast<uint32_t>(x.size() / static_cast<size_t>(dim));
    if (num_rows == 0u || num_rows > 64u) return false;
    const auto [unused_fn, eps, scale] = rns->state();
    (void)unused_fn;

    MlxAgxRmsNormDesc rn_desc{};
    rn_desc.num_rows = num_rows;
    rn_desc.dim = static_cast<uint32_t>(dim);
    rn_desc.eps = eps;
    rn_desc.x_row_stride = static_cast<uint32_t>(dim);
    rn_desc.dtype = MLX_AGX_DTYPE_BF16;
    if (!fill_buffer_desc(x, false, &rn_desc.x) || !uma_ok(rn_desc.x)) return false;
    if (w.ndim() == 1 && w.shape(0) == dim) {
      rn_desc.has_weight = 1;
      if (!fill_buffer_desc(w, true, &rn_desc.weight) || !uma_ok(rn_desc.weight)) {
        return false;
      }
    } else if (w.size() == 1) {
      rn_desc.has_weight = 2;
      const auto* wvb = static_cast<const VulkanBuffer*>(w.buffer().ptr());
      if (!agx_buffer_placement_ok(wvb) || w.offset() + w.itemsize() > wvb->size) {
        return false;
      }
      rn_desc.weight.buf_id = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(wvb->buffer));
      rn_desc.weight.cpu_ptr = wvb->data;
      rn_desc.weight.alloc_bytes = wvb->size;
      rn_desc.weight.byte_offset = w.offset();
      rn_desc.weight.view_bytes = w.itemsize();
      rn_desc.weight.is_immutable = wvb->inference_weight ? 1 : 0;
      rn_desc.weight.is_device_local = wvb->device_local ? 1 : 0;
      if (!uma_ok(rn_desc.weight)) return false;
    } else {
      return false;
    }

    array scale_arr(Shape{1}, bfloat16, nullptr, {});
    scale_arr.set_data(allocator::malloc(sizeof(uint16_t)));
    auto* svb = static_cast<VulkanBuffer*>(scale_arr.buffer().ptr());
    if (!agx_buffer_placement_ok(svb) || !svb->data || !svb->coherent ||
        svb->device_local || svb->size < sizeof(uint16_t)) {
      return false;
    }
    const uint16_t scale_bf16 = f32_to_bf16_rne(scale);
    std::memcpy(svb->data, &scale_bf16, sizeof(scale_bf16));

    MlxAgxElemwiseDesc el_desc{};
    el_desc.count = static_cast<uint32_t>(arr.size());
    el_desc.op = MLX_AGX_ELEM_MUL;
    el_desc.dtype = MLX_AGX_DTYPE_BF16;
    el_desc.a_mode = MLX_AGX_BCAST_NONE;
    el_desc.b_mode = MLX_AGX_BCAST_SCALAR;
    if (!fill_buffer_desc(scale_arr, false, &el_desc.b) || !uma_ok(el_desc.b)) {
      return false;
    }

    array tmp(arr.shape(), bfloat16, nullptr, {});
    tmp.set_data(allocator::malloc(arr.nbytes()));
    array out_arr(arr.shape(), bfloat16, nullptr, {});
    out_arr.set_data(allocator::malloc(arr.nbytes()));
    if (!fill_buffer_desc(tmp, false, &rn_desc.out) || !uma_ok(rn_desc.out) ||
        !fill_buffer_desc(tmp, false, &el_desc.a) || !uma_ok(el_desc.a) ||
        !fill_buffer_desc(out_arr, false, &el_desc.out) || !uma_ok(el_desc.out)) {
      return false;
    }
    if (!has_dmabuf_fd_headroom(rt, {&x, &w, &scale_arr, &tmp, &out_arr})) {
      return false;
    }
    const uint64_t sid = static_cast<uint64_t>(stream.index);
    if (eval_and_retain(
            rt,
            sid,
            {&x, &w, &scale_arr, &tmp, &out_arr},
            {&tmp, &out_arr},
            "[mlx-agx] RMSNormScaled AGX execution failed",
            [&] {
              const int r1 = rt.api->try_eval_rmsnorm(rt.ctx, sid, &rn_desc);
              if (r1 <= 0) return r1;
              const int r2 = rt.api->try_eval_elemwise(rt.ctx, sid, &el_desc);
              return (r2 == 1) ? 1 : -1;
            })) {
      arr.copy_shared_buffer(out_arr);
      return true;
    }
    return false;
  }

  if (dynamic_cast<Add*>(&arr.primitive()) ||
      dynamic_cast<Multiply*>(&arr.primitive()) ||
      dynamic_cast<Divide*>(&arr.primitive()) ||
      dynamic_cast<Sigmoid*>(&arr.primitive())) {
    const bool is_sig = (dynamic_cast<Sigmoid*>(&arr.primitive()) != nullptr);
    const bool is_add = (dynamic_cast<Add*>(&arr.primitive()) != nullptr);
    const bool is_div = (dynamic_cast<Divide*>(&arr.primitive()) != nullptr);
    const auto& inputs = arr.inputs();
    if (is_sig) {
      if (inputs.size() != 1 || inputs[0].shape() != arr.shape() ||
          inputs[0].dtype() != arr.dtype() || arr.size() == 0) {
        return false;
      }
    } else {
      if (inputs.size() != 2 || inputs[0].shape() != arr.shape() ||
          inputs[1].shape() != arr.shape() || inputs[0].dtype() != arr.dtype() ||
          inputs[1].dtype() != arr.dtype() || arr.size() == 0) {
        return false;
      }
    }
    if (arr.size() > 65536u || is_prefill_shape(arr)) {
      return false; // Keep prefill chunks on Vulkan (zero prefill ping-pong).
    }
    auto analyze_bcast = [&](const array& in, uint32_t* mode_out, uint32_t* inner_out,
                             MlxAgxBufferDesc* d_out) -> bool {
      if (in.flags().row_contiguous) {
        *mode_out = MLX_AGX_BCAST_NONE;
        *inner_out = 0u;
        return fill_buffer_desc(in, false, d_out);
      }
      const auto* vb = static_cast<const VulkanBuffer*>(in.buffer().ptr());
      if (!agx_buffer_placement_ok(vb)) return false;
      const int nd = in.ndim();
      bool all_zero = true;
      for (int d = 0; d < nd; ++d) {
        if (in.shape(d) > 1 && in.strides(d) != 0) {
          all_zero = false;
          break;
        }
      }
      if (all_zero) {
        *mode_out = MLX_AGX_BCAST_SCALAR;
        *inner_out = 0u;
        d_out->buf_id = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(vb->buffer));
        d_out->cpu_ptr = vb->data;
        d_out->alloc_bytes = vb->size;
        d_out->byte_offset = in.offset();
        d_out->view_bytes = in.itemsize();
        d_out->is_immutable = 0;
        d_out->is_device_local = vb->device_local ? 1 : 0;
        return in.offset() + in.itemsize() <= vb->size;
      }
      // Check trailing broadcast: (R, 1) -> (R, D) => idx / inner_dim
      int split = nd;
      size_t inner = 1;
      while (split > 0 && (in.shape(split - 1) == 1 || in.strides(split - 1) == 0)) {
        inner *= static_cast<size_t>(in.shape(split - 1));
        --split;
      }
      if (split > 0 && inner > 1) {
        int64_t expected_stride = 1;
        bool ok = true;
        size_t outer = 1;
        for (int d = split - 1; d >= 0; --d) {
          if (in.shape(d) > 1) {
            if (in.strides(d) != expected_stride) { ok = false; break; }
            expected_stride *= in.shape(d);
            outer *= static_cast<size_t>(in.shape(d));
          }
        }
        if (ok) {
          const size_t vbytes = outer * in.itemsize();
          if (in.offset() + vbytes > vb->size) return false;
          *mode_out = MLX_AGX_BCAST_REPEAT;
          *inner_out = static_cast<uint32_t>(inner);
          d_out->buf_id = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(vb->buffer));
          d_out->cpu_ptr = vb->data;
          d_out->alloc_bytes = vb->size;
          d_out->byte_offset = in.offset();
          d_out->view_bytes = vbytes;
          d_out->is_immutable = 0;
          d_out->is_device_local = vb->device_local ? 1 : 0;
          return true;
        }
      }
      // Check leading broadcast: (1, D) -> (R, D) => idx % inner_dim
      int lead = 0;
      while (lead < nd && (in.shape(lead) == 1 || in.strides(lead) == 0)) {
        ++lead;
      }
      if (lead > 0 && lead < nd) {
        int64_t expected_stride = 1;
        bool ok = true;
        size_t tail = 1;
        for (int d = nd - 1; d >= lead; --d) {
          if (in.shape(d) > 1) {
            if (in.strides(d) != expected_stride) { ok = false; break; }
            expected_stride *= in.shape(d);
            tail *= static_cast<size_t>(in.shape(d));
          }
        }
        if (ok) {
          const size_t vbytes = tail * in.itemsize();
          if (in.offset() + vbytes > vb->size) return false;
          *mode_out = MLX_AGX_BCAST_TILE;
          *inner_out = static_cast<uint32_t>(tail);
          d_out->buf_id = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(vb->buffer));
          d_out->cpu_ptr = vb->data;
          d_out->alloc_bytes = vb->size;
          d_out->byte_offset = in.offset();
          d_out->view_bytes = vbytes;
          d_out->is_immutable = 0;
          d_out->is_device_local = vb->device_local ? 1 : 0;
          return true;
        }
      }
      return false;
    };

    MlxAgxElemwiseDesc desc{};
    desc.count = static_cast<uint32_t>(arr.size());
    desc.op = is_sig ? MLX_AGX_ELEM_SIGMOID
                     : (is_add ? MLX_AGX_ELEM_ADD
                               : (is_div ? MLX_AGX_ELEM_DIV : MLX_AGX_ELEM_MUL));
    desc.dtype = out_dt;
    uint32_t a_inner = 0u, b_inner = 0u;
    if (!analyze_bcast(inputs[0], &desc.a_mode, &a_inner, &desc.a) || !uma_ok(desc.a)) {
      return false;
    }
    if (!is_sig) {
      if (!analyze_bcast(inputs[1], &desc.b_mode, &b_inner, &desc.b) || !uma_ok(desc.b)) {
        return false;
      }
      if (a_inner != 0u && b_inner != 0u && a_inner != b_inner) {
        return false;
      }
      desc.inner_dim = (a_inner != 0u) ? a_inner : b_inner;
    }
    arr.set_data(allocator::malloc(arr.nbytes()));
    if (!fill_buffer_desc(arr, false, &desc.out)) return false;
    const uint64_t sid = static_cast<uint64_t>(stream.index);
    return eval_and_retain(
        rt,
        sid,
        {&inputs[0], !is_sig ? &inputs[1] : nullptr, &arr},
        {&arr},
        "[mlx-agx] Elemwise AGX execution failed",
        [&] { return rt.api->try_eval_elemwise(rt.ctx, sid, &desc); });
  }

  if (auto* rp = dynamic_cast<fast::RoPE*>(&arr.primitive())) {
    if (!rt.api->try_eval_rope) return false;
    // Decline cleanly if Vulkan's eager planner claimed this RoPE output for a
    // direct KV-cache redirect write.
    if (omarchy::find_rope_kv_redirect(arr) != nullptr) {
      return false;
    }
    const auto [unused_fn, dims, traditional, base, scale, forward, has_norm, norm_eps] =
        rp->state();
    (void)unused_fn;
    const auto& inputs = arr.inputs();
    const size_t expected_inputs = has_norm ? 3u : 2u;
    if (!forward || base <= 0.0f || inputs.size() != expected_inputs ||
        inputs[0].ndim() < 3 || inputs[0].dtype() != arr.dtype() ||
        inputs[0].shape() != arr.shape() ||
        inputs[1].size() != 1 || inputs[1].dtype() != int32) {
      return false;
    }
    // Match omarchy-mlx RoPE host-constant proof: only read scalar offset
    // directly when it has no in-flight GPU producer.
    if (inputs[1].status() != array::Status::available ||
        inputs[1].has_primitive()) {
      return false;
    }
    const auto* off_vb = static_cast<const VulkanBuffer*>(inputs[1].buffer().ptr());
    if (!off_vb || !off_vb->data || !off_vb->coherent || off_vb->device_local ||
        inputs[1].offset() + sizeof(int32_t) > off_vb->size) {
      return false;
    }
    const auto off_snap = allocator().buffer_stamp_snapshot(off_vb);
    if (off_snap.transfer_in_flight || off_snap.agx_write_pending > 0) {
      return false;
    }
    if (off_snap.completion != 0 &&
        (off_snap.completion == kPendingCompletion ||
         off_snap.completion > device().completions().drained_value())) {
      return false;
    }
    int32_t off_val = 0;
    std::memcpy(&off_val, static_cast<const uint8_t*>(off_vb->data) + inputs[1].offset(), 4);
    if (off_val < 0 || off_val > 500000) return false;

    const array& x = inputs[0];
    const int64_t hd = x.shape(-1);
    const int64_t seq = x.shape(-2);
    if (hd <= 0 || (hd & 1) != 0 || dims <= 0 || (dims & 1) != 0 || dims > hd ||
        seq <= 0 || seq > 4 || x.size() == 0 ||
        (x.offset() % x.itemsize()) != 0) {
      return false;
    }
    const uint32_t batch_heads =
        static_cast<uint32_t>(x.size() / static_cast<size_t>(seq * hd));
    if (batch_heads == 0u) return false;

    MlxAgxRopeDesc desc{};
    desc.batch_heads = batch_heads;
    desc.seq_len = static_cast<uint32_t>(seq);
    desc.head_dim = static_cast<uint32_t>(hd);
    desc.rope_dims = static_cast<uint32_t>(dims);
    desc.offset = static_cast<uint32_t>(off_val);
    desc.traditional = traditional ? 1 : 0;
    desc.base = base;
    desc.scale = scale;
    desc.dtype = out_dt;

    const uint64_t sid = static_cast<uint64_t>(stream.index);
    if (!has_norm) {
      if (!fill_buffer_desc(x, false, &desc.x) || !uma_ok(desc.x)) return false;
      array out_arr(arr.shape(), arr.dtype(), nullptr, {});
      out_arr.set_data(allocator::malloc(arr.nbytes()));
      if (!fill_buffer_desc(out_arr, false, &desc.out) || !uma_ok(desc.out)) {
        return false;
      }
      if (eval_and_retain(
              rt,
              sid,
              {&x, &out_arr},
              {&out_arr},
              "[mlx-agx] RoPE AGX execution failed",
              [&] { return rt.api->try_eval_rope(rt.ctx, sid, &desc); })) {
        arr.copy_shared_buffer(out_arr);
        return true;
      }
      return false;
    }

    // Fused fast::RoPE(has_norm=true): zero-shader decomposition inside the
    // open AGX CDM stream:
    //   1. try_eval_rmsnorm(x, norm_weight, norm_eps) -> tmp (rounds to out_dt)
    //   2. try_eval_rope(tmp, offset, ...) -> out
    if (!rt.api->try_eval_rmsnorm || env_flag_set("MLX_AGX_NO_FUSED_ROPE")) {
      return false;
    }
    const uint32_t num_rows = batch_heads * static_cast<uint32_t>(seq);
    if (num_rows == 0u || num_rows > 64u || is_prefill_shape(x)) return false;
    const array& norm_w = inputs[2];
    if (norm_w.dtype() != arr.dtype() || (norm_w.offset() % norm_w.itemsize()) != 0 ||
        omarchy::peek_unit_weight(norm_w).has_value()) {
      return false;
    }
    int weight_mode = 0;
    MlxAgxRmsNormDesc rn_desc{};
    rn_desc.num_rows = num_rows;
    rn_desc.dim = static_cast<uint32_t>(hd);
    rn_desc.eps = norm_eps;
    rn_desc.x_row_stride = static_cast<uint32_t>(hd);
    rn_desc.dtype = out_dt;
    if (norm_w.ndim() == 1 && norm_w.shape(0) == hd) {
      weight_mode = 1;
      if (!fill_buffer_desc(norm_w, true, &rn_desc.weight) || !uma_ok(rn_desc.weight)) {
        return false;
      }
    } else if (norm_w.size() == 1) {
      weight_mode = 2;
      const auto* wvb = static_cast<const VulkanBuffer*>(norm_w.buffer().ptr());
      if (!agx_buffer_placement_ok(wvb) ||
          norm_w.offset() + norm_w.itemsize() > wvb->size) {
        return false;
      }
      rn_desc.weight.buf_id = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(wvb->buffer));
      rn_desc.weight.cpu_ptr = wvb->data;
      rn_desc.weight.alloc_bytes = wvb->size;
      rn_desc.weight.byte_offset = norm_w.offset();
      rn_desc.weight.view_bytes = norm_w.itemsize();
      rn_desc.weight.is_immutable = wvb->inference_weight ? 1 : 0;
      rn_desc.weight.is_device_local = wvb->device_local ? 1 : 0;
      if (!uma_ok(rn_desc.weight)) return false;
    } else {
      return false;
    }
    rn_desc.has_weight = weight_mode;

    if (x.flags().row_contiguous) {
      if (!fill_buffer_desc(x, false, &rn_desc.x) || !uma_ok(rn_desc.x)) return false;
    } else {
      // Support single-token strided views such as Qwen3.6's
      // split(q_proj, 2, -1).transpose(0, 2, 1, 3) -> [B, H, 1, D] with
      // strides(-1) == 1 and strides(-3) >= D.
      if (seq != 1 || x.strides(-1) != 1 || x.strides(-3) < hd) {
        return false;
      }
      const int nd = x.ndim();
      const int64_t row_stride = x.strides(nd - 3);
      if (row_stride > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
        return false;
      }
      int64_t expected_stride = 0;
      bool stride_overflow =
          (x.shape(nd - 3) > 0 &&
           row_stride > std::numeric_limits<int64_t>::max() / x.shape(nd - 3));
      if (!stride_overflow) {
        expected_stride = row_stride * x.shape(nd - 3);
      }
      for (int d = nd - 4; d >= 0; --d) {
        if (x.shape(d) > 1) {
          if (stride_overflow || x.strides(d) != expected_stride) {
            return false;
          }
          if (expected_stride > std::numeric_limits<int64_t>::max() / x.shape(d)) {
            stride_overflow = true;
          } else {
            expected_stride *= x.shape(d);
          }
        }
      }
      const auto* xvb = static_cast<const VulkanBuffer*>(x.buffer().ptr());
      if (!agx_buffer_placement_ok(xvb)) return false;
      const int64_t x_off_i64 = x.offset();
      if (x_off_i64 < 0) return false;
      const size_t x_off = static_cast<size_t>(x_off_i64);
      const size_t itemsize = x.itemsize();
      const size_t u_rows_m1 = static_cast<size_t>(num_rows - 1u);
      const size_t u_stride = static_cast<size_t>(row_stride);
      const size_t u_hd = static_cast<size_t>(hd);
      if (itemsize == 0u) return false;
      if (u_rows_m1 > 0u && u_stride > std::numeric_limits<size_t>::max() / u_rows_m1) {
        return false;
      }
      const size_t rows_span = u_rows_m1 * u_stride;
      if (u_hd > std::numeric_limits<size_t>::max() - rows_span) {
        return false;
      }
      const size_t span_elems = rows_span + u_hd;
      if (span_elems > std::numeric_limits<size_t>::max() / itemsize) {
        return false;
      }
      const size_t span_bytes = span_elems * itemsize;
      if (span_bytes > std::numeric_limits<size_t>::max() - x_off ||
          x_off + span_bytes > xvb->size) {
        return false;
      }
      rn_desc.x_row_stride = static_cast<uint32_t>(row_stride);
      rn_desc.x.buf_id = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(xvb->buffer));
      rn_desc.x.cpu_ptr = xvb->data;
      rn_desc.x.alloc_bytes = xvb->size;
      rn_desc.x.byte_offset = x_off;
      rn_desc.x.view_bytes = span_bytes;
      rn_desc.x.is_immutable = 0;
      rn_desc.x.is_device_local = xvb->device_local ? 1 : 0;
      if (!uma_ok(rn_desc.x)) return false;
    }

    array tmp(arr.shape(), arr.dtype(), nullptr, {});
    tmp.set_data(allocator::malloc(arr.nbytes()));
    array out_arr(arr.shape(), arr.dtype(), nullptr, {});
    out_arr.set_data(allocator::malloc(arr.nbytes()));
    if (!fill_buffer_desc(tmp, false, &rn_desc.out) || !uma_ok(rn_desc.out) ||
        !fill_buffer_desc(tmp, false, &desc.x) || !uma_ok(desc.x) ||
        !fill_buffer_desc(out_arr, false, &desc.out) || !uma_ok(desc.out)) {
      return false;
    }
    if (!has_dmabuf_fd_headroom(rt, {&x, &norm_w, &tmp, &out_arr})) {
      return false;
    }
    if (eval_and_retain(
            rt,
            sid,
            {&x, &norm_w, &tmp, &out_arr},
            {&tmp, &out_arr},
            "[mlx-agx] RoPE(has_norm) AGX execution failed",
            [&] {
              const int r1 = rt.api->try_eval_rmsnorm(rt.ctx, sid, &rn_desc);
              if (r1 <= 0) {
                return r1;
              }
              const int r2 = rt.api->try_eval_rope(rt.ctx, sid, &desc);
              return (r2 == 1) ? 1 : -1;
            })) {
      arr.copy_shared_buffer(out_arr);
      return true;
    }
    return false;
  }

  if (auto* sdpa = dynamic_cast<fast::ScaledDotProductAttention*>(&arr.primitive())) {
    const auto& inputs = arr.inputs();
    // Contiguous decode (L_q == 1, no explicit array mask, no sinks, no lse output).
    if (inputs.size() != 3 || inputs[0].ndim() != 4 || inputs[1].ndim() != 4 ||
        inputs[2].ndim() != 4) {
      return false;
    }
    const auto [unused_fn, scale, do_causal, has_sinks, output_logsumexp, force_fused, two_segment_kv] =
        sdpa->state();
    (void)unused_fn;
    (void)do_causal;
    (void)force_fused;
    if (has_sinks || output_logsumexp || two_segment_kv) return false;
    const array& q = inputs[0];
    const array& k = inputs[1];
    const array& v = inputs[2];
    if (q.shape(2) != 1 || q.dtype() != arr.dtype() || k.dtype() != arr.dtype() ||
        v.dtype() != arr.dtype() || k.shape() != v.shape() || q.shape(0) != k.shape(0) ||
        q.shape(3) != k.shape(3)) {
      return false;
    }
    const int64_t hd = q.shape(3);
    const int64_t kv_len = k.shape(2);
    if (hd <= 0 || kv_len <= 0) return false;
    // Accept both contiguous K/V and pre-allocated KVCache slices where axis 2
    // is stepped by kv_stride = k.strides(1) / head_dim >= kv_len.
    if (k.strides(3) != 1 || k.strides(2) != hd || (k.strides(1) % hd) != 0 ||
        k.strides() != v.strides()) {
      return false;
    }
    const int64_t kv_stride = k.strides(1) / hd;
    if (kv_stride < kv_len ||
        (k.shape(0) > 1 && k.strides(0) != k.shape(1) * k.strides(1))) {
      return false;
    }
    auto fill_kv_desc = [&](const array& t, MlxAgxBufferDesc* out_d) -> bool {
      const auto* vb = static_cast<const VulkanBuffer*>(t.buffer().ptr());
      if (!agx_buffer_placement_ok(vb)) return false;
      const size_t span_elems =
          static_cast<size_t>(t.shape(0)) * static_cast<size_t>(t.shape(1)) *
          static_cast<size_t>(kv_stride) * static_cast<size_t>(hd);
      const size_t span_bytes = span_elems * t.itemsize();
      if (t.offset() + span_bytes > vb->size) return false;
      out_d->buf_id = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(vb->buffer));
      out_d->cpu_ptr = vb->data;
      out_d->alloc_bytes = vb->size;
      out_d->byte_offset = t.offset();
      out_d->view_bytes = span_bytes;
      out_d->is_immutable = 0;
      out_d->is_device_local = vb->device_local ? 1 : 0;
      return true;
    };
    MlxAgxSdpaDesc desc{};
    desc.batch = static_cast<uint32_t>(q.shape(0));
    desc.n_q_heads = static_cast<uint32_t>(q.shape(1));
    desc.n_kv_heads = static_cast<uint32_t>(k.shape(1));
    desc.kv_len = static_cast<uint32_t>(kv_len);
    desc.kv_stride = static_cast<uint32_t>(kv_stride);
    desc.head_dim = static_cast<uint32_t>(hd);
    desc.scale = scale;
    desc.dtype = out_dt;
    if (!fill_buffer_desc(q, false, &desc.q) || !uma_ok(desc.q) ||
        !fill_kv_desc(k, &desc.k) || !uma_ok(desc.k) ||
        !fill_kv_desc(v, &desc.v) || !uma_ok(desc.v)) {
      return false;
    }
    arr.set_data(allocator::malloc(arr.nbytes()));
    if (!fill_buffer_desc(arr, false, &desc.out)) return false;
    const uint64_t sid = static_cast<uint64_t>(stream.index);
    return eval_and_retain(
        rt,
        sid,
        {&q, &k, &v, &arr},
        {&arr},
        "[mlx-agx] SDPA decode AGX execution failed",
        [&] { return rt.api->try_eval_sdpa_decode(rt.ctx, sid, &desc); });
  }

  // 5. In-place 4D KV-cache decode append (SliceUpdate with donatable dense base).
  if (auto* su = dynamic_cast<SliceUpdate*>(&arr.primitive())) {
    const auto& inputs = arr.inputs();
    if (inputs.size() != 2) return false;
    const array& in = inputs[0];
    const array& upd = inputs[1];
    const auto [reduce_type, start_indices, end_indices, strides] = su->state();
    (void)end_indices;
    if (reduce_type != SliceUpdate::None || !in.is_donatable() ||
        !in.flags().row_contiguous || in.size() != in.data_size() ||
        (in.offset() % in.itemsize()) != 0 ||
        upd.data_shared_ptr() == in.data_shared_ptr() ||
        in.ndim() != 4 || upd.ndim() != 4 || !upd.flags().row_contiguous ||
        in.dtype() != upd.dtype() || in.dtype() != arr.dtype() ||
        start_indices.size() != 4 || strides.size() != 4) {
      return false;
    }
    if (strides[0] != 1 || strides[1] != 1 || strides[2] != 1 || strides[3] != 1 ||
        end_indices.size() != 4 ||
        start_indices[0] != 0 || start_indices[1] != 0 || start_indices[3] != 0 ||
        start_indices[2] < 0 || upd.shape(0) != in.shape(0) ||
        upd.shape(1) != in.shape(1) || upd.shape(3) != in.shape(3) ||
        upd.shape(2) <= 0 || upd.shape(2) > 4 ||
        end_indices[0] != in.shape(0) || end_indices[1] != in.shape(1) ||
        end_indices[2] != start_indices[2] + upd.shape(2) ||
        end_indices[3] != in.shape(3) ||
        start_indices[2] + upd.shape(2) > in.shape(2)) {
      return false;
    }
    const size_t eb = in.itemsize();
    if (eb != 2 && eb != 4) return false;
    if (!rt.api->try_eval_kv_append) return false;

    MlxAgxKvAppendDesc desc{};
    desc.batch_heads = static_cast<uint32_t>(in.shape(0) * in.shape(1));
    desc.t_upd = static_cast<uint32_t>(upd.shape(2));
    desc.head_dim = static_cast<uint32_t>(in.shape(3));
    desc.dst_head_stride = static_cast<uint32_t>(in.shape(2) * in.shape(3));
    desc.dst_pos_offset = static_cast<uint32_t>(start_indices[2] * in.shape(3));
    desc.elem_bytes = static_cast<uint32_t>(eb);
    if (!fill_buffer_desc(upd, false, &desc.src) || !uma_ok(desc.src) ||
        !fill_buffer_desc(in, false, &desc.dst) || !uma_ok(desc.dst)) {
      return false;
    }
    const uint64_t sid = static_cast<uint64_t>(stream.index);
    if (eval_and_retain(
            rt,
            sid,
            {&upd, &in},
            {&in},
            "[mlx-agx] KV append AGX execution failed",
            [&] { return rt.api->try_eval_kv_append(rt.ctx, sid, &desc); })) {
      arr.copy_shared_buffer(in);
      return true;
    }
    return false;
  }

  // 6. Generic decode AsType (F32 <-> BF16 <-> F16).
  if (dynamic_cast<AsType*>(&arr.primitive()) != nullptr) {
    if (!rt.api->try_eval_cast || arr.inputs().size() != 1 || arr.size() == 0 ||
        arr.size() > 65536u || is_prefill_shape(arr) || staged_uma) {
      return false;
    }
    const array& in = arr.inputs()[0];
    const int src_dt = to_agx_dtype(in.dtype());
    if ((src_dt != MLX_AGX_DTYPE_F32 && src_dt != MLX_AGX_DTYPE_BF16 &&
         src_dt != MLX_AGX_DTYPE_F16) ||
        src_dt == out_dt || !in.flags().row_contiguous) {
      return false;
    }
    MlxAgxCastDesc desc{};
    desc.count = static_cast<uint32_t>(arr.size());
    desc.src_dtype = src_dt;
    desc.dst_dtype = out_dt;
    if (!fill_buffer_desc(in, false, &desc.src)) return false;
    arr.set_data(allocator::malloc(arr.nbytes()));
    if (!fill_buffer_desc(arr, false, &desc.dst)) return false;
    const uint64_t sid = static_cast<uint64_t>(stream.index);
    return eval_and_retain(
        rt,
        sid,
        {&in, &arr},
        {&arr},
        "[mlx-agx] AsType AGX execution failed",
        [&] { return rt.api->try_eval_cast(rt.ctx, sid, &desc); });
  }

  // 7. Generic 2D-strided Reshape / Contiguous copy & Concatenate (decode sizes).
  if (dynamic_cast<Reshape*>(&arr.primitive()) != nullptr ||
      dynamic_cast<Contiguous*>(&arr.primitive()) != nullptr) {
    if (!rt.api->try_eval_copy_strided || arr.inputs().size() != 1 ||
        arr.size() == 0 || arr.size() > 65536u || is_prefill_shape(arr) || staged_uma) {
      return false;
    }
    const array& in = arr.inputs()[0];
    // Leave zero-work views to MLX's zero-cost copy_shared_buffer path, and
    // leave large-offset prefill tail slices (e.g. conv_input[:, -3:, :]) on Vulkan.
    if (is_zero_work_view(arr) || in.offset() > 65536u) return false;
    const size_t eb = in.itemsize();
    if ((eb != 2 && eb != 4) || in.size() != arr.size()) return false;
    const auto* ivb = static_cast<const VulkanBuffer*>(in.buffer().ptr());
    if (!agx_buffer_placement_ok(ivb)) return false;

    uint32_t rows = 1u, cols = static_cast<uint32_t>(in.size()), src_stride = cols;
    size_t span_bytes = in.size() * eb;
    if (!in.flags().row_contiguous) {
      if (in.ndim() < 2 || in.strides(-1) != 1 || in.strides(-2) < in.shape(-1)) {
        return false;
      }
      for (int d = 0; d < in.ndim() - 2; ++d) {
        if (in.shape(d) != 1) return false;
      }
      rows = static_cast<uint32_t>(in.shape(-2));
      cols = static_cast<uint32_t>(in.shape(-1));
      src_stride = static_cast<uint32_t>(in.strides(-2));
      span_bytes = (static_cast<size_t>(rows - 1u) * src_stride + cols) * eb;
    }
    if (in.offset() + span_bytes > ivb->size) return false;
    MlxAgxCopyStridedDesc desc{};
    desc.rows = rows;
    desc.cols = cols;
    desc.src_stride = src_stride;
    desc.dst_stride = cols;
    desc.elem_bytes = static_cast<uint32_t>(eb);
    desc.src.buf_id = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ivb->buffer));
    desc.src.cpu_ptr = ivb->data;
    desc.src.alloc_bytes = ivb->size;
    desc.src.byte_offset = in.offset();
    desc.src.view_bytes = span_bytes;
    desc.src.is_immutable = 0;
    desc.src.is_device_local = ivb->device_local ? 1 : 0;
    arr.set_data(allocator::malloc(arr.nbytes()));
    if (!fill_buffer_desc(arr, false, &desc.dst)) return false;
    const uint64_t sid = static_cast<uint64_t>(stream.index);
    return eval_and_retain(
        rt,
        sid,
        {&in, &arr},
        {&arr},
        "[mlx-agx] CopyStrided AGX execution failed",
        [&] { return rt.api->try_eval_copy_strided(rt.ctx, sid, &desc); });
  }

  if (auto* cat = dynamic_cast<Concatenate*>(&arr.primitive())) {
    if (!rt.api->try_eval_concat || arr.inputs().size() < 2 ||
        arr.inputs().size() > 8 || arr.size() == 0 || arr.size() > 65536u ||
        is_prefill_shape(arr) || staged_uma) {
      return false;
    }
    const size_t eb = arr.itemsize();
    if (eb != 2 && eb != 4) return false;
    int ax = cat->state();
    if (ax < 0) ax += arr.ndim();
    if (ax < 0 || ax >= arr.ndim()) return false;
    size_t outer = 1;
    for (int d = 0; d < ax; ++d) outer *= static_cast<size_t>(arr.shape(d));
    size_t inner = 1;
    for (int d = ax + 1; d < arr.ndim(); ++d) inner *= static_cast<size_t>(arr.shape(d));
    const size_t dst_row_elems = static_cast<size_t>(arr.shape(ax)) * inner;
    std::vector<MlxAgxBufferDesc> src_descs(arr.inputs().size());
    for (size_t i = 0; i < arr.inputs().size(); ++i) {
      const array& in = arr.inputs()[i];
      if (in.dtype() != arr.dtype() || in.size() == 0 ||
          !fill_buffer_desc(in, false, &src_descs[i])) {
        return false;
      }
    }
    arr.set_data(allocator::malloc(arr.nbytes()));
    MlxAgxBufferDesc dst_base{};
    if (!fill_buffer_desc(arr, false, &dst_base)) return false;
    std::vector<MlxAgxCopyStridedDesc> slices;
    slices.reserve(arr.inputs().size());
    size_t col_off = 0;
    for (size_t i = 0; i < arr.inputs().size(); ++i) {
      const size_t cols = static_cast<size_t>(arr.inputs()[i].shape(ax)) * inner;
      MlxAgxCopyStridedDesc desc{};
      desc.rows = static_cast<uint32_t>(outer);
      desc.cols = static_cast<uint32_t>(cols);
      desc.src_stride = static_cast<uint32_t>(cols);
      desc.dst_stride = static_cast<uint32_t>(dst_row_elems);
      desc.elem_bytes = static_cast<uint32_t>(eb);
      desc.src = src_descs[i];
      desc.dst = dst_base;
      desc.dst.byte_offset += col_off * eb;
      desc.dst.view_bytes = dst_base.view_bytes - col_off * eb;
      slices.push_back(desc);
      col_off += cols;
    }
    // Atomic concat resolves all slice VAs before recording any dispatch (§15).
    const array* buffers[9]; // up to eight inputs plus the output
    size_t count = 0;
    for (const auto& in : arr.inputs()) buffers[count++] = &in;
    buffers[count++] = &arr;
    const array* written[1] = {&arr};
    const uint64_t sid = static_cast<uint64_t>(stream.index);
    return eval_and_retain(
        rt,
        sid,
        std::span<const array* const>(buffers, count),
        std::span<const array* const>(written, 1u),
        "[mlx-agx] Concatenate AGX execution failed",
        [&] {
          return rt.api->try_eval_concat(
              rt.ctx, sid, slices.data(), static_cast<uint32_t>(slices.size()));
        });
  }

  // 8. Generic single-axis Reduce::Sum (router weight sum + MoE expert sum).
  if (auto* red = dynamic_cast<Reduce*>(&arr.primitive())) {
    if (!rt.api->try_eval_reduce_sum || arr.inputs().size() != 1 ||
        arr.size() == 0 || staged_uma || env_flag_set("MLX_AGX_NO_ROUTER")) {
      return false;
    }
    const auto [rtype, axes] = red->state();
    const array& in = arr.inputs()[0];
    if (rtype != Reduce::Sum || axes.size() != 1 || in.dtype() != arr.dtype() ||
        in.size() == 0 || in.size() > 65536u || is_prefill_shape(in) ||
        !in.flags().row_contiguous) {
      return false;
    }
    int ax = axes[0];
    if (ax < 0) ax += in.ndim();
    if (ax < 0 || ax >= in.ndim()) return false;
    size_t outer = 1, inner = 1;
    for (int d = 0; d < ax; ++d) outer *= static_cast<size_t>(in.shape(d));
    const size_t rlen = static_cast<size_t>(in.shape(ax));
    for (int d = ax + 1; d < in.ndim(); ++d) inner *= static_cast<size_t>(in.shape(d));
    MlxAgxReduceSumDesc desc{};
    desc.outer = static_cast<uint32_t>(outer);
    desc.reduce_len = static_cast<uint32_t>(rlen);
    desc.inner = static_cast<uint32_t>(inner);
    desc.dtype = out_dt;
    if (!fill_buffer_desc(in, false, &desc.x)) return false;
    arr.set_data(allocator::malloc(arr.nbytes()));
    if (!fill_buffer_desc(arr, false, &desc.out)) return false;
    const uint64_t sid = static_cast<uint64_t>(stream.index);
    return eval_and_retain(
        rt,
        sid,
        {&in, &arr},
        {&arr},
        "[mlx-agx] Reduce::Sum AGX execution failed",
        [&] { return rt.api->try_eval_reduce_sum(rt.ctx, sid, &desc); });
  }

  // 9. Generic last-axis Softmax (MoE router gates, N <= 4096).
  if (dynamic_cast<Softmax*>(&arr.primitive()) != nullptr) {
    if (!rt.api->try_eval_softmax || arr.inputs().size() != 1 ||
        arr.size() == 0 || arr.size() > 65536u || is_prefill_shape(arr) ||
        staged_uma || env_flag_set("MLX_AGX_NO_ROUTER")) {
      return false;
    }
    const array& in = arr.inputs()[0];
    if (in.dtype() != arr.dtype() || in.ndim() < 1 || !in.flags().row_contiguous) {
      return false;
    }
    const size_t dim = static_cast<size_t>(in.shape(-1));
    const size_t outer = in.size() / dim;
    if (dim == 0 || dim > 4096 || outer == 0 || outer > 64) return false;
    MlxAgxSoftmaxDesc desc{};
    desc.outer = static_cast<uint32_t>(outer);
    desc.dim = static_cast<uint32_t>(dim);
    desc.dtype = out_dt;
    if (!fill_buffer_desc(in, false, &desc.x)) return false;
    arr.set_data(allocator::malloc(arr.nbytes()));
    if (!fill_buffer_desc(arr, false, &desc.out)) return false;
    const uint64_t sid = static_cast<uint64_t>(stream.index);
    return eval_and_retain(
        rt,
        sid,
        {&in, &arr},
        {&arr},
        "[mlx-agx] Softmax AGX execution failed",
        [&] { return rt.api->try_eval_softmax(rt.ctx, sid, &desc); });
  }

  // 10. Generic last-axis GatherAxis (take_along_axis in MoE router).
  if (auto* ga = dynamic_cast<GatherAxis*>(&arr.primitive())) {
    if (!rt.api->try_eval_gather_axis || arr.inputs().size() != 2 ||
        arr.size() == 0 || arr.size() > 65536u || is_prefill_shape(arr) ||
        staged_uma || env_flag_set("MLX_AGX_NO_ROUTER")) {
      return false;
    }
    const array& src = arr.inputs()[0];
    const array& idx = arr.inputs()[1];
    int ax = ga->state();
    if (ax < 0) ax += src.ndim();
    if (ax != src.ndim() - 1 || src.dtype() != arr.dtype() ||
        (idx.dtype() != uint32 && idx.dtype() != int32) ||
        !src.flags().row_contiguous || !idx.flags().row_contiguous ||
        src.ndim() != idx.ndim()) {
      return false;
    }
    for (int d = 0; d < src.ndim() - 1; ++d) {
      if (src.shape(d) != idx.shape(d)) return false;
    }
    const size_t in_cols = static_cast<size_t>(src.shape(-1));
    const size_t out_cols = static_cast<size_t>(idx.shape(-1));
    const size_t outer = idx.size() / out_cols;
    if (in_cols == 0 || out_cols == 0 || outer == 0 || outer > 64) return false;
    MlxAgxGatherAxisDesc desc{};
    desc.outer = static_cast<uint32_t>(outer);
    desc.in_cols = static_cast<uint32_t>(in_cols);
    desc.out_cols = static_cast<uint32_t>(out_cols);
    desc.idx_signed = (idx.dtype() == int32) ? 1 : 0;
    desc.dtype = out_dt;
    if (!fill_buffer_desc(src, false, &desc.x) || !fill_buffer_desc(idx, false, &desc.idx)) {
      return false;
    }
    arr.set_data(allocator::malloc(arr.nbytes()));
    if (!fill_buffer_desc(arr, false, &desc.out)) return false;
    const uint64_t sid = static_cast<uint64_t>(stream.index);
    return eval_and_retain(
        rt,
        sid,
        {&src, &idx, &arr},
        {&arr},
        "[mlx-agx] GatherAxis AGX execution failed",
        [&] { return rt.api->try_eval_gather_axis(rt.ctx, sid, &desc); });
  }

  // 11. Generic depthwise 1D Convolution (decode L_out <= 4, pad=0, stride=1, groups=C).
  if (auto* cv = dynamic_cast<Convolution*>(&arr.primitive())) {
    if (!rt.api->try_eval_conv_dw1d || arr.inputs().size() != 2 ||
        arr.size() == 0 || arr.size() > 65536u || staged_uma) {
      return false;
    }
    const auto [k_strides, pad_lo, pad_hi, k_dil, in_dil, groups, flip] = cv->state();
    const array& x = arr.inputs()[0];
    const array& w = arr.inputs()[1];
    if (flip || k_strides.size() != 1 || k_strides[0] != 1 ||
        pad_lo.size() != 1 || pad_lo[0] != 0 || pad_hi.size() != 1 || pad_hi[0] != 0 ||
        k_dil.size() != 1 || k_dil[0] != 1 || in_dil.size() != 1 || in_dil[0] != 1 ||
        x.ndim() != 3 || w.ndim() != 3 || x.shape(0) != 1 ||
        x.dtype() != arr.dtype() || w.dtype() != arr.dtype() ||
        groups != x.shape(2) || w.shape(0) != groups || w.shape(2) != 1 ||
        arr.shape(1) <= 0 || arr.shape(1) > 4 || w.shape(1) <= 0 || w.shape(1) > 16 ||
        !x.flags().row_contiguous || !w.flags().row_contiguous) {
      return false;
    }
    MlxAgxConvDw1dDesc desc{};
    desc.channels = static_cast<uint32_t>(groups);
    desc.k_size = static_cast<uint32_t>(w.shape(1));
    desc.t_out = static_cast<uint32_t>(arr.shape(1));
    desc.dtype = out_dt;
    if (!fill_buffer_desc(x, false, &desc.x) || !fill_buffer_desc(w, true, &desc.w)) {
      return false;
    }
    arr.set_data(allocator::malloc(arr.nbytes()));
    if (!fill_buffer_desc(arr, false, &desc.out)) return false;
    const uint64_t sid = static_cast<uint64_t>(stream.index);
    return eval_and_retain(
        rt,
        sid,
        {&x, &w, &arr},
        {&arr},
        "[mlx-agx] ConvDW1D AGX execution failed",
        [&] { return rt.api->try_eval_conv_dw1d(rt.ctx, sid, &desc); });
  }

  return false;
}

bool is_zero_work_view(const array& arr) {
  if (!arr.has_primitive()) {
    return true;
  }
  const char* name = arr.primitive().name();
  if (!name) {
    return false;
  }
  if (std::strcmp(name, "Transpose") == 0 ||
      std::strcmp(name, "Slice") == 0 ||
      std::strcmp(name, "Split") == 0 ||
      std::strcmp(name, "Broadcast") == 0 ||
      std::strcmp(name, "BroadcastAxes") == 0 ||
      std::strcmp(name, "ExpandDims") == 0 ||
      std::strcmp(name, "Squeeze") == 0 ||
      std::strcmp(name, "StopGradient") == 0 ||
      std::strcmp(name, "AsStrided") == 0 ||
      std::strcmp(name, "Depends") == 0 ||
      std::strcmp(name, "CustomTransforms") == 0) {
    return true;
  }
  if (std::strcmp(name, "Reshape") == 0 ||
      std::strcmp(name, "Flatten") == 0 ||
      std::strcmp(name, "Unflatten") == 0) {
    return arr.inputs().size() == 1 && arr.inputs()[0].flags().row_contiguous;
  }
  if (std::strcmp(name, "Contiguous") == 0) {
    return arr.inputs().size() == 1 &&
        arr.inputs()[0].flags().row_contiguous &&
        arr.inputs()[0].buffer_size() <= arr.nbytes() + 16384;
  }
  return false;
}

bool try_eval_compiled_swiglu(
    const std::vector<array>& tape,
    const std::vector<array>& tape_inputs,
    const std::vector<array>& tape_outputs,
    const std::vector<array>& inputs,
    std::vector<array>& outputs,
    const Stream& stream) {
  if (!requested() || !layer_ops_requested()) {
    return false;
  }
  auto& rt = runtime();
  check_clear_faulted(rt);
  auto call = BridgeCall::for_eval(rt);
  if (!call) return false;
  if (inputs.size() != 2 || outputs.size() != 1 ||
      tape_inputs.size() != 2 || tape_outputs.size() != 1 || tape.empty()) {
    return false;
  }
  const int dt = to_agx_dtype(outputs[0].dtype());
  if (dt != MLX_AGX_DTYPE_F32 && dt != MLX_AGX_DTYPE_BF16 && dt != MLX_AGX_DTYPE_F16) {
    return false;
  }
  if (inputs[0].dtype() != outputs[0].dtype() || inputs[1].dtype() != outputs[0].dtype() ||
      inputs[0].shape() != outputs[0].shape() || inputs[1].shape() != outputs[0].shape() ||
      outputs[0].size() == 0 || outputs[0].size() > 65536u ||
      is_prefill_shape(outputs[0])) {
    return false;
  }

  // Verify tape is exactly: silu(gate) * up = (gate * sigmoid(gate)) * up,
  // tracking Broadcast aliases by exact array::id() so gate/up can never swap.
  std::unordered_map<std::uintptr_t, std::uintptr_t> alias;
  alias[tape_inputs[0].id()] = tape_inputs[0].id();
  alias[tape_inputs[1].id()] = tape_inputs[1].id();
  auto root_of = [&](std::uintptr_t id) -> std::uintptr_t {
    auto it = alias.find(id);
    return it == alias.end() ? id : it->second;
  };

  int gate_idx = -1;
  std::uintptr_t sig_id = 0;
  std::uintptr_t silu_id = 0;
  std::uintptr_t final_id = 0;
  int mul_count = 0;

  for (const auto& node : tape) {
    if (!node.has_primitive()) return false;
    const char* nm = node.primitive().name();
    if (!nm) return false;
    if (std::strcmp(nm, "Broadcast") == 0) {
      if (node.inputs().size() != 1) return false;
      alias[node.id()] = root_of(node.inputs()[0].id());
    } else if (std::strcmp(nm, "Sigmoid") == 0) {
      if (sig_id != 0 || node.inputs().size() != 1) return false;
      const std::uintptr_t src = root_of(node.inputs()[0].id());
      if (src == tape_inputs[0].id()) {
        gate_idx = 0;
      } else if (src == tape_inputs[1].id()) {
        gate_idx = 1;
      } else {
        return false;
      }
      sig_id = node.id();
      alias[node.id()] = node.id();
    } else if (std::strcmp(nm, "Multiply") == 0) {
      if (node.inputs().size() != 2 || sig_id == 0 || gate_idx < 0) return false;
      const std::uintptr_t a = root_of(node.inputs()[0].id());
      const std::uintptr_t b = root_of(node.inputs()[1].id());
      const std::uintptr_t gate_id = tape_inputs[gate_idx].id();
      const std::uintptr_t up_id = tape_inputs[1 - gate_idx].id();
      if (mul_count == 0) {
        if (!((a == gate_id && b == sig_id) || (a == sig_id && b == gate_id))) {
          return false;
        }
        silu_id = node.id();
        alias[node.id()] = node.id();
        mul_count = 1;
      } else if (mul_count == 1) {
        if (!((a == silu_id && b == up_id) || (a == up_id && b == silu_id))) {
          return false;
        }
        final_id = node.id();
        alias[node.id()] = node.id();
        mul_count = 2;
      } else {
        return false;
      }
    } else {
      return false;
    }
  }
  if (mul_count != 2 || root_of(tape_outputs[0].id()) != final_id) {
    return false;
  }

  const array& gate = inputs[gate_idx];
  const array& up = inputs[1 - gate_idx];
  const bool staged_uma =
      (rt.api->transfer_mode(rt.ctx) == MLX_AGX_MODE_STAGED_UMA);
  auto uma_ok = [&](const MlxAgxBufferDesc& d) {
    return !staged_uma || (!d.is_device_local && d.cpu_ptr != nullptr);
  };

  MlxAgxElemwiseDesc desc{};
  desc.count = static_cast<uint32_t>(outputs[0].size());
  desc.op = MLX_AGX_ELEM_SWIGLU;
  desc.dtype = dt;
  if (!fill_buffer_desc(gate, false, &desc.a) || !uma_ok(desc.a) ||
      !fill_buffer_desc(up, false, &desc.b) || !uma_ok(desc.b)) {
    return false;
  }
  outputs[0].set_data(allocator::malloc(outputs[0].nbytes()));
  if (!fill_buffer_desc(outputs[0], false, &desc.out)) {
    return false;
  }
  const uint64_t sid = static_cast<uint64_t>(stream.index);
  return eval_and_retain(
      rt,
      sid,
      {&gate, &up, &outputs[0]},
      {&outputs[0]},
      "[mlx-agx] Compiled SwiGLU AGX execution failed",
      [&] { return rt.api->try_eval_elemwise(rt.ctx, sid, &desc); });
}

void before_vulkan_op_force(const char* op_name, const Stream& stream) {
  if (!requested()) {
    return;
  }
  auto& rt = runtime();
  check_clear_faulted(rt);
  if (BridgeCall call{rt}) {
    MlxAgxBridgeStats before{};
    rt.api->get_stats(rt.ctx, &before);
    const bool prof = fallback_profile_enabled();
    const uint64_t sid = static_cast<uint64_t>(stream.index);
    int rc = 0;
    {
      auto slk = rt.pin_tracker.lock_stream(sid);
      rc = rt.pin_tracker.handoff_stream(
          sid,
          [&rt](uint64_t s) {
            return rt.write_tracker.handoff_stream(
                s,
                [&rt](uint64_t s2) { return rt.api->before_vulkan_op(rt.ctx, s2); },
                [](const VkBuffer* ptr, size_t cnt) {
                  allocator().agx_clear_write_pending_buffers(
                      std::span<const VkBuffer>(ptr, cnt));
                });
          },
          [](const VkBuffer* ptr, size_t cnt) {
            allocator().agx_unpin_buffers(std::span<const VkBuffer>(ptr, cnt));
          });
    }
    if (rc != 0) {
      throw std::runtime_error("[mlx-agx] AGX->Vulkan handoff failed");
    }
    MlxAgxBridgeStats after{};
    rt.api->get_stats(rt.ctx, &after);
    if (prof) {
      const std::string key = op_name ? op_name : "<unknown>";
      std::lock_guard<std::mutex> lk(rt.prof_mu);
      rt.fallback_ops[key]++;
      if (after.agx_to_vk_handoffs > before.agx_to_vk_handoffs) {
        rt.handoff_ops[key]++;
      }
    }
  }
}

void before_vulkan_op(const array& arr, const Stream& stream) {
  if (!requested()) {
    return;
  }
  if (is_zero_work_view(arr)) {
    if (fallback_profile_enabled()) {
      auto& rt = runtime();
      std::lock_guard<std::mutex> lk(rt.prof_mu);
      rt.zero_work_views_skipped++;
    }
    return;
  }
  // Compiled tapes are checked inside Compiled::eval_gpu so SwiGLU stays on AGX
  // without triggering an eager AGX->Vulkan flush.
  if (arr.has_primitive() &&
      dynamic_cast<const Compiled*>(&arr.primitive()) != nullptr) {
    return;
  }
  before_vulkan_op_force(
      arr.has_primitive() ? arr.primitive().name() : "<detached>", stream);
}

void finalize_stream(const Stream& stream) {
  if (!requested()) {
    return;
  }
  auto& rt = runtime();
  check_clear_faulted(rt);
  if (BridgeCall call{rt}) {
    const uint64_t sid = static_cast<uint64_t>(stream.index);
    auto slk = rt.pin_tracker.lock_stream(sid);
    if (rt.api->finalize_stream(rt.ctx, sid) != 0) {
      throw std::runtime_error("[mlx-agx] finalize_stream failed");
    }
  }
}

void synchronize_stream(const Stream& stream) {
  if (!requested()) {
    return;
  }
  auto& rt = runtime();
  check_clear_faulted(rt);
  if (BridgeCall call{rt}) {
    const uint64_t sid = static_cast<uint64_t>(stream.index);
    auto slk = rt.pin_tracker.lock_stream(sid);
    const int rc = rt.pin_tracker.sync_and_release_stream(
        sid,
        [&rt](uint64_t s) {
          return rt.write_tracker.sync_and_release_stream(
              s,
              [&rt](uint64_t s2) { return rt.api->synchronize_stream(rt.ctx, s2); },
              [](const VkBuffer* ptr, size_t cnt) {
                allocator().agx_clear_write_pending_buffers(
                    std::span<const VkBuffer>(ptr, cnt));
              });
        },
        [](const VkBuffer* ptr, size_t cnt) {
          allocator().agx_unpin_buffers(std::span<const VkBuffer>(ptr, cnt));
        });
    if (rc != 0) {
      throw std::runtime_error("[mlx-agx] synchronize_stream failed");
    }
  }
}

void drain_for_cache_clear() {
  if (!requested()) {
    return;
  }
  auto& rt = runtime();
  BridgeCall call(rt);
  if (!call) {
    return;
  }
  std::vector<uint64_t> sids = rt.pin_tracker.active_stream_ids();
  {
    auto wsids = rt.write_tracker.active_stream_ids();
    sids.insert(sids.end(), wsids.begin(), wsids.end());
    std::sort(sids.begin(), sids.end());
    sids.erase(std::unique(sids.begin(), sids.end()), sids.end());
  }
  int rc = 0;
  if (sids.empty()) {
    auto slk = rt.pin_tracker.lock_stream(0u);
    rc = rt.api->synchronize_stream(rt.ctx, 0u);
  } else {
    for (const uint64_t sid : sids) {
      auto slk = rt.pin_tracker.lock_stream(sid);
      const int sr = rt.pin_tracker.sync_and_release_stream(
          sid,
          [&rt](uint64_t s) {
            return rt.write_tracker.sync_and_release_stream(
                s,
                [&rt](uint64_t s2) { return rt.api->synchronize_stream(rt.ctx, s2); },
                [](const VkBuffer* ptr, size_t cnt) {
                  allocator().agx_clear_write_pending_buffers(
                      std::span<const VkBuffer>(ptr, cnt));
                });
          },
          [](const VkBuffer* ptr, size_t cnt) {
            allocator().agx_unpin_buffers(std::span<const VkBuffer>(ptr, cnt));
          });
      if (sr != 0 && rc == 0) {
        rc = sr;
      }
    }
  }
  if (rc != 0) {
    rt.clear_faulted.store(true, std::memory_order_release);
    std::fprintf(
        stderr,
        "[mlx-agx] ERROR: drain_for_cache_clear failed (rc=%d); "
        "detached pins restored and sticky fault latched\n",
        rc);
  } else if (rt.api->drain_pending_releases) {
    (void)rt.api->drain_pending_releases(rt.ctx);
  }
}

void shutdown() {
  auto& rt = runtime();
  std::lock_guard<std::mutex> lk(rt.init_mu);
  // Terminal even before first use. No stream, tracker, bridge or allocator
  // lock is held while waiting. Only the last departing call needs to wake us.
  rt.calls.fetch_and(BridgeRuntime::kOpen - 1, std::memory_order_acq_rel);
  while (unsigned n = rt.calls.load(std::memory_order_acquire)) {
    rt.calls.wait(n, std::memory_order_relaxed);
  }
  if (rt.api && rt.ctx) {
    const char* stats_env = std::getenv("MLX_AGX_STATS");
    if (stats_env && std::strcmp(stats_env, "1") == 0) {
      MlxAgxBridgeStats st{};
      rt.api->get_stats(rt.ctx, &st);
      const int mode = rt.api->transfer_mode(rt.ctx);
      std::fprintf(
          stderr,
          "[mlx-agx] stats mode=%s qmm=%llu layer=%llu all_sum=%llu "
          "vk_fallbacks=%llu vk_to_agx=%llu agx_to_vk=%llu submits=%llu "
          "drains=%llu sync_in=%llu sync_out=%llu dma_imp=%llu dma_hit=%llu "
          "dma_evict=%llu staged_up=%llu staged_hit=%llu "
          "barriers_elided=%llu idle_resets=%llu pending_rel=%llu\n",
          mode == MLX_AGX_MODE_DMABUF_SYNCFD ? "DMABUF_SYNCFD" : "STAGED_UMA",
          (unsigned long long)st.agx_qmm_dispatches,
          (unsigned long long)st.agx_layer_op_dispatches,
          (unsigned long long)st.agx_allsum_dispatches,
          (unsigned long long)st.vk_fallbacks,
          (unsigned long long)st.vk_to_agx_handoffs,
          (unsigned long long)st.agx_to_vk_handoffs,
          (unsigned long long)st.agx_submits,
          (unsigned long long)st.agx_drains,
          (unsigned long long)st.sync_fd_imports,
          (unsigned long long)st.sync_fd_exports,
          (unsigned long long)st.dmabuf_imports,
          (unsigned long long)st.dmabuf_cache_hits,
          (unsigned long long)st.dmabuf_evictions,
          (unsigned long long)st.staged_weight_uploads,
          (unsigned long long)st.staged_weight_hits,
          (unsigned long long)st.barriers_elided,
          (unsigned long long)st.idle_slot_resets,
          (unsigned long long)st.pending_dmabuf_releases);
    }
    if (fallback_profile_enabled()) {
      std::lock_guard<std::mutex> plk(rt.prof_mu);
      std::vector<std::pair<std::string, uint64_t>> rows(
          rt.handoff_ops.begin(), rt.handoff_ops.end());
      std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) {
        return a.second > b.second;
      });
      std::fprintf(
          stderr,
          "[mlx-agx] fallback profile (zero_work_views_skipped=%llu):\n",
          (unsigned long long)rt.zero_work_views_skipped);
      for (const auto& [name, cnt] : rows) {
        std::fprintf(
            stderr,
            "  handoffs=%-7llu fallbacks=%-7llu op=%s\n",
            (unsigned long long)cnt,
            (unsigned long long)rt.fallback_ops[name],
            name.c_str());
      }
      // Also print fallback ops that caused 0 handoffs (top 10) for completeness.
      std::vector<std::pair<std::string, uint64_t>> other;
      for (const auto& [name, cnt] : rt.fallback_ops) {
        if (rt.handoff_ops.find(name) == rt.handoff_ops.end()) {
          other.emplace_back(name, cnt);
        }
      }
      std::sort(other.begin(), other.end(), [](const auto& a, const auto& b) {
        return a.second > b.second;
      });
      for (size_t i = 0; i < std::min<size_t>(other.size(), 10); ++i) {
        std::fprintf(
            stderr,
            "  handoffs=0       fallbacks=%-7llu op=%s\n",
            (unsigned long long)other[i].second,
            other[i].first.c_str());
      }
    }
    rt.api->destroy(rt.ctx);
    rt.ctx = nullptr;
  }
  {
    auto all_written = rt.write_tracker.take_all_flat();
    if (!all_written.empty()) {
      allocator().agx_clear_write_pending_buffers(all_written);
    }
    auto all_pinned = rt.pin_tracker.take_all_flat();
    if (!all_pinned.empty()) {
      allocator().agx_unpin_buffers(all_pinned);
    }
  }
  rt.api = nullptr;
  if (rt.dl_handle) {
    ::dlclose(rt.dl_handle);
    rt.dl_handle = nullptr;
  }
}

} // namespace mlx::core::omarchy::agx_bridge
