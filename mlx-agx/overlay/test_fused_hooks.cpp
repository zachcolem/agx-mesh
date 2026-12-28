// SPDX-License-Identifier: MIT
// Offline unit tests compiling and executing the REAL overlay
// `mlx/backend/omarchy/agx_bridge_hook.cpp` for zero-shader fused primitive
// decompositions under plain, ASan/UBSan, and TSan (both g++ and clang++).
#include "mlx/backend/omarchy/agx_bridge_hook.cpp"

#include <atomic>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <sys/eventfd.h>
#include <sys/resource.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

#define CHECK(cond, fmt, ...)                                                   \
  do {                                                                          \
    if (!(cond)) {                                                              \
      std::fprintf(stderr, "FAIL (%s:%d): " fmt "\n", __FILE__, __LINE__,       \
                   ##__VA_ARGS__);                                              \
      std::fflush(stderr);                                                      \
      std::_Exit(1);                                                            \
    }                                                                           \
  } while (0)

inline float bf16_to_f32(uint16_t h) {
  return std::bit_cast<float>(static_cast<uint32_t>(h) << 16);
}

inline uint16_t f32_to_bf16_rne(float v) {
  const uint32_t bits = std::bit_cast<uint32_t>(v);
  if ((bits & 0x7fffffffu) > 0x7f800000u) {
    return static_cast<uint16_t>((bits >> 16) | 0x0040u);
  }
  const uint32_t lsb = (bits >> 16) & 1u;
  return static_cast<uint16_t>((bits + 0x7fffu + lsb) >> 16);
}

inline float round_bf16(float v) {
  return bf16_to_f32(f32_to_bf16_rne(v));
}

inline uint32_t bf16_ulp_dist(uint16_t a, uint16_t b) {
  auto to_ordered = [](uint16_t h) -> int32_t {
    if (h & 0x8000u) {
      return -static_cast<int32_t>(h & 0x7fffu);
    }
    return static_cast<int32_t>(h);
  };
  const int32_t da = to_ordered(a);
  const int32_t db = to_ordered(b);
  return static_cast<uint32_t>(da >= db ? (da - db) : (db - da));
}

// ============================================================================
// Mock Vulkan allocator + omarchy environment state
// ============================================================================

struct MockEnv {
  std::mutex mu;
  uintptr_t next_vk_handle{0x100000};
  std::unordered_map<VkBuffer, mlx::core::omarchy::VulkanBuffer*> live_bufs;
  uint64_t drained_completion{100};
  size_t alloc_count{0};
  size_t free_count{0};
  size_t exported_dmabufs{0};
  bool force_kv_redirect{false};
  bool force_unit_weight{false};
  bool force_ba_fold{false};
  mlx::core::omarchy::KvDirectWindow* fake_kv_window{
      reinterpret_cast<mlx::core::omarchy::KvDirectWindow*>(0xdeadbeefULL)};
  mlx::core::omarchy::GdnInProjBaPlan* fake_ba_fold{
      reinterpret_cast<mlx::core::omarchy::GdnInProjBaPlan*>(0xfeedfaceULL)};
  std::optional<mlx::core::array> fake_unit_weight_base;

  void reset_counters() {
    std::lock_guard<std::mutex> lk(mu);
    alloc_count = 0;
    free_count = 0;
    force_kv_redirect = false;
    force_unit_weight = false;
    force_ba_fold = false;
  }
};

MockEnv& ME() {
  static auto* e = new MockEnv();
  return *e;
}

class MockAllocator final : public mlx::core::allocator::Allocator {
 public:
  mlx::core::allocator::Buffer malloc(size_t size) override {
    const size_t alloc_sz = std::max<size_t>(size, 64u);
    auto* vb = new mlx::core::omarchy::VulkanBuffer();
    vb->size = alloc_sz;
    vb->data = std::calloc(1, alloc_sz);
    vb->coherent = true;
    vb->device_local = false;
    vb->inference_weight = false;
    {
      std::lock_guard<std::mutex> lk(ME().mu);
      vb->buffer = reinterpret_cast<VkBuffer>(ME().next_vk_handle);
      ME().next_vk_handle += 0x100;
      ME().live_bufs[vb->buffer] = vb;
      ++ME().alloc_count;
    }
    return mlx::core::allocator::Buffer{vb};
  }

  void free(mlx::core::allocator::Buffer buffer) override {
    auto* vb = static_cast<mlx::core::omarchy::VulkanBuffer*>(buffer.ptr());
    if (!vb) return;
    std::lock_guard<std::mutex> lk(ME().mu);
    ++ME().free_count;
    // Mirror VulkanAllocator quarantine: keep alive while pinned or write-pending.
    if (vb->agx_pin_count > 0 ||
        vb->agx_write_pending.load(std::memory_order_acquire) > 0) {
      quarantined_.push_back(vb);
      return;
    }
    ME().live_bufs.erase(vb->buffer);
    std::free(vb->data);
    delete vb;
  }

  size_t size(mlx::core::allocator::Buffer buffer) const override {
    auto* vb = static_cast<mlx::core::omarchy::VulkanBuffer*>(buffer.ptr());
    return vb ? vb->size : 0u;
  }

  void release_quarantine_locked() {
    std::vector<mlx::core::omarchy::VulkanBuffer*> keep;
    for (auto* vb : quarantined_) {
      if (vb->agx_pin_count > 0 ||
          vb->agx_write_pending.load(std::memory_order_acquire) > 0) {
        keep.push_back(vb);
      } else {
        ME().live_bufs.erase(vb->buffer);
        std::free(vb->data);
        delete vb;
      }
    }
    quarantined_.swap(keep);
  }

  size_t quarantined_count() {
    std::lock_guard<std::mutex> lk(ME().mu);
    return quarantined_.size();
  }

 private:
  std::vector<mlx::core::omarchy::VulkanBuffer*> quarantined_;
};

MockAllocator& MA() {
  static auto* a = new MockAllocator();
  return *a;
}

} // namespace

// ============================================================================
// Minimal MLX core + omarchy stubs for standalone execution
// ============================================================================

namespace mlx::core {

namespace allocator {
Allocator& allocator() { return omarchy::allocator(); }
} // namespace allocator

array::ArrayDesc::ArrayDesc(Shape shape_, Dtype dtype_)
    : shape(std::move(shape_)), dtype(dtype_), status(Status::available) {
  init();
}

array::ArrayDesc::ArrayDesc(
    Shape shape_,
    Dtype dtype_,
    std::shared_ptr<Primitive> primitive_,
    std::vector<array> inputs_)
    : shape(std::move(shape_)),
      dtype(dtype_),
      primitive(std::move(primitive_)),
      status(Status::unscheduled),
      inputs(std::move(inputs_)) {
  init();
}

void array::ArrayDesc::init() {
  size = 1;
  strides.resize(shape.size());
  int64_t st = 1;
  for (int i = static_cast<int>(shape.size()) - 1; i >= 0; --i) {
    strides[i] = st;
    st *= shape[i];
    size *= static_cast<size_t>(shape[i]);
  }
  data_size = size;
  flags = Flags{true, true, shape.size() <= 1};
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
    : array_desc_(std::make_shared<ArrayDesc>(std::move(shape), dtype)) {
  if (b.ptr() != nullptr) {
    set_data(b, std::move(d));
  }
}

void array::release(std::shared_ptr<ArrayDesc> desc) {
  if (!desc) return;
  // Break sibling cycles when only siblings reference this desc.
  if (!desc->siblings.empty() &&
      desc.use_count() <= static_cast<long>(desc->siblings.size() + 1)) {
    std::vector<array> sibs;
    sibs.swap(desc->siblings);
    for (auto& s : sibs) {
      if (s.array_desc_) {
        s.array_desc_->siblings.clear();
      }
    }
  }
}

void array::set_data(allocator::Buffer b, Deleter d) {
  array_desc_->data = std::make_shared<Data>(b, std::move(d));
  array_desc_->data_size = array_desc_->size;
  array_desc_->offset = 0;
}

void array::set_data(
    allocator::Buffer b,
    size_t data_size,
    Strides strides,
    Flags flags,
    int64_t offset,
    Deleter d) {
  array_desc_->data = std::make_shared<Data>(b, std::move(d));
  array_desc_->data_size = data_size;
  array_desc_->strides = std::move(strides);
  array_desc_->flags = flags;
  array_desc_->offset = offset;
}

void array::copy_shared_buffer(const array& other) {
  array_desc_->data = other.array_desc_->data;
  array_desc_->data_size = other.array_desc_->data_size;
  array_desc_->strides = other.array_desc_->strides;
  array_desc_->flags = other.array_desc_->flags;
  array_desc_->offset = other.array_desc_->offset;
}

// Primitive & fast::Custom & fast::RoPE vtable definitions (real C++ RTTI!).
std::pair<std::vector<array>, std::vector<int>> Primitive::vmap(
    const std::vector<array>&, const std::vector<int>&) { std::abort(); }
std::vector<array> Primitive::jvp(
    const std::vector<array>&, const std::vector<array>&, const std::vector<int>&) { std::abort(); }
std::vector<array> Primitive::vjp(
    const std::vector<array>&, const std::vector<array>&,
    const std::vector<int>&, const std::vector<array>&) { std::abort(); }
std::vector<Shape> Primitive::output_shapes(const std::vector<array>&) { std::abort(); }

namespace fast {
std::pair<std::vector<array>, std::vector<int>> Custom::vmap(
    const std::vector<array>&, const std::vector<int>&) { std::abort(); }
std::vector<array> Custom::jvp(
    const std::vector<array>&, const std::vector<array>&, const std::vector<int>&) { std::abort(); }
std::vector<array> Custom::vjp(
    const std::vector<array>&, const std::vector<array>&,
    const std::vector<int>&, const std::vector<array>&) { std::abort(); }

void RoPE::eval_gpu(const std::vector<array>&, std::vector<array>&) { std::abort(); }
std::vector<array> RoPE::vjp(
    const std::vector<array>&, const std::vector<array>&,
    const std::vector<int>&, const std::vector<array>&) { std::abort(); }
bool RoPE::is_equivalent(const Primitive&) const { return false; }

void RMSNormGated::eval_gpu(const std::vector<array>&, std::vector<array>&) { std::abort(); }
bool RMSNormGated::is_equivalent(const Primitive&) const { return false; }

void RMSNormScaled::eval_gpu(const std::vector<array>&, std::vector<array>&) { std::abort(); }
bool RMSNormScaled::is_equivalent(const Primitive&) const { return false; }

void GdnConvUpdate::eval_gpu(const std::vector<array>&, std::vector<array>&) { std::abort(); }
void GdnConvDeltaUpdate::eval_gpu(const std::vector<array>&, std::vector<array>&) { std::abort(); }
} // namespace fast

namespace distributed {
int Group::rank() const { std::abort(); }
int Group::size() const { std::abort(); }
} // namespace distributed

} // namespace mlx::core

// Valid Itanium ABI __si_class_type_info definitions for unused primitives in
// agx_bridge_hook.cpp's dynamic_cast chain (so __dynamic_cast safely walks
// type_info without needing full vtables for unrelated MLX primitives).
#define MLX_HOOK_TEST_TI_STUB(sym, base_sym)                                  \
  __asm__(                                                                    \
      ".section .rodata\n"                                                    \
      ".Lname_" #sym ":\n"                                                    \
      "  .asciz \"" #sym "\"\n"                                               \
      ".section .data.rel.ro,\"aw\",@progbits\n"                              \
      ".globl " #sym "\n"                                                     \
      ".balign 8\n"                                                           \
      #sym ":\n"                                                              \
      "  .quad _ZTVN10__cxxabiv120__si_class_type_infoE+16\n"                 \
      "  .quad .Lname_" #sym "\n"                                             \
      "  .quad " #base_sym "\n"                                               \
      ".previous\n")
MLX_HOOK_TEST_TI_STUB(_ZTIN3mlx4core3AddE, _ZTIN3mlx4core9PrimitiveE);
MLX_HOOK_TEST_TI_STUB(_ZTIN3mlx4core12ArgPartitionE, _ZTIN3mlx4core9PrimitiveE);
MLX_HOOK_TEST_TI_STUB(_ZTIN3mlx4core6AsTypeE, _ZTIN3mlx4core9PrimitiveE);
MLX_HOOK_TEST_TI_STUB(_ZTIN3mlx4core11ConcatenateE, _ZTIN3mlx4core9PrimitiveE);
MLX_HOOK_TEST_TI_STUB(_ZTIN3mlx4core10ContiguousE, _ZTIN3mlx4core9PrimitiveE);
MLX_HOOK_TEST_TI_STUB(_ZTIN3mlx4core11ConvolutionE, _ZTIN3mlx4core9PrimitiveE);
MLX_HOOK_TEST_TI_STUB(_ZTIN3mlx4core11distributed9AllGatherE, _ZTIN3mlx4core9PrimitiveE);
MLX_HOOK_TEST_TI_STUB(_ZTIN3mlx4core11distributed9AllReduceE, _ZTIN3mlx4core9PrimitiveE);
MLX_HOOK_TEST_TI_STUB(_ZTIN3mlx4core6DivideE, _ZTIN3mlx4core9PrimitiveE);
MLX_HOOK_TEST_TI_STUB(_ZTIN3mlx4core4fast16GatedDeltaUpdateE, _ZTIN3mlx4core4fast6CustomE);
MLX_HOOK_TEST_TI_STUB(_ZTIN3mlx4core4fast7RMSNormE, _ZTIN3mlx4core4fast6CustomE);
MLX_HOOK_TEST_TI_STUB(_ZTIN3mlx4core4fast25ScaledDotProductAttentionE, _ZTIN3mlx4core4fast6CustomE);
MLX_HOOK_TEST_TI_STUB(_ZTIN3mlx4core10GatherAxisE, _ZTIN3mlx4core9PrimitiveE);
MLX_HOOK_TEST_TI_STUB(_ZTIN3mlx4core9GatherQMME, _ZTIN3mlx4core9PrimitiveE);
MLX_HOOK_TEST_TI_STUB(_ZTIN3mlx4core8MultiplyE, _ZTIN3mlx4core9PrimitiveE);
MLX_HOOK_TEST_TI_STUB(_ZTIN3mlx4core15QuantizedMatmulE, _ZTIN3mlx4core9PrimitiveE);
MLX_HOOK_TEST_TI_STUB(_ZTIN3mlx4core6ReduceE, _ZTIN3mlx4core9PrimitiveE);
MLX_HOOK_TEST_TI_STUB(_ZTIN3mlx4core7ReshapeE, _ZTIN3mlx4core9PrimitiveE);
MLX_HOOK_TEST_TI_STUB(_ZTIN3mlx4core7SigmoidE, _ZTIN3mlx4core9PrimitiveE);
MLX_HOOK_TEST_TI_STUB(_ZTIN3mlx4core11SliceUpdateE, _ZTIN3mlx4core9PrimitiveE);
MLX_HOOK_TEST_TI_STUB(_ZTIN3mlx4core7SoftmaxE, _ZTIN3mlx4core9PrimitiveE);
#undef MLX_HOOK_TEST_TI_STUB

namespace mlx::core::omarchy {

vk::DeviceTable& vk::device_table() {
  static vk::DeviceTable dt{};
  return dt;
}

VulkanAllocator::VulkanAllocator()
    : memory_limit_(1ull << 30),
      cache_limit_(0),
      gc_limit_(1ull << 30),
      buffer_cache_(4096, [](VulkanBuffer* b) { return b->size; }, [](VulkanBuffer*) {}),
      device_local_cache_(4096, [](VulkanBuffer* b) { return b->size; }, [](VulkanBuffer*) {}) {}

Buffer VulkanAllocator::malloc(size_t size) { return MA().malloc(size); }
void VulkanAllocator::free(Buffer buffer) { MA().free(buffer); }
size_t VulkanAllocator::size(Buffer buffer) const { return MA().size(buffer); }

VulkanBuffer* VulkanAllocator::lookup_buffer_handle(VkBuffer handle) {
  std::lock_guard<std::mutex> lk(ME().mu);
  auto it = ME().live_bufs.find(handle);
  return it != ME().live_bufs.end() ? it->second : nullptr;
}

VulkanAllocator& allocator() {
  static auto* a = new VulkanAllocator();
  return *a;
}

BufferStampSnapshot VulkanAllocator::buffer_stamp_snapshot(const VulkanBuffer* buf) const {
  if (!buf) return {};
  std::lock_guard<std::mutex> lk(ME().mu);
  BufferStampSnapshot snap{};
  snap.completion = buf->completion;
  snap.transfer_in_flight = buf->transfer_in_flight;
  snap.host_dirty = buf->sync_state.host_dirty;
  snap.agx_write_pending = buf->agx_write_pending.load(std::memory_order_acquire);
  return snap;
}

void VulkanAllocator::agx_pin_buffers(std::span<const VkBuffer> handles) {
  std::lock_guard<std::mutex> lk(ME().mu);
  for (VkBuffer h : handles) {
    auto it = ME().live_bufs.find(h);
    if (it != ME().live_bufs.end() && it->second && !it->second->inference_weight) {
      ++it->second->agx_pin_count;
    }
  }
}

void VulkanAllocator::agx_unpin_buffers(std::span<const VkBuffer> handles) {
  std::lock_guard<std::mutex> lk(ME().mu);
  for (VkBuffer h : handles) {
    auto it = ME().live_bufs.find(h);
    if (it != ME().live_bufs.end() && it->second && it->second->agx_pin_count > 0) {
      --it->second->agx_pin_count;
    }
  }
  MA().release_quarantine_locked();
}

void VulkanAllocator::agx_mark_written_buffers(std::span<const VkBuffer> handles) {
  std::lock_guard<std::mutex> lk(ME().mu);
  for (VkBuffer h : handles) {
    auto it = ME().live_bufs.find(h);
    if (it != ME().live_bufs.end() && it->second) {
      it->second->agx_write_pending.fetch_add(1u, std::memory_order_acq_rel);
    }
  }
}

void VulkanAllocator::agx_clear_write_pending_buffers(std::span<const VkBuffer> handles) {
  std::lock_guard<std::mutex> lk(ME().mu);
  for (VkBuffer h : handles) {
    auto it = ME().live_bufs.find(h);
    if (it != ME().live_bufs.end() && it->second) {
      const uint32_t cur = it->second->agx_write_pending.load(std::memory_order_acquire);
      if (cur > 0) {
        it->second->agx_write_pending.store(cur - 1u, std::memory_order_release);
      }
    }
  }
  MA().release_quarantine_locked();
}

void VulkanAllocator::mark_dmabuf_exported(VkBuffer h) {
  std::lock_guard<std::mutex> lk(ME().mu);
  auto it = ME().live_bufs.find(h);
  if (it != ME().live_bufs.end() && it->second && !it->second->dmabuf_exported) {
    it->second->dmabuf_exported = true;
    ++ME().exported_dmabufs;
  }
}
size_t VulkanAllocator::exported_dmabuf_count() const {
  std::lock_guard<std::mutex> lk(ME().mu);
  return ME().exported_dmabufs;
}
CommandEncoder& get_command_encoder(Stream) { std::abort(); }
void CommandEncoder::synchronize(const char*) { std::abort(); }

CompletionDispatcher::CompletionDispatcher(VkDevice, Device*) {}
CompletionDispatcher::~CompletionDispatcher() = default;
ComputeRuntime::~ComputeRuntime() = default;

uint64_t CompletionDispatcher::drained_value() {
  std::lock_guard<std::mutex> lk(ME().mu);
  return ME().drained_completion;
}

Device::Device(uint32_t) {
  completions_ = std::make_unique<CompletionDispatcher>(VK_NULL_HANDLE, this);
}
Device::~Device() = default;

Device& device(uint32_t) {
  static auto* d = new Device(0);
  return *d;
}

KvDirectWindow* find_rope_kv_redirect(const array&) {
  std::lock_guard<std::mutex> lk(ME().mu);
  return ME().force_kv_redirect ? ME().fake_kv_window : nullptr;
}

GdnInProjBaPlan* find_gdn_inproj_ba_fold(const array&) {
  std::lock_guard<std::mutex> lk(ME().mu);
  return ME().force_ba_fold ? ME().fake_ba_fold : nullptr;
}

std::optional<array> peek_unit_weight(const array&) {
  std::lock_guard<std::mutex> lk(ME().mu);
  if (ME().force_unit_weight) {
    return ME().fake_unit_weight_base;
  }
  return std::nullopt;
}

} // namespace mlx::core::omarchy

// ============================================================================
// In-process AGX bridge mock executing exact AGX shader math & tracking counts
// ============================================================================

struct MlxAgxBridgeContext {
  std::mutex mu;
  int mode{MLX_AGX_MODE_DMABUF_SYNCFD};
  bool decline_rmsnorm{false};
  bool decline_concat{false};
  int force_rope_rc{1};     // 1=ok, 0=decline, -1=error
  int force_elemwise_rc{1}; // 1=ok, 0=decline, -1=error
  int force_cast_rc{1};     // 1=ok, 0=decline, -1=error
  int force_conv_rc{1};     // 1=ok, 0=decline, -1=error
  int force_gdn_rc{1};      // 1=ok, 0=decline, -1=error
  int sync_rc{0};

  uint64_t rmsnorm_calls{0};
  uint64_t rope_calls{0};
  uint64_t elemwise_calls{0};
  uint64_t cast_calls{0};
  uint64_t concat_calls{0};
  uint64_t concat_slices{0};
  uint64_t copy_strided_calls{0};
  uint64_t conv_dw1d_calls{0};
  uint64_t gdn_decode_calls{0};
  uint64_t vk_handoffs{0};
  uint64_t sync_calls{0};

  void reset_counts() {
    std::lock_guard<std::mutex> lk(mu);
    decline_rmsnorm = false;
    decline_concat = false;
    force_rope_rc = 1;
    force_elemwise_rc = 1;
    force_cast_rc = 1;
    force_conv_rc = 1;
    force_gdn_rc = 1;
    sync_rc = 0;
    rmsnorm_calls = 0;
    rope_calls = 0;
    elemwise_calls = 0;
    cast_calls = 0;
    concat_calls = 0;
    concat_slices = 0;
    copy_strided_calls = 0;
    conv_dw1d_calls = 0;
    gdn_decode_calls = 0;
    vk_handoffs = 0;
    sync_calls = 0;
  }

  uint64_t total_dispatches() {
    std::lock_guard<std::mutex> lk(mu);
    return rmsnorm_calls + rope_calls + elemwise_calls + cast_calls + concat_slices +
        copy_strided_calls + conv_dw1d_calls + 2u * gdn_decode_calls;
  }
};

namespace {

inline float rd_agx(int dtype, const uint8_t* p, size_t i) {
  if (dtype == MLX_AGX_DTYPE_F32) {
    float v = 0.0f;
    std::memcpy(&v, p + i * 4, 4);
    return v;
  }
  uint16_t h = 0;
  std::memcpy(&h, p + i * 2, 2);
  return bf16_to_f32(h);
}

inline void wr_agx(int dtype, uint8_t* p, size_t i, float v) {
  if (dtype == MLX_AGX_DTYPE_F32) {
    std::memcpy(p + i * 4, &v, 4);
    return;
  }
  const uint16_t h = f32_to_bf16_rne(v);
  std::memcpy(p + i * 2, &h, 2);
}

int mock_try_eval_rmsnorm(
    MlxAgxBridgeContext* ctx,
    uint64_t,
    const MlxAgxRmsNormDesc* desc) {
  std::lock_guard<std::mutex> lk(ctx->mu);
  if (ctx->decline_rmsnorm) return 0;
  CHECK(desc->num_rows > 0 && desc->dim > 0, "rmsnorm non-empty");
  const uint8_t* xp = static_cast<const uint8_t*>(desc->x.cpu_ptr) + desc->x.byte_offset;
  const uint8_t* wp = desc->has_weight
      ? static_cast<const uint8_t*>(desc->weight.cpu_ptr) + desc->weight.byte_offset
      : nullptr;
  uint8_t* yp = static_cast<uint8_t*>(desc->out.cpu_ptr) + desc->out.byte_offset;
  const uint32_t x_stride = desc->x_row_stride ? desc->x_row_stride : desc->dim;
  for (uint32_t r = 0; r < desc->num_rows; ++r) {
    float sum_sq = 0.0f;
    for (uint32_t i = 0; i < desc->dim; ++i) {
      const float v = rd_agx(desc->dtype, xp, static_cast<size_t>(r) * x_stride + i);
      sum_sq += v * v;
    }
    const float inv_rms = 1.0f / std::sqrt(sum_sq / static_cast<float>(desc->dim) + desc->eps);
    for (uint32_t i = 0; i < desc->dim; ++i) {
      const float xv = rd_agx(desc->dtype, xp, static_cast<size_t>(r) * x_stride + i);
      float yv = xv * inv_rms;
      if (desc->has_weight == 1) {
        yv = xv * (rd_agx(desc->dtype, wp, i) * inv_rms);
      } else if (desc->has_weight == 2) {
        yv = xv * (rd_agx(desc->dtype, wp, 0) * inv_rms);
      }
      wr_agx(desc->dtype, yp, static_cast<size_t>(r) * desc->dim + i, yv);
    }
  }
  ++ctx->rmsnorm_calls;
  return 1;
}

int mock_try_eval_rope(
    MlxAgxBridgeContext* ctx,
    uint64_t,
    const MlxAgxRopeDesc* desc) {
  std::lock_guard<std::mutex> lk(ctx->mu);
  if (ctx->force_rope_rc != 1) return ctx->force_rope_rc;
  const uint8_t* xp = static_cast<const uint8_t*>(desc->x.cpu_ptr) + desc->x.byte_offset;
  uint8_t* yp = static_cast<uint8_t*>(desc->out.cpu_ptr) + desc->out.byte_offset;
  const float inv_log2_base =
      -2.0f / static_cast<float>(desc->rope_dims) * std::log2(desc->base);
  const uint32_t half_rope = desc->rope_dims / 2u;
  for (uint32_t h = 0; h < desc->batch_heads; ++h) {
    for (uint32_t s = 0; s < desc->seq_len; ++s) {
      const size_t base = (static_cast<size_t>(h) * desc->seq_len + s) * desc->head_dim;
      for (uint32_t i = 0; i < half_rope; ++i) {
        const uint32_t i0 = desc->traditional ? (2u * i) : i;
        const uint32_t i1 = desc->traditional ? (2u * i + 1u) : (i + half_rope);
        const float theta = static_cast<float>(desc->offset + s) * desc->scale *
            std::exp2(static_cast<float>(i) * inv_log2_base);
        const float c = std::cos(theta);
        const float sn = std::sin(theta);
        const float x0 = rd_agx(desc->dtype, xp, base + i0);
        const float x1 = rd_agx(desc->dtype, xp, base + i1);
        if (desc->dtype == MLX_AGX_DTYPE_BF16) {
          const float cb = round_bf16(c);
          const float sb = round_bf16(sn);
          wr_agx(desc->dtype, yp, base + i0, round_bf16(x0 * cb) - round_bf16(x1 * sb));
          wr_agx(desc->dtype, yp, base + i1, round_bf16(x0 * sb) + round_bf16(x1 * cb));
        } else {
          wr_agx(desc->dtype, yp, base + i0, x0 * c - x1 * sn);
          wr_agx(desc->dtype, yp, base + i1, x0 * sn + x1 * c);
        }
      }
      for (uint32_t i = desc->rope_dims; i < desc->head_dim; ++i) {
        wr_agx(desc->dtype, yp, base + i, rd_agx(desc->dtype, xp, base + i));
      }
    }
  }
  ++ctx->rope_calls;
  return 1;
}

int mock_try_eval_elemwise(
    MlxAgxBridgeContext* ctx,
    uint64_t,
    const MlxAgxElemwiseDesc* desc) {
  std::lock_guard<std::mutex> lk(ctx->mu);
  if (ctx->force_elemwise_rc != 1) return ctx->force_elemwise_rc;
  const bool has_b = (desc->op <= MLX_AGX_ELEM_SWIGLU || desc->op == MLX_AGX_ELEM_DIV);
  const uint8_t* ap = static_cast<const uint8_t*>(desc->a.cpu_ptr) + desc->a.byte_offset;
  const uint8_t* bp = has_b
      ? static_cast<const uint8_t*>(desc->b.cpu_ptr) + desc->b.byte_offset
      : nullptr;
  uint8_t* yp = static_cast<uint8_t*>(desc->out.cpu_ptr) + desc->out.byte_offset;
  auto map_idx = [&](uint32_t idx, uint32_t mode) -> uint32_t {
    if (mode == MLX_AGX_BCAST_SCALAR) return 0u;
    if (mode == MLX_AGX_BCAST_REPEAT) return idx / desc->inner_dim;
    if (mode == MLX_AGX_BCAST_TILE) return idx % desc->inner_dim;
    return idx;
  };
  for (uint32_t i = 0; i < desc->count; ++i) {
    const float va = rd_agx(desc->dtype, ap, map_idx(i, desc->a_mode));
    const float vb = has_b ? rd_agx(desc->dtype, bp, map_idx(i, desc->b_mode)) : 0.0f;
    float out_v = 0.0f;
    if (desc->op == MLX_AGX_ELEM_ADD) {
      out_v = va + vb;
    } else if (desc->op == MLX_AGX_ELEM_MUL) {
      out_v = va * vb;
    } else if (desc->op == MLX_AGX_ELEM_SWIGLU) {
      if (desc->dtype == MLX_AGX_DTYPE_BF16) {
        const float sig = round_bf16(1.0f / (1.0f + std::exp(-va)));
        out_v = round_bf16(va * sig) * vb;
      } else {
        out_v = (va / (1.0f + std::exp(-va))) * vb;
      }
    } else if (desc->op == MLX_AGX_ELEM_SILU) {
      if (desc->dtype == MLX_AGX_DTYPE_BF16) {
        const float sig = round_bf16(1.0f / (1.0f + std::exp(-va)));
        out_v = va * sig;
      } else {
        out_v = va / (1.0f + std::exp(-va));
      }
    } else if (desc->op == MLX_AGX_ELEM_SIGMOID) {
      out_v = 1.0f / (1.0f + std::exp(-va));
    } else {
      out_v = va / vb;
    }
    wr_agx(desc->dtype, yp, i, out_v);
  }
  ++ctx->elemwise_calls;
  return 1;
}

int mock_try_eval_cast(
    MlxAgxBridgeContext* ctx,
    uint64_t,
    const MlxAgxCastDesc* desc) {
  std::lock_guard<std::mutex> lk(ctx->mu);
  if (ctx->mode != MLX_AGX_MODE_DMABUF_SYNCFD) return 0;
  if (ctx->force_cast_rc != 1) return ctx->force_cast_rc;
  CHECK(desc->count > 0 && desc->src_dtype != desc->dst_dtype, "cast valid");
  const uint8_t* sp = static_cast<const uint8_t*>(desc->src.cpu_ptr) + desc->src.byte_offset;
  uint8_t* dp = static_cast<uint8_t*>(desc->dst.cpu_ptr) + desc->dst.byte_offset;
  for (uint32_t i = 0; i < desc->count; ++i) {
    const float v = rd_agx(desc->src_dtype, sp, i);
    wr_agx(desc->dst_dtype, dp, i, v);
  }
  ++ctx->cast_calls;
  return 1;
}

int mock_try_eval_copy_strided(
    MlxAgxBridgeContext* ctx,
    uint64_t,
    const MlxAgxCopyStridedDesc* desc) {
  std::lock_guard<std::mutex> lk(ctx->mu);
  const auto* sp = static_cast<const uint8_t*>(desc->src.cpu_ptr) + desc->src.byte_offset;
  auto* dp = static_cast<uint8_t*>(desc->dst.cpu_ptr) + desc->dst.byte_offset;
  for (uint32_t r = 0; r < desc->rows; ++r) {
    std::memcpy(
        dp + static_cast<size_t>(r) * desc->dst_stride * desc->elem_bytes,
        sp + static_cast<size_t>(r) * desc->src_stride * desc->elem_bytes,
        static_cast<size_t>(desc->cols) * desc->elem_bytes);
  }
  ++ctx->copy_strided_calls;
  return 1;
}

int mock_try_eval_concat(
    MlxAgxBridgeContext* ctx,
    uint64_t,
    const MlxAgxCopyStridedDesc* slices,
    uint32_t num_slices) {
  std::lock_guard<std::mutex> lk(ctx->mu);
  if (ctx->decline_concat) return 0;
  for (uint32_t i = 0; i < num_slices; ++i) {
    const auto& d = slices[i];
    const auto* sp = static_cast<const uint8_t*>(d.src.cpu_ptr) + d.src.byte_offset;
    auto* dp = static_cast<uint8_t*>(d.dst.cpu_ptr) + d.dst.byte_offset;
    for (uint32_t r = 0; r < d.rows; ++r) {
      std::memcpy(
          dp + static_cast<size_t>(r) * d.dst_stride * d.elem_bytes,
          sp + static_cast<size_t>(r) * d.src_stride * d.elem_bytes,
          static_cast<size_t>(d.cols) * d.elem_bytes);
    }
  }
  ++ctx->concat_calls;
  ctx->concat_slices += num_slices;
  return 1;
}

int mock_try_eval_conv_dw1d(
    MlxAgxBridgeContext* ctx,
    uint64_t,
    const MlxAgxConvDw1dDesc* desc) {
  std::lock_guard<std::mutex> lk(ctx->mu);
  if (ctx->force_conv_rc != 1) return ctx->force_conv_rc;
  const auto* xp = static_cast<const uint8_t*>(desc->x.cpu_ptr) + desc->x.byte_offset;
  const auto* wp = static_cast<const uint8_t*>(desc->w.cpu_ptr) + desc->w.byte_offset;
  auto* yp = static_cast<uint8_t*>(desc->out.cpu_ptr) + desc->out.byte_offset;
  for (uint32_t t = 0; t < desc->t_out; ++t) {
    for (uint32_t c = 0; c < desc->channels; ++c) {
      float acc = 0.0f;
      for (uint32_t k = 0; k < desc->k_size; ++k) {
        acc += rd_agx(desc->dtype, xp, static_cast<size_t>(t + k) * desc->channels + c) *
            rd_agx(desc->dtype, wp, static_cast<size_t>(c) * desc->k_size + k);
      }
      wr_agx(desc->dtype, yp, static_cast<size_t>(t) * desc->channels + c, acc);
    }
  }
  ++ctx->conv_dw1d_calls;
  return 1;
}

int mock_try_eval_gdn_decode(
    MlxAgxBridgeContext* ctx,
    uint64_t,
    const MlxAgxGdnDecodeDesc* desc) {
  std::lock_guard<std::mutex> lk(ctx->mu);
  if (ctx->force_gdn_rc != 1) return ctx->force_gdn_rc;
  const uint32_t total_heads = desc->batch * desc->hv;
  const auto* qb = reinterpret_cast<const uint16_t*>(
      static_cast<const uint8_t*>(desc->q.cpu_ptr) + desc->q.byte_offset);
  const auto* kb = reinterpret_cast<const uint16_t*>(
      static_cast<const uint8_t*>(desc->k.cpu_ptr) + desc->k.byte_offset);
  const auto* vb = reinterpret_cast<const uint16_t*>(
      static_cast<const uint8_t*>(desc->v.cpu_ptr) + desc->v.byte_offset);
  const auto* ain = reinterpret_cast<const uint16_t*>(
      static_cast<const uint8_t*>(desc->a_or_g.cpu_ptr) + desc->a_or_g.byte_offset);
  const auto* bin = reinterpret_cast<const uint16_t*>(
      static_cast<const uint8_t*>(desc->b_or_beta.cpu_ptr) + desc->b_or_beta.byte_offset);
  const auto* alog_raw = static_cast<const uint8_t*>(desc->a_log.cpu_ptr) + desc->a_log.byte_offset;
  const auto* dt_bias = reinterpret_cast<const uint16_t*>(
      static_cast<const uint8_t*>(desc->dt_bias.cpu_ptr) + desc->dt_bias.byte_offset);
  const auto* sin_raw = static_cast<const uint8_t*>(desc->s_in.cpu_ptr) + desc->s_in.byte_offset;
  auto* yb = reinterpret_cast<uint16_t*>(
      static_cast<uint8_t*>(desc->y_out.cpu_ptr) + desc->y_out.byte_offset);
  auto* sout_raw = static_cast<uint8_t*>(desc->s_out.cpu_ptr) + desc->s_out.byte_offset;
  const int sdt = desc->state_is_bf16 ? MLX_AGX_DTYPE_BF16 : MLX_AGX_DTYPE_F32;

  for (uint32_t h = 0; h < total_heads; ++h) {
    const uint32_t b_idx = h / desc->hv;
    const uint32_t ph = h - b_idx * desc->hv;
    const uint32_t kh = b_idx * desc->hk + (ph / (desc->hv / desc->hk));
    const float bv = bf16_to_f32(bin[h]);
    const float beta = round_bf16(1.0f / (1.0f + std::exp(-bv)));
    const float x = round_bf16(bf16_to_f32(ain[h]) + bf16_to_f32(dt_bias[ph]));
    const float e = std::exp(-std::fabs(x));
    const float u = 1.0f + e;
    const float l1p = (u == 1.0f) ? e : std::log(u) * (e / (u - 1.0f));
    const float sp_raw = std::max(x, 0.0f) + l1p;
    float al = 0.0f, sp = sp_raw;
    if (desc->alog_is_f32) {
      std::memcpy(&al, alog_raw + ph * 4u, 4);
    } else {
      uint16_t ah = 0;
      std::memcpy(&ah, alog_raw + ph * 2u, 2);
      al = bf16_to_f32(ah);
      sp = round_bf16(sp_raw);
    }
    const float g = std::exp(-(std::exp(al) * sp));
    for (uint32_t r = 0; r < 128u; ++r) {
      const size_t row_off = (static_cast<size_t>(h) * 128u + r) * 128u;
      float kv = 0.0f;
      for (uint32_t c = 0; c < 128u; ++c) {
        kv += rd_agx(sdt, sin_raw, row_off + c) * (bf16_to_f32(kb[kh * 128u + c]) * g);
      }
      const float d = (bf16_to_f32(vb[h * 128u + r]) - kv) * beta;
      float o = 0.0f;
      for (uint32_t c = 0; c < 128u; ++c) {
        const float nw = rd_agx(sdt, sin_raw, row_off + c) * g + d * bf16_to_f32(kb[kh * 128u + c]);
        wr_agx(sdt, sout_raw, row_off + c, nw);
        o += nw * bf16_to_f32(qb[kh * 128u + c]);
      }
      yb[h * 128u + r] = f32_to_bf16_rne(o);
    }
  }
  ++ctx->gdn_decode_calls;
  return 1;
}

// Exact Vulkan `gdn_conv_decode.comp` reference math.
void ref_gdn_conv_decode_bf16(
    const uint16_t* in_state,
    const uint16_t* in_x,
    const uint16_t* in_w,
    uint32_t B,
    uint32_t K,
    uint32_t C,
    bool activate,
    uint32_t qk_key_dim,
    float qk_scale_q,
    float qk_scale_k,
    float qk_eps,
    std::vector<uint16_t>& out,
    std::vector<uint16_t>& state_out) {
  const uint32_t km1 = K - 1u;
  out.resize(static_cast<size_t>(B) * C);
  state_out.resize(static_cast<size_t>(B) * km1 * C);
  for (uint32_t b = 0; b < B; ++b) {
    const size_t st_base = static_cast<size_t>(b) * km1 * C;
    const size_t x_base = static_cast<size_t>(b) * C;
    for (uint32_t c = 0; c < C; ++c) {
      float acc = 0.0f;
      for (uint32_t tap = 0; tap < K; ++tap) {
        const float val = (tap < km1)
            ? bf16_to_f32(in_state[st_base + tap * C + c])
            : bf16_to_f32(in_x[x_base + c]);
        acc += val * bf16_to_f32(in_w[c * K + tap]);
      }
      uint16_t conv_out = f32_to_bf16_rne(acc);
      uint16_t act = conv_out;
      if (activate) {
        const float v = bf16_to_f32(conv_out);
        const uint16_t sig_b = f32_to_bf16_rne(1.0f / (1.0f + std::exp(-v)));
        act = f32_to_bf16_rne(v * bf16_to_f32(sig_b));
      }
      out[x_base + c] = act;
      for (uint32_t r = 0; r + 1u < km1; ++r) {
        state_out[st_base + r * C + c] = in_state[st_base + (r + 1u) * C + c];
      }
      state_out[st_base + (km1 - 1u) * C + c] = in_x[x_base + c];
    }
    if (qk_key_dim > 0) {
      const float sq_b = round_bf16(qk_scale_q);
      const float sk_b = round_bf16(qk_scale_k);
      const uint32_t n_qk_heads = qk_key_dim / 128u;
      for (uint32_t h = 0; h < 2u * n_qk_heads; ++h) {
        const size_t base = x_base + static_cast<size_t>(h) * 128u;
        float ss = 0.0f;
        for (uint32_t i = 0; i < 128u; ++i) {
          const float v = bf16_to_f32(out[base + i]);
          ss += v * v;
        }
        const float norm = 1.0f / std::sqrt(ss / 128.0f + qk_eps);
        const float sc = (h < n_qk_heads) ? sq_b : sk_b;
        for (uint32_t i = 0; i < 128u; ++i) {
          const float v = bf16_to_f32(out[base + i]);
          const float normed = round_bf16(v * norm);
          out[base + i] = f32_to_bf16_rne(normed * sc);
        }
      }
    }
  }
}

// Exact Vulkan `fast_norm_gated_sg128.comp` reference math (mode 0 = gated, mode 1 = scaled).
void ref_fast_norm_gated_bf16(
    const uint16_t* x,
    const uint16_t* gate,
    const uint16_t* w,
    bool scalar_w,
    uint32_t rows,
    uint32_t dim,
    float eps,
    std::vector<uint16_t>& out) {
  out.resize(static_cast<size_t>(rows) * dim);
  for (uint32_t r = 0; r < rows; ++r) {
    float sum_sq = 0.0f;
    for (uint32_t i = 0; i < dim; ++i) {
      const float v = bf16_to_f32(x[r * dim + i]);
      sum_sq += v * v;
    }
    const float norm = 1.0f / std::sqrt(sum_sq / static_cast<float>(dim) + eps);
    for (uint32_t i = 0; i < dim; ++i) {
      const float v = bf16_to_f32(x[r * dim + i]);
      const float wi = bf16_to_f32(scalar_w ? w[0] : w[i]);
      const float normed = round_bf16(v * (norm * wi));
      const float g = bf16_to_f32(gate[r * dim + i]);
      const float sig = 1.0f / (1.0f + std::exp(-g));
      out[r * dim + i] = f32_to_bf16_rne((g * sig) * normed);
    }
  }
}

void ref_fast_norm_scaled_bf16(
    const uint16_t* x,
    const uint16_t* w,
    bool scalar_w,
    uint32_t rows,
    uint32_t dim,
    float eps,
    float scale,
    std::vector<uint16_t>& out) {
  out.resize(static_cast<size_t>(rows) * dim);
  const float scale_b = round_bf16(scale);
  for (uint32_t r = 0; r < rows; ++r) {
    float sum_sq = 0.0f;
    for (uint32_t i = 0; i < dim; ++i) {
      const float v = bf16_to_f32(x[r * dim + i]);
      sum_sq += v * v;
    }
    const float norm = 1.0f / std::sqrt(sum_sq / static_cast<float>(dim) + eps);
    for (uint32_t i = 0; i < dim; ++i) {
      const float v = bf16_to_f32(x[r * dim + i]);
      const float wi = bf16_to_f32(scalar_w ? w[0] : w[i]);
      const float normed = round_bf16(v * (norm * wi));
      out[r * dim + i] = f32_to_bf16_rne(normed * scale_b);
    }
  }
}

// Exact Vulkan `fast_rope_norm.comp` reference math.
void ref_fast_rope_norm_bf16(
    const uint16_t* x,
    size_t x_row_stride,
    const uint16_t* w,
    bool scalar_w,
    uint32_t batch_heads,
    uint32_t seq_len,
    uint32_t head_dim,
    uint32_t rope_dims,
    uint32_t offset,
    bool traditional,
    float base,
    float scale,
    float eps,
    std::vector<uint16_t>& out) {
  out.resize(static_cast<size_t>(batch_heads) * seq_len * head_dim);
  const uint32_t half_dims = rope_dims / 2u;
  const float beta = std::log(base) / static_cast<float>(half_dims);
  std::vector<float> rounded(head_dim);
  for (uint32_t bh = 0; bh < batch_heads; ++bh) {
    for (uint32_t t = 0; t < seq_len; ++t) {
      const size_t row = static_cast<size_t>(bh) * seq_len + t;
      const size_t in_base = row * x_row_stride;
      float sum_sq = 0.0f;
      for (uint32_t i = 0; i < head_dim; ++i) {
        const float v = bf16_to_f32(x[in_base + i]);
        sum_sq += v * v;
      }
      const float norm = 1.0f / std::sqrt(sum_sq / static_cast<float>(head_dim) + eps);
      for (uint32_t i = 0; i < head_dim; ++i) {
        const float v = bf16_to_f32(x[in_base + i]);
        const float wi = bf16_to_f32(scalar_w ? w[0] : w[i]);
        rounded[i] = round_bf16(v * (wi * norm));
      }
      const size_t out_base = row * head_dim;
      for (uint32_t i = 0; i < half_dims; ++i) {
        const uint32_t i0 = traditional ? (2u * i) : i;
        const uint32_t i1 = traditional ? (2u * i + 1u) : (i + half_dims);
        const float theta =
            static_cast<float>(offset + t) * scale * std::exp(-static_cast<float>(i) * beta);
        const float c = round_bf16(std::cos(theta));
        const float s = round_bf16(std::sin(theta));
        out[out_base + i0] = f32_to_bf16_rne(round_bf16(rounded[i0] * c) - round_bf16(rounded[i1] * s));
        out[out_base + i1] = f32_to_bf16_rne(round_bf16(rounded[i0] * s) + round_bf16(rounded[i1] * c));
      }
      for (uint32_t i = rope_dims; i < head_dim; ++i) {
        out[out_base + i] = f32_to_bf16_rne(rounded[i]);
      }
    }
  }
}

void ref_fast_rope_norm_f32(
    const float* x,
    size_t x_row_stride,
    const float* w,
    uint32_t batch_heads,
    uint32_t seq_len,
    uint32_t head_dim,
    uint32_t rope_dims,
    uint32_t offset,
    float base,
    float scale,
    float eps,
    std::vector<float>& out) {
  out.resize(static_cast<size_t>(batch_heads) * seq_len * head_dim);
  const uint32_t half_dims = rope_dims / 2u;
  const float beta = std::log(base) / static_cast<float>(half_dims);
  std::vector<float> normed(head_dim);
  for (uint32_t bh = 0; bh < batch_heads; ++bh) {
    for (uint32_t t = 0; t < seq_len; ++t) {
      const size_t row = static_cast<size_t>(bh) * seq_len + t;
      const size_t in_base = row * x_row_stride;
      float sum_sq = 0.0f;
      for (uint32_t i = 0; i < head_dim; ++i) {
        sum_sq += x[in_base + i] * x[in_base + i];
      }
      const float norm = 1.0f / std::sqrt(sum_sq / static_cast<float>(head_dim) + eps);
      for (uint32_t i = 0; i < head_dim; ++i) {
        normed[i] = x[in_base + i] * (w[i] * norm);
      }
      const size_t out_base = row * head_dim;
      for (uint32_t i = 0; i < half_dims; ++i) {
        const float theta =
            static_cast<float>(offset + t) * scale * std::exp(-static_cast<float>(i) * beta);
        const float c = std::cos(theta);
        const float s = std::sin(theta);
        out[out_base + i] = normed[i] * c - normed[i + half_dims] * s;
        out[out_base + i + half_dims] = normed[i] * s + normed[i + half_dims] * c;
      }
      for (uint32_t i = rope_dims; i < head_dim; ++i) {
        out[out_base + i] = normed[i];
      }
    }
  }
}

using namespace mlx::core;
namespace hook = mlx::core::omarchy::agx_bridge;

array make_bf16_array(const Shape& shape, const std::vector<uint16_t>& vals) {
  array a(allocator::malloc(vals.size() * sizeof(uint16_t)), shape, bfloat16);
  auto* vb = static_cast<omarchy::VulkanBuffer*>(a.buffer().ptr());
  std::memcpy(vb->data, vals.data(), vals.size() * sizeof(uint16_t));
  a.set_status(array::Status::available);
  return a;
}

array make_f32_array(const Shape& shape, const std::vector<float>& vals) {
  array a(allocator::malloc(vals.size() * sizeof(float)), shape, float32);
  auto* vb = static_cast<omarchy::VulkanBuffer*>(a.buffer().ptr());
  std::memcpy(vb->data, vals.data(), vals.size() * sizeof(float));
  a.set_status(array::Status::available);
  return a;
}

array make_i32_scalar(int32_t v) {
  array a(allocator::malloc(sizeof(int32_t)), Shape{}, int32);
  auto* vb = static_cast<omarchy::VulkanBuffer*>(a.buffer().ptr());
  std::memcpy(vb->data, &v, sizeof(int32_t));
  a.set_status(array::Status::available);
  return a;
}

void test_commit1_rope_has_norm(MlxAgxBridgeContext& ctx, const Stream& stream) {
  auto dummy_fb = [](std::vector<array>) -> std::vector<array> { std::abort(); };

  // 1A. Contiguous BF16 [1, 8, 1, 128] (Qwen3-4B decode shape) + partial rope_dims=64
  {
    ctx.reset_counts();
    ME().reset_counters();
    constexpr uint32_t B = 1, H = 8, T = 1, D = 128, dims = 64, off_v = 37;
    constexpr float base = 1000000.0f, scale = 1.0f, eps = 1e-6f;
    std::vector<uint16_t> x_vals(B * H * T * D), w_vals(D);
    for (size_t i = 0; i < x_vals.size(); ++i) {
      x_vals[i] = f32_to_bf16_rne(0.25f * std::sin(static_cast<float>(i) * 0.13f + 0.5f));
    }
    for (size_t i = 0; i < D; ++i) {
      w_vals[i] = f32_to_bf16_rne(0.8f + 0.4f * std::cos(static_cast<float>(i) * 0.07f));
    }
    array x = make_bf16_array(Shape{B, H, T, D}, x_vals);
    array off = make_i32_scalar(static_cast<int32_t>(off_v));
    array w = make_bf16_array(Shape{D}, w_vals);
    auto prim = std::make_shared<fast::RoPE>(
        stream, dummy_fb, static_cast<int>(dims), false, base, scale, true, true, eps);
    array out(Shape{B, H, T, D}, bfloat16, prim, {x, off, w});

    CHECK(hook::try_eval_primitive(out, stream), "1A RoPE(has_norm=true) BF16 accepted");
    CHECK(ctx.rmsnorm_calls == 1 && ctx.rope_calls == 1 && ctx.total_dispatches() == 2 &&
              ctx.vk_handoffs == 0,
          "1A exact 2 AGX dispatches (1 rmsnorm + 1 rope), 0 Vulkan handoffs");

    // Verify buffer pinning + agx_write_pending before synchronize.
    auto* x_vb = static_cast<omarchy::VulkanBuffer*>(x.buffer().ptr());
    auto* o_vb = static_cast<omarchy::VulkanBuffer*>(out.buffer().ptr());
    CHECK(x_vb->agx_pin_count > 0 && o_vb->agx_pin_count > 0 &&
              o_vb->agx_write_pending.load() > 0,
          "1A input/output buffers pinned and output marked write_pending");
    CHECK(MA().quarantined_count() == 1, "1A scratch tmp quarantined while AGX batch live");

    hook::synchronize_stream(stream);
    CHECK(x_vb->agx_pin_count == 0 && o_vb->agx_pin_count == 0 &&
              o_vb->agx_write_pending.load() == 0 && MA().quarantined_count() == 0,
          "1A synchronize_stream unpins and releases quarantined scratch tmp");

    std::vector<uint16_t> ref;
    ref_fast_rope_norm_bf16(
        x_vals.data(), D, w_vals.data(), false, B * H, T, D, dims, off_v, false, base, scale, eps, ref);
    const auto* got = static_cast<const uint16_t*>(o_vb->data);
    float max_abs = 0.0f;
    uint32_t max_ulp = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
      max_abs = std::max(max_abs, std::fabs(bf16_to_f32(got[i]) - bf16_to_f32(ref[i])));
      max_ulp = std::max(max_ulp, bf16_ulp_dist(got[i], ref[i]));
    }
    CHECK(max_ulp <= 1u, "1A BF16 max_ulp=%u (expected <= 1), max_abs=%g", max_ulp, max_abs);
    std::printf("  [PASS] 1A RoPE(has_norm=true) BF16 contiguous: dispatches=2 (1 rmsnorm + 1 rope) max_abs=%.3e max_ulp=%u\n",
                max_abs, max_ulp);
  }

  // 1B. 2D-strided BF16 [1, 16, 1, 128] with row_stride=256 (Qwen3.6 split+transpose shape!)
  {
    ctx.reset_counts();
    constexpr uint32_t H = 16, D = 128, row_stride = 256, dims = 128, off_v = 128;
    constexpr float base = 1000000.0f, scale = 1.0f, eps = 1e-6f;
    std::vector<uint16_t> backing(H * row_stride), w_vals(D);
    for (size_t i = 0; i < backing.size(); ++i) {
      backing[i] = f32_to_bf16_rne(0.3f * std::cos(static_cast<float>(i) * 0.11f - 0.3f));
    }
    for (size_t i = 0; i < D; ++i) {
      w_vals[i] = f32_to_bf16_rne(1.0f + 0.2f * std::sin(static_cast<float>(i) * 0.09f));
    }
    array x(Shape{1, H, 1, D}, bfloat16, nullptr, {});
    auto x_buf = allocator::malloc(backing.size() * sizeof(uint16_t));
    std::memcpy(static_cast<omarchy::VulkanBuffer*>(x_buf.ptr())->data,
                backing.data(), backing.size() * sizeof(uint16_t));
    // Strides for split(q_proj, 2, -1).transpose(0, 2, 1, 3): (H*2D, 2D, H*2D, 1)
    x.set_data(x_buf, backing.size(), Strides{H * row_stride, row_stride, H * row_stride, 1},
               array::Flags{false, false, false}, 0);
    x.set_status(array::Status::available);
    array off = make_i32_scalar(static_cast<int32_t>(off_v));
    array w = make_bf16_array(Shape{D}, w_vals);
    auto prim = std::make_shared<fast::RoPE>(
        stream, dummy_fb, static_cast<int>(dims), false, base, scale, true, true, eps);
    array out(Shape{1, H, 1, D}, bfloat16, prim, {x, off, w});

    CHECK(hook::try_eval_primitive(out, stream), "1B strided [1,16,1,128] RoPE(has_norm=true) accepted");
    CHECK(ctx.rmsnorm_calls == 1 && ctx.rope_calls == 1 && ctx.total_dispatches() == 2,
          "1B exact 2 AGX dispatches");
    hook::synchronize_stream(stream);

    std::vector<uint16_t> ref;
    ref_fast_rope_norm_bf16(
        backing.data(), row_stride, w_vals.data(), false, H, 1, D, dims, off_v, false, base, scale, eps, ref);
    const auto* got = static_cast<const uint16_t*>(
        static_cast<omarchy::VulkanBuffer*>(out.buffer().ptr())->data);
    float max_abs = 0.0f;
    uint32_t max_ulp = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
      max_abs = std::max(max_abs, std::fabs(bf16_to_f32(got[i]) - bf16_to_f32(ref[i])));
      max_ulp = std::max(max_ulp, bf16_ulp_dist(got[i], ref[i]));
    }
    CHECK(max_ulp <= 1u, "1B strided BF16 max_ulp=%u", max_ulp);
    std::printf("  [PASS] 1B RoPE(has_norm=true) BF16 2D-strided (stride=256): dispatches=2 max_abs=%.3e max_ulp=%u\n",
                max_abs, max_ulp);
  }

  // 1C. FP32 [1, 4, 2, 64] multi-token decode
  {
    ctx.reset_counts();
    constexpr uint32_t B = 1, H = 4, T = 2, D = 64, dims = 64, off_v = 12;
    constexpr float base = 10000.0f, scale = 1.0f, eps = 1e-5f;
    std::vector<float> x_vals(B * H * T * D), w_vals(D);
    for (size_t i = 0; i < x_vals.size(); ++i) x_vals[i] = 0.2f * std::sin(static_cast<float>(i) * 0.17f);
    for (size_t i = 0; i < D; ++i) w_vals[i] = 0.9f + 0.1f * std::cos(static_cast<float>(i));
    array x = make_f32_array(Shape{B, H, T, D}, x_vals);
    array off = make_i32_scalar(static_cast<int32_t>(off_v));
    array w = make_f32_array(Shape{D}, w_vals);
    auto prim = std::make_shared<fast::RoPE>(
        stream, dummy_fb, static_cast<int>(dims), false, base, scale, true, true, eps);
    array out(Shape{B, H, T, D}, float32, prim, {x, off, w});

    CHECK(hook::try_eval_primitive(out, stream), "1C FP32 RoPE(has_norm=true) accepted");
    CHECK(ctx.rmsnorm_calls == 1 && ctx.rope_calls == 1 && ctx.total_dispatches() == 2,
          "1C exact 2 AGX dispatches");
    hook::synchronize_stream(stream);

    std::vector<float> ref;
    ref_fast_rope_norm_f32(x_vals.data(), D, w_vals.data(), B * H, T, D, dims, off_v, base, scale, eps, ref);
    const auto* got = static_cast<const float*>(
        static_cast<omarchy::VulkanBuffer*>(out.buffer().ptr())->data);
    float max_abs = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
      max_abs = std::max(max_abs, std::fabs(got[i] - ref[i]));
    }
    CHECK(max_abs < 1e-5f, "1C FP32 max_abs=%g", max_abs);
    std::printf("  [PASS] 1C RoPE(has_norm=true) FP32 [1,4,2,64]: dispatches=2 max_abs=%.3e\n", max_abs);
  }

  // 1D. Decline tests: ALL must return false, 0 AGX dispatches, untouched out (no alloc!).
  {
    constexpr uint32_t H = 4, D = 128;
    std::vector<uint16_t> x_vals(H * D, f32_to_bf16_rne(0.5f));
    std::vector<uint16_t> w_vals(D, f32_to_bf16_rne(1.0f));
    array x = make_bf16_array(Shape{1, H, 1, D}, x_vals);
    array off = make_i32_scalar(5);
    array w = make_bf16_array(Shape{D}, w_vals);

    auto assert_declined = [&](const char* label, array& out, bool allow_scratch_alloc = false) {
      ctx.reset_counts();
      const size_t allocs_before = ME().alloc_count;
      const bool ok = hook::try_eval_primitive(out, stream);
      CHECK(!ok, "1D %s must decline (return false)", label);
      CHECK(ctx.total_dispatches() == 0, "1D %s must record 0 AGX dispatches", label);
      CHECK(out.data_shared_ptr() == nullptr, "1D %s must leave out untouched", label);
      if (!allow_scratch_alloc) {
        CHECK(ME().alloc_count == allocs_before, "1D %s must allocate 0 buffers before declining", label);
      }
    };

    // (i) Inverse (!forward)
    {
      auto p = std::make_shared<fast::RoPE>(stream, dummy_fb, 128, false, 10000.0f, 1.0f, false, true, 1e-6f);
      array out(Shape{1, H, 1, D}, bfloat16, p, {x, off, w});
      assert_declined("inverse(!forward)", out);
    }
    // (ii) Unsupported dtype int32
    {
      array xi(allocator::malloc(H * D * 4), Shape{1, H, 1, D}, int32);
      xi.set_status(array::Status::available);
      array wi(allocator::malloc(D * 4), Shape{D}, int32);
      wi.set_status(array::Status::available);
      auto p = std::make_shared<fast::RoPE>(stream, dummy_fb, 128, false, 10000.0f, 1.0f, true, true, 1e-6f);
      array out(Shape{1, H, 1, D}, int32, p, {xi, off, wi});
      assert_declined("dtype=int32", out);
    }
    // (iii) Pending offset (agx_write_pending > 0)
    {
      array off_pend = make_i32_scalar(5);
      static_cast<omarchy::VulkanBuffer*>(off_pend.buffer().ptr())->agx_write_pending.store(1u);
      auto p = std::make_shared<fast::RoPE>(stream, dummy_fb, 128, false, 10000.0f, 1.0f, true, true, 1e-6f);
      array out(Shape{1, H, 1, D}, bfloat16, p, {x, off_pend, w});
      assert_declined("pending offset", out);
      static_cast<omarchy::VulkanBuffer*>(off_pend.buffer().ptr())->agx_write_pending.store(0u);
    }
    // (iv) Non-scalar offset (shape {2})
    {
      array off_vec(allocator::malloc(8), Shape{2}, int32);
      off_vec.set_status(array::Status::available);
      auto p = std::make_shared<fast::RoPE>(stream, dummy_fb, 128, false, 10000.0f, 1.0f, true, true, 1e-6f);
      array out(Shape{1, H, 1, D}, bfloat16, p, {x, off_vec, w});
      assert_declined("non-scalar offset", out);
    }
    // (v) Non-contiguous norm_weight
    {
      array w_nc(Shape{D}, bfloat16, nullptr, {});
      w_nc.set_data(allocator::malloc(D * 4), D * 2, Strides{2}, array::Flags{false, false, false}, 0);
      w_nc.set_status(array::Status::available);
      auto p = std::make_shared<fast::RoPE>(stream, dummy_fb, 128, false, 10000.0f, 1.0f, true, true, 1e-6f);
      array out(Shape{1, H, 1, D}, bfloat16, p, {x, off, w_nc});
      assert_declined("non-contiguous norm_weight", out);
    }
    // (vi) kv_redirect != nullptr
    {
      ME().force_kv_redirect = true;
      auto p = std::make_shared<fast::RoPE>(stream, dummy_fb, 128, false, 10000.0f, 1.0f, true, true, 1e-6f);
      array out(Shape{1, H, 1, D}, bfloat16, p, {x, off, w});
      assert_declined("kv_redirect", out);
      ME().force_kv_redirect = false;
    }
    // (vii) peek_unit_weight.has_value()
    {
      ME().fake_unit_weight_base = w;
      ME().force_unit_weight = true;
      auto p = std::make_shared<fast::RoPE>(stream, dummy_fb, 128, false, 10000.0f, 1.0f, true, true, 1e-6f);
      array out(Shape{1, H, 1, D}, bfloat16, p, {x, off, w});
      assert_declined("peek_unit_weight", out);
      ME().force_unit_weight = false;
      ME().fake_unit_weight_base.reset();
    }
    // (viii) StreamOwner::Vulkan decline from Step 1 (rmsnorm returns 0) -> out untouched
    {
      ctx.reset_counts();
      ctx.decline_rmsnorm = true;
      auto p = std::make_shared<fast::RoPE>(stream, dummy_fb, 128, false, 10000.0f, 1.0f, true, true, 1e-6f);
      array out(Shape{1, H, 1, D}, bfloat16, p, {x, off, w});
      const bool ok = hook::try_eval_primitive(out, stream);
      CHECK(!ok && ctx.total_dispatches() == 0 && out.data_shared_ptr() == nullptr,
            "1D StreamOwner::Vulkan Step-1 decline leaves out untouched");
      ctx.decline_rmsnorm = false;
    }
    // (ix) Mid-op partial failure: Step 1 (rmsnorm) records, Step 2 (rope) fails ->
    //      MUST latch clear_faulted, call emergency drain, and throw!
    {
      ctx.reset_counts();
      ctx.force_rope_rc = 0; // Even a 0 on Step 2 after Step 1 succeeded must fault!
      ctx.sync_rc = 0;       // Drain succeeds -> no permanent quarantine
      auto p = std::make_shared<fast::RoPE>(stream, dummy_fb, 128, false, 10000.0f, 1.0f, true, true, 1e-6f);
      array out(Shape{1, H, 1, D}, bfloat16, p, {x, off, w});
      bool threw = false;
      try {
        (void)hook::try_eval_primitive(out, stream);
      } catch (const std::runtime_error&) {
        threw = true;
      }
      CHECK(threw && hook::runtime().clear_faulted.load() && ctx.sync_calls == 1,
            "1D mid-op partial failure faults & drains");
      hook::runtime().clear_faulted.store(false, std::memory_order_release);
      ctx.force_rope_rc = 1;
    }
    std::printf("  [PASS] 1D RoPE(has_norm=true) all 9 decline + mid-op-fault cases verified\n");
  }
}

void test_commit2_rms_norm_gated_and_scaled(MlxAgxBridgeContext& ctx, const Stream& stream) {
  auto dummy_fb = [](std::vector<array>) -> std::vector<array> { std::abort(); };

  // 2A. RMSNormGated [1, 1, 32, 128] (Qwen3.6 GDN output norm shape)
  {
    ctx.reset_counts();
    constexpr uint32_t Hv = 32, D = 128;
    constexpr float eps = 1e-6f;
    std::vector<uint16_t> x_vals(Hv * D), g_vals(Hv * D), w_vals(D);
    for (size_t i = 0; i < Hv * D; ++i) {
      x_vals[i] = f32_to_bf16_rne(0.4f * std::sin(static_cast<float>(i) * 0.17f + 0.2f));
      g_vals[i] = f32_to_bf16_rne(1.2f * std::cos(static_cast<float>(i) * 0.09f - 0.1f));
    }
    for (size_t i = 0; i < D; ++i) {
      w_vals[i] = f32_to_bf16_rne(0.75f + 0.5f * std::sin(static_cast<float>(i) * 0.05f));
    }
    array x = make_bf16_array(Shape{1, 1, Hv, D}, x_vals);
    array gate = make_bf16_array(Shape{1, 1, Hv, D}, g_vals);
    array w = make_bf16_array(Shape{D}, w_vals);
    auto prim = std::make_shared<fast::RMSNormGated>(stream, dummy_fb, eps);
    array out(Shape{1, 1, Hv, D}, bfloat16, prim, {x, gate, w});

    CHECK(hook::try_eval_primitive(out, stream), "2A RMSNormGated accepted");
    CHECK(ctx.rmsnorm_calls == 1 && ctx.cast_calls == 3 && ctx.elemwise_calls == 1 &&
              ctx.total_dispatches() == 5 && ctx.vk_handoffs == 0,
          "2A exact 5 AGX dispatches (1 rmsnorm + 3 casts + 1 elemwise_f32 SWIGLU), 0 handoffs");
    auto* o_vb = static_cast<omarchy::VulkanBuffer*>(out.buffer().ptr());
    CHECK(o_vb->agx_pin_count > 0 && o_vb->agx_write_pending.load() > 0 &&
              MA().quarantined_count() == 4,
          "2A output pinned/write_pending and 4 scratch buffers quarantined");
    hook::synchronize_stream(stream);
    CHECK(o_vb->agx_pin_count == 0 && o_vb->agx_write_pending.load() == 0 &&
              MA().quarantined_count() == 0,
          "2A synchronize_stream clears pins & quarantine");

    std::vector<uint16_t> ref;
    ref_fast_norm_gated_bf16(x_vals.data(), g_vals.data(), w_vals.data(), false, Hv, D, eps, ref);
    const auto* got = static_cast<const uint16_t*>(o_vb->data);
    float max_abs = 0.0f;
    uint32_t max_ulp = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
      max_abs = std::max(max_abs, std::fabs(bf16_to_f32(got[i]) - bf16_to_f32(ref[i])));
      max_ulp = std::max(max_ulp, bf16_ulp_dist(got[i], ref[i]));
    }
    // Exact FP32 _precise_swiglu matches fast_norm_gated_sg128.comp to 0 ULP!
    CHECK(max_ulp == 0u,
          "2A RMSNormGated FP32 _precise_swiglu vs fast_norm_gated_sg128: max_ulp=%u (expected 0), max_abs=%g",
          max_ulp, max_abs);
    std::printf("  [PASS] 2A RMSNormGated [1,1,32,128] (DMABUF FP32 _precise_swiglu): dispatches=5 (1 rn + 3 cast + 1 swiglu_f32) max_abs=%.3e max_ulp=%u\n",
                max_abs, max_ulp);

    // Also verify STAGED_UMA fallback uses 2-dispatch BF16 elemwise(SWIGLU) path.
    ctx.reset_counts();
    ctx.mode = MLX_AGX_MODE_STAGED_UMA;
    array out_uma(Shape{1, 1, Hv, D}, bfloat16, prim, {x, gate, w});
    CHECK(hook::try_eval_primitive(out_uma, stream), "2A RMSNormGated STAGED_UMA accepted");
    CHECK(ctx.rmsnorm_calls == 1 && ctx.cast_calls == 0 && ctx.elemwise_calls == 1 &&
              ctx.total_dispatches() == 2,
          "2A STAGED_UMA exact 2 dispatches (1 rmsnorm + 1 bf16 swiglu)");
    hook::synchronize_stream(stream);
    ctx.mode = MLX_AGX_MODE_DMABUF_SYNCFD;
  }

  // 2B. RMSNormScaled [1, 1, 16, 128] with scalar unit weight (weight=None fallback) AND vector weight
  for (int wmode = 0; wmode < 2; ++wmode) {
    ctx.reset_counts();
    constexpr uint32_t Hk = 16, D = 128;
    constexpr float eps = 1e-6f;
    const float sc = (wmode == 0) ? (1.0f / 128.0f) : (1.0f / std::sqrt(128.0f));
    std::vector<uint16_t> x_vals(Hk * D);
    for (size_t i = 0; i < Hk * D; ++i) {
      x_vals[i] = f32_to_bf16_rne(0.35f * std::cos(static_cast<float>(i) * 0.13f + 0.7f));
    }
    std::vector<uint16_t> w_vals;
    array w(allocator::Buffer{nullptr}, Shape{}, bfloat16);
    if (wmode == 0) {
      w_vals = {f32_to_bf16_rne(1.0f)};
      w = make_bf16_array(Shape{}, w_vals);
    } else {
      w_vals.resize(D);
      for (size_t i = 0; i < D; ++i) {
        w_vals[i] = f32_to_bf16_rne(0.9f + 0.25f * std::sin(static_cast<float>(i) * 0.11f));
      }
      w = make_bf16_array(Shape{D}, w_vals);
    }
    array x = make_bf16_array(Shape{1, 1, Hk, D}, x_vals);
    auto prim = std::make_shared<fast::RMSNormScaled>(stream, dummy_fb, eps, sc);
    array out(Shape{1, 1, Hk, D}, bfloat16, prim, {x, w});

    CHECK(hook::try_eval_primitive(out, stream), "2B RMSNormScaled (wmode=%d) accepted", wmode);
    CHECK(ctx.rmsnorm_calls == 1 && ctx.elemwise_calls == 1 &&
              ctx.total_dispatches() == 2 && ctx.vk_handoffs == 0,
          "2B exact 2 AGX dispatches (1 rmsnorm + 1 elemwise MUL scalar), 0 handoffs");
    auto* o_vb = static_cast<omarchy::VulkanBuffer*>(out.buffer().ptr());
    CHECK(o_vb->agx_pin_count > 0 && o_vb->agx_write_pending.load() > 0 &&
              MA().quarantined_count() == 2, // scale_arr + tmp
          "2B output pinned/write_pending and scratch buffers quarantined");
    hook::synchronize_stream(stream);
    CHECK(o_vb->agx_pin_count == 0 && o_vb->agx_write_pending.load() == 0 &&
              MA().quarantined_count() == 0,
          "2B synchronize_stream clears pins & quarantine");

    std::vector<uint16_t> ref;
    ref_fast_norm_scaled_bf16(x_vals.data(), w_vals.data(), wmode == 0, Hk, D, eps, sc, ref);
    const auto* got = static_cast<const uint16_t*>(o_vb->data);
    float max_abs = 0.0f;
    uint32_t max_ulp = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
      max_abs = std::max(max_abs, std::fabs(bf16_to_f32(got[i]) - bf16_to_f32(ref[i])));
      max_ulp = std::max(max_ulp, bf16_ulp_dist(got[i], ref[i]));
    }
    CHECK(max_ulp == 0u, "2B RMSNormScaled (wmode=%d) expected 0 ULP, got %u", wmode, max_ulp);
    std::printf("  [PASS] 2B RMSNormScaled (wmode=%s): dispatches=2 (1 rmsnorm + 1 mul_scalar) max_abs=%.3e max_ulp=%u\n",
                wmode == 0 ? "scalar_unit" : "vector_128", max_abs, max_ulp);
  }

  // 2C. Decline + mid-op-fault tests for RMSNormGated and RMSNormScaled
  {
    constexpr uint32_t H = 4, D = 128;
    std::vector<uint16_t> vals(H * D, f32_to_bf16_rne(0.5f));
    std::vector<uint16_t> w_vals(D, f32_to_bf16_rne(1.0f));
    array x = make_bf16_array(Shape{1, 1, H, D}, vals);
    array gate = make_bf16_array(Shape{1, 1, H, D}, vals);
    array w = make_bf16_array(Shape{D}, w_vals);

    auto assert_declined = [&](const char* label, array& out) {
      ctx.reset_counts();
      const size_t allocs_before = ME().alloc_count;
      const bool ok = hook::try_eval_primitive(out, stream);
      CHECK(!ok, "2C %s must decline", label);
      CHECK(ctx.total_dispatches() == 0, "2C %s must record 0 dispatches", label);
      CHECK(out.data_shared_ptr() == nullptr, "2C %s must leave out untouched", label);
      CHECK(ME().alloc_count == allocs_before, "2C %s must allocate 0 buffers", label);
    };

    // Wrong dtype (float32)
    {
      array xf = make_f32_array(Shape{1, 1, H, D}, std::vector<float>(H * D, 1.0f));
      array wf = make_f32_array(Shape{D}, std::vector<float>(D, 1.0f));
      auto pg = std::make_shared<fast::RMSNormGated>(stream, dummy_fb, 1e-6f);
      array out_g(Shape{1, 1, H, D}, float32, pg, {xf, xf, wf});
      assert_declined("RMSNormGated float32", out_g);
      auto ps = std::make_shared<fast::RMSNormScaled>(stream, dummy_fb, 1e-6f, 0.5f);
      array out_s(Shape{1, 1, H, D}, float32, ps, {xf, wf});
      assert_declined("RMSNormScaled float32", out_s);
    }
    // Mismatched gate shape
    {
      array g_bad = make_bf16_array(Shape{1, 1, H, 64}, std::vector<uint16_t>(H * 64, 0x3f80));
      auto pg = std::make_shared<fast::RMSNormGated>(stream, dummy_fb, 1e-6f);
      array out_g(Shape{1, 1, H, D}, bfloat16, pg, {x, g_bad, w});
      assert_declined("RMSNormGated gate shape mismatch", out_g);
    }
    // Strided input x
    {
      array x_str(Shape{1, 1, H, D}, bfloat16, nullptr, {});
      x_str.set_data(allocator::malloc(H * 256 * 2), H * 256, Strides{H * 256, H * 256, 256, 1},
                     array::Flags{false, false, false}, 0);
      x_str.set_status(array::Status::available);
      auto pg = std::make_shared<fast::RMSNormGated>(stream, dummy_fb, 1e-6f);
      array out_g(Shape{1, 1, H, D}, bfloat16, pg, {x_str, gate, w});
      assert_declined("RMSNormGated strided x", out_g);
      auto ps = std::make_shared<fast::RMSNormScaled>(stream, dummy_fb, 1e-6f, 0.5f);
      array out_s(Shape{1, 1, H, D}, bfloat16, ps, {x_str, w});
      assert_declined("RMSNormScaled strided x", out_s);
    }
    // Unsupported dim / weight length mismatch & prefill num_rows > 64
    {
      array w_bad = make_bf16_array(Shape{64}, std::vector<uint16_t>(64, 0x3f80));
      auto pg = std::make_shared<fast::RMSNormGated>(stream, dummy_fb, 1e-6f);
      array out_g(Shape{1, 1, H, D}, bfloat16, pg, {x, gate, w_bad});
      assert_declined("RMSNormGated bad weight dim", out_g);
      auto ps = std::make_shared<fast::RMSNormScaled>(stream, dummy_fb, 1e-6f, 0.5f);
      array out_s(Shape{1, 1, H, D}, bfloat16, ps, {x, w_bad});
      assert_declined("RMSNormScaled bad weight dim", out_s);

      array x_pf = make_bf16_array(Shape{1, 8, 16, D}, std::vector<uint16_t>(8 * 16 * D, 0x3f80));
      array out_pf(Shape{1, 8, 16, D}, bfloat16, ps, {x_pf, w});
      assert_declined("RMSNormScaled prefill shape (rows=128)", out_pf);
    }
    // Mid-op partial failure (Step 1 rmsnorm ok, Step 2 elemwise fails)
    {
      ctx.reset_counts();
      ctx.force_elemwise_rc = 0;
      auto pg = std::make_shared<fast::RMSNormGated>(stream, dummy_fb, 1e-6f);
      array out_g(Shape{1, 1, H, D}, bfloat16, pg, {x, gate, w});
      bool threw = false;
      try {
        (void)hook::try_eval_primitive(out_g, stream);
      } catch (const std::runtime_error&) {
        threw = true;
      }
      CHECK(threw && hook::runtime().clear_faulted.load() && ctx.sync_calls == 1,
            "2C RMSNormGated mid-op partial failure faults & drains");
      hook::runtime().clear_faulted.store(false, std::memory_order_release);
      ctx.force_elemwise_rc = 1;
    }
    std::printf("  [PASS] 2C RMSNormGated & RMSNormScaled all 9 decline + mid-op-fault cases verified\n");
  }
}

void test_commit3_gdn_conv_and_delta(MlxAgxBridgeContext& ctx, const Stream& stream) {
  auto dummy_fb = [](std::vector<array>) -> std::vector<array> { std::abort(); };

  // Helper to wire multi-output sibling arrays identically to MLX graph construction.
  auto make_multi_out = [](std::vector<Shape> shapes, std::vector<Dtype> dtypes,
                           std::shared_ptr<Primitive> prim, std::vector<array> inputs) {
    std::vector<array> outs;
    outs.reserve(shapes.size());
    for (size_t i = 0; i < shapes.size(); ++i) {
      outs.emplace_back(std::move(shapes[i]), dtypes[i], prim, inputs);
    }
    for (size_t i = 0; i < outs.size(); ++i) {
      std::vector<array> sibs;
      for (size_t j = 0; j < outs.size(); ++j) {
        if (j != i) sibs.push_back(outs[j]);
      }
      outs[i].set_siblings(std::move(sibs), static_cast<uint16_t>(i));
    }
    return outs;
  };

  // 3A. GdnConvUpdate across 4 variants:
  //     (0) act=false, qk=0  (B=1) -> 4 dispatches (2 concat + 1 state_copy + 1 conv)
  //     (1) act=true,  qk=0  (B=1) -> 5 dispatches (+ 1 silu)
  //     (2) act=true,  qk=256, C=768 (B=1) -> 9 dispatches (+ 1 rmsnorm + 2 mul + 1 v_copy)
  //     (3) act=true,  qk=256, C=768 (B=2) -> 14 dispatches (2 concat + 1 state + 2 conv + 1 silu + 2*(1 rn + 2 mul + 1 v))
  struct ConvCase {
    const char* name;
    uint32_t B, K, C, qk_key_dim;
    bool activate;
    uint64_t expected_dispatches;
  };
  const ConvCase conv_cases[] = {
      {"B=1 act=0 qk=0", 1, 4, 512, 0, false, 4},
      {"B=1 act=1 qk=0", 1, 4, 512, 0, true, 5},
      {"B=1 act=1 qk=256 C=768", 1, 4, 768, 256, true, 9},
      {"B=2 act=1 qk=256 C=768", 2, 4, 768, 256, true, 14},
  };
  for (const auto& tc : conv_cases) {
    ctx.reset_counts();
    constexpr float eps = 1e-6f;
    const float sq = 1.0f / 128.0f;
    const float sk = 1.0f / std::sqrt(128.0f);
    std::vector<uint16_t> st_v(tc.B * (tc.K - 1) * tc.C);
    std::vector<uint16_t> x_v(tc.B * tc.C);
    std::vector<uint16_t> w_v(tc.C * tc.K);
    for (size_t i = 0; i < st_v.size(); ++i) st_v[i] = f32_to_bf16_rne(0.25f * std::sin(static_cast<float>(i) * 0.11f));
    for (size_t i = 0; i < x_v.size(); ++i) x_v[i] = f32_to_bf16_rne(0.35f * std::cos(static_cast<float>(i) * 0.13f + 0.3f));
    for (size_t i = 0; i < w_v.size(); ++i) w_v[i] = f32_to_bf16_rne(0.3f * std::sin(static_cast<float>(i) * 0.07f + 0.5f));

    array in_st = make_bf16_array(Shape{static_cast<int>(tc.B), static_cast<int>(tc.K - 1), static_cast<int>(tc.C)}, st_v);
    array in_x = make_bf16_array(Shape{static_cast<int>(tc.B), 1, static_cast<int>(tc.C)}, x_v);
    array in_w = make_bf16_array(Shape{static_cast<int>(tc.C), static_cast<int>(tc.K), 1}, w_v);
    auto prim = std::make_shared<fast::GdnConvUpdate>(
        stream, dummy_fb, tc.activate, static_cast<int>(tc.qk_key_dim), sq, sk, eps);
    auto outs = make_multi_out(
        {Shape{static_cast<int>(tc.B), 1, static_cast<int>(tc.C)},
         Shape{static_cast<int>(tc.B), static_cast<int>(tc.K - 1), static_cast<int>(tc.C)}},
        {bfloat16, bfloat16}, prim, {in_st, in_x, in_w});

    CHECK(hook::try_eval_primitive(outs[0], stream), "3A GdnConvUpdate (%s) accepted", tc.name);
    CHECK(ctx.total_dispatches() == tc.expected_dispatches && ctx.vk_handoffs == 0,
          "3A (%s) dispatches=%llu (expected %llu), handoffs=%llu",
          tc.name, (unsigned long long)ctx.total_dispatches(),
          (unsigned long long)tc.expected_dispatches, (unsigned long long)ctx.vk_handoffs);
    hook::synchronize_stream(stream);
    CHECK(MA().quarantined_count() == 0, "3A (%s) quarantine empty after sync", tc.name);

    std::vector<uint16_t> ref_out, ref_st;
    ref_gdn_conv_decode_bf16(
        st_v.data(), x_v.data(), w_v.data(), tc.B, tc.K, tc.C,
        tc.activate, tc.qk_key_dim, sq, sk, eps, ref_out, ref_st);
    const auto* got_out = static_cast<const uint16_t*>(
        static_cast<omarchy::VulkanBuffer*>(outs[0].buffer().ptr())->data);
    const auto* got_st = static_cast<const uint16_t*>(
        static_cast<omarchy::VulkanBuffer*>(outs[1].buffer().ptr())->data);
    uint32_t max_ulp = 0;
    float max_abs = 0.0f;
    for (size_t i = 0; i < ref_out.size(); ++i) {
      max_ulp = std::max(max_ulp, bf16_ulp_dist(got_out[i], ref_out[i]));
      max_abs = std::max(max_abs, std::fabs(bf16_to_f32(got_out[i]) - bf16_to_f32(ref_out[i])));
    }
    CHECK(max_ulp == 0u, "3A (%s) out expected 0 ULP, got %u", tc.name, max_ulp);
    CHECK(std::memcmp(got_st, ref_st.data(), ref_st.size() * sizeof(uint16_t)) == 0,
          "3A (%s) state_out bit-exact", tc.name);
    std::printf("  [PASS] 3A GdnConvUpdate (%s): dispatches=%llu max_abs=%.3e max_ulp=%u state_out=bit-exact\n",
                tc.name, (unsigned long long)ctx.total_dispatches(), max_abs, max_ulp);
  }

  // 3B. GdnConvDeltaUpdate: 8-input (no norm, 10 dispatches) & 10-input (with_norm, 12 dispatches, bf16 & f32 A_log)
  for (int variant = 0; variant < 3; ++variant) {
    const bool with_norm = (variant >= 1);
    const bool alog_f32 = (variant == 2);
    ctx.reset_counts();
    constexpr uint32_t Hk = 2, Hv = 4, D = 128, K = 4;
    constexpr uint32_t key_dim = Hk * D;
    constexpr uint32_t C = 2 * key_dim + Hv * D;
    constexpr float qk_eps = 1e-6f, norm_eps = 1e-6f;
    const float sq = 1.0f / 128.0f, sk = 1.0f / std::sqrt(128.0f);

    std::vector<uint16_t> st_v((K - 1) * C), qkv_v(C), cw_v(C * K);
    std::vector<uint16_t> a_v(Hv), b_v(Hv), al_bf16(Hv), dt_v(Hv), z_v(Hv * D), nw_v(D);
    std::vector<float> al_f32(Hv), h0_v(Hv * D * D);
    for (size_t i = 0; i < st_v.size(); ++i) st_v[i] = f32_to_bf16_rne(0.2f * std::sin(static_cast<float>(i) * 0.13f));
    for (size_t i = 0; i < qkv_v.size(); ++i) qkv_v[i] = f32_to_bf16_rne(0.3f * std::cos(static_cast<float>(i) * 0.17f + 0.2f));
    for (size_t i = 0; i < cw_v.size(); ++i) cw_v[i] = f32_to_bf16_rne(0.25f * std::sin(static_cast<float>(i) * 0.09f + 0.4f));
    for (uint32_t h = 0; h < Hv; ++h) {
      a_v[h] = f32_to_bf16_rne(-0.4f + 0.2f * static_cast<float>(h));
      b_v[h] = f32_to_bf16_rne(0.3f - 0.15f * static_cast<float>(h));
      al_f32[h] = -0.5f - 0.1f * static_cast<float>(h);
      al_bf16[h] = f32_to_bf16_rne(al_f32[h]);
      dt_v[h] = f32_to_bf16_rne(0.1f * static_cast<float>(h) - 0.15f);
    }
    for (size_t i = 0; i < h0_v.size(); ++i) h0_v[i] = 0.05f * std::sin(static_cast<float>(i) * 0.03f);
    for (size_t i = 0; i < z_v.size(); ++i) z_v[i] = f32_to_bf16_rne(0.9f * std::cos(static_cast<float>(i) * 0.11f));
    for (size_t i = 0; i < nw_v.size(); ++i) nw_v[i] = f32_to_bf16_rne(0.9f + 0.2f * std::sin(static_cast<float>(i) * 0.07f));

    array in_st = make_bf16_array(Shape{1, K - 1, C}, st_v);
    array in_qkv = make_bf16_array(Shape{1, 1, C}, qkv_v);
    array in_cw = make_bf16_array(Shape{C, K, 1}, cw_v);
    array in_a = make_bf16_array(Shape{1, 1, Hv}, a_v);
    array in_b = make_bf16_array(Shape{1, 1, Hv}, b_v);
    array in_al = alog_f32 ? make_f32_array(Shape{Hv}, al_f32) : make_bf16_array(Shape{Hv}, al_bf16);
    array in_dt = make_bf16_array(Shape{Hv}, dt_v);
    array in_h0 = make_f32_array(Shape{1, Hv, D, D}, h0_v);

    std::vector<array> ins = {in_st, in_qkv, in_cw, in_a, in_b, in_al, in_dt, in_h0};
    if (with_norm) {
      ins.push_back(make_bf16_array(Shape{1, 1, Hv, D}, z_v));
      ins.push_back(make_bf16_array(Shape{D}, nw_v));
    }
    auto prim = std::make_shared<fast::GdnConvDeltaUpdate>(
        stream, dummy_fb, static_cast<int>(key_dim), sq, sk, qk_eps, norm_eps);
    auto outs = make_multi_out(
        {Shape{1, 1, Hv, D}, Shape{1, Hv, D, D}, Shape{1, K - 1, C}},
        {bfloat16, float32, bfloat16}, prim, ins);

    CHECK(hook::try_eval_primitive(outs[0], stream), "3B GdnConvDeltaUpdate (var=%d) accepted", variant);
    const uint64_t exp_disp = with_norm ? 15u : 10u;
    CHECK(ctx.total_dispatches() == exp_disp && ctx.vk_handoffs == 0 &&
              ctx.concat_slices == 2 && ctx.copy_strided_calls == 1 &&
              ctx.conv_dw1d_calls == 1 && ctx.gdn_decode_calls == 1 &&
              ctx.rmsnorm_calls == (with_norm ? 2u : 1u) &&
              ctx.cast_calls == (with_norm ? 3u : 0u) &&
              ctx.elemwise_calls == (with_norm ? 4u : 3u),
          "3B (var=%d) exact dispatch breakdown (got total=%llu expected=%llu)",
          variant, (unsigned long long)ctx.total_dispatches(), (unsigned long long)exp_disp);
    // Check all 3 outputs are pinned + write_pending before sync, and cleared after sync.
    for (int oi = 0; oi < 3; ++oi) {
      auto* ovb = static_cast<omarchy::VulkanBuffer*>(outs[oi].buffer().ptr());
      CHECK(ovb->agx_pin_count > 0 && ovb->agx_write_pending.load() > 0,
            "3B output %d pinned & write_pending", oi);
    }
    hook::synchronize_stream(stream);
    CHECK(MA().quarantined_count() == 0, "3B all scratch buffers released from quarantine on sync");

    // Compute exact reference: ref_gdn_conv_decode_bf16 -> gated_delta_decode -> (optional ref_fast_norm_gated_bf16)
    std::vector<uint16_t> ref_qkv, ref_cso;
    ref_gdn_conv_decode_bf16(
        st_v.data(), qkv_v.data(), cw_v.data(), 1, K, C, true, key_dim, sq, sk, qk_eps, ref_qkv, ref_cso);
    std::vector<uint16_t> ref_y_raw(Hv * D);
    std::vector<float> ref_h(Hv * D * D);
    for (uint32_t h = 0; h < Hv; ++h) {
      const uint32_t kh = h / (Hv / Hk);
      const float beta = round_bf16(1.0f / (1.0f + std::exp(-bf16_to_f32(b_v[h]))));
      const float x = round_bf16(bf16_to_f32(a_v[h]) + bf16_to_f32(dt_v[h]));
      const float e = std::exp(-std::fabs(x));
      const float u = 1.0f + e;
      const float l1p = (u == 1.0f) ? e : std::log(u) * (e / (u - 1.0f));
      const float sp_raw = std::max(x, 0.0f) + l1p;
      const float al = alog_f32 ? al_f32[h] : bf16_to_f32(al_bf16[h]);
      const float sp = alog_f32 ? sp_raw : round_bf16(sp_raw);
      const float g = std::exp(-(std::exp(al) * sp));
      for (uint32_t r = 0; r < D; ++r) {
        const size_t ro = (static_cast<size_t>(h) * D + r) * D;
        float kv = 0.0f;
        for (uint32_t c = 0; c < D; ++c) {
          kv += h0_v[ro + c] * (bf16_to_f32(ref_qkv[key_dim + kh * D + c]) * g);
        }
        const float d = (bf16_to_f32(ref_qkv[2 * key_dim + h * D + r]) - kv) * beta;
        float o = 0.0f;
        for (uint32_t c = 0; c < D; ++c) {
          const float nw = h0_v[ro + c] * g + d * bf16_to_f32(ref_qkv[key_dim + kh * D + c]);
          ref_h[ro + c] = nw;
          o += nw * bf16_to_f32(ref_qkv[kh * D + c]);
        }
        ref_y_raw[h * D + r] = f32_to_bf16_rne(o);
      }
    }
    std::vector<uint16_t> ref_y = ref_y_raw;
    if (with_norm) {
      ref_fast_norm_gated_bf16(ref_y_raw.data(), z_v.data(), nw_v.data(), false, Hv, D, norm_eps, ref_y);
    }

    const auto* got_y = static_cast<const uint16_t*>(
        static_cast<omarchy::VulkanBuffer*>(outs[0].buffer().ptr())->data);
    const auto* got_h = static_cast<const float*>(
        static_cast<omarchy::VulkanBuffer*>(outs[1].buffer().ptr())->data);
    const auto* got_cso = static_cast<const uint16_t*>(
        static_cast<omarchy::VulkanBuffer*>(outs[2].buffer().ptr())->data);
    uint32_t max_ulp_y = 0;
    float max_abs_y = 0.0f, max_abs_h = 0.0f;
    for (size_t i = 0; i < ref_y.size(); ++i) {
      max_ulp_y = std::max(max_ulp_y, bf16_ulp_dist(got_y[i], ref_y[i]));
      max_abs_y = std::max(max_abs_y, std::fabs(bf16_to_f32(got_y[i]) - bf16_to_f32(ref_y[i])));
    }
    for (size_t i = 0; i < ref_h.size(); ++i) {
      max_abs_h = std::max(max_abs_h, std::fabs(got_h[i] - ref_h[i]));
    }
    CHECK(max_ulp_y == 0u, "3B (var=%d) y max_ulp=%u (expected 0)", variant, max_ulp_y);
    CHECK(max_abs_h < 1e-6f, "3B (var=%d) h_out max_abs=%g", variant, max_abs_h);
    CHECK(std::memcmp(got_cso, ref_cso.data(), ref_cso.size() * sizeof(uint16_t)) == 0,
          "3B (var=%d) conv_state_out bit-exact", variant);
    std::printf("  [PASS] 3B GdnConvDeltaUpdate (%s): dispatches=%llu y_max_abs=%.3e y_max_ulp=%u h_max_abs=%.3e cso=bit-exact\n",
                variant == 0 ? "8-in/bf16_alog" : (variant == 1 ? "10-in/bf16_alog" : "10-in/f32_alog"),
                (unsigned long long)ctx.total_dispatches(), max_abs_y, max_ulp_y, max_abs_h);
  }

  // 3C. Decline + mid-op-fault tests for GdnConvUpdate & GdnConvDeltaUpdate
  {
    constexpr uint32_t Hk = 2, Hv = 4, D = 128, K = 4, key_dim = Hk * D, C = 2 * key_dim + Hv * D;
    array in_st = make_bf16_array(Shape{1, K - 1, C}, std::vector<uint16_t>((K - 1) * C, 0x3c00));
    array in_qkv = make_bf16_array(Shape{1, 1, C}, std::vector<uint16_t>(C, 0x3c00));
    array in_cw = make_bf16_array(Shape{C, K, 1}, std::vector<uint16_t>(C * K, 0x3c00));
    array in_a = make_bf16_array(Shape{1, 1, Hv}, std::vector<uint16_t>(Hv, 0x3c00));
    array in_b = make_bf16_array(Shape{1, 1, Hv}, std::vector<uint16_t>(Hv, 0x3c00));
    array in_al = make_bf16_array(Shape{Hv}, std::vector<uint16_t>(Hv, 0x3c00));
    array in_dt = make_bf16_array(Shape{Hv}, std::vector<uint16_t>(Hv, 0x3c00));
    array in_h0 = make_f32_array(Shape{1, Hv, D, D}, std::vector<float>(Hv * D * D, 0.0f));

    auto assert_declined_multi = [&](const char* label, std::vector<array>& outs, bool check_zero_alloc = true) {
      ctx.reset_counts();
      const size_t allocs_before = ME().alloc_count;
      const bool ok = hook::try_eval_primitive(outs[0], stream);
      CHECK(!ok, "3C %s must decline", label);
      CHECK(ctx.total_dispatches() == 0, "3C %s must record 0 dispatches", label);
      for (size_t i = 0; i < outs.size(); ++i) {
        CHECK(outs[i].data_shared_ptr() == nullptr, "3C %s output %zu untouched", label, i);
      }
      if (check_zero_alloc) {
        CHECK(ME().alloc_count == allocs_before, "3C %s must allocate 0 buffers", label);
      }
    };

    // (i) Non-bf16 GdnConvUpdate
    {
      array sf = make_f32_array(Shape{1, K - 1, C}, std::vector<float>((K - 1) * C, 0.0f));
      array xf = make_f32_array(Shape{1, 1, C}, std::vector<float>(C, 0.0f));
      array wf = make_f32_array(Shape{C, K, 1}, std::vector<float>(C * K, 0.0f));
      auto p = std::make_shared<fast::GdnConvUpdate>(stream, dummy_fb, true);
      auto outs = make_multi_out({Shape{1, 1, C}, Shape{1, K - 1, C}}, {float32, float32}, p, {sf, xf, wf});
      assert_declined_multi("GdnConvUpdate f32", outs);
    }
    // (ii) T != 1
    {
      array x_t2 = make_bf16_array(Shape{1, 2, C}, std::vector<uint16_t>(2 * C, 0x3c00));
      auto p = std::make_shared<fast::GdnConvUpdate>(stream, dummy_fb, true);
      auto outs = make_multi_out({Shape{1, 2, C}, Shape{1, K - 1, C}}, {bfloat16, bfloat16}, p, {in_st, x_t2, in_cw});
      assert_declined_multi("GdnConvUpdate T=2", outs);
    }
    // (iii) Bad qk_key_dim % 128 != 0
    {
      auto p = std::make_shared<fast::GdnConvUpdate>(stream, dummy_fb, true, 100, 1.0f, 1.0f, 1e-6f);
      auto outs = make_multi_out({Shape{1, 1, C}, Shape{1, K - 1, C}}, {bfloat16, bfloat16}, p, {in_st, in_qkv, in_cw});
      assert_declined_multi("GdnConvUpdate qk_key_dim%128!=0", outs);
    }
    // (iv) Strided input
    {
      array x_str(Shape{1, 1, C}, bfloat16, nullptr, {});
      x_str.set_data(allocator::malloc(C * 4), C * 2, Strides{C * 2, C * 2, 2},
                     array::Flags{false, false, false}, 0);
      x_str.set_status(array::Status::available);
      auto p = std::make_shared<fast::GdnConvUpdate>(stream, dummy_fb, true);
      auto outs = make_multi_out({Shape{1, 1, C}, Shape{1, K - 1, C}}, {bfloat16, bfloat16}, p, {in_st, x_str, in_cw});
      assert_declined_multi("GdnConvUpdate strided x", outs);
    }
    // (v) ba_fold != nullptr on GdnConvDeltaUpdate
    {
      ME().force_ba_fold = true;
      auto p = std::make_shared<fast::GdnConvDeltaUpdate>(stream, dummy_fb, key_dim, 1.0f, 1.0f, 1e-6f, 1e-6f);
      auto outs = make_multi_out(
          {Shape{1, 1, Hv, D}, Shape{1, Hv, D, D}, Shape{1, K - 1, C}},
          {bfloat16, float32, bfloat16}, p, {in_st, in_qkv, in_cw, in_a, in_b, in_al, in_dt, in_h0});
      assert_declined_multi("GdnConvDeltaUpdate ba_fold!=nullptr", outs);
      ME().force_ba_fold = false;
    }
    // (vi) StreamOwner::Vulkan decline on Step 1 (try_eval_concat returns 0)
    {
      ctx.reset_counts();
      ctx.decline_concat = true;
      auto p = std::make_shared<fast::GdnConvDeltaUpdate>(stream, dummy_fb, key_dim, 1.0f, 1.0f, 1e-6f, 1e-6f);
      auto outs = make_multi_out(
          {Shape{1, 1, Hv, D}, Shape{1, Hv, D, D}, Shape{1, K - 1, C}},
          {bfloat16, float32, bfloat16}, p, {in_st, in_qkv, in_cw, in_a, in_b, in_al, in_dt, in_h0});
      const bool ok = hook::try_eval_primitive(outs[0], stream);
      CHECK(!ok && ctx.total_dispatches() == 0 && outs[0].data_shared_ptr() == nullptr &&
                outs[1].data_shared_ptr() == nullptr && outs[2].data_shared_ptr() == nullptr,
            "3C GdnConvDeltaUpdate Step-1 concat decline leaves all 3 outputs untouched");
      ctx.decline_concat = false;
    }
    // (vii) Mid-op partial failure (Step 1 concat succeeds, gdn_decode fails -> fault + drain)
    {
      ctx.reset_counts();
      ctx.force_gdn_rc = 0;
      auto p = std::make_shared<fast::GdnConvDeltaUpdate>(stream, dummy_fb, key_dim, 1.0f, 1.0f, 1e-6f, 1e-6f);
      auto outs = make_multi_out(
          {Shape{1, 1, Hv, D}, Shape{1, Hv, D, D}, Shape{1, K - 1, C}},
          {bfloat16, float32, bfloat16}, p, {in_st, in_qkv, in_cw, in_a, in_b, in_al, in_dt, in_h0});
      bool threw = false;
      try {
        (void)hook::try_eval_primitive(outs[0], stream);
      } catch (const std::runtime_error&) {
        threw = true;
      }
      CHECK(threw && hook::runtime().clear_faulted.load() && ctx.sync_calls == 1,
            "3C GdnConvDeltaUpdate mid-op failure faults & drains");
      hook::runtime().clear_faulted.store(false, std::memory_order_release);
      ctx.force_gdn_rc = 1;
    }
    std::printf("  [PASS] 3C GdnConvUpdate & GdnConvDeltaUpdate all 7 decline + mid-op-fault cases verified\n");
  }
}

void test_commit4_exact_model_shapes_and_kill_switches(MlxAgxBridgeContext& ctx, const Stream& stream) {
  std::printf("=== Commit 4: exact patched mlx-lm 0.31.3 shapes (Qwen3-4B & Qwen3.6-35B) + per-hook kill switches ===\n");
  auto dummy_fb = [](std::vector<array> ins) { return ins; };
  auto make_multi_out = [](std::vector<Shape> shapes, std::vector<Dtype> dtypes,
                           std::shared_ptr<Primitive> prim, std::vector<array> inputs) {
    std::vector<array> outs;
    outs.reserve(shapes.size());
    for (size_t i = 0; i < shapes.size(); ++i) {
      outs.emplace_back(std::move(shapes[i]), dtypes[i], prim, inputs);
    }
    for (size_t i = 0; i < outs.size(); ++i) {
      std::vector<array> sibs;
      for (size_t j = 0; j < outs.size(); ++j) {
        if (j != i) sibs.push_back(outs[j]);
      }
      outs[i].set_siblings(std::move(sibs), static_cast<uint16_t>(i));
    }
    return outs;
  };
  auto check_bf16_close = [](const array& arr, const std::vector<uint16_t>& ref, uint32_t max_ulp_lim,
                             uint32_t& out_ulp, float& out_abs) {
    const auto* got = static_cast<const uint16_t*>(
        static_cast<const omarchy::VulkanBuffer*>(arr.buffer().ptr())->data);
    out_ulp = 0;
    out_abs = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
      out_ulp = std::max(out_ulp, bf16_ulp_dist(got[i], ref[i]));
      out_abs = std::max(out_abs, std::fabs(bf16_to_f32(got[i]) - bf16_to_f32(ref[i])));
    }
    return out_ulp <= max_ulp_lim;
  };

  // 4A. Qwen3-4B exact RoPE(has_norm=true): Q [1, 32, 1, 128] & K [1, 8, 1, 128], dims=128, base=1e6.
  for (int heads : {32, 8}) {
    const int D = 128, dims = 128;
    const float eps = 1e-6f, base = 1e6f, scale = 1.0f;
    const int32_t offset = 1024;
    std::vector<uint16_t> x_u16(static_cast<size_t>(heads) * D);
    std::vector<uint16_t> w_u16(D);
    for (size_t i = 0; i < x_u16.size(); ++i) x_u16[i] = f32_to_bf16_rne(0.25f * std::sin(0.03f * i + heads));
    for (int d = 0; d < D; ++d) w_u16[d] = f32_to_bf16_rne(0.9f + 0.15f * std::cos(0.07f * d));

    array x = make_bf16_array(Shape{1, heads, 1, D}, x_u16);
    array w = make_bf16_array(Shape{D}, w_u16);
    array off = make_i32_scalar(offset);

    ctx.reset_counts();
    auto p = std::make_shared<fast::RoPE>(stream, dummy_fb, dims, false, base, scale, true, true, eps);
    array out(Shape{1, heads, 1, D}, bfloat16, p, std::vector<array>{x, off, w});
    CHECK(hook::try_eval_primitive(out, stream), "4A Qwen3-4B RoPE(has_norm) handled");
    CHECK(ctx.total_dispatches() == 2 && ctx.rmsnorm_calls == 1 && ctx.rope_calls == 1 &&
              ctx.vk_handoffs == 0,
          "4A Qwen3-4B RoPE(has_norm) exact 2 dispatches, 0 handoffs");
    hook::synchronize_stream(stream);
    std::vector<uint16_t> ref;
    ref_fast_rope_norm_bf16(x_u16.data(), D, w_u16.data(), false, heads, 1, D, dims, offset, false, base, scale, eps, ref);
    uint32_t max_ulp = 0;
    float max_abs = 0.0f;
    CHECK(check_bf16_close(out, ref, 1u, max_ulp, max_abs),
          "4A Qwen3-4B RoPE(has_norm) <= 1 ULP vs Vulkan ref (got ulp=%u abs=%.3e)",
          max_ulp, max_abs);

    // Kill switch MLX_AGX_NO_FUSED_ROPE=1 must decline RoPE(has_norm=true) cleanly.
    setenv("MLX_AGX_NO_FUSED_ROPE", "1", 1);
    ctx.reset_counts();
    array out_off(Shape{1, heads, 1, D}, bfloat16, p, std::vector<array>{x, off, w});
    CHECK(!hook::try_eval_primitive(out_off, stream) && ctx.total_dispatches() == 0 &&
              out_off.data_shared_ptr() == nullptr,
          "4A MLX_AGX_NO_FUSED_ROPE=1 declines RoPE(has_norm=true)");
    // Plain RoPE(has_norm=false) must STILL run when MLX_AGX_NO_FUSED_ROPE=1.
    auto p_plain = std::make_shared<fast::RoPE>(stream, dummy_fb, dims, false, base, scale, true, false, 0.0f);
    array out_plain(Shape{1, heads, 1, D}, bfloat16, p_plain, std::vector<array>{x, off});
    CHECK(hook::try_eval_primitive(out_plain, stream) && ctx.rope_calls == 1,
          "4A MLX_AGX_NO_FUSED_ROPE=1 leaves plain RoPE enabled");
    hook::synchronize_stream(stream);
    unsetenv("MLX_AGX_NO_FUSED_ROPE");
    std::printf("  [PASS] 4A Qwen3-4B exact RoPE(has_norm=true) [1,%d,1,128] max_ulp=%u max_abs=%.3e + MLX_AGX_NO_FUSED_ROPE=1\n",
                heads, max_ulp, max_abs);
  }

  // 4B. Qwen3.6-35B exact RoPE(has_norm=true): 2D-strided Q [1, 16, 1, 256] (row_stride=512) & K [1, 2, 1, 256], dims=64, base=1e7.
  {
    const int Hq = 16, D = 256, row_stride = 512, dims = 64;
    const float eps = 1e-6f, base = 1e7f, scale = 1.0f;
    const int32_t offset = 4096;
    std::vector<uint16_t> base_u16(static_cast<size_t>(Hq) * row_stride);
    std::vector<uint16_t> w_u16(D);
    for (size_t i = 0; i < base_u16.size(); ++i) base_u16[i] = f32_to_bf16_rne(0.3f * std::cos(0.017f * i));
    for (int d = 0; d < D; ++d) w_u16[d] = f32_to_bf16_rne(1.05f + 0.1f * std::sin(0.05f * d));
    array q_strided(Shape{1, Hq, 1, D}, bfloat16, nullptr, {});
    auto q_buf = allocator::malloc(base_u16.size() * sizeof(uint16_t));
    std::memcpy(static_cast<omarchy::VulkanBuffer*>(q_buf.ptr())->data,
                base_u16.data(), base_u16.size() * sizeof(uint16_t));
    q_strided.set_data(q_buf, base_u16.size(),
                       Strides{Hq * row_stride, row_stride, Hq * row_stride, 1},
                       array::Flags{false, false, false}, 0);
    q_strided.set_status(array::Status::available);
    array w = make_bf16_array(Shape{D}, w_u16);
    array off = make_i32_scalar(offset);

    ctx.reset_counts();
    auto p = std::make_shared<fast::RoPE>(stream, dummy_fb, dims, false, base, scale, true, true, eps);
    array out_q(Shape{1, Hq, 1, D}, bfloat16, p, std::vector<array>{q_strided, off, w});
    CHECK(hook::try_eval_primitive(out_q, stream), "4B Qwen3.6 Q 2D-strided RoPE(has_norm) handled");
    CHECK(ctx.total_dispatches() == 2 && ctx.rmsnorm_calls == 1 && ctx.rope_calls == 1 &&
              ctx.vk_handoffs == 0,
          "4B Qwen3.6 Q RoPE(has_norm) exact 2 dispatches");
    hook::synchronize_stream(stream);
    std::vector<uint16_t> ref_q;
    ref_fast_rope_norm_bf16(base_u16.data(), row_stride, w_u16.data(), false, Hq, 1, D, dims, offset, false, base, scale, eps, ref_q);
    uint32_t max_ulp_q = 0;
    float max_abs_q = 0.0f;
    CHECK(check_bf16_close(out_q, ref_q, 1u, max_ulp_q, max_abs_q),
          "4B Qwen3.6 Q 2D-strided RoPE(has_norm) <= 1 ULP vs Vulkan ref (got ulp=%u abs=%.3e)",
          max_ulp_q, max_abs_q);

    const int Hk = 2;
    std::vector<uint16_t> k_u16(static_cast<size_t>(Hk) * D);
    for (size_t i = 0; i < k_u16.size(); ++i) k_u16[i] = f32_to_bf16_rne(0.2f * std::sin(0.05f * i));
    array k_arr = make_bf16_array(Shape{1, Hk, 1, D}, k_u16);
    ctx.reset_counts();
    array out_k(Shape{1, Hk, 1, D}, bfloat16, p, std::vector<array>{k_arr, off, w});
    CHECK(hook::try_eval_primitive(out_k, stream) && ctx.total_dispatches() == 2,
          "4B Qwen3.6 K RoPE(has_norm) handled in 2 dispatches");
    hook::synchronize_stream(stream);
    std::vector<uint16_t> ref_k;
    ref_fast_rope_norm_bf16(k_u16.data(), D, w_u16.data(), false, Hk, 1, D, dims, offset, false, base, scale, eps, ref_k);
    uint32_t max_ulp_k = 0;
    float max_abs_k = 0.0f;
    CHECK(check_bf16_close(out_k, ref_k, 1u, max_ulp_k, max_abs_k),
          "4B Qwen3.6 K RoPE(has_norm) <= 1 ULP vs Vulkan ref (got ulp=%u abs=%.3e)",
          max_ulp_k, max_abs_k);
    std::printf("  [PASS] 4B Qwen3.6-35B exact RoPE(has_norm=true) Q[1,16,1,256](stride=512) ulp=%u abs=%.3e & K[1,2,1,256] ulp=%u abs=%.3e\n",
                max_ulp_q, max_abs_q, max_ulp_k, max_abs_k);
  }

  // 4C. Qwen3.6-35B exact full-size GdnConvDeltaUpdate: C=8192, K=4, key_dim=2048 (Hk=16, Hv=32, D=128), f32 A_log + f32 h0 + with_norm.
  {
    const uint32_t K = 4, Hk = 16, Hv = 32, D = 128;
    const uint32_t key_dim = Hk * D;        // 2048
    const uint32_t val_dim = Hv * D;        // 4096
    const uint32_t C = 2 * key_dim + val_dim; // 8192
    const float inv_s = 1.0f / std::sqrt(static_cast<float>(D));
    const float scale_q = inv_s * inv_s, scale_k = inv_s, qk_eps = 1e-6f, norm_eps = 1e-6f;

    std::vector<uint16_t> st_u16(static_cast<size_t>(K - 1) * C);
    std::vector<uint16_t> qkv_u16(C);
    std::vector<uint16_t> cw_u16(static_cast<size_t>(C) * K);
    std::vector<uint16_t> a_u16(Hv), b_u16(Hv), dt_u16(Hv), z_u16(static_cast<size_t>(Hv) * D), nw_u16(D);
    std::vector<float> al_f32(Hv);
    std::vector<float> h0_f32(static_cast<size_t>(Hv) * D * D);
    for (size_t i = 0; i < st_u16.size(); ++i) st_u16[i] = f32_to_bf16_rne(0.15f * std::sin(0.009f * i));
    for (size_t i = 0; i < qkv_u16.size(); ++i) qkv_u16[i] = f32_to_bf16_rne(0.2f * std::cos(0.011f * i));
    for (size_t i = 0; i < cw_u16.size(); ++i) cw_u16[i] = f32_to_bf16_rne(0.25f * std::sin(0.013f * i + 0.3f));
    for (uint32_t i = 0; i < Hv; ++i) {
      a_u16[i] = f32_to_bf16_rne(-0.3f + 0.02f * i);
      b_u16[i] = f32_to_bf16_rne(0.1f * std::cos(0.2f * i));
      al_f32[i] = -1.5f + 0.05f * i;
      dt_u16[i] = f32_to_bf16_rne(0.5f + 0.01f * i);
    }
    for (size_t i = 0; i < h0_f32.size(); ++i) h0_f32[i] = 0.05f * std::sin(0.0017f * i);
    for (size_t i = 0; i < z_u16.size(); ++i) z_u16[i] = f32_to_bf16_rne(0.4f * std::cos(0.019f * i));
    for (uint32_t d = 0; d < D; ++d) nw_u16[d] = f32_to_bf16_rne(0.95f + 0.05f * std::sin(0.1f * d));

    array in_st = make_bf16_array(Shape{1, static_cast<int>(K - 1), static_cast<int>(C)}, st_u16);
    array in_qkv = make_bf16_array(Shape{1, 1, static_cast<int>(C)}, qkv_u16);
    array in_cw = make_bf16_array(Shape{static_cast<int>(C), static_cast<int>(K), 1}, cw_u16);
    array in_a = make_bf16_array(Shape{1, 1, static_cast<int>(Hv)}, a_u16);
    array in_b = make_bf16_array(Shape{1, 1, static_cast<int>(Hv)}, b_u16);
    array in_al = make_f32_array(Shape{static_cast<int>(Hv)}, al_f32);
    array in_dt = make_bf16_array(Shape{static_cast<int>(Hv)}, dt_u16);
    array in_h0 = make_f32_array(Shape{1, static_cast<int>(Hv), static_cast<int>(D), static_cast<int>(D)}, h0_f32);
    array in_z = make_bf16_array(Shape{1, 1, static_cast<int>(Hv), static_cast<int>(D)}, z_u16);
    array in_nw = make_bf16_array(Shape{static_cast<int>(D)}, nw_u16);

    ctx.reset_counts();
    auto p = std::make_shared<fast::GdnConvDeltaUpdate>(
        stream, dummy_fb, static_cast<int>(key_dim), scale_q, scale_k, qk_eps, norm_eps);
    auto outs = make_multi_out(
        {Shape{1, 1, static_cast<int>(Hv), static_cast<int>(D)},
         Shape{1, static_cast<int>(Hv), static_cast<int>(D), static_cast<int>(D)},
         Shape{1, static_cast<int>(K - 1), static_cast<int>(C)}},
        {bfloat16, float32, bfloat16},
        p,
        {in_st, in_qkv, in_cw, in_a, in_b, in_al, in_dt, in_h0, in_z, in_nw});
    CHECK(hook::try_eval_primitive(outs[0], stream), "4C Qwen3.6 full-size GdnConvDeltaUpdate(10-in) handled");
    CHECK(ctx.total_dispatches() == 15 && ctx.cast_calls == 3 && ctx.vk_handoffs == 0,
          "4C Qwen3.6 full-size GdnConvDeltaUpdate exact 15 dispatches (3 casts + FP32 _precise_swiglu), 0 handoffs");
    hook::synchronize_stream(stream);

    std::vector<uint16_t> ref_qkv, ref_cso;
    ref_gdn_conv_decode_bf16(
        st_u16.data(), qkv_u16.data(), cw_u16.data(), 1, K, C, true, key_dim,
        scale_q, scale_k, qk_eps, ref_qkv, ref_cso);
    std::vector<uint16_t> ref_y_raw(Hv * D);
    std::vector<float> ref_h(Hv * D * D);
    for (uint32_t h = 0; h < Hv; ++h) {
      const uint32_t kh = h / (Hv / Hk);
      const float beta = round_bf16(1.0f / (1.0f + std::exp(-bf16_to_f32(b_u16[h]))));
      const float xv = round_bf16(bf16_to_f32(a_u16[h]) + bf16_to_f32(dt_u16[h]));
      const float e = std::exp(-std::fabs(xv));
      const float u = 1.0f + e;
      const float l1p = (u == 1.0f) ? e : std::log(u) * (e / (u - 1.0f));
      const float sp = std::max(xv, 0.0f) + l1p;
      const float g = std::exp(-(std::exp(al_f32[h]) * sp));
      for (uint32_t r = 0; r < D; ++r) {
        const size_t ro = (static_cast<size_t>(h) * D + r) * D;
        float kv = 0.0f;
        for (uint32_t c = 0; c < D; ++c) {
          kv += h0_f32[ro + c] * (bf16_to_f32(ref_qkv[key_dim + kh * D + c]) * g);
        }
        const float d = (bf16_to_f32(ref_qkv[2 * key_dim + h * D + r]) - kv) * beta;
        float o = 0.0f;
        for (uint32_t c = 0; c < D; ++c) {
          const float nw = h0_f32[ro + c] * g + d * bf16_to_f32(ref_qkv[key_dim + kh * D + c]);
          ref_h[ro + c] = nw;
          o += nw * bf16_to_f32(ref_qkv[kh * D + c]);
        }
        ref_y_raw[h * D + r] = f32_to_bf16_rne(o);
      }
    }
    std::vector<uint16_t> ref_y;
    ref_fast_norm_gated_bf16(ref_y_raw.data(), z_u16.data(), nw_u16.data(), false, Hv, D, norm_eps, ref_y);
    uint32_t y_ulp = 0, cs_ulp = 0;
    float y_abs = 0.0f, cs_abs = 0.0f;
    CHECK(check_bf16_close(outs[0], ref_y, 0u, y_ulp, y_abs),
          "4C Qwen3.6 GdnConvDeltaUpdate FP32 _precise_swiglu y == 0 ULP (got ulp=%u abs=%.3e)",
          y_ulp, y_abs);
    CHECK(check_bf16_close(outs[2], ref_cso, 0u, cs_ulp, cs_abs), "4C Qwen3.6 GdnConvDeltaUpdate conv_state bit-exact");
    const auto* got_h = static_cast<const float*>(
        static_cast<const omarchy::VulkanBuffer*>(outs[1].buffer().ptr())->data);
    float h_max = 0.0f;
    for (size_t i = 0; i < ref_h.size(); ++i) h_max = std::max(h_max, std::fabs(got_h[i] - ref_h[i]));
    CHECK(h_max < 1e-5f, "4C Qwen3.6 GdnConvDeltaUpdate h_out matches Vulkan ref");

    // Kill switch MLX_AGX_NO_GDN_CONV_DELTA=1 must decline cleanly.
    setenv("MLX_AGX_NO_GDN_CONV_DELTA", "1", 1);
    ctx.reset_counts();
    auto outs_off = make_multi_out(
        {Shape{1, 1, static_cast<int>(Hv), static_cast<int>(D)},
         Shape{1, static_cast<int>(Hv), static_cast<int>(D), static_cast<int>(D)},
         Shape{1, static_cast<int>(K - 1), static_cast<int>(C)}},
        {bfloat16, float32, bfloat16},
        p,
        {in_st, in_qkv, in_cw, in_a, in_b, in_al, in_dt, in_h0, in_z, in_nw});
    CHECK(!hook::try_eval_primitive(outs_off[0], stream) && ctx.total_dispatches() == 0 &&
              outs_off[0].data_shared_ptr() == nullptr &&
              outs_off[1].data_shared_ptr() == nullptr &&
              outs_off[2].data_shared_ptr() == nullptr,
          "4C MLX_AGX_NO_GDN_CONV_DELTA=1 declines cleanly");
    unsetenv("MLX_AGX_NO_GDN_CONV_DELTA");
    std::printf("  [PASS] 4C Qwen3.6-35B full-size GdnConvDeltaUpdate (C=8192,Hk=16,Hv=32,10-in): y_ulp=%u h_max=%.2e cs_ulp=%u + kill switch\n",
                y_ulp, h_max, cs_ulp);
  }

  // 4D. Kill switches for GdnConvUpdate, RMSNormGated, RMSNormScaled.
  {
    const int D = 128, R = 16;
    array x = make_bf16_array(Shape{1, 1, R, D}, std::vector<uint16_t>(R * D, f32_to_bf16_rne(0.5f)));
    array g = make_bf16_array(Shape{1, 1, R, D}, std::vector<uint16_t>(R * D, f32_to_bf16_rne(0.25f)));
    array w = make_bf16_array(Shape{D}, std::vector<uint16_t>(D, f32_to_bf16_rne(1.0f)));

    setenv("MLX_AGX_NO_RMSNORM_GATED", "1", 1);
    ctx.reset_counts();
    auto pg = std::make_shared<fast::RMSNormGated>(stream, dummy_fb, 1e-6f);
    array og(Shape{1, 1, R, D}, bfloat16, pg, std::vector<array>{x, g, w});
    CHECK(!hook::try_eval_primitive(og, stream) && ctx.total_dispatches() == 0 &&
              og.data_shared_ptr() == nullptr,
          "4D MLX_AGX_NO_RMSNORM_GATED=1 declines cleanly");
    unsetenv("MLX_AGX_NO_RMSNORM_GATED");

    setenv("MLX_AGX_NO_RMSNORM_SCALED", "1", 1);
    ctx.reset_counts();
    auto ps = std::make_shared<fast::RMSNormScaled>(stream, dummy_fb, 1e-6f, 0.125f);
    array os(Shape{1, 1, R, D}, bfloat16, ps, std::vector<array>{x, w});
    CHECK(!hook::try_eval_primitive(os, stream) && ctx.total_dispatches() == 0 &&
              os.data_shared_ptr() == nullptr,
          "4D MLX_AGX_NO_RMSNORM_SCALED=1 declines cleanly");
    unsetenv("MLX_AGX_NO_RMSNORM_SCALED");

    setenv("MLX_AGX_NO_GDN_CONV", "1", 1);
    ctx.reset_counts();
    const int C = 512, K = 4;
    array in_st = make_bf16_array(Shape{1, K - 1, C}, std::vector<uint16_t>((K - 1) * C, f32_to_bf16_rne(0.1f)));
    array in_qkv = make_bf16_array(Shape{1, 1, C}, std::vector<uint16_t>(C, f32_to_bf16_rne(0.2f)));
    array in_cw = make_bf16_array(Shape{C, K, 1}, std::vector<uint16_t>(C * K, f32_to_bf16_rne(0.3f)));
    auto pc = std::make_shared<fast::GdnConvUpdate>(stream, dummy_fb, true, 0, 1.0f, 1.0f, 1e-6f);
    auto oc = make_multi_out({Shape{1, 1, C}, Shape{1, K - 1, C}}, {bfloat16, bfloat16}, pc,
                             {in_st, in_qkv, in_cw});
    CHECK(!hook::try_eval_primitive(oc[0], stream) && ctx.total_dispatches() == 0 &&
              oc[0].data_shared_ptr() == nullptr && oc[1].data_shared_ptr() == nullptr,
          "4D MLX_AGX_NO_GDN_CONV=1 declines cleanly");
    unsetenv("MLX_AGX_NO_GDN_CONV");
    std::printf("  [PASS] 4D Kill switches MLX_AGX_NO_RMSNORM_GATED, MLX_AGX_NO_RMSNORM_SCALED, MLX_AGX_NO_GDN_CONV verified\n");
  }
}

array make_bf16_offset_array(
    const Shape& shape,
    const std::vector<uint16_t>& vals,
    size_t byte_offset) {
  const size_t total_bytes = byte_offset + vals.size() * sizeof(uint16_t) + 64u;
  auto buf = allocator::malloc(total_bytes);
  auto* raw = static_cast<uint8_t*>(static_cast<omarchy::VulkanBuffer*>(buf.ptr())->data);
  // Poison prefix & suffix with a large finite value so an ignored offset fails immediately.
  const uint16_t poison = f32_to_bf16_rne(99.0f);
  for (size_t off = 0; off + sizeof(uint16_t) <= total_bytes; off += sizeof(uint16_t)) {
    std::memcpy(raw + off, &poison, sizeof(uint16_t));
  }
  std::memcpy(raw + byte_offset, vals.data(), vals.size() * sizeof(uint16_t));
  array a(shape, bfloat16, nullptr, {});
  Strides strides(shape.size());
  int64_t st = 1;
  for (int i = static_cast<int>(shape.size()) - 1; i >= 0; --i) {
    strides[i] = st;
    st *= shape[i];
  }
  a.set_data(buf, vals.size(), std::move(strides),
             array::Flags{true, true, shape.size() <= 1},
             static_cast<int64_t>(byte_offset));
  a.set_status(array::Status::available);
  return a;
}

void test_commit5_hardening(MlxAgxBridgeContext& ctx, const Stream& stream) {
  std::printf("=== Commit 5: hardening regression suite (H1/M2 FD headroom, 5B offsets, 5C sibling/mid-op faults, 5D L1 overflows) ===\n");
  auto dummy_fb = [](std::vector<array> ins) { return ins; };
  auto make_multi_out = [](std::vector<Shape> shapes, std::vector<Dtype> dtypes,
                           std::shared_ptr<Primitive> prim, std::vector<array> inputs) {
    std::vector<array> outs;
    outs.reserve(shapes.size());
    for (size_t i = 0; i < shapes.size(); ++i) {
      outs.emplace_back(std::move(shapes[i]), dtypes[i], prim, inputs);
    }
    for (size_t i = 0; i < outs.size(); ++i) {
      std::vector<array> sibs;
      for (size_t j = 0; j < outs.size(); ++j) {
        if (j != i) sibs.push_back(outs[j]);
      }
      outs[i].set_siblings(std::move(sibs), static_cast<uint16_t>(i));
    }
    return outs;
  };

  // 5A (H1 + M2): Tight DMA-BUF FD budget -> check_new_export(cur) passes for 1 buffer,
  // while check_new_exports(cur, need_exports) fails -> ALL 5 multi-dispatch hooks decline
  // cleanly (returns false, 0 dispatches, 0 fault latched, outputs untouched, and GdnConv*
  // churns 0 scratch allocations), and a subsequent normal op succeeds once headroom is restored.
  {
    // Direct unit check on DmabufFdBudget::check_new_exports overflow & count==0/1 semantics.
    hook::DmabufFdBudget unit_budget;
    auto d0 = unit_budget.check_new_exports(0u, 0u);
    CHECK(d0.allowed, "5A check_new_exports(0, 0) allowed");
    auto d1 = unit_budget.check_new_exports(0u, 1u);
    CHECK(d1.allowed, "5A check_new_exports(0, 1) allowed");
    auto dovf = unit_budget.check_new_exports(0u, std::numeric_limits<size_t>::max());
    CHECK(!dovf.allowed && dovf.open_fds_est == std::numeric_limits<size_t>::max(),
          "5A check_new_exports(0, SIZE_MAX) overflow-safe decline");

    struct rlimit orig_rl {};
    CHECK(::getrlimit(RLIMIT_NOFILE, &orig_rl) == 0, "5A getrlimit(RLIMIT_NOFILE)");
    std::vector<int> fill_fds;
    auto restore_env = [&]() {
      for (int fd : fill_fds) {
        ::close(fd);
      }
      fill_fds.clear();
      {
        std::lock_guard<std::mutex> lk(ME().mu);
        ME().exported_dmabufs = 0;
      }
      (void)::setrlimit(RLIMIT_NOFILE, &orig_rl);
    };

    try {
      // Pre-build inputs BEFORE tightening FD cap.
      constexpr uint32_t Hk = 2, Hv = 4, D = 128, K = 4;
      constexpr uint32_t key_dim = Hk * D;
      constexpr uint32_t C = 2 * key_dim + Hv * D;
      array x_rn = make_bf16_array(Shape{1, 1, Hv, D}, std::vector<uint16_t>(Hv * D, f32_to_bf16_rne(0.4f)));
      array g_rn = make_bf16_array(Shape{1, 1, Hv, D}, std::vector<uint16_t>(Hv * D, f32_to_bf16_rne(0.7f)));
      array w_rn = make_bf16_array(Shape{D}, std::vector<uint16_t>(D, f32_to_bf16_rne(1.0f)));
      array x_rp = make_bf16_array(Shape{1, Hv, 1, D}, std::vector<uint16_t>(Hv * D, f32_to_bf16_rne(0.3f)));
      array off_rp = make_i32_scalar(17);
      array in_st = make_bf16_array(Shape{1, K - 1, C}, std::vector<uint16_t>((K - 1) * C, f32_to_bf16_rne(0.2f)));
      array in_qkv = make_bf16_array(Shape{1, 1, C}, std::vector<uint16_t>(C, f32_to_bf16_rne(0.3f)));
      array in_cw = make_bf16_array(Shape{C, K, 1}, std::vector<uint16_t>(C * K, f32_to_bf16_rne(0.25f)));
      array in_a = make_bf16_array(Shape{1, 1, Hv}, std::vector<uint16_t>(Hv, f32_to_bf16_rne(-0.2f)));
      array in_b = make_bf16_array(Shape{1, 1, Hv}, std::vector<uint16_t>(Hv, f32_to_bf16_rne(0.2f)));
      array in_al = make_bf16_array(Shape{Hv}, std::vector<uint16_t>(Hv, f32_to_bf16_rne(-0.5f)));
      array in_dt = make_bf16_array(Shape{Hv}, std::vector<uint16_t>(Hv, f32_to_bf16_rne(0.1f)));
      array in_h0 = make_f32_array(Shape{1, Hv, D, D}, std::vector<float>(Hv * D * D, 0.05f));

      struct rlimit low_rl{1024u, orig_rl.rlim_max};
      CHECK(::setrlimit(RLIMIT_NOFILE, &low_rl) == 0, "5A setrlimit soft=1024");

      // Fill open FDs until EXACTLY 1 new export fits (open_fds_est == cap - 1),
      // so check_new_export(cur) passes while check_new_exports(cur, >=2) fails!
      auto& rt = hook::runtime();
      while (true) {
        const size_t cur_exp = omarchy::allocator().exported_dmabuf_count();
        const auto dec = rt.fd_budget.check_new_export(cur_exp);
        if (!dec.allowed || dec.open_fds_est + 1u >= dec.cap) {
          break;
        }
        const int efd = ::eventfd(0, EFD_CLOEXEC);
        CHECK(efd >= 0, "5A open fill eventfd");
        fill_fds.push_back(efd);
        {
          std::lock_guard<std::mutex> lk(ME().mu);
          ME().exported_dmabufs = fill_fds.size();
        }
        rt.fd_budget.observe_returned_fd(efd);
      }
      const size_t tight_exp = omarchy::allocator().exported_dmabuf_count();
      const auto d_single = rt.fd_budget.check_new_export(tight_exp);
      const auto d_multi = rt.fd_budget.check_new_exports(tight_exp, 2u);
      CHECK(d_single.allowed && !d_multi.allowed,
            "5A tight FD cap verified: 1 export allowed (%zu < %zu), >=2 exports declined",
            d_single.open_fds_est, d_single.cap);

      // (1) RoPE(has_norm=true)
      {
        ctx.reset_counts();
        auto p = std::make_shared<fast::RoPE>(stream, dummy_fb, 128, false, 1e6f, 1.0f, true, true, 1e-6f);
        array out(Shape{1, Hv, 1, D}, bfloat16, p, {x_rp, off_rp, w_rn});
        CHECK(!hook::try_eval_primitive(out, stream) && ctx.total_dispatches() == 0 &&
                  !rt.clear_faulted.load() && out.data_shared_ptr() == nullptr,
              "5A RoPE(has_norm=true) declines cleanly under tight FD cap");
      }
      // (2) RMSNormGated
      {
        ctx.reset_counts();
        auto p = std::make_shared<fast::RMSNormGated>(stream, dummy_fb, 1e-6f);
        array out(Shape{1, 1, Hv, D}, bfloat16, p, {x_rn, g_rn, w_rn});
        CHECK(!hook::try_eval_primitive(out, stream) && ctx.total_dispatches() == 0 &&
                  !rt.clear_faulted.load() && out.data_shared_ptr() == nullptr,
              "5A RMSNormGated declines cleanly under tight FD cap");
      }
      // (3) RMSNormScaled
      {
        ctx.reset_counts();
        auto p = std::make_shared<fast::RMSNormScaled>(stream, dummy_fb, 1e-6f, 0.125f);
        array out(Shape{1, 1, Hv, D}, bfloat16, p, {x_rn, w_rn});
        CHECK(!hook::try_eval_primitive(out, stream) && ctx.total_dispatches() == 0 &&
                  !rt.clear_faulted.load() && out.data_shared_ptr() == nullptr,
              "5A RMSNormScaled declines cleanly under tight FD cap");
      }
      // (4) GdnConvUpdate (early pre-check -> 0 scratch/output allocations churned!)
      {
        ctx.reset_counts();
        const size_t allocs_before = ME().alloc_count;
        auto p = std::make_shared<fast::GdnConvUpdate>(stream, dummy_fb, true, static_cast<int>(key_dim), 1.0f / 128.0f, 1.0f / std::sqrt(128.0f), 1e-6f);
        auto outs = make_multi_out({Shape{1, 1, C}, Shape{1, K - 1, C}}, {bfloat16, bfloat16},
                                   p, {in_st, in_qkv, in_cw});
        CHECK(!hook::try_eval_primitive(outs[0], stream) && ctx.total_dispatches() == 0 &&
                  !rt.clear_faulted.load() && outs[0].data_shared_ptr() == nullptr &&
                  outs[1].data_shared_ptr() == nullptr && ME().alloc_count == allocs_before,
              "5A GdnConvUpdate declines cleanly with 0 scratch allocs under tight FD cap");
      }
      // (5) GdnConvDeltaUpdate(with_norm=true) (early pre-check -> 0 scratch/output allocations churned!)
      {
        ctx.reset_counts();
        const size_t allocs_before = ME().alloc_count;
        auto p = std::make_shared<fast::GdnConvDeltaUpdate>(stream, dummy_fb, static_cast<int>(key_dim), 1.0f / 128.0f, 1.0f / std::sqrt(128.0f), 1e-6f, 1e-6f);
        auto outs = make_multi_out(
            {Shape{1, 1, Hv, D}, Shape{1, Hv, D, D}, Shape{1, K - 1, C}},
            {bfloat16, float32, bfloat16}, p,
            {in_st, in_qkv, in_cw, in_a, in_b, in_al, in_dt, in_h0, g_rn, w_rn});
        CHECK(!hook::try_eval_primitive(outs[0], stream) && ctx.total_dispatches() == 0 &&
                  !rt.clear_faulted.load() && outs[0].data_shared_ptr() == nullptr &&
                  outs[1].data_shared_ptr() == nullptr && outs[2].data_shared_ptr() == nullptr &&
                  ME().alloc_count == allocs_before,
              "5A GdnConvDeltaUpdate declines cleanly with 0 scratch allocs under tight FD cap");
      }

      // Restore FD headroom and verify subsequent normal ops succeed cleanly!
      restore_env();
      {
        ctx.reset_counts();
        auto p = std::make_shared<fast::RMSNormGated>(stream, dummy_fb, 1e-6f);
        array out(Shape{1, 1, Hv, D}, bfloat16, p, {x_rn, g_rn, w_rn});
        CHECK(hook::try_eval_primitive(out, stream) && ctx.total_dispatches() == 5 &&
                  !rt.clear_faulted.load(),
              "5A RMSNormGated succeeds once FD headroom restored");
        hook::synchronize_stream(stream);
      }
      {
        ctx.reset_counts();
        auto p = std::make_shared<fast::GdnConvDeltaUpdate>(stream, dummy_fb, static_cast<int>(key_dim), 1.0f / 128.0f, 1.0f / std::sqrt(128.0f), 1e-6f, 1e-6f);
        auto outs = make_multi_out(
            {Shape{1, 1, Hv, D}, Shape{1, Hv, D, D}, Shape{1, K - 1, C}},
            {bfloat16, float32, bfloat16}, p,
            {in_st, in_qkv, in_cw, in_a, in_b, in_al, in_dt, in_h0, g_rn, w_rn});
        CHECK(hook::try_eval_primitive(outs[0], stream) && ctx.total_dispatches() == 15 &&
                  !rt.clear_faulted.load(),
              "5A GdnConvDeltaUpdate succeeds once FD headroom restored");
        hook::synchronize_stream(stream);
      }
      std::printf("  [PASS] 5A tight FD budget (cap-1): all 5 multi-dispatch hooks declined cleanly (0 disp, 0 fault, 0 GDN allocs) + recovery verified\n");
    } catch (...) {
      restore_env();
      throw;
    }
  }

  // 5B: Non-zero array.offset() on RMSNormScaled (offset=4096), RMSNormGated, and RoPE(has_norm)
  {
    constexpr uint32_t H = 16, D = 128;
    constexpr float eps = 1e-6f;
    std::vector<uint16_t> x_v(H * D), g_v(H * D), w_v(D);
    for (size_t i = 0; i < H * D; ++i) {
      x_v[i] = f32_to_bf16_rne(0.35f * std::sin(static_cast<float>(i) * 0.13f + 0.25f));
      g_v[i] = f32_to_bf16_rne(0.95f * std::cos(static_cast<float>(i) * 0.11f - 0.15f));
    }
    for (size_t i = 0; i < D; ++i) {
      w_v[i] = f32_to_bf16_rne(0.85f + 0.3f * std::sin(static_cast<float>(i) * 0.07f));
    }

    // (i) RMSNormScaled with x.offset() == 4096 bytes (qwen3_5.py mx.split offset!)
    {
      ctx.reset_counts();
      const float sc = 1.0f / std::sqrt(128.0f);
      array x = make_bf16_offset_array(Shape{1, 1, H, D}, x_v, 4096u);
      array w = make_bf16_offset_array(Shape{D}, w_v, 128u);
      auto p = std::make_shared<fast::RMSNormScaled>(stream, dummy_fb, eps, sc);
      array out(Shape{1, 1, H, D}, bfloat16, p, {x, w});
      CHECK(hook::try_eval_primitive(out, stream) && ctx.total_dispatches() == 2,
            "5B RMSNormScaled(offset=4096) accepted in 2 dispatches");
      hook::synchronize_stream(stream);
      std::vector<uint16_t> ref;
      ref_fast_norm_scaled_bf16(x_v.data(), w_v.data(), false, H, D, eps, sc, ref);
      const auto* got = static_cast<const uint16_t*>(
          static_cast<omarchy::VulkanBuffer*>(out.buffer().ptr())->data);
      uint32_t max_ulp = 0;
      for (size_t i = 0; i < ref.size(); ++i) max_ulp = std::max(max_ulp, bf16_ulp_dist(got[i], ref[i]));
      CHECK(max_ulp == 0u, "5B RMSNormScaled(offset=4096) max_ulp=%u (expected 0)", max_ulp);
    }

    // (ii) RMSNormGated with non-zero offsets on x, gate, and w
    {
      ctx.reset_counts();
      array x = make_bf16_offset_array(Shape{1, 1, H, D}, x_v, 2048u);
      array gate = make_bf16_offset_array(Shape{1, 1, H, D}, g_v, 4096u);
      array w = make_bf16_offset_array(Shape{D}, w_v, 256u);
      auto p = std::make_shared<fast::RMSNormGated>(stream, dummy_fb, eps);
      array out(Shape{1, 1, H, D}, bfloat16, p, {x, gate, w});
      CHECK(hook::try_eval_primitive(out, stream) && ctx.total_dispatches() == 5 && ctx.cast_calls == 3,
            "5B RMSNormGated(offset>0) accepted in 5 dispatches");
      hook::synchronize_stream(stream);
      std::vector<uint16_t> ref;
      ref_fast_norm_gated_bf16(x_v.data(), g_v.data(), w_v.data(), false, H, D, eps, ref);
      const auto* got = static_cast<const uint16_t*>(
          static_cast<omarchy::VulkanBuffer*>(out.buffer().ptr())->data);
      uint32_t max_ulp = 0;
      for (size_t i = 0; i < ref.size(); ++i) max_ulp = std::max(max_ulp, bf16_ulp_dist(got[i], ref[i]));
      CHECK(max_ulp == 0u, "5B RMSNormGated(offset>0) max_ulp=%u (expected 0)", max_ulp);
    }

    // (iii) RoPE(has_norm=true) contiguous (offset=1024) AND 2D-strided (offset=256, stride=256)
    {
      constexpr uint32_t dims = 64, off_v = 73;
      constexpr float base = 1e6f, scale = 1.0f;
      array off = make_i32_scalar(static_cast<int32_t>(off_v));
      array w = make_bf16_offset_array(Shape{D}, w_v, 64u);
      auto p = std::make_shared<fast::RoPE>(stream, dummy_fb, dims, false, base, scale, true, true, eps);

      ctx.reset_counts();
      array x_c = make_bf16_offset_array(Shape{1, H, 1, D}, x_v, 1024u);
      array out_c(Shape{1, H, 1, D}, bfloat16, p, {x_c, off, w});
      CHECK(hook::try_eval_primitive(out_c, stream) && ctx.total_dispatches() == 2,
            "5B RoPE(has_norm) contiguous offset=1024 accepted");
      hook::synchronize_stream(stream);
      std::vector<uint16_t> ref_c;
      ref_fast_rope_norm_bf16(x_v.data(), D, w_v.data(), false, H, 1, D, dims, off_v, false, base, scale, eps, ref_c);
      const auto* got_c = static_cast<const uint16_t*>(
          static_cast<omarchy::VulkanBuffer*>(out_c.buffer().ptr())->data);
      uint32_t max_ulp_c = 0;
      for (size_t i = 0; i < ref_c.size(); ++i) max_ulp_c = std::max(max_ulp_c, bf16_ulp_dist(got_c[i], ref_c[i]));
      CHECK(max_ulp_c <= 1u, "5B RoPE(has_norm) contiguous offset=1024 max_ulp=%u", max_ulp_c);

      // 2D-strided second half of split(q_proj, 2, -1): byte_offset = 256 (128 bf16 elems), row_stride = 256
      ctx.reset_counts();
      constexpr uint32_t row_stride = 256;
      const size_t byte_off = D * sizeof(uint16_t); // 256 bytes
      std::vector<uint16_t> backing(H * row_stride, f32_to_bf16_rne(77.0f));
      for (uint32_t h = 0; h < H; ++h) {
        for (uint32_t i = 0; i < D; ++i) {
          backing[h * row_stride + D + i] = x_v[h * D + i];
        }
      }
      auto sbuf = allocator::malloc(backing.size() * sizeof(uint16_t));
      std::memcpy(static_cast<omarchy::VulkanBuffer*>(sbuf.ptr())->data,
                  backing.data(), backing.size() * sizeof(uint16_t));
      array x_s(Shape{1, H, 1, D}, bfloat16, nullptr, {});
      x_s.set_data(sbuf, backing.size(), Strides{H * row_stride, row_stride, H * row_stride, 1},
                   array::Flags{false, false, false}, static_cast<int64_t>(byte_off));
      x_s.set_status(array::Status::available);
      array out_s(Shape{1, H, 1, D}, bfloat16, p, {x_s, off, w});
      CHECK(hook::try_eval_primitive(out_s, stream) && ctx.total_dispatches() == 2,
            "5B RoPE(has_norm) strided offset=256 accepted");
      hook::synchronize_stream(stream);
      std::vector<uint16_t> ref_s;
      ref_fast_rope_norm_bf16(backing.data() + D, row_stride, w_v.data(), false, H, 1, D, dims, off_v, false, base, scale, eps, ref_s);
      const auto* got_s = static_cast<const uint16_t*>(
          static_cast<omarchy::VulkanBuffer*>(out_s.buffer().ptr())->data);
      uint32_t max_ulp_s = 0;
      for (size_t i = 0; i < ref_s.size(); ++i) max_ulp_s = std::max(max_ulp_s, bf16_ulp_dist(got_s[i], ref_s[i]));
      CHECK(max_ulp_s <= 1u, "5B RoPE(has_norm) strided offset=256 max_ulp=%u", max_ulp_s);
    }
    std::printf("  [PASS] 5B non-zero array.offset() verified on RMSNormScaled(4096), RMSNormGated(2048/4096), RoPE(has_norm cont/strided)\n");
  }

  // 5C: Non-primary sibling entry (outputs[1]/outputs[2]) + mid-op failures on GdnConvUpdate & RMSNormScaled
  {
    constexpr uint32_t Hk = 2, Hv = 4, D = 128, K = 4, key_dim = Hk * D, C = 2 * key_dim + Hv * D;
    constexpr float eps = 1e-6f;
    const float sq = 1.0f / 128.0f, sk = 1.0f / std::sqrt(128.0f);
    std::vector<uint16_t> st_v((K - 1) * C), qkv_v(C), cw_v(C * K);
    std::vector<uint16_t> a_v(Hv), b_v(Hv), al_v(Hv), dt_v(Hv), z_v(Hv * D), nw_v(D);
    std::vector<float> h0_v(Hv * D * D);
    for (size_t i = 0; i < st_v.size(); ++i) st_v[i] = f32_to_bf16_rne(0.2f * std::sin(0.11f * i));
    for (size_t i = 0; i < qkv_v.size(); ++i) qkv_v[i] = f32_to_bf16_rne(0.3f * std::cos(0.13f * i));
    for (size_t i = 0; i < cw_v.size(); ++i) cw_v[i] = f32_to_bf16_rne(0.25f * std::sin(0.07f * i));
    for (uint32_t h = 0; h < Hv; ++h) {
      a_v[h] = f32_to_bf16_rne(-0.3f + 0.1f * h);
      b_v[h] = f32_to_bf16_rne(0.2f - 0.1f * h);
      al_v[h] = f32_to_bf16_rne(-0.5f - 0.1f * h);
      dt_v[h] = f32_to_bf16_rne(0.05f * h);
    }
    for (size_t i = 0; i < h0_v.size(); ++i) h0_v[i] = 0.04f * std::sin(0.02f * i);
    for (size_t i = 0; i < z_v.size(); ++i) z_v[i] = f32_to_bf16_rne(0.8f * std::cos(0.09f * i));
    for (size_t i = 0; i < D; ++i) nw_v[i] = f32_to_bf16_rne(0.95f + 0.1f * std::sin(0.05f * i));

    array in_st = make_bf16_array(Shape{1, K - 1, C}, st_v);
    array in_qkv = make_bf16_array(Shape{1, 1, C}, qkv_v);
    array in_cw = make_bf16_array(Shape{C, K, 1}, cw_v);
    array in_a = make_bf16_array(Shape{1, 1, Hv}, a_v);
    array in_b = make_bf16_array(Shape{1, 1, Hv}, b_v);
    array in_al = make_bf16_array(Shape{Hv}, al_v);
    array in_dt = make_bf16_array(Shape{Hv}, dt_v);
    array in_h0 = make_f32_array(Shape{1, Hv, D, D}, h0_v);
    array in_z = make_bf16_array(Shape{1, 1, Hv, D}, z_v);
    array in_nw = make_bf16_array(Shape{D}, nw_v);

    // (i) GdnConvUpdate entered via non-primary sibling outputs[1]
    {
      ctx.reset_counts();
      auto p = std::make_shared<fast::GdnConvUpdate>(stream, dummy_fb, true, static_cast<int>(key_dim), sq, sk, eps);
      auto outs = make_multi_out({Shape{1, 1, C}, Shape{1, K - 1, C}}, {bfloat16, bfloat16},
                                 p, {in_st, in_qkv, in_cw});
      CHECK(hook::try_eval_primitive(outs[1], stream) && ctx.total_dispatches() == 9,
            "5C GdnConvUpdate entered via outputs[1] handled in 9 dispatches");
      hook::synchronize_stream(stream);
      std::vector<uint16_t> ref_out, ref_st;
      ref_gdn_conv_decode_bf16(st_v.data(), qkv_v.data(), cw_v.data(), 1, K, C, true, key_dim, sq, sk, eps, ref_out, ref_st);
      const auto* got_o = static_cast<const uint16_t*>(static_cast<omarchy::VulkanBuffer*>(outs[0].buffer().ptr())->data);
      const auto* got_s = static_cast<const uint16_t*>(static_cast<omarchy::VulkanBuffer*>(outs[1].buffer().ptr())->data);
      CHECK(std::memcmp(got_o, ref_out.data(), ref_out.size() * 2) == 0 &&
                std::memcmp(got_s, ref_st.data(), ref_st.size() * 2) == 0,
            "5C GdnConvUpdate(outputs[1] entry) both outputs bit-exact");
    }

    // (ii) GdnConvDeltaUpdate entered via non-primary siblings outputs[1] and outputs[2]
    for (int entry_idx : {1, 2}) {
      ctx.reset_counts();
      auto p = std::make_shared<fast::GdnConvDeltaUpdate>(stream, dummy_fb, static_cast<int>(key_dim), sq, sk, eps, eps);
      auto outs = make_multi_out(
          {Shape{1, 1, Hv, D}, Shape{1, Hv, D, D}, Shape{1, K - 1, C}},
          {bfloat16, float32, bfloat16}, p,
          {in_st, in_qkv, in_cw, in_a, in_b, in_al, in_dt, in_h0, in_z, in_nw});
      CHECK(hook::try_eval_primitive(outs[entry_idx], stream) && ctx.total_dispatches() == 15,
            "5C GdnConvDeltaUpdate entered via outputs[%d] handled in 15 dispatches", entry_idx);
      hook::synchronize_stream(stream);
      CHECK(outs[0].data_shared_ptr() != nullptr && outs[1].data_shared_ptr() != nullptr &&
                outs[2].data_shared_ptr() != nullptr,
            "5C GdnConvDeltaUpdate(outputs[%d] entry) populated all 3 sibling buffers", entry_idx);
      std::vector<uint16_t> ref_qkv, ref_cso;
      ref_gdn_conv_decode_bf16(st_v.data(), qkv_v.data(), cw_v.data(), 1, K, C, true, key_dim, sq, sk, eps, ref_qkv, ref_cso);
      const auto* got_cso = static_cast<const uint16_t*>(static_cast<omarchy::VulkanBuffer*>(outs[2].buffer().ptr())->data);
      CHECK(std::memcmp(got_cso, ref_cso.data(), ref_cso.size() * 2) == 0,
            "5C GdnConvDeltaUpdate(outputs[%d] entry) conv_state_out bit-exact", entry_idx);
    }

    // (iii) Mid-op failure on GdnConvUpdate (step 3 conv fails -> fault + drain + outputs untouched)
    for (int drain_rc : {0, -1}) {
      ctx.reset_counts();
      ctx.force_conv_rc = -1;
      ctx.sync_rc = drain_rc;
      auto p = std::make_shared<fast::GdnConvUpdate>(stream, dummy_fb, true, static_cast<int>(key_dim), sq, sk, eps);
      auto outs = make_multi_out({Shape{1, 1, C}, Shape{1, K - 1, C}}, {bfloat16, bfloat16},
                                 p, {in_st, in_qkv, in_cw});
      bool threw = false;
      try {
        (void)hook::try_eval_primitive(outs[0], stream);
      } catch (const std::runtime_error&) {
        threw = true;
      }
      CHECK(threw && hook::runtime().clear_faulted.load() && ctx.sync_calls == 1 &&
                outs[0].data_shared_ptr() == nullptr && outs[1].data_shared_ptr() == nullptr,
            "5C GdnConvUpdate mid-op failure (drain_rc=%d) faults, drains/quarantines, leaves outputs untouched",
            drain_rc);
      hook::runtime().clear_faulted.store(false, std::memory_order_release);
      ctx.force_conv_rc = 1;
      ctx.sync_rc = 0;
    }

    // (iv) Mid-op failure on RMSNormScaled (step 2 mul fails -> fault + drain + output untouched)
    {
      ctx.reset_counts();
      ctx.force_elemwise_rc = -1;
      ctx.sync_rc = 0;
      auto p = std::make_shared<fast::RMSNormScaled>(stream, dummy_fb, eps, 0.125f);
      array out(Shape{1, 1, Hv, D}, bfloat16, p, {in_z, in_nw});
      bool threw = false;
      try {
        (void)hook::try_eval_primitive(out, stream);
      } catch (const std::runtime_error&) {
        threw = true;
      }
      CHECK(threw && hook::runtime().clear_faulted.load() && ctx.sync_calls == 1 &&
                out.data_shared_ptr() == nullptr,
            "5C RMSNormScaled mid-op failure faults, drains, leaves output untouched");
      hook::runtime().clear_faulted.store(false, std::memory_order_release);
      ctx.force_elemwise_rc = 1;
    }

    // (v) Mid-op cast failure on GdnConvDeltaUpdate(with_norm=true)
    {
      ctx.reset_counts();
      ctx.force_cast_rc = 0;
      auto p = std::make_shared<fast::GdnConvDeltaUpdate>(stream, dummy_fb, static_cast<int>(key_dim), sq, sk, eps, eps);
      auto outs = make_multi_out(
          {Shape{1, 1, Hv, D}, Shape{1, Hv, D, D}, Shape{1, K - 1, C}},
          {bfloat16, float32, bfloat16}, p,
          {in_st, in_qkv, in_cw, in_a, in_b, in_al, in_dt, in_h0, in_z, in_nw});
      bool threw = false;
      try {
        (void)hook::try_eval_primitive(outs[0], stream);
      } catch (const std::runtime_error&) {
        threw = true;
      }
      CHECK(threw && hook::runtime().clear_faulted.load() && ctx.sync_calls == 1 &&
                outs[0].data_shared_ptr() == nullptr && outs[1].data_shared_ptr() == nullptr &&
                outs[2].data_shared_ptr() == nullptr,
            "5C GdnConvDeltaUpdate mid-op cast failure faults, drains, leaves all 3 outputs untouched");
      hook::runtime().clear_faulted.store(false, std::memory_order_release);
      ctx.force_cast_rc = 1;
    }
    std::printf("  [PASS] 5C non-primary sibling entry (outputs[1]/outputs[2]) + mid-op failures on GdnConvUpdate, RMSNormScaled, GdnConvDeltaUpdate verified\n");
  }

  // 5D (L1): Overflow decline tests on strided RoPE(has_norm=true) and GdnConv* key_dim
  {
    constexpr uint32_t H = 4, D = 128;
    array w = make_bf16_array(Shape{D}, std::vector<uint16_t>(D, f32_to_bf16_rne(1.0f)));
    array off = make_i32_scalar(10);
    auto p_rope = std::make_shared<fast::RoPE>(stream, dummy_fb, 128, false, 1e6f, 1.0f, true, true, 1e-6f);

    // (i) row_stride > UINT32_MAX
    {
      ctx.reset_counts();
      const size_t allocs_before = ME().alloc_count;
      array x_bad(Shape{1, H, 1, D}, bfloat16, nullptr, {});
      auto xb = allocator::malloc(H * D * 2u);
      const int64_t huge_stride = static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) + 128LL;
      x_bad.set_data(xb, H * D, Strides{0, huge_stride, 0, 1}, array::Flags{false, false, false}, 0);
      x_bad.set_status(array::Status::available);
      array out(Shape{1, H, 1, D}, bfloat16, p_rope, {x_bad, off, w});
      const size_t allocs_pre_eval = ME().alloc_count;
      CHECK(!hook::try_eval_primitive(out, stream) && ctx.total_dispatches() == 0 &&
                out.data_shared_ptr() == nullptr && ME().alloc_count == allocs_pre_eval,
            "5D RoPE(has_norm) row_stride > UINT32_MAX declines cleanly with 0 dispatches");
      (void)allocs_before;
    }

    // (ii) Huge byte offset + valid uint32_t stride causing offset + span_bytes size_t overflow
    {
      ctx.reset_counts();
      array x_ovf(Shape{1, H, 1, D}, bfloat16, nullptr, {});
      auto xb = allocator::malloc(H * D * 2u);
      const int64_t big_stride = (1LL << 31); // fits in uint32_t
      const int64_t huge_off = std::numeric_limits<int64_t>::max() - 15LL; // even, near INT64_MAX
      x_ovf.set_data(xb, H * D, Strides{0, big_stride, 0, 1}, array::Flags{false, false, false}, huge_off);
      x_ovf.set_status(array::Status::available);
      array out(Shape{1, H, 1, D}, bfloat16, p_rope, {x_ovf, off, w});
      const size_t allocs_pre_eval = ME().alloc_count;
      CHECK(!hook::try_eval_primitive(out, stream) && ctx.total_dispatches() == 0 &&
                out.data_shared_ptr() == nullptr && ME().alloc_count == allocs_pre_eval,
            "5D RoPE(has_norm) offset+span_bytes overflow declines cleanly with 0 dispatches");
    }

    // (iii) Outer-dim stride multiplication overflow (shape[0]=2, shape[1]=2, row_stride=INT32_MAX)
    {
      ctx.reset_counts();
      array x_ovf2(Shape{2, 2, 1, D}, bfloat16, nullptr, {});
      auto xb = allocator::malloc(4 * D * 2u);
      const int64_t s = static_cast<int64_t>(std::numeric_limits<uint32_t>::max());
      x_ovf2.set_data(xb, 4 * D, Strides{s * 2, s, 0, 1}, array::Flags{false, false, false}, 0);
      x_ovf2.set_status(array::Status::available);
      array out(Shape{2, 2, 1, D}, bfloat16, p_rope, {x_ovf2, off, w});
      const size_t allocs_pre_eval = ME().alloc_count;
      CHECK(!hook::try_eval_primitive(out, stream) && ctx.total_dispatches() == 0 &&
                out.data_shared_ptr() == nullptr && ME().alloc_count == allocs_pre_eval,
            "5D RoPE(has_norm) large stride > xvb->size declines cleanly with 0 dispatches");
    }

    // (iv) 2 * qk_key_dim / 2 * key_dim int32 overflow guard in GdnConvUpdate & GdnConvDeltaUpdate
    {
      constexpr int C = 512, K = 4, Hv = 4;
      array in_st = make_bf16_array(Shape{1, K - 1, C}, std::vector<uint16_t>((K - 1) * C, 0x3c00));
      array in_qkv = make_bf16_array(Shape{1, 1, C}, std::vector<uint16_t>(C, 0x3c00));
      array in_cw = make_bf16_array(Shape{C, K, 1}, std::vector<uint16_t>(C * K, 0x3c00));
      const int huge_kd = 1 << 30; // multiple of 128; 2 * huge_kd would overflow int32!
      ctx.reset_counts();
      auto p_gcu = std::make_shared<fast::GdnConvUpdate>(stream, dummy_fb, true, huge_kd, 1.0f, 1.0f, 1e-6f);
      auto outs_gcu = make_multi_out({Shape{1, 1, C}, Shape{1, K - 1, C}}, {bfloat16, bfloat16},
                                     p_gcu, {in_st, in_qkv, in_cw});
      CHECK(!hook::try_eval_primitive(outs_gcu[0], stream) && ctx.total_dispatches() == 0 &&
                outs_gcu[0].data_shared_ptr() == nullptr,
            "5D GdnConvUpdate huge qk_key_dim=2^30 declines without int32 overflow");

      array in_a = make_bf16_array(Shape{1, 1, Hv}, std::vector<uint16_t>(Hv, 0x3c00));
      array in_b = make_bf16_array(Shape{1, 1, Hv}, std::vector<uint16_t>(Hv, 0x3c00));
      array in_al = make_bf16_array(Shape{Hv}, std::vector<uint16_t>(Hv, 0x3c00));
      array in_dt = make_bf16_array(Shape{Hv}, std::vector<uint16_t>(Hv, 0x3c00));
      array in_h0 = make_f32_array(Shape{1, Hv, D, D}, std::vector<float>(Hv * D * D, 0.0f));
      ctx.reset_counts();
      auto p_gcdu = std::make_shared<fast::GdnConvDeltaUpdate>(stream, dummy_fb, huge_kd, 1.0f, 1.0f, 1e-6f, 1e-6f);
      auto outs_gcdu = make_multi_out(
          {Shape{1, 1, Hv, D}, Shape{1, Hv, D, D}, Shape{1, K - 1, C}},
          {bfloat16, float32, bfloat16}, p_gcdu,
          {in_st, in_qkv, in_cw, in_a, in_b, in_al, in_dt, in_h0});
      CHECK(!hook::try_eval_primitive(outs_gcdu[0], stream) && ctx.total_dispatches() == 0 &&
                outs_gcdu[0].data_shared_ptr() == nullptr,
            "5D GdnConvDeltaUpdate huge key_dim=2^30 declines without int32 overflow");
    }
    std::printf("  [PASS] 5D L1 overflow guards (RoPE strided >UINT32_MAX / offset+span / GdnConv* 2*key_dim) verified\n");
  }
}

} // namespace

int main() {
  setenv("MLX_AGX", "1", 1);
  setenv("MLX_AGX_LAYER_OPS", "1", 1);
  unsetenv("MLX_AGX_STATS");
  unsetenv("MLX_AGX_FALLBACK_PROFILE");

  MlxAgxBridgeContext ctx{};
  MlxAgxBridgeV1 api{};
  api.abi_version = MLX_AGX_BRIDGE_ABI_VERSION;
  api.struct_size = sizeof(MlxAgxBridgeV1);
  api.destroy = [](MlxAgxBridgeContext*) {};
  api.transfer_mode = [](const MlxAgxBridgeContext* c) { return c->mode; };
  api.on_buffer_destroy = [](MlxAgxBridgeContext*, uint64_t) {};
  api.before_vulkan_op = [](MlxAgxBridgeContext* c, uint64_t) {
    std::lock_guard<std::mutex> lk(c->mu);
    ++c->vk_handoffs;
    return 0;
  };
  api.finalize_stream = [](MlxAgxBridgeContext*, uint64_t) { return 0; };
  api.synchronize_stream = [](MlxAgxBridgeContext* c, uint64_t) {
    std::lock_guard<std::mutex> lk(c->mu);
    ++c->sync_calls;
    return c->sync_rc;
  };
  api.get_stats = [](const MlxAgxBridgeContext*, MlxAgxBridgeStats* out) { *out = {}; };
  api.try_eval_rmsnorm = &mock_try_eval_rmsnorm;
  api.try_eval_elemwise = &mock_try_eval_elemwise;
  api.try_eval_cast = &mock_try_eval_cast;
  api.try_eval_rope = &mock_try_eval_rope;
  api.try_eval_copy_strided = &mock_try_eval_copy_strided;
  api.try_eval_concat = &mock_try_eval_concat;
  api.try_eval_conv_dw1d = &mock_try_eval_conv_dw1d;
  api.try_eval_gdn_decode = &mock_try_eval_gdn_decode;

  auto& rt = hook::runtime();
  rt.api = &api;
  rt.ctx = &ctx;
  rt.calls.store(hook::BridgeRuntime::kOpen, std::memory_order_release);

  const Stream s(0, Device::gpu);
  test_commit1_rope_has_norm(ctx, s);
  test_commit2_rms_norm_gated_and_scaled(ctx, s);
  test_commit3_gdn_conv_and_delta(ctx, s);
  test_commit4_exact_model_shapes_and_kill_switches(ctx, s);
  test_commit5_hardening(ctx, s);

  rt.calls.store(0u, std::memory_order_release);
  rt.api = nullptr;
  rt.ctx = nullptr;
  std::printf("[PASS] test_fused_hooks: all checks passed\n");
  return 0;
}
