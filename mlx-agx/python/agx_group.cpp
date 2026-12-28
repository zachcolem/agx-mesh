// SPDX-License-Identifier: MIT
// Minimal GPU-stream MLX distributed Group for mlx-agx two-Mac BoltLink TP2.
//
// Returning the GPU stream from communication_stream() causes stock mlx-lm
// `model.shard(group)` to emit `distributed::AllReduce(Sum)` directly onto the
// GPU stream, where the omarchy-mlx overlay's agx_bridge_hook intercepts it
// inside the open AGX CDM command stream with zero Vulkan handoffs and zero
// per-reduction CPU syncs.
#include <nanobind/nanobind.h>

#include <mlx/distributed/distributed.h>
#include <mlx/distributed/distributed_impl.h>
#include <mlx/stream.h>

#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>

namespace nb = nanobind;
namespace mx = mlx::core;
namespace dist = mx::distributed;

namespace {

class AgxGpuGroup final : public dist::detail::GroupImpl {
 public:
  AgxGpuGroup(int rank, int world_size)
      : rank_(rank), world_size_(world_size) {
    if (world_size_ != 2 || (rank_ != 0 && rank_ != 1)) {
      throw std::invalid_argument(
          "mlx-agx GPU group currently supports world_size=2 and rank 0 or 1");
    }
    if (const char* env_rank = std::getenv("MLX_AGX_RANK");
        env_rank && env_rank[0] != '\0') {
      const int parsed = std::atoi(env_rank);
      if (parsed != rank_) {
        throw std::invalid_argument(
            "mlx-agx GPU group rank (" + std::to_string(rank_) +
            ") does not match MLX_AGX_RANK (" + std::string(env_rank) + ")");
      }
    }
  }

  int rank() override { return rank_; }
  int size() override { return world_size_; }

  mx::Stream communication_stream(mx::StreamOrDevice s) override {
    if (std::holds_alternative<mx::Stream>(s)) {
      const auto& st = std::get<mx::Stream>(s);
      if (st.device == mx::Device::gpu) {
        return st;
      }
    }
    return mx::default_stream(mx::Device::gpu);
  }

  std::shared_ptr<GroupImpl> split(int, int) override {
    throw std::runtime_error("mlx-agx GPU group does not implement split()");
  }

  void all_sum(const mx::array&, mx::array&, mx::Stream) override {
    throw std::runtime_error(
        "mlx-agx GPU group reached fallback all_sum(): ensure MLX_AGX=1, "
        "MLX_AGX_COMM_DEV=/dev/tb_xdma*, and MLX_AGX_RANK=(0|1) are active");
  }

  void all_gather(const mx::array&, mx::array&, mx::Stream) override {
    throw std::runtime_error(
        "mlx-agx GPU group reached fallback all_gather(): ensure MLX_AGX=1, "
        "MLX_AGX_DMABUF=1, MLX_AGX_COMM_DEV=/dev/tb_xdma*, and MLX_AGX_RANK=(0|1) are active");
  }
  void all_max(const mx::array&, mx::array&, mx::Stream) override {
    throw std::runtime_error("mlx-agx GPU group supports all_sum only");
  }
  void all_min(const mx::array&, mx::array&, mx::Stream) override {
    throw std::runtime_error("mlx-agx GPU group supports all_sum only");
  }
  void sum_scatter(const mx::array&, mx::array&, mx::Stream) override {
    throw std::runtime_error("mlx-agx GPU group supports all_sum only");
  }
  void send(const mx::array&, int, mx::Stream) override {
    throw std::runtime_error("mlx-agx GPU group supports all_sum only");
  }
  void recv(mx::array&, int, mx::Stream) override {
    throw std::runtime_error("mlx-agx GPU group supports all_sum only");
  }

 private:
  int rank_;
  int world_size_;
};

} // namespace

NB_MODULE(_mlx_agx_group, m) {
  m.doc() = "GPU-stream mlx.distributed.Group for mlx-agx BoltLink TP2";
  m.def(
      "create_group",
      [](int rank, int world_size) {
        return dist::Group(std::make_shared<AgxGpuGroup>(rank, world_size));
      },
      nb::arg("rank"),
      nb::arg("world_size") = 2,
      "Return an mlx.core.distributed.Group whose communication_stream is GPU.");
}
