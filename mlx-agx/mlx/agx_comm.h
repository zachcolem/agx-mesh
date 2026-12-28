// SPDX-License-Identifier: MIT
#pragma once

#include "agx_device.h"

#include <mlx/array.h>
#include <mlx/distributed/distributed.h>
#include <mlx/distributed/distributed_impl.h>
#include <mlx/stream.h>

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>

namespace mlx_agx {

// Wire and control-page constants shared with mlx/shaders/comm_mlx.comp.
constexpr uint32_t kCommPageBytes = 16384u;
constexpr uint32_t kCommBellLines = 128u;
constexpr uint32_t kCommBellStrideBytes = 128u;
constexpr uint32_t kCommBellSetBytes = kCommBellLines * kCommBellStrideBytes;
constexpr uint32_t kCommEmptyWord = 0x7fc0deadu;
constexpr uint32_t kCommHeaderBytes = 4096u;
constexpr uint32_t kCommHeaderMagic = 0x48445841u; // "AXDH"

constexpr uint32_t kCtrlOutSeq = 0u;
constexpr uint32_t kCtrlFail = 32u;
constexpr uint32_t kCtrlFailSeq = 33u;
constexpr uint32_t kCtrlStaleFail = 34u;
constexpr uint32_t kCtrlStaleSeq = 35u;
constexpr uint32_t kCtrlSpins = 64u;
constexpr uint32_t kCtrlScratch = 96u;
constexpr uint32_t kCtrlHot = 128u;
constexpr uint32_t kCtrlZero = 129u;

constexpr uint32_t kFailWait = 1u;
constexpr uint32_t kFailStale = 2u;
constexpr uint32_t kFailAbort = 4u;
constexpr uint32_t kFailDead = 8u;

struct CommConfig {
    uint32_t slot_bytes{16384u};     // multiple of 16384, <= 262144
    uint32_t ring_slots{8u};         // 2..64
    uint32_t bell_sets{8u};          // 1..128
    bool check_header{true};         // leading 4 KiB {magic, seq, len} check frame
    bool enable_heartbeat{true};     // false only for dead-host fault tests
    uint32_t wait_lines{kCommBellLines};
    uint32_t wait_pause[4]{16u, 3u, 4096u, 200000u};
    uint32_t beat_us{2000u};
    uint32_t mark_timeout_ms{2000u};
    uint32_t land_timeout_ms{2000u};
    uint32_t xchg_timeout_ms{2000u};
};

struct CommCounters {
    uint64_t exchanges{0};
    uint64_t gpu_chunks{0};
    uint64_t late_writes{0};
    uint32_t max_spins{0};
    uint32_t fail_bits{0};
    int host_error{0};
};

// Transport callback modeling TB_XDMA_IOCTL_EXCHANGE_REG on registered staging slots:
// exchanges `nbytes` from `tx` to peer and receives peer's `nbytes` into `rx`.
// Returns 0 on success or -errno on failure/timeout.
using ExchangeFn = std::function<int(const void *tx, void *rx, size_t nbytes, uint32_t timeout_ms)>;

// GPU-direct BoltLink all_sum engine operating on an AgxDevice's ordered GPU queue.
class AgxBoltComm {
public:
    AgxBoltComm(std::shared_ptr<AgxDevice> dev, int rank, ExchangeFn exchange, CommConfig cfg = {});
    ~AgxBoltComm();

    AgxBoltComm(const AgxBoltComm &) = delete;
    AgxBoltComm &operator=(const AgxBoltComm &) = delete;

    int rank() const { return rank_; }
    const CommConfig &config() const { return cfg_; }
    std::shared_ptr<AgxDevice> device() const { return dev_; }

    // Enqueues an all_sum over already-mapped GPU buffers into the AgxDevice
    // command stream without waiting for the host exchange between mark and wait.
    // Supports arbitrary sizes by chunking across the staging ring.
    void enqueue_all_sum_va(uint64_t in_va, uint64_t out_va, size_t elem_count, mlx::core::Dtype dtype);

    // Drains pending GPU work and throws if the GPU or host thread recorded any fault.
    void sync_and_check();

    CommCounters counters() const;
    void stop();

private:
    struct WorkItem {
        uint64_t seq;
        uint32_t slot_idx;
        uint32_t bell_idx;
        uint32_t word_count;
        uint32_t payload_bytes;
    };

    void worker_loop();
    void heartbeat_loop();
    void ring_doorbell(uint32_t bell_idx, uint32_t value);
    void record_host_error(int err);

    std::shared_ptr<AgxDevice> dev_;
    int rank_{0};
    ExchangeFn exchange_;
    CommConfig cfg_;

    AgxBuffer staging_{};
    size_t tx_off_{0};
    size_t rx_off_{0};
    size_t ctrl_off_{0};
    size_t bell_off_{0};

    uint64_t next_seq_{1};
    uint64_t completed_seq_{0};

    mutable std::mutex mu_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    std::deque<WorkItem> queue_;
    bool stopping_{false};
    std::atomic<bool> stopping_atomic_{false};

    std::atomic<bool> stop_beat_{false};
    std::atomic<uint64_t> exchanges_{0};
    std::atomic<uint64_t> gpu_chunks_{0};
    std::atomic<uint64_t> late_writes_{0};
    std::atomic<int> host_error_{0};

    std::thread worker_;
    std::thread heartbeat_;
};

// MLX distributed::detail::GroupImpl backed by AgxBoltComm.
// On a GPU-enabled MLX build, communication_stream() returns the GPU stream so
// mx.distributed.all_sum executes inline on the GPU queue without CPU sync.
class AgxBoltGroup final : public mlx::core::distributed::detail::GroupImpl {
public:
    AgxBoltGroup(std::shared_ptr<AgxBoltComm> comm, mlx::core::Stream stream);

    mlx::core::Stream communication_stream(mlx::core::StreamOrDevice s = {}) override;
    int rank() override { return comm_->rank(); }
    int size() override { return 2; }
    std::shared_ptr<GroupImpl> split(int color, int key = -1) override;

    void all_sum(const mlx::core::array &input, mlx::core::array &output, mlx::core::Stream stream) override;
    void all_gather(const mlx::core::array &, mlx::core::array &, mlx::core::Stream) override;
    void send(const mlx::core::array &, int, mlx::core::Stream) override;
    void recv(mlx::core::array &, int, mlx::core::Stream) override;
    void all_max(const mlx::core::array &, mlx::core::array &, mlx::core::Stream) override;
    void all_min(const mlx::core::array &, mlx::core::array &, mlx::core::Stream) override;
    void sum_scatter(const mlx::core::array &, mlx::core::array &, mlx::core::Stream) override;

private:
    std::shared_ptr<AgxBoltComm> comm_;
    mlx::core::Stream stream_;
};

// Convenience helper creating an mlx::core::distributed::Group around AgxBoltComm.
mlx::core::distributed::Group make_bolt_group(
    std::shared_ptr<AgxBoltComm> comm,
    mlx::core::Stream stream);

} // namespace mlx_agx
