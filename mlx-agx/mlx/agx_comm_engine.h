// SPDX-License-Identifier: MIT
#pragma once

#include "agx_device.h"
#include "agx_xdma_transport.h"
#include "mlx_agx_bridge_abi.h"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace mlx_agx {

// Wire and control-page constants matching mlx/shaders/comm_mlx.comp.
constexpr uint32_t kBridgeCommPageBytes = 16384u;
constexpr uint32_t kBridgeCommBellLines = 128u;
constexpr uint32_t kBridgeCommBellStrideBytes = 128u;
constexpr uint32_t kBridgeCommBellSetBytes = kBridgeCommBellLines * kBridgeCommBellStrideBytes;
constexpr uint32_t kBridgeCommEmptyWord = 0x7fc0deadu;
constexpr uint32_t kBridgeCommHeaderBytes = 4096u;
// Protocol v3 uses a distinct magic ("ADX3") from v1/v2 ("AXDH", 0x48445841)
// so mismatched builds mutually reject each other with EPROTO on the first frame.
constexpr uint32_t kBridgeCommHeaderMagic = 0x33584441u;    // "ADX3"
constexpr uint32_t kBridgeCommHandshakeMagic = 0x48584441u; // "ADXH"
constexpr uint32_t kBridgeCommAbortMagic = 0x41584441u;     // "ADXA"
constexpr uint32_t kBridgeCommProtoVersion = 3u;            // v3: distinct magic, group_id, call_id, build_id, pack_hash, abort frame

constexpr uint32_t kBridgeCtrlOutSeq = 0u;
constexpr uint32_t kBridgeCtrlFail = 32u;
constexpr uint32_t kBridgeCtrlFailSeq = 33u;
constexpr uint32_t kBridgeCtrlStaleFail = 34u;
constexpr uint32_t kBridgeCtrlStaleSeq = 35u;
constexpr uint32_t kBridgeCtrlSpins = 64u;
constexpr uint32_t kBridgeCtrlScratch = 96u;
constexpr uint32_t kBridgeCtrlHot = 128u;
constexpr uint32_t kBridgeCtrlZero = 129u;

// Minimum hardware slot capacity needed for each collective's largest atomic control span.
constexpr unsigned kBridgeCommMinSlotsAllSum = 2u;    // [comm_copy_tx, comm_mark] / [comm_wait, comm_add]
constexpr unsigned kBridgeCommMinSlotsAllGather = 3u; // [comm_wait, comm_copy_self, comm_copy_peer]

struct CommEngineConfig {
    uint32_t slot_bytes{16384u};     // multiple of 16384, <= 262144
    uint32_t ring_slots{8u};         // 4..64 (pipelined without mid-token drains)
    uint32_t bell_sets{64u};         // 1..128
    bool check_header{true};         // leading 4 KiB {magic, seq, len, rank, op_tag} frame
    bool allow_self_rank{false};     // true ONLY for single-rank loopback unit tests (§11)
    bool enable_heartbeat{true};     // false only for dead-host fault tests
    uint32_t wait_lines{kBridgeCommBellLines};
    uint32_t wait_pause[4]{16u, 3u, 4096u, 200000u};
    uint32_t beat_us{2000u};
    uint32_t mark_timeout_ms{2000u};
    uint32_t land_timeout_ms{2000u};
    uint32_t xchg_timeout_ms{2000u};
    uint32_t abort_timeout_ms{250u};
    uint64_t group_id{1u};           // Non-zero group identity validated in handshake & every frame
    uint64_t build_id{0u};           // 0 = AgxCommEngine::default_build_id(); override for tests
};

struct CommEngineCounters {
    uint64_t exchanges{0};
    uint64_t gpu_chunks{0};
    uint64_t late_writes{0};
    uint64_t rx_direct{0};
    uint64_t rx_copied{0};
    uint64_t mark_wait_ns{0};
    uint64_t land_wait_ns{0};
    uint64_t xchg_ns{0};
    uint64_t bell_chain_ns{0};
    uint64_t bell_chain_count{0};
    uint32_t max_spins{0};
    uint32_t fail_bits{0};
    int host_error{0};
};

// Callback invoked by AgxCommEngine to record a control stream
// ([comm_copy_words, comm_mark] or [comm_wait, comm_add]) on the bridge's
// shared AGX hardware queue and slot ring with zero Vulkan handoff.
// When `cut_now` is true (after comm_mark), the bridge submits all pending
// spans in one ba_queue_many() ioctl so the host observes out_seq immediately.
// When `cut_now` is false (after comm_wait+add), the control span stays
// queued to coalesce with the following compute span + next comm_copy/mark.
using SubmitControlBatchFn =
    std::function<int(const std::vector<AgxDevice::Dispatch> &dispatches, bool cut_now)>;

// Callback invoked when ring flow control needs the GPU queue drained (reserved
// for error recovery; steady-state pipelining never drains mid-token).
using DrainGpuFn = std::function<int()>;

// MLX-free GPU-direct BoltLink all_sum engine embedded in AgxVulkanBridge.
// Keeps reductions inside the open AGX CDM stream with zero Vulkan handoffs
// and zero per-reduction host synchronization.
class AgxCommEngine {
public:
    // Offline/mock constructor taking a pointer-based exchange callback.
    AgxCommEngine(
        std::shared_ptr<AgxDevice> dev,
        int rank,
        BridgeExchangeFn exchange,
        CommEngineConfig cfg = {});

    // Generic constructor taking a pre-built AgxCommTransport.
    AgxCommEngine(
        std::shared_ptr<AgxDevice> dev,
        int rank,
        std::shared_ptr<AgxCommTransport> transport,
        CommEngineConfig cfg = {});

    // Hardware factory: allocates the shared AGX staging ring first, then opens
    // and DMA-BUF-registers `dev_path` (/dev/tb_xdma*) via AgxXdmaTransport.
    static std::unique_ptr<AgxCommEngine> create_xdma(
        std::shared_ptr<AgxDevice> dev,
        int rank,
        const std::string &dev_path,
        CommEngineConfig cfg = {},
        uint32_t sync_timeout_ms = 15000u,
        AgxXdmaTransport::SysOps sys_ops = {});

    ~AgxCommEngine();

    AgxCommEngine(const AgxCommEngine &) = delete;
    AgxCommEngine &operator=(const AgxCommEngine &) = delete;

    int rank() const { return rank_; }
    const CommEngineConfig &config() const { return cfg_; }
    static uint64_t default_build_id() noexcept;
    uint64_t build_id() const noexcept { return effective_build_id_; }

    // Exchange startup identity frame ({magic, proto_version, group_id, rank,
    // build_id, pack_hash}) with the peer before any collective runs.
    // Returns 0 if both ranks match, -1 (and latches EPROTO/errno) on mismatch.
    int perform_handshake(uint32_t timeout_ms = 0u);

    // Allocate the next monotonic logical collective call_id (advances even on
    // local refusal so ranks can never silently join shifted collectives).
    uint64_t allocate_call_id();

    // Enqueues an asynchronous GPU-direct all_sum over already-mapped GPU VAs.
    // Returns 0 on success, -1 on error (or unsupported dtype/geometry).
    int enqueue_all_sum_va(
        uint64_t in_va,
        uint64_t out_va,
        size_t elem_count,
        int mlx_agx_dtype,
        const SubmitControlBatchFn &submit_control,
        const DrainGpuFn &drain_gpu,
        uint64_t call_id = 0u);

    // Enqueues an asynchronous GPU-direct two-rank all_gather over already-mapped
    // GPU VAs: rank 0 lands at out_va[0..in_bytes), rank 1 at out_va[in_bytes..2*in_bytes).
    // Requires in_bytes % 2 == 0. Returns 0 on success, -1 on error.
    int enqueue_all_gather_va(
        uint64_t in_va,
        uint64_t out_va,
        size_t in_bytes,
        const SubmitControlBatchFn &submit_control,
        const DrainGpuFn &drain_gpu,
        int mlx_agx_dtype = MLX_AGX_DTYPE_UNKNOWN,
        uint64_t call_id = 0u);

    // Wait for worker thread up to last enqueued sequence and check for GPU/host faults.
    // Call after the AGX GPU queue has been drained. Returns 0 if clean, -1 on fault.
    int check_after_drain();

    // Non-blocking fault check (true if either host transport or GPU control page faulted).
    bool has_fault() const noexcept;

    // Record a fatal external fault (e.g. failed chunk submission) and wake waiters (§8).
    void abort_fault(int err);

    // Fail-closed AND send a bounded abort frame so the peer also terminates cleanly (B.3).
    void abort_pair(int err, uint64_t call_id = 0u);

    CommEngineCounters counters() const;
    void stop();

private:
    struct WorkItem {
        uint64_t seq;
        uint32_t slot_idx;
        uint32_t bell_idx;
        uint32_t word_count;
        uint32_t payload_bytes;
        uint32_t wire_bytes;
        uint32_t op_tag;
        uint64_t collective_id;
        uint64_t logical_bytes;
        uint64_t chunk_offset;
    };

    struct PrivateTag {};
    AgxCommEngine(PrivateTag, std::shared_ptr<AgxDevice> dev, int rank, CommEngineConfig cfg);
    void init_staging();
    void start_threads(std::shared_ptr<AgxCommTransport> transport);
    int run_handshake_on(AgxCommTransport &transport, uint32_t timeout_ms);
    void send_abort_frame_best_effort(
        int err,
        uint64_t call_id,
        bool has_prepost = false,
        size_t prepost_rx_off = 0u,
        uint32_t prepost_len = 0u);

    void worker_loop();
    void heartbeat_loop();
    void ring_doorbell(uint32_t bell_idx, uint32_t value);
    void record_host_error(int err);

    std::shared_ptr<AgxDevice> dev_;
    int rank_{0};
    std::shared_ptr<AgxCommTransport> transport_;
    CommEngineConfig cfg_;
    uint64_t effective_build_id_{0};
    std::array<uint32_t, 8> pack_hash_{};

    AgxBuffer staging_{};
    size_t tx_off_{0};
    size_t rx_off_{0};
    size_t ctrl_off_{0};
    size_t bell_off_{0};
    size_t esc_off_{0};
    size_t esc_slot_bytes_{0};

    uint64_t next_seq_{1};
    uint64_t next_collective_id_{1};
    uint64_t completed_seq_{0};

    mutable std::mutex mu_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    std::deque<WorkItem> queue_;
    bool stopping_{false};
    bool handshake_in_progress_{false};
    bool abort_pending_{false};
    bool abort_sent_{false};
    int abort_err_{0};
    uint64_t abort_call_id_{0};
    std::atomic<bool> stopping_atomic_{false};

    std::atomic<bool> stop_beat_{false};
    std::atomic<uint64_t> exchanges_{0};
    std::atomic<uint64_t> gpu_chunks_{0};
    std::atomic<uint64_t> late_writes_{0};
    std::atomic<uint64_t> rx_direct_{0};
    std::atomic<uint64_t> rx_copied_{0};
    std::atomic<uint64_t> mark_wait_ns_{0};
    std::atomic<uint64_t> land_wait_ns_{0};
    std::atomic<uint64_t> xchg_ns_{0};
    std::atomic<uint64_t> bell_chain_ns_{0};
    std::atomic<uint64_t> bell_chain_count_{0};
    std::atomic<int> host_error_{0};

    std::thread worker_;
    std::thread heartbeat_;
};

} // namespace mlx_agx
