// SPDX-License-Identifier: MIT
#include "agx_comm_engine.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace mlx_agx {

namespace {

using Clock = std::chrono::steady_clock;

inline uint32_t atomic_load_u32(const uint32_t *p)
{
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
}

inline void atomic_store_u32(uint32_t *p, uint32_t v)
{
    __atomic_store_n(p, v, __ATOMIC_RELEASE);
}

const char *add_kernel_for_dtype(int dtype)
{
    switch (dtype) {
    case MLX_AGX_DTYPE_F32:  return "comm_add_f32";
    case MLX_AGX_DTYPE_BF16: return "comm_add_bf16";
    case MLX_AGX_DTYPE_F16:  return "comm_add_f16";
    default: return nullptr;
    }
}

size_t bytes_for_dtype(int dtype)
{
    switch (dtype) {
    case MLX_AGX_DTYPE_F32:  return 4u;
    case MLX_AGX_DTYPE_BF16:
    case MLX_AGX_DTYPE_F16:  return 2u;
    default: return 0u;
    }
}

} // namespace

uint64_t AgxCommEngine::default_build_id() noexcept
{
#ifndef MLX_AGX_BUILD_ID
#define MLX_AGX_BUILD_ID "abi2-proto3-adx3"
#endif
    uint64_t h = 14695981039346656037ull;
    auto mix_byte = [&](uint8_t b) {
        h ^= static_cast<uint64_t>(b);
        h *= 1099511628211ull;
    };
    auto mix_u64 = [&](uint64_t v) {
        for (int i = 0; i < 8; ++i) {
            mix_byte(static_cast<uint8_t>((v >> (i * 8)) & 0xffu));
        }
    };
    for (const char *p = MLX_AGX_BUILD_ID; *p != '\0'; ++p) {
        mix_byte(static_cast<uint8_t>(*p));
    }
    mix_u64(MLX_AGX_BRIDGE_ABI_VERSION);
    mix_u64(sizeof(struct MlxAgxBridgeV1));
    mix_u64(sizeof(struct MlxAgxBridgeStats));
    mix_u64(kBridgeCommProtoVersion);
    mix_u64(kBridgeCommHeaderMagic);
    return h ? h : 1ull;
}

AgxCommEngine::AgxCommEngine(
    PrivateTag,
    std::shared_ptr<AgxDevice> dev,
    int rank,
    CommEngineConfig cfg)
    : dev_(std::move(dev)), rank_(rank), cfg_(cfg)
{
    if (!dev_ || (rank_ != 0 && rank_ != 1)) {
        throw std::invalid_argument("mlx-agx comm engine: invalid device or rank");
    }
    if (cfg_.group_id == 0u) {
        throw std::invalid_argument("mlx-agx comm engine: group_id must be non-zero");
    }
    effective_build_id_ = cfg_.build_id ? cfg_.build_id : default_build_id();
    pack_hash_ = dev_->pack_hash();
    if (cfg_.slot_bytes < kBridgeCommPageBytes || (cfg_.slot_bytes % kBridgeCommPageBytes) != 0 ||
        cfg_.slot_bytes > 262144u || cfg_.ring_slots < 2u || cfg_.ring_slots > 64u ||
        cfg_.bell_sets < 1u || cfg_.bell_sets > 128u || cfg_.wait_lines < 1u ||
        cfg_.wait_lines > kBridgeCommBellLines) {
        throw std::invalid_argument("mlx-agx comm engine: invalid staging ring geometry");
    }
    if (cfg_.check_header && cfg_.slot_bytes <= kBridgeCommHeaderBytes) {
        throw std::invalid_argument("mlx-agx comm engine: slot_bytes must exceed check header size");
    }
}

AgxCommEngine::AgxCommEngine(
    std::shared_ptr<AgxDevice> dev,
    int rank,
    BridgeExchangeFn exchange,
    CommEngineConfig cfg)
    : AgxCommEngine(
          std::move(dev),
          rank,
          std::make_shared<AgxCallbackCommTransport>(std::move(exchange)),
          cfg)
{
}

AgxCommEngine::AgxCommEngine(
    std::shared_ptr<AgxDevice> dev,
    int rank,
    std::shared_ptr<AgxCommTransport> transport,
    CommEngineConfig cfg)
    : AgxCommEngine(PrivateTag{}, std::move(dev), rank, cfg)
{
    if (!transport) {
        throw std::invalid_argument("mlx-agx comm engine: null transport");
    }
    init_staging();
    start_threads(std::move(transport));
}

std::unique_ptr<AgxCommEngine> AgxCommEngine::create_xdma(
    std::shared_ptr<AgxDevice> dev,
    int rank,
    const std::string &dev_path,
    CommEngineConfig cfg,
    uint32_t sync_timeout_ms,
    AgxXdmaTransport::SysOps sys_ops)
{
    if (!cfg.check_header) {
        throw std::invalid_argument(
            "mlx-agx comm engine: checked framing (check_header=true) is mandatory on hardware XDMA transport");
    }
    auto engine = std::unique_ptr<AgxCommEngine>(
        new AgxCommEngine(PrivateTag{}, std::move(dev), rank, cfg));
    engine->init_staging();
    try {
        // Register the TX+RX rings (ctrl_off_ == 2 * ring_slots * slot_bytes).
        auto xdma = AgxXdmaTransport::open_and_register(
            dev_path,
            engine->dev_->drm_fd(),
            engine->staging_.handle,
            static_cast<uint64_t>(engine->ctrl_off_),
            sync_timeout_ms,
            std::move(sys_ops));
        if (engine->run_handshake_on(*xdma, sync_timeout_ms) != 0) {
            xdma->close();
            throw std::runtime_error(
                "mlx-agx comm engine: startup peer identity handshake failed "
                "(build, pack, protocol, group_id, or rank mismatch)");
        }
        engine->start_threads(std::move(xdma));
    } catch (...) {
        engine->stop();
        throw;
    }
    return engine;
}

void AgxCommEngine::init_staging()
{
    const size_t ring_bytes = static_cast<size_t>(cfg_.ring_slots) * cfg_.slot_bytes;
    tx_off_ = 0;
    rx_off_ = ring_bytes;
    ctrl_off_ = 2u * ring_bytes;
    bell_off_ = ctrl_off_ + kBridgeCommPageBytes;
    const size_t max_words_per_slot = cfg_.slot_bytes / sizeof(uint32_t);
    const size_t max_wgs_per_slot = (max_words_per_slot + 31u) / 32u;
    esc_slot_bytes_ = ((std::max<size_t>(1u, max_wgs_per_slot) * 2u * sizeof(uint32_t)) + 63u) & ~size_t{63};
    esc_off_ = bell_off_ + static_cast<size_t>(cfg_.bell_sets) * kBridgeCommBellSetBytes;
    const size_t total_bytes =
        esc_off_ + static_cast<size_t>(cfg_.ring_slots) * esc_slot_bytes_;

    staging_ = dev_->alloc_shared(total_bytes);
    std::memset(staging_.cpu, 0, total_bytes);

    // Pre-fill the entire TX ring with BD_EMPTY sentinel once at init; worker_loop
    // refills each TX slot right after its exchange completes so enqueue_all_sum_va
    // never needs a mid-token GPU drain to safely recycle slots.
    auto *tx_all = static_cast<uint32_t *>(staging_.cpu);
    for (size_t i = 0; i < ring_bytes / sizeof(uint32_t); ++i) {
        atomic_store_u32(&tx_all[i], kBridgeCommEmptyWord);
    }

    // Doorbells start half a turn away from seq=1 so none reads as rung.
    // OUT_SEQ is compared by modular order, so it starts at 0 (one before
    // seq=1), matching agx-mesh d9c2ec3 ("Wait for the first GPU mark").
    const uint32_t idle = 0x80000001u;
    auto *ctrl = reinterpret_cast<uint32_t *>(static_cast<uint8_t *>(staging_.cpu) + ctrl_off_);
    atomic_store_u32(&ctrl[kBridgeCtrlOutSeq], 0u);
    atomic_store_u32(&ctrl[kBridgeCtrlHot], 1u);
    atomic_store_u32(&ctrl[kBridgeCtrlZero], 0u);

    auto *bells = reinterpret_cast<uint32_t *>(static_cast<uint8_t *>(staging_.cpu) + bell_off_);
    const size_t bell_words =
        (static_cast<size_t>(cfg_.bell_sets) * kBridgeCommBellSetBytes) / sizeof(uint32_t);
    for (size_t i = 0; i < bell_words; ++i) {
        atomic_store_u32(&bells[i], idle);
    }
}

void AgxCommEngine::start_threads(std::shared_ptr<AgxCommTransport> transport)
{
    transport_ = std::move(transport);
    worker_ = std::thread(&AgxCommEngine::worker_loop, this);
    if (cfg_.enable_heartbeat) {
        heartbeat_ = std::thread(&AgxCommEngine::heartbeat_loop, this);
    }
}

AgxCommEngine::~AgxCommEngine()
{
    stop();
}

void AgxCommEngine::stop()
{
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (stopping_) {
            return;
        }
        stopping_ = true;
        stopping_atomic_.store(true, std::memory_order_release);
    }
    cv_work_.notify_all();
    cv_done_.notify_all();

    if (worker_.joinable()) {
        worker_.join();
    }
    stop_beat_.store(true, std::memory_order_release);
    if (heartbeat_.joinable()) {
        heartbeat_.join();
    }
    if (transport_) {
        try {
            transport_->close();
        } catch (...) {
        }
        transport_.reset();
    }
    if (dev_) {
        try {
            dev_->drain();
        } catch (...) {
        }
        if (staging_.cpu) {
            (void)dev_->try_free_shared(staging_);
        }
    }
}

void AgxCommEngine::ring_doorbell(uint32_t bell_idx, uint32_t value)
{
    auto *base = reinterpret_cast<uint32_t *>(
        static_cast<uint8_t *>(staging_.cpu) + bell_off_ +
        static_cast<size_t>(bell_idx) * kBridgeCommBellSetBytes);
    for (uint32_t k = 0; k < kBridgeCommBellLines; ++k) {
        atomic_store_u32(&base[k * 32u], value);
    }
}

void AgxCommEngine::record_host_error(int err)
{
    int expected = 0;
    host_error_.compare_exchange_strong(expected, err, std::memory_order_acq_rel);
}

void AgxCommEngine::heartbeat_loop()
{
    uint32_t beat = 1u;
    while (!stop_beat_.load(std::memory_order_acquire)) {
        for (uint32_t s = 0; s < cfg_.bell_sets; ++s) {
            auto *base = reinterpret_cast<uint32_t *>(
                static_cast<uint8_t *>(staging_.cpu) + bell_off_ +
                static_cast<size_t>(s) * kBridgeCommBellSetBytes);
            for (uint32_t k = 0; k < kBridgeCommBellLines; ++k) {
                atomic_store_u32(&base[k * 32u + 1u], beat);
            }
        }
        ++beat;
        std::this_thread::sleep_for(std::chrono::microseconds(cfg_.beat_us));
    }
}

int AgxCommEngine::run_handshake_on(AgxCommTransport &transport, uint32_t timeout_ms)
{
    auto *base_bytes = static_cast<uint8_t *>(staging_.cpu);
    uint8_t *tx_slot = base_bytes + tx_off_;
    uint8_t *rx_slot = base_bytes + rx_off_;
    std::memset(tx_slot, 0, kBridgeCommHeaderBytes);
    std::memset(rx_slot, 0, kBridgeCommHeaderBytes);

    auto *tx_hdr = reinterpret_cast<uint32_t *>(tx_slot);
    tx_hdr[0] = kBridgeCommHandshakeMagic;
    tx_hdr[1] = kBridgeCommProtoVersion;
    tx_hdr[2] = kBridgeCommHeaderMagic;
    tx_hdr[3] = static_cast<uint32_t>(rank_);
    tx_hdr[4] = static_cast<uint32_t>(cfg_.group_id & 0xffffffffu);
    tx_hdr[5] = static_cast<uint32_t>(cfg_.group_id >> 32);
    tx_hdr[6] = static_cast<uint32_t>(effective_build_id_ & 0xffffffffu);
    tx_hdr[7] = static_cast<uint32_t>(effective_build_id_ >> 32);
    for (size_t i = 0; i < 8u; ++i) {
        tx_hdr[8u + i] = pack_hash_[i];
    }
    tx_hdr[16] = cfg_.check_header ? 1u : 0u;

    CommExchangeReq req{};
    req.tx_off = tx_off_;
    req.rx_off = rx_off_;
    req.len = kBridgeCommHeaderBytes;
    req.timeout_ms = timeout_ms ? timeout_ms : cfg_.xchg_timeout_ms;

    const int rc = transport.exchange(req, staging_.cpu, nullptr);
    // Refill slot 0 TX header/payload words back to sentinel state.
    auto *tx_words = reinterpret_cast<uint32_t *>(tx_slot);
    for (size_t i = 0; i < cfg_.slot_bytes / sizeof(uint32_t); ++i) {
        atomic_store_u32(&tx_words[i], kBridgeCommEmptyWord);
    }
    if (rc != 0) {
        const int err = -rc > 0 ? -rc : EIO;
        record_host_error(err);
        std::fprintf(
            stderr,
            "[mlx-agx] startup handshake exchange failed: err=%d (%s)\n",
            err,
            std::strerror(err));
        return -1;
    }

    const auto *rx_hdr = reinterpret_cast<const uint32_t *>(rx_slot);
    const uint32_t expected_peer_rank =
        cfg_.allow_self_rank ? static_cast<uint32_t>(rank_) : static_cast<uint32_t>(1 - rank_);
    const uint64_t rx_group =
        static_cast<uint64_t>(rx_hdr[4]) | (static_cast<uint64_t>(rx_hdr[5]) << 32);
    const uint64_t rx_build =
        static_cast<uint64_t>(rx_hdr[6]) | (static_cast<uint64_t>(rx_hdr[7]) << 32);
    bool pack_match = true;
    for (size_t i = 0; i < 8u; ++i) {
        if (rx_hdr[8u + i] != pack_hash_[i]) {
            pack_match = false;
            break;
        }
    }
    const uint32_t rx_check_header = rx_hdr[16];
    const uint32_t local_check_header = cfg_.check_header ? 1u : 0u;
    if (rx_hdr[0] != kBridgeCommHandshakeMagic || rx_hdr[1] != kBridgeCommProtoVersion ||
        rx_hdr[2] != kBridgeCommHeaderMagic || rx_hdr[3] != expected_peer_rank ||
        rx_group != cfg_.group_id || rx_build != effective_build_id_ || !pack_match ||
        local_check_header != 1u || rx_check_header != 1u) {
        record_host_error(EPROTO);
        std::fprintf(
            stderr,
            "[mlx-agx] startup peer mismatch: magic=0x%08x(exp 0x%08x) proto=%u(exp %u) "
            "data_magic=0x%08x(exp 0x%08x) peer_rank=%u(exp %u) group=%llu(exp %llu) "
            "build=0x%016llx(exp 0x%016llx) pack_match=%d check_header=%u(local=%u,req=1)\n",
            rx_hdr[0], kBridgeCommHandshakeMagic,
            rx_hdr[1], kBridgeCommProtoVersion,
            rx_hdr[2], kBridgeCommHeaderMagic,
            rx_hdr[3], expected_peer_rank,
            static_cast<unsigned long long>(rx_group),
            static_cast<unsigned long long>(cfg_.group_id),
            static_cast<unsigned long long>(rx_build),
            static_cast<unsigned long long>(effective_build_id_),
            pack_match ? 1 : 0,
            rx_check_header,
            local_check_header);
        return -1;
    }
    return 0;
}

int AgxCommEngine::perform_handshake(uint32_t timeout_ms)
{
    std::unique_lock<std::mutex> lk(mu_);
    if (stopping_ || !transport_ || next_seq_ != 1u || !queue_.empty() ||
        host_error_.load(std::memory_order_acquire) != 0) {
        return -1;
    }
    handshake_in_progress_ = true;
    auto tr = transport_;
    lk.unlock();

    struct ClearGuard {
        AgxCommEngine *self;
        ~ClearGuard() {
            {
                std::lock_guard<std::mutex> glk(self->mu_);
                self->handshake_in_progress_ = false;
            }
            self->cv_work_.notify_all();
        }
    } guard{this};

    return run_handshake_on(*tr, timeout_ms);
}

uint64_t AgxCommEngine::allocate_call_id()
{
    std::lock_guard<std::mutex> lk(mu_);
    return next_collective_id_++;
}

void AgxCommEngine::send_abort_frame_best_effort(
    int err,
    uint64_t call_id,
    bool has_prepost,
    size_t prepost_rx_off,
    uint32_t prepost_len)
{
    if (!transport_ || !staging_.cpu || !cfg_.check_header) {
        return;
    }
    size_t rx_target = rx_off_;
    uint32_t abort_len = kBridgeCommHeaderBytes;
    if (has_prepost && prepost_len >= kBridgeCommHeaderBytes &&
        prepost_len <= cfg_.slot_bytes) {
        rx_target = prepost_rx_off;
        abort_len = prepost_len;
    }
    auto *base_bytes = static_cast<uint8_t *>(staging_.cpu);
    uint8_t *tx_slot = base_bytes + tx_off_;
    std::memset(tx_slot, 0, abort_len);
    auto *hdr = reinterpret_cast<uint32_t *>(tx_slot);
    hdr[0] = kBridgeCommAbortMagic;
    hdr[1] = 0u;
    hdr[2] = 0u;
    hdr[3] = static_cast<uint32_t>(rank_);
    hdr[4] = static_cast<uint32_t>(err > 0 ? err : EIO);
    hdr[5] = kBridgeCommProtoVersion;
    hdr[6] = static_cast<uint32_t>(call_id & 0xffffffffu);
    hdr[7] = static_cast<uint32_t>(call_id >> 32);
    hdr[12] = static_cast<uint32_t>(cfg_.group_id & 0xffffffffu);
    hdr[13] = static_cast<uint32_t>(cfg_.group_id >> 32);

    CommExchangeReq req{};
    req.tx_off = tx_off_;
    req.rx_off = rx_target;
    req.len = abort_len;
    req.has_next = false;
    req.timeout_ms = std::min(cfg_.xchg_timeout_ms, cfg_.abort_timeout_ms);
    (void)transport_->exchange(req, staging_.cpu, nullptr);
}

void AgxCommEngine::worker_loop()
{
    auto *base_bytes = static_cast<uint8_t *>(staging_.cpu);
    auto *ctrl = reinterpret_cast<uint32_t *>(base_bytes + ctrl_off_);
    const uint32_t hdr_bytes = cfg_.check_header ? kBridgeCommHeaderBytes : 0u;
    bool prev_had_next = false;
    bool has_prepost = false;
    size_t prepost_rx_off = 0u;
    uint32_t prepost_len = 0u;
    Clock::time_point prev_bell_tp{};

    auto cancel_all_queued = [&](int err) {
        record_host_error(err);
        std::vector<WorkItem> remaining;
        {
            std::lock_guard<std::mutex> lk(mu_);
            while (!queue_.empty()) {
                remaining.push_back(queue_.front());
                if (queue_.front().seq > completed_seq_) {
                    completed_seq_ = queue_.front().seq;
                }
                queue_.pop_front();
            }
        }
        for (const auto &rem : remaining) {
            ring_doorbell(rem.bell_idx, static_cast<uint32_t>(rem.seq) + 1u);
        }
        cv_done_.notify_all();
    };

    for (;;) {
        WorkItem item{};
        bool do_abort = false;
        int ab_err = 0;
        uint64_t ab_call = 0;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_work_.wait(lk, [&]() {
                if (handshake_in_progress_) return false;
                return stopping_ || !queue_.empty() || (abort_pending_ && !abort_sent_);
            });
            if (abort_pending_ && !abort_sent_) {
                abort_sent_ = true;
                do_abort = true;
                ab_err = abort_err_;
                ab_call = abort_call_id_;
            } else if (stopping_) {
                lk.unlock();
                cancel_all_queued(ECANCELED);
                return;
            } else {
                item = queue_.front();
            }
        }
        if (do_abort) {
            send_abort_frame_best_effort(ab_err, ab_call, has_prepost, prepost_rx_off, prepost_len);
            has_prepost = false;
            prepost_rx_off = 0u;
            prepost_len = 0u;
            cancel_all_queued(ab_err);
            continue;
        }

        const uint32_t seq32 = static_cast<uint32_t>(item.seq);
        auto fail_and_release = [&](int err) {
            record_host_error(err);
            ring_doorbell(item.bell_idx, seq32 + 1u);
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (!queue_.empty() && queue_.front().seq == item.seq) {
                    queue_.pop_front();
                }
                if (item.seq > completed_seq_) {
                    completed_seq_ = item.seq;
                }
            }
            cv_done_.notify_all();
        };

        if (host_error_.load(std::memory_order_acquire) != 0) {
            fail_and_release(host_error_.load(std::memory_order_acquire));
            continue;
        }

        // 1. Wait for GPU comm_mark to publish seq on the control page.
        const auto t_mark0 = Clock::now();
        const auto mark_deadline = t_mark0 + std::chrono::milliseconds(cfg_.mark_timeout_ms);
        bool saw_mark = false;
        bool gpu_failed = false;
        while (Clock::now() < mark_deadline) {
            if (stopping_atomic_.load(std::memory_order_acquire)) {
                cancel_all_queued(ECANCELED);
                return;
            }
            if ((atomic_load_u32(&ctrl[kBridgeCtrlFail]) |
             atomic_load_u32(&ctrl[kBridgeCtrlStaleFail])) != 0u) {
                fail_and_release(EIO);
                gpu_failed = true;
                break;
            }
            const uint32_t cur = atomic_load_u32(&ctrl[kBridgeCtrlOutSeq]);
            if (cur - seq32 < 0x40000000u) {
                saw_mark = true;
                break;
            }
            std::this_thread::yield();
        }
        const auto t_mark1 = Clock::now();
        if (gpu_failed) continue;
        if (!saw_mark) {
            fail_and_release(ETIMEDOUT);
            continue;
        }
        mark_wait_ns_.fetch_add(
            static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(t_mark1 - t_mark0).count()),
            std::memory_order_relaxed);
        if (prev_had_next) {
            bell_chain_ns_.fetch_add(
                static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(t_mark1 - prev_bell_tp).count()),
                std::memory_order_relaxed);
            bell_chain_count_.fetch_add(1, std::memory_order_relaxed);
        }

        // 2. Scan TX payload words until every BD_EMPTY sentinel is overwritten.
        const size_t tx_slot_off = tx_off_ + static_cast<size_t>(item.slot_idx) * cfg_.slot_bytes;
        const size_t rx_slot_off = rx_off_ + static_cast<size_t>(item.slot_idx) * cfg_.slot_bytes;
        uint8_t *tx_slot = base_bytes + tx_slot_off;
        uint8_t *rx_slot = base_bytes + rx_slot_off;
        auto *tx_words = reinterpret_cast<uint32_t *>(tx_slot + hdr_bytes);

        const auto land_deadline = Clock::now() + std::chrono::milliseconds(cfg_.land_timeout_ms);
        bool first_scan = true;
        bool landed = false;
        while (Clock::now() < land_deadline) {
            if (stopping_atomic_.load(std::memory_order_acquire)) {
                cancel_all_queued(ECANCELED);
                return;
            }
            if ((atomic_load_u32(&ctrl[kBridgeCtrlFail]) |
             atomic_load_u32(&ctrl[kBridgeCtrlStaleFail])) != 0u) {
                fail_and_release(EIO);
                gpu_failed = true;
                break;
            }
            bool any_empty = false;
            for (uint32_t i = 0; i < item.word_count; ++i) {
                if (atomic_load_u32(&tx_words[i]) == kBridgeCommEmptyWord) {
                    any_empty = true;
                    break;
                }
            }
            if (!any_empty) {
                landed = true;
                break;
            }
            if (first_scan) {
                late_writes_.fetch_add(1, std::memory_order_relaxed);
                first_scan = false;
            }
            std::this_thread::yield();
        }
        const auto t_land1 = Clock::now();
        if (gpu_failed) continue;
        if (!landed) {
            fail_and_release(ETIMEDOUT);
            continue;
        }
        // Restore any literal 0x7fc0dead words escaped by comm_copy_tx (§9).
        auto *esc_slot = reinterpret_cast<uint32_t *>(
            base_bytes + esc_off_ + static_cast<size_t>(item.slot_idx) * esc_slot_bytes_);
        for (uint32_t i = 0; i < item.word_count; ++i) {
            if (atomic_load_u32(&tx_words[i]) != 0x7fc00000u) {
                continue;
            }
            const uint32_t wg = i >> 5;
            bool esc_ready = false;
            while (Clock::now() < land_deadline) {
                if (stopping_atomic_.load(std::memory_order_acquire)) {
                    cancel_all_queued(ECANCELED);
                    return;
                }
                if (atomic_load_u32(&esc_slot[wg * 2u + 1u]) == seq32) {
                    esc_ready = true;
                    break;
                }
                if ((atomic_load_u32(&ctrl[kBridgeCtrlFail]) |
             atomic_load_u32(&ctrl[kBridgeCtrlStaleFail])) != 0u) {
                    fail_and_release(EIO);
                    gpu_failed = true;
                    break;
                }
                std::this_thread::yield();
            }
            if (gpu_failed) break;
            if (!esc_ready) {
                fail_and_release(ETIMEDOUT);
                landed = false;
                break;
            }
            const uint32_t mask = atomic_load_u32(&esc_slot[wg * 2u]);
            if ((mask >> (i & 31u)) & 1u) {
                atomic_store_u32(&tx_words[i], kBridgeCommEmptyWord);
            }
        }
        if (gpu_failed || !landed) continue;
        land_wait_ns_.fetch_add(
            static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(t_land1 - t_mark1).count()),
            std::memory_order_relaxed);

        // 3. Populate optional v3 check-mode header frame and peek next item for RX pre-posting.
        if (cfg_.check_header) {
            std::memset(tx_slot, 0, kBridgeCommHeaderBytes);
            auto *hdr = reinterpret_cast<uint32_t *>(tx_slot);
            hdr[0] = kBridgeCommHeaderMagic;
            hdr[1] = seq32;
            hdr[2] = item.payload_bytes;
            hdr[3] = static_cast<uint32_t>(rank_);
            hdr[4] = item.op_tag;
            hdr[5] = kBridgeCommProtoVersion;
            hdr[6] = static_cast<uint32_t>(item.collective_id & 0xffffffffu);
            hdr[7] = static_cast<uint32_t>(item.collective_id >> 32);
            hdr[8] = static_cast<uint32_t>(item.logical_bytes & 0xffffffffu);
            hdr[9] = static_cast<uint32_t>(item.logical_bytes >> 32);
            hdr[10] = static_cast<uint32_t>(item.chunk_offset & 0xffffffffu);
            hdr[11] = static_cast<uint32_t>(item.chunk_offset >> 32);
            hdr[12] = static_cast<uint32_t>(cfg_.group_id & 0xffffffffu);
            hdr[13] = static_cast<uint32_t>(cfg_.group_id >> 32);
            hdr[14] = static_cast<uint32_t>(effective_build_id_ & 0xffffffffu);
            hdr[15] = static_cast<uint32_t>(effective_build_id_ >> 32);
            for (size_t i = 0; i < 8u; ++i) {
                hdr[16u + i] = pack_hash_[i];
            }
        }

        CommExchangeReq req{};
        req.tx_off = tx_slot_off;
        req.rx_off = rx_slot_off;
        req.len = item.wire_bytes;
        req.timeout_ms = cfg_.xchg_timeout_ms;
        {
            std::lock_guard<std::mutex> lk(mu_);
            // Pre-post the following receive target when already queued (safe because
            // ring_slots >= 2 guarantees next.slot_idx != item.slot_idx, and GPU FIFO
            // guarantees comm_mark(item.seq) ran strictly after comm_add(item.seq - 1)).
            if (queue_.size() > 1u) {
                const WorkItem &next = queue_[1];
                if (next.slot_idx != item.slot_idx) {
                    req.has_next = true;
                    req.next_rx_off = rx_off_ + static_cast<size_t>(next.slot_idx) * cfg_.slot_bytes;
                    req.next_len = next.wire_bytes;
                }
            }
        }

        CommExchangeStats xstats{};
        const auto t_xchg0 = Clock::now();
        const int rc = transport_->exchange(req, staging_.cpu, &xstats);
        const auto t_xchg1 = Clock::now();
        if (rc != 0) {
            has_prepost = false;
            prepost_rx_off = 0u;
            prepost_len = 0u;
            fail_and_release(-rc > 0 ? -rc : EIO);
            continue;
        }
        has_prepost = req.has_next;
        prepost_rx_off = req.has_next ? req.next_rx_off : 0u;
        prepost_len = req.has_next ? req.next_len : 0u;
        xchg_ns_.fetch_add(
            static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(t_xchg1 - t_xchg0).count()),
            std::memory_order_relaxed);
        if (cfg_.check_header) {
            const auto *rx_hdr = reinterpret_cast<const uint32_t *>(rx_slot);
            if (rx_hdr[0] == kBridgeCommAbortMagic) {
                const uint64_t rx_call =
                    static_cast<uint64_t>(rx_hdr[6]) | (static_cast<uint64_t>(rx_hdr[7]) << 32);
                const uint64_t rx_grp =
                    static_cast<uint64_t>(rx_hdr[12]) | (static_cast<uint64_t>(rx_hdr[13]) << 32);
                std::fprintf(
                    stderr,
                    "[mlx-agx] peer rank %u aborted pair (peer_err=%u call_id=%llu group_id=%llu)\n",
                    rx_hdr[3],
                    rx_hdr[4],
                    static_cast<unsigned long long>(rx_call),
                    static_cast<unsigned long long>(rx_grp));
                fail_and_release(ECONNABORTED);
                continue;
            }
            const uint32_t expected_peer_rank =
                cfg_.allow_self_rank ? static_cast<uint32_t>(rank_) : static_cast<uint32_t>(1 - rank_);
            const uint64_t rx_coll_id =
                static_cast<uint64_t>(rx_hdr[6]) | (static_cast<uint64_t>(rx_hdr[7]) << 32);
            const uint64_t rx_logical_bytes =
                static_cast<uint64_t>(rx_hdr[8]) | (static_cast<uint64_t>(rx_hdr[9]) << 32);
            const uint64_t rx_chunk_offset =
                static_cast<uint64_t>(rx_hdr[10]) | (static_cast<uint64_t>(rx_hdr[11]) << 32);
            const uint64_t rx_group_id =
                static_cast<uint64_t>(rx_hdr[12]) | (static_cast<uint64_t>(rx_hdr[13]) << 32);
            const uint64_t rx_build_id =
                static_cast<uint64_t>(rx_hdr[14]) | (static_cast<uint64_t>(rx_hdr[15]) << 32);
            bool pack_match = true;
            for (size_t i = 0; i < 8u; ++i) {
                if (rx_hdr[16u + i] != pack_hash_[i]) {
                    pack_match = false;
                    break;
                }
            }
            if (rx_hdr[0] != kBridgeCommHeaderMagic || rx_hdr[1] != seq32 ||
                rx_hdr[2] != item.payload_bytes || rx_hdr[3] != expected_peer_rank ||
                rx_hdr[4] != item.op_tag || rx_hdr[5] != kBridgeCommProtoVersion ||
                rx_coll_id != item.collective_id ||
                rx_logical_bytes != item.logical_bytes ||
                rx_chunk_offset != item.chunk_offset ||
                rx_group_id != cfg_.group_id ||
                rx_build_id != effective_build_id_ || !pack_match) {
                fail_and_release(EPROTO);
                continue;
            }
        }

        exchanges_.fetch_add(1, std::memory_order_relaxed);
        rx_direct_.fetch_add(xstats.rx_direct, std::memory_order_relaxed);
        rx_copied_.fetch_add(xstats.rx_copied, std::memory_order_relaxed);

        // 4. Ring all 128 fresh doorbell lines so GPU comm_wait wakes up and runs comm_add.
        ring_doorbell(item.bell_idx, seq32);
        prev_bell_tp = Clock::now();
        prev_had_next = req.has_next;

        // 5. Refill TX payload words with BD_EMPTY sentinel while the GPU executes
        // comm_add(seq) / next layer. Because ring_slots >= 2 and GPU comm_wait(seq+1)
        // cannot wake until after this refill completes, the next wrap of this slot
        // is guaranteed to observe BD_EMPTY with zero mid-token GPU drains.
        for (uint32_t i = 0; i < item.word_count; ++i) {
            atomic_store_u32(&tx_words[i], kBridgeCommEmptyWord);
        }

        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!queue_.empty() && queue_.front().seq == item.seq) {
                queue_.pop_front();
            }
            completed_seq_ = item.seq;
        }
        cv_done_.notify_all();
    }
}

int AgxCommEngine::enqueue_all_sum_va(
    uint64_t in_va,
    uint64_t out_va,
    size_t elem_count,
    int mlx_agx_dtype,
    const SubmitControlBatchFn &submit_control,
    const DrainGpuFn & /*drain_gpu*/,
    uint64_t call_id)
{
    const uint64_t collective_id = call_id ? call_id : allocate_call_id();
    if (host_error_.load(std::memory_order_acquire) != 0) {
        return -1;
    }
    if (elem_count == 0u) {
        abort_pair(EINVAL, collective_id);
        return -1;
    }
    if (dev_->capacity() < kBridgeCommMinSlotsAllSum) {
        abort_pair(ENOSPC, collective_id);
        return -1;
    }
    const size_t esize = bytes_for_dtype(mlx_agx_dtype);
    const char *add_kernel = add_kernel_for_dtype(mlx_agx_dtype);
    if (!add_kernel || esize == 0u || !dev_->has_kernel("comm_copy_tx") ||
        !dev_->has_kernel("comm_mark") || !dev_->has_kernel("comm_wait") ||
        !dev_->has_kernel(add_kernel)) {
        abort_pair(EINVAL, collective_id);
        return -1;
    }
    const uint32_t hdr_bytes = cfg_.check_header ? kBridgeCommHeaderBytes : 0u;
    const size_t max_payload_bytes = (cfg_.slot_bytes - hdr_bytes) & ~size_t{3};
    const size_t max_elems = (max_payload_bytes / esize) & ~(esize == 2 ? size_t{1} : size_t{0});
    if (max_elems == 0u) {
        abort_pair(EINVAL, collective_id);
        return -1;
    }

    const uint64_t ctrl_va = staging_.gpu_va + ctrl_off_;
    const uint64_t logical_bytes = static_cast<uint64_t>(elem_count) * static_cast<uint64_t>(esize);

    for (size_t elem_off = 0; elem_off < elem_count;) {
        const size_t chunk_elems = std::min(max_elems, elem_count - elem_off);
        const uint32_t payload_bytes = static_cast<uint32_t>(chunk_elems * esize);
        const uint32_t word_count = (payload_bytes + 3u) / 4u;
        const uint32_t wire_bytes = hdr_bytes + word_count * static_cast<uint32_t>(sizeof(uint32_t));

        const uint64_t seq = next_seq_;
        const uint32_t seq32 = static_cast<uint32_t>(seq);
        const uint32_t slot_idx = static_cast<uint32_t>((seq - 1u) % cfg_.ring_slots);
        const uint32_t bell_idx = static_cast<uint32_t>((seq - 1u) % cfg_.bell_sets);

        // Pipelined ring flow control (zero GPU drains mid-token): keep at least
        // one completed slot between producer and consumer so pre-posting next_rx
        // on seq-1 never overlaps an older GPU comm_add on seq-ring_slots.
        const uint32_t inflight_slots = cfg_.ring_slots > 2u ? (cfg_.ring_slots - 1u) : 1u;
        const uint64_t min_completed_slot = (seq > inflight_slots) ? (seq - inflight_slots) : 0u;
        const uint64_t min_completed_bell = (seq > cfg_.bell_sets) ? (seq - cfg_.bell_sets) : 0u;
        const uint64_t need_completed = std::max(min_completed_slot, min_completed_bell);
        if (need_completed > 0u) {
            std::unique_lock<std::mutex> lk(mu_);
            cv_done_.wait(lk, [&]() { return stopping_ || completed_seq_ >= need_completed; });
            if (stopping_ || host_error_.load(std::memory_order_acquire) != 0) {
                return -1;
            }
        }

        const uint64_t tx_payload_va =
            staging_.gpu_va + tx_off_ + static_cast<size_t>(slot_idx) * cfg_.slot_bytes + hdr_bytes;
        const uint64_t rx_head_va =
            staging_.gpu_va + rx_off_ + static_cast<size_t>(slot_idx) * cfg_.slot_bytes;
        const uint64_t rx_payload_va = rx_head_va + hdr_bytes;
        const uint64_t bell_va =
            staging_.gpu_va + bell_off_ + static_cast<size_t>(bell_idx) * kBridgeCommBellSetBytes;
        const uint64_t esc_va =
            staging_.gpu_va + esc_off_ + static_cast<size_t>(slot_idx) * esc_slot_bytes_;
        const uint64_t chunk_byte_off = elem_off * esize;
        const uint32_t half_count = payload_bytes / 2u;
        const uint32_t flags = cfg_.check_header ? 2u : 0u;

        struct ba_args copy_args{};
        copy_args.buffers[0] = in_va + chunk_byte_off;
        copy_args.buffers[1] = tx_payload_va;
        copy_args.buffers[2] = ctrl_va;
        copy_args.buffers[3] = esc_va;
        copy_args.push[0] = half_count;
        copy_args.push[1] = flags;
        copy_args.push[2] = seq32;
        copy_args.groups[0] = (word_count + 31u) / 32u;
        copy_args.groups[1] = 1u;
        copy_args.groups[2] = 1u;

        struct ba_args mark_args{};
        mark_args.buffers[0] = ctrl_va;
        mark_args.push[0] = 0u;
        mark_args.push[1] = flags;
        mark_args.push[2] = seq32;
        mark_args.groups[0] = 1u;
        mark_args.groups[1] = 1u;
        mark_args.groups[2] = 1u;

        if (submit_control({{"comm_copy_tx", copy_args, true},
                            {"comm_mark", mark_args, true}},
                           /*cut_now=*/true) != 0) {
            return -1;
        }

        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stopping_) {
                return -1;
            }
            ++next_seq_;
            const uint32_t op_tag = (1u << 8) | (static_cast<uint32_t>(mlx_agx_dtype) & 0xffu);
            queue_.push_back(WorkItem{
                seq,
                slot_idx,
                bell_idx,
                word_count,
                payload_bytes,
                wire_bytes,
                op_tag,
                collective_id,
                logical_bytes,
                static_cast<uint64_t>(chunk_byte_off)});
        }
        cv_work_.notify_one();

        struct ba_args wait_args{};
        wait_args.buffers[0] = ctrl_va;
        wait_args.buffers[1] = bell_va;
        wait_args.push[0] = 0u;
        wait_args.push[1] = flags;
        wait_args.push[2] = seq32;
        wait_args.push[3] = cfg_.wait_lines;
        wait_args.push[4] = cfg_.wait_pause[0];
        wait_args.push[5] = cfg_.wait_pause[1];
        wait_args.push[6] = cfg_.wait_pause[2];
        wait_args.push[7] = cfg_.wait_pause[3];
        wait_args.groups[0] = 1u;
        wait_args.groups[1] = 1u;
        wait_args.groups[2] = 1u;

        struct ba_args add_args{};
        add_args.buffers[0] = rx_payload_va;
        add_args.buffers[1] = in_va + chunk_byte_off;
        add_args.buffers[2] = out_va + chunk_byte_off;
        add_args.buffers[3] = ctrl_va;
        add_args.buffers[4] = rx_head_va;
        add_args.push[0] = static_cast<uint32_t>(chunk_elems);
        add_args.push[1] = flags;
        add_args.push[2] = seq32;
        add_args.groups[0] = static_cast<uint32_t>((chunk_elems + 31u) / 32u);
        add_args.groups[1] = 1u;
        add_args.groups[2] = 1u;

        if (submit_control({{"comm_wait", wait_args, true},
                            {add_kernel, add_args, true}},
                           /*cut_now=*/false) != 0) {
            abort_pair(EIO, collective_id);
            return -1;
        }

        gpu_chunks_.fetch_add(1, std::memory_order_relaxed);
        elem_off += chunk_elems;
    }
    return 0;
}

int AgxCommEngine::enqueue_all_gather_va(
    uint64_t in_va,
    uint64_t out_va,
    size_t in_bytes,
    const SubmitControlBatchFn &submit_control,
    const DrainGpuFn & /*drain_gpu*/,
    int mlx_agx_dtype,
    uint64_t call_id)
{
    const uint64_t collective_id = call_id ? call_id : allocate_call_id();
    if (host_error_.load(std::memory_order_acquire) != 0) {
        return -1;
    }
    if (in_bytes == 0u) {
        abort_pair(EINVAL, collective_id);
        return -1;
    }
    if (dev_->capacity() < kBridgeCommMinSlotsAllGather) {
        abort_pair(ENOSPC, collective_id);
        return -1;
    }
    if ((in_bytes % 2u) != 0u) {
        abort_pair(EINVAL, collective_id);
        return -1;
    }
    if (!dev_->has_kernel("comm_copy_tx") || !dev_->has_kernel("comm_copy_raw") ||
        !dev_->has_kernel("comm_mark") || !dev_->has_kernel("comm_wait")) {
        abort_pair(EINVAL, collective_id);
        return -1;
    }
    const uint32_t hdr_bytes = cfg_.check_header ? kBridgeCommHeaderBytes : 0u;
    const size_t max_payload_bytes = (cfg_.slot_bytes - hdr_bytes) & ~size_t{3};
    if (max_payload_bytes == 0u) {
        abort_pair(EINVAL, collective_id);
        return -1;
    }

    const uint64_t ctrl_va = staging_.gpu_va + ctrl_off_;
    const uint64_t logical_bytes = static_cast<uint64_t>(in_bytes);
    const uint64_t self_base_va = out_va + static_cast<uint64_t>(rank_) * in_bytes;
    const uint64_t peer_base_va = out_va + static_cast<uint64_t>(1 - rank_) * in_bytes;

    for (size_t byte_off = 0; byte_off < in_bytes;) {
        const uint32_t payload_bytes =
            static_cast<uint32_t>(std::min(max_payload_bytes, in_bytes - byte_off));
        const uint32_t word_count = (payload_bytes + 3u) / 4u;
        const uint32_t half_count = payload_bytes / 2u;
        const uint32_t wire_bytes = hdr_bytes + word_count * static_cast<uint32_t>(sizeof(uint32_t));

        const uint64_t seq = next_seq_;
        const uint32_t seq32 = static_cast<uint32_t>(seq);
        const uint32_t slot_idx = static_cast<uint32_t>((seq - 1u) % cfg_.ring_slots);
        const uint32_t bell_idx = static_cast<uint32_t>((seq - 1u) % cfg_.bell_sets);

        const uint32_t inflight_slots = cfg_.ring_slots > 2u ? (cfg_.ring_slots - 1u) : 1u;
        const uint64_t min_completed_slot = (seq > inflight_slots) ? (seq - inflight_slots) : 0u;
        const uint64_t min_completed_bell = (seq > cfg_.bell_sets) ? (seq - cfg_.bell_sets) : 0u;
        const uint64_t need_completed = std::max(min_completed_slot, min_completed_bell);
        if (need_completed > 0u) {
            std::unique_lock<std::mutex> lk(mu_);
            cv_done_.wait(lk, [&]() { return stopping_ || completed_seq_ >= need_completed; });
            if (stopping_ || host_error_.load(std::memory_order_acquire) != 0) {
                return -1;
            }
        }

        const uint64_t tx_payload_va =
            staging_.gpu_va + tx_off_ + static_cast<size_t>(slot_idx) * cfg_.slot_bytes + hdr_bytes;
        const uint64_t rx_head_va =
            staging_.gpu_va + rx_off_ + static_cast<size_t>(slot_idx) * cfg_.slot_bytes;
        const uint64_t rx_payload_va = rx_head_va + hdr_bytes;
        const uint64_t bell_va =
            staging_.gpu_va + bell_off_ + static_cast<size_t>(bell_idx) * kBridgeCommBellSetBytes;
        const uint64_t esc_va =
            staging_.gpu_va + esc_off_ + static_cast<size_t>(slot_idx) * esc_slot_bytes_;
        const uint32_t flags = cfg_.check_header ? 2u : 0u;

        struct ba_args copy_tx{};
        copy_tx.buffers[0] = in_va + byte_off;
        copy_tx.buffers[1] = tx_payload_va;
        copy_tx.buffers[2] = ctrl_va;
        copy_tx.buffers[3] = esc_va;
        copy_tx.push[0] = half_count;
        copy_tx.push[1] = flags;
        copy_tx.push[2] = seq32;
        copy_tx.groups[0] = (word_count + 31u) / 32u;
        copy_tx.groups[1] = 1u;
        copy_tx.groups[2] = 1u;

        struct ba_args mark_args{};
        mark_args.buffers[0] = ctrl_va;
        mark_args.push[0] = 0u;
        mark_args.push[1] = flags;
        mark_args.push[2] = seq32;
        mark_args.groups[0] = 1u;
        mark_args.groups[1] = 1u;
        mark_args.groups[2] = 1u;

        if (submit_control({{"comm_copy_tx", copy_tx, true},
                            {"comm_mark", mark_args, true}},
                           /*cut_now=*/true) != 0) {
            return -1;
        }

        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stopping_) {
                return -1;
            }
            ++next_seq_;
            const uint32_t op_tag = (2u << 8) | (static_cast<uint32_t>(mlx_agx_dtype) & 0xffu);
            queue_.push_back(WorkItem{
                seq,
                slot_idx,
                bell_idx,
                word_count,
                payload_bytes,
                wire_bytes,
                op_tag,
                collective_id,
                logical_bytes,
                static_cast<uint64_t>(byte_off)});
        }
        cv_work_.notify_one();

        struct ba_args wait_args{};
        wait_args.buffers[0] = ctrl_va;
        wait_args.buffers[1] = bell_va;
        wait_args.push[0] = 0u;
        wait_args.push[1] = flags;
        wait_args.push[2] = seq32;
        wait_args.push[3] = cfg_.wait_lines;
        wait_args.push[4] = cfg_.wait_pause[0];
        wait_args.push[5] = cfg_.wait_pause[1];
        wait_args.push[6] = cfg_.wait_pause[2];
        wait_args.push[7] = cfg_.wait_pause[3];
        wait_args.groups[0] = 1u;
        wait_args.groups[1] = 1u;
        wait_args.groups[2] = 1u;

        struct ba_args copy_self{};
        copy_self.buffers[0] = in_va + byte_off;
        copy_self.buffers[1] = self_base_va + byte_off;
        copy_self.buffers[2] = ctrl_va;
        copy_self.buffers[3] = rx_head_va;
        copy_self.push[0] = half_count;
        copy_self.push[1] = 0u; // local copy: no RX header check
        copy_self.push[2] = seq32;
        copy_self.groups[0] = (half_count + 31u) / 32u;
        copy_self.groups[1] = 1u;
        copy_self.groups[2] = 1u;

        struct ba_args copy_peer{};
        copy_peer.buffers[0] = rx_payload_va;
        copy_peer.buffers[1] = peer_base_va + byte_off;
        copy_peer.buffers[2] = ctrl_va;
        copy_peer.buffers[3] = rx_head_va;
        copy_peer.push[0] = half_count;
        copy_peer.push[1] = flags; // peer copy: check RX header when check_header=true
        copy_peer.push[2] = seq32;
        copy_peer.groups[0] = (half_count + 31u) / 32u;
        copy_peer.groups[1] = 1u;
        copy_peer.groups[2] = 1u;

        if (submit_control({{"comm_wait", wait_args, true},
                            {"comm_copy_raw", copy_self, true},
                            {"comm_copy_raw", copy_peer, true}},
                           /*cut_now=*/false) != 0) {
            abort_pair(EIO, collective_id);
            return -1;
        }

        gpu_chunks_.fetch_add(1, std::memory_order_relaxed);
        byte_off += payload_bytes;
    }
    return 0;
}

int AgxCommEngine::check_after_drain()
{
    uint64_t target = 0u;
    {
        std::unique_lock<std::mutex> lk(mu_);
        target = next_seq_ - 1u;
        if (target > 0u) {
            cv_done_.wait(lk, [&]() { return stopping_ || completed_seq_ >= target; });
        }
    }
    const auto c = counters();
    if (c.fail_bits != 0u || c.host_error != 0) {
        std::fprintf(
            stderr,
            "[mlx-agx] comm engine fault (permanent fail-closed; restart context to recover): "
            "gpu_fail=0x%x host_err=%d (%s)\n",
            c.fail_bits,
            c.host_error,
            c.host_error > 0 ? std::strerror(c.host_error) : "none");
        return -1;
    }
    return 0;
}

bool AgxCommEngine::has_fault() const noexcept
{
    if (host_error_.load(std::memory_order_acquire) != 0) {
        return true;
    }
    if (staging_.cpu) {
        const auto *ctrl = reinterpret_cast<const uint32_t *>(
            static_cast<const uint8_t *>(staging_.cpu) + ctrl_off_);
        if ((atomic_load_u32(&ctrl[kBridgeCtrlFail]) |
             atomic_load_u32(&ctrl[kBridgeCtrlStaleFail])) != 0u) {
            return true;
        }
    }
    return false;
}

void AgxCommEngine::abort_fault(int err)
{
    record_host_error(err ? err : EIO);
    cv_work_.notify_all();
    cv_done_.notify_all();
}

void AgxCommEngine::abort_pair(int err, uint64_t call_id)
{
    const int e = err ? err : EIO;
    record_host_error(e);
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!abort_pending_) {
            abort_pending_ = true;
            abort_err_ = e;
            abort_call_id_ = call_id;
        }
    }
    cv_work_.notify_all();
    cv_done_.notify_all();
}

CommEngineCounters AgxCommEngine::counters() const
{
    CommEngineCounters out{};
    out.exchanges = exchanges_.load(std::memory_order_acquire);
    out.gpu_chunks = gpu_chunks_.load(std::memory_order_acquire);
    out.late_writes = late_writes_.load(std::memory_order_acquire);
    out.rx_direct = rx_direct_.load(std::memory_order_acquire);
    out.rx_copied = rx_copied_.load(std::memory_order_acquire);
    out.mark_wait_ns = mark_wait_ns_.load(std::memory_order_acquire);
    out.land_wait_ns = land_wait_ns_.load(std::memory_order_acquire);
    out.xchg_ns = xchg_ns_.load(std::memory_order_acquire);
    out.bell_chain_ns = bell_chain_ns_.load(std::memory_order_acquire);
    out.bell_chain_count = bell_chain_count_.load(std::memory_order_acquire);
    out.host_error = host_error_.load(std::memory_order_acquire);
    if (staging_.cpu) {
        const auto *ctrl = reinterpret_cast<const uint32_t *>(
            static_cast<const uint8_t *>(staging_.cpu) + ctrl_off_);
        out.max_spins = atomic_load_u32(&ctrl[kBridgeCtrlSpins]);
        out.fail_bits =
            atomic_load_u32(&ctrl[kBridgeCtrlFail]) |
            atomic_load_u32(&ctrl[kBridgeCtrlStaleFail]);
    }
    return out;
}

} // namespace mlx_agx
