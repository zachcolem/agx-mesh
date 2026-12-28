// SPDX-License-Identifier: MIT
#include "agx_comm.h"

#include <mlx/backend/cpu/encoder.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace mx = mlx::core;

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

const char *add_kernel_name(mx::Dtype dt)
{
    if (dt == mx::float32) return "comm_add_f32";
    if (dt == mx::bfloat16) return "comm_add_bf16";
    if (dt == mx::float16) return "comm_add_f16";
    throw std::invalid_argument("mlx-agx comm: all_sum supports float32, bfloat16, and float16");
}

size_t dtype_bytes(mx::Dtype dt)
{
    if (dt == mx::float32) return 4;
    if (dt == mx::bfloat16 || dt == mx::float16) return 2;
    throw std::invalid_argument("mlx-agx comm: unsupported dtype");
}

} // namespace

AgxBoltComm::AgxBoltComm(std::shared_ptr<AgxDevice> dev, int rank, ExchangeFn exchange, CommConfig cfg)
    : dev_(std::move(dev)), rank_(rank), exchange_(std::move(exchange)), cfg_(cfg)
{
    if (!dev_ || !exchange_ || (rank_ != 0 && rank_ != 1)) {
        throw std::invalid_argument("mlx-agx comm: invalid device, transport, or rank");
    }
    if (cfg_.slot_bytes < kCommPageBytes || (cfg_.slot_bytes % kCommPageBytes) != 0 ||
        cfg_.slot_bytes > 262144u || cfg_.ring_slots < 2u || cfg_.ring_slots > 64u ||
        cfg_.bell_sets < 1u || cfg_.bell_sets > 128u || cfg_.wait_lines < 1u ||
        cfg_.wait_lines > kCommBellLines) {
        throw std::invalid_argument("mlx-agx comm: invalid staging ring geometry");
    }
    if (cfg_.check_header && cfg_.slot_bytes <= kCommHeaderBytes) {
        throw std::invalid_argument("mlx-agx comm: slot_bytes must exceed check header size");
    }

    const size_t ring_bytes = static_cast<size_t>(cfg_.ring_slots) * cfg_.slot_bytes;
    tx_off_ = 0;
    rx_off_ = ring_bytes;
    ctrl_off_ = 2u * ring_bytes;
    bell_off_ = ctrl_off_ + kCommPageBytes;
    const size_t total_bytes = bell_off_ + static_cast<size_t>(cfg_.bell_sets) * kCommBellSetBytes;

    staging_ = dev_->alloc_shared(total_bytes);
    std::memset(staging_.cpu, 0, total_bytes);

    auto *ctrl = reinterpret_cast<uint32_t *>(static_cast<uint8_t *>(staging_.cpu) + ctrl_off_);
    atomic_store_u32(&ctrl[kCtrlHot], 1u);
    atomic_store_u32(&ctrl[kCtrlZero], 0u);

    worker_ = std::thread(&AgxBoltComm::worker_loop, this);
    if (cfg_.enable_heartbeat) {
        heartbeat_ = std::thread(&AgxBoltComm::heartbeat_loop, this);
    }
}

AgxBoltComm::~AgxBoltComm()
{
    stop();
}

void AgxBoltComm::stop()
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
    if (dev_) {
        try {
            dev_->drain();
        } catch (...) {
        }
        if (staging_.cpu) {
            try {
                dev_->free_shared(staging_);
            } catch (...) {
            }
        }
    }
}

void AgxBoltComm::ring_doorbell(uint32_t bell_idx, uint32_t value)
{
    auto *base = reinterpret_cast<uint32_t *>(
        static_cast<uint8_t *>(staging_.cpu) + bell_off_ +
        static_cast<size_t>(bell_idx) * kCommBellSetBytes);
    for (uint32_t k = 0; k < kCommBellLines; ++k) {
        atomic_store_u32(&base[k * 32u], value);
    }
}

void AgxBoltComm::record_host_error(int err)
{
    int expected = 0;
    host_error_.compare_exchange_strong(expected, err, std::memory_order_acq_rel);
}

void AgxBoltComm::heartbeat_loop()
{
    uint32_t beat = 1u;
    while (!stop_beat_.load(std::memory_order_acquire)) {
        for (uint32_t s = 0; s < cfg_.bell_sets; ++s) {
            auto *base = reinterpret_cast<uint32_t *>(
                static_cast<uint8_t *>(staging_.cpu) + bell_off_ +
                static_cast<size_t>(s) * kCommBellSetBytes);
            for (uint32_t k = 0; k < kCommBellLines; ++k) {
                atomic_store_u32(&base[k * 32u + 1u], beat);
            }
        }
        ++beat;
        std::this_thread::sleep_for(std::chrono::microseconds(cfg_.beat_us));
    }
}

void AgxBoltComm::worker_loop()
{
    auto *base_bytes = static_cast<uint8_t *>(staging_.cpu);
    auto *ctrl = reinterpret_cast<uint32_t *>(base_bytes + ctrl_off_);
    const uint32_t hdr_bytes = cfg_.check_header ? kCommHeaderBytes : 0u;

    for (;;) {
        WorkItem item{};
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_work_.wait(lk, [&]() { return stopping_ || !queue_.empty(); });
            if (stopping_ && queue_.empty()) {
                return;
            }
            item = queue_.front();
            queue_.pop_front();
        }

        const uint32_t seq32 = static_cast<uint32_t>(item.seq);
        auto fail_and_release = [&](int err) {
            record_host_error(err);
            // Release comm_wait with seq + 1 (abort sentinel) so the GPU sets FAIL_ABORT
            // and drains cleanly instead of spinning until timeout.
            ring_doorbell(item.bell_idx, seq32 + 1u);
            {
                std::lock_guard<std::mutex> lk(mu_);
                completed_seq_ = item.seq;
            }
            cv_done_.notify_all();
        };

        if (host_error_.load(std::memory_order_acquire) != 0) {
            fail_and_release(host_error_.load(std::memory_order_acquire));
            continue;
        }

        // 1. Wait for GPU comm_mark to publish seq on the control page.
        const auto mark_deadline = Clock::now() + std::chrono::milliseconds(cfg_.mark_timeout_ms);
        bool saw_mark = false;
        bool gpu_failed = false;
        while (Clock::now() < mark_deadline) {
            if (stopping_atomic_.load(std::memory_order_acquire)) {
                fail_and_release(ECANCELED);
                return;
            }
            if ((atomic_load_u32(&ctrl[kCtrlFail]) | atomic_load_u32(&ctrl[kCtrlStaleFail])) != 0u) {
                fail_and_release(EIO);
                gpu_failed = true;
                break;
            }
            const uint32_t cur = atomic_load_u32(&ctrl[kCtrlOutSeq]);
            if (cur - seq32 < 0x40000000u) {
                saw_mark = true;
                break;
            }
            std::this_thread::yield();
        }
        if (gpu_failed) {
            continue;
        }
        if (!saw_mark) {
            fail_and_release(ETIMEDOUT);
            continue;
        }

        // 2. Scan TX payload words until every BD_EMPTY sentinel is overwritten.
        uint8_t *tx_slot = base_bytes + tx_off_ + static_cast<size_t>(item.slot_idx) * cfg_.slot_bytes;
        uint8_t *rx_slot = base_bytes + rx_off_ + static_cast<size_t>(item.slot_idx) * cfg_.slot_bytes;
        auto *tx_words = reinterpret_cast<uint32_t *>(tx_slot + hdr_bytes);

        const auto land_deadline = Clock::now() + std::chrono::milliseconds(cfg_.land_timeout_ms);
        bool first_scan = true;
        bool landed = false;
        while (Clock::now() < land_deadline) {
            if (stopping_atomic_.load(std::memory_order_acquire)) {
                fail_and_release(ECANCELED);
                return;
            }
            if ((atomic_load_u32(&ctrl[kCtrlFail]) | atomic_load_u32(&ctrl[kCtrlStaleFail])) != 0u) {
                fail_and_release(EIO);
                gpu_failed = true;
                break;
            }
            bool any_empty = false;
            for (uint32_t i = 0; i < item.word_count; ++i) {
                if (atomic_load_u32(&tx_words[i]) == kCommEmptyWord) {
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
        if (gpu_failed) {
            continue;
        }
        if (!landed) {
            fail_and_release(ETIMEDOUT);
            continue;
        }

        // 3. Populate optional check-mode header frame and perform BoltLink exchange.
        if (cfg_.check_header) {
            auto *hdr = reinterpret_cast<uint32_t *>(tx_slot);
            hdr[0] = kCommHeaderMagic;
            hdr[1] = seq32;
            hdr[2] = item.payload_bytes;
            hdr[3] = static_cast<uint32_t>(rank_);
        }
        const size_t wire_bytes = hdr_bytes + static_cast<size_t>(item.word_count) * sizeof(uint32_t);
        const int rc = exchange_(tx_slot, rx_slot, wire_bytes, cfg_.xchg_timeout_ms);
        if (rc != 0) {
            fail_and_release(-rc > 0 ? -rc : EIO);
            continue;
        }
        if (cfg_.check_header) {
            const auto *rx_hdr = reinterpret_cast<const uint32_t *>(rx_slot);
            if (rx_hdr[0] != kCommHeaderMagic || rx_hdr[1] != seq32 || rx_hdr[2] != item.payload_bytes) {
                fail_and_release(EPROTO);
                continue;
            }
        }

        exchanges_.fetch_add(1, std::memory_order_relaxed);

        // 4. Ring all 128 fresh doorbell lines so GPU comm_wait wakes up and runs comm_add.
        ring_doorbell(item.bell_idx, seq32);
        {
            std::lock_guard<std::mutex> lk(mu_);
            completed_seq_ = item.seq;
        }
        cv_done_.notify_all();
    }
}

void AgxBoltComm::enqueue_all_sum_va(uint64_t in_va, uint64_t out_va, size_t elem_count, mx::Dtype dtype)
{
    if (elem_count == 0) {
        return;
    }
    const size_t esize = dtype_bytes(dtype);
    const char *add_kernel = add_kernel_name(dtype);
    const uint32_t hdr_bytes = cfg_.check_header ? kCommHeaderBytes : 0u;
    // Align chunk payload bytes to 4 bytes so 16-bit elements pack cleanly into whole 32-bit wire words.
    const size_t max_payload_bytes = (cfg_.slot_bytes - hdr_bytes) & ~size_t{3};
    const size_t max_elems = (max_payload_bytes / esize) & ~(esize == 2 ? size_t{1} : size_t{0});
    if (max_elems == 0) {
        throw std::runtime_error("mlx-agx comm: slot_bytes too small for chunk");
    }

    auto *base_bytes = static_cast<uint8_t *>(staging_.cpu);
    const uint64_t ctrl_va = staging_.gpu_va + ctrl_off_;

    for (size_t elem_off = 0; elem_off < elem_count;) {
        const size_t chunk_elems = std::min(max_elems, elem_count - elem_off);
        const uint32_t payload_bytes = static_cast<uint32_t>(chunk_elems * esize);
        const uint32_t word_count = (payload_bytes + 3u) / 4u;

        const uint64_t seq = next_seq_++;
        const uint32_t seq32 = static_cast<uint32_t>(seq);
        const uint32_t slot_idx = static_cast<uint32_t>((seq - 1u) % cfg_.ring_slots);
        const uint32_t bell_idx = static_cast<uint32_t>((seq - 1u) % cfg_.bell_sets);

        // Ring flow control: ensure any prior exchange that used this slot or doorbell set has retired.
        const uint64_t min_completed_slot = (seq > cfg_.ring_slots) ? (seq - cfg_.ring_slots) : 0u;
        const uint64_t min_completed_bell = (seq > cfg_.bell_sets) ? (seq - cfg_.bell_sets) : 0u;
        const uint64_t need_completed = std::max(min_completed_slot, min_completed_bell);
        if (need_completed > 0u) {
            std::unique_lock<std::mutex> lk(mu_);
            cv_done_.wait(lk, [&]() { return stopping_ || completed_seq_ >= need_completed; });
            // Also drain GPU before reusing staging memory that an earlier comm_add might still read.
            lk.unlock();
            dev_->drain();
        }

        // Pre-fill TX payload words with BD_EMPTY sentinel so host scan proves GPU copy completion.
        uint8_t *tx_slot = base_bytes + tx_off_ + static_cast<size_t>(slot_idx) * cfg_.slot_bytes;
        auto *tx_words = reinterpret_cast<uint32_t *>(tx_slot + hdr_bytes);
        for (uint32_t i = 0; i < word_count; ++i) {
            atomic_store_u32(&tx_words[i], kCommEmptyWord);
        }

        const uint64_t tx_payload_va = staging_.gpu_va + tx_off_ + static_cast<size_t>(slot_idx) * cfg_.slot_bytes + hdr_bytes;
        const uint64_t rx_head_va = staging_.gpu_va + rx_off_ + static_cast<size_t>(slot_idx) * cfg_.slot_bytes;
        const uint64_t rx_payload_va = rx_head_va + hdr_bytes;
        const uint64_t bell_va = staging_.gpu_va + bell_off_ + static_cast<size_t>(bell_idx) * kCommBellSetBytes;
        const uint64_t chunk_byte_off = elem_off * esize;
        const uint32_t flags = cfg_.check_header ? 2u : 0u;

        // Split 1: comm_copy_words + comm_mark (submitted immediately so host sees mark while GPU queues wait).
        struct ba_args copy_args{};
        copy_args.buffers[0] = in_va + chunk_byte_off;
        copy_args.buffers[1] = tx_payload_va;
        copy_args.buffers[2] = ctrl_va;
        copy_args.push[0] = word_count;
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

        dev_->enqueue_batch(
            {
                {"comm_copy_words", copy_args, true},
                {"comm_mark", mark_args, true},
            },
            /*control_stream=*/true);

        {
            std::lock_guard<std::mutex> lk(mu_);
            queue_.push_back(WorkItem{seq, slot_idx, bell_idx, word_count, payload_bytes});
        }
        cv_work_.notify_one();

        // Split 2: comm_wait + comm_add (queued asynchronously behind Split 1 with zero CPU sync).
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

        dev_->enqueue_batch(
            {
                {"comm_wait", wait_args, true},
                {add_kernel, add_args, true},
            },
            /*control_stream=*/true);

        gpu_chunks_.fetch_add(1, std::memory_order_relaxed);
        elem_off += chunk_elems;
    }
}

void AgxBoltComm::sync_and_check()
{
    const uint64_t target = next_seq_ - 1u;
    dev_->drain();
    if (target > 0u) {
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&]() { return stopping_ || completed_seq_ >= target; });
    }
    const auto c = counters();
    if (c.fail_bits != 0u || c.host_error != 0) {
        throw std::runtime_error(
            "mlx-agx comm fault: gpu_fail=" + std::to_string(c.fail_bits) +
            " host_err=" + std::to_string(c.host_error));
    }
}

CommCounters AgxBoltComm::counters() const
{
    CommCounters out{};
    out.exchanges = exchanges_.load(std::memory_order_acquire);
    out.gpu_chunks = gpu_chunks_.load(std::memory_order_acquire);
    out.late_writes = late_writes_.load(std::memory_order_acquire);
    out.host_error = host_error_.load(std::memory_order_acquire);
    if (staging_.cpu) {
        const auto *ctrl = reinterpret_cast<const uint32_t *>(
            static_cast<const uint8_t *>(staging_.cpu) + ctrl_off_);
        out.max_spins = atomic_load_u32(&ctrl[kCtrlSpins]);
        out.fail_bits =
            atomic_load_u32(&ctrl[kCtrlFail]) | atomic_load_u32(&ctrl[kCtrlStaleFail]);
    }
    return out;
}

// ---- MLX GroupImpl ----

AgxBoltGroup::AgxBoltGroup(std::shared_ptr<AgxBoltComm> comm, mx::Stream stream)
    : comm_(std::move(comm)), stream_(stream)
{
    if (!comm_) {
        throw std::invalid_argument("mlx-agx: null AgxBoltComm");
    }
}

mx::Stream AgxBoltGroup::communication_stream(mx::StreamOrDevice)
{
    return stream_;
}

std::shared_ptr<mx::distributed::detail::GroupImpl> AgxBoltGroup::split(int, int)
{
    throw std::runtime_error("mlx-agx: split() unsupported on two-rank BoltLink group");
}

void AgxBoltGroup::all_sum(const mx::array &input, mx::array &output, mx::Stream s)
{
    if (!input.flags().row_contiguous || input.shape() != output.shape() ||
        input.dtype() != output.dtype()) {
        throw std::invalid_argument("mlx-agx: all_sum requires contiguous matching input/output");
    }
    auto run_gpu_all_sum = [comm = comm_,
                            src = input.data<uint8_t>(),
                            dst = output.data<uint8_t>(),
                            nbytes = input.nbytes(),
                            nelems = input.size(),
                            dt = input.dtype()]() {
        auto dev = comm->device();
        // Pad allocation by 4 bytes so odd-element 16-bit word copies never read past buffer end.
        const size_t alloc_bytes = nbytes + 4u;
        AgxBuffer bin = dev->alloc(alloc_bytes);
        AgxBuffer bout = dev->alloc(alloc_bytes);
        auto cleanup = [&]() {
            dev->free(bout);
            dev->free(bin);
        };
        try {
            std::memset(bin.cpu, 0, alloc_bytes);
            std::memcpy(bin.cpu, src, nbytes);
            comm->enqueue_all_sum_va(bin.gpu_va, bout.gpu_va, nelems, dt);
            comm->sync_and_check();
            std::memcpy(dst, bout.cpu, nbytes);
        } catch (...) {
            cleanup();
            throw;
        }
        cleanup();
    };

    if (s.device == mx::Device::cpu) {
        auto &encoder = mx::cpu::get_command_encoder(s);
        encoder.set_input_array(input);
        encoder.set_output_array(output);
        encoder.dispatch(std::move(run_gpu_all_sum));
    } else {
        run_gpu_all_sum();
    }
}

void AgxBoltGroup::all_gather(const mx::array &, mx::array &, mx::Stream)
{
    throw std::runtime_error("mlx-agx: all_gather not implemented in thin slice");
}
void AgxBoltGroup::send(const mx::array &, int, mx::Stream)
{
    throw std::runtime_error("mlx-agx: send not implemented in thin slice");
}
void AgxBoltGroup::recv(mx::array &, int, mx::Stream)
{
    throw std::runtime_error("mlx-agx: recv not implemented in thin slice");
}
void AgxBoltGroup::all_max(const mx::array &, mx::array &, mx::Stream)
{
    throw std::runtime_error("mlx-agx: all_max not implemented in thin slice");
}
void AgxBoltGroup::all_min(const mx::array &, mx::array &, mx::Stream)
{
    throw std::runtime_error("mlx-agx: all_min not implemented in thin slice");
}
void AgxBoltGroup::sum_scatter(const mx::array &, mx::array &, mx::Stream)
{
    throw std::runtime_error("mlx-agx: sum_scatter not implemented in thin slice");
}

mx::distributed::Group make_bolt_group(std::shared_ptr<AgxBoltComm> comm, mx::Stream stream)
{
    return mx::distributed::Group(std::make_shared<AgxBoltGroup>(std::move(comm), stream));
}

} // namespace mlx_agx
