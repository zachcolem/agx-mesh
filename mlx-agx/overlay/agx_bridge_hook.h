// Copyright © 2026 Joshua Warren and mlx-omarchy contributors.
// Copyright © 2026 Zachary Coleman and AGX Mesh Contributors.
// SPDX-License-Identifier: MIT
//
// Opt-in (MLX_AGX=1) hook connecting omarchy-mlx's Vulkan backend to
// libmlx-agx.so via dlopen(). When MLX_AGX is unset or "0", every entry point
// returns immediately with zero Vulkan extension changes and zero overhead.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <limits>
#include <dirent.h>
#include <fcntl.h>
#include <memory>
#include <mutex>
#include <sys/resource.h>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>

#ifndef MLX_AGX_PIN_TRACKER_ONLY
#include <vulkan/vulkan.h>

namespace mlx::core {
class array;
struct Stream;
} // namespace mlx::core
#endif

namespace mlx::core::omarchy::agx_bridge {

// Owned by the immortal runtime. A failed pin followed by an unconfirmed
// drain must keep the actual allocations alive, even through cache clear or
// teardown. Copying existing Data owners cannot allocate or call the allocator.
class EmergencyQuarantine {
 public:
  template <typename Arrays, typename Sync>
  void drain_or_quarantine(
      std::atomic<bool>& faulted, const Arrays& arrays, Sync&& sync) noexcept {
    faulted.store(true, std::memory_order_release);
    try {
      if (sync() == 0) return;
    } catch (...) {
      // Even closing a recording span can throw bad_alloc. Preserve the
      // original retain exception after securing all inputs and outputs.
    }
    const size_t n = std::size(arrays);
    size_t i = used_.fetch_add(n, std::memory_order_relaxed);
    if (i > owners_.size() || n > owners_.size() - i) {
      std::fputs("[mlx-agx] FATAL: emergency quarantine exhausted\n", stderr);
      std::abort();
    }
    for (const auto* a : arrays) {
      if (a) owners_[i] = a->data_shared_ptr();
      ++i;
    }
    std::fputs("[mlx-agx] emergency drain failed, buffers quarantined until exit\n", stderr);
  }

 private:
  // Other streams may already be recording when the sticky fault is set.
  // Reserve room for 16 simultaneous failures of up to 32 operands each.
  std::atomic<size_t> used_{0};
  std::array<std::shared_ptr<void>, 16 * 32> owners_;
};

// Thread-safe per-stream buffer pin tracker shared between agx_bridge_hook.cpp
// and offline unit tests. Guarantees by construction:
//   1. Allocator pin_fn() runs BEFORE a buffer entry is published into streams_,
//      closing the publish-before-pin window without holding mu_ across callbacks.
//   2. Every retained entry carries a monotonic sequence ID. Entries are NEVER
//      removed before either (a) commit_handoff_buffers() succeeds after Vulkan
//      completion-handler registration, or (b) a synchronous drain returns 0.
//      Concurrent same-stream callers, nested handoffs, failed submits, and
//      exceptions before/during handler registration all keep pins held.
//      Note: StreamPinTracker::mu_ is never held across allocator callbacks or
//      GPU waits, whereas per-stream StreamLock and AgxVulkanBridge::mutex_ DO
//      span GPU waits (handoff/sync/ring-space/peer waits).
template <typename BufId>
class StreamPinTracker {
 public:
  // Per-stream serialization guard used by agx_bridge_hook.cpp to keep
  // recording through retain atomic with respect to handoff/sync, and sync
  // through extraction atomic with respect to new recordings/handoffs.
  // Fast fixed table for stream_id < 16 avoids map lookups on decode hot path.
  class StreamLock {
   public:
    explicit StreamLock(std::recursive_mutex& m) : lock_(m) {}
    explicit StreamLock(std::shared_ptr<std::recursive_mutex> sp)
        : keep_alive_(std::move(sp)), lock_(*keep_alive_) {}
    StreamLock(StreamLock&&) noexcept = default;
    StreamLock& operator=(StreamLock&&) noexcept = default;
    StreamLock(const StreamLock&) = delete;
    StreamLock& operator=(const StreamLock&) = delete;

   private:
    std::shared_ptr<std::recursive_mutex> keep_alive_;
    std::unique_lock<std::recursive_mutex> lock_;
  };

  StreamLock lock_stream(uint64_t stream_id) {
    if (stream_id < kFastStreamLocks) {
      return StreamLock(fast_stream_locks_[stream_id]);
    }
    std::shared_ptr<std::recursive_mutex> sp;
    {
      std::lock_guard<std::mutex> lk(overflow_locks_mu_);
      auto& slot = overflow_stream_locks_[stream_id];
      if (!slot) {
        slot = std::make_shared<std::recursive_mutex>();
      }
      sp = slot;
    }
    return StreamLock(std::move(sp));
  }

  // Move-only RAII result of peek_handoff_buffers(). Holds an exclusive Peek
  // claim on its snapshot of entries so concurrent peeks or overlapping syncs
  // can NEVER double-claim or double-release the same pins. If destroyed
  // without commit_handoff_buffers() (e.g. exception before handler
  // registration), the destructor releases the claim so pins remain held in
  // StreamPinTracker until a subsequent drain completes.
  struct PeekedHandoff {
    uint64_t cutoff_seq{0};
    std::vector<BufId> bufs;
    StreamPinTracker* tracker{nullptr};
    uint64_t stream_id{0};
    uint64_t claim_id{0};

    PeekedHandoff() = default;
    PeekedHandoff(PeekedHandoff&& other) noexcept
        : cutoff_seq(other.cutoff_seq),
          bufs(std::move(other.bufs)),
          tracker(other.tracker),
          stream_id(other.stream_id),
          claim_id(other.claim_id) {
      other.tracker = nullptr;
      other.claim_id = 0u;
    }
    PeekedHandoff& operator=(PeekedHandoff&& other) noexcept {
      if (this != &other) {
        release_if_uncommitted();
        cutoff_seq = other.cutoff_seq;
        bufs = std::move(other.bufs);
        tracker = other.tracker;
        stream_id = other.stream_id;
        claim_id = other.claim_id;
        other.tracker = nullptr;
        other.claim_id = 0u;
      }
      return *this;
    }
    PeekedHandoff(const PeekedHandoff&) = delete;
    PeekedHandoff& operator=(const PeekedHandoff&) = delete;
    ~PeekedHandoff() { release_if_uncommitted(); }

   private:
    void release_if_uncommitted() noexcept {
      if (tracker != nullptr && claim_id != 0u) {
        tracker->unclaim_peek_if_uncommitted(stream_id, claim_id);
        tracker = nullptr;
        claim_id = 0u;
      }
    }
  };

  static constexpr size_t kInlineRetainCap = 32u;

  // Pre-allocate StreamSlot and entries capacity BEFORE recording a GPU
  // dispatch so post-record retain() performs zero heap allocations when
  // n_candidates <= kInlineRetainCap and pin_fn is non-throwing.
  void reserve_for_retain(uint64_t stream_id, size_t n_candidates) {
    if (n_candidates == 0) {
      return;
    }
    std::lock_guard<std::mutex> lk(mu_);
    auto& slot = streams_[stream_id];
    const size_t need = slot.entries.size() + n_candidates;
    if (slot.entries.capacity() < need) {
      slot.entries.reserve(std::max(need, slot.entries.capacity() * 2u));
    }
    try {
      const size_t map_need = slot.latest_seq.size() + n_candidates;
      if (slot.latest_seq.bucket_count() < map_need) {
        slot.latest_seq.reserve(std::max(map_need, slot.latest_seq.size() * 2u));
      }
    } catch (...) {
      // latest_seq is an optional O(1) dedup cache; retain() tolerates OOM
      // on latest_seq without throwing or losing pin tracking.
    }
  }

  template <typename PinFn, typename UnpinFn>
  void retain(
      uint64_t stream_id,
      const BufId* candidates,
      size_t n_candidates,
      PinFn&& pin_fn,
      UnpinFn&& unpin_fn) {
    if (!candidates || n_candidates == 0) {
      return;
    }
    BufId to_pin_stack[kInlineRetainCap];
    std::vector<BufId> to_pin_heap;
    BufId* to_pin_ptr = to_pin_stack;
    if (n_candidates > kInlineRetainCap) {
      to_pin_heap.resize(n_candidates);
      to_pin_ptr = to_pin_heap.data();
    }
    size_t to_pin_count = 0;
    uint64_t observed_min_dedup = 0;
    {
      std::lock_guard<std::mutex> lk(mu_);
      auto it = streams_.find(stream_id);
      observed_min_dedup = (it != streams_.end()) ? it->second.min_dedup_seq : 0u;
      for (size_t i = 0; i < n_candidates; ++i) {
        const BufId b = candidates[i];
        bool already_in_gen = false;
        if (it != streams_.end()) {
          auto lit = it->second.latest_seq.find(b);
          if (lit != it->second.latest_seq.end() &&
              lit->second >= observed_min_dedup) {
            already_in_gen = true;
          }
        }
        if (already_in_gen) {
          continue;
        }
        bool dup = false;
        for (size_t j = 0; j < to_pin_count; ++j) {
          if (to_pin_ptr[j] == b) {
            dup = true;
            break;
          }
        }
        if (!dup) {
          to_pin_ptr[to_pin_count++] = b;
        }
      }
    }
    if (to_pin_count == 0) {
      return;
    }
    // Pin BEFORE publishing into streams_ (outside mu_).
    pin_fn(to_pin_ptr, to_pin_count);
    BufId extra_unpin_stack[kInlineRetainCap];
    std::vector<BufId> extra_unpin_heap;
    BufId* extra_unpin_ptr = extra_unpin_stack;
    if (to_pin_count > kInlineRetainCap) {
      extra_unpin_heap.resize(to_pin_count);
      extra_unpin_ptr = extra_unpin_heap.data();
    }
    size_t extra_unpin_count = 0;
    {
      std::lock_guard<std::mutex> lk(mu_);
      // If streams_[stream_id] or slot.entries.reserve() throws (e.g. caller
      // did not pre-reserve under OOM), leave buffers pinned rather than
      // unpinning them while a recorded GPU op may still reference them.
      auto& slot = streams_[stream_id];
      const size_t need = slot.entries.size() + to_pin_count;
      if (slot.entries.capacity() < need) {
        slot.entries.reserve(std::max(need, slot.entries.capacity() * 2u));
      }
      const uint64_t cur_min = slot.min_dedup_seq;
      for (size_t i = 0; i < to_pin_count; ++i) {
        const BufId b = to_pin_ptr[i];
        auto lit = slot.latest_seq.find(b);
        if (lit != slot.latest_seq.end() && lit->second >= cur_min) {
          extra_unpin_ptr[extra_unpin_count++] = b;
        } else {
          const uint64_t seq = next_seq_++;
          slot.entries.push_back(Entry{seq, b});
          try {
            slot.latest_seq[b] = seq;
          } catch (...) {
            // Optional O(1) dedup cache; entry is already tracked in entries
            // and will be released normally on handoff or sync.
          }
        }
      }
    }
    if (extra_unpin_count > 0) {
      unpin_fn(extra_unpin_ptr, extra_unpin_count);
    }
  }

  std::vector<BufId> take_stream_flat(uint64_t stream_id) {
    std::vector<BufId> flat;
    std::lock_guard<std::mutex> lk(mu_);
    auto it = streams_.find(stream_id);
    if (it != streams_.end()) {
      flat.reserve(it->second.entries.size() + it->second.quarantined.size());
      for (const auto& e : it->second.entries) {
        flat.push_back(e.buf);
      }
      for (const auto& e : it->second.quarantined) {
        flat.push_back(e.buf);
      }
      streams_.erase(it);
    }
    return flat;
  }

  std::vector<BufId> take_all_flat() {
    std::vector<BufId> flat;
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& [sid, slot] : streams_) {
      (void)sid;
      for (const auto& e : slot.entries) {
        flat.push_back(e.buf);
      }
      for (const auto& e : slot.quarantined) {
        flat.push_back(e.buf);
      }
    }
    streams_.clear();
    return flat;
  }

  // Quarantine pins from an armed completion guard that was destroyed without
  // its completion callback firing (e.g. Vulkan submit failure). Quarantined
  // pins are NEVER released by async handoffs; they stay held until a confirmed
  // synchronous drain completes or the tracker tears down.
  void quarantine_dropped_handoff(uint64_t stream_id, std::vector<BufId> bufs) {
    if (bufs.empty()) {
      return;
    }
    std::lock_guard<std::mutex> lk(mu_);
    auto& slot = streams_[stream_id];
    slot.quarantined.reserve(slot.quarantined.size() + bufs.size());
    for (const BufId b : bufs) {
      slot.quarantined.push_back(Entry{next_seq_++, b});
    }
  }

  size_t quarantined_count(uint64_t stream_id) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = streams_.find(stream_id);
    return (it != streams_.end()) ? it->second.quarantined.size() : 0u;
  }

  std::vector<uint64_t> active_stream_ids() const {
    std::vector<uint64_t> sids;
    std::lock_guard<std::mutex> lk(mu_);
    sids.reserve(streams_.size());
    for (const auto& [sid, slot] : streams_) {
      if (!slot.entries.empty() || !slot.quarantined.empty()) {
        sids.push_back(sid);
      }
    }
    std::sort(sids.begin(), sids.end());
    return sids;
  }

  template <typename SyncFn, typename UnpinFn>
  int sync_and_release_stream(
      uint64_t stream_id,
      SyncFn&& sync_fn,
      UnpinFn&& unpin_fn) {
    const uint64_t claim_id = begin_sync_claim(stream_id);
    struct UnclaimOnExit {
      StreamPinTracker* self;
      uint64_t sid;
      uint64_t cid;
      bool armed{true};
      ~UnclaimOnExit() {
        if (armed) {
          self->unclaim_sync(sid, cid);
        }
      }
    } guard{this, stream_id, claim_id, true};

    const int rc = sync_fn(stream_id);
    if (rc == 0) {
      auto flat = extract_sync_claimed(stream_id, claim_id);
      guard.armed = false;
      if (!flat.empty()) {
        unpin_fn(flat.data(), flat.size());
      }
    }
    return rc;
  }

  template <typename HandoffFn, typename UnpinFn>
  int handoff_stream(
      uint64_t stream_id,
      HandoffFn&& handoff_fn,
      UnpinFn&& unpin_fn) {
    const uint64_t cutoff = begin_generation_cut(stream_id);
    ActiveHandoffScope scope(this, stream_id, cutoff);
    const int rc = handoff_fn(stream_id);
    if (rc == 0) {
      auto flat = extract_unclaimed_before(stream_id, cutoff);
      if (!flat.empty()) {
        unpin_fn(flat.data(), flat.size());
      }
    }
    return rc;
  }

  // Copy and exclusively claim all currently unclaimed pinned buffers on
  // stream_id (capped at the active thread handoff cutoff if called inside
  // handoff_stream) without removing them. Advances min_dedup_seq so any
  // concurrent retain() after peek obtains an independent pin with
  // seq >= cutoff_seq. Callers MUST call commit_handoff_buffers(stream_id,
  // peeked.cutoff_seq) ONLY after completion-handler registration succeeds.
  PeekedHandoff peek_handoff_buffers(uint64_t stream_id) {
    PeekedHandoff out{};
    std::lock_guard<std::mutex> lk(mu_);
    uint64_t scan_cutoff = next_seq_;
    for (const ActiveHandoffScope* s = active_handoff_head(); s != nullptr; s = s->prev) {
      if (s->tracker == this && s->stream_id == stream_id) {
        scan_cutoff = std::min(scan_cutoff, s->cutoff);
        break;
      }
    }
    auto it = streams_.find(stream_id);
    if (it == streams_.end()) {
      out.cutoff_seq = next_seq_++;
      return out;
    }
    size_t match_count = 0u;
    for (const auto& e : it->second.entries) {
      if (e.seq < scan_cutoff && e.claim_kind == ClaimKind::None) {
        ++match_count;
      }
    }
    if (match_count == 0u) {
      if (scan_cutoff > it->second.min_dedup_seq) {
        it->second.min_dedup_seq = scan_cutoff;
      }
      // Empty peek claims nothing and never enters pending_peeks; unique
      // cutoff_seq ensures commit_handoff_buffers(stream_id, q.cutoff_seq)
      // can NEVER match an earlier uncommitted non-empty peek.
      out.cutoff_seq = next_seq_++;
      return out;
    }
    // Strong exception safety: perform ALL allocations BEFORE mutating any
    // entry claim state, min_dedup_seq, or next_seq_.
    out.bufs.reserve(match_count);
    it->second.pending_peeks.reserve(it->second.pending_peeks.size() + 1u);

    const uint64_t cid = next_claim_id_++;
    const uint64_t commit_cutoff = next_seq_++;
    if (scan_cutoff > it->second.min_dedup_seq) {
      it->second.min_dedup_seq = scan_cutoff;
    }
    for (auto& e : it->second.entries) {
      if (e.seq < scan_cutoff && e.claim_kind == ClaimKind::None) {
        e.claim_kind = ClaimKind::Peek;
        e.claim_id = cid;
        out.bufs.push_back(e.buf);
      }
    }
    it->second.pending_peeks.push_back(PendingPeek{commit_cutoff, cid});
    out.cutoff_seq = commit_cutoff;
    out.tracker = this;
    out.stream_id = stream_id;
    out.claim_id = cid;
    return out;
  }

  // Noexcept ownership commit by claim_id after completion-handler registration
  // succeeds. Erases ONLY the exact entries claimed by this PeekedHandoff,
  // never touching entries claimed by an overlapping sync or another peek.
  void commit_handoff_buffers(PeekedHandoff& peeked) noexcept {
    if (peeked.tracker != this || peeked.claim_id == 0u) {
      peeked.tracker = nullptr;
      peeked.claim_id = 0u;
      return;
    }
    const uint64_t sid = peeked.stream_id;
    const uint64_t cid = peeked.claim_id;
    peeked.tracker = nullptr;
    peeked.claim_id = 0u;
    commit_handoff_claim_by_id(sid, cid);
  }

  // Backward-compatible cutoff_seq commit overload; each non-empty peek gets a
  // unique commit_cutoff while empty peeks never enter pending_peeks.
  void commit_handoff_buffers(uint64_t stream_id, uint64_t cutoff_seq) noexcept {
    uint64_t cid = 0u;
    {
      std::lock_guard<std::mutex> lk(mu_);
      auto it = streams_.find(stream_id);
      if (it == streams_.end()) {
        return;
      }
      auto& peeks = it->second.pending_peeks;
      auto pit = std::find_if(peeks.begin(), peeks.end(), [cutoff_seq](const PendingPeek& p) {
        return p.cutoff_seq == cutoff_seq;
      });
      if (pit == peeks.end()) {
        return;
      }
      cid = pit->claim_id;
    }
    commit_handoff_claim_by_id(stream_id, cid);
  }

  // RAII completion guard that owns peeked pins ONLY once arm() is called
  // after completion-handler registration succeeds. If an exception unwinds
  // before arm(), the destructor performs zero unpins so pins remain held
  // in StreamPinTracker until a subsequent drain completes. If the armed
  // handler is dropped WITHOUT on_complete() firing (e.g. Vulkan submit
  // failure), pins are quarantined back into StreamPinTracker rather than
  // unpinned prematurely, and are only released after a confirmed drain.
  template <typename UnpinFn>
  struct ArmedPinGuard {
    static constexpr uint8_t kArmed = 1u;
    static constexpr uint8_t kFired = 2u;
    static constexpr uint8_t kUnpinned = 4u;

    std::vector<BufId> bufs;
    UnpinFn unpin_fn;
    StreamPinTracker* tracker{nullptr};
    uint64_t stream_id{0u};
    std::atomic<uint8_t> state{0u};

    explicit ArmedPinGuard(
        UnpinFn fn,
        StreamPinTracker* tr = nullptr,
        uint64_t sid = 0u)
        : unpin_fn(std::move(fn)), tracker(tr), stream_id(sid) {}

    void arm() noexcept {
      const uint8_t prev = state.fetch_or(kArmed, std::memory_order_acq_rel);
      if ((prev & kFired) != 0u) {
        try_unpin();
      }
    }

    void on_complete() {
      const uint8_t prev = state.fetch_or(kFired, std::memory_order_acq_rel);
      if ((prev & kArmed) != 0u) {
        try_unpin();
      }
    }

    void try_unpin() {
      if ((state.fetch_or(kUnpinned, std::memory_order_acq_rel) & kUnpinned) == 0u &&
          !bufs.empty()) {
        auto tmp = std::move(bufs);
        bufs.clear();
        unpin_fn(tmp.data(), tmp.size());
      }
    }

    ~ArmedPinGuard() {
      const uint8_t st = state.load(std::memory_order_acquire);
      if ((st & kArmed) == 0u || (st & kUnpinned) != 0u) {
        return;
      }
      if ((st & kFired) != 0u) {
        try_unpin();
      } else if (!bufs.empty() && tracker != nullptr) {
        try {
          auto tmp = std::move(bufs);
          bufs.clear();
          tracker->quarantine_dropped_handoff(stream_id, std::move(tmp));
        } catch (...) {
          // On allocation failure, keep buffers pinned rather than risking UAF.
        }
      }
    }
  };

  template <typename SyncFn, typename UnpinFn>
  int drain_all_for_cache_clear(SyncFn&& sync_fn, UnpinFn&& unpin_fn) {
    std::vector<uint64_t> sids;
    uint64_t claim_id = 0;
    {
      std::lock_guard<std::mutex> lk(mu_);
      const uint64_t cutoff = next_seq_;
      claim_id = next_claim_id_++;
      sids.reserve(streams_.size());
      for (auto& [sid, slot] : streams_) {
        if (cutoff > slot.min_dedup_seq) {
          slot.min_dedup_seq = cutoff;
        }
        bool claimed_any = false;
        for (auto& e : slot.entries) {
          if (e.seq < cutoff && e.claim_kind == ClaimKind::None) {
            e.claim_kind = ClaimKind::Sync;
            e.claim_id = claim_id;
            claimed_any = true;
          }
        }
        for (auto& e : slot.quarantined) {
          if (e.seq < cutoff && e.claim_kind == ClaimKind::None) {
            e.claim_kind = ClaimKind::Sync;
            e.claim_id = claim_id;
            claimed_any = true;
          }
        }
        if (claimed_any) {
          sids.push_back(sid);
        }
      }
    }
    std::sort(sids.begin(), sids.end());
    if (sids.empty()) {
      return sync_fn(0u);
    }
    size_t next_idx = 0;
    struct UnclaimRemaining {
      StreamPinTracker* self;
      const std::vector<uint64_t>* sids;
      size_t* idx;
      uint64_t cid;
      ~UnclaimRemaining() {
        for (size_t i = *idx; i < sids->size(); ++i) {
          self->unclaim_sync((*sids)[i], cid);
        }
      }
    } guard{this, &sids, &next_idx, claim_id};

    int first_err = 0;
    for (; next_idx < sids.size(); ++next_idx) {
      const uint64_t sid = sids[next_idx];
      const int rc = sync_fn(sid);
      if (rc == 0) {
        auto flat = extract_sync_claimed(sid, claim_id);
        if (!flat.empty()) {
          unpin_fn(flat.data(), flat.size());
        }
      } else {
        unclaim_sync(sid, claim_id);
        if (first_err == 0) {
          first_err = rc;
        }
      }
    }
    return first_err;
  }

  // Serialized variant used by agx_bridge_hook.cpp::drain_for_cache_clear() so
  // each stream's sync-through-extraction runs under its per-stream StreamLock.
  template <typename SyncFn, typename UnpinFn>
  int drain_all_for_cache_clear_serialized(SyncFn&& sync_fn, UnpinFn&& unpin_fn) {
    std::vector<uint64_t> sids;
    {
      std::lock_guard<std::mutex> lk(mu_);
      sids.reserve(streams_.size());
      for (const auto& [sid, slot] : streams_) {
        if (!slot.entries.empty() || !slot.quarantined.empty()) {
          sids.push_back(sid);
        }
      }
    }
    std::sort(sids.begin(), sids.end());
    if (sids.empty()) {
      auto slk = lock_stream(0u);
      return sync_fn(0u);
    }
    int first_err = 0;
    for (const uint64_t sid : sids) {
      auto slk = lock_stream(sid);
      const int rc = sync_and_release_stream(sid, sync_fn, unpin_fn);
      if (rc != 0 && first_err == 0) {
        first_err = rc;
      }
    }
    return first_err;
  }

 private:
  static constexpr size_t kFastStreamLocks = 16u;

  enum class ClaimKind : uint8_t { None = 0, Sync = 1, Peek = 2 };

  struct Entry {
    uint64_t seq{0};
    BufId buf{};
    ClaimKind claim_kind{ClaimKind::None};
    uint64_t claim_id{0};
  };
  struct PendingPeek {
    uint64_t cutoff_seq{0};
    uint64_t claim_id{0};
  };
  struct StreamSlot {
    uint64_t min_dedup_seq{0};
    std::vector<Entry> entries;
    std::vector<Entry> quarantined;
    std::unordered_map<BufId, uint64_t> latest_seq;
    std::vector<PendingPeek> pending_peeks;
  };

  struct ActiveHandoffScope {
    const StreamPinTracker* tracker{nullptr};
    uint64_t stream_id{0};
    uint64_t cutoff{0};
    ActiveHandoffScope* prev{nullptr};

    ActiveHandoffScope(const StreamPinTracker* tr, uint64_t sid, uint64_t cut) noexcept
        : tracker(tr), stream_id(sid), cutoff(cut), prev(active_handoff_head()) {
      active_handoff_head() = this;
    }
    ~ActiveHandoffScope() { active_handoff_head() = prev; }
  };

  static ActiveHandoffScope*& active_handoff_head() noexcept {
    static thread_local ActiveHandoffScope* head = nullptr;
    return head;
  }

  static void prune_latest_seq_locked(StreamSlot& slot, uint64_t cutoff) noexcept {
    for (auto lit = slot.latest_seq.begin(); lit != slot.latest_seq.end(); ) {
      if (lit->second < cutoff) {
        lit = slot.latest_seq.erase(lit);
      } else {
        ++lit;
      }
    }
  }

  void commit_handoff_claim_by_id(uint64_t stream_id, uint64_t cid) noexcept {
    if (cid == 0u) {
      return;
    }
    std::lock_guard<std::mutex> lk(mu_);
    auto it = streams_.find(stream_id);
    if (it == streams_.end()) {
      return;
    }
    auto& peeks = it->second.pending_peeks;
    auto pit = std::find_if(peeks.begin(), peeks.end(), [cid](const PendingPeek& p) {
      return p.claim_id == cid;
    });
    if (pit == peeks.end()) {
      return;
    }
    peeks.erase(pit);

    auto& entries = it->second.entries;
    size_t dst = 0;
    for (size_t i = 0; i < entries.size(); ++i) {
      if (!(entries[i].claim_kind == ClaimKind::Peek && entries[i].claim_id == cid)) {
        if (dst != i) {
          entries[dst] = entries[i];
        }
        ++dst;
      }
    }
    entries.resize(dst);
    if (entries.empty()) {
      it->second.latest_seq.clear();
      if (it->second.quarantined.empty() && peeks.empty()) {
        streams_.erase(it);
      }
    } else {
      prune_latest_seq_locked(it->second, it->second.min_dedup_seq);
    }
  }

  uint64_t begin_generation_cut(uint64_t stream_id) {
    std::lock_guard<std::mutex> lk(mu_);
    const uint64_t cutoff = next_seq_;
    auto it = streams_.find(stream_id);
    if (it != streams_.end() && cutoff > it->second.min_dedup_seq) {
      it->second.min_dedup_seq = cutoff;
    }
    return cutoff;
  }

  uint64_t begin_sync_claim(uint64_t stream_id) {
    std::lock_guard<std::mutex> lk(mu_);
    const uint64_t cutoff = next_seq_;
    const uint64_t cid = next_claim_id_++;
    auto it = streams_.find(stream_id);
    if (it != streams_.end()) {
      if (cutoff > it->second.min_dedup_seq) {
        it->second.min_dedup_seq = cutoff;
      }
      for (auto& e : it->second.entries) {
        if (e.seq < cutoff && e.claim_kind == ClaimKind::None) {
          e.claim_kind = ClaimKind::Sync;
          e.claim_id = cid;
        }
      }
      for (auto& e : it->second.quarantined) {
        if (e.seq < cutoff && e.claim_kind == ClaimKind::None) {
          e.claim_kind = ClaimKind::Sync;
          e.claim_id = cid;
        }
      }
    }
    return cid;
  }

  void unclaim_sync(uint64_t stream_id, uint64_t claim_id) noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = streams_.find(stream_id);
    if (it == streams_.end()) {
      return;
    }
    for (auto& e : it->second.entries) {
      if (e.claim_kind == ClaimKind::Sync && e.claim_id == claim_id) {
        e.claim_kind = ClaimKind::None;
        e.claim_id = 0u;
      }
    }
    for (auto& e : it->second.quarantined) {
      if (e.claim_kind == ClaimKind::Sync && e.claim_id == claim_id) {
        e.claim_kind = ClaimKind::None;
        e.claim_id = 0u;
      }
    }
  }

  void unclaim_peek_if_uncommitted(uint64_t stream_id, uint64_t claim_id) noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = streams_.find(stream_id);
    if (it == streams_.end()) {
      return;
    }
    auto& peeks = it->second.pending_peeks;
    auto pit = std::find_if(peeks.begin(), peeks.end(), [claim_id](const PendingPeek& p) {
      return p.claim_id == claim_id;
    });
    if (pit == peeks.end()) {
      return;
    }
    peeks.erase(pit);
    for (auto& e : it->second.entries) {
      if (e.claim_kind == ClaimKind::Peek && e.claim_id == claim_id) {
        e.claim_kind = ClaimKind::None;
        e.claim_id = 0u;
      }
    }
    if (it->second.entries.empty() && it->second.quarantined.empty() && peeks.empty()) {
      streams_.erase(it);
    }
  }

  std::vector<BufId> extract_sync_claimed(uint64_t stream_id, uint64_t claim_id) {
    std::vector<BufId> flat;
    std::lock_guard<std::mutex> lk(mu_);
    auto it = streams_.find(stream_id);
    if (it == streams_.end()) {
      return flat;
    }
    auto& entries = it->second.entries;
    auto& q = it->second.quarantined;
    size_t match_count = 0u;
    for (const auto& e : entries) {
      if (e.claim_kind == ClaimKind::Sync && e.claim_id == claim_id) {
        ++match_count;
      }
    }
    for (const auto& e : q) {
      if (e.claim_kind == ClaimKind::Sync && e.claim_id == claim_id) {
        ++match_count;
      }
    }
    // Strong exception safety: reserve BEFORE erasing/compacting any entries so
    // an allocation failure leaves Sync claims intact for UnclaimOnExit.
    flat.reserve(match_count);
    size_t dst = 0;
    for (size_t i = 0; i < entries.size(); ++i) {
      if (entries[i].claim_kind == ClaimKind::Sync && entries[i].claim_id == claim_id) {
        flat.push_back(entries[i].buf);
      } else {
        if (dst != i) {
          entries[dst] = entries[i];
        }
        ++dst;
      }
    }
    entries.resize(dst);
    if (entries.empty()) {
      it->second.latest_seq.clear();
    } else {
      prune_latest_seq_locked(it->second, it->second.min_dedup_seq);
    }
    size_t qdst = 0;
    for (size_t i = 0; i < q.size(); ++i) {
      if (q[i].claim_kind == ClaimKind::Sync && q[i].claim_id == claim_id) {
        flat.push_back(q[i].buf);
      } else {
        if (qdst != i) {
          q[qdst] = q[i];
        }
        ++qdst;
      }
    }
    q.resize(qdst);
    if (entries.empty() && q.empty() && it->second.pending_peeks.empty()) {
      streams_.erase(it);
    }
    return flat;
  }

  std::vector<BufId> extract_unclaimed_before(uint64_t stream_id, uint64_t cutoff) {
    std::vector<BufId> flat;
    std::lock_guard<std::mutex> lk(mu_);
    auto it = streams_.find(stream_id);
    if (it == streams_.end()) {
      return flat;
    }
    auto& entries = it->second.entries;
    size_t match_count = 0u;
    for (const auto& e : entries) {
      if (e.seq < cutoff && e.claim_kind == ClaimKind::None) {
        ++match_count;
      }
    }
    flat.reserve(match_count);
    size_t dst = 0;
    for (size_t i = 0; i < entries.size(); ++i) {
      if (entries[i].seq < cutoff && entries[i].claim_kind == ClaimKind::None) {
        flat.push_back(entries[i].buf);
      } else {
        if (dst != i) {
          entries[dst] = entries[i];
        }
        ++dst;
      }
    }
    entries.resize(dst);
    if (entries.empty()) {
      it->second.latest_seq.clear();
    } else {
      prune_latest_seq_locked(it->second, it->second.min_dedup_seq);
    }
    if (entries.empty() && it->second.quarantined.empty() &&
        it->second.pending_peeks.empty()) {
      streams_.erase(it);
    }
    return flat;
  }

  mutable std::mutex mu_;
  uint64_t next_seq_{1u};
  uint64_t next_claim_id_{1u};
  std::unordered_map<uint64_t, StreamSlot> streams_;
  std::array<std::recursive_mutex, kFastStreamLocks> fast_stream_locks_;
  std::mutex overflow_locks_mu_;
  std::unordered_map<uint64_t, std::shared_ptr<std::recursive_mutex>> overflow_stream_locks_;
};

// Cheap dynamic FD-headroom budget for Mesa's per-VkDeviceMemory DMA-BUF
// handle retention (Finding 7). Queries live RLIMIT_NOFILE on new exports and
// scans /proc/self/fd ONLY on init, on limit change, when estimated open FDs
// approach the reserved cap, or when a returned fd approaches the cap.
class DmabufFdBudget {
 public:
  struct Decision {
    bool allowed{true};
    size_t open_fds_est{0};
    size_t cap{0};
    size_t soft_limit{0};
  };

  Decision check_new_export(size_t live_exported_dmabufs) {
    const size_t soft = query_soft_nofile();
    const size_t reserve = std::clamp<size_t>(soft / 16u, 128u, 256u);
    const size_t cap = (soft > reserve) ? (soft - reserve) : 0u;

    std::lock_guard<std::mutex> lk(mu_);
    const bool limit_changed = (soft != last_soft_);
    const size_t est = live_exported_dmabufs + cached_other_fds_;
    const bool near_cap = (est + 64u >= cap);
    const bool due_for_near_rescan =
        near_cap &&
        (est >= cap || need_rescan_ ||
         live_exported_dmabufs >= last_scan_exports_ + 16u ||
         live_exported_dmabufs < last_scan_exports_);

    const bool low_limit = (soft <= 4096u);
    bool need_scan = (!initialized_ || limit_changed || need_rescan_ || due_for_near_rescan || low_limit);
    if (!need_scan) {
      // Cheap lowest-free-FD probe catches external FD bursts (e.g. 1,000 non-DMA-BUF
      // eventfds opened between exports) without scanning /proc/self/fd on normal paths.
      const int probe_fd = ::open("/dev/null", O_RDONLY | O_CLOEXEC);
      if (probe_fd < 0) {
        need_scan = true;
      } else {
        ::close(probe_fd);
        if (static_cast<size_t>(probe_fd) + 64u >= cap) {
          need_scan = true;
        }
      }
    }

    if (need_scan) {
      bool scan_failed = false;
      const size_t actual_open = count_open_fds(soft, &scan_failed);
      ++scan_count_;
      initialized_ = true;
      last_soft_ = soft;
      last_scan_exports_ = live_exported_dmabufs;
      if (scan_failed) {
        need_rescan_ = true;
        return Decision{false, actual_open, cap, soft};
      }
      need_rescan_ = false;
      cached_other_fds_ = (actual_open > live_exported_dmabufs)
          ? (actual_open - live_exported_dmabufs)
          : 0u;
      return Decision{actual_open < cap, actual_open, cap, soft};
    }
    return Decision{est < cap, est, cap, soft};
  }

  Decision check_new_exports(size_t live_exported_dmabufs, size_t count) {
    if (count == 0u) {
      return Decision{true, 0u, 0u, 0u};
    }
    Decision dec = check_new_export(live_exported_dmabufs);
    if (dec.allowed && count > 1u) {
      const size_t extra = count - 1u;
      const size_t projected =
          (extra > std::numeric_limits<size_t>::max() - dec.open_fds_est)
              ? std::numeric_limits<size_t>::max()
              : (dec.open_fds_est + extra);
      dec.allowed = (projected < dec.cap);
      dec.open_fds_est = projected;
    }
    return dec;
  }

  void observe_returned_fd(int fd) {
    if (fd < 0) {
      return;
    }
    std::lock_guard<std::mutex> lk(mu_);
    const size_t reserve = std::clamp<size_t>(last_soft_ / 16u, 128u, 256u);
    const size_t cap = (last_soft_ > reserve) ? (last_soft_ - reserve) : 0u;
    if (static_cast<size_t>(fd) + 32u >= cap) {
      need_rescan_ = true;
    }
  }

  size_t scan_count() const {
    std::lock_guard<std::mutex> lk(mu_);
    return scan_count_;
  }

 private:
  static size_t query_soft_nofile() {
    struct rlimit rl {};
    if (::getrlimit(RLIMIT_NOFILE, &rl) != 0) {
      return 4096u;
    }
    if (rl.rlim_cur == RLIM_INFINITY || rl.rlim_cur > 65536u) {
      return 65536u;
    }
    return static_cast<size_t>(rl.rlim_cur);
  }

  static size_t count_open_fds(size_t fail_closed_value, bool* scan_failed) {
    DIR* dir = ::opendir("/proc/self/fd");
    if (!dir) {
      if (scan_failed) {
        *scan_failed = true;
      }
      return fail_closed_value;
    }
    size_t count = 0u;
    while (struct dirent* de = ::readdir(dir)) {
      if (de->d_name[0] != '.') {
        ++count;
      }
    }
    ::closedir(dir);
    return count > 0u ? (count - 1u) : 0u;
  }

  mutable std::mutex mu_;
  bool initialized_{false};
  bool need_rescan_{false};
  size_t last_soft_{0};
  size_t cached_other_fds_{0};
  size_t last_scan_exports_{0};
  size_t scan_count_{0};
};

#ifndef MLX_AGX_PIN_TRACKER_ONLY

// True iff MLX_AGX=1 was set in the environment at startup.
bool requested();

// True while the initialized bridge is accepting new calls.
bool active();

// Notify before the Vulkan handle can be reused. Inline cleanup queues the
// invalidation for the next bridge resolve or drain, without re-locking it.
void on_destroy_buffer(VkBuffer buffer);

// True if `arr` is a pure metadata-only view op (Transpose, Slice, Split,
// Broadcast, Squeeze, ExpandDims, StopGradient, AsStrided, or contiguous
// Reshape/Flatten/Unflatten) that touches zero GPU memory and submits zero
// Vulkan commands. Such ops never require an AGX->Vulkan handoff.
bool is_zero_work_view(const array& arr);

// Attempt to execute `arr`'s primitive on AGX before Vulkan lowering.
// Returns true iff AGX handled the primitive (caller skips Vulkan eval_gpu).
// Returns false if unsupported or disabled (caller falls back to Vulkan).
bool try_eval_primitive(array& arr, const Stream& stream);

// Attempt to execute a Compiled SwiGLU tape (gate * sigmoid(gate) * up) on AGX
// directly from Compiled::eval_gpu without forcing a Vulkan handoff.
bool try_eval_compiled_swiglu(
    const std::vector<array>& tape,
    const std::vector<array>& tape_inputs,
    const std::vector<array>& tape_outputs,
    const std::vector<array>& inputs,
    std::vector<array>& outputs,
    const Stream& stream);

// Called immediately before Vulkan executes an unsupported primitive so any
// open AGX region flushes and hands its completion SYNC_FD to Vulkan.
// Skips zero-work metadata views and defers Compiled to Compiled::eval_gpu.
void before_vulkan_op(const array& arr, const Stream& stream);
void before_vulkan_op_force(const char* op_name, const Stream& stream);

// Called from gpu::finalize(stream) to flush open AGX work.
void finalize_stream(const Stream& stream);

// Called from gpu::synchronize(stream) to drain pending AGX work.
void synchronize_stream(const Stream& stream);

// Called from VulkanAllocator::clear_cache / set_cache_limit(0) (outside
// allocator mutex) to drain pending AGX work, release retained activation pins,
// and flush idle GEM unmaps even when caller omitted mx.synchronize() (§12).
void drain_for_cache_clear();

// Stop admission permanently and wait for calls before unloading the bridge.
void shutdown();

#endif // MLX_AGX_PIN_TRACKER_ONLY

} // namespace mlx::core::omarchy::agx_bridge
