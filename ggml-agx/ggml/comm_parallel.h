// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <system_error>
#include <thread>

// The caller serializes start, run, and stop. Callbacks must not throw.
class ba_parallel_links {
public:
    ~ba_parallel_links() {
        stop();
    }

    bool start() {
        if (workers_[0].joinable()) {
            return true;
        }

        stopping_ = false;
        generation_ = 0;
        try {
            for (unsigned i = 0; i < workers_.size(); ++i) {
                workers_[i] = std::thread([this, i] { work(i + 1); });
            }
        } catch (const std::system_error &) {
            stop();
            return false;
        }
        return true;
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
        }
        ready_.notify_all();
        for (auto &worker : workers_) {
            if (worker.joinable()) {
                worker.join();
            }
        }
    }

    template<class F>
    int run(F fn) {
        if (!workers_[0].joinable()) {
            return -1;
        }

        {
            std::lock_guard<std::mutex> lock(mutex_);
            closure_ = &fn;
            invoke_ = [](void *closure, unsigned lane) -> int {
                return (*static_cast<F *>(closure))(lane);
            };
            pending_ = workers_.size();
            ++generation_;
        }
        ready_.notify_all();

        const int result = fn(0);
        std::unique_lock<std::mutex> lock(mutex_);
        done_.wait(lock, [this] { return pending_ == 0; });
        closure_ = nullptr;
        invoke_ = nullptr;
        if (result != 0) {
            return result;
        }
        for (int worker_result : results_) {
            if (worker_result != 0) {
                return worker_result;
            }
        }
        return 0;
    }

private:
    void work(unsigned lane) {
        std::uint64_t seen = 0;
        std::unique_lock<std::mutex> lock(mutex_);
        for (;;) {
            ready_.wait(lock, [this, &seen] { return stopping_ || generation_ != seen; });
            if (stopping_) {
                return;
            }
            seen = generation_;
            auto invoke = invoke_;
            auto closure = closure_;
            lock.unlock();
            const int result = invoke(closure, lane);
            lock.lock();
            results_[lane - 1] = result;
            if (--pending_ == 0) {
                done_.notify_one();
            }
        }
    }

    std::mutex mutex_;
    std::condition_variable ready_;
    std::condition_variable done_;
    std::array<std::thread, 2> workers_;
    std::array<int, 2> results_{};
    std::uint64_t generation_ = 0;
    std::size_t pending_ = 0;
    bool stopping_ = false;
    void *closure_ = nullptr;
    int (*invoke_)(void *, unsigned) = nullptr;
};
