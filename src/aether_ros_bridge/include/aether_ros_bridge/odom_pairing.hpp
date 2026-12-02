// SPDX-License-Identifier: Apache-2.0
// Odom-to-cloud pairing by stamp, a thread-safe odom ring and cloud decimation helpers.
// Std-only (no ROS, no FFI) so the unit test can compile this header on its own.

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

// ODOM_RING_CAPACITY: ~4 s at ~124 Hz odom, so any non-stale cloud has odom on both sides.
constexpr size_t ODOM_RING_CAPACITY = 512;
constexpr int64_t CLOUD_STALE_DROP_NS = 1'000'000'000;
// CLOUD_DECIMATION_STRIDE: 2 px is 7.7 cm at 19.1 m, still under one 0.2 m cell.
constexpr uint32_t CLOUD_DECIMATION_STRIDE = 2;

/// The flattened 7-float pose the FFI consumes: x y z qx qy qz qw.
using OdomPose = std::array<float, 7>;

struct OdomPairing {
    int index;
    bool stale_fallback;
};

/// If even the nearest odom is too old, the stream died: fall back to the latest arrival.
inline OdomPairing select_odom_for_cloud(const int64_t* stamps_ns, size_t count,
                                         size_t last_pushed, int64_t cloud_stamp_ns,
                                         int64_t stale_bound_ns) {
    if (count == 0) {
        return {-1, false};
    }

    const auto distance = [cloud_stamp_ns](int64_t stamp_ns) {
        const int64_t d = stamp_ns - cloud_stamp_ns;
        return d < 0 ? -d : d;
    };

    size_t best = 0;
    for (size_t i = 1; i < count; ++i) {
        const int64_t d_i = distance(stamps_ns[i]);
        const int64_t d_best = distance(stamps_ns[best]);
        if (d_i < d_best || (d_i == d_best && stamps_ns[i] > stamps_ns[best])) {
            best = i;
        }
    }

    if (cloud_stamp_ns - stamps_ns[best] > stale_bound_ns) {
        return {static_cast<int>(last_pushed), true};
    }
    return {static_cast<int>(best), false};
}

inline bool should_drop_cloud(int64_t newest_ring_stamp_ns, int64_t cloud_stamp_ns,
                              int64_t stale_drop_ns) {
    return newest_ring_stamp_ns - cloud_stamp_ns > stale_drop_ns;
}

inline bool cloud_is_organized(uint32_t height) { return height > 1; }

inline uint32_t decimated_axis_count(uint32_t n, uint32_t stride) {
    const uint32_t s = stride < 1 ? 1 : stride;
    return (n + s - 1) / s;
}

inline size_t decimated_point_count(uint32_t width, uint32_t height, uint32_t stride) {
    return static_cast<size_t>(decimated_axis_count(height, stride)) *
           static_cast<size_t>(decimated_axis_count(width, stride));
}

inline size_t decimated_point_index(size_t k, uint32_t width, uint32_t height,
                                    uint32_t stride) {
    const uint32_t s = stride < 1 ? 1 : stride;
    const size_t cols = decimated_axis_count(width, s);
    (void)height;
    if (cols == 0) {
        return 0;
    }
    const size_t row = (k / cols) * s;
    const size_t col = (k % cols) * s;
    return row * static_cast<size_t>(width) + col;
}

class OdomRing {
public:
    explicit OdomRing(size_t capacity)
        : stamps_(capacity < 1 ? 1 : capacity, 0), poses_(capacity < 1 ? 1 : capacity) {}

    struct Selection {
        OdomPairing pairing{-1, false};
        int64_t paired_stamp_ns = 0;
        OdomPose pose{};
        int64_t oldest_stamp_ns = 0;
        int64_t newest_stamp_ns = 0;
        size_t count = 0;
    };

    void push(int64_t stamp_ns, const OdomPose& pose) {
        std::lock_guard<std::mutex> lock(mu_);
        const size_t i = next_;
        stamps_[i] = stamp_ns;
        poses_[i] = pose;
        last_ = i;
        next_ = (i + 1) % stamps_.size();
        if (count_ < stamps_.size()) {
            ++count_;
        }
        ++pushed_since_take_;
    }

    Selection select(int64_t cloud_stamp_ns, int64_t stale_bound_ns) const {
        std::lock_guard<std::mutex> lock(mu_);
        Selection s;
        s.count = count_;
        s.pairing =
            select_odom_for_cloud(stamps_.data(), count_, last_, cloud_stamp_ns, stale_bound_ns);
        if (s.pairing.index < 0) {
            return s;
        }
        const size_t idx = static_cast<size_t>(s.pairing.index);
        s.paired_stamp_ns = stamps_[idx];
        s.pose = poses_[idx];
        const auto extent = std::minmax_element(
            stamps_.begin(), stamps_.begin() + static_cast<std::ptrdiff_t>(count_));
        s.oldest_stamp_ns = *extent.first;
        s.newest_stamp_ns = *extent.second;
        return s;
    }

    uint64_t take_push_count() {
        std::lock_guard<std::mutex> lock(mu_);
        const uint64_t n = pushed_since_take_;
        pushed_since_take_ = 0;
        return n;
    }

    size_t capacity() const { return stamps_.size(); }

private:
    mutable std::mutex mu_;
    std::vector<int64_t> stamps_;
    std::vector<OdomPose> poses_;
    size_t count_ = 0;
    size_t next_ = 0;
    size_t last_ = 0;
    uint64_t pushed_since_take_ = 0;
};
