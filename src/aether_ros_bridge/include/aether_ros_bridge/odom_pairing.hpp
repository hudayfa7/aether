// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>

struct OdomPairing {
    int index;
    bool stale_fallback;
};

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
