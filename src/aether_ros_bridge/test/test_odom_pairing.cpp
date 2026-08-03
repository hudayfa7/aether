// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

#include "aether_ros_bridge/odom_pairing.hpp"

namespace {
constexpr int64_t MS = 1'000'000;
}

TEST(OdomPairing, SelectsStampNearestNotLatestArrival) {
    const std::array<int64_t, 2> stamps = {100 * MS, 140 * MS};
    const size_t last_pushed = 1;

    const OdomPairing r = select_odom_for_cloud(
        stamps.data(), stamps.size(), last_pushed, 110 * MS, 500 * MS);

    EXPECT_EQ(r.index, 0);
    EXPECT_FALSE(r.stale_fallback);
    EXPECT_NE(static_cast<size_t>(r.index), last_pushed);
}

TEST(OdomPairing, StaleBufferFailsOpenToLatestArrival) {
    const std::array<int64_t, 2> stamps = {1000 * MS, 1100 * MS};
    const size_t last_pushed = 1;

    OdomPairing r = select_odom_for_cloud(
        stamps.data(), stamps.size(), last_pushed, 1700 * MS, 500 * MS);
    EXPECT_TRUE(r.stale_fallback);
    EXPECT_EQ(static_cast<size_t>(r.index), last_pushed);

    r = select_odom_for_cloud(
        stamps.data(), stamps.size(), last_pushed, 1600 * MS, 500 * MS);
    EXPECT_FALSE(r.stale_fallback);
    EXPECT_EQ(stamps[static_cast<size_t>(r.index)], 1100 * MS);
}

TEST(OdomPairing, FutureSideExemptFromStaleBound) {
    const std::array<int64_t, 1> stamps = {2000 * MS};

    const OdomPairing r = select_odom_for_cloud(
        stamps.data(), stamps.size(), 0, 1200 * MS, 500 * MS);

    EXPECT_EQ(r.index, 0);
    EXPECT_FALSE(r.stale_fallback);
}

TEST(OdomPairing, EquidistantTieBreaksToLaterStamp) {
    const std::array<int64_t, 2> forward = {995 * MS, 1005 * MS};
    const std::array<int64_t, 2> reversed = {1005 * MS, 995 * MS};

    const OdomPairing rf = select_odom_for_cloud(
        forward.data(), forward.size(), 1, 1000 * MS, 500 * MS);
    const OdomPairing rr = select_odom_for_cloud(
        reversed.data(), reversed.size(), 1, 1000 * MS, 500 * MS);

    EXPECT_EQ(forward[static_cast<size_t>(rf.index)], 1005 * MS);
    EXPECT_EQ(reversed[static_cast<size_t>(rr.index)], 1005 * MS);
    EXPECT_FALSE(rf.stale_fallback);
    EXPECT_FALSE(rr.stale_fallback);
}

TEST(OdomPairing, SelectionInvariantUnderArrivalOrder) {
    std::vector<int64_t> stamps = {90 * MS, 100 * MS, 140 * MS};
    std::sort(stamps.begin(), stamps.end());

    int permutations = 0;
    do {
        const OdomPairing r = select_odom_for_cloud(
            stamps.data(), stamps.size(), 0, 111 * MS, 500 * MS);
        ASSERT_GE(r.index, 0);
        EXPECT_EQ(stamps[static_cast<size_t>(r.index)], 100 * MS)
            << "permutation #" << permutations;
        EXPECT_FALSE(r.stale_fallback);
        ++permutations;
    } while (std::next_permutation(stamps.begin(), stamps.end()));

    EXPECT_EQ(permutations, 6);
}

TEST(OdomPairing, EmptyBufferReturnsSentinel) {
    const OdomPairing r = select_odom_for_cloud(nullptr, 0, 0, 1000 * MS, 500 * MS);
    EXPECT_EQ(r.index, -1);
    EXPECT_FALSE(r.stale_fallback);
}
