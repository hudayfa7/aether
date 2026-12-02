// SPDX-License-Identifier: Apache-2.0
// Hermetic tests for odom_pairing.hpp (std and gtest only, no ROS or GPU):
// stamp-nearest odom selection, OdomRing, stale-cloud drop and cloud decimation.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <random>
#include <thread>
#include <vector>

#include "aether_ros_bridge/odom_pairing.hpp"

namespace {
constexpr int64_t MS = 1'000'000;  // ns per millisecond

constexpr int64_t ODOM_PERIOD_NS = 8'035'000;  // 1 / 124.46 Hz
constexpr int64_t HALF_PERIOD_NS = 4'020'000;
constexpr int ODOM_PER_CLOUD_CYCLE = 46;

// x holds the sample index, so a torn stamp/pose copy shows as a mismatch.
OdomPose pose_of(int64_t k) {
    OdomPose p{};
    p[0] = static_cast<float>(k);
    return p;
}

int64_t abs_ns(int64_t v) { return v < 0 ? -v : v; }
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

TEST(OdomRing, FedAtFullRateWhileConsumerIsInsideItsCloudCycle) {
    OdomRing ring(ODOM_RING_CAPACITY);
    ring.push(0, pose_of(0));
    EXPECT_EQ(ring.take_push_count(), 1u);

    std::mutex m;
    std::condition_variable cv;
    bool cycle_started = false;
    bool burst_done = false;

    std::thread odom_thread([&] {
        {
            std::unique_lock<std::mutex> lk(m);
            cv.wait(lk, [&] { return cycle_started; });
        }
        for (int64_t k = 1; k <= ODOM_PER_CLOUD_CYCLE; ++k) {
            ring.push(k * ODOM_PERIOD_NS, pose_of(k));
        }
        {
            std::lock_guard<std::mutex> lk(m);
            burst_done = true;
        }
        cv.notify_one();
    });

    const OdomRing::Selection entry = ring.select(0, 500 * MS);
    ASSERT_EQ(entry.pairing.index, 0);
    EXPECT_EQ(entry.count, 1u);
    {
        std::lock_guard<std::mutex> lk(m);
        cycle_started = true;
    }
    cv.notify_one();
    {
        std::unique_lock<std::mutex> lk(m);
        cv.wait(lk, [&] { return burst_done; });
    }
    odom_thread.join();

    EXPECT_EQ(ring.take_push_count(), static_cast<uint64_t>(ODOM_PER_CLOUD_CYCLE));
    EXPECT_EQ(ring.take_push_count(), 0u);

    const int64_t cloud = 20 * ODOM_PERIOD_NS + 3 * MS;
    const OdomRing::Selection s = ring.select(cloud, 500 * MS);
    ASSERT_GE(s.pairing.index, 0);
    EXPECT_FALSE(s.pairing.stale_fallback);
    EXPECT_EQ(s.count, static_cast<size_t>(ODOM_PER_CLOUD_CYCLE + 1));
    EXPECT_EQ(s.oldest_stamp_ns, 0);
    EXPECT_EQ(s.newest_stamp_ns, ODOM_PER_CLOUD_CYCLE * ODOM_PERIOD_NS);
    EXPECT_EQ(s.paired_stamp_ns, 20 * ODOM_PERIOD_NS);
    EXPECT_LE(abs_ns(s.paired_stamp_ns - cloud), HALF_PERIOD_NS);
    EXPECT_EQ(s.pose[0], 20.0f);
}

// The consumer yields every 16 selections so an unfair futex cannot starve the producer.
TEST(OdomRing, ConcurrentPushAndSelectStayConsistent) {
    constexpr int64_t N = 4'096;
    OdomRing ring(ODOM_RING_CAPACITY);
    std::atomic<int64_t> pushed{0};
    std::atomic<bool> consumer_ready{false};

    std::thread producer([&] {
        while (!consumer_ready.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        for (int64_t k = 0; k < N; ++k) {
            ring.push(k * ODOM_PERIOD_NS, pose_of(k));
            pushed.store(k + 1, std::memory_order_release);
        }
    });

    std::mt19937_64 rng(42);
    uint64_t selections = 0;
    uint64_t drained = 0;
    uint64_t inconsistent = 0;
    consumer_ready.store(true, std::memory_order_release);
    while (pushed.load(std::memory_order_acquire) < N || selections < 2'000) {
        const int64_t p = pushed.load(std::memory_order_acquire);
        if (p == 0) {
            continue;
        }
        const int64_t k = static_cast<int64_t>(rng() % static_cast<uint64_t>(p));
        const int64_t jitter = static_cast<int64_t>(rng() % 8'000'000) - 4'000'000;
        const int64_t cloud = k * ODOM_PERIOD_NS + jitter;
        const OdomRing::Selection s = ring.select(cloud, 500 * MS);
        ++selections;
        if (s.pairing.index < 0) {
            ++inconsistent;
            continue;
        }
        const bool stamp_is_a_sample = (s.paired_stamp_ns % ODOM_PERIOD_NS) == 0;
        const int64_t k_of_stamp = s.paired_stamp_ns / ODOM_PERIOD_NS;
        if (!stamp_is_a_sample) ++inconsistent;
        if (s.pose[0] != static_cast<float>(k_of_stamp)) ++inconsistent;  // torn copy
        if (s.count == 0 || s.count > ODOM_RING_CAPACITY) ++inconsistent;
        if (static_cast<size_t>(s.pairing.index) >= s.count) ++inconsistent;
        if (s.oldest_stamp_ns > s.paired_stamp_ns || s.paired_stamp_ns > s.newest_stamp_ns) {
            ++inconsistent;
        }
        if (s.newest_stamp_ns - s.oldest_stamp_ns >
            static_cast<int64_t>(ODOM_RING_CAPACITY - 1) * ODOM_PERIOD_NS) {
            ++inconsistent;
        }
        drained += ring.take_push_count();
        if ((selections & 15) == 0) {
            std::this_thread::yield();
        }
    }
    producer.join();
    drained += ring.take_push_count();

    EXPECT_EQ(inconsistent, 0u) << "selections=" << selections;
    EXPECT_EQ(drained, static_cast<uint64_t>(N));
    EXPECT_GE(selections, 2'000u);

    const OdomRing::Selection fin = ring.select((N - 1) * ODOM_PERIOD_NS, 500 * MS);
    EXPECT_EQ(fin.count, ODOM_RING_CAPACITY);
    EXPECT_EQ(fin.oldest_stamp_ns,
              (N - static_cast<int64_t>(ODOM_RING_CAPACITY)) * ODOM_PERIOD_NS);
    EXPECT_EQ(fin.newest_stamp_ns, (N - 1) * ODOM_PERIOD_NS);
    EXPECT_EQ(fin.paired_stamp_ns, (N - 1) * ODOM_PERIOD_NS);
    EXPECT_EQ(fin.pose[0], static_cast<float>(N - 1));
}

TEST(OdomRing, PairsWithinHalfPeriodAcrossWholeSpanAfterWraparound) {
    OdomRing ring(ODOM_RING_CAPACITY);
    EXPECT_EQ(ring.capacity(), 512u);
    for (int64_t k = 0; k < 1000; ++k) {
        ring.push(k * ODOM_PERIOD_NS, pose_of(k));
    }

    const OdomRing::Selection probe = ring.select(999 * ODOM_PERIOD_NS, 500 * MS);
    ASSERT_GE(probe.pairing.index, 0);
    EXPECT_EQ(probe.count, 512u);
    EXPECT_EQ(probe.oldest_stamp_ns, 488 * ODOM_PERIOD_NS);
    EXPECT_EQ(probe.newest_stamp_ns, 999 * ODOM_PERIOD_NS);
    EXPECT_EQ(probe.newest_stamp_ns - probe.oldest_stamp_ns, 511 * ODOM_PERIOD_NS);

    int64_t worst_dt = 0;
    size_t probes = 0;
    for (int64_t t = probe.oldest_stamp_ns; t <= probe.newest_stamp_ns; t += 500'000) {
        const OdomRing::Selection s = ring.select(t, 500 * MS);
        ASSERT_GE(s.pairing.index, 0);
        EXPECT_FALSE(s.pairing.stale_fallback) << "t=" << t;
        worst_dt = std::max(worst_dt, abs_ns(s.paired_stamp_ns - t));
        EXPECT_EQ(s.pose[0], static_cast<float>(s.paired_stamp_ns / ODOM_PERIOD_NS));
        ++probes;
    }
    EXPECT_LE(worst_dt, HALF_PERIOD_NS);
    EXPECT_GT(probes, 8'000u);

    const OdomRing::Selection dead = ring.select(999 * ODOM_PERIOD_NS + 600 * MS, 500 * MS);
    EXPECT_TRUE(dead.pairing.stale_fallback);
    EXPECT_EQ(dead.paired_stamp_ns, 999 * ODOM_PERIOD_NS);

    const int64_t ancient = probe.oldest_stamp_ns - 600 * MS;
    const OdomRing::Selection old = ring.select(ancient, 500 * MS);
    EXPECT_FALSE(old.pairing.stale_fallback);
    EXPECT_EQ(old.paired_stamp_ns, 488 * ODOM_PERIOD_NS);
    EXPECT_TRUE(should_drop_cloud(old.newest_stamp_ns, ancient, CLOUD_STALE_DROP_NS));
}

TEST(CloudStaleDrop, StrictOneSecondBoundAgainstNewestOdom) {
    EXPECT_EQ(CLOUD_STALE_DROP_NS, 1'000'000'000);
    const int64_t newest = 50'000 * MS;
    EXPECT_FALSE(should_drop_cloud(newest, newest - 999 * MS, CLOUD_STALE_DROP_NS));
    EXPECT_FALSE(should_drop_cloud(newest, newest - 1000 * MS, CLOUD_STALE_DROP_NS));
    EXPECT_TRUE(should_drop_cloud(newest, newest - 1000 * MS - 1, CLOUD_STALE_DROP_NS));
    EXPECT_TRUE(should_drop_cloud(newest, newest - 1001 * MS, CLOUD_STALE_DROP_NS));
    EXPECT_FALSE(should_drop_cloud(newest, newest, CLOUD_STALE_DROP_NS));
    EXPECT_FALSE(should_drop_cloud(newest, newest + 3000 * MS, CLOUD_STALE_DROP_NS));
    EXPECT_FALSE(should_drop_cloud(newest, newest - 1500 * MS, 2 * CLOUD_STALE_DROP_NS));
}

TEST(CloudDecimation, OrganizedStrideTwoKeepsEvenRowsAndColumnsExactly) {
    EXPECT_EQ(CLOUD_DECIMATION_STRIDE, 2u);
    EXPECT_TRUE(cloud_is_organized(480));
    EXPECT_TRUE(cloud_is_organized(2));
    EXPECT_FALSE(cloud_is_organized(1));
    EXPECT_FALSE(cloud_is_organized(0));

    const uint32_t w = 640;
    const uint32_t h = 480;
    const size_t n = decimated_point_count(w, h, 2);
    EXPECT_EQ(n, 76'800u);
    EXPECT_EQ(decimated_point_index(0, w, h, 2), 0u);

    std::vector<uint8_t> kept(static_cast<size_t>(w) * h, 0);
    for (size_t k = 0; k < n; ++k) {
        const size_t idx = decimated_point_index(k, w, h, 2);
        ASSERT_LT(idx, kept.size()) << "k=" << k;
        EXPECT_EQ(kept[idx], 0) << "duplicate index " << idx;
        kept[idx] = 1;
    }
    for (uint32_t r = 0; r < h; ++r) {
        for (uint32_t c = 0; c < w; ++c) {
            const uint8_t expected = (r % 2 == 0 && c % 2 == 0) ? 1 : 0;
            ASSERT_EQ(kept[static_cast<size_t>(r) * w + c], expected)
                << "r=" << r << " c=" << c;
        }
    }
}

TEST(CloudDecimation, OddDimsFlatCloudStrideOneAndEmptyEdges) {
    // 5 wide × 3 high: rows {0,2} × cols {0,2,4} = 6; far corner (2,4) = 14.
    EXPECT_EQ(decimated_point_count(5, 3, 2), 6u);
    EXPECT_EQ(decimated_point_index(5, 5, 3, 2), 14u);
    EXPECT_EQ(decimated_point_index(2, 5, 3, 2), 4u);
    EXPECT_EQ(decimated_point_index(3, 5, 3, 2), 10u);

    EXPECT_EQ(decimated_point_count(7, 1, 2), 4u);
    for (size_t k = 0; k < 4; ++k) {
        EXPECT_EQ(decimated_point_index(k, 7, 1, 2), 2 * k);
    }

    EXPECT_EQ(decimated_point_count(4, 3, 1), 12u);
    for (size_t k = 0; k < 12; ++k) {
        EXPECT_EQ(decimated_point_index(k, 4, 3, 1), k);
    }

    EXPECT_EQ(decimated_point_count(0, 480, 2), 0u);
    EXPECT_EQ(decimated_point_count(640, 0, 2), 0u);
    EXPECT_EQ(decimated_point_count(0, 0, 2), 0u);

    // Stride 0 clamps to 1 (identity), never a division by zero.
    EXPECT_EQ(decimated_point_count(4, 3, 0), 12u);
    EXPECT_EQ(decimated_point_index(7, 4, 3, 0), 7u);
}
