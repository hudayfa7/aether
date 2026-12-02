// SPDX-License-Identifier: Apache-2.0
// Tests for the bridge's subscription QoS factories.
// No rclcpp::init or node, so the test never joins a running sim's DDS discovery.

#include <gtest/gtest.h>

#include <cstdint>

#include <rclcpp/qos.hpp>

#include "aether_ros_bridge/bridge_qos.hpp"

namespace {

bool same_time(const rmw_time_t& a, const rmw_time_t& b) {
    return a.sec == b.sec && a.nsec == b.nsec;
}

void expect_parity_except_depth(const rmw_qos_profile_t& a, const rmw_qos_profile_t& b) {
    EXPECT_EQ(a.history, b.history);
    EXPECT_EQ(a.reliability, b.reliability);
    EXPECT_EQ(a.durability, b.durability);
    EXPECT_TRUE(same_time(a.deadline, b.deadline));
    EXPECT_TRUE(same_time(a.lifespan, b.lifespan));
    EXPECT_EQ(a.liveliness, b.liveliness);
    EXPECT_TRUE(same_time(a.liveliness_lease_duration, b.liveliness_lease_duration));
    EXPECT_EQ(a.avoid_ros_namespace_conventions, b.avoid_ros_namespace_conventions);
}

}

TEST(BridgeQos, CloudTakesNewestFrameOnly) {
    const rmw_qos_profile_t c = aether_qos::cloud_qos().get_rmw_qos_profile();
    const rmw_qos_profile_t s = rclcpp::SensorDataQoS().get_rmw_qos_profile();

    EXPECT_EQ(aether_qos::CLOUD_QOS_DEPTH, 1u);
    EXPECT_EQ(c.history, RMW_QOS_POLICY_HISTORY_KEEP_LAST);
    EXPECT_EQ(c.depth, 1u);
    EXPECT_EQ(c.reliability, RMW_QOS_POLICY_RELIABILITY_BEST_EFFORT);
    EXPECT_EQ(c.durability, RMW_QOS_POLICY_DURABILITY_VOLATILE);
    EXPECT_NE(s.depth, 1u);
    expect_parity_except_depth(c, s);
}

// Odom is drained oldest-first, so its queue must span at most the 0.5 s stale bound.
TEST(BridgeQos, OdomDepthIsModestJitterAbsorberDifferingFromCloudOnlyInDepth) {
    const rmw_qos_profile_t o = aether_qos::odom_qos().get_rmw_qos_profile();
    const rmw_qos_profile_t c = aether_qos::cloud_qos().get_rmw_qos_profile();
    const rmw_qos_profile_t s = rclcpp::SensorDataQoS().get_rmw_qos_profile();

    EXPECT_EQ(o.history, RMW_QOS_POLICY_HISTORY_KEEP_LAST);
    EXPECT_EQ(o.depth, aether_qos::ODOM_QOS_DEPTH);
    EXPECT_EQ(o.reliability, RMW_QOS_POLICY_RELIABILITY_BEST_EFFORT);
    EXPECT_EQ(o.durability, RMW_QOS_POLICY_DURABILITY_VOLATILE);

    EXPECT_GT(aether_qos::ODOM_QOS_DEPTH, aether_qos::CLOUD_QOS_DEPTH);
    constexpr int64_t ODOM_PERIOD_NS = 8'035'000;
    constexpr int64_t PAIRING_FAIL_OPEN_NS = 500'000'000;  // ODOM_STALE_FALLBACK_NS
    EXPECT_LE(static_cast<int64_t>(aether_qos::ODOM_QOS_DEPTH) * ODOM_PERIOD_NS,
              PAIRING_FAIL_OPEN_NS);

    expect_parity_except_depth(o, s);
    expect_parity_except_depth(o, c);
    EXPECT_NE(o.depth, c.depth);
}

TEST(BridgeQos, RefusalChannelIsReliableVolatileAndMatchesTheRclpyDefault) {
    const rmw_qos_profile_t r = aether_qos::refusal_qos().get_rmw_qos_profile();
    EXPECT_EQ(r.history, RMW_QOS_POLICY_HISTORY_KEEP_LAST);
    EXPECT_EQ(r.depth, aether_qos::REFUSAL_QOS_DEPTH);
    EXPECT_EQ(aether_qos::REFUSAL_QOS_DEPTH, 10u);
    EXPECT_EQ(r.reliability, RMW_QOS_POLICY_RELIABILITY_RELIABLE);
    EXPECT_EQ(r.durability, RMW_QOS_POLICY_DURABILITY_VOLATILE);
    const rmw_qos_profile_t d = rclcpp::QoS(rclcpp::KeepLast(10)).get_rmw_qos_profile();
    EXPECT_EQ(r.reliability, d.reliability);
    EXPECT_EQ(r.durability, d.durability);
    EXPECT_EQ(r.depth, d.depth);
}
