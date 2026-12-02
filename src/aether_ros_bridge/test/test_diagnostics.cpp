// SPDX-License-Identifier: Apache-2.0
// Tests for the AetherDiagnostics to DiagnosticArray builder; no ROS context or Rust lib.

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "aether_ros_bridge/diagnostics.hpp"

namespace {

aether_diag::BridgeTiming bridge_sample() {
    aether_diag::BridgeTiming b{};
    b.cloud_age_ms = 87.25f;
    b.odom_pair_dt_ms = 3.5f;
    b.ring_span_ms = 4105.875f;
    b.ring_count = 46;
    b.cloud_points_in = 76800;
    b.clouds_dropped_stale = 0;
    b.tf_drops = 2;
    b.target_refusals_unmatched = 3;
    return b;
}

AetherDiagnostics sample() {
    AetherDiagnostics d{};
    d.cycle_time_ms = 12.5f;
    d.gain_effective = 61.5f;
    d.gain_raw = 123;
    d.low_gain_streak = 2;
    d.pheromone_count = 4;
    d.peer_graph_node_count = 5;
    d.graph_node_count = 6;
    d.frontier_live = 7;
    d.frontier_retired = 3;
    d.mode = 1;
    return d;
}

std::vector<std::string> keys_of(const diagnostic_msgs::msg::DiagnosticStatus& s) {
    std::vector<std::string> out;
    for (const auto& kv : s.values) {
        out.push_back(kv.key);
    }
    return out;
}

std::string value_of(const diagnostic_msgs::msg::DiagnosticStatus& s,
                     const std::string& key) {
    for (const auto& kv : s.values) {
        if (kv.key == key) {
            return kv.value;
        }
    }
    return "<missing:" + key + ">";
}

}  // namespace

TEST(Diagnostics, KeysAndValuesProjectTheStructInContractOrder) {
    const auto s = aether_diag::build_status(sample(), 0);
    const std::vector<std::string> expected_keys = {
        "cycle_time_ms", "mode", "gain_raw", "gain_effective",
        "low_gain_streak", "pheromone_count", "peer_graph_node_count",
        "graph_node_count", "frontier_live", "frontier_retired"};
    EXPECT_EQ(keys_of(s), expected_keys);
    EXPECT_EQ(value_of(s, "cycle_time_ms"), "12.500");
    EXPECT_EQ(value_of(s, "mode"), "GLOBAL");
    EXPECT_EQ(value_of(s, "gain_raw"), "123");
    EXPECT_EQ(value_of(s, "gain_effective"), "61.500");
    EXPECT_EQ(value_of(s, "low_gain_streak"), "2");
    EXPECT_EQ(value_of(s, "pheromone_count"), "4");
    EXPECT_EQ(value_of(s, "peer_graph_node_count"), "5");
    EXPECT_EQ(value_of(s, "graph_node_count"), "6");
    EXPECT_EQ(value_of(s, "frontier_live"), "7");
    EXPECT_EQ(value_of(s, "frontier_retired"), "3");
}

TEST(Diagnostics, ModeCodesMapToLocalGlobalDoneAndUnknownWarns) {
    AetherDiagnostics d = sample();
    d.mode = 0;
    auto s = aether_diag::build_status(d, 0);
    EXPECT_EQ(value_of(s, "mode"), "LOCAL");
    EXPECT_EQ(s.level, diagnostic_msgs::msg::DiagnosticStatus::OK);

    d.mode = 1;
    s = aether_diag::build_status(d, 0);
    EXPECT_EQ(value_of(s, "mode"), "GLOBAL");
    EXPECT_EQ(s.level, diagnostic_msgs::msg::DiagnosticStatus::OK);

    d.mode = 2;
    s = aether_diag::build_status(d, 0);
    EXPECT_EQ(value_of(s, "mode"), "DONE");
    EXPECT_EQ(s.level, diagnostic_msgs::msg::DiagnosticStatus::OK);

    d.mode = 7;
    s = aether_diag::build_status(d, 0);
    EXPECT_EQ(value_of(s, "mode"), "UNKNOWN(7)");
    EXPECT_EQ(s.level, diagnostic_msgs::msg::DiagnosticStatus::WARN);
    EXPECT_NE(s.message.find("unrecognized mode code 7"), std::string::npos)
        << s.message;
}

TEST(Diagnostics, CycleBudgetThresholdIsStrictAndMessageNamesTheBudget) {
    AetherDiagnostics d = sample();

    d.cycle_time_ms = 100.0f;
    auto s = aether_diag::build_status(d, 0);
    EXPECT_EQ(s.level, diagnostic_msgs::msg::DiagnosticStatus::OK);
    EXPECT_EQ(s.message, "cycle 100.000 ms within 100 ms budget");

    d.cycle_time_ms = std::nextafter(100.0f, std::numeric_limits<float>::infinity());
    s = aether_diag::build_status(d, 0);
    EXPECT_EQ(s.level, diagnostic_msgs::msg::DiagnosticStatus::WARN);
    EXPECT_NE(s.message.find("exceeded 100 ms budget"), std::string::npos) << s.message;

    d.cycle_time_ms = 250.25f;
    s = aether_diag::build_status(d, 0);
    EXPECT_EQ(s.level, diagnostic_msgs::msg::DiagnosticStatus::WARN);
    EXPECT_EQ(s.message, "cycle 250.250 ms exceeded 100 ms budget");
    EXPECT_EQ(value_of(s, "cycle_time_ms"), "250.250");

    d.cycle_time_ms = 12.5f;
    s = aether_diag::build_status(d, 0);
    EXPECT_EQ(s.level, diagnostic_msgs::msg::DiagnosticStatus::OK);
    EXPECT_EQ(s.message, "cycle 12.500 ms within 100 ms budget");
}

TEST(Diagnostics, ArrayCarriesOneNamedStatusWithDroneIdAndStamp) {
    builtin_interfaces::msg::Time stamp;
    stamp.sec = 1234;
    stamp.nanosec = 567;
    const auto arr = aether_diag::build_array(sample(), 3, stamp);
    ASSERT_EQ(arr.status.size(), 1u);
    EXPECT_EQ(arr.header.stamp.sec, 1234);
    EXPECT_EQ(arr.header.stamp.nanosec, 567u);
    EXPECT_EQ(arr.status[0].name, "aether_planner");
    EXPECT_EQ(arr.status[0].hardware_id, "3");

    const auto other = aether_diag::build_array(sample(), 12, stamp);
    EXPECT_EQ(other.status[0].hardware_id, "12");
}

TEST(Diagnostics, ZeroSnapshotAndLargeValuesFormatStably) {
    AetherDiagnostics zero{};
    const auto s0 = aether_diag::build_status(zero, 0);
    EXPECT_EQ(value_of(s0, "cycle_time_ms"), "0.000");
    EXPECT_EQ(value_of(s0, "gain_effective"), "0.000");
    EXPECT_EQ(value_of(s0, "gain_raw"), "0");
    EXPECT_EQ(value_of(s0, "mode"), "LOCAL");
    EXPECT_EQ(s0.level, diagnostic_msgs::msg::DiagnosticStatus::OK);

    AetherDiagnostics big{};
    big.gain_raw = 4294967295u;
    big.gain_effective = 2147483648.0f;
    big.pheromone_count = 4294967295u;
    const auto s1 = aether_diag::build_status(big, 0);
    EXPECT_EQ(value_of(s1, "gain_raw"), "4294967295");
    EXPECT_EQ(value_of(s1, "gain_effective"), "2147483648.000");
    EXPECT_EQ(value_of(s1, "pheromone_count"), "4294967295");
}

TEST(Diagnostics, BridgeTimingAppendsSevenKeysAfterUnchangedC12Keys) {
    const auto base = aether_diag::build_status(sample(), 0);
    const auto with = aether_diag::build_status(sample(), 0, bridge_sample());
    ASSERT_EQ(base.values.size(), 10u);
    ASSERT_EQ(with.values.size(), 18u);
    for (size_t i = 0; i < 10; ++i) {
        EXPECT_EQ(with.values[i].key, base.values[i].key) << "i=" << i;
        EXPECT_EQ(with.values[i].value, base.values[i].value) << "i=" << i;
    }
    const std::vector<std::string> tail = {
        "cloud_age_ms", "odom_pair_dt_ms", "ring_span_ms", "ring_count",
        "cloud_points_in", "clouds_dropped_stale", "tf_drops"};
    const auto keys = keys_of(with);
    EXPECT_EQ(std::vector<std::string>(keys.begin() + 10, keys.begin() + 17), tail);
    EXPECT_EQ(value_of(with, "cloud_age_ms"), "87.250");
    EXPECT_EQ(value_of(with, "odom_pair_dt_ms"), "3.500");
    EXPECT_EQ(value_of(with, "ring_span_ms"), "4105.875");
    EXPECT_EQ(value_of(with, "ring_count"), "46");
    EXPECT_EQ(value_of(with, "cloud_points_in"), "76800");
    EXPECT_EQ(value_of(with, "clouds_dropped_stale"), "0");
    EXPECT_EQ(value_of(with, "tf_drops"), "2");

    builtin_interfaces::msg::Time stamp;
    stamp.sec = 7;
    const auto arr_with = aether_diag::build_array(sample(), 3, stamp, bridge_sample());
    ASSERT_EQ(arr_with.status.size(), 1u);
    EXPECT_EQ(arr_with.status[0].values.size(), 18u);
    EXPECT_EQ(arr_with.status[0].hardware_id, "3");
    const auto arr_without = aether_diag::build_array(sample(), 3, stamp);
    ASSERT_EQ(arr_without.status.size(), 1u);
    EXPECT_EQ(arr_without.status[0].values.size(), 10u);
}

TEST(Diagnostics, BridgeFieldsFormatStablyAndNeverChangeLevelOrMessage) {
    aether_diag::BridgeTiming b = bridge_sample();
    b.cloud_age_ms = -12.5f;  // cloud newer than every odom sample
    b.ring_count = static_cast<uint64_t>(1) << 40;
    b.clouds_dropped_stale = 4294967296ull;
    b.tf_drops = 0;

    const auto s = aether_diag::build_status(sample(), 0, b);
    EXPECT_EQ(value_of(s, "cloud_age_ms"), "-12.500");
    EXPECT_EQ(value_of(s, "ring_count"), "1099511627776");
    EXPECT_EQ(value_of(s, "clouds_dropped_stale"), "4294967296");
    EXPECT_EQ(value_of(s, "tf_drops"), "0");

    const auto base_ok = aether_diag::build_status(sample(), 0);
    EXPECT_EQ(s.level, diagnostic_msgs::msg::DiagnosticStatus::OK);
    EXPECT_EQ(s.level, base_ok.level);
    EXPECT_EQ(s.message, base_ok.message);

    AetherDiagnostics slow = sample();
    slow.cycle_time_ms = 250.25f;
    const auto warn_base = aether_diag::build_status(slow, 0);
    const auto warn_with = aether_diag::build_status(slow, 0, b);
    EXPECT_EQ(warn_with.level, diagnostic_msgs::msg::DiagnosticStatus::WARN);
    EXPECT_EQ(warn_with.level, warn_base.level);
    EXPECT_EQ(warn_with.message, warn_base.message);
    EXPECT_EQ(warn_with.message, "cycle 250.250 ms exceeded 100 ms budget");
}

TEST(Diagnostics, UnmatchedRefusalCounterIsTheOneAdditiveLastKey) {
    aether_diag::BridgeTiming b = bridge_sample();
    const auto s3 = aether_diag::build_status(sample(), 0, b);
    ASSERT_EQ(s3.values.size(), 18u);
    EXPECT_EQ(s3.values.back().key, "target_refusals_unmatched");
    EXPECT_EQ(s3.values.back().value, "3");
    EXPECT_EQ(s3.values[16].key, "tf_drops");

    b.target_refusals_unmatched = 4294967296ull;
    const auto big = aether_diag::build_status(sample(), 0, b);
    EXPECT_EQ(value_of(big, "target_refusals_unmatched"), "4294967296");
    const auto base_ok = aether_diag::build_status(sample(), 0);
    EXPECT_EQ(big.level, base_ok.level);
    EXPECT_EQ(big.message, base_ok.message);

    aether_diag::BridgeTiming zero{};
    EXPECT_EQ(value_of(aether_diag::build_status(sample(), 0, zero),
                       "target_refusals_unmatched"),
              "0");
}

TEST(Diagnostics, FrontierResidueIsTheOneAdditiveLastKey) {
    const auto base = aether_diag::build_status(sample(), 0, bridge_sample());
    const auto with = aether_diag::build_status(sample(), 0, bridge_sample(), 2u);
    ASSERT_EQ(base.values.size(), 18u);
    ASSERT_EQ(with.values.size(), 19u);
    for (size_t i = 0; i < 18; ++i) {
        EXPECT_EQ(with.values[i].key, base.values[i].key) << "i=" << i;
        EXPECT_EQ(with.values[i].value, base.values[i].value) << "i=" << i;
    }
    EXPECT_EQ(with.values.back().key, "frontier_residue");
    EXPECT_EQ(with.values.back().value, "2");
    EXPECT_EQ(with.values[17].key, "target_refusals_unmatched");
    EXPECT_EQ(with.level, base.level);
    EXPECT_EQ(with.message, base.message);

    const auto c12 = aether_diag::build_status(sample(), 0);
    const auto c12_with =
        aether_diag::build_status(sample(), 0, std::nullopt, std::numeric_limits<uint32_t>::max());
    ASSERT_EQ(c12_with.values.size(), 11u);
    for (size_t i = 0; i < 10; ++i) {
        EXPECT_EQ(c12_with.values[i].key, c12.values[i].key) << "i=" << i;
        EXPECT_EQ(c12_with.values[i].value, c12.values[i].value) << "i=" << i;
    }
    EXPECT_EQ(c12_with.values.back().key, "frontier_residue");
    EXPECT_EQ(c12_with.values.back().value, "4294967295");

    AetherDiagnostics slow = sample();
    slow.cycle_time_ms = 250.25f;
    const auto warn = aether_diag::build_status(slow, 0, bridge_sample(), 5u);
    EXPECT_EQ(warn.level, diagnostic_msgs::msg::DiagnosticStatus::WARN);
    EXPECT_EQ(warn.message, aether_diag::build_status(slow, 0, bridge_sample()).message);

    builtin_interfaces::msg::Time stamp;
    stamp.sec = 9;
    const auto arr = aether_diag::build_array(sample(), 1, stamp, bridge_sample(), 0u);
    ASSERT_EQ(arr.status.size(), 1u);
    EXPECT_EQ(arr.status[0].values.back().key, "frontier_residue");
    EXPECT_EQ(arr.status[0].values.back().value, "0");
    EXPECT_EQ(aether_diag::build_array(sample(), 1, stamp, bridge_sample()).status[0].values.size(),
              18u);
}
