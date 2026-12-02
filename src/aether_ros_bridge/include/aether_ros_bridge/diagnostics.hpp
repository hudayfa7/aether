// SPDX-License-Identifier: Apache-2.0
// Builds the per-drone aether/diagnostics DiagnosticArray from AetherDiagnostics.
// Header-only and free of rclcpp so it can be tested without a ROS context.

#pragma once

#include <cstdint>
#include <cstdio>
#include <optional>
#include <string>

#include <builtin_interfaces/msg/time.hpp>
#include <diagnostic_msgs/msg/diagnostic_array.hpp>
#include <diagnostic_msgs/msg/diagnostic_status.hpp>
#include <diagnostic_msgs/msg/key_value.hpp>

extern "C" {
#include "aether_ros_bridge/aether_core_ffi.h"
}

namespace aether_diag {
constexpr float CYCLE_BUDGET_MS = 100.0f;

constexpr const char* STATUS_NAME = "aether_planner";

// Must cover every FFI mode code; an unknown code shows as UNKNOWN(n) and raises WARN.
inline std::string mode_name(uint8_t mode) {
    switch (mode) {
        case 0: return "LOCAL";
        case 1: return "GLOBAL";
        case 2: return "DONE";
        default: return "UNKNOWN(" + std::to_string(static_cast<unsigned>(mode)) + ")";
    }
}

inline bool mode_is_known(uint8_t mode) { return mode <= 2; }

inline std::string format_ms(float value) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.3f", static_cast<double>(value));
    return std::string(buf);
}

inline diagnostic_msgs::msg::KeyValue kv(const char* key, const std::string& value) {
    diagnostic_msgs::msg::KeyValue out;
    out.key = key;
    out.value = value;
    return out;
}

// Bridge-side cycle stats; the drop and refusal counters are cumulative since node start.
struct BridgeTiming {
    // Newest ring odom stamp minus cloud stamp; negative when the cloud is newer.
    float cloud_age_ms = 0.0f;
    float odom_pair_dt_ms = 0.0f;
    float ring_span_ms = 0.0f;
    uint64_t ring_count = 0;
    uint64_t cloud_points_in = 0;
    uint64_t clouds_dropped_stale = 0;
    uint64_t tf_drops = 0;
    uint64_t target_refusals_unmatched = 0;
};

inline diagnostic_msgs::msg::DiagnosticStatus build_status(
        const AetherDiagnostics& d, uint32_t drone_id,
        const std::optional<BridgeTiming>& bridge = std::nullopt,
        const std::optional<uint32_t>& frontier_residue = std::nullopt) {
    diagnostic_msgs::msg::DiagnosticStatus s;
    s.name = STATUS_NAME;
    s.hardware_id = std::to_string(drone_id);

    const bool over_budget = d.cycle_time_ms > CYCLE_BUDGET_MS;
    const bool unknown_mode = !mode_is_known(d.mode);

    std::string message = "cycle " + format_ms(d.cycle_time_ms) + " ms " +
        (over_budget ? "exceeded" : "within") + " " +
        std::to_string(static_cast<int>(CYCLE_BUDGET_MS)) + " ms budget";
    if (unknown_mode) {
        message += "; unrecognized mode code " +
            std::to_string(static_cast<unsigned>(d.mode)) +
            " (C++/Rust ABI skew? rebuild both packages)";
    }
    s.message = message;
    s.level = (over_budget || unknown_mode)
        ? diagnostic_msgs::msg::DiagnosticStatus::WARN
        : diagnostic_msgs::msg::DiagnosticStatus::OK;

    s.values.reserve((bridge ? 18 : 10) + (frontier_residue ? 1 : 0));
    s.values.push_back(kv("cycle_time_ms", format_ms(d.cycle_time_ms)));
    s.values.push_back(kv("mode", mode_name(d.mode)));
    s.values.push_back(kv("gain_raw", std::to_string(d.gain_raw)));
    s.values.push_back(kv("gain_effective", format_ms(d.gain_effective)));
    s.values.push_back(kv("low_gain_streak", std::to_string(d.low_gain_streak)));
    s.values.push_back(kv("pheromone_count", std::to_string(d.pheromone_count)));
    s.values.push_back(kv("peer_graph_node_count",
                          std::to_string(d.peer_graph_node_count)));
    s.values.push_back(kv("graph_node_count", std::to_string(d.graph_node_count)));
    s.values.push_back(kv("frontier_live", std::to_string(d.frontier_live)));
    s.values.push_back(kv("frontier_retired", std::to_string(d.frontier_retired)));
    if (bridge) {
        const BridgeTiming& b = *bridge;
        s.values.push_back(kv("cloud_age_ms", format_ms(b.cloud_age_ms)));
        s.values.push_back(kv("odom_pair_dt_ms", format_ms(b.odom_pair_dt_ms)));
        s.values.push_back(kv("ring_span_ms", format_ms(b.ring_span_ms)));
        s.values.push_back(kv("ring_count", std::to_string(b.ring_count)));
        s.values.push_back(kv("cloud_points_in", std::to_string(b.cloud_points_in)));
        s.values.push_back(kv("clouds_dropped_stale",
                              std::to_string(b.clouds_dropped_stale)));
        s.values.push_back(kv("tf_drops", std::to_string(b.tf_drops)));
        s.values.push_back(kv("target_refusals_unmatched",
                              std::to_string(b.target_refusals_unmatched)));
    }
    if (frontier_residue) {
        s.values.push_back(kv("frontier_residue", std::to_string(*frontier_residue)));
    }
    return s;
}

inline diagnostic_msgs::msg::DiagnosticArray build_array(
        const AetherDiagnostics& d, uint32_t drone_id,
        const builtin_interfaces::msg::Time& stamp,
        const std::optional<BridgeTiming>& bridge = std::nullopt,
        const std::optional<uint32_t>& frontier_residue = std::nullopt) {
    diagnostic_msgs::msg::DiagnosticArray arr;
    arr.header.stamp = stamp;
    arr.status.push_back(build_status(d, drone_id, bridge, frontier_residue));
    return arr;
}

}  // namespace aether_diag
