// SPDX-License-Identifier: Apache-2.0
// Inbound subscription QoS profiles for the bridge, as node-free factories.
// Cloud depth 1 so the planner always gets the newest frame, not the oldest queued one.
// Odom history drains oldest-first, so its depth must stay under the 0.5 s pairing bound.

#pragma once

#include <cstddef>

#include <rclcpp/qos.hpp>

namespace aether_qos {

constexpr size_t CLOUD_QOS_DEPTH = 1;
constexpr size_t ODOM_QOS_DEPTH = 32;
constexpr size_t REFUSAL_QOS_DEPTH = 10;

inline rclcpp::QoS cloud_qos() {
    rclcpp::QoS qos{rclcpp::SensorDataQoS()};
    qos.keep_last(CLOUD_QOS_DEPTH);
    return qos;
}

inline rclcpp::QoS odom_qos() {
    rclcpp::QoS qos{rclcpp::SensorDataQoS()};
    qos.keep_last(ODOM_QOS_DEPTH);
    return qos;
}

/// Reliable so no refusal is lost; volatile so a restarted planner ignores old ones.
inline rclcpp::QoS refusal_qos() {
    rclcpp::QoS qos{rclcpp::KeepLast(REFUSAL_QOS_DEPTH)};
    qos.reliable();
    qos.durability_volatile();
    return qos;
}

}
