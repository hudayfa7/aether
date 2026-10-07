// SPDX-License-Identifier: Apache-2.0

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

inline rclcpp::QoS refusal_qos() {
    rclcpp::QoS qos{rclcpp::KeepLast(REFUSAL_QOS_DEPTH)};
    qos.reliable();
    qos.durability_volatile();
    return qos;
}

}
