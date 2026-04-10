// SPDX-License-Identifier: Apache-2.0

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>

#include <vector>
#include <cstring>
#include <cmath>

extern "C" {
#include "aether_ros_bridge/aether_core_ffi.h"
}

class ExplorationNode : public rclcpp::Node {
public:
    ExplorationNode() : Node("aether_exploration") {
        RCLCPP_INFO(get_logger(), "AETHER Exploration Node starting...");

        int rc = aether_planner_init();
        if (rc != 0) {
            RCLCPP_FATAL(get_logger(), "Failed to initialize AETHER planner (rc=%d)", rc);
            throw std::runtime_error("Planner init failed");
        }

        odom_sub_ = create_subscription<nav_msgs::msg::Odometry>(
            "/odom", rclcpp::SensorDataQoS(),
            [this](const nav_msgs::msg::Odometry::SharedPtr msg) {
                latest_odom_ = *msg;
                odom_received_ = true;
            });

        cloud_sub_ = create_subscription<sensor_msgs::msg::PointCloud2>(
            "/cloud", rclcpp::SensorDataQoS(),
            [this](const sensor_msgs::msg::PointCloud2::SharedPtr msg) {
                on_cloud(msg);
            });

        target_pub_ = create_publisher<geometry_msgs::msg::PoseStamped>(
            "/aether/target", 10);

        RCLCPP_INFO(get_logger(), "AETHER ready. Waiting for /odom and /cloud...");
    }

    ~ExplorationNode() {
        aether_planner_shutdown();
        RCLCPP_INFO(get_logger(), "AETHER shut down.");
    }

private:
    void on_cloud(const sensor_msgs::msg::PointCloud2::SharedPtr& msg) {
        if (!odom_received_) {
            RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
                "Waiting for first odometry message...");
            return;
        }

        float odom_flat[7];
        odom_flat[0] = static_cast<float>(latest_odom_.pose.pose.position.x);
        odom_flat[1] = static_cast<float>(latest_odom_.pose.pose.position.y);
        odom_flat[2] = static_cast<float>(latest_odom_.pose.pose.position.z);
        odom_flat[3] = static_cast<float>(latest_odom_.pose.pose.orientation.x);
        odom_flat[4] = static_cast<float>(latest_odom_.pose.pose.orientation.y);
        odom_flat[5] = static_cast<float>(latest_odom_.pose.pose.orientation.z);
        odom_flat[6] = static_cast<float>(latest_odom_.pose.pose.orientation.w);

        size_t point_step = msg->point_step;
        size_t point_count = msg->width * msg->height;
        std::vector<float> xyz(point_count * 3);

        for (size_t i = 0; i < point_count; ++i) {
            const uint8_t* ptr = &msg->data[i * point_step];
            std::memcpy(&xyz[i * 3 + 0], ptr + 0, sizeof(float));
            std::memcpy(&xyz[i * 3 + 1], ptr + 4, sizeof(float));
            std::memcpy(&xyz[i * 3 + 2], ptr + 8, sizeof(float));
        }

        float target[4] = {0};
        int rc = aether_plan_next_target(
            odom_flat,
            xyz.data(),
            point_count,
            target
        );

        if (rc != 0) {
            RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
                "Planner returned no target (rc=%d)", rc);
            return;
        }

        geometry_msgs::msg::PoseStamped target_msg;
        target_msg.header.stamp = now();
        target_msg.header.frame_id = "map";
        target_msg.pose.position.x = target[0];
        target_msg.pose.position.y = target[1];
        target_msg.pose.position.z = target[2];

        double yaw = static_cast<double>(target[3]);
        target_msg.pose.orientation.x = 0.0;
        target_msg.pose.orientation.y = 0.0;
        target_msg.pose.orientation.z = std::sin(yaw / 2.0);
        target_msg.pose.orientation.w = std::cos(yaw / 2.0);

        target_pub_->publish(target_msg);
    }

    rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr cloud_sub_;
    rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr target_pub_;

    nav_msgs::msg::Odometry latest_odom_;
    bool odom_received_ = false;
};

int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    auto node = std::make_shared<ExplorationNode>();
    rclcpp::spin(node);
    rclcpp::shutdown();
    return 0;
}
