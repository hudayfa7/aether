// SPDX-License-Identifier: Apache-2.0

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/point_cloud2_iterator.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <visualization_msgs/msg/marker.hpp>
#include <visualization_msgs/msg/marker_array.hpp>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>
#include <tf2_sensor_msgs/tf2_sensor_msgs.hpp>

#include <vector>
#include <string>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <chrono>
#include <algorithm>
#include <array>

extern "C" {
#include "aether_ros_bridge/aether_core_ffi.h"
}

#include "aether_ros_bridge/odom_pairing.hpp"

using namespace std::chrono_literals;

namespace {
constexpr size_t MAX_VIZ_CANDIDATES = 2000;
constexpr size_t MAX_VIZ_GRID_VOXELS = 1'000'000;
constexpr size_t MAX_VIZ_GRAPH_NODES = 1024;
constexpr size_t MAX_VIZ_GRAPH_EDGES = 4096;
constexpr size_t MAX_VIZ_PATH_WAYPOINTS = 256;
constexpr size_t MAX_VIZ_FRONTIER_CLUSTERS = 256;

constexpr size_t ODOM_RING_CAPACITY = 128;
constexpr int64_t ODOM_STALE_FALLBACK_NS = 500000000;
}

class ExplorationNode : public rclcpp::Node {
public:
    ExplorationNode() : Node("aether_exploration") {
        RCLCPP_INFO(get_logger(), "AETHER Exploration Node starting...");

        target_frame_ = declare_parameter<std::string>("target_frame", "map");
        RCLCPP_INFO(get_logger(), "target_frame = '%s'", target_frame_.c_str());

        const int drone_id_param = declare_parameter<int>("drone_id", 0);
        if (drone_id_param < 0) {
            RCLCPP_FATAL(get_logger(), "drone_id must be >= 0 (got %d)", drone_id_param);
            throw std::runtime_error("Invalid drone_id");
        }
        const uint32_t drone_id = static_cast<uint32_t>(drone_id_param);
        RCLCPP_INFO(get_logger(), "drone_id = %u", drone_id);

        const double swarm_penalty_param =
            declare_parameter<double>("swarm_penalty", 0.5);
        const double pheromone_decay_sec_param =
            declare_parameter<double>("pheromone_decay_sec", 30.0);
        const float swarm_penalty = static_cast<float>(swarm_penalty_param);
        const float pheromone_decay_sec =
            static_cast<float>(pheromone_decay_sec_param);
        RCLCPP_INFO(
            get_logger(),
            "swarm_penalty = %.4f, pheromone_decay_sec = %.4f",
            swarm_penalty, pheromone_decay_sec);

        const int gain_band_mode_param =
            declare_parameter<int>("gain_band_mode", 0);
        const double flight_band_min_z_param =
            declare_parameter<double>("flight_band_min_z", 1.0);
        const double flight_band_max_z_param =
            declare_parameter<double>("flight_band_max_z", 3.5);
        const double gain_band_margin_z_param =
            declare_parameter<double>("gain_band_margin_z", 0.0);
        const uint32_t gain_band_mode =
            static_cast<uint32_t>(gain_band_mode_param);
        const float flight_band_min_z =
            static_cast<float>(flight_band_min_z_param);
        const float flight_band_max_z =
            static_cast<float>(flight_band_max_z_param);
        const float gain_band_margin_z =
            static_cast<float>(gain_band_margin_z_param);
        RCLCPP_INFO(
            get_logger(),
            "gain_band_mode = %u, flight_band_min_z = %.4f, "
            "flight_band_max_z = %.4f, gain_band_margin_z = %.4f",
            gain_band_mode, flight_band_min_z, flight_band_max_z,
            gain_band_margin_z);

        tf_buffer_ = std::make_unique<tf2_ros::Buffer>(get_clock());
        tf_listener_ = std::make_unique<tf2_ros::TransformListener>(*tf_buffer_);

        int rc = aether_planner_init(drone_id, swarm_penalty, pheromone_decay_sec,
                                     gain_band_mode, flight_band_min_z,
                                     flight_band_max_z, gain_band_margin_z);
        if (rc != 0) {
            RCLCPP_FATAL(get_logger(), "Failed to initialize AETHER planner (rc=%d)", rc);
            throw std::runtime_error("Planner init failed");
        }

        odom_sub_ = create_subscription<nav_msgs::msg::Odometry>(
            "odom", rclcpp::SensorDataQoS(),
            [this](const nav_msgs::msg::Odometry::SharedPtr msg) {
                push_odom_sample(*msg);
                odom_received_ = true;
            });

        cloud_sub_ = create_subscription<sensor_msgs::msg::PointCloud2>(
            "cloud", rclcpp::SensorDataQoS(),
            [this](const sensor_msgs::msg::PointCloud2::SharedPtr msg) {
                on_cloud(msg);
            });

        target_pub_ = create_publisher<geometry_msgs::msg::PoseStamped>(
            "aether/target", 10);

        auto viz_qos = rclcpp::QoS(rclcpp::KeepLast(1)).transient_local().reliable();

        viz_grid_pub_ = create_publisher<sensor_msgs::msg::PointCloud2>(
            "aether/viz/voxel_grid", viz_qos);
        viz_candidates_pub_ = create_publisher<visualization_msgs::msg::MarkerArray>(
            "aether/viz/candidates", viz_qos);
        viz_target_pub_ = create_publisher<visualization_msgs::msg::Marker>(
            "aether/viz/target", viz_qos);
        viz_graph_nodes_pub_ = create_publisher<visualization_msgs::msg::MarkerArray>(
            "aether/viz/graph_nodes", viz_qos);
        viz_graph_edges_pub_ = create_publisher<visualization_msgs::msg::Marker>(
            "aether/viz/graph_edges", viz_qos);
        viz_global_path_pub_ = create_publisher<visualization_msgs::msg::MarkerArray>(
            "aether/viz/global_path", viz_qos);
        viz_frontiers_pub_ = create_publisher<visualization_msgs::msg::MarkerArray>(
            "aether/viz/frontiers", viz_qos);

        grid_buffer_.resize(MAX_VIZ_GRID_VOXELS);
        candidate_buffer_.resize(MAX_VIZ_CANDIDATES * 3);
        gain_buffer_.resize(MAX_VIZ_CANDIDATES);
        graph_pos_buffer_.resize(MAX_VIZ_GRAPH_NODES * 3);
        graph_frontier_buffer_.resize(MAX_VIZ_GRAPH_NODES);
        graph_edge_buffer_.resize(MAX_VIZ_GRAPH_EDGES * 6);
        path_buffer_.resize(MAX_VIZ_PATH_WAYPOINTS * 3);
        frontier_centroid_buffer_.resize(MAX_VIZ_FRONTIER_CLUSTERS * 3);
        frontier_cell_count_buffer_.resize(MAX_VIZ_FRONTIER_CLUSTERS);

        viz_timer_ = create_wall_timer(
            200ms, [this]() { publish_visualization(); });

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

        const sensor_msgs::msg::PointCloud2* cloud_ptr = msg.get();
        sensor_msgs::msg::PointCloud2 transformed;
        if (msg->header.frame_id != target_frame_) {
            try {
                tf_buffer_->transform(*msg, transformed, target_frame_,
                                      tf2::durationFromSec(0.1));
                cloud_ptr = &transformed;
            } catch (const tf2::TransformException& ex) {
                RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
                    "TF transform '%s' -> '%s' failed: %s — dropping cloud",
                    msg->header.frame_id.c_str(), target_frame_.c_str(), ex.what());
                return;
            }
        }

        const int64_t cloud_stamp_ns =
            rclcpp::Time(msg->header.stamp).nanoseconds();
        const OdomPairing pairing = select_odom_for_cloud(
            odom_ring_stamps_.data(), odom_ring_count_, odom_ring_last_,
            cloud_stamp_ns, ODOM_STALE_FALLBACK_NS);
        if (pairing.index < 0) {
            return;
        }
        if (pairing.stale_fallback) {
            RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
                "odom pairing stale: nearest buffered odom older than cloud by > %lld ms"
                " — planning on latest-arrival pose (%lld ms older than cloud)",
                static_cast<long long>(ODOM_STALE_FALLBACK_NS / 1000000),
                static_cast<long long>(
                    (cloud_stamp_ns - odom_ring_stamps_[odom_ring_last_]) / 1000000));
        }
        const float* odom_flat =
            odom_ring_flat_[static_cast<size_t>(pairing.index)].data();

        size_t point_step = cloud_ptr->point_step;
        size_t point_count = cloud_ptr->width * cloud_ptr->height;
        std::vector<float> xyz(point_count * 3);

        for (size_t i = 0; i < point_count; ++i) {
            const uint8_t* ptr = &cloud_ptr->data[i * point_step];
            std::memcpy(&xyz[i * 3 + 0], ptr + 0, sizeof(float));
            std::memcpy(&xyz[i * 3 + 1], ptr + 4, sizeof(float));
            std::memcpy(&xyz[i * 3 + 2], ptr + 8, sizeof(float));
        }

        const uint64_t timestamp_nanos =
            static_cast<uint64_t>(rclcpp::Time(msg->header.stamp).nanoseconds());

        float target[4] = {0};
        int rc = aether_plan_next_target(
            odom_flat,
            xyz.data(),
            point_count,
            timestamp_nanos,
            target
        );

        if (rc != 0) {
            RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
                "Planner returned no target (rc=%d)", rc);
            return;
        }

        geometry_msgs::msg::PoseStamped target_msg;
        target_msg.header.stamp = now();
        target_msg.header.frame_id = target_frame_;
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

    void push_odom_sample(const nav_msgs::msg::Odometry& msg) {
        const size_t i = odom_ring_next_;
        odom_ring_stamps_[i] = rclcpp::Time(msg.header.stamp).nanoseconds();
        odom_ring_flat_[i][0] = static_cast<float>(msg.pose.pose.position.x);
        odom_ring_flat_[i][1] = static_cast<float>(msg.pose.pose.position.y);
        odom_ring_flat_[i][2] = static_cast<float>(msg.pose.pose.position.z);
        odom_ring_flat_[i][3] = static_cast<float>(msg.pose.pose.orientation.x);
        odom_ring_flat_[i][4] = static_cast<float>(msg.pose.pose.orientation.y);
        odom_ring_flat_[i][5] = static_cast<float>(msg.pose.pose.orientation.z);
        odom_ring_flat_[i][6] = static_cast<float>(msg.pose.pose.orientation.w);
        odom_ring_last_ = i;
        odom_ring_next_ = (i + 1) % ODOM_RING_CAPACITY;
        if (odom_ring_count_ < ODOM_RING_CAPACITY) {
            ++odom_ring_count_;
        }
    }

    void publish_visualization() {
        publish_voxel_grid();
        publish_candidates();
        publish_target();
        publish_graph_nodes();
        publish_graph_edges();
        publish_global_path();
        publish_frontiers();
    }

    void publish_voxel_grid() {
        float origin[3] = {0};
        uint32_t dims[3] = {0};
        float res = 0.0f;

        int rc = aether_get_grid_state(
            grid_buffer_.data(), grid_buffer_.size(),
            origin, dims, &res);
        if (rc != 0) {
            return;
        }

        const size_t total = static_cast<size_t>(dims[0]) * dims[1] * dims[2];
        if (total == 0) {
            return;
        }

        size_t visible = 0;
        for (size_t i = 0; i < total; ++i) {
            if (grid_buffer_[i] != UNKNOWN) {
                ++visible;
            }
        }

        sensor_msgs::msg::PointCloud2 cloud;
        cloud.header.stamp = now();
        cloud.header.frame_id = target_frame_;
        cloud.height = 1;
        cloud.width = static_cast<uint32_t>(visible);
        cloud.is_dense = true;
        cloud.is_bigendian = false;

        sensor_msgs::PointCloud2Modifier modifier(cloud);
        modifier.setPointCloud2Fields(
            4,
            "x", 1, sensor_msgs::msg::PointField::FLOAT32,
            "y", 1, sensor_msgs::msg::PointField::FLOAT32,
            "z", 1, sensor_msgs::msg::PointField::FLOAT32,
            "rgb", 1, sensor_msgs::msg::PointField::FLOAT32);
        modifier.resize(visible);

        sensor_msgs::PointCloud2Iterator<float> iter_x(cloud, "x");
        sensor_msgs::PointCloud2Iterator<float> iter_y(cloud, "y");
        sensor_msgs::PointCloud2Iterator<float> iter_z(cloud, "z");
        sensor_msgs::PointCloud2Iterator<float> iter_rgb(cloud, "rgb");

        const uint32_t dx = dims[0];
        const uint32_t dy = dims[1];
        const uint32_t dz = dims[2];

        for (uint32_t iz = 0; iz < dz; ++iz) {
            for (uint32_t iy = 0; iy < dy; ++iy) {
                for (uint32_t ix = 0; ix < dx; ++ix) {
                    const size_t idx = (size_t)iz * dy * dx + (size_t)iy * dx + ix;
                    const uint8_t v = grid_buffer_[idx];
                    if (v == UNKNOWN) {
                        continue;
                    }
                    *iter_x = origin[0] + (static_cast<float>(ix) + 0.5f) * res;
                    *iter_y = origin[1] + (static_cast<float>(iy) + 0.5f) * res;
                    *iter_z = origin[2] + (static_cast<float>(iz) + 0.5f) * res;

                    uint32_t rgb;
                    if (v == OCCUPIED) {
                        rgb = (255u << 16);
                    } else {
                        rgb = (0u << 16) | (200u << 8);
                    }
                    float rgb_f;
                    std::memcpy(&rgb_f, &rgb, sizeof(float));
                    *iter_rgb = rgb_f;

                    ++iter_x; ++iter_y; ++iter_z; ++iter_rgb;
                }
            }
        }

        viz_grid_pub_->publish(cloud);
    }

    void publish_candidates() {
        uint32_t cand_count = 0;
        uint32_t gain_count = 0;

        int rc = aether_get_candidates(
            candidate_buffer_.data(), candidate_buffer_.size(), &cand_count);
        if (rc != 0) {
            return;
        }
        rc = aether_get_gains(
            gain_buffer_.data(), gain_buffer_.size(), &gain_count);
        if (rc != 0) {
            return;
        }

        visualization_msgs::msg::MarkerArray arr;

        visualization_msgs::msg::Marker clear_marker;
        clear_marker.header.frame_id = target_frame_;
        clear_marker.header.stamp = now();
        clear_marker.action = visualization_msgs::msg::Marker::DELETEALL;
        arr.markers.push_back(clear_marker);

        const uint32_t n = std::min(cand_count, gain_count);
        if (n > 0) {
            uint32_t gmax = 0;
            for (uint32_t i = 0; i < n; ++i) {
                gmax = std::max(gmax, gain_buffer_[i]);
            }
            const float gmax_f = std::max(1.0f, static_cast<float>(gmax));

            arr.markers.reserve(n + 1);
            for (uint32_t i = 0; i < n; ++i) {
                visualization_msgs::msg::Marker m;
                m.header.frame_id = target_frame_;
                m.header.stamp = now();
                m.ns = "aether_candidates";
                m.id = static_cast<int>(i);
                m.type = visualization_msgs::msg::Marker::SPHERE;
                m.action = visualization_msgs::msg::Marker::ADD;
                m.pose.position.x = candidate_buffer_[i * 3 + 0];
                m.pose.position.y = candidate_buffer_[i * 3 + 1];
                m.pose.position.z = candidate_buffer_[i * 3 + 2];
                m.pose.orientation.w = 1.0;
                m.scale.x = 0.15;
                m.scale.y = 0.15;
                m.scale.z = 0.15;

                const float g = static_cast<float>(gain_buffer_[i]) / gmax_f;
                m.color.r = g;
                m.color.g = 0.0f;
                m.color.b = 1.0f - g;
                m.color.a = 0.85f;

                arr.markers.push_back(m);
            }
        }

        viz_candidates_pub_->publish(arr);
    }

    void publish_target() {
        float target[4] = {0};
        float drone_pos[3] = {0};
        int rc = aether_get_last_target(target, drone_pos);
        if (rc != 0) {
            return;
        }

        visualization_msgs::msg::Marker arrow;
        arrow.header.frame_id = target_frame_;
        arrow.header.stamp = now();
        arrow.ns = "aether_target";
        arrow.id = 0;
        arrow.type = visualization_msgs::msg::Marker::ARROW;
        arrow.action = visualization_msgs::msg::Marker::ADD;

        geometry_msgs::msg::Point p_start;
        p_start.x = drone_pos[0];
        p_start.y = drone_pos[1];
        p_start.z = drone_pos[2];
        geometry_msgs::msg::Point p_end;
        p_end.x = target[0];
        p_end.y = target[1];
        p_end.z = target[2];
        arrow.points.push_back(p_start);
        arrow.points.push_back(p_end);

        arrow.scale.x = 0.1;
        arrow.scale.y = 0.2;
        arrow.scale.z = 0.3;
        arrow.color.r = 0.0f;
        arrow.color.g = 1.0f;
        arrow.color.b = 0.0f;
        arrow.color.a = 1.0f;

        viz_target_pub_->publish(arrow);
    }

    void publish_graph_nodes() {
        uint32_t count = 0;
        int rc = aether_get_graph_nodes(
            graph_pos_buffer_.data(), graph_pos_buffer_.size(),
            graph_frontier_buffer_.data(), graph_frontier_buffer_.size(),
            &count);
        if (rc != 0) {
            return;
        }

        visualization_msgs::msg::MarkerArray arr;
        visualization_msgs::msg::Marker clear_marker;
        clear_marker.header.frame_id = target_frame_;
        clear_marker.header.stamp = now();
        clear_marker.action = visualization_msgs::msg::Marker::DELETEALL;
        arr.markers.push_back(clear_marker);

        arr.markers.reserve(count + 1);
        for (uint32_t i = 0; i < count; ++i) {
            visualization_msgs::msg::Marker m;
            m.header.frame_id = target_frame_;
            m.header.stamp = now();
            m.ns = "aether_graph_nodes";
            m.id = static_cast<int>(i);
            m.type = visualization_msgs::msg::Marker::SPHERE;
            m.action = visualization_msgs::msg::Marker::ADD;
            m.pose.position.x = graph_pos_buffer_[i * 3 + 0];
            m.pose.position.y = graph_pos_buffer_[i * 3 + 1];
            m.pose.position.z = graph_pos_buffer_[i * 3 + 2];
            m.pose.orientation.w = 1.0;
            m.scale.x = 0.30;
            m.scale.y = 0.30;
            m.scale.z = 0.30;
            if (graph_frontier_buffer_[i] != 0) {
                m.color.r = 1.0f;
                m.color.g = 1.0f;
                m.color.b = 0.0f;
            } else {
                m.color.r = 1.0f;
                m.color.g = 1.0f;
                m.color.b = 1.0f;
            }
            m.color.a = 0.9f;
            arr.markers.push_back(m);
        }

        viz_graph_nodes_pub_->publish(arr);
    }

    void publish_graph_edges() {
        uint32_t edge_count = 0;
        int rc = aether_get_graph_edges(
            graph_edge_buffer_.data(), graph_edge_buffer_.size(), &edge_count);
        if (rc != 0) {
            return;
        }

        visualization_msgs::msg::Marker m;
        m.header.frame_id = target_frame_;
        m.header.stamp = now();
        m.ns = "aether_graph_edges";
        m.id = 0;
        m.type = visualization_msgs::msg::Marker::LINE_LIST;
        m.action = visualization_msgs::msg::Marker::ADD;
        m.pose.orientation.w = 1.0;
        m.scale.x = 0.05;
        m.color.r = 0.0f;
        m.color.g = 0.9f;
        m.color.b = 1.0f;
        m.color.a = 0.7f;

        m.points.reserve(edge_count * 2);
        for (uint32_t e = 0; e < edge_count; ++e) {
            geometry_msgs::msg::Point a;
            a.x = graph_edge_buffer_[e * 6 + 0];
            a.y = graph_edge_buffer_[e * 6 + 1];
            a.z = graph_edge_buffer_[e * 6 + 2];
            geometry_msgs::msg::Point b;
            b.x = graph_edge_buffer_[e * 6 + 3];
            b.y = graph_edge_buffer_[e * 6 + 4];
            b.z = graph_edge_buffer_[e * 6 + 5];
            m.points.push_back(a);
            m.points.push_back(b);
        }

        viz_graph_edges_pub_->publish(m);
    }

    void publish_global_path() {
        uint8_t mode = 0;
        uint32_t streak = 0;
        uint32_t wp_count = 0;
        int rc = aether_get_mode_and_path(
            path_buffer_.data(), path_buffer_.size(),
            &mode, &streak, &wp_count);
        if (rc != 0) {
            return;
        }

        visualization_msgs::msg::MarkerArray arr;
        visualization_msgs::msg::Marker clear_marker;
        clear_marker.header.frame_id = target_frame_;
        clear_marker.header.stamp = now();
        clear_marker.action = visualization_msgs::msg::Marker::DELETEALL;
        arr.markers.push_back(clear_marker);

        if (wp_count >= 2) {
            visualization_msgs::msg::Marker strip;
            strip.header.frame_id = target_frame_;
            strip.header.stamp = now();
            strip.ns = "aether_global_path";
            strip.id = 0;
            strip.type = visualization_msgs::msg::Marker::LINE_STRIP;
            strip.action = visualization_msgs::msg::Marker::ADD;
            strip.pose.orientation.w = 1.0;
            strip.scale.x = 0.12;
            strip.color.r = 1.0f;
            strip.color.g = 0.5f;
            strip.color.b = 0.0f;
            strip.color.a = 0.95f;
            strip.points.reserve(wp_count);
            for (uint32_t i = 0; i < wp_count; ++i) {
                geometry_msgs::msg::Point p;
                p.x = path_buffer_[i * 3 + 0];
                p.y = path_buffer_[i * 3 + 1];
                p.z = path_buffer_[i * 3 + 2];
                strip.points.push_back(p);
            }
            arr.markers.push_back(strip);
        }

        float drone_target[4] = {0};
        float drone_pos[3] = {0};
        (void)aether_get_last_target(drone_target, drone_pos);

        visualization_msgs::msg::Marker text;
        text.header.frame_id = target_frame_;
        text.header.stamp = now();
        text.ns = "aether_mode_label";
        text.id = 0;
        text.type = visualization_msgs::msg::Marker::TEXT_VIEW_FACING;
        text.action = visualization_msgs::msg::Marker::ADD;
        text.pose.position.x = drone_pos[0];
        text.pose.position.y = drone_pos[1];
        text.pose.position.z = drone_pos[2] + 1.0;
        text.pose.orientation.w = 1.0;
        text.scale.z = 0.5;
        if (mode == 2) {
            text.color.r = 0.2f;
            text.color.g = 0.8f;
            text.color.b = 1.0f;
            text.text = "DONE streak=" + std::to_string(streak);
        } else if (mode == 1) {
            text.color.r = 1.0f;
            text.color.g = 0.5f;
            text.color.b = 0.0f;
            text.text = "GLOBAL streak=" + std::to_string(streak);
        } else {
            text.color.r = 0.2f;
            text.color.g = 1.0f;
            text.color.b = 0.2f;
            text.text = "LOCAL streak=" + std::to_string(streak);
        }
        text.color.a = 1.0f;
        arr.markers.push_back(text);

        viz_global_path_pub_->publish(arr);
    }

    void publish_frontiers() {
        uint32_t cluster_count = 0;
        int rc = aether_get_frontier_clusters(
            frontier_centroid_buffer_.data(), frontier_centroid_buffer_.size(),
            frontier_cell_count_buffer_.data(), frontier_cell_count_buffer_.size(),
            &cluster_count);
        if (rc != 0) {
            return;
        }

        visualization_msgs::msg::MarkerArray arr;
        visualization_msgs::msg::Marker clear_marker;
        clear_marker.header.frame_id = target_frame_;
        clear_marker.header.stamp = now();
        clear_marker.action = visualization_msgs::msg::Marker::DELETEALL;
        arr.markers.push_back(clear_marker);

        arr.markers.reserve(cluster_count + 1);
        for (uint32_t i = 0; i < cluster_count; ++i) {
            visualization_msgs::msg::Marker m;
            m.header.frame_id = target_frame_;
            m.header.stamp = now();
            m.ns = "aether_frontiers";
            m.id = static_cast<int>(i);
            m.type = visualization_msgs::msg::Marker::SPHERE;
            m.action = visualization_msgs::msg::Marker::ADD;
            m.pose.position.x = frontier_centroid_buffer_[i * 3 + 0];
            m.pose.position.y = frontier_centroid_buffer_[i * 3 + 1];
            m.pose.position.z = frontier_centroid_buffer_[i * 3 + 2];
            m.pose.orientation.w = 1.0;
            const float count_f =
                static_cast<float>(frontier_cell_count_buffer_[i]);
            const float diameter =
                std::clamp(0.15f * std::cbrt(count_f), 0.3f, 1.5f);
            m.scale.x = diameter;
            m.scale.y = diameter;
            m.scale.z = diameter;
            m.color.r = 1.0f;
            m.color.g = 0.0f;
            m.color.b = 1.0f;
            m.color.a = 0.55f;
            arr.markers.push_back(m);
        }

        viz_frontiers_pub_->publish(arr);
    }

    rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr cloud_sub_;
    rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr target_pub_;

    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr viz_grid_pub_;
    rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr viz_candidates_pub_;
    rclcpp::Publisher<visualization_msgs::msg::Marker>::SharedPtr viz_target_pub_;
    rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr viz_graph_nodes_pub_;
    rclcpp::Publisher<visualization_msgs::msg::Marker>::SharedPtr viz_graph_edges_pub_;
    rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr viz_global_path_pub_;
    rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr viz_frontiers_pub_;
    rclcpp::TimerBase::SharedPtr viz_timer_;

    std::array<int64_t, ODOM_RING_CAPACITY> odom_ring_stamps_{};
    std::array<std::array<float, 7>, ODOM_RING_CAPACITY> odom_ring_flat_{};
    size_t odom_ring_count_ = 0;
    size_t odom_ring_next_ = 0;
    size_t odom_ring_last_ = 0;
    bool odom_received_ = false;

    std::string target_frame_;
    std::unique_ptr<tf2_ros::Buffer> tf_buffer_;
    std::unique_ptr<tf2_ros::TransformListener> tf_listener_;

    std::vector<uint8_t> grid_buffer_;
    std::vector<float> candidate_buffer_;
    std::vector<uint32_t> gain_buffer_;
    std::vector<float> graph_pos_buffer_;
    std::vector<uint8_t> graph_frontier_buffer_;
    std::vector<float> graph_edge_buffer_;
    std::vector<float> path_buffer_;
    std::vector<float> frontier_centroid_buffer_;
    std::vector<uint32_t> frontier_cell_count_buffer_;
};

int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    auto node = std::make_shared<ExplorationNode>();
    rclcpp::spin(node);
    rclcpp::shutdown();
    return 0;
}
