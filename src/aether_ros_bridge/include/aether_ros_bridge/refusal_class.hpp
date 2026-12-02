// SPDX-License-Identifier: Apache-2.0
// Decodes a controller refusal's class from the orientation of a target_refused pose.
// FINAL: orientation exactly (1, 0, 0, 0), never accepted again; anything else is TRANSIENT.
// Exact float compare is intended: the marker is literal 1.0 / 0.0; NaN reads as TRANSIENT.

#pragma once

#include <cstdint>

#include <geometry_msgs/msg/quaternion.hpp>

extern "C" {
#include "aether_ros_bridge/aether_core_ffi.h"
}

namespace aether_refusal {
constexpr double FINAL_MARKER_X = 1.0;
constexpr double FINAL_MARKER_Y = 0.0;
constexpr double FINAL_MARKER_Z = 0.0;
constexpr double FINAL_MARKER_W = 0.0;

inline uint32_t refusal_class(const geometry_msgs::msg::Quaternion& q) {
    const bool final_marker = q.x == FINAL_MARKER_X && q.y == FINAL_MARKER_Y &&
                              q.z == FINAL_MARKER_Z && q.w == FINAL_MARKER_W;
    return final_marker ? AETHER_REFUSAL_FINAL : AETHER_REFUSAL_TRANSIENT;
}

}
