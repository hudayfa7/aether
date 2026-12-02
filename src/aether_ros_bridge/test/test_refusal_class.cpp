// SPDX-License-Identifier: Apache-2.0
// Tests that only the exact (1, 0, 0, 0) orientation marker decodes as a FINAL refusal.

#include <gtest/gtest.h>

#include <cmath>
#include <limits>

#include "aether_ros_bridge/refusal_class.hpp"

namespace {

geometry_msgs::msg::Quaternion quat(double x, double y, double z, double w) {
    geometry_msgs::msg::Quaternion q;
    q.x = x;
    q.y = y;
    q.z = z;
    q.w = w;
    return q;
}

}

TEST(RefusalClass, C1_ExactMarkerIsFinal) {
    EXPECT_EQ(AETHER_REFUSAL_FINAL, 1u);
    EXPECT_EQ(AETHER_REFUSAL_TRANSIENT, 0u);
    EXPECT_EQ(aether_refusal::refusal_class(quat(1.0, 0.0, 0.0, 0.0)), AETHER_REFUSAL_FINAL);
    // -0.0 compares equal to 0.0: the same marker.
    EXPECT_EQ(aether_refusal::refusal_class(quat(1.0, -0.0, -0.0, -0.0)), AETHER_REFUSAL_FINAL);
}

TEST(RefusalClass, C2_DefaultAndYawOnlyOrientationsAreTransient) {
    const geometry_msgs::msg::Quaternion defaulted{};
    EXPECT_EQ(defaulted.w, 1.0) << "a default-constructed orientation is the identity";
    EXPECT_EQ(aether_refusal::refusal_class(defaulted), AETHER_REFUSAL_TRANSIENT);
    for (int k = -8; k <= 8; ++k) {
        const double yaw = k * M_PI / 8.0;
        const auto q = quat(0.0, 0.0, std::sin(yaw / 2.0), std::cos(yaw / 2.0));
        EXPECT_EQ(aether_refusal::refusal_class(q), AETHER_REFUSAL_TRANSIENT) << "yaw " << yaw;
    }
}

TEST(RefusalClass, C3_NearMissesAreTransient) {
    const double up = std::nextafter(1.0, 2.0);
    const double tiny = std::numeric_limits<double>::denorm_min();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    for (const auto& q : {quat(up, 0.0, 0.0, 0.0), quat(1.0, tiny, 0.0, 0.0),
                          quat(1.0, 0.0, tiny, 0.0), quat(1.0, 0.0, 0.0, tiny),
                          quat(-1.0, 0.0, 0.0, 0.0), quat(0.0, 0.0, 0.0, 0.0),
                          quat(0.0, 0.0, 0.0, -1.0), quat(nan, 0.0, 0.0, 0.0),
                          quat(1.0, 0.0, 0.0, nan)}) {
        EXPECT_EQ(aether_refusal::refusal_class(q), AETHER_REFUSAL_TRANSIENT)
            << "(" << q.x << ", " << q.y << ", " << q.z << ", " << q.w << ")";
    }
}
