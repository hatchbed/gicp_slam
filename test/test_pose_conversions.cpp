// Copyright 2026 Hatchbed L.L.C.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
//    * Redistributions of source code must retain the above copyright
//      notice, this list of conditions and the following disclaimer.
//
//    * Redistributions in binary form must reproduce the above copyright
//      notice, this list of conditions and the following disclaimer in the
//      documentation and/or other materials provided with the distribution.
//
//    * Neither the name of the copyright holder nor the names of its
//      contributors may be used to endorse or promote products derived from
//      this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.

// Unit tests for the pure pose/information conversion helpers in lidar_utils.
// These functions had no coverage and are exercised on every scan, so they are
// pinned here before refactoring.

#include <cmath>

#include <Eigen/Geometry>
#include <gtest/gtest.h>

#include <gicp_slam/lidar_utils.h>
#include <gicp_slam/types.h>

namespace gicp_slam {
namespace {

constexpr double kTol = 1e-9;

void expectPoseNear(const Pose6d& a, const Pose6d& b, double tol = kTol) {
    for (int i = 0; i < kPoseDim; ++i) {
        EXPECT_NEAR(a[i], b[i], tol) << "pose index " << i;
    }
}

void expectIsometryNear(const Eigen::Isometry3d& a, const Eigen::Isometry3d& b,
                        double tol = 1e-9) {
    EXPECT_TRUE(a.isApprox(b, tol))
        << "expected\n" << b.matrix() << "\ngot\n" << a.matrix();
}

// poseToIsometry / isometryToPose round-trip for a generic 6-DOF pose.
TEST(PoseConversions, IsometryRoundTrip) {
    const Pose6d pose = {1.5, -2.0, 0.75, 0.3, -0.1, 0.6};
    const Eigen::Isometry3d T = lidar_utils::poseToIsometry(pose);
    const Pose6d back = lidar_utils::isometryToPose(T);
    expectPoseNear(pose, back);
}

// Identity pose maps to identity isometry and back.
TEST(PoseConversions, Identity) {
    const Pose6d pose = {0, 0, 0, 0, 0, 0};
    const Eigen::Isometry3d T = lidar_utils::poseToIsometry(pose);
    expectIsometryNear(T, Eigen::Isometry3d::Identity());
    expectPoseNear(lidar_utils::isometryToPose(T), pose);
}

// A pure yaw rotation produces the expected rotation matrix.
TEST(PoseConversions, PureYaw) {
    const double yaw = 0.7;
    const Pose6d pose = {0, 0, 0, 0, 0, yaw};
    const Eigen::Isometry3d T = lidar_utils::poseToIsometry(pose);
    const Eigen::Matrix3d expected =
        Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix();
    EXPECT_TRUE(T.linear().isApprox(expected, 1e-9));
}

// relativePose(from, to) equals T_from^-1 * T_to expressed as a pose.
TEST(PoseConversions, RelativePose) {
    const Pose6d from = {1.0, 2.0, 0.0, 0.0, 0.0, 0.5};
    const Pose6d to   = {3.0, 2.5, 0.0, 0.0, 0.0, 0.9};

    const Pose6d rel = lidar_utils::relativePose(from, to);

    const Eigen::Isometry3d expected =
        lidar_utils::poseToIsometry(from).inverse() * lidar_utils::poseToIsometry(to);
    expectIsometryNear(lidar_utils::poseToIsometry(rel), expected);

    // Relative pose of a frame to itself is identity.
    expectPoseNear(lidar_utils::relativePose(from, from), {0, 0, 0, 0, 0, 0});
}

// flatten2d(Isometry) zeroes z and tilt while preserving x, y, and yaw.
TEST(PoseConversions, Flatten2dIsometry) {
    const Pose6d pose = {1.0, -2.0, 3.0, 0.2, -0.15, 0.4};
    const Eigen::Isometry3d flat = lidar_utils::flatten2d(lidar_utils::poseToIsometry(pose));

    EXPECT_NEAR(flat.translation().z(), 0.0, kTol);
    EXPECT_NEAR(flat.translation().x(), 1.0, kTol);
    EXPECT_NEAR(flat.translation().y(), -2.0, kTol);

    const Pose6d flat_pose = lidar_utils::isometryToPose(flat);
    EXPECT_NEAR(flat_pose[kPoseIdxRX], 0.0, kTol);
    EXPECT_NEAR(flat_pose[kPoseIdxRY], 0.0, kTol);
    // flatten2d keeps the yaw of the full 3D rotation: atan2(R(1,0), R(0,0)).
    // For an axis-angle rotation this is NOT the rz component of the pose.
    const Eigen::Matrix3d R = lidar_utils::poseToIsometry(pose).linear();
    const double expected_yaw = std::atan2(R(1, 0), R(0, 0));
    EXPECT_NEAR(flat_pose[kPoseIdxRZ], expected_yaw, 1e-9);
}

// flatten2d(Pose6d) zeroes z/rx/ry and leaves x, y, rz untouched.
TEST(PoseConversions, Flatten2dPose) {
    const Pose6d pose = {1.0, -2.0, 3.0, 0.2, -0.15, 0.4};
    const Pose6d flat = lidar_utils::flatten2d(pose);
    expectPoseNear(flat, {1.0, -2.0, 0.0, 0.0, 0.0, 0.4});
}

// extractXYYawInfo pulls out the (x, y, yaw) sub-block; embedXYYawInfo is its
// inverse on that sub-block and sets locked diagonals elsewhere.
TEST(PoseConversions, ExtractEmbedXYYawRoundTrip) {
    Eigen::Matrix3d info3;
    info3 << 4.0, 0.5, 0.1,
             0.5, 5.0, 0.2,
             0.1, 0.2, 6.0;

    const double locked = 2.5;
    const Info6d info6 = lidar_utils::embedXYYawInfo(info3, locked);

    // Locked diagonals (z, rx, ry) carry the locked weight.
    EXPECT_NEAR(info6(kPoseIdxZ, kPoseIdxZ), locked, kTol);
    EXPECT_NEAR(info6(kPoseIdxRX, kPoseIdxRX), locked, kTol);
    EXPECT_NEAR(info6(kPoseIdxRY, kPoseIdxRY), locked, kTol);

    // The (x, y, yaw) sub-block survives the round-trip exactly.
    const Eigen::Matrix3d recovered = lidar_utils::extractXYYawInfo(info6);
    EXPECT_TRUE(recovered.isApprox(info3, kTol))
        << "expected\n" << info3 << "\ngot\n" << recovered;
}

}  // namespace
}  // namespace gicp_slam
