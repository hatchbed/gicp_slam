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

// Unit tests for the Ceres pose-graph cost functions and their numeric helpers.
// The residual math (axis-angle composition, whitening) is pure and was
// previously uncovered; pin it before refactoring.

#include <array>
#include <cmath>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <gtest/gtest.h>

#include <gicp_slam/ceres_factors.h>
#include <gicp_slam/lidar_utils.h>
#include <gicp_slam/types.h>

namespace gicp_slam {
namespace {

// safeCholesky returns a lower factor L with L * L^T == M for an SPD matrix.
TEST(CeresFactors, SafeCholeskySpd) {
    Eigen::Matrix3d a;
    a << 4.0, 1.0, 0.5,
         1.0, 3.0, 0.2,
         0.5, 0.2, 2.0;  // symmetric positive definite

    const Eigen::Matrix3d l = safeCholesky<3>(a);
    EXPECT_TRUE((l * l.transpose()).isApprox(a, 1e-9));
}

// safeCholesky regularizes a non-positive-definite matrix instead of producing
// NaNs (a known silent-failure risk noted in IMPROVEMENTS.md).
TEST(CeresFactors, SafeCholeskyNonPdIsFinite) {
    Eigen::Matrix3d singular = Eigen::Matrix3d::Zero();
    const Eigen::Matrix3d l = safeCholesky<3>(singular);
    EXPECT_TRUE(l.allFinite());
}

// normalizeAngle wraps into [-pi, pi].
TEST(CeresFactors, NormalizeAngle) {
    constexpr double pi = 3.14159265358979323846;
    EXPECT_NEAR(normalizeAngle(0.0), 0.0, 1e-12);
    EXPECT_NEAR(normalizeAngle(pi / 2.0), pi / 2.0, 1e-12);
    EXPECT_NEAR(normalizeAngle(2.0 * pi), 0.0, 1e-9);
    // At the +-pi boundary the wrap resolves to -pi (same angle): for 3*pi,
    // (3pi + pi) / 2pi = 2.0 exactly, so floor() subtracts a full 2pi -> -pi.
    EXPECT_NEAR(normalizeAngle(3.0 * pi), -pi, 1e-9);
    EXPECT_NEAR(normalizeAngle(-3.0 * pi), -pi, 1e-9);
}

// The 2D factor residual is zero when (from, to) are exactly consistent with
// the measured delta, and grows when 'to' is perturbed.
TEST(CeresFactors, PoseGraphFactor2dZeroResidual) {
    const double yaw = 0.5;
    const std::array<double, 3> delta3 = {1.0, 0.25, 0.3};  // dx, dy, dyaw in from frame

    // Compose 'to' so the relative pose equals delta3 exactly.
    const double c = std::cos(yaw), s = std::sin(yaw);
    const std::array<double, 6> from = {2.0, -1.0, 0.0, 0.0, 0.0, yaw};
    const std::array<double, 6> to = {
        from[0] + c * delta3[0] - s * delta3[1],
        from[1] + s * delta3[0] + c * delta3[1],
        0.0, 0.0, 0.0, yaw + delta3[2]};

    PoseGraphFactor2d factor(delta3, Eigen::Matrix3d::Identity());

    double residuals[3] = {9, 9, 9};
    ASSERT_TRUE(factor(from.data(), to.data(), residuals));
    for (int i = 0; i < 3; ++i) EXPECT_NEAR(residuals[i], 0.0, 1e-9);

    // Perturb 'to' in x: residual must become non-zero.
    std::array<double, 6> to_bad = to;
    to_bad[0] += 0.5;
    double res_bad[3] = {0, 0, 0};
    ASSERT_TRUE(factor(from.data(), to_bad.data(), res_bad));
    EXPECT_GT(std::abs(res_bad[0]) + std::abs(res_bad[1]) + std::abs(res_bad[2]), 1e-3);
}

// The 3D factor residual is zero at the consistent delta and non-zero otherwise.
TEST(CeresFactors, PoseGraphFactor3dZeroResidual) {
    const Pose6d from = {1.0, 2.0, -0.5, 0.1, 0.2, 0.3};
    const Pose6d delta = {0.5, -0.2, 0.4, 0.05, -0.1, 0.2};

    // to = from composed with delta (delta expressed in the from frame).
    const Eigen::Isometry3d T_to =
        lidar_utils::poseToIsometry(from) * lidar_utils::poseToIsometry(delta);
    const Pose6d to = lidar_utils::isometryToPose(T_to);

    // The measured delta the factor stores is the relative pose from->to.
    const Pose6d measured = lidar_utils::relativePose(from, to);
    PoseGraphFactor3d factor(measured, Eigen::Matrix<double, 6, 6>::Identity());

    double residuals[6] = {9, 9, 9, 9, 9, 9};
    ASSERT_TRUE(factor(from.data(), to.data(), residuals));
    for (int i = 0; i < 6; ++i) EXPECT_NEAR(residuals[i], 0.0, 1e-8) << "residual " << i;

    // Perturb 'to' translation: residual must grow.
    Pose6d to_bad = to;
    to_bad[kPoseIdxX] += 0.3;
    double res_bad[6] = {0, 0, 0, 0, 0, 0};
    ASSERT_TRUE(factor(from.data(), to_bad.data(), res_bad));
    double norm = 0.0;
    for (int i = 0; i < 6; ++i) norm += std::abs(res_bad[i]);
    EXPECT_GT(norm, 1e-3);
}

}  // namespace
}  // namespace gicp_slam
