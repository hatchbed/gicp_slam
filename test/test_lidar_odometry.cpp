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

// Unit tests for the LidarOdometry engine. Two groups:
//   1. Dead-reckoning integration -- deterministic pose / covariance math driven
//      by synthetic twists (handleTwist), read back via the introspection
//      accessors. Highest leverage: pure, no GICP, no threads.
//   2. ScanOutcome contract -- processScan on synthetic clouds (a well-conditioned
//      corner so registration is not flaky): bootstrap, provisional-node surfacing,
//      and the registered/published outputs.

#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

#include <Eigen/Geometry>
#include <gtest/gtest.h>
#include <geometry_msgs/msg/twist_with_covariance_stamped.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/point_cloud2_iterator.hpp>

#include <gicp_slam/diagnostics.h>
#include <gicp_slam/lidar_odometry.h>
#include <gicp_slam/parameters.h>

namespace gicp_slam {
namespace {

constexpr double kDt = 0.1;  // s between integration steps

// Fixture owning the cfg / diagnostics the engine references. Tests tweak cfg_
// before calling build(); the engine binds references, so cfg_ must outlive it.
class LidarOdometryTest : public ::testing::Test {
protected:
    void build() {
        odom_ = std::make_unique<LidarOdometry>(
            cfg_, diag_, rclcpp::get_logger("test_lidar_odometry"),
            std::make_shared<rclcpp::Clock>(RCL_ROS_TIME));
    }

    // Feed one twist sample at absolute time t_sec. The first call only
    // establishes the DR frame (no integration), matching handleTwist. vx_var /
    // wz_var are the variances placed on the vx and wz components only (row/col
    // 0 and 5 of the 6x6 twist covariance), so the covariance tests can verify
    // no cross-coupling into the other DOF.
    void feedTwist(double t_sec, double vx, double vy, double vz,
                   double wx, double wy, double wz, double vx_var = 0.0,
                   double wz_var = 0.0) {
        geometry_msgs::msg::TwistWithCovarianceStamped m;
        m.header.stamp = rclcpp::Time(static_cast<int64_t>(std::llround(t_sec * 1e9)));
        m.twist.twist.linear.x  = vx;
        m.twist.twist.linear.y  = vy;
        m.twist.twist.linear.z  = vz;
        m.twist.twist.angular.x = wx;
        m.twist.twist.angular.y = wy;
        m.twist.twist.angular.z = wz;
        m.twist.covariance[0]  = vx_var;  // Var(vx)
        m.twist.covariance[35] = wz_var;  // Var(wz); all other terms left at zero.
        odom_->handleTwist(m);
    }

    static double yawOf(const Eigen::Isometry3d& T) {
        return std::atan2(T.linear()(1, 0), T.linear()(0, 0));
    }

    GicpSlamParams cfg_;
    DiagnosticsLog diag_;
    std::unique_ptr<LidarOdometry> odom_;
};

// --------------------------------------------------------------------------
// Dead-reckoning integration
// --------------------------------------------------------------------------

TEST_F(LidarOdometryTest, NotReadyUntilFirstTwist) {
    build();
    EXPECT_FALSE(odom_->ready());
    feedTwist(0.0, 0, 0, 0, 0, 0, 0);
    EXPECT_TRUE(odom_->ready());
}

TEST_F(LidarOdometryTest, Translation2d) {
    cfg_.general.mode_3d = false;
    build();
    feedTwist(0.0, 0, 0, 0, 0, 0, 0);  // init at origin
    // Ten steps of forward motion at 1 m/s -> 1 m along +x, no heading change.
    for (int k = 1; k <= 10; ++k) {
        feedTwist(k * kDt, 1.0, 0, 0, 0, 0, 0);
    }
    const Eigen::Isometry3d T = odom_->anchorDrPose();
    EXPECT_NEAR(T.translation().x(), 1.0, 1e-6);
    EXPECT_NEAR(T.translation().y(), 0.0, 1e-9);
    EXPECT_NEAR(T.translation().z(), 0.0, 1e-12);
    EXPECT_NEAR(yawOf(T), 0.0, 1e-9);
}

TEST_F(LidarOdometryTest, Rotation2d) {
    cfg_.general.mode_3d = false;
    build();
    feedTwist(0.0, 0, 0, 0, 0, 0, 0);
    // Ten steps of 1 rad/s yaw -> 1 rad, no translation.
    for (int k = 1; k <= 10; ++k) {
        feedTwist(k * kDt, 0, 0, 0, 0, 0, 1.0);
    }
    const Eigen::Isometry3d T = odom_->anchorDrPose();
    EXPECT_NEAR(yawOf(T), 1.0, 1e-6);
    EXPECT_NEAR(T.translation().norm(), 0.0, 1e-9);
}

TEST_F(LidarOdometryTest, CovarianceAccumulates2d) {
    cfg_.general.mode_3d = false;
    build();
    feedTwist(0.0, 0, 0, 0, 0, 0, 0);
    // Five steps with variance on vx only, heading fixed at 0. Each step adds
    // dt^2 * var to the (x, x) term; nothing leaks into y / yaw / locked dims.
    const double var = 0.04;
    const int n = 5;
    for (int k = 1; k <= n; ++k) {
        feedTwist(k * kDt, 1.0, 0, 0, 0, 0, 0, var);
    }
    const Info6d s = odom_->sigmaDr();
    EXPECT_NEAR(s(kPoseIdxX, kPoseIdxX), n * kDt * kDt * var, 1e-12);
    EXPECT_NEAR(s(kPoseIdxY, kPoseIdxY), 0.0, 1e-12);
    EXPECT_NEAR(s(kPoseIdxRZ, kPoseIdxRZ), 0.0, 1e-12);
    EXPECT_NEAR(s(kPoseIdxZ, kPoseIdxZ), 0.0, 1e-12);  // locked in 2D
}

TEST_F(LidarOdometryTest, Translation3d) {
    cfg_.general.mode_3d = true;
    build();
    feedTwist(0.0, 0, 0, 0, 0, 0, 0);
    // Forward + upward motion; no rotation, so it integrates straight.
    for (int k = 1; k <= 10; ++k) {
        feedTwist(k * kDt, 1.0, 0, 0.5, 0, 0, 0);
    }
    const Eigen::Isometry3d T = odom_->anchorDrPose();
    EXPECT_NEAR(T.translation().x(), 1.0, 1e-6);
    EXPECT_NEAR(T.translation().y(), 0.0, 1e-12);
    EXPECT_NEAR(T.translation().z(), 0.5, 1e-6);
}

TEST_F(LidarOdometryTest, CovarianceAccumulates3d) {
    cfg_.general.mode_3d = true;
    build();
    feedTwist(0.0, 0, 0, 0, 0, 0, 0);
    // No rotation -> J = dt * I, so sigma_dr accumulates dt^2 * C each step. With
    // variance on vx only, only the (x, x) term grows; z stays zero (no input var).
    const double var = 0.04;
    const int n = 5;
    for (int k = 1; k <= n; ++k) {
        feedTwist(k * kDt, 1.0, 0, 0, 0, 0, 0, var);
    }
    const Info6d s = odom_->sigmaDr();
    EXPECT_NEAR(s(kPoseIdxX, kPoseIdxX), n * kDt * kDt * var, 1e-12);
    EXPECT_NEAR(s(kPoseIdxZ, kPoseIdxZ), 0.0, 1e-12);
}

// --------------------------------------------------------------------------
// ScanOutcome contract
// --------------------------------------------------------------------------

// Fill a PointCloud2 from xyz triples.
sensor_msgs::msg::PointCloud2 makeCloud(const std::vector<std::array<float, 3>>& pts) {
    sensor_msgs::msg::PointCloud2 msg;
    msg.header.frame_id = "sensor";
    sensor_msgs::PointCloud2Modifier mod(msg);
    mod.setPointCloud2FieldsByString(1, "xyz");
    mod.resize(pts.size());
    sensor_msgs::PointCloud2Iterator<float> ix(msg, "x"), iy(msg, "y"), iz(msg, "z");
    for (const auto& p : pts) {
        *ix = p[0]; *iy = p[1]; *iz = p[2];
        ++ix; ++iy; ++iz;
    }
    return msg;
}

// A corner of three orthogonal planes (floor + two walls) so VGICP is
// well-conditioned in all 6 DOF -- avoids the aliased / rank-deficient minima a
// single plane would produce. x_offset shifts the corner by -x_offset along x:
// the view of a static corner from a robot that moved +x_offset forward.
sensor_msgs::msg::PointCloud2 makeCornerCloud(double x_offset = 0.0) {
    const auto off = static_cast<float>(x_offset);
    std::vector<std::array<float, 3>> pts;
    for (double a = 0.0; a <= 2.0 + 1e-9; a += 0.2) {
        for (double b = 0.0; b <= 2.0 + 1e-9; b += 0.2) {
            const auto fa = static_cast<float>(a);
            const auto fb = static_cast<float>(b);
            pts.push_back({fa - off, fb, 0.0f});   // floor   z = 0
            pts.push_back({-off, fa, fb});          // wall    x = 0
            pts.push_back({fa - off, 0.0f, fb});    // wall    y = 0
        }
    }
    return makeCloud(pts);
}

// A flat plane far outside the corner cloud's extent: registrations between the
// two have no correspondences within any reasonable distance, so they fail the
// inlier gate deterministically.
sensor_msgs::msg::PointCloud2 makeFarPlaneCloud() {
    std::vector<std::array<float, 3>> pts;
    for (double a = 10.0; a <= 12.0 + 1e-9; a += 0.2) {
        for (double b = 10.0; b <= 12.0 + 1e-9; b += 0.2) {
            pts.push_back({static_cast<float>(a), static_cast<float>(b), 5.0f});
        }
    }
    return makeCloud(pts);
}

class LidarOdometryScanTest : public LidarOdometryTest {
protected:
    void SetUp() override {
        cfg_.general.compute_threads = 1;  // deterministic, serial preprocessing
        build();
        feedTwist(0.0, 0, 0, 0, 0, 0, 0);  // establish DR frame
        cloud_ = makeCornerCloud();
    }

    sensor_msgs::msg::PointCloud2 scanAt(double t_sec) {
        sensor_msgs::msg::PointCloud2 c = cloud_;
        c.header.stamp = rclcpp::Time(static_cast<int64_t>(std::llround(t_sec * 1e9)));
        return c;
    }

    sensor_msgs::msg::PointCloud2 cloud_;
};

TEST_F(LidarOdometryScanTest, FirstScanBootstrapsAnchor) {
    const auto out = odom_->processScan(scanAt(0.1), Eigen::Isometry3d::Identity(),
                                        /*want_provisional=*/false, /*want_frame=*/false);
    EXPECT_EQ(out.status, ScanOutcome::Status::kBootstrap);
    EXPECT_FALSE(out.odom_msg.has_value());
    EXPECT_FALSE(out.node_request.has_value());
    EXPECT_FALSE(out.provisional_request.has_value());
    EXPECT_FALSE(out.lidar_frame.has_value());
}

TEST_F(LidarOdometryScanTest, BootstrapSurfacesProvisionalWhenRequested) {
    const auto out = odom_->processScan(scanAt(0.1), Eigen::Isometry3d::Identity(),
                                        /*want_provisional=*/true, /*want_frame=*/false);
    EXPECT_EQ(out.status, ScanOutcome::Status::kBootstrap);
    ASSERT_TRUE(out.provisional_request.has_value());
    ASSERT_NE(out.provisional_request->seed_cloud, nullptr);
    EXPECT_GT(out.provisional_request->seed_cloud->size(), 0u);
    // First anchor sits at the odom origin (robot starts there).
    EXPECT_TRUE(out.provisional_request->T_odom_anchor.isApprox(
        Eigen::Isometry3d::Identity(), 1e-9));
}

TEST_F(LidarOdometryScanTest, SecondScanRegistersAndPublishes) {
    // Bootstrap, then register an identical cloud with no motion in between: the
    // initial guess is identity and VGICP must converge and pass the gates.
    odom_->processScan(scanAt(0.1), Eigen::Isometry3d::Identity(), false, false);
    const auto out = odom_->processScan(scanAt(0.2), Eigen::Isometry3d::Identity(),
                                        /*want_provisional=*/false, /*want_frame=*/true);

    EXPECT_EQ(out.status, ScanOutcome::Status::kProcessed);
    ASSERT_TRUE(out.odom_msg.has_value());            // passed the quality gate
    ASSERT_TRUE(out.lidar_frame.has_value());          // want_frame was set
    EXPECT_EQ(out.lidar_frame->header.frame_id, cfg_.general.odom_frame);
    // Identical clouds, no motion -> recovered pose is ~identity.
    EXPECT_LT(out.last_lidar_odom_pose.translation().norm(), 0.1);
}

TEST_F(LidarOdometryScanTest, FrameOmittedWhenNotRequested) {
    odom_->processScan(scanAt(0.1), Eigen::Isometry3d::Identity(), false, false);
    const auto out = odom_->processScan(scanAt(0.2), Eigen::Isometry3d::Identity(),
                                        /*want_provisional=*/false, /*want_frame=*/false);
    EXPECT_EQ(out.status, ScanOutcome::Status::kProcessed);
    EXPECT_FALSE(out.lidar_frame.has_value());
}

// --------------------------------------------------------------------------
// Failure-reset seam repair
// --------------------------------------------------------------------------

class SeamRepairTest : public LidarOdometryTest {
protected:
    static sensor_msgs::msg::PointCloud2 stamped(
        sensor_msgs::msg::PointCloud2 c, double t_sec) {
        c.header.stamp = rclcpp::Time(static_cast<int64_t>(std::llround(t_sec * 1e9)));
        return c;
    }

    struct SeamRun {
        ScanOutcome reset_out;  // the scan that triggered the failure reset
        ScanOutcome node_out;   // the scan that created the next node
    };

    // Drive the engine into a failure reset whose drift is recoverable from the
    // retained last-good frame:
    //   1. bootstrap + one success at the origin (retains the corner frame)
    //   2. inject a fake DR drift (0.12 m, 0.05 rad, with matching variance)
    //      the robot never performed
    //   3. corrupt the anchor: the fake rotation triggers an in-place refresh on
    //      a far-plane scan, so the anchor no longer matches the world while the
    //      retained last-good frame still does
    //   4. two corner scans fail against the plane anchor -> failure reset; the
    //      seam repair registers the corner scan against the last-good corner
    //      and recovers the fake drift
    //   5. one real 0.15 m step registers and cuts the next node, whose request
    //      carries the corrected for-edge origin
    SeamRun runRepairScenario(bool repair_enabled) {
        cfg_ = GicpSlamParams{};
        cfg_.general.compute_threads          = 1;
        cfg_.general.node_travel_distance     = 0.2;
        cfg_.general.node_min_travel_distance = 0.0;
        cfg_.general.node_travel_angle        = 0.01;
        cfg_.slam.max_consecutive_failures    = 2;
        cfg_.odom.seam_repair                 = repair_enabled;
        build();

        const auto corner     = makeCornerCloud();
        const auto corner_fwd = makeCornerCloud(0.15);
        const auto plane      = makeFarPlaneCloud();
        const Eigen::Isometry3d I = Eigen::Isometry3d::Identity();

        feedTwist(0.0, 0, 0, 0, 0, 0, 0);
        feedTwist(0.1, 0, 0, 0, 0, 0, 0);
        odom_->processScan(stamped(corner, 0.1), I, false, false);  // bootstrap
        feedTwist(0.2, 0, 0, 0, 0, 0, 0);
        odom_->processScan(stamped(corner, 0.2), I, false, false);  // success

        // Fake drift with variance wide enough that the repair's Mahalanobis
        // gate accepts the recovered correction.
        feedTwist(0.3, 0.6, 0, 0, 0, 0, 0.25, 2.0, 0.5);
        feedTwist(0.4, 0.6, 0, 0, 0, 0, 0.25, 2.0, 0.5);
        odom_->processScan(stamped(plane, 0.4), I, false, false);   // fail + refresh
        feedTwist(0.5, 0, 0, 0, 0, 0, 0);
        odom_->processScan(stamped(corner, 0.5), I, false, false);  // fail 1
        feedTwist(0.6, 0, 0, 0, 0, 0, 0);

        SeamRun run;
        run.reset_out =
            odom_->processScan(stamped(corner, 0.6), I, false, false);  // fail 2 -> reset

        feedTwist(0.7, 1.5, 0, 0, 0, 0, 0);  // real 0.15 m step
        run.node_out = odom_->processScan(stamped(corner_fwd, 0.7), I, false, false);
        return run;
    }
};

TEST_F(SeamRepairTest, RepairCorrectsForEdgeOriginOnly) {
    const SeamRun run = runRepairScenario(/*repair_enabled=*/true);

    // The reset scan keeps the DR-extrapolated (drifted) output pose: the repair
    // corrects the graph edge, never the /lidar_odom-visible state.
    EXPECT_EQ(run.reset_out.status, ScanOutcome::Status::kProcessed);
    EXPECT_FALSE(run.reset_out.odom_msg.has_value());
    EXPECT_FALSE(run.reset_out.node_request.has_value());  // no leaf travel
    EXPECT_GT(run.reset_out.last_lidar_odom_pose.translation().norm(), 0.05);

    // The next node's request carries the repaired origin: the correction
    // recovers the injected fake drift (0.12 m, 0.05 rad).
    ASSERT_TRUE(run.node_out.node_request.has_value());
    const NodeCreateRequest& req = *run.node_out.node_request;
    EXPECT_TRUE(req.seam_repaired);
    const Eigen::Isometry3d corr =
        req.T_odom_anchor.inverse() * req.T_odom_anchor_for_edge;
    EXPECT_NEAR(corr.translation().norm(), 0.12, 0.06);
    EXPECT_NEAR(Eigen::AngleAxisd(corr.linear()).angle(), 0.05, 0.03);
}

TEST_F(SeamRepairTest, DisabledRepairKeepsRawOriginAndIdenticalOutput) {
    const SeamRun on  = runRepairScenario(/*repair_enabled=*/true);
    const SeamRun off = runRepairScenario(/*repair_enabled=*/false);

    ASSERT_TRUE(off.node_out.node_request.has_value());
    const NodeCreateRequest& req = *off.node_out.node_request;
    EXPECT_FALSE(req.seam_repaired);
    EXPECT_TRUE(req.T_odom_anchor_for_edge.isApprox(req.T_odom_anchor, 1e-12));

    // Continuity: the odometry output trajectory is identical with repair on
    // and off (a repair-induced snap would differ by the 0.12 m fake drift).
    EXPECT_TRUE(on.reset_out.last_lidar_odom_pose.isApprox(
        off.reset_out.last_lidar_odom_pose, 1e-4));
    EXPECT_TRUE(on.node_out.last_lidar_odom_pose.isApprox(
        off.node_out.last_lidar_odom_pose, 1e-4));
}

TEST_F(SeamRepairTest, FailedRepairInflatesSeamEdgeCovariance) {
    cfg_ = GicpSlamParams{};
    cfg_.general.compute_threads          = 1;
    cfg_.general.node_travel_distance     = 5.0;
    cfg_.general.node_min_travel_distance = 0.3;
    cfg_.slam.max_consecutive_failures    = 2;
    build();
    const Eigen::Isometry3d I = Eigen::Isometry3d::Identity();

    feedTwist(0.0, 0, 0, 0, 0, 0, 0);
    feedTwist(0.1, 0, 0, 0, 0, 0, 0);
    odom_->processScan(stamped(makeCornerCloud(), 0.1), I, false, false);  // bootstrap

    // Four real 0.15 m steps: successes accumulate ~0.6 m of leaf travel so the
    // failure reset finalizes a seam node.
    for (int k = 1; k <= 4; ++k) {
        const double t = 0.1 + k * 0.1;
        feedTwist(t, 1.5, 0, 0, 0, 0, 0);
        const auto out =
            odom_->processScan(stamped(makeCornerCloud(0.15 * k), t), I, false, false);
        ASSERT_TRUE(out.odom_msg.has_value()) << "expected success at step " << k;
    }

    // Two no-overlap scans with twist variance fail against the corner anchor.
    // The repair source is the far plane, so the repair fails too, and the seam
    // edge covariance must widen by the DR variance accumulated since the last
    // success: 2 steps of dt^2 * var = 0.02.
    feedTwist(0.6, 0, 0, 0, 0, 0, 0, 1.0);
    odom_->processScan(stamped(makeFarPlaneCloud(), 0.6), I, false, false);
    feedTwist(0.7, 0, 0, 0, 0, 0, 0, 1.0);
    const auto out = odom_->processScan(stamped(makeFarPlaneCloud(), 0.7), I, false, false);

    ASSERT_TRUE(out.node_request.has_value());  // seam node: leaf travel >= 0.3
    const NodeCreateRequest& req = *out.node_request;
    EXPECT_FALSE(req.seam_repaired);
    EXPECT_TRUE(req.edge_from_gicp);
    EXPECT_GE(req.edge_cov(kPoseIdxX, kPoseIdxX), 0.019);
}

}  // namespace
}  // namespace gicp_slam
