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

// Unit tests for lidar_utils::registerCoarseToFine. The helper is now shared
// across loop closure, init, and recovery; pin its behavior on synthetic clouds
// before any future changes to those three paths.

#include <cmath>

#include <Eigen/Geometry>
#include <gtest/gtest.h>
#include <small_gicp/registration/registration_helper.hpp>

#include <gicp_slam/lidar_utils.h>

namespace gicp_slam {
namespace {

// Build a flat grid of points in the XY plane, preprocessed with covariances.
// Points are on a regular grid from -half_size to +half_size in both X and Y,
// at the given spacing. Suitable as both a GICP source and for buildGicpMap.
small_gicp::PointCloud::Ptr makeGridCloud(double half_size, double spacing) {
    auto raw = std::make_shared<small_gicp::PointCloud>();
    for (double x = -half_size; x <= half_size + 1e-9; x += spacing) {
        for (double y = -half_size; y <= half_size + 1e-9; y += spacing) {
            raw->resize(raw->size() + 1);
            raw->point(raw->size() - 1) = Eigen::Vector4d(x, y, 0.0, 1.0);
        }
    }
    // num_neighbors=0: fill covariances with floor * I (avoids KNN for speed).
    return lidar_utils::preprocessCloud(*raw, 0, 0.01, 1);
}

small_gicp::RegistrationSetting makeVgicpSetting(double corr_dist, int max_iter) {
    small_gicp::RegistrationSetting s;
    s.type = small_gicp::RegistrationSetting::VGICP;
    s.max_correspondence_distance = corr_dist;
    s.max_iterations              = max_iter;
    s.num_threads                 = 1;
    return s;
}

// Returns a translation-only transform.
Eigen::Isometry3d translation(double dx, double dy) {
    Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
    T.translation() = Eigen::Vector3d(dx, dy, 0.0);
    return T;
}

class RegisterCoarseToFineTest : public ::testing::Test {
protected:
    void SetUp() override {
        source_ = makeGridCloud(1.5, 0.2);
        auto target_raw = makeGridCloud(2.0, 0.2);
        target_map_ = lidar_utils::buildGicpMap(*target_raw, 0.3);
        coarse_map_ = lidar_utils::buildGicpMap(*target_raw, 0.6);

        coarse_ = makeVgicpSetting(1.5, 30);
        fine_   = makeVgicpSetting(0.5, 50);
    }

    small_gicp::PointCloud::Ptr source_;
    small_gicp::GaussianVoxelMap::Ptr target_map_;
    small_gicp::GaussianVoxelMap::Ptr coarse_map_;
    small_gicp::RegistrationSetting coarse_;
    small_gicp::RegistrationSetting fine_;
};

// With a small perturbation and a 50% inlier gate, the two-stage path should
// produce a valid result with meaningful overlap.
// Note: a regular grid has aliased local minima at grid-cell multiples, so we
// check inlier overlap rather than translation recovery to the global minimum.
TEST_F(RegisterCoarseToFineTest, ConvergesWithCoarseMap) {
    const Eigen::Isometry3d init_T = translation(0.15, -0.1);
    auto result = lidar_utils::registerCoarseToFine(
        coarse_map_.get(), *target_map_, *source_, init_T,
        coarse_, fine_, 50.0, 50.0);

    ASSERT_TRUE(result.has_value());
    EXPECT_GE(result->inlier_percent, 50.0);
}

// Without a coarse map, only the fine stage runs; result must still pass the gate.
TEST_F(RegisterCoarseToFineTest, ConvergesWithoutCoarseMap) {
    const Eigen::Isometry3d init_T = translation(0.05, 0.05);
    auto result = lidar_utils::registerCoarseToFine(
        nullptr, *target_map_, *source_, init_T,
        coarse_, fine_, 50.0, 50.0);

    ASSERT_TRUE(result.has_value());
    EXPECT_GE(result->inlier_percent, 50.0);
}

// If the coarse stage fails its inlier gate (gate set to 100%, which nothing
// can pass), the helper returns nullopt without running fine.
TEST_F(RegisterCoarseToFineTest, CoarseFailureReturnsNullopt) {
    const Eigen::Isometry3d init_T = translation(0.1, 0.0);
    auto result = lidar_utils::registerCoarseToFine(
        coarse_map_.get(), *target_map_, *source_, init_T,
        coarse_, fine_, 100.0 + 1.0, 50.0);  // impossible coarse gate

    EXPECT_FALSE(result.has_value());
}

// If the fine stage fails its inlier gate (100%+1), the helper returns nullopt.
TEST_F(RegisterCoarseToFineTest, FineFailureReturnsNullopt) {
    const Eigen::Isometry3d init_T = translation(0.1, 0.0);
    auto result = lidar_utils::registerCoarseToFine(
        nullptr, *target_map_, *source_, init_T,
        coarse_, fine_, 50.0, 100.0 + 1.0);  // impossible fine gate

    EXPECT_FALSE(result.has_value());
}

}  // namespace
}  // namespace gicp_slam
