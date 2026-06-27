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

// Unit tests for BevRelocalizer: cache invalidation, empty-input guards,
// and the corroborate() self-vote baseline.

#include <vector>

#include <gtest/gtest.h>
#include <rclcpp/logging.hpp>
#include <small_gicp/points/point_cloud.hpp>

#include <gicp_slam/bev_relocalizer.h>

namespace gicp_slam {

static BevRelocalizer::Config makeConfig() {
    BevRelocalizer::Config cfg;
    cfg.bev.resolution    = 0.10;
    cfg.bev.query_radius  = 5.0;
    cfg.bev.rotation_step = 10.0;
    cfg.top_m_gicp        = 3;
    return cfg;
}

// buildReferenceBev with an empty node list returns an empty image.
TEST(BevRelocalizer, BuildRefBev_Empty) {
    BevRelocalizer eng(makeConfig(), rclcpp::get_logger("test"));
    const BevImage& bev = eng.buildReferenceBev({}, 0);
    EXPECT_TRUE(bev.image.empty());
}

// buildReferenceBev returns a consistent result on repeated calls with the
// same inputs (cache hit path executes without crashing).
TEST(BevRelocalizer, BuildRefBev_CacheHit) {
    BevRelocalizer eng(makeConfig(), rclcpp::get_logger("test"));
    const BevImage& first  = eng.buildReferenceBev({}, 0);
    const BevImage& second = eng.buildReferenceBev({}, 0);
    EXPECT_EQ(first.image.empty(), second.image.empty());
}

// buildReferenceBev rebuilds when pose_gen changes (cache miss path executes
// without crashing even when node list is empty; result is still empty).
TEST(BevRelocalizer, BuildRefBev_CacheMiss_GenChange) {
    BevRelocalizer eng(makeConfig(), rclcpp::get_logger("test"));
    eng.buildReferenceBev({}, 0);
    // Different gen -> cache miss -> rebuild; with no nodes result is still empty.
    const BevImage& after = eng.buildReferenceBev({}, 1);
    EXPECT_TRUE(after.image.empty());
}

// generateCandidates with an empty ref_bev returns an empty candidate list
// without crashing.
TEST(BevRelocalizer, GenerateCandidates_EmptyRefBev) {
    BevRelocalizer eng(makeConfig(), rclcpp::get_logger("test"));
    BevImage empty_bev;
    small_gicp::PointCloud cloud;
    auto result = eng.generateCandidates(empty_bev, {}, {}, cloud, 1);
    EXPECT_TRUE(result.candidates.empty());
}

// generateCandidates with empty ref_nodes returns an empty candidate list
// without crashing.
TEST(BevRelocalizer, GenerateCandidates_EmptyRefNodes) {
    BevRelocalizer eng(makeConfig(), rclcpp::get_logger("test"));
    const BevImage& ref_bev = eng.buildReferenceBev({}, 0);  // empty image
    small_gicp::PointCloud cloud;
    auto result = eng.generateCandidates(ref_bev, {}, {}, cloud, 1);
    EXPECT_TRUE(result.candidates.empty());
}

// corroborate with an empty cluster returns 1 (seed self-vote).
TEST(BevRelocalizer, Corroborate_EmptyCluster) {
    BevRelocalizer eng(makeConfig(), rclcpp::get_logger("test"));
    const Eigen::Isometry3d identity = Eigen::Isometry3d::Identity();
    int supporters = eng.corroborate(identity, {}, {});
    EXPECT_EQ(supporters, 1);
}

// corroborate with ref_nodes empty also returns 1 (no refs to GICP against).
TEST(BevRelocalizer, Corroborate_EmptyRefNodes) {
    BevRelocalizer eng(makeConfig(), rclcpp::get_logger("test"));
    const Eigen::Isometry3d identity = Eigen::Isometry3d::Identity();
    small_gicp::PointCloud cloud;
    std::vector<std::pair<Eigen::Isometry3d, const small_gicp::PointCloud*>> cluster;
    cluster.emplace_back(identity, &cloud);
    int supporters = eng.corroborate(identity, {}, cluster);
    EXPECT_EQ(supporters, 1);
}

}  // namespace gicp_slam
