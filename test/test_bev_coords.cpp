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

// Unit tests for the BEV image coordinate convention and NCC matching. The
// (u, v) <-> (x, y) mapping and the NCC peak back-out are documented but
// subtle (a noted bug source), so pin them before refactoring.

#include <cmath>
#include <memory>
#include <vector>

#include <Eigen/Geometry>
#include <gtest/gtest.h>
#include <opencv2/core.hpp>
#include <small_gicp/points/point_cloud.hpp>

#include <gicp_slam/bev_image.h>
#include <gicp_slam/lidar_utils.h>
#include <gicp_slam/types.h>

namespace gicp_slam {
namespace {

small_gicp::PointCloud::Ptr makeCloud(const std::vector<Eigen::Vector3d>& pts) {
    auto cloud = std::make_shared<small_gicp::PointCloud>();
    cloud->resize(pts.size());
    for (size_t i = 0; i < pts.size(); ++i) {
        cloud->point(i) = Eigen::Vector4d(pts[i].x(), pts[i].y(), pts[i].z(), 1.0);
    }
    return cloud;
}

// A query point at node-local (x, y) lands at the documented pixel:
//   u = side/2 + x / resolution,  v = side/2 + y / resolution
// and stores the point's z height; points above max_z are filtered out.
TEST(BevCoords, QueryImagePlacement) {
    BevParams params;
    params.resolution   = 0.5;
    params.query_radius = 5.0;
    params.min_z        = -1e9;
    params.max_z        = 2.0;

    auto cloud = makeCloud({
        {2.0, 0.0, 1.0},    // u = 10 + 4 = 14, v = 10
        {0.0, 0.0, 0.5},    // center: u = 10, v = 10
        {-1.0, 1.5, 0.7},   // u = 10 - 2 = 8, v = 10 + 3 = 13
        {0.0, 0.0, 3.0},    // filtered (z > max_z), must not overwrite center
    });

    const cv::Mat img = buildQueryBevImage(*cloud, params);

    const int side = 21;  // 2 * 5.0 / 0.5 + 1
    ASSERT_EQ(img.rows, side);
    ASSERT_EQ(img.cols, side);

    EXPECT_FLOAT_EQ(img.at<float>(10, 14), 1.0f);
    EXPECT_FLOAT_EQ(img.at<float>(10, 10), 0.5f);   // not clobbered by the z=3 point
    EXPECT_FLOAT_EQ(img.at<float>(13, 8), 0.7f);
}

// Build an aggregate map from one node, build a query from the same points, and
// confirm NCC localizes the query at the node origin (0, 0) with ~zero yaw.
TEST(BevCoords, NccSelfMatchLocalizesOrigin) {
    BevParams params;
    params.resolution           = 0.5;
    params.map_padding          = 2.0;
    params.query_radius         = 4.0;
    params.rotation_step        = 90.0;   // few angles; exact match wins at 0
    params.ncc_reject_threshold = 0.1;
    params.min_z                = -1e9;
    params.max_z                = 10.0;

    // Asymmetric "L" pattern so rotated matches do not tie the identity match.
    std::vector<Eigen::Vector3d> pts;
    for (int i = 0; i <= 10; ++i) pts.push_back({0.0, i * 0.2, 1.0});   // vertical arm
    for (int i = 1; i <= 8; ++i)  pts.push_back({i * 0.2, 0.0, 1.0});   // horizontal arm

    auto leaf_map = lidar_utils::makeVoxelMap(0.1, 0.0);
    leaf_map->insert(*makeCloud(pts), Eigen::Isometry3d::Identity());

    MapNode node;
    node.id = 0;
    *node.pose = {0, 0, 0, 0, 0, 0};
    node.leaf_map = leaf_map;

    std::vector<const MapNode*> loaded = {&node};
    const BevImage aggregate = buildAggregateBevImage(loaded, params, 1);
    ASSERT_FALSE(aggregate.image.empty());

    auto query_cloud = lidar_utils::extractSourceCloud(*leaf_map, 1, 1);
    const cv::Mat query = buildQueryBevImage(*query_cloud, params);
    ASSERT_FALSE(query.empty());
    ASSERT_LT(query.cols, aggregate.image.cols);

    const std::vector<BevMatchResult> matches = matchBevTemplates(aggregate, query, params);
    ASSERT_FALSE(matches.empty());

    const BevMatchResult& best = matches.front();
    EXPECT_GT(best.score, 0.5f);
    EXPECT_NEAR(best.x, 0.0f, params.resolution);
    EXPECT_NEAR(best.y, 0.0f, params.resolution);
    EXPECT_NEAR(best.theta, 0.0f, 0.1f);
}

}  // namespace
}  // namespace gicp_slam
