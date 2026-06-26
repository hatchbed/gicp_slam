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

// Round-trip test for HDF5 map serialization: build a small graph, save it,
// load it back, and confirm node poses, point clouds, and edges survive.

#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include <Eigen/Geometry>
#include <gtest/gtest.h>
#include <small_gicp/points/point_cloud.hpp>

#include <gicp_slam/lidar_utils.h>
#include <gicp_slam/serialization.h>
#include <gicp_slam/slam_graph.h>
#include <gicp_slam/types.h>

namespace gicp_slam {
namespace {

constexpr double kLeafVoxel = 0.1;
constexpr double kGicpCell  = 0.3;
constexpr double kCoarseCell = 1.0;
constexpr int    kKnn = 10;

size_t countPoints(const VoxelMap& vm) {
    size_t total = 0;
    for (const auto& voxel : vm.flat_voxels) total += voxel->second.size();
    return total;
}

// Build a leaf map + fine gicp map from a small 3D grid of points.
std::pair<VoxelMap::Ptr, small_gicp::GaussianVoxelMap::Ptr> makeNodeMaps(double x_off) {
    auto cloud = std::make_shared<small_gicp::PointCloud>();
    std::vector<Eigen::Vector4d> pts;
    for (int i = 0; i < 5; ++i) {
        for (int j = 0; j < 5; ++j) {
            pts.emplace_back(x_off + i * 0.2, j * 0.2, 0.05 * (i + j), 1.0);
        }
    }
    cloud->resize(pts.size());
    for (size_t i = 0; i < pts.size(); ++i) cloud->point(i) = pts[i];

    auto leaf = lidar_utils::makeVoxelMap(kLeafVoxel, 0.0);
    leaf->insert(*cloud, Eigen::Isometry3d::Identity());

    auto src = lidar_utils::extractSourceCloud(*leaf, kKnn, 1);
    auto gicp = lidar_utils::buildGicpMap(*src, kGicpCell);
    return {leaf, gicp};
}

Info6d makeInfo(double scale) {
    Info6d info = Info6d::Identity() * scale;
    info(0, 1) = info(1, 0) = 0.1 * scale;  // a little off-diagonal coupling
    return info;
}

TEST(Serialization, RoundTrip) {
    SlamGraph graph(kLeafVoxel, kGicpCell, /*mode_3d=*/false);

    auto m0 = makeNodeMaps(0.0);
    auto m1 = makeNodeMaps(1.0);
    auto m2 = makeNodeMaps(2.0);

    const Pose6d p0 = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    const Pose6d p1 = {1.0, 0.5, 0.0, 0.0, 0.0, 0.2};
    const Pose6d p2 = {2.0, -0.5, 0.0, 0.0, 0.0, -0.3};

    const uint64_t id0 = graph.addNode(p0, m0.first, m0.second);
    const uint64_t id1 = graph.addNode(p1, m1.first, m1.second);
    const uint64_t id2 = graph.addNode(p2, m2.first, m2.second);

    const Pose6d d01 = lidar_utils::relativePose(p1, p0);
    const Pose6d d02 = lidar_utils::relativePose(p2, p0);
    graph.addOdometryEdge(id1, id0, d01, makeInfo(10.0));
    graph.addLoopClosureEdge(id2, id0, d02, makeInfo(4.0));

    const std::string path = std::string(::testing::TempDir()) + "/gicp_slam_roundtrip.h5";
    std::remove(path.c_str());
    ASSERT_TRUE(saveToFile(path, graph));

    SlamGraph::Ptr loaded = loadFromFile(path, kLeafVoxel, kGicpCell, kCoarseCell, kKnn, 1);
    ASSERT_NE(loaded, nullptr);

    EXPECT_EQ(loaded->nodeCount(), 3u);
    EXPECT_EQ(loaded->edgeCount(), 2u);

    // Node poses survive exactly (stored as raw doubles).
    for (const auto& [id, src_pose] :
         std::vector<std::pair<uint64_t, Pose6d>>{{id0, p0}, {id1, p1}, {id2, p2}}) {
        ASSERT_TRUE(loaded->hasNode(id));
        const MapNode& n = loaded->getNode(id);
        for (int k = 0; k < kPoseDim; ++k) EXPECT_NEAR((*n.pose)[k], src_pose[k], 1e-12);
        EXPECT_TRUE(n.is_loaded);
        ASSERT_TRUE(n.leaf_map != nullptr);
        EXPECT_GT(countPoints(*n.leaf_map), 0u);
        EXPECT_TRUE(n.gicp_map != nullptr);
        EXPECT_TRUE(n.coarse_gicp_map != nullptr);
    }

    // Edges survive with type, endpoints, delta, and information intact.
    auto findEdge = [&](EdgeType type, uint64_t from, uint64_t to) -> const MapEdge* {
        for (const auto& e : loaded->edges()) {
            if (e.type == type && e.from_id == from && e.to_id == to) return &e;
        }
        return nullptr;
    };

    const MapEdge* odom = findEdge(EdgeType::ODOMETRY, id1, id0);
    ASSERT_NE(odom, nullptr);
    for (int k = 0; k < kPoseDim; ++k) EXPECT_NEAR(odom->delta[k], d01[k], 1e-12);
    EXPECT_TRUE(odom->information.isApprox(makeInfo(10.0), 1e-12));

    const MapEdge* lc = findEdge(EdgeType::LOOP_CLOSURE, id2, id0);
    ASSERT_NE(lc, nullptr);
    for (int k = 0; k < kPoseDim; ++k) EXPECT_NEAR(lc->delta[k], d02[k], 1e-12);
    EXPECT_TRUE(lc->information.isApprox(makeInfo(4.0), 1e-12));

    std::remove(path.c_str());
}

}  // namespace
}  // namespace gicp_slam
