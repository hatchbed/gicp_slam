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

#pragma once

#include <string>
#include <unordered_map>
#include <vector>

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <visualization_msgs/msg/marker_array.hpp>

#include <gicp_slam/bev_image.h>
#include <gicp_slam/types.h>

namespace gicp_slam {
namespace visualization {

// Build a MarkerArray representing the current pose graph state.
//
// Nodes are rendered as spheres (ns: nodes_static / nodes_active):
//   static (map)  -> red
//   active        -> blue
//
// Node orientations are rendered as 0.5m axis arrows (ns: node_axes):
//   X axis -> red,   Y axis -> green,   Z axis -> blue
//
// Edges are rendered as LINE_LIST markers, colored by type:
//   ODOMETRY     -> white   (ns: edges_odom)
//   LOOP_CLOSURE -> yellow  (ns: edges_lc)
//
// The marker namespace and IDs are deterministic so that RViz will update
// in-place rather than accumulate stale markers across calls.
visualization_msgs::msg::MarkerArray buildGraphMarkers(
    const std::unordered_map<uint64_t, MapNode>& nodes,
    const std::vector<MapEdge>& edges,
    const std::string& frame_id,
    const rclcpp::Time& stamp);

// Assemble a PointCloud2 of the full map by transforming each node's local
// cloud into the map frame using its current optimized pose.
// Nodes without a cloud are skipped. If voxel_size > 0, a voxelgrid filter
// is applied to the merged cloud before publishing.
sensor_msgs::msg::PointCloud2 buildMapCloud(
    const std::unordered_map<uint64_t, MapNode>& nodes,
    const std::string& frame_id,
    const rclcpp::Time& stamp,
    double voxel_size = 0.0);

// Build a MarkerArray with one POINTS marker per node. Each node is assigned a
// distinct color from a 12-color cycling palette. Points are transformed from the
// node's local frame to map frame using the current optimized pose. Nodes without
// a cloud are skipped. A DELETEALL marker is prepended so stale per-node markers
// are cleared from RViz when nodes are removed.
//
// Marker namespace: "map_node_points"
// Marker IDs:       node ID cast to int
// Point size:       0.05 m
void buildNodeColoredMapMarkers(
    visualization_msgs::msg::MarkerArray& markers,
    const std::unordered_map<uint64_t, MapNode>& nodes,
    const std::string& frame_id,
    const rclcpp::Time& stamp);

// Build a mono8 sensor_msgs::Image from a BEV elevation image (CV_32FC1).
// Empty cells (z=0) stay black; occupied cells are normalized to [1, 255] by
// the maximum z value in the image.
sensor_msgs::msg::Image buildBevMapImage(
    const BevImage& bev,
    const std::string& frame_id,
    const rclcpp::Time& stamp);

// Build a 32FC1 sensor_msgs::Image from an NCC heatmap (CV_32FC1).
sensor_msgs::msg::Image buildBevNccHeatmapImage(
    const cv::Mat& heatmap,
    const std::string& frame_id,
    const rclcpp::Time& stamp);

// Build a MarkerArray of spheres from BEV NCC match candidates.
// Spheres are colored red-to-green by NCC score and oriented by estimated yaw.
// Prepends a DELETEALL marker to clear stale candidates from RViz.
visualization_msgs::msg::MarkerArray buildBevCandidateMarkers(
    const std::vector<BevMatchResult>& matches,
    const std::string& frame_id,
    const rclcpp::Time& stamp);

}  // namespace visualization
}  // namespace gicp_slam
