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

#include <gicp_slam/visualization.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

#include <opencv2/core.hpp>

#include <gicp_slam/lidar_utils.h>
#include <hatchbed_common/logging.h>
#include <small_gicp/ros/ros2.hpp>
#include <small_gicp/util/downsampling.hpp>
#include <tf2_eigen/tf2_eigen.hpp>


namespace gicp_slam {
namespace visualization {

namespace {

visualization_msgs::msg::Marker makeMarker(
    const std::string& ns, int id, int type,
    const std::string& frame_id, const rclcpp::Time& stamp) {
    visualization_msgs::msg::Marker m;
    m.header.frame_id = frame_id;
    m.header.stamp = stamp;
    m.ns = ns;
    m.id = id;
    m.type = type;
    m.action = visualization_msgs::msg::Marker::ADD;
    m.pose.orientation.w = 1.0;
    return m;
}

std_msgs::msg::ColorRGBA rgba(float r, float g, float b, float a = 1.0f) {
    std_msgs::msg::ColorRGBA c;
    c.r = r; c.g = g; c.b = b; c.a = a;
    return c;
}

}  // namespace

// ---------------------------------------------------------------------------
// Graph markers
// ---------------------------------------------------------------------------

visualization_msgs::msg::MarkerArray buildGraphMarkers(
    const std::unordered_map<uint64_t, MapNode>& nodes,
    const std::vector<MapEdge>& edges,
    const std::string& frame_id,
    const rclcpp::Time& stamp) {

    using Marker = visualization_msgs::msg::Marker;
    visualization_msgs::msg::MarkerArray out;

    // -- Node spheres --
    Marker node_static = makeMarker("nodes_static", 0, Marker::SPHERE_LIST, frame_id, stamp);
    Marker node_active = makeMarker("nodes_active", 1, Marker::SPHERE_LIST, frame_id, stamp);

    node_static.scale.x = node_static.scale.y = node_static.scale.z = 0.3;
    node_active.scale.x = node_active.scale.y = node_active.scale.z = 0.3;

    const auto red  = rgba(0.8f, 0.1f, 0.1f);
    const auto blue = rgba(0.1f, 0.4f, 0.9f);

    for (const auto& [id, node] : nodes) {
        const Eigen::Vector3d t = lidar_utils::poseToIsometry(*node.pose).translation();
        geometry_msgs::msg::Point p;
        p.x = t.x(); p.y = t.y(); p.z = t.z();

        if (node.is_static) {
            node_static.points.push_back(p);
            node_static.colors.push_back(red);
        } else {
            node_active.points.push_back(p);
            node_active.colors.push_back(blue);
        }
    }

    if (!node_static.points.empty()) out.markers.push_back(node_static);
    if (!node_active.points.empty()) out.markers.push_back(node_active);

    // -- Node orientation axes (X=red, Y=green, Z=blue), 0.5m long --
    Marker axis_x = makeMarker("node_axes", 0, Marker::LINE_LIST, frame_id, stamp);
    Marker axis_y = makeMarker("node_axes", 1, Marker::LINE_LIST, frame_id, stamp);
    Marker axis_z = makeMarker("node_axes", 2, Marker::LINE_LIST, frame_id, stamp);
    axis_x.scale.x = axis_y.scale.x = axis_z.scale.x = 0.02;

    const auto x_color = rgba(1.0f, 0.0f, 0.0f);
    const auto y_color = rgba(0.0f, 1.0f, 0.0f);
    const auto z_color = rgba(0.0f, 0.0f, 1.0f);

    for (const auto& [id, node] : nodes) {
        const Eigen::Isometry3d T = lidar_utils::poseToIsometry(*node.pose);
        const Eigen::Vector3d o = T.translation();

        geometry_msgs::msg::Point origin;
        origin.x = o.x(); origin.y = o.y(); origin.z = o.z();

        const Eigen::Vector3d ex = o + 0.5 * T.linear().col(0);
        const Eigen::Vector3d ey = o + 0.5 * T.linear().col(1);
        const Eigen::Vector3d ez = o + 0.5 * T.linear().col(2);

        geometry_msgs::msg::Point tip_x, tip_y, tip_z;
        tip_x.x = ex.x(); tip_x.y = ex.y(); tip_x.z = ex.z();
        tip_y.x = ey.x(); tip_y.y = ey.y(); tip_y.z = ey.z();
        tip_z.x = ez.x(); tip_z.y = ez.y(); tip_z.z = ez.z();

        axis_x.points.push_back(origin); axis_x.points.push_back(tip_x);
        axis_y.points.push_back(origin); axis_y.points.push_back(tip_y);
        axis_z.points.push_back(origin); axis_z.points.push_back(tip_z);

        axis_x.colors.push_back(x_color); axis_x.colors.push_back(x_color);
        axis_y.colors.push_back(y_color); axis_y.colors.push_back(y_color);
        axis_z.colors.push_back(z_color); axis_z.colors.push_back(z_color);
    }

    if (!axis_x.points.empty()) out.markers.push_back(axis_x);
    if (!axis_y.points.empty()) out.markers.push_back(axis_y);
    if (!axis_z.points.empty()) out.markers.push_back(axis_z);

    // -- Edge lines, one LINE_LIST marker per edge type --
    Marker edge_odom = makeMarker("edges_odom", 2, Marker::LINE_LIST, frame_id, stamp);
    Marker edge_lc   = makeMarker("edges_lc",   3, Marker::LINE_LIST, frame_id, stamp);

    edge_odom.scale.x = 0.05;
    edge_lc.scale.x   = 0.08;

    const auto white  = rgba(0.9f, 0.9f, 0.9f);
    const auto yellow = rgba(0.9f, 0.9f, 0.1f);

    for (const auto& edge : edges) {
        auto from_it = nodes.find(edge.from_id);
        auto to_it   = nodes.find(edge.to_id);
        if (from_it == nodes.end() || to_it == nodes.end()) continue;

        const Pose6d& fp = *from_it->second.pose;
        const Pose6d& tp = *to_it->second.pose;

        geometry_msgs::msg::Point p_from, p_to;
        p_from.x = fp[kPoseIdxX]; p_from.y = fp[kPoseIdxY]; p_from.z = fp[kPoseIdxZ];
        p_to.x   = tp[kPoseIdxX]; p_to.y   = tp[kPoseIdxY]; p_to.z   = tp[kPoseIdxZ];

        switch (edge.type) {
            case EdgeType::ODOMETRY:
                edge_odom.points.push_back(p_from);
                edge_odom.points.push_back(p_to);
                edge_odom.colors.push_back(white);
                edge_odom.colors.push_back(white);
                break;
            case EdgeType::LOOP_CLOSURE:
                edge_lc.points.push_back(p_from);
                edge_lc.points.push_back(p_to);
                edge_lc.colors.push_back(yellow);
                edge_lc.colors.push_back(yellow);
                break;
        }
    }

    if (!edge_odom.points.empty()) out.markers.push_back(edge_odom);
    if (!edge_lc.points.empty())   out.markers.push_back(edge_lc);

    return out;
}

// ---------------------------------------------------------------------------
// Map point cloud
// ---------------------------------------------------------------------------

void buildNodeColoredMapMarkers(
    visualization_msgs::msg::MarkerArray& msg,
    const std::unordered_map<uint64_t, MapNode>& nodes,
    const std::string& frame_id,
    const rclcpp::Time& stamp)
{
    using Marker = visualization_msgs::msg::Marker;

    // 12-color palette with good visual separation
    static const std::array<std::array<float, 3>, 12> kPalette = {{
        {0.90f, 0.10f, 0.10f},
        {0.10f, 0.55f, 0.90f},
        {0.10f, 0.80f, 0.20f},
        {0.90f, 0.65f, 0.05f},
        {0.65f, 0.10f, 0.80f},
        {0.05f, 0.75f, 0.80f},
        {0.90f, 0.30f, 0.70f},
        {0.50f, 0.80f, 0.10f},
        {0.80f, 0.45f, 0.10f},
        {0.10f, 0.40f, 0.70f},
        {0.80f, 0.80f, 0.10f},
        {0.10f, 0.60f, 0.45f},
    }};

    msg.markers.resize(nodes.size() + 1);

    // Clear stale per-node markers from previous publishes.
    auto& del = msg.markers[0];
    del = makeMarker("map_node_points", 0, Marker::POINTS, frame_id, stamp);
    del.action = Marker::DELETEALL;

    // Sort node IDs so color assignment is stable across calls.
    std::vector<uint64_t> ids;
    ids.reserve(nodes.size());
    for (const auto& [id, node] : nodes) {
        if (node.leaf_map && !node.leaf_map->flat_voxels.empty()) {
            ids.push_back(id);
        }
    }

    std::sort(ids.begin(), ids.end());

    size_t marker_idx = 1;
    for (size_t idx = 0; idx < ids.size(); ++idx) {
        const uint64_t id   = ids[idx];
        const MapNode& node = nodes.at(id);
        const auto& c = kPalette[idx % kPalette.size()];
        auto& marker = msg.markers[marker_idx++];
        marker.ns = "map_node_points";
        marker.id = static_cast<int>(id);
        marker.type = Marker::POINTS;
        marker.header.frame_id = frame_id;
        marker.header.stamp = stamp;
        marker.action = Marker::ADD;

        marker.pose = tf2::toMsg(lidar_utils::poseToIsometry(*node.pose));
        marker.scale.x = 0.05;
        marker.scale.y = 0.05;
        marker.color   = rgba(c[0], c[1], c[2]);

        size_t pt_idx = 0;
        if (marker.points.size() != node.total_points) {
            marker.points.resize(node.total_points);
            for (const auto& voxel : node.leaf_map->flat_voxels) {
                const auto& pts = voxel->second.points;
                if (pts.empty()) continue;
                for (size_t i = 0; i < pts.size(); ++i) {
                    if (pt_idx >= marker.points.size()) {
                        break;
                    }
                    auto& point = marker.points[pt_idx];
                    point.x = pts[i][0];
                    point.y = pts[i][1];
                    point.z = pts[i][2];
                    pt_idx++;
                }
            }
        }
    }

    msg.markers.resize(marker_idx);
    return;
}

sensor_msgs::msg::PointCloud2 buildMapCloud(
    const std::unordered_map<uint64_t, MapNode>& nodes,
    const std::string& frame_id,
    const rclcpp::Time& stamp,
    double voxel_size)
{
    auto merged = std::make_shared<small_gicp::PointCloud>();

    for (const auto& [id, node] : nodes) {
        if (!node.leaf_map || node.leaf_map->flat_voxels.empty()) continue;

        const Eigen::Matrix4d T = lidar_utils::poseToIsometry(*node.pose).matrix();

        for (const auto& voxel : node.leaf_map->flat_voxels) {
            const auto& pts = voxel->second.points;
            if (pts.empty()) continue;
            const size_t offset = merged->size();
            merged->resize(offset + pts.size());
            for (size_t i = 0; i < pts.size(); ++i) {
                merged->point(offset + i) = T * pts[i];
            }
        }
    }

    if (voxel_size > 0.0) {
        merged = small_gicp::voxelgrid_sampling(*merged, voxel_size);
    }

    return small_gicp::to_ros_msg(*merged, frame_id, stamp);
}

// ---------------------------------------------------------------------------
// BEV visualization
// ---------------------------------------------------------------------------

sensor_msgs::msg::Image buildBevMapImage(
    const BevImage& bev,
    const std::string& frame_id,
    const rclcpp::Time& stamp)
{
    double min_val, max_val;
    cv::minMaxLoc(bev.image, &min_val, &max_val);
    cv::Mat display;
    if (max_val > 0.0) {
        bev.image.convertTo(display, CV_8UC1, 255.0 / max_val);
    } else {
        display = cv::Mat::zeros(bev.image.size(), CV_8UC1);
    }

    sensor_msgs::msg::Image msg;
    msg.header.stamp    = stamp;
    msg.header.frame_id = frame_id;
    msg.height          = static_cast<uint32_t>(display.rows);
    msg.width           = static_cast<uint32_t>(display.cols);
    msg.encoding        = "mono8";
    msg.is_bigendian    = false;
    msg.step            = static_cast<uint32_t>(display.cols);
    msg.data.assign(display.datastart, display.dataend);
    return msg;
}

sensor_msgs::msg::Image buildBevNccHeatmapImage(
    const cv::Mat& heatmap,
    const std::string& frame_id,
    const rclcpp::Time& stamp)
{
    sensor_msgs::msg::Image msg;
    msg.header.stamp    = stamp;
    msg.header.frame_id = frame_id;
    msg.height          = static_cast<uint32_t>(heatmap.rows);
    msg.width           = static_cast<uint32_t>(heatmap.cols);
    msg.encoding        = "32FC1";
    msg.is_bigendian    = false;
    msg.step            = static_cast<uint32_t>(heatmap.cols * sizeof(float));
    const auto* begin = reinterpret_cast<const uint8_t*>(heatmap.datastart);
    const auto* end   = reinterpret_cast<const uint8_t*>(heatmap.dataend);
    msg.data.assign(begin, end);
    return msg;
}

visualization_msgs::msg::MarkerArray buildBevCandidateMarkers(
    const std::vector<BevMatchResult>& matches,
    const std::string& frame_id,
    const rclcpp::Time& stamp)
{
    using Marker = visualization_msgs::msg::Marker;
    visualization_msgs::msg::MarkerArray ma;

    Marker del;
    del.header.stamp    = stamp;
    del.header.frame_id = frame_id;
    del.action          = Marker::DELETEALL;
    ma.markers.push_back(del);

    for (size_t i = 0; i < matches.size(); ++i) {
        const auto& m = matches[i];
        Marker mk = makeMarker("bev_candidates", static_cast<int>(i),
                               Marker::SPHERE, frame_id, stamp);
        mk.pose.position.x = static_cast<double>(m.x);
        mk.pose.position.y = static_cast<double>(m.y);
        mk.pose.position.z = 0.5;
        // Half-angle encoding for yaw-only quaternion.
        const double h = static_cast<double>(m.theta) * 0.5;
        mk.pose.orientation.z = std::sin(h);
        mk.pose.orientation.w = std::cos(h);
        mk.scale.x = mk.scale.y = mk.scale.z = 0.5;
        // Lerp red -> green by NCC score.
        const float s = std::clamp(m.score, 0.0f, 1.0f);
        mk.color.r = 1.0f - s;
        mk.color.g = s;
        mk.color.b = 0.0f;
        mk.color.a = 0.8f;
        ma.markers.push_back(mk);
    }
    return ma;
}

}  // namespace visualization
}  // namespace gicp_slam
