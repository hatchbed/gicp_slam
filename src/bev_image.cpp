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

#include <gicp_slam/bev_image.h>

#include <algorithm>
#include <cmath>
#include <limits>

#include <Eigen/Geometry>
#include <opencv2/imgproc.hpp>

#include <gicp_slam/lidar_utils.h>
#include <hatchbed_common/logging.h>

namespace gicp_slam {

BevImage buildAggregateBevImage(
    const std::vector<const MapNode*>& loaded_nodes,
    const BevParams& params,
    int num_threads)
{
    if (loaded_nodes.empty()) {
        return {};
    }

    // Gather map-frame poses and compute spatial bounds from node positions.
    // We include extra margin (map_padding + query_radius) so the query can
    // slide to the edge of the last node's coverage without going out of bounds.
    std::vector<Eigen::Isometry3d> poses;
    poses.reserve(loaded_nodes.size());

    double min_x = std::numeric_limits<double>::max();
    double max_x = std::numeric_limits<double>::lowest();
    double min_y = std::numeric_limits<double>::max();
    double max_y = std::numeric_limits<double>::lowest();

    for (const auto* node : loaded_nodes) {
        Eigen::Isometry3d T = lidar_utils::poseToIsometry(*node->pose);
        poses.push_back(T);
        min_x = std::min(min_x, T.translation().x());
        max_x = std::max(max_x, T.translation().x());
        min_y = std::min(min_y, T.translation().y());
        max_y = std::max(max_y, T.translation().y());
    }

    // Expand bounds so query slides without leaving the image.
    double margin = params.map_padding + params.query_radius;
    min_x -= margin;
    max_x += margin;
    min_y -= margin;
    max_y += margin;

    int width  = static_cast<int>(std::ceil((max_x - min_x) / params.resolution)) + 1;
    int height = static_cast<int>(std::ceil((max_y - min_y) / params.resolution)) + 1;

    BevImage result;
    result.origin_x   = min_x;
    result.origin_y   = min_y;
    result.resolution = params.resolution;
    result.image      = cv::Mat(height, width, CV_32FC1, cv::Scalar(0.0f));

    // Project each loaded node's points into map frame and rasterize.
    for (size_t idx = 0; idx < loaded_nodes.size(); ++idx) {
        const auto* node = loaded_nodes[idx];
        if (!node->leaf_map) continue;

        // extractSourceCloud flattens the voxelmap; num_neighbors=1 is the minimum
        // required to avoid a crash but the resulting normals are unused here.
        auto cloud = lidar_utils::extractSourceCloud(*node->leaf_map, 1, num_threads);
        if (!cloud || cloud->empty()) continue;

        const Eigen::Isometry3d& T_map_node = poses[idx];

        for (size_t i = 0; i < cloud->size(); ++i) {
            const Eigen::Vector4d& p_local = cloud->point(i);

            // Filter in node-local frame (approx. base_link at anchor creation)
            // so min_z/max_z are in a frame the user can reason about consistently
            // with the query image filter.
            const double pz_local = p_local(2);
            if (pz_local < params.min_z || pz_local > params.max_z) continue;

            // Project into map frame for (u, v) placement; store map-frame z so
            // all nodes contribute z values in the same global reference frame.
            const Eigen::Vector3d p_map = T_map_node * p_local.head<3>();
            const int u = static_cast<int>((p_map.x() - min_x) / params.resolution);
            const int v = static_cast<int>((p_map.y() - min_y) / params.resolution);

            if (u >= 0 && u < width && v >= 0 && v < height) {
                float& cell = result.image.at<float>(v, u);
                const float pz_map = static_cast<float>(p_map.z());
                if (pz_map > cell) cell = pz_map;
            }
        }
    }

    return result;
}

cv::Mat buildQueryBevImage(
    const small_gicp::PointCloud& cloud,
    const BevParams& params)
{
    int side = static_cast<int>(2.0 * params.query_radius / params.resolution) + 1;
    if (side % 2 == 0) side++;  // ensure odd side so the center pixel is exact

    const float cx = static_cast<float>(side / 2);
    const float cy = static_cast<float>(side / 2);
    const float inv_res = static_cast<float>(1.0 / params.resolution);

    cv::Mat img(side, side, CV_32FC1, cv::Scalar(0.0f));

    for (size_t i = 0; i < cloud.size(); ++i) {
        const Eigen::Vector4d& p = cloud.point(i);
        const double pz = p(2);
        if (pz < params.min_z || pz > params.max_z) continue;
        int u = static_cast<int>(cx + static_cast<float>(p(0)) * inv_res);
        int v = static_cast<int>(cy + static_cast<float>(p(1)) * inv_res);
        if (u >= 0 && u < side && v >= 0 && v < side) {
            float& cell = img.at<float>(v, u);
            if (pz > cell) cell = static_cast<float>(pz);
        }
    }

    return img;
}

// Rotate a point cloud around the Z axis (in-place copy).
static small_gicp::PointCloud::Ptr rotateCloudZ(
    const small_gicp::PointCloud& cloud, double angle_rad)
{
    const double c = std::cos(angle_rad);
    const double s = std::sin(angle_rad);
    auto out = std::make_shared<small_gicp::PointCloud>();
    out->resize(cloud.size());
    for (size_t i = 0; i < cloud.size(); ++i) {
        const Eigen::Vector4d p = cloud.point(i);
        out->point(i) = Eigen::Vector4d(c * p(0) - s * p(1), s * p(0) + c * p(1), p(2), p(3));
    }
    return out;
}

// Shared implementation for both matchBevTemplates and matchBevTemplatesDebug.
static BevMatchDebug bevMatchImpl(
    const BevImage& map_bev,
    const cv::Mat& query_image,
    const BevParams& params,
    bool capture_heatmap)
{
    BevMatchDebug result;

    if (map_bev.image.empty() || query_image.empty()) return result;

    if (query_image.cols >= map_bev.image.cols || query_image.rows >= map_bev.image.rows) {
        HB_WARN("bev", "Query image ({}x{}) is not smaller than map image ({}x{}); "
                "skipping NCC search.",
                query_image.cols, query_image.rows,
                map_bev.image.cols, map_bev.image.rows);
        return result;
    }

    const float query_w = static_cast<float>(query_image.cols);
    const float query_h = static_cast<float>(query_image.rows);
    const cv::Point2f center(query_w * 0.5f, query_h * 0.5f);
    const float res = static_cast<float>(map_bev.resolution);
    const int n_angles = std::max(1, static_cast<int>(std::round(360.0 / params.rotation_step)));

    result.matches.reserve(n_angles);
    float best_score = -std::numeric_limits<float>::max();

    for (int k = 0; k < n_angles; ++k) {
        const double theta_rad = k * params.rotation_step * M_PI / 180.0;
        const float  theta_deg = static_cast<float>(k * params.rotation_step);

        // To apply a CCW rotation by theta_rad (positive ROS yaw) in map-frame
        // (u, v) coordinates (u = east, v = north), use angle = -theta_deg.
        // OpenCV's getRotationMatrix2D applies (u', v') = (cos a * u + sin a * v,
        // -sin a * u + cos a * v), which in a v-north system is the transpose of
        // the standard CCW rotation -- i.e., it rotates by -a, not +a.
        cv::Mat rot_mat = cv::getRotationMatrix2D(center, -theta_deg, 1.0);
        cv::Mat rotated;
        cv::warpAffine(query_image, rotated, rot_mat, query_image.size(),
                       cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0.0f));

        cv::Mat match_result;
        cv::matchTemplate(map_bev.image, rotated, match_result, cv::TM_CCOEFF_NORMED);

        double min_val, max_val;
        cv::Point min_loc, max_loc;
        cv::minMaxLoc(match_result, &min_val, &max_val, &min_loc, &max_loc);

        if (max_val < params.ncc_reject_threshold) continue;

        // max_loc is the top-left corner of the placed template in the map image.
        // The query center (= estimated live node position) is at max_loc + half size.
        float x = static_cast<float>(map_bev.origin_x) + (max_loc.x + query_w * 0.5f) * res;
        float y = static_cast<float>(map_bev.origin_y) + (max_loc.y + query_h * 0.5f) * res;
        result.matches.push_back({static_cast<float>(max_val), x, y,
                                   static_cast<float>(theta_rad)});

        if (capture_heatmap && max_val > best_score) {
            best_score = static_cast<float>(max_val);
            result.best_ncc_heatmap   = match_result.clone();
            result.best_ncc_theta_rad = static_cast<float>(theta_rad);
        }
    }

    std::sort(result.matches.begin(), result.matches.end(),
              [](const BevMatchResult& a, const BevMatchResult& b) {
                  return a.score > b.score;
              });

    return result;
}

std::vector<BevMatchResult> matchBevTemplates(
    const BevImage& map_bev,
    const cv::Mat& query_image,
    const BevParams& params)
{
    return bevMatchImpl(map_bev, query_image, params, false).matches;
}

BevMatchDebug matchBevTemplatesDebug(
    const BevImage& map_bev,
    const cv::Mat& query_image,
    const BevParams& params)
{
    return bevMatchImpl(map_bev, query_image, params, true);
}

void evaluateBevLocalization(
    const std::vector<const MapNode*>& loaded_nodes,
    const BevImage& aggregate_bev,
    const BevParams& params,
    int num_threads)
{
    if (loaded_nodes.empty() || aggregate_bev.image.empty()) {
        return;
    }

    const int n_offsets = std::max(1, static_cast<int>(params.rotation_step));
    HB_INFO("bev_eval",
            "Starting BEV localization self-evaluation over {} loaded nodes; "
            "testing sub-step offsets {{0..{}}} deg (rotation_step={:.1f} deg).",
            loaded_nodes.size(), n_offsets - 1, params.rotation_step);

    // Per-offset accumulators: [offset_deg] -> {pos_err_sum, rot_err_deg_sum, ncc_sum,
    //                                           distinct_sum, top1_correct, total}
    struct Acc { double pos_err = 0; double rot_err = 0; double ncc = 0;
                 double distinct = 0; int correct = 0; int total = 0; };
    std::vector<Acc> accs(static_cast<size_t>(n_offsets));

    const double correct_pos_thresh = 1.0;  // [m] position within this = correct

    const int n_nodes = static_cast<int>(loaded_nodes.size());
    int node_idx = 0;
    for (const auto* node : loaded_nodes) {
        ++node_idx;
        HB_INFO("bev_eval", "[{}/{}] node {} ...", node_idx, n_nodes, node->id);

        if (!node->leaf_map) {
            HB_INFO("bev_eval", "[{}/{}] node {}: no cloud, skipping.",
                    node_idx, n_nodes, node->id);
            continue;
        }

        auto cloud = lidar_utils::extractSourceCloud(*node->leaf_map, 1, num_threads);
        if (!cloud || cloud->empty()) {
            HB_INFO("bev_eval", "[{}/{}] node {}: empty cloud, skipping.",
                    node_idx, n_nodes, node->id);
            continue;
        }

        const Eigen::Isometry3d T_map_node = lidar_utils::poseToIsometry(*node->pose);
        const double node_x   = T_map_node.translation().x();
        const double node_y   = T_map_node.translation().y();
        // Yaw of node-local frame in map frame.
        const double node_yaw = std::atan2(T_map_node.linear()(1, 0),
                                           T_map_node.linear()(0, 0));

        // Per-node results collected before printing.
        struct OffsetResult {
            double pos_err = 0; double rot_err = 0; double ncc = 0;
            double distinct = 0; bool correct = false; bool empty = true;
        };
        std::vector<OffsetResult> node_results(static_cast<size_t>(n_offsets));

        // For hotspot analysis: capture the NCC heatmap at offset=0.
        cv::Mat hotspot_heatmap;
        float   hotspot_peak = 0.0f;

        for (int d = 0; d < n_offsets; ++d) {
            const double delta_rad = d * M_PI / 180.0;
            const double gt_theta  = node_yaw + delta_rad;

            auto rotated = rotateCloudZ(*cloud, -delta_rad);
            cv::Mat query_img = buildQueryBevImage(*rotated, params);

            std::vector<BevMatchResult> matches;
            if (d == 0) {
                auto dbg = matchBevTemplatesDebug(aggregate_bev, query_img, params);
                matches = std::move(dbg.matches);
                hotspot_heatmap = std::move(dbg.best_ncc_heatmap);
                hotspot_peak = matches.empty() ? 0.0f : matches[0].score;
            } else {
                matches = matchBevTemplates(aggregate_bev, query_img, params);
            }

            Acc& acc = accs[static_cast<size_t>(d)];
            OffsetResult& nr = node_results[static_cast<size_t>(d)];
            acc.total++;

            if (matches.empty()) continue;

            const auto& top = matches[0];
            const double pos_err = std::hypot(static_cast<double>(top.x) - node_x,
                                              static_cast<double>(top.y) - node_y);
            double rot_diff = static_cast<double>(top.theta) - gt_theta;
            while (rot_diff >  M_PI) rot_diff -= 2.0 * M_PI;
            while (rot_diff < -M_PI) rot_diff += 2.0 * M_PI;
            const double rot_err_deg = std::abs(rot_diff) * 180.0 / M_PI;
            const float  distinct = matches.size() > 1
                                    ? top.score - matches[1].score : top.score;

            nr.pos_err  = pos_err;
            nr.rot_err  = rot_err_deg;
            nr.ncc      = static_cast<double>(top.score);
            nr.distinct = static_cast<double>(distinct);
            nr.correct  = pos_err < correct_pos_thresh;
            nr.empty    = false;

            acc.pos_err  += pos_err;
            acc.rot_err  += rot_err_deg;
            acc.ncc      += static_cast<double>(top.score);
            acc.distinct += static_cast<double>(distinct);
            if (nr.correct) acc.correct++;
        }

        // Per-node offset table.
        for (int d = 0; d < n_offsets; ++d) {
            const OffsetResult& nr = node_results[static_cast<size_t>(d)];
            if (nr.empty) {
                HB_INFO("bev_eval", "  offset {:2d} deg: no match", d);
            } else {
                HB_INFO("bev_eval",
                        "  offset {:2d} deg: pos={:.2f}m  rot={:.1f}deg  "
                        "ncc={:.3f}  distinct={:.3f}  {}",
                        d, nr.pos_err, nr.rot_err, nr.ncc, nr.distinct,
                        nr.correct ? "ok" : "MISS");
            }
        }

        // Hotspot analysis from the offset=0 NCC heatmap.
        // Metric: gap between the first (global) peak and the best competing peak
        // found after masking a 2m-radius exclusion zone around the first peak.
        // This measures whether there is a distinct second-best spatial hypothesis.
        if (!hotspot_heatmap.empty() && hotspot_peak > 0.0f) {
            // Count pixels within 10% of the peak (blob size indicator).
            cv::Mat blob_mask;
            cv::threshold(hotspot_heatmap, blob_mask,
                          static_cast<double>(hotspot_peak) * 0.90, 1.0,
                          cv::THRESH_BINARY);
            const int hot_px = cv::countNonZero(blob_mask);

            // Find the first peak location, then blank a 2m exclusion radius.
            double first_val;
            cv::Point first_loc;
            cv::minMaxLoc(hotspot_heatmap, nullptr, &first_val, nullptr, &first_loc);

            const int excl_r = static_cast<int>(std::ceil(2.0 / params.resolution));
            cv::Mat masked = hotspot_heatmap.clone();
            cv::circle(masked, first_loc, excl_r, cv::Scalar(-2.0f), cv::FILLED);

            double second_val;
            cv::minMaxLoc(masked, nullptr, &second_val);
            const float spatial_gap =
                hotspot_peak - static_cast<float>(second_val);

            const char* clarity;
            if      (spatial_gap >= 0.15f && hot_px <= 10)  clarity = "CLEAR";
            else if (spatial_gap >= 0.05f && hot_px <= 50)  clarity = "MODERATE";
            else                                             clarity = "AMBIGUOUS";

            HB_INFO("bev_eval",
                    "  hotspot: peak={:.3f}  second={:.3f}  gap={:.3f}  "
                    "hot_px={}  -> {}",
                    hotspot_peak, static_cast<float>(second_val),
                    spatial_gap, hot_px, clarity);
        }
    }

    for (int d = 0; d < n_offsets; ++d) {
        const Acc& acc = accs[static_cast<size_t>(d)];
        if (acc.total == 0) continue;
        const double n = static_cast<double>(acc.total);
        HB_INFO("bev_eval",
                "  offset {:2d} deg: pos_err={:.2f}m  rot_err={:.1f}deg  "
                "ncc={:.3f}  distinct={:.3f}  top1_correct={}/{}",
                d,
                acc.pos_err  / n,
                acc.rot_err  / n,
                acc.ncc      / n,
                acc.distinct / n,
                acc.correct, acc.total);
    }

    // Highlight worst-case offset for a quick summary.
    const Acc& worst = accs[static_cast<size_t>(n_offsets - 1)];
    if (worst.total > 0) {
        const double n = static_cast<double>(worst.total);
        HB_INFO("bev_eval",
                "Worst-case offset ({} deg): avg pos error {:.2f}m, "
                "{}/{} top-1 within {:.1f}m.",
                n_offsets - 1, worst.pos_err / n, worst.correct, worst.total,
                correct_pos_thresh);
    }
}

}  // namespace gicp_slam
