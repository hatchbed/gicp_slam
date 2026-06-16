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
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <string>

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
    int top_m,
    int num_threads)
{
    if (loaded_nodes.empty() || aggregate_bev.image.empty()) {
        return;
    }

    const double correct_pos_thresh = 1.0;  // [m]

    // Extract node clouds and ground-truth poses once; both sweep phases reuse them.
    struct NodeData {
        uint64_t                    id;
        double                      true_x;
        double                      true_y;
        double                      true_yaw;
        small_gicp::PointCloud::Ptr cloud;
    };
    std::vector<NodeData> nodes;
    nodes.reserve(loaded_nodes.size());
    for (const auto* node : loaded_nodes) {
        if (!node->leaf_map) continue;
        auto cloud = lidar_utils::extractSourceCloud(*node->leaf_map, 1, num_threads);
        if (!cloud || cloud->empty()) continue;
        const Eigen::Isometry3d T = lidar_utils::poseToIsometry(*node->pose);
        nodes.push_back({node->id,
                         T.translation().x(), T.translation().y(),
                         std::atan2(T.linear()(1, 0), T.linear()(0, 0)),
                         std::move(cloud)});
    }

    if (nodes.empty()) {
        HB_WARN("bev_eval", "No usable loaded nodes for BEV self-evaluation.");
        return;
    }

    const int n_nodes   = static_cast<int>(nodes.size());
    const int n_offsets = std::max(1, static_cast<int>(params.rotation_step));

    // -------------------------------------------------------------------------
    // Phase 1: within-step offset sweep at configured parameters.
    // Tests top-1 accuracy as within-step yaw quantization error varies from
    // 0 to (rotation_step - 1) degrees.
    // -------------------------------------------------------------------------
    HB_INFO("bev_eval",
            "Phase 1: within-step offset sweep ({} nodes, rotation_step={:.1f} deg, "
            "offsets 0..{} deg).",
            n_nodes, params.rotation_step, n_offsets - 1);

    struct Acc {
        double pos_err = 0; double rot_err = 0; double ncc = 0;
        double distinct = 0; int correct = 0; int total = 0;
    };
    std::vector<Acc> accs(static_cast<size_t>(n_offsets));

    for (int ni = 0; ni < n_nodes; ++ni) {
        const NodeData& nd = nodes[static_cast<size_t>(ni)];
        HB_INFO("bev_eval", "[{}/{}] node {} ...", ni + 1, n_nodes, nd.id);

        struct OffsetResult {
            double pos_err = 0; double rot_err = 0; double ncc = 0;
            double distinct = 0; bool correct = false; bool empty = true;
        };
        std::vector<OffsetResult> nr(static_cast<size_t>(n_offsets));

        cv::Mat hotspot_heatmap;
        float   hotspot_peak = 0.0f;

        for (int d = 0; d < n_offsets; ++d) {
            const double delta_rad = d * M_PI / 180.0;
            const double gt_theta  = nd.true_yaw + delta_rad;
            auto rotated   = rotateCloudZ(*nd.cloud, -delta_rad);
            cv::Mat qimg   = buildQueryBevImage(*rotated, params);

            std::vector<BevMatchResult> matches;
            if (d == 0) {
                auto dbg        = matchBevTemplatesDebug(aggregate_bev, qimg, params);
                matches         = std::move(dbg.matches);
                hotspot_heatmap = std::move(dbg.best_ncc_heatmap);
                hotspot_peak    = matches.empty() ? 0.0f : matches[0].score;
            } else {
                matches = matchBevTemplates(aggregate_bev, qimg, params);
            }

            Acc& acc = accs[static_cast<size_t>(d)];
            acc.total++;
            if (matches.empty()) continue;

            const auto&  top     = matches[0];
            const double pos_err = std::hypot(
                static_cast<double>(top.x) - nd.true_x,
                static_cast<double>(top.y) - nd.true_y);
            double rot_diff = static_cast<double>(top.theta) - gt_theta;
            while (rot_diff >  M_PI) rot_diff -= 2.0 * M_PI;
            while (rot_diff < -M_PI) rot_diff += 2.0 * M_PI;
            const double rot_err_deg = std::abs(rot_diff) * 180.0 / M_PI;
            const float  distinct    = matches.size() > 1
                                       ? top.score - matches[1].score : top.score;

            OffsetResult& r = nr[static_cast<size_t>(d)];
            r = {pos_err, rot_err_deg, static_cast<double>(top.score),
                 static_cast<double>(distinct), pos_err < correct_pos_thresh, false};

            acc.pos_err  += pos_err;
            acc.rot_err  += rot_err_deg;
            acc.ncc      += static_cast<double>(top.score);
            acc.distinct += static_cast<double>(distinct);
            if (r.correct) acc.correct++;
        }

        for (int d = 0; d < n_offsets; ++d) {
            const OffsetResult& r = nr[static_cast<size_t>(d)];
            if (r.empty) {
                HB_INFO("bev_eval", "  offset {:2d} deg: no match", d);
            } else {
                HB_INFO("bev_eval",
                        "  offset {:2d} deg: pos={:.2f}m  rot={:.1f}deg  "
                        "ncc={:.3f}  distinct={:.3f}  {}",
                        d, r.pos_err, r.rot_err, r.ncc, r.distinct,
                        r.correct ? "ok" : "MISS");
            }
        }

        // Hotspot analysis from the offset=0 NCC heatmap.
        if (!hotspot_heatmap.empty() && hotspot_peak > 0.0f) {
            cv::Mat blob_mask;
            cv::threshold(hotspot_heatmap, blob_mask,
                          static_cast<double>(hotspot_peak) * 0.90, 1.0,
                          cv::THRESH_BINARY);
            const int hot_px = cv::countNonZero(blob_mask);

            double    first_val;
            cv::Point first_loc;
            cv::minMaxLoc(hotspot_heatmap, nullptr, &first_val, nullptr, &first_loc);

            const int excl_r = static_cast<int>(std::ceil(2.0 / params.resolution));
            cv::Mat   masked = hotspot_heatmap.clone();
            cv::circle(masked, first_loc, excl_r, cv::Scalar(-2.0f), cv::FILLED);

            double second_val;
            cv::minMaxLoc(masked, nullptr, &second_val);
            const float spatial_gap = hotspot_peak - static_cast<float>(second_val);

            const char* clarity =
                (spatial_gap >= 0.15f && hot_px <= 10)  ? "CLEAR"    :
                (spatial_gap >= 0.05f && hot_px <= 50)  ? "MODERATE" : "AMBIGUOUS";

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
                d, acc.pos_err/n, acc.rot_err/n, acc.ncc/n, acc.distinct/n,
                acc.correct, acc.total);
    }
    const Acc& worst = accs[static_cast<size_t>(n_offsets - 1)];
    if (worst.total > 0) {
        const double n = static_cast<double>(worst.total);
        HB_INFO("bev_eval",
                "Worst-case offset ({} deg): avg pos error {:.2f}m, "
                "{}/{} top-1 within {:.1f}m.",
                n_offsets - 1, worst.pos_err / n, worst.correct, worst.total,
                correct_pos_thresh);
    }
    HB_INFO("bev_eval", "Phase 1 complete.");

    // -------------------------------------------------------------------------
    // Phase 2: parameter grid sweep over (rotation_step x resolution).
    // Finds the cheapest combination that achieves 100% top-M accuracy and
    // recommends one step finer on each axis as a conservative margin.
    // Outer loop: resolution (each unique value rebuilds the aggregate BEV).
    // Inner loop: rotation_step (uses the already-built aggregate for that resolution).
    // -------------------------------------------------------------------------
    // Candidate lists: configured value is always index 0; preset values strictly
    // coarser (cheaper) than the configured value are appended in order.
    const std::vector<double> preset_steps = {5.0, 10.0, 15.0, 20.0, 30.0};
    const std::vector<double> preset_res   = {0.05, 0.10, 0.15, 0.20, 0.25};

    std::vector<double> step_cands, res_cands;
    step_cands.push_back(params.rotation_step);
    for (double s : preset_steps) {
        if (s > params.rotation_step + 0.01) step_cands.push_back(s);
    }
    res_cands.push_back(params.resolution);
    for (double r : preset_res) {
        if (r > params.resolution + 0.001) res_cands.push_back(r);
    }

    HB_INFO("bev_eval",
            "Phase 2: parameter grid sweep ({} nodes, top-{}, correct<={:.1f}m): "
            "{} step x {} resolution combinations.",
            n_nodes, top_m, correct_pos_thresh,
            step_cands.size(), res_cands.size());

    struct CombResult {
        double step_deg;
        double res_m;
        int    correct;
        int    total;
        double mean_ms;  // mean NCC wall time per node [ms]
    };
    std::vector<CombResult> grid;
    grid.reserve(step_cands.size() * res_cands.size());

    for (double res : res_cands) {
        BevParams rp  = params;
        rp.resolution = res;

        // Reuse the pre-built aggregate when the resolution matches; rebuild otherwise.
        const BevImage* agg_ptr = nullptr;
        BevImage        agg_local;
        if (std::abs(res - params.resolution) < 1e-6) {
            HB_INFO("bev_eval", "  res={:.3f} m/px: reusing pre-built aggregate BEV "
                    "({}x{} px).", res,
                    aggregate_bev.image.cols, aggregate_bev.image.rows);
            agg_ptr = &aggregate_bev;
        } else {
            HB_INFO("bev_eval", "  res={:.3f} m/px: building aggregate BEV ...", res);
            agg_local = buildAggregateBevImage(loaded_nodes, rp, num_threads);
            if (agg_local.image.empty()) continue;
            agg_ptr = &agg_local;
            HB_INFO("bev_eval", "  res={:.3f} m/px: aggregate BEV ready ({}x{} px).",
                    res, agg_local.image.cols, agg_local.image.rows);
        }

        for (double step : step_cands) {
            BevParams cp     = params;
            cp.resolution    = res;
            cp.rotation_step = step;

            const int this_angles =
                std::max(1, static_cast<int>(std::round(360.0 / step)));
            HB_INFO("bev_eval",
                    "  [step={:.1f}deg, res={:.3f}m/px] testing {} nodes "
                    "({} angles) ...",
                    step, res, n_nodes, this_angles);

            int    correct  = 0;
            int    total    = 0;
            double total_ms = 0.0;

            for (const auto& nd : nodes) {
                cv::Mat    query = buildQueryBevImage(*nd.cloud, cp);
                const auto t0   = std::chrono::steady_clock::now();
                auto       matches = matchBevTemplates(*agg_ptr, query, cp);
                const auto t1   = std::chrono::steady_clock::now();
                total_ms +=
                    std::chrono::duration<double, std::milli>(t1 - t0).count();
                ++total;

                const int m = std::min(top_m, static_cast<int>(matches.size()));
                for (int i = 0; i < m; ++i) {
                    if (std::hypot(
                            static_cast<double>(matches[i].x) - nd.true_x,
                            static_cast<double>(matches[i].y) - nd.true_y)
                            < correct_pos_thresh) {
                        ++correct;
                        break;
                    }
                }
            }

            const double mean_ms = total > 0 ? total_ms / total : 0.0;
            HB_INFO("bev_eval",
                    "  [step={:.1f}deg, res={:.3f}m/px] {}/{} correct "
                    "@ {:.2f}ms/node{}",
                    step, res, correct, total, mean_ms,
                    correct == total ? "" : "  <-- MISS");

            grid.push_back({step, res, correct, total, mean_ms});
        }
        HB_INFO("bev_eval", "  res={:.3f} m/px done.", res);
    }

    // Print table: rows = resolution candidates, columns = step candidates.
    // Cell format: "pct%@ms" in a 14-char fixed-width field.
    {
        char buf[24];

        // Header
        std::string header = "            |";
        for (double s : step_cands) {
            snprintf(buf, sizeof(buf), " %5.1f deg   |", s);
            header += buf;
        }
        HB_INFO("bev_eval", "{}", header);
        HB_INFO("bev_eval", "{}", std::string(header.size(), '-'));

        // Data rows
        for (double res : res_cands) {
            std::string row;
            snprintf(buf, sizeof(buf), " %6.3f m/px |", res);
            row += buf;
            for (double step : step_cands) {
                const CombResult* cr = nullptr;
                for (const auto& g : grid) {
                    if (std::abs(g.step_deg - step) < 0.01 &&
                        std::abs(g.res_m   - res)   < 0.001) {
                        cr = &g; break;
                    }
                }
                if (!cr || cr->total == 0) {
                    row += "    n/a     |";
                } else {
                    const int pct = cr->correct * 100 / cr->total;
                    snprintf(buf, sizeof(buf), " %3d%%@%5.1fms |", pct, cr->mean_ms);
                    row += buf;
                }
            }
            HB_INFO("bev_eval", "{}", row);
        }
    }

    // Gather reliable combinations (100% top-M correct) and sort by empirical time.
    std::vector<const CombResult*> reliable;
    for (const auto& g : grid) {
        if (g.total > 0 && g.correct == g.total) reliable.push_back(&g);
    }

    if (reliable.empty()) {
        HB_WARN("bev_eval",
                "No parameter combination achieved 100%% top-{} accuracy. "
                "Consider increasing bev_query_radius or adjusting z-filter limits.",
                top_m);
        return;
    }

    std::sort(reliable.begin(), reliable.end(),
              [](const CombResult* a, const CombResult* b) {
                  return a->mean_ms < b->mean_ms;
              });

    // Log all reliable combinations for reference.
    std::string rel_list;
    for (const auto* r : reliable) {
        char buf[48];
        snprintf(buf, sizeof(buf), " (%.1fdeg, %.3fm/px @ %.1fms)",
                 r->step_deg, r->res_m, r->mean_ms);
        rel_list += buf;
    }
    HB_INFO("bev_eval", "Reliable (100%%) combinations:{}", rel_list);

    const CombResult* cheapest = reliable.front();
    HB_INFO("bev_eval",
            "Cheapest reliable: step={:.1f} deg, res={:.3f} m/px @ {:.2f}ms/node",
            cheapest->step_deg, cheapest->res_m, cheapest->mean_ms);

    // Conservative recommendation: step one candidate finer on each axis from
    // the cheapest reliable combination.  The finer direction is toward index 0
    // in each candidate list (index 0 = configured value = finest tested).
    double rec_step = cheapest->step_deg;
    double rec_res  = cheapest->res_m;
    for (size_t i = 1; i < step_cands.size(); ++i) {
        if (std::abs(step_cands[i] - cheapest->step_deg) < 0.01) {
            rec_step = step_cands[i - 1]; break;
        }
    }
    for (size_t i = 1; i < res_cands.size(); ++i) {
        if (std::abs(res_cands[i] - cheapest->res_m) < 0.001) {
            rec_res = res_cands[i - 1]; break;
        }
    }

    // Look up empirical time for the recommended and baseline combinations.
    double rec_ms      = 0.0;
    double baseline_ms = 0.0;
    for (const auto& g : grid) {
        if (std::abs(g.step_deg - params.rotation_step) < 0.01 &&
            std::abs(g.res_m   - params.resolution)     < 0.001) {
            baseline_ms = g.mean_ms;
        }
        if (std::abs(g.step_deg - rec_step) < 0.01 &&
            std::abs(g.res_m   - rec_res)   < 0.001) {
            rec_ms = g.mean_ms;
        }
    }

    const bool step_unchanged = std::abs(rec_step - params.rotation_step) < 0.01;
    const bool res_unchanged  = std::abs(rec_res  - params.resolution)    < 0.001;

    if (step_unchanged && res_unchanged) {
        HB_INFO("bev_eval",
                "Recommendation: current configuration ({:.1f} deg, {:.3f} m/px) "
                "is at the reliability limit; no cheaper reliable setting found.",
                params.rotation_step, params.resolution);
    } else {
        HB_INFO("bev_eval",
                "Recommendation (one step finer on each axis from cheapest reliable):");
        HB_INFO("bev_eval", "  bev_rotation_step_deg: {:.1f}{}",
                rec_step, step_unchanged ? "  (no improvement on this axis)" : "");
        HB_INFO("bev_eval", "  bev_resolution:        {:.3f}{}",
                rec_res,  res_unchanged  ? "  (no improvement on this axis)" : "");
        if (baseline_ms > 0.0 && rec_ms > 0.0) {
            HB_INFO("bev_eval",
                    "  Empirical NCC: {:.2f}ms/node vs {:.2f}ms/node current "
                    "-> {:.1f}x faster",
                    rec_ms, baseline_ms, baseline_ms / rec_ms);
        }
    }
}

void evaluateBevGicpTopM(
    const std::vector<const MapNode*>& loaded_nodes,
    const BevImage& aggregate_bev,
    const BevParams& bev_params,
    const BevGicpEvalSettings& settings,
    int num_threads)
{
    if (loaded_nodes.empty() || aggregate_bev.image.empty()) return;

    const int n_nodes = static_cast<int>(loaded_nodes.size());
    const int max_m   = settings.max_m;

    // Precompute map-frame poses for all loaded nodes.
    std::vector<Eigen::Isometry3d> node_poses;
    node_poses.reserve(static_cast<size_t>(n_nodes));
    for (const auto* node : loaded_nodes) {
        node_poses.push_back(lidar_utils::poseToIsometry(*node->pose));
    }

    small_gicp::RegistrationSetting coarse_setting;
    coarse_setting.type = small_gicp::RegistrationSetting::VGICP;
    coarse_setting.max_correspondence_distance = settings.coarse_corr_dist;
    coarse_setting.max_iterations              = settings.coarse_max_iter;
    coarse_setting.num_threads                 = num_threads;

    small_gicp::RegistrationSetting fine_setting;
    fine_setting.type = small_gicp::RegistrationSetting::VGICP;
    fine_setting.max_correspondence_distance = settings.fine_corr_dist;
    fine_setting.max_iterations              = settings.fine_max_iter;
    fine_setting.num_threads                 = num_threads;

    HB_INFO("bev_eval",
            "Phase 3: GICP top-M sweep ({} nodes, max_m={}, "
            "pos_thresh={:.2f}m, fine_min_inlier={:.0f}%) ...",
            n_nodes, max_m, settings.correct_pos_thresh,
            settings.fine_min_inlier_percent);

    // Per-M cumulative success counts across all nodes.
    std::vector<int> ncc_success(static_cast<size_t>(max_m), 0);
    std::vector<int> gicp_success(static_cast<size_t>(max_m), 0);
    int nodes_tested = 0;

    for (int ni = 0; ni < n_nodes; ++ni) {
        const auto* node_a = loaded_nodes[static_cast<size_t>(ni)];
        if (!node_a->leaf_map) continue;

        const Eigen::Isometry3d& T_map_a = node_poses[static_cast<size_t>(ni)];
        const double true_x = T_map_a.translation().x();
        const double true_y = T_map_a.translation().y();
        const double true_z = T_map_a.translation().z();

        HB_INFO("bev_eval", "[{}/{}] node {} GICP eval ...",
                ni + 1, n_nodes, node_a->id);

        // Extract source cloud with proper KNN so normals are usable by GICP.
        auto source = lidar_utils::extractSourceCloud(
            *node_a->leaf_map, settings.source_knn, num_threads);
        if (!source || source->empty()) {
            HB_WARN("bev_eval", "  node {}: empty source cloud, skipping.", node_a->id);
            continue;
        }

        // NCC against the aggregate BEV (note: includes node_a's own cloud).
        cv::Mat query      = buildQueryBevImage(*source, bev_params);
        auto    candidates = matchBevTemplates(aggregate_bev, query, bev_params);

        const int k = std::min(max_m, static_cast<int>(candidates.size()));
        if (k == 0) {
            HB_WARN("bev_eval", "  node {}: no NCC candidates, skipping.", node_a->id);
            continue;
        }

        ++nodes_tested;

        // First rank (1-indexed) at which NCC / GICP succeeded; max_m+1 = never.
        int ncc_first_rank  = max_m + 1;
        int gicp_first_rank = max_m + 1;

        for (int i = 0; i < k; ++i) {
            const auto&  cand        = candidates[static_cast<size_t>(i)];
            const double ncc_pos_err = std::hypot(
                static_cast<double>(cand.x) - true_x,
                static_cast<double>(cand.y) - true_y);
            const bool ncc_ok = ncc_pos_err < settings.correct_pos_thresh;
            if (ncc_ok && ncc_first_rank > max_m) ncc_first_rank = i + 1;

            // Find the nearest loaded node B != node_a with a valid gicp_map.
            double best_dist = std::numeric_limits<double>::max();
            int    best_bidx = -1;
            for (int bi = 0; bi < n_nodes; ++bi) {
                if (loaded_nodes[static_cast<size_t>(bi)]->id == node_a->id) continue;
                if (!loaded_nodes[static_cast<size_t>(bi)]->gicp_map)         continue;
                const Eigen::Isometry3d& T_b = node_poses[static_cast<size_t>(bi)];
                const double dist = std::hypot(
                    T_b.translation().x() - static_cast<double>(cand.x),
                    T_b.translation().y() - static_cast<double>(cand.y));
                if (dist < best_dist) { best_dist = dist; best_bidx = bi; }
            }

            if (best_bidx < 0 || best_dist > settings.max_target_dist) {
                HB_INFO("bev_eval",
                        "  candidate {}/{}: ncc_err={:.2f}m [{}] "
                        "no valid target within {:.1f}m (nearest={:.1f}m)",
                        i + 1, k, ncc_pos_err, ncc_ok ? "ok" : "MISS",
                        settings.max_target_dist, best_dist);
                continue;
            }

            const auto*              node_b = loaded_nodes[static_cast<size_t>(best_bidx)];
            const Eigen::Isometry3d& T_map_b = node_poses[static_cast<size_t>(best_bidx)];

            // NCC-estimated map pose of A (z taken from A's true z to keep 2D init flat).
            Eigen::Isometry3d T_map_live = Eigen::Isometry3d::Identity();
            T_map_live.translation() = Eigen::Vector3d(
                static_cast<double>(cand.x),
                static_cast<double>(cand.y),
                true_z);
            T_map_live.linear() = Eigen::AngleAxisd(
                static_cast<double>(cand.theta),
                Eigen::Vector3d::UnitZ()).toRotationMatrix();

            // Initial transform in target (B) frame.
            Eigen::Isometry3d T_init = T_map_b.inverse() * T_map_live;

            // Coarse GICP stage.
            Eigen::Isometry3d fine_init_T = T_init;
            if (node_b->coarse_gicp_map) {
                auto coarse_result = lidar_utils::registerClouds(
                    *node_b->coarse_gicp_map, *source, T_init,
                    coarse_setting, settings.coarse_min_inlier_percent);
                if (!coarse_result) {
                    HB_INFO("bev_eval",
                            "  candidate {}/{}: ncc_err={:.2f}m [{}] "
                            "target=node {} (dist={:.1f}m) coarse=FAIL",
                            i + 1, k, ncc_pos_err, ncc_ok ? "ok" : "MISS",
                            node_b->id, best_dist);
                    continue;
                }
                fine_init_T = coarse_result->T_target_source;
            }

            // Fine GICP stage.
            auto fine_result = lidar_utils::registerClouds(
                *node_b->gicp_map, *source, fine_init_T,
                fine_setting, settings.fine_min_inlier_percent);
            if (!fine_result) {
                HB_INFO("bev_eval",
                        "  candidate {}/{}: ncc_err={:.2f}m [{}] "
                        "target=node {} (dist={:.1f}m) coarse=PASS fine=FAIL",
                        i + 1, k, ncc_pos_err, ncc_ok ? "ok" : "MISS",
                        node_b->id, best_dist);
                continue;
            }

            // Map-frame pose of A derived from GICP result.
            const Eigen::Isometry3d T_map_a_result = T_map_b * fine_result->T_target_source;
            const double gicp_pos_err = std::hypot(
                T_map_a_result.translation().x() - true_x,
                T_map_a_result.translation().y() - true_y);
            const bool gicp_ok = gicp_pos_err < settings.correct_pos_thresh;

            HB_INFO("bev_eval",
                    "  candidate {}/{}: ncc_err={:.2f}m [{}] "
                    "target=node {} (dist={:.1f}m) coarse=PASS fine=PASS "
                    "gicp_err={:.2f}m [{}]",
                    i + 1, k, ncc_pos_err, ncc_ok ? "ok" : "MISS",
                    node_b->id, best_dist,
                    gicp_pos_err, gicp_ok ? "ok" : "MISS");

            if (gicp_ok && gicp_first_rank > max_m) gicp_first_rank = i + 1;
        }

        HB_INFO("bev_eval",
                "  node {}: ncc_first_rank={} gicp_first_rank={}",
                node_a->id,
                ncc_first_rank  <= max_m ? ncc_first_rank  : -1,
                gicp_first_rank <= max_m ? gicp_first_rank : -1);

        for (int m = 1; m <= max_m; ++m) {
            if (ncc_first_rank  <= m) ++ncc_success[static_cast<size_t>(m - 1)];
            if (gicp_first_rank <= m) ++gicp_success[static_cast<size_t>(m - 1)];
        }
    }

    // Summary table.
    HB_INFO("bev_eval", "Phase 3 results ({} nodes tested):", nodes_tested);
    HB_INFO("bev_eval", "  M | NCC correct       | GICP success");
    HB_INFO("bev_eval", "  --+-------------------+-------------------");
    for (int m = 1; m <= max_m; ++m) {
        const int nc = ncc_success[static_cast<size_t>(m - 1)];
        const int gc = gicp_success[static_cast<size_t>(m - 1)];
        const int np = nodes_tested > 0 ? nc * 100 / nodes_tested : 0;
        const int gp = nodes_tested > 0 ? gc * 100 / nodes_tested : 0;
        HB_INFO("bev_eval",
                "  {} | {:2d}/{:2d}  ({:3d}%)       | {:2d}/{:2d}  ({:3d}%)",
                m, nc, nodes_tested, np, gc, nodes_tested, gp);
    }

    // Recommend smallest M where GICP success = 100%, plus one margin.
    int min_m_gicp = -1;
    for (int m = 1; m <= max_m; ++m) {
        if (nodes_tested > 0 && gicp_success[static_cast<size_t>(m - 1)] == nodes_tested) {
            min_m_gicp = m;
            break;
        }
    }

    if (min_m_gicp < 0) {
        HB_WARN("bev_eval",
                "Phase 3: no M <= {} achieved 100% GICP success. "
                "Consider increasing max_m or adjusting GICP/BEV settings.",
                max_m);
    } else {
        const int rec_m = min_m_gicp + 1;
        HB_INFO("bev_eval",
                "Recommendation: init_top_m_gicp: {} "
                "(first 100% GICP at M={}, +1 margin -> {})",
                rec_m, min_m_gicp, rec_m);
    }
    HB_INFO("bev_eval", "Phase 3 complete.");
}

}  // namespace gicp_slam
